#pragma once

#include "matching/minimal_matching.h"

#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/surface_point.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <limits>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace minimalmatching
{
    struct NamedFiducial
    {
        std::string label;
        geometrycentral::Vector3 position{0.0, 0.0, 0.0};
        // False for a control point that is present in the file but has no usable position
        // (Slicer position status other than "defined"). Such a point keeps its slot so that
        // order-based pairing stays aligned, but it is never turned into a landmark.
        bool defined = true;
    };

    struct SlicerMarkupSet
    {
        std::string markupType = "Fiducial"; // "Fiducial", "Curve", or "ClosedCurve"
        std::string coordinateSystem;        // "LPS" or "RAS" as stated in the file; "" when the file does not say
        std::vector<NamedFiducial> controlPoints; // every control point in file order, including undefined ones
        std::vector<std::string> warnings;        // non-fatal notes from the reader
        bool multipleMarkups = false;
        std::vector<std::string> malformedRows;   // .fcsv rows that could not be parsed ("line N: reason")
    };

    // Options for loadLandmarksPairAuto().
    struct LandmarkLoadOptions
    {
        std::string meshCoordinateSystemA = "LPS"; // "" is treated as LPS
        std::string meshCoordinateSystemB = "LPS";
        double maxSnapEdgeLengths = 5.0;   // a fiducial farther from its nearest vertex than
        double maxSnapBBoxFraction = 0.02; //   max(maxSnapEdgeLengths * meanEdge, maxSnapBBoxFraction * bboxDiagonal) is an error
        const std::vector<size_t>* oldToNewVertexA = nullptr; // .pinned index remap after component cleanup; (size_t)-1 = removed
        const std::vector<size_t>* oldToNewVertexB = nullptr;
        bool strict = true; // true: throw std::runtime_error instead of dropping anything
        bool requireAtlasIdentity = false; // never pair named atlas fiducials by row or drop sites
    };

    // What loadLandmarksPairAuto() did.
    struct LandmarkLoadReport
    {
        size_t nLoaded = 0;
        std::vector<std::string> pairedLabels; // side A spelling in actual match order
        std::string curveType;
        std::string format;  // "pinned" | "mrk.json" | "fcsv"
        std::string pairing; // "index" | "label" | "order" | "curve"
        std::string coordinateSystemA, coordinateSystemB; // as stated in the landmark files ("" if absent)
        bool convertedA = false, convertedB = false;       // x and y negated to match the mesh
        size_t skippedUndefinedA = 0, skippedUndefinedB = 0;
        double maxSnapDistanceA = 0.0, maxSnapDistanceB = 0.0; // mesh units
        std::vector<std::string> warnings;
    };

    namespace landmark_detail
    {
        inline std::string toLowerTrim(std::string s)
        {
            size_t b = 0;
            while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
            size_t e = s.size();
            while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
            s = s.substr(b, e - b);
            std::transform(s.begin(), s.end(), s.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            return s;
        }

        inline bool endsWithLower(const std::string& s, const std::string& suffix)
        {
            const std::string lo = toLowerTrim(s);
            if (lo.size() < suffix.size()) return false;
            return lo.compare(lo.size() - suffix.size(), suffix.size(), suffix) == 0;
        }

        // Escape a string for JSON output
        inline std::string jsonEscape(const std::string& s)
        {
            std::string out;
            out.reserve(s.size() + 4);
            for (char c : s)
            {
                if (c == '\\') out += "\\\\";
                else if (c == '"') out += "\\\"";
                else if (c == '\n') out += "\\n";
                else if (c == '\r') out += "\\r";
                else if (c == '\t') out += "\\t";
                else out += c;
            }
            return out;
        }

        // Parse a JSON string starting at opening quote pos; advances pos past closing quote.
        inline bool parseJsonString(const std::string& text, size_t& pos, std::string& out)
        {
            while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos]))) ++pos;
            if (pos >= text.size() || text[pos] != '"') return false;
            ++pos;
            out.clear();
            while (pos < text.size())
            {
                char c = text[pos++];
                if (c == '"') return true;
                if (c == '\\' && pos < text.size())
                {
                    char esc = text[pos++];
                    if (esc == 'n') out += '\n';
                    else if (esc == 'r') out += '\r';
                    else if (esc == 't') out += '\t';
                    else out += esc;
                }
                else
                {
                    out += c;
                }
            }
            return false;
        }

        // Skip balanced JSON object/array/primitive value starting at pos.
        inline void skipJsonWhitespace(const std::string& text, size_t& pos)
        {
            while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos]))) ++pos;
        }

        inline bool parseJsonDouble(const std::string& text, size_t& pos, double& out)
        {
            skipJsonWhitespace(text, pos);
            if (pos >= text.size()) return false;
            const char* start = text.c_str() + pos;
            char* end = nullptr;
            out = std::strtod(start, &end);
            if (end == start) return false;
            pos = static_cast<size_t>(end - text.c_str());
            return std::isfinite(out);
        }

        inline bool findMatchingDelimiter(const std::string& text, size_t openPos, char openCh, char closeCh, size_t& closePos)
        {
            int depth = 0;
            bool inStr = false;
            for (size_t i = openPos; i < text.size(); ++i)
            {
                char c = text[i];
                if (inStr)
                {
                    if (c == '\\') { ++i; continue; }
                    if (c == '"') inStr = false;
                    continue;
                }
                if (c == '"') { inStr = true; continue; }
                if (c == openCh) ++depth;
                else if (c == closeCh)
                {
                    --depth;
                    if (depth == 0)
                    {
                        closePos = i;
                        return true;
                    }
                }
            }
            return false;
        }

        // Marks "no vertex": an undefined or rejected fiducial, or a removed entry of an index map.
        inline constexpr size_t kNoVertex = std::numeric_limits<size_t>::max();

        inline std::string trimCopy(const std::string& s)
        {
            size_t b = 0;
            while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
            size_t e = s.size();
            while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
            return s.substr(b, e - b);
        }

        inline std::string formatNumber(double v)
        {
            std::ostringstream ss;
            ss << std::setprecision(6) << v;
            return ss.str();
        }

        // Normalise a coordinate-system name: "LPS" / "RAS" in any case, or the legacy numeric
        // .fcsv codes 0 = RAS and 1 = LPS. Returns "" for anything else.
        inline std::string normalizeCoordinateSystem(const std::string& raw)
        {
            const std::string s = toLowerTrim(raw);
            if (s == "lps" || s == "1") return "LPS";
            if (s == "ras" || s == "0") return "RAS";
            return "";
        }

        // Parse a whole field as one number (surrounding whitespace allowed, nothing else).
        // Returns true for "nan" / "inf" too, so that the caller can report them.
        inline bool parseFullDouble(const std::string& field, double& out)
        {
            const std::string s = trimCopy(field);
            if (s.empty()) return false;
            char* end = nullptr;
            out = std::strtod(s.c_str(), &end);
            return end == s.c_str() + s.size();
        }

        // Like parseJsonDouble but accepts non-finite values, so that the caller can report them.
        inline bool parseJsonNumber(const std::string& text, size_t& pos, double& out)
        {
            skipJsonWhitespace(text, pos);
            if (pos >= text.size()) return false;
            const char* start = text.c_str() + pos;
            char* end = nullptr;
            out = std::strtod(start, &end);
            if (end == start) return false;
            pos = static_cast<size_t>(end - text.c_str());
            return true;
        }

        // Advance pos past one JSON value (string, object, array, number or literal).
        inline bool skipJsonValue(const std::string& text, size_t& pos, size_t limit)
        {
            skipJsonWhitespace(text, pos);
            if (pos >= limit) return false;
            const char c = text[pos];
            if (c == '"')
            {
                std::string ignored;
                return parseJsonString(text, pos, ignored);
            }
            if (c == '{' || c == '[')
            {
                size_t closePos = 0;
                if (!findMatchingDelimiter(text, pos, c, (c == '{') ? '}' : ']', closePos)) return false;
                pos = closePos + 1;
                return true;
            }
            const size_t start = pos;
            while (pos < limit && text[pos] != ',' && text[pos] != '}' && text[pos] != ']' &&
                   !std::isspace(static_cast<unsigned char>(text[pos])))
            {
                ++pos;
            }
            return pos > start;
        }

        // Find the value of the top-level member `key` of the JSON object whose braces are at
        // objOpen and objClose. On success [valueBegin, valueEnd) is the text of the value.
        // Members of nested objects are never matched, and neither are string values.
        inline bool findJsonMember(const std::string& text, size_t objOpen, size_t objClose,
                                   const std::string& key, size_t& valueBegin, size_t& valueEnd)
        {
            size_t pos = objOpen + 1;
            while (pos < objClose)
            {
                skipJsonWhitespace(text, pos);
                if (pos >= objClose) break;
                if (text[pos] == ',')
                {
                    ++pos;
                    continue;
                }
                std::string name;
                if (!parseJsonString(text, pos, name)) return false;
                skipJsonWhitespace(text, pos);
                if (pos >= objClose || text[pos] != ':') return false;
                ++pos;
                skipJsonWhitespace(text, pos);
                const size_t begin = pos;
                if (!skipJsonValue(text, pos, objClose)) return false;
                if (name == key)
                {
                    valueBegin = begin;
                    valueEnd = pos;
                    return true;
                }
            }
            return false;
        }

        // Read a top-level string member of a JSON object. Returns false (and leaves `out`
        // untouched) if the member is absent or is not a string.
        inline bool readJsonStringMember(const std::string& text, size_t objOpen, size_t objClose,
                                         const std::string& key, std::string& out)
        {
            size_t valueBegin = 0, valueEnd = 0;
            if (!findJsonMember(text, objOpen, objClose, key, valueBegin, valueEnd)) return false;
            if (valueBegin >= text.size() || text[valueBegin] != '"') return false;
            size_t pos = valueBegin;
            std::string value;
            if (!parseJsonString(text, pos, value)) return false;
            out = value;
            return true;
        }

        // Parse a JSON value that must be an array starting with three numbers, "[x, y, z ...".
        // Returns 0 if the value is not an array at all (e.g. the "" Slicer writes for an unplaced
        // point), 1 on success, 2 if it is an array that does not start with three numbers.
        inline int parseJsonNumberTriple(const std::string& text, size_t valueBegin, size_t valueEnd, double xyz[3])
        {
            if (valueBegin >= valueEnd || text[valueBegin] != '[') return 0;
            size_t pos = valueBegin + 1;
            for (int k = 0; k < 3; ++k)
            {
                skipJsonWhitespace(text, pos);
                if (k > 0)
                {
                    if (pos >= valueEnd || text[pos] != ',') return 2;
                    ++pos;
                }
                if (!parseJsonNumber(text, pos, xyz[k]) || pos > valueEnd) return 2;
            }
            return 1;
        }

        // Split one CSV record into fields with RFC-4180 quoting: a field that starts with '"'
        // runs to the matching '"' and may contain commas, and '""' inside it is a literal quote.
        // A trailing comma yields a final empty field. Returns false if a quoted field is not
        // closed on this line.
        inline bool splitCsvRecord(const std::string& line, std::vector<std::string>& fields)
        {
            fields.clear();
            const size_t n = line.size();
            size_t i = 0;
            while (true)
            {
                std::string field;
                size_t j = i;
                while (j < n && (line[j] == ' ' || line[j] == '\t')) ++j;
                if (j < n && line[j] == '"')
                {
                    i = j + 1;
                    bool closed = false;
                    while (i < n)
                    {
                        if (line[i] == '"')
                        {
                            if (i + 1 < n && line[i + 1] == '"')
                            {
                                field += '"';
                                i += 2;
                                continue;
                            }
                            closed = true;
                            ++i;
                            break;
                        }
                        field += line[i++];
                    }
                    if (!closed) return false;
                }
                while (i < n && line[i] != ',') field += line[i++];
                fields.push_back(std::move(field));
                if (i >= n) break;
                ++i; // the comma; if it was the last character, one more (empty) field follows
            }
            return true;
        }

        // Mean edge length and bounding-box diagonal of a mesh, the scales against which the
        // distance from a fiducial to its nearest vertex is judged.
        inline void meshSnapScale(geometrycentral::surface::ManifoldSurfaceMesh& mesh,
                                  geometrycentral::surface::VertexPositionGeometry& geom,
                                  double& meanEdge,
                                  double& bboxDiagonal)
        {
            using geometrycentral::Vector3;
            geom.requireVertexPositions();

            double edgeSum = 0.0;
            size_t nEdges = 0;
            for (geometrycentral::surface::Edge e : mesh.edges())
            {
                const Vector3 a = geom.vertexPositions[e.firstVertex()];
                const Vector3 b = geom.vertexPositions[e.secondVertex()];
                edgeSum += (a - b).norm();
                ++nEdges;
            }
            meanEdge = (nEdges > 0) ? edgeSum / static_cast<double>(nEdges) : 0.0;

            const double inf = std::numeric_limits<double>::infinity();
            Vector3 lo{inf, inf, inf};
            Vector3 hi{-inf, -inf, -inf};
            for (geometrycentral::surface::Vertex v : mesh.vertices())
            {
                const Vector3 p = geom.vertexPositions[v];
                lo = Vector3{std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
                hi = Vector3{std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
            }
            bboxDiagonal = (mesh.nVertices() > 0) ? (hi - lo).norm() : 0.0;
        }
    } // namespace landmark_detail

    // Find the nearest vertex index on a mesh to a 3D query point. If `outDistance` is given it
    // receives the Euclidean distance from the query to that vertex (infinity if the query is
    // not finite or the mesh has no vertices).
    inline size_t nearestVertexOnMesh(geometrycentral::surface::ManifoldSurfaceMesh& mesh,
                                      geometrycentral::surface::VertexPositionGeometry& geom,
                                      const geometrycentral::Vector3& query,
                                      double* outDistance = nullptr)
    {
        geom.requireVertexPositions();
        size_t bestIdx = 0;
        double bestD2 = std::numeric_limits<double>::infinity();
        for (geometrycentral::surface::Vertex v : mesh.vertices())
        {
            const double d2 = (geom.vertexPositions[v] - query).norm2();
            if (d2 < bestD2)
            {
                bestD2 = d2;
                bestIdx = v.getIndex();
            }
        }
        if (outDistance != nullptr) *outDistance = std::sqrt(bestD2);
        return bestIdx;
    }

    // Trace a continuous edge-connected vertex curve on a mesh through an ordered sequence of
    // waypoint vertex indices using edge-length-weighted Dijkstra shortest paths between consecutive waypoints.
    inline std::vector<geometrycentral::surface::SurfacePoint> traceVertexCurveOnMesh(
        geometrycentral::surface::ManifoldSurfaceMesh& mesh,
        geometrycentral::surface::VertexPositionGeometry& geom,
        const std::vector<size_t>& waypointVertices,
        bool closedLoop = false)
    {
        using namespace geometrycentral::surface;
        std::vector<SurfacePoint> result;
        if (waypointVertices.empty()) return result;

        geom.requireVertexPositions();
        const size_t nV = mesh.nVertices();
        for (size_t w : waypointVertices)
        {
            if (w >= nV)
            {
                throw std::runtime_error("traceVertexCurveOnMesh: waypoint vertex index out of range");
            }
        }
        if (waypointVertices.size() == 1)
        {
            result.emplace_back(mesh.vertex(waypointVertices[0]));
            return result;
        }

        auto shortestPathVerts = [&](size_t src, size_t dst) -> std::vector<size_t> {
            if (src == dst) return {src};
            std::vector<double> dist(nV, std::numeric_limits<double>::infinity());
            std::vector<size_t> parent(nV, nV);
            using PQItem = std::pair<double, size_t>;
            std::priority_queue<PQItem, std::vector<PQItem>, std::greater<PQItem>> pq;
            dist[src] = 0.0;
            pq.push({0.0, src});

            while (!pq.empty())
            {
                const auto [d, u] = pq.top();
                pq.pop();
                if (d > dist[u]) continue;
                if (u == dst) break;
                Vertex vu = mesh.vertex(u);
                const geometrycentral::Vector3 pu = geom.vertexPositions[vu];
                for (Vertex vn : vu.adjacentVertices())
                {
                    const size_t ni = vn.getIndex();
                    const double w = std::max(1e-12, (geom.vertexPositions[vn] - pu).norm());
                    const double nd = d + w;
                    if (nd < dist[ni])
                    {
                        dist[ni] = nd;
                        parent[ni] = u;
                        pq.push({nd, ni});
                    }
                }
            }

            if (parent[dst] == nV)
            {
                return {src, dst};
            }
            std::vector<size_t> path;
            for (size_t cur = dst; cur != nV; cur = parent[cur])
            {
                path.push_back(cur);
                if (cur == src) break;
            }
            std::reverse(path.begin(), path.end());
            return path;
        };

        std::vector<size_t> fullChain;
        const size_t nSeg = closedLoop ? waypointVertices.size() : (waypointVertices.size() - 1);
        for (size_t s = 0; s < nSeg; ++s)
        {
            const size_t u = waypointVertices[s];
            const size_t v = waypointVertices[(s + 1) % waypointVertices.size()];
            std::vector<size_t> seg = shortestPathVerts(u, v);
            for (size_t idx : seg)
            {
                if (fullChain.empty() || fullChain.back() != idx)
                {
                    fullChain.push_back(idx);
                }
            }
        }
        if (closedLoop && fullChain.size() > 1 && fullChain.front() == fullChain.back())
        {
            fullChain.pop_back();
        }

        result.reserve(fullChain.size());
        for (size_t vi : fullChain)
        {
            result.emplace_back(mesh.vertex(vi));
        }
        return result;
    }

    // Read a 3D Slicer Markups JSON (.mrk.json) file (supports Fiducial, Curve, ClosedCurve).
    //   - coordinateSystem is "LPS" / "RAS" as stated by the markup, or "" when it does not say.
    //   - Every control point is returned in file order. One whose "positionStatus" is not
    //     "defined", or that has no "[x, y, z]" value for "position" (Slicer writes "" for an
    //     unplaced point), is returned with defined == false.
    // Throws if the file cannot be opened, the controlPoints array is malformed, or a defined
    // point has a non-finite coordinate.
    inline SlicerMarkupSet readSlicerMrkJson(const std::string& filename)
    {
        std::ifstream in(filename);
        if (!in)
        {
            throw std::runtime_error("readSlicerMrkJson: failed to open " + filename);
        }
        std::ostringstream ss;
        ss << in.rdbuf();
        const std::string text = ss.str();

        SlicerMarkupSet out;

        // Locate the markup object: the first element of the root "markups" array, or the root
        // object itself when it carries "controlPoints" directly.
        const size_t rootOpen = text.find('{');
        size_t rootClose = 0;
        if (rootOpen == std::string::npos ||
            !landmark_detail::findMatchingDelimiter(text, rootOpen, '{', '}', rootClose))
        {
            out.warnings.push_back(filename + ": not a JSON object; no control points read");
            return out;
        }
        size_t markupOpen = rootOpen;
        size_t markupClose = rootClose;
        size_t valueBegin = 0, valueEnd = 0;
        if (landmark_detail::findJsonMember(text, rootOpen, rootClose, "markups", valueBegin, valueEnd) &&
            text[valueBegin] == '[')
        {
            const size_t firstOpen = text.find('{', valueBegin);
            size_t firstClose = 0;
            if (firstOpen == std::string::npos || firstOpen >= valueEnd ||
                !landmark_detail::findMatchingDelimiter(text, firstOpen, '{', '}', firstClose) ||
                firstClose >= valueEnd)
            {
                out.warnings.push_back(filename + ": the \"markups\" array is empty; no control points read");
                return out;
            }
            markupOpen = firstOpen;
            markupClose = firstClose;
            const size_t nextOpen = text.find('{', firstClose + 1);
            if (nextOpen != std::string::npos && nextOpen < valueEnd)
            {
                out.multipleMarkups = true;
                out.warnings.push_back(filename + ": the file holds more than one markup; only the first is read");
            }
        }

        // "type" and "coordinateSystem" of that markup (both optional)
        landmark_detail::readJsonStringMember(text, markupOpen, markupClose, "type", out.markupType);
        std::string statedSystem;
        if (landmark_detail::readJsonStringMember(text, markupOpen, markupClose, "coordinateSystem", statedSystem))
        {
            out.coordinateSystem = landmark_detail::normalizeCoordinateSystem(statedSystem);
            if (out.coordinateSystem.empty())
            {
                out.warnings.push_back(filename + ": unrecognised coordinateSystem \"" + statedSystem + "\"");
            }
        }

        // Locate the "controlPoints" array of that markup
        size_t arrOpen = std::string::npos;
        if (landmark_detail::findJsonMember(text, markupOpen, markupClose, "controlPoints", valueBegin, valueEnd) &&
            text[valueBegin] == '[')
        {
            arrOpen = valueBegin;
        }
        else
        {
            // Not where the Slicer schema puts it: fall back to the first "controlPoints" key anywhere
            const std::string cpKey = "\"controlPoints\"";
            const size_t cpPos = text.find(cpKey);
            if (cpPos == std::string::npos)
            {
                out.warnings.push_back(filename + ": no \"controlPoints\" array found");
                return out;
            }
            arrOpen = text.find('[', cpPos + cpKey.size());
            if (arrOpen == std::string::npos)
            {
                out.warnings.push_back(filename + ": no \"controlPoints\" array found");
                return out;
            }
        }
        size_t arrClose = 0;
        if (!landmark_detail::findMatchingDelimiter(text, arrOpen, '[', ']', arrClose))
        {
            throw std::runtime_error("readSlicerMrkJson: malformed controlPoints array in " + filename);
        }

        // Iterate over each { ... } object inside controlPoints
        size_t cur = arrOpen + 1;
        while (cur < arrClose)
        {
            size_t objOpen = text.find('{', cur);
            if (objOpen == std::string::npos || objOpen >= arrClose) break;
            size_t objClose = 0;
            if (!landmark_detail::findMatchingDelimiter(text, objOpen, '{', '}', objClose) || objClose > arrClose)
            {
                break;
            }
            NamedFiducial fid;
            landmark_detail::readJsonStringMember(text, objOpen, objClose, "label", fid.label);
            const std::string shownLabel =
                fid.label.empty() ? ("#" + std::to_string(out.controlPoints.size() + 1)) : fid.label;

            // "positionStatus" says whether the point is placed. A point without that key is
            // placed if and only if it has a position array.
            std::string status;
            const bool hasStatus =
                landmark_detail::readJsonStringMember(text, objOpen, objClose, "positionStatus", status);
            const bool statusDefined = !hasStatus || landmark_detail::toLowerTrim(status) == "defined";

            // The position must be the value of the "position" key itself: Slicer writes
            // "position": "" for an unplaced point and follows it with an "orientation" array,
            // which must not be mistaken for the position.
            double xyz[3] = {0.0, 0.0, 0.0};
            int positionState = 0; // 0 = no array, 1 = [x, y, z], 2 = malformed array
            size_t posBegin = 0, posEnd = 0;
            if (landmark_detail::findJsonMember(text, objOpen, objClose, "position", posBegin, posEnd))
            {
                positionState = landmark_detail::parseJsonNumberTriple(text, posBegin, posEnd, xyz);
            }

            if (!statusDefined)
            {
                fid.defined = false;
            }
            else if (positionState != 1)
            {
                fid.defined = false;
                if (hasStatus || positionState == 2)
                {
                    out.warnings.push_back(filename + ": control point '" + shownLabel +
                                           "' has no valid [x, y, z] position; treated as unplaced");
                }
            }
            else
            {
                if (!(std::isfinite(xyz[0]) && std::isfinite(xyz[1]) && std::isfinite(xyz[2])))
                {
                    throw std::runtime_error("readSlicerMrkJson: non-finite coordinate for control point '" +
                                             shownLabel + "' in " + filename);
                }
                fid.position = geometrycentral::Vector3{xyz[0], xyz[1], xyz[2]};
            }
            out.controlPoints.push_back(std::move(fid));
            cur = objClose + 1;
        }
        return out;
    }

    // Write a 3D Slicer Markups JSON (.mrk.json) file (schema v1.2).
    inline void writeSlicerMrkJson(const std::string& filename,
                                   const std::vector<NamedFiducial>& controlPoints,
                                   const std::string& markupType = "Fiducial",
                                   const std::string& coordinateSystem = "LPS")
    {
        std::ofstream out(filename);
        if (!out)
        {
            throw std::runtime_error("writeSlicerMrkJson: failed to open " + filename);
        }
        out << std::setprecision(12);
        out << "{\n";
        out << "  \"@schema\": \"https://raw.githubusercontent.com/slicer/slicer/master/Modules/Loadable/Markups/Resources/Schema/markups-schema-v1.0.3.json#\",\n";
        out << "  \"markups\": [\n";
        out << "    {\n";
        out << "      \"type\": \"" << landmark_detail::jsonEscape(markupType) << "\",\n";
        out << "      \"coordinateSystem\": \"" << landmark_detail::jsonEscape(coordinateSystem) << "\",\n";
        out << "      \"coordinateUnits\": \"mm\",\n";
        out << "      \"controlPoints\": [\n";
        for (size_t i = 0; i < controlPoints.size(); ++i)
        {
            const auto& cp = controlPoints[i];
            const std::string lbl = cp.label.empty() ? ("F-" + std::to_string(i + 1)) : cp.label;
            out << "        {\n";
            out << "          \"id\": \"" << (i + 1) << "\",\n";
            out << "          \"label\": \"" << landmark_detail::jsonEscape(lbl) << "\",\n";
            out << "          \"position\": [" << cp.position.x << ", " << cp.position.y << ", " << cp.position.z << "],\n";
            out << "          \"positionStatus\": \"defined\"\n";
            out << "        }" << ((i + 1 < controlPoints.size()) ? "," : "") << "\n";
        }
        out << "      ]\n";
        out << "    }\n";
        out << "  ]\n";
        out << "}\n";
        out.close();
        if (!out)
        {
            throw std::runtime_error("writeSlicerMrkJson: write error on " + filename);
        }
    }

    // Read a 3D Slicer legacy Markups CSV (.fcsv) file into `out`, including what its header says:
    //   - "# CoordinateSystem = LPS | RAS | 0 | 1" (legacy numeric codes: 0 = RAS, 1 = LPS) sets
    //     out.coordinateSystem; it stays "" when the header does not say.
    //   - Rows use the Slicer layout id,x,y,z,ow,ox,oy,oz,vis,sel,lock,label,desc,associatedNodeID
    //     [,positionStatus,autoCreated], split with RFC-4180 quoting so labels may contain commas.
    //   - A row whose positionStatus column (index 14) holds an integer other than 2 is kept as an
    //     undefined control point (defined == false); an absent or empty column means defined.
    //   - Rows that cannot be parsed are listed in out.malformedRows instead of being dropped silently.
    // Throws if the file cannot be opened or a defined point has a non-finite coordinate.
    inline void readSlicerFcsv(const std::string& filename, SlicerMarkupSet& out)
    {
        std::ifstream in(filename);
        if (!in)
        {
            throw std::runtime_error("readSlicerFcsv: failed to open " + filename);
        }
        out = SlicerMarkupSet{};

        std::string line;
        size_t lineNo = 0;
        std::vector<std::string> cols;
        while (std::getline(in, line))
        {
            ++lineNo;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            size_t b = 0;
            while (b < line.size() && std::isspace(static_cast<unsigned char>(line[b]))) ++b;
            if (b >= line.size()) continue; // blank line

            if (line[b] == '#')
            {
                // Header line "# name = value"; only the coordinate system is needed here
                const size_t eq = line.find('=', b + 1);
                if (eq == std::string::npos) continue;
                const std::string name = landmark_detail::toLowerTrim(line.substr(b + 1, eq - b - 1));
                if (name == "coordinatesystem")
                {
                    const std::string value = landmark_detail::trimCopy(line.substr(eq + 1));
                    out.coordinateSystem = landmark_detail::normalizeCoordinateSystem(value);
                    if (out.coordinateSystem.empty())
                    {
                        out.warnings.push_back(filename + ": unrecognised CoordinateSystem '" + value + "'");
                    }
                }
                continue;
            }

            const std::string where = "line " + std::to_string(lineNo);
            if (!landmark_detail::splitCsvRecord(line, cols))
            {
                out.malformedRows.push_back(where + ": quoted field is not closed");
                continue;
            }
            if (cols.size() < 4)
            {
                out.malformedRows.push_back(where + ": fewer than 4 fields (expected id,x,y,z,...)");
                continue;
            }
            double xyz[3] = {0.0, 0.0, 0.0};
            if (!landmark_detail::parseFullDouble(cols[1], xyz[0]) ||
                !landmark_detail::parseFullDouble(cols[2], xyz[1]) ||
                !landmark_detail::parseFullDouble(cols[3], xyz[2]))
            {
                out.malformedRows.push_back(where + ": x, y, z are not numbers");
                continue;
            }

            NamedFiducial fid;
            fid.label = landmark_detail::trimCopy((cols.size() >= 12) ? cols[11] : cols[0]);
            fid.position = geometrycentral::Vector3{xyz[0], xyz[1], xyz[2]};
            if (cols.size() > 14)
            {
                const std::string statusField = landmark_detail::trimCopy(cols[14]);
                char* end = nullptr;
                const long statusCode = std::strtol(statusField.c_str(), &end, 10);
                const bool isInteger = !statusField.empty() && end == statusField.c_str() + statusField.size();
                if (isInteger && statusCode != 2) fid.defined = false;
            }
            if (fid.defined && !(std::isfinite(xyz[0]) && std::isfinite(xyz[1]) && std::isfinite(xyz[2])))
            {
                const std::string shownLabel =
                    fid.label.empty() ? ("#" + std::to_string(out.controlPoints.size() + 1)) : fid.label;
                throw std::runtime_error("readSlicerFcsv: non-finite coordinate for fiducial '" + shownLabel +
                                         "' (" + where + ") in " + filename);
            }
            out.controlPoints.push_back(std::move(fid));
        }
    }

    // Read a 3D Slicer legacy Markups CSV (.fcsv) file and return its defined fiducials only.
    // Use the overload above to also get the coordinate system, undefined points and bad rows.
    inline std::vector<NamedFiducial> readSlicerFcsv(const std::string& filename)
    {
        SlicerMarkupSet set;
        readSlicerFcsv(filename, set);
        std::vector<NamedFiducial> out;
        out.reserve(set.controlPoints.size());
        for (NamedFiducial& cp : set.controlPoints)
        {
            if (cp.defined) out.push_back(std::move(cp));
        }
        return out;
    }

    // Write a 3D Slicer legacy Markups CSV (.fcsv) file.
    inline void writeSlicerFcsv(const std::string& filename,
                                const std::vector<NamedFiducial>& pts,
                                const std::string& coordinateSystem = "LPS")
    {
        std::ofstream out(filename);
        if (!out)
        {
            throw std::runtime_error("writeSlicerFcsv: failed to open " + filename);
        }
        out << "# Markups fiducial file version = 4.11\n";
        out << "# CoordinateSystem = " << coordinateSystem << "\n";
        out << "# columns = id,x,y,z,ow,ox,oy,oz,vis,sel,lock,label,desc,associatedNodeID\n";
        out << std::setprecision(12);
        for (size_t i = 0; i < pts.size(); ++i)
        {
            const std::string lbl = pts[i].label.empty() ? ("F-" + std::to_string(i + 1)) : pts[i].label;
            out << "vtkMRMLMarkupsFiducialNode_" << (i + 1) << ","
                << pts[i].position.x << "," << pts[i].position.y << "," << pts[i].position.z
                << ",0,0,0,1,1,1,0," << lbl << ",,\n";
        }
        if (!out)
        {
            throw std::runtime_error("writeSlicerFcsv: write error on " + filename);
        }
    }

    // Load a pair of landmark files (.mrk.json, .fcsv, or .pinned) and convert them into Landmark
    // constraints on (meshA, meshB).
    //
    // Slicer fiducials (.mrk.json / .fcsv):
    //   - Coordinates are brought into the mesh's coordinate system (opts.meshCoordinateSystemA/B)
    //     by negating x and y when the file states the other one of LPS / RAS. A file that states
    //     nothing is assumed to match the mesh, with a warning.
    //   - Each fiducial is snapped to its nearest vertex. One farther away than
    //     max(maxSnapEdgeLengths * meanEdge, maxSnapBBoxFraction * bboxDiagonal) is rejected.
    //   - Control points that are not placed are never used, but keep their slot for pairing.
    //   - Pairing is by label only when both files have non-empty, duplicate-free labels that
    //     are equal as sets (compared trimmed, ignoring case); otherwise by order when the counts
    //     are equal, with a warning.
    //   - Curve / ClosedCurve markups are traced as one edge curve per side.
    // .pinned (one landmark per line, vertex indices): indices are remapped through
    // opts.oldToNewVertexA/B when given.
    //
    // With opts.strict (the default), anything that would drop or guess a landmark throws
    // std::runtime_error: a rejected snap, unequal counts that labels cannot pair, .fcsv rows that
    // cannot be parsed, bad .pinned indices, .pinned lines without a partner. Otherwise the
    // landmark is dropped and the reason goes to report->warnings. Non-finite coordinates always throw.
    inline std::vector<Landmark> loadLandmarksPairAuto(
        const std::string& pathA,
        const std::string& pathB,
        geometrycentral::surface::ManifoldSurfaceMesh& meshA,
        geometrycentral::surface::VertexPositionGeometry& geomA,
        geometrycentral::surface::ManifoldSurfaceMesh& meshB,
        geometrycentral::surface::VertexPositionGeometry& geomB,
        double weight,
        const LandmarkLoadOptions& opts,
        LandmarkLoadReport* report = nullptr)
    {
        using namespace geometrycentral::surface;
        using landmark_detail::kNoVertex;
        std::vector<Landmark> lms;

        LandmarkLoadReport localReport;
        LandmarkLoadReport& rep = (report != nullptr) ? *report : localReport;
        rep = LandmarkLoadReport{};

        // Something that would drop or guess a landmark: an error in strict mode, else a warning
        auto problem = [&](const std::string& msg) {
            if (opts.strict) throw std::runtime_error("loadLandmarksPairAuto: " + msg);
            rep.warnings.push_back(msg);
        };

        const bool isMrkA = landmark_detail::endsWithLower(pathA, ".mrk.json") ||
                            landmark_detail::endsWithLower(pathA, ".json");
        const bool isMrkB = landmark_detail::endsWithLower(pathB, ".mrk.json") ||
                            landmark_detail::endsWithLower(pathB, ".json");
        const bool isFcsvA = landmark_detail::endsWithLower(pathA, ".fcsv");
        const bool isFcsvB = landmark_detail::endsWithLower(pathB, ".fcsv");

        if (isMrkA || isMrkB || isFcsvA || isFcsvB)
        {
            if (!(isMrkA || isFcsvA) || !(isMrkB || isFcsvB))
            {
                throw std::runtime_error("loadLandmarksPairAuto: mixed Slicer and non-Slicer landmark formats");
            }
            SlicerMarkupSet setA, setB;
            if (isMrkA) setA = readSlicerMrkJson(pathA);
            else readSlicerFcsv(pathA, setA);
            if (isMrkB) setB = readSlicerMrkJson(pathB);
            else readSlicerFcsv(pathB, setB);

            rep.format = isMrkA ? "mrk.json" : "fcsv";
            if (isMrkA != isMrkB)
            {
                rep.warnings.push_back(std::string("the two landmark files use different formats (A: ") +
                                       (isMrkA ? "mrk.json" : "fcsv") + ", B: " + (isMrkB ? "mrk.json" : "fcsv") + ")");
            }

            // Bring one file's fiducials into its mesh's coordinate system and snap them to
            // vertices. snapped[i] is the vertex of control point i, or kNoVertex if it is not used.
            auto prepareSide = [&](const std::string& path,
                                   const SlicerMarkupSet& set,
                                   const std::string& meshSystemOption,
                                   ManifoldSurfaceMesh& mesh,
                                   VertexPositionGeometry& geom,
                                   std::string& statedSystem,
                                   bool& converted,
                                   size_t& skippedUndefined,
                                   double& maxSnapDistance,
                                   std::vector<size_t>& snapped, std::vector<double>& distances) {
                for (const std::string& w : set.warnings) rep.warnings.push_back(w);
                if (!set.malformedRows.empty())
                {
                    problem(path + ": " + std::to_string(set.malformedRows.size()) +
                            " row(s) could not be parsed (first: " + set.malformedRows.front() + ")");
                }

                std::string meshSystem = "LPS"; // an empty option means LPS
                if (!landmark_detail::trimCopy(meshSystemOption).empty())
                {
                    meshSystem = landmark_detail::normalizeCoordinateSystem(meshSystemOption);
                    if (meshSystem.empty())
                    {
                        throw std::runtime_error(
                            "loadLandmarksPairAuto: the mesh coordinate system must be \"LPS\", \"RAS\" or empty, got \"" +
                            meshSystemOption + "\"");
                    }
                }

                statedSystem = landmark_detail::normalizeCoordinateSystem(set.coordinateSystem);
                if (statedSystem.empty())
                {
                    rep.warnings.push_back(path + " does not state a coordinate system; assuming it matches the mesh (" +
                                           meshSystem + ")");
                }
                converted = !statedSystem.empty() && statedSystem != meshSystem;

                double meanEdge = 0.0, bboxDiagonal = 0.0;
                landmark_detail::meshSnapScale(mesh, geom, meanEdge, bboxDiagonal);
                const double threshold =
                    std::max(opts.maxSnapEdgeLengths * meanEdge, opts.maxSnapBBoxFraction * bboxDiagonal);

                snapped.assign(set.controlPoints.size(), kNoVertex);
                distances.resize(snapped.size());
                for (size_t i = 0; i < set.controlPoints.size(); ++i)
                {
                    const NamedFiducial& cp = set.controlPoints[i];
                    if (!cp.defined)
                    {
                        ++skippedUndefined;
                        continue;
                    }
                    const std::string shownLabel = cp.label.empty() ? ("#" + std::to_string(i + 1)) : cp.label;
                    geometrycentral::Vector3 p = cp.position;
                    if (!(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z)))
                    {
                        throw std::runtime_error("loadLandmarksPairAuto: non-finite coordinate for fiducial '" +
                                                 shownLabel + "' in " + path);
                    }
                    if (converted) p = geometrycentral::Vector3{-p.x, -p.y, p.z};

                    double distance = 0.0;
                    const size_t vertex = nearestVertexOnMesh(mesh, geom, p, &distance);
                    if (!(distance <= threshold))
                    {
                        double flippedDistance = 0.0;
                        nearestVertexOnMesh(mesh, geom, geometrycentral::Vector3{-p.x, -p.y, p.z}, &flippedDistance);
                        std::string msg = path + ": fiducial '" + shownLabel + "' is " +
                                          landmark_detail::formatNumber(distance) +
                                          " from the nearest mesh vertex (threshold " +
                                          landmark_detail::formatNumber(threshold) + "); ";
                        if (flippedDistance <= threshold)
                        {
                            msg += "negating x and y would bring it within the threshold (" +
                                   landmark_detail::formatNumber(flippedDistance) +
                                   "), so this looks like an LPS/RAS mismatch between the landmark file (" +
                                   (statedSystem.empty() ? std::string("no coordinate system stated")
                                                         : ("states " + statedSystem)) +
                                   ") and the mesh (" + meshSystem + ")";
                        }
                        else
                        {
                            msg += "negating x and y does not bring it within the threshold either (" +
                                   landmark_detail::formatNumber(flippedDistance) +
                                   "), so this is probably the wrong landmark file or the wrong mesh";
                        }
                        problem(msg);
                        continue; // not strict: this fiducial is dropped
                    }
                    snapped[i] = vertex;
                    distances[i] = distance;
                    maxSnapDistance = std::max(maxSnapDistance, distance);
                }
            };

            std::vector<size_t> snappedA, snappedB;
            std::vector<double> distancesA, distancesB;
            prepareSide(pathA, setA, opts.meshCoordinateSystemA, meshA, geomA, rep.coordinateSystemA,
                        rep.convertedA, rep.skippedUndefinedA, rep.maxSnapDistanceA, snappedA, distancesA);
            prepareSide(pathB, setB, opts.meshCoordinateSystemB, meshB, geomB, rep.coordinateSystemB,
                        rep.convertedB, rep.skippedUndefinedB, rep.maxSnapDistanceB, snappedB, distancesB);

            const std::string typeA = landmark_detail::toLowerTrim(setA.markupType);
            const std::string typeB = landmark_detail::toLowerTrim(setB.markupType);
            const bool isCurve = (typeA == "curve" || typeA == "closedcurve" ||
                                  typeB == "curve" || typeB == "closedcurve");
            const bool isClosedCurve = (typeA == "closedcurve" || typeB == "closedcurve");

            if (opts.requireAtlasIdentity && (setA.multipleMarkups || setB.multipleMarkups))
                throw std::runtime_error("Atlas landmark files must contain a single markup");
            if (opts.requireAtlasIdentity && !isCurve && (typeA != "fiducial" || typeB != "fiducial"))
                throw std::runtime_error("Unsupported atlas landmark type");
            if (opts.requireAtlasIdentity && (rep.skippedUndefinedA || rep.skippedUndefinedB))
                throw std::runtime_error("Atlas landmark files contain unplaced sites");
            if (isCurve)
            {
                if (opts.requireAtlasIdentity && typeA != typeB)
                    throw std::runtime_error("Atlas curves require matching open or closed curve types");
                rep.curveType = isClosedCurve ? "ClosedCurve" : "Curve";
                // Waypoints are the placed, accepted control points of each side, in file order
                std::vector<size_t> wpA, wpB;
                wpA.reserve(snappedA.size());
                wpB.reserve(snappedB.size());
                for (size_t v : snappedA)
                {
                    if (v != kNoVertex) wpA.push_back(v);
                }
                for (size_t v : snappedB)
                {
                    if (v != kNoVertex) wpB.push_back(v);
                }
                if (wpA.size() >= 2 && wpB.size() >= 2)
                {
                    Landmark lm;
                    lm.pt_A = traceVertexCurveOnMesh(meshA, geomA, wpA, isClosedCurve);
                    lm.pt_B = traceVertexCurveOnMesh(meshB, geomB, wpB, isClosedCurve);
                    lm.weight = weight;
                    if (opts.requireAtlasIdentity && (lm.pt_A.size() < 2 || lm.pt_B.size() < 2))
                        throw std::runtime_error("Atlas curve collapsed after snapping");
                    if (!lm.pt_A.empty() && !lm.pt_B.empty()) lms.push_back(std::move(lm));
                    rep.pairing = "curve";
                    rep.nLoaded = lms.size();
                    return lms;
                }
                if (opts.requireAtlasIdentity)
                    throw std::runtime_error("Atlas curves require at least two placed control points per side");
                rep.warnings.push_back("a curve markup has fewer than 2 usable control points on one side; "
                                       "the control points are paired as point fiducials instead");
            }

            // Pair the control points. Every control point counts here, placed or not, so that an
            // unplaced point on one side does not shift the pairs that follow it.
            const size_t nA = setA.controlPoints.size();
            const size_t nB = setB.controlPoints.size();

            struct LabelInfo
            {
                std::vector<std::string> keys;                       // per control point: label, trimmed, lower case
                std::unordered_map<std::string, size_t> firstIndex;  // key -> first control point carrying it
                std::vector<std::string> duplicated;                 // labels carried by more than one control point
                bool anyEmpty = false;
            };
            auto analyseLabels = [](const SlicerMarkupSet& set) {
                LabelInfo info;
                std::unordered_map<std::string, size_t> count;
                for (size_t i = 0; i < set.controlPoints.size(); ++i)
                {
                    const std::string key = landmark_detail::toLowerTrim(set.controlPoints[i].label);
                    info.keys.push_back(key);
                    if (key.empty())
                    {
                        info.anyEmpty = true;
                        continue;
                    }
                    if (info.firstIndex.find(key) == info.firstIndex.end()) info.firstIndex[key] = i;
                    if (++count[key] == 2) info.duplicated.push_back(set.controlPoints[i].label);
                }
                return info;
            };
            const LabelInfo labelsA = analyseLabels(setA);
            const LabelInfo labelsB = analyseLabels(setB);

            std::vector<std::string> onlyInA, onlyInB;
            for (size_t i = 0; i < nA; ++i)
            {
                if (!labelsA.keys[i].empty() && labelsB.firstIndex.count(labelsA.keys[i]) == 0)
                {
                    onlyInA.push_back(setA.controlPoints[i].label);
                }
            }
            for (size_t j = 0; j < nB; ++j)
            {
                if (!labelsB.keys[j].empty() && labelsA.firstIndex.count(labelsB.keys[j]) == 0)
                {
                    onlyInB.push_back(setB.controlPoints[j].label);
                }
            }

            // Labels pair the points only if they do so completely and unambiguously
            const bool labelsUsable = nA > 0 && nB > 0 && !labelsA.anyEmpty && !labelsB.anyEmpty &&
                                      labelsA.duplicated.empty() && labelsB.duplicated.empty() &&
                                      onlyInA.empty() && onlyInB.empty();

            std::vector<std::pair<size_t, size_t>> pairs; // (control point of A, control point of B)
            if (opts.requireAtlasIdentity && !labelsUsable)
                throw std::runtime_error("Atlas fiducials require matching, unique, nonempty labels in both files");
            if (labelsUsable)
            {
                rep.pairing = "label";
                pairs.reserve(nA);
                for (size_t i = 0; i < nA; ++i)
                {
                    pairs.emplace_back(i, labelsB.firstIndex.at(labelsA.keys[i]));
                }
            }
            else
            {
                rep.pairing = "order";
                auto joinLabels = [](const std::vector<std::string>& labels) {
                    std::string s;
                    for (size_t i = 0; i < labels.size(); ++i)
                    {
                        if (i > 0) s += ", ";
                        s += "'" + labels[i] + "'";
                    }
                    return s;
                };
                std::string why;
                auto addWhy = [&why](const std::string& part) {
                    if (!why.empty()) why += "; ";
                    why += part;
                };
                if (nA == 0 || nB == 0) addWhy("a file has no control points");
                if (labelsA.anyEmpty || labelsB.anyEmpty) addWhy("some labels are empty");
                if (!labelsA.duplicated.empty()) addWhy("duplicated in A: " + joinLabels(labelsA.duplicated));
                if (!labelsB.duplicated.empty()) addWhy("duplicated in B: " + joinLabels(labelsB.duplicated));
                if (!onlyInA.empty()) addWhy("only in A: " + joinLabels(onlyInA));
                if (!onlyInB.empty()) addWhy("only in B: " + joinLabels(onlyInB));

                const size_t nCommon = std::min(nA, nB);
                if (nA == nB)
                {
                    rep.warnings.push_back("fiducials are paired by order, not by label (" + why + ")");
                }
                else
                {
                    problem(pathA + " has " + std::to_string(nA) + " control point(s) and " + pathB + " has " +
                            std::to_string(nB) + ", and their labels cannot pair them (" + why + ")");
                    rep.warnings.push_back("only the first " + std::to_string(nCommon) +
                                           " control point(s) of each file are paired, by order");
                }
                pairs.reserve(nCommon);
                for (size_t i = 0; i < nCommon; ++i)
                {
                    pairs.emplace_back(i, i);
                }
            }

            for (const std::pair<size_t, size_t>& pr : pairs)
            {
                const size_t vA = snappedA[pr.first];
                const size_t vB = snappedB[pr.second];
                if (vA == kNoVertex || vB == kNoVertex) continue; // unplaced or rejected on either side
                if (labelsUsable) rep.pairedLabels.push_back(setA.controlPoints[pr.first].label);
                lms.push_back(Landmark{{SurfacePoint(meshA.vertex(vA))}, {SurfacePoint(meshB.vertex(vB))}, weight});
                if (opts.requireAtlasIdentity)
                {
                    lms.back().atlasLabel = setA.controlPoints[pr.first].label;
                    lms.back().snapDistanceA = distancesA[pr.first];
                    lms.back().snapDistanceB = distancesB[pr.second];
                }
            }
            rep.nLoaded = lms.size();
            return lms;
        }

        // Legacy .pinned / vertex-index line format (1 index = point, 2+ indices = curve)
        rep.format = "pinned";
        rep.pairing = "index";
        std::ifstream inA(pathA);
        std::ifstream inB(pathB);
        if (!inA || !inB)
        {
            throw std::runtime_error("loadLandmarksPairAuto: failed to open pinned landmark files: " +
                                     pathA + " / " + pathB);
        }

        // Parse one line of vertex indices, remapping them through `oldToNew` when given.
        // Returns false if any index is unusable (after reporting it through problem()).
        // `blank` tells whether the line holds no index at all.
        auto parsePinnedLine = [&](const std::string& line,
                                   size_t lineNo,
                                   const std::string& path,
                                   ManifoldSurfaceMesh& mesh,
                                   const std::vector<size_t>* oldToNew,
                                   std::vector<SurfacePoint>& points,
                                   bool& blank) {
            points.clear();
            blank = true;
            bool ok = true;
            std::string text = line;
            for (char& c : text)
            {
                if (c == ',' || c == ';') c = ' ';
            }
            std::istringstream ss(text);
            std::string token;
            while (ss >> token)
            {
                blank = false;
                std::string why;
                double value = 0.0;
                size_t vi = 0;
                if (!landmark_detail::parseFullDouble(token, value) || !std::isfinite(value) || value < -0.5 ||
                    value > 9.0e15)
                {
                    why = "is not a vertex index";
                }
                else
                {
                    vi = static_cast<size_t>(std::llround(value));
                    if (oldToNew != nullptr)
                    {
                        if (vi >= oldToNew->size())
                        {
                            why = "is outside the index map (" + std::to_string(oldToNew->size()) + " entries)";
                        }
                        else if ((*oldToNew)[vi] == kNoVertex)
                        {
                            why = "refers to a vertex that was removed from the mesh";
                        }
                        else
                        {
                            vi = (*oldToNew)[vi];
                        }
                    }
                    if (why.empty() && vi >= mesh.nVertices())
                    {
                        why = "is out of range for a mesh with " + std::to_string(mesh.nVertices()) + " vertices";
                    }
                }
                if (!why.empty())
                {
                    ok = false;
                    problem(path + " line " + std::to_string(lineNo) + ": index '" + token + "' " + why);
                    continue;
                }
                points.emplace_back(mesh.vertex(vi));
            }
            return ok;
        };

        std::string lineA, lineB;
        size_t lineNo = 0;
        while (true)
        {
            const bool gotA = static_cast<bool>(std::getline(inA, lineA));
            const bool gotB = static_cast<bool>(std::getline(inB, lineB));
            if (!gotA && !gotB) break;
            ++lineNo;
            if (!gotA) lineA.clear();
            if (!gotB) lineB.clear();

            std::vector<SurfacePoint> pA, pB;
            bool blankA = true, blankB = true;
            const bool okA = parsePinnedLine(lineA, lineNo, pathA, meshA, opts.oldToNewVertexA, pA, blankA);
            const bool okB = parsePinnedLine(lineB, lineNo, pathB, meshB, opts.oldToNewVertexB, pB, blankB);
            if (blankA && blankB) continue;
            if (blankA || blankB)
            {
                problem("line " + std::to_string(lineNo) + ": " + (blankA ? pathB : pathA) +
                        " has a landmark with no partner in " + (blankA ? pathA : pathB));
                continue;
            }
            if (!okA || !okB) continue; // not strict: the landmark is dropped (already reported)
            if (opts.requireAtlasIdentity && (pA.size() == 1) != (pB.size() == 1))
                throw std::runtime_error("Atlas pinned point and ordered curve cannot be paired");
            lms.push_back(Landmark{std::move(pA), std::move(pB), weight});
        }
        rep.nLoaded = lms.size();
        return lms;
    }

    // Same, with default options: both meshes are taken to be LPS and loading is strict.
    inline std::vector<Landmark> loadLandmarksPairAuto(
        const std::string& pathA,
        const std::string& pathB,
        geometrycentral::surface::ManifoldSurfaceMesh& meshA,
        geometrycentral::surface::VertexPositionGeometry& geomA,
        geometrycentral::surface::ManifoldSurfaceMesh& meshB,
        geometrycentral::surface::VertexPositionGeometry& geomB,
        double weight = 1.0)
    {
        return loadLandmarksPairAuto(pathA, pathB, meshA, geomA, meshB, geomB, weight, LandmarkLoadOptions{}, nullptr);
    }

    // Save landmarks to .mrk.json, .fcsv, or .pinned format (auto-selected by extension).
    inline void saveLandmarksPairAuto(
        const std::string& pathA,
        const std::string& pathB,
        const std::vector<Landmark>& landmarks,
        geometrycentral::surface::ManifoldSurfaceMesh& meshA,
        geometrycentral::surface::VertexPositionGeometry& geomA,
        geometrycentral::surface::ManifoldSurfaceMesh& meshB,
        geometrycentral::surface::VertexPositionGeometry& geomB)
    {
        geomA.requireVertexPositions();
        geomB.requireVertexPositions();

        auto writeOneSide = [](const std::string& path,
                               const std::vector<Landmark>& lms,
                               bool sideA,
                               geometrycentral::surface::ManifoldSurfaceMesh& mesh,
                               geometrycentral::surface::VertexPositionGeometry& geom) {
            const bool isMrk = landmark_detail::endsWithLower(path, ".mrk.json") ||
                               landmark_detail::endsWithLower(path, ".json");
            const bool isFcsv = landmark_detail::endsWithLower(path, ".fcsv");
            if (isMrk || isFcsv)
            {
                std::vector<NamedFiducial> fids;
                std::string mType = "Fiducial";
                if (lms.size() == 1 && ((sideA ? lms[0].pt_A.size() : lms[0].pt_B.size()) > 1))
                {
                    mType = "Curve";
                    const auto& pts = sideA ? lms[0].pt_A : lms[0].pt_B;
                    for (size_t i = 0; i < pts.size(); ++i)
                    {
                        fids.push_back(NamedFiducial{"C-" + std::to_string(i + 1), pts[i].interpolate(geom.vertexPositions)});
                    }
                }
                else
                {
                    for (size_t i = 0; i < lms.size(); ++i)
                    {
                        const auto& pts = sideA ? lms[i].pt_A : lms[i].pt_B;
                        if (pts.empty()) continue;
                        geometrycentral::Vector3 c{0.0, 0.0, 0.0};
                        for (const auto& sp : pts) c += sp.interpolate(geom.vertexPositions);
                        c /= static_cast<double>(pts.size());
                        fids.push_back(NamedFiducial{"L-" + std::to_string(i + 1), c});
                    }
                }
                if (isMrk) writeSlicerMrkJson(path, fids, mType);
                else writeSlicerFcsv(path, fids);
            }
            else
            {
                std::ofstream out(path);
                if (!out) throw std::runtime_error("saveLandmarksPairAuto: failed to open " + path);
                for (const auto& lm : lms)
                {
                    const auto& pts = sideA ? lm.pt_A : lm.pt_B;
                    for (size_t i = 0; i < pts.size(); ++i)
                    {
                        if (i > 0) out << ' ';
                        if (pts[i].type == geometrycentral::surface::SurfacePointType::Vertex)
                            out << pts[i].vertex.getIndex();
                        else
                            out << nearestVertexOnMesh(mesh, geom, pts[i].interpolate(geom.vertexPositions));
                    }
                    out << '\n';
                }
            }
        };

        writeOneSide(pathA, landmarks, true, meshA, geomA);
        writeOneSide(pathB, landmarks, false, meshB, geomB);
    }
} // namespace minimalmatching
