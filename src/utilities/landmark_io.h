#pragma once

#include "matching/minimal_matching.h"

#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/surface_point.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <algorithm>
#include <cctype>
#include <cmath>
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
    };

    struct SlicerMarkupSet
    {
        std::string markupType = "Fiducial"; // "Fiducial", "Curve", or "ClosedCurve"
        std::string coordinateSystem = "LPS";
        std::vector<NamedFiducial> controlPoints;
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
    } // namespace landmark_detail

    // Find the nearest vertex index on a mesh to a 3D query point.
    inline size_t nearestVertexOnMesh(geometrycentral::surface::ManifoldSurfaceMesh& mesh,
                                      geometrycentral::surface::VertexPositionGeometry& geom,
                                      const geometrycentral::Vector3& query)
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

        // Parse optional top-level "type" and "coordinateSystem" inside first markup object
        auto extractFieldString = [&](const std::string& region, const std::string& key, std::string& dst) {
            const std::string needle = "\"" + key + "\"";
            size_t pos = region.find(needle);
            if (pos == std::string::npos) return;
            pos += needle.size();
            landmark_detail::skipJsonWhitespace(region, pos);
            if (pos < region.size() && region[pos] == ':')
            {
                ++pos;
                std::string val;
                if (landmark_detail::parseJsonString(region, pos, val)) dst = val;
            }
        };
        extractFieldString(text, "type", out.markupType);
        extractFieldString(text, "coordinateSystem", out.coordinateSystem);

        // Locate "controlPoints" array
        const std::string cpKey = "\"controlPoints\"";
        size_t cpPos = text.find(cpKey);
        if (cpPos == std::string::npos)
        {
            return out;
        }
        size_t arrOpen = text.find('[', cpPos + cpKey.size());
        if (arrOpen == std::string::npos) return out;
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
            const std::string objStr = text.substr(objOpen, objClose - objOpen + 1);
            NamedFiducial fid;
            extractFieldString(objStr, "label", fid.label);

            const std::string posKey = "\"position\"";
            size_t pPos = objStr.find(posKey);
            if (pPos != std::string::npos)
            {
                size_t pArrOpen = objStr.find('[', pPos + posKey.size());
                if (pArrOpen != std::string::npos)
                {
                    size_t pCur = pArrOpen + 1;
                    double x = 0.0, y = 0.0, z = 0.0;
                    bool okX = landmark_detail::parseJsonDouble(objStr, pCur, x);
                    landmark_detail::skipJsonWhitespace(objStr, pCur);
                    if (pCur < objStr.size() && objStr[pCur] == ',') ++pCur;
                    bool okY = landmark_detail::parseJsonDouble(objStr, pCur, y);
                    landmark_detail::skipJsonWhitespace(objStr, pCur);
                    if (pCur < objStr.size() && objStr[pCur] == ',') ++pCur;
                    bool okZ = landmark_detail::parseJsonDouble(objStr, pCur, z);
                    if (okX && okY && okZ)
                    {
                        fid.position = geometrycentral::Vector3{x, y, z};
                        out.controlPoints.push_back(std::move(fid));
                    }
                }
            }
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
        if (!out)
        {
            throw std::runtime_error("writeSlicerMrkJson: write error on " + filename);
        }
    }

    // Read a 3D Slicer legacy Markups CSV (.fcsv) file.
    inline std::vector<NamedFiducial> readSlicerFcsv(const std::string& filename)
    {
        std::ifstream in(filename);
        if (!in)
        {
            throw std::runtime_error("readSlicerFcsv: failed to open " + filename);
        }
        std::vector<NamedFiducial> out;
        std::string line;
        while (std::getline(in, line))
        {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            // Skip comments and blank lines
            size_t b = 0;
            while (b < line.size() && std::isspace(static_cast<unsigned char>(line[b]))) ++b;
            if (b >= line.size() || line[b] == '#') continue;

            std::vector<std::string> cols;
            std::stringstream ss(line);
            std::string cell;
            while (std::getline(ss, cell, ','))
            {
                cols.push_back(cell);
            }
            if (cols.size() < 4) continue;
            try
            {
                const double x = std::stod(cols[1]);
                const double y = std::stod(cols[2]);
                const double z = std::stod(cols[3]);
                std::string label = (cols.size() >= 12) ? cols[11] : cols[0];
                // Trim label
                size_t lb = 0;
                while (lb < label.size() && std::isspace(static_cast<unsigned char>(label[lb]))) ++lb;
                size_t le = label.size();
                while (le > lb && std::isspace(static_cast<unsigned char>(label[le - 1]))) --le;
                label = label.substr(lb, le - lb);
                out.push_back(NamedFiducial{label, geometrycentral::Vector3{x, y, z}});
            }
            catch (...)
            {
                continue;
            }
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
    // constraints on (meshA, meshB). For Slicer fiducials, matches by label first (when shared
    // labels exist), otherwise by order; for Slicer Curve/ClosedCurve markups, traces edge curves!
    inline std::vector<Landmark> loadLandmarksPairAuto(
        const std::string& pathA,
        const std::string& pathB,
        geometrycentral::surface::ManifoldSurfaceMesh& meshA,
        geometrycentral::surface::VertexPositionGeometry& geomA,
        geometrycentral::surface::ManifoldSurfaceMesh& meshB,
        geometrycentral::surface::VertexPositionGeometry& geomB,
        double weight = 1.0)
    {
        using namespace geometrycentral::surface;
        std::vector<Landmark> lms;

        const bool isMrkA = landmark_detail::endsWithLower(pathA, ".mrk.json") ||
                            landmark_detail::endsWithLower(pathA, ".json");
        const bool isMrkB = landmark_detail::endsWithLower(pathB, ".mrk.json") ||
                            landmark_detail::endsWithLower(pathB, ".json");
        const bool isFcsvA = landmark_detail::endsWithLower(pathA, ".fcsv");
        const bool isFcsvB = landmark_detail::endsWithLower(pathB, ".fcsv");

        if (isMrkA || isMrkB || isFcsvA || isFcsvB)
        {
            SlicerMarkupSet setA, setB;
            if (isMrkA) setA = readSlicerMrkJson(pathA);
            else if (isFcsvA) setA.controlPoints = readSlicerFcsv(pathA);
            else throw std::runtime_error("loadLandmarksPairAuto: mixed Slicer and non-Slicer landmark formats");

            if (isMrkB) setB = readSlicerMrkJson(pathB);
            else if (isFcsvB) setB.controlPoints = readSlicerFcsv(pathB);
            else throw std::runtime_error("loadLandmarksPairAuto: mixed Slicer and non-Slicer landmark formats");

            const std::string typeA = landmark_detail::toLowerTrim(setA.markupType);
            const std::string typeB = landmark_detail::toLowerTrim(setB.markupType);
            const bool isCurve = (typeA == "curve" || typeA == "closedcurve" ||
                                  typeB == "curve" || typeB == "closedcurve");
            const bool isClosedCurve = (typeA == "closedcurve" || typeB == "closedcurve");

            if (isCurve && setA.controlPoints.size() >= 2 && setB.controlPoints.size() >= 2)
            {
                std::vector<size_t> wpA, wpB;
                wpA.reserve(setA.controlPoints.size());
                wpB.reserve(setB.controlPoints.size());
                for (const auto& cp : setA.controlPoints) wpA.push_back(nearestVertexOnMesh(meshA, geomA, cp.position));
                for (const auto& cp : setB.controlPoints) wpB.push_back(nearestVertexOnMesh(meshB, geomB, cp.position));
                Landmark lm;
                lm.pt_A = traceVertexCurveOnMesh(meshA, geomA, wpA, isClosedCurve);
                lm.pt_B = traceVertexCurveOnMesh(meshB, geomB, wpB, isClosedCurve);
                lm.weight = weight;
                if (!lm.pt_A.empty() && !lm.pt_B.empty()) lms.push_back(std::move(lm));
                return lms;
            }

            // Match point fiducials by label first if any non-empty labels match across A and B
            std::unordered_map<std::string, size_t> labelToIdxB;
            for (size_t j = 0; j < setB.controlPoints.size(); ++j)
            {
                const std::string k = landmark_detail::toLowerTrim(setB.controlPoints[j].label);
                if (!k.empty() && labelToIdxB.find(k) == labelToIdxB.end())
                {
                    labelToIdxB[k] = j;
                }
            }
            size_t labelMatches = 0;
            for (const auto& cpA : setA.controlPoints)
            {
                const std::string k = landmark_detail::toLowerTrim(cpA.label);
                if (!k.empty() && labelToIdxB.count(k)) ++labelMatches;
            }

            if (labelMatches > 0)
            {
                for (const auto& cpA : setA.controlPoints)
                {
                    const std::string k = landmark_detail::toLowerTrim(cpA.label);
                    auto it = labelToIdxB.find(k);
                    if (it == labelToIdxB.end()) continue;
                    const size_t vA = nearestVertexOnMesh(meshA, geomA, cpA.position);
                    const size_t vB = nearestVertexOnMesh(meshB, geomB, setB.controlPoints[it->second].position);
                    lms.push_back(Landmark{{SurfacePoint(meshA.vertex(vA))}, {SurfacePoint(meshB.vertex(vB))}, weight});
                }
            }
            else
            {
                const size_t n = std::min(setA.controlPoints.size(), setB.controlPoints.size());
                for (size_t i = 0; i < n; ++i)
                {
                    const size_t vA = nearestVertexOnMesh(meshA, geomA, setA.controlPoints[i].position);
                    const size_t vB = nearestVertexOnMesh(meshB, geomB, setB.controlPoints[i].position);
                    lms.push_back(Landmark{{SurfacePoint(meshA.vertex(vA))}, {SurfacePoint(meshB.vertex(vB))}, weight});
                }
            }
            return lms;
        }

        // Legacy .pinned / vertex-index line format (1 index = point, 2+ indices = curve)
        std::ifstream inA(pathA);
        std::ifstream inB(pathB);
        if (!inA || !inB)
        {
            throw std::runtime_error("loadLandmarksPairAuto: failed to open pinned landmark files: " +
                                     pathA + " / " + pathB);
        }
        std::string lineA, lineB;
        while (std::getline(inA, lineA) && std::getline(inB, lineB))
        {
            std::istringstream ssA(lineA), ssB(lineB);
            std::vector<SurfacePoint> pA, pB;
            double idx = 0.0;
            while (ssA >> idx)
            {
                const size_t vi = static_cast<size_t>(std::llround(idx));
                if (vi < meshA.nVertices()) pA.emplace_back(meshA.vertex(vi));
            }
            while (ssB >> idx)
            {
                const size_t vi = static_cast<size_t>(std::llround(idx));
                if (vi < meshB.nVertices()) pB.emplace_back(meshB.vertex(vi));
            }
            if (!pA.empty() && !pB.empty())
            {
                lms.push_back(Landmark{std::move(pA), std::move(pB), weight});
            }
        }
        return lms;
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
