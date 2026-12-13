#pragma once

#include "geometrycentral/surface/embedded_geometry_interface.h"
#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/meshio.h"
#include "geometrycentral/surface/surface_mesh_factories.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <algorithm>
#include <bit>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace minimalmatching
{
    namespace detail
    {
        inline std::string toLowerCopy(std::string s)
        {
            std::transform(s.begin(), s.end(), s.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            return s;
        }

        inline std::string trimCopy(const std::string& s)
        {
            size_t b = 0;
            while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
            size_t e = s.size();
            while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
            return s.substr(b, e - b);
        }

        template <typename T>
        inline T fromBigEndian(T val)
        {
            if constexpr (std::endian::native == std::endian::big)
            {
                return val;
            }
            else
            {
                uint8_t bytes[sizeof(T)];
                std::memcpy(bytes, &val, sizeof(T));
                std::reverse(bytes, bytes + sizeof(T));
                T out{};
                std::memcpy(&out, bytes, sizeof(T));
                return out;
            }
        }

        template <typename T>
        inline T toBigEndian(T val)
        {
            return fromBigEndian(val);
        }

        inline bool readLineStripCR(std::istream& in, std::string& line)
        {
            if (!std::getline(in, line)) return false;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            return true;
        }

        inline void skipWhitespace(std::istream& in)
        {
            while (in && std::isspace(static_cast<unsigned char>(in.peek())))
            {
                in.get();
            }
        }
    } // namespace detail

    inline bool isVTKFilename(const std::string& filename)
    {
        const size_t dot = filename.find_last_of('.');
        if (dot == std::string::npos) return false;
        return detail::toLowerCopy(filename.substr(dot)) == ".vtk";
    }

    // What a mesh file says about itself, for callers that must reconcile it with other data
    // (e.g. Slicer fiducials, which may be stored in LPS or RAS).
    struct MeshFileInfo
    {
        std::string title;            // VTK title line, empty for non-VTK files
        std::string coordinateSystem; // "LPS", "RAS", or "" when the file does not say
        size_t filePointCount = 0;    // POINTS count in the file (0 for non-VTK)
    };

    namespace detail
    {
        // Extract the coordinate system from a legacy VTK title line such as
        // "3D Slicer output. SPACE=LPS". Case-insensitive; returns "LPS", "RAS", or "".
        inline std::string parseVTKSpaceToken(const std::string& title)
        {
            const std::string lower = toLowerCopy(title);
            const std::string key = "space";
            size_t pos = 0;
            while ((pos = lower.find(key, pos)) != std::string::npos)
            {
                const bool wordStart = (pos == 0) || !std::isalnum(static_cast<unsigned char>(lower[pos - 1]));
                size_t p = pos + key.size();
                while (p < lower.size() && (lower[p] == ' ' || lower[p] == '\t')) ++p;
                if (wordStart && p < lower.size() && lower[p] == '=')
                {
                    ++p;
                    while (p < lower.size() && (lower[p] == ' ' || lower[p] == '\t')) ++p;
                    const std::string token = lower.substr(p, 3);
                    const bool wordEnd =
                        (p + 3 >= lower.size()) || !std::isalnum(static_cast<unsigned char>(lower[p + 3]));
                    if (wordEnd && token == "lps") return "LPS";
                    if (wordEnd && token == "ras") return "RAS";
                }
                pos += key.size();
            }
            return "";
        }
    } // namespace detail

    // Read a legacy VTK PolyData (.vtk) file (BINARY big-endian or ASCII, float or double points,
    // POLYGONS with triangles or higher-degree polygons fan-triangulated) directly into
    // geometry-central ManifoldSurfaceMesh + VertexPositionGeometry.
    // If `info` is given it receives the title line, the SPACE=LPS|RAS token and the POINTS count.
    inline std::tuple<std::unique_ptr<geometrycentral::surface::ManifoldSurfaceMesh>,
                      std::unique_ptr<geometrycentral::surface::VertexPositionGeometry>>
    readVTKManifoldSurfaceMesh(const std::string& filename, MeshFileInfo* info = nullptr)
    {
        using namespace geometrycentral;
        using namespace geometrycentral::surface;

        if (info != nullptr) *info = MeshFileInfo{};

        std::ifstream in(filename, std::ios::binary);
        if (!in)
        {
            throw std::runtime_error("readVTKManifoldSurfaceMesh: failed to open file: " + filename);
        }

        std::string line;
        if (!detail::readLineStripCR(in, line) || line.rfind("# vtk DataFile", 0) != 0)
        {
            throw std::runtime_error("readVTKManifoldSurfaceMesh: invalid legacy VTK header in " + filename);
        }

        // Line 2: title / description
        if (!detail::readLineStripCR(in, line))
        {
            throw std::runtime_error("readVTKManifoldSurfaceMesh: unexpected EOF reading title in " + filename);
        }
        if (info != nullptr)
        {
            info->title = line;
            info->coordinateSystem = detail::parseVTKSpaceToken(line);
        }

        // Line 3: ASCII or BINARY
        std::string formatStr;
        while (detail::readLineStripCR(in, line))
        {
            formatStr = detail::toLowerCopy(detail::trimCopy(line));
            if (!formatStr.empty()) break;
        }
        bool isBinary = false;
        if (formatStr == "binary")
        {
            isBinary = true;
        }
        else if (formatStr == "ascii")
        {
            isBinary = false;
        }
        else
        {
            throw std::runtime_error("readVTKManifoldSurfaceMesh: expected ASCII or BINARY, got '" + formatStr +
                                     "' in " + filename);
        }

        // Line 4: DATASET POLYDATA
        std::string datasetLine;
        while (detail::readLineStripCR(in, line))
        {
            datasetLine = detail::trimCopy(line);
            if (!datasetLine.empty()) break;
        }
        {
            std::istringstream iss(datasetLine);
            std::string kw, dsType;
            iss >> kw >> dsType;
            if (detail::toLowerCopy(kw) != "dataset" || detail::toLowerCopy(dsType) != "polydata")
            {
                throw std::runtime_error("readVTKManifoldSurfaceMesh: only DATASET POLYDATA is supported (got '" +
                                         datasetLine + "') in " + filename);
            }
        }

        std::vector<Vector3> vertices;
        std::vector<std::vector<size_t>> faces;
        bool hasPoints = false;
        bool hasPolygons = false;

        auto skipBinaryIntSection = [&](size_t countInts) {
            in.seekg(static_cast<std::streamoff>(countInts * sizeof(int32_t)), std::ios::cur);
        };
        auto skipAsciiIntSection = [&](size_t countInts) {
            int64_t dummy = 0;
            for (size_t i = 0; i < countInts; ++i) in >> dummy;
        };

        while (in)
        {
            detail::skipWhitespace(in);
            if (!in || in.peek() == std::char_traits<char>::eof()) break;

            if (!detail::readLineStripCR(in, line)) break;
            std::string trimmed = detail::trimCopy(line);
            if (trimmed.empty()) continue;

            std::istringstream iss(trimmed);
            std::string keyword;
            iss >> keyword;
            std::string kwUpper = keyword;
            std::transform(kwUpper.begin(), kwUpper.end(), kwUpper.begin(),
                           [](unsigned char c) { return static_cast<char>(std::toupper(c)); });

            if (kwUpper == "POINTS")
            {
                size_t nPoints = 0;
                std::string dataType;
                iss >> nPoints >> dataType;
                dataType = detail::toLowerCopy(dataType);
                if (nPoints == 0)
                {
                    throw std::runtime_error("readVTKManifoldSurfaceMesh: POINTS count is zero in " + filename);
                }
                if (info != nullptr) info->filePointCount = nPoints;

                vertices.resize(nPoints);
                if (isBinary)
                {
                    if (dataType == "float")
                    {
                        std::vector<float> buf(3 * nPoints);
                        in.read(reinterpret_cast<char*>(buf.data()),
                                static_cast<std::streamsize>(buf.size() * sizeof(float)));
                        if (!in)
                        {
                            throw std::runtime_error("readVTKManifoldSurfaceMesh: truncated binary float POINTS in " +
                                                     filename);
                        }
                        for (size_t i = 0; i < nPoints; ++i)
                        {
                            float x = detail::fromBigEndian(buf[3 * i + 0]);
                            float y = detail::fromBigEndian(buf[3 * i + 1]);
                            float z = detail::fromBigEndian(buf[3 * i + 2]);
                            vertices[i] = Vector3{static_cast<double>(x), static_cast<double>(y), static_cast<double>(z)};
                        }
                    }
                    else if (dataType == "double")
                    {
                        std::vector<double> buf(3 * nPoints);
                        in.read(reinterpret_cast<char*>(buf.data()),
                                static_cast<std::streamsize>(buf.size() * sizeof(double)));
                        if (!in)
                        {
                            throw std::runtime_error("readVTKManifoldSurfaceMesh: truncated binary double POINTS in " +
                                                     filename);
                        }
                        for (size_t i = 0; i < nPoints; ++i)
                        {
                            double x = detail::fromBigEndian(buf[3 * i + 0]);
                            double y = detail::fromBigEndian(buf[3 * i + 1]);
                            double z = detail::fromBigEndian(buf[3 * i + 2]);
                            vertices[i] = Vector3{x, y, z};
                        }
                    }
                    else
                    {
                        throw std::runtime_error("readVTKManifoldSurfaceMesh: unsupported binary POINTS type '" +
                                                 dataType + "' in " + filename);
                    }
                }
                else
                {
                    for (size_t i = 0; i < nPoints; ++i)
                    {
                        double x = 0.0, y = 0.0, z = 0.0;
                        if (!(in >> x >> y >> z))
                        {
                            throw std::runtime_error("readVTKManifoldSurfaceMesh: truncated ASCII POINTS at vertex " +
                                                     std::to_string(i) + " in " + filename);
                        }
                        vertices[i] = Vector3{x, y, z};
                    }
                }
                hasPoints = true;
            }
            else if (kwUpper == "POLYGONS")
            {
                size_t nPolys = 0;
                size_t totalInts = 0;
                iss >> nPolys >> totalInts;

                // Detect VTK 5.1 OFFSETS/CONNECTIVITY sub-format vs standard legacy 4.2 flat int array
                std::streampos afterHeaderPos = in.tellg();
                bool isVtk51 = false;
                const int nextCh = in.peek();
                if (nextCh == 'O' || nextCh == 'o')
                {
                    std::string peekLine;
                    if (detail::readLineStripCR(in, peekLine))
                    {
                        std::istringstream pss(detail::trimCopy(peekLine));
                        std::string subKw;
                        pss >> subKw;
                        std::string subUp = subKw;
                        std::transform(subUp.begin(), subUp.end(), subUp.begin(),
                                       [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
                        if (subUp == "OFFSETS")
                        {
                            isVtk51 = true;
                            std::string offType;
                            pss >> offType;
                            offType = detail::toLowerCopy(offType);

                            // In VTK 5.1, nPolys is actually numOffsets (= numPolygons + 1) and totalInts is numConn
                            const size_t nOffsets = nPolys;
                            const size_t nConn = totalInts;
                            std::vector<int64_t> offsets(nOffsets);
                            if (isBinary)
                            {
                                if (offType == "vtktypeint64" || offType == "long" || offType == "long_long")
                                {
                                    in.read(reinterpret_cast<char*>(offsets.data()),
                                            static_cast<std::streamsize>(nOffsets * sizeof(int64_t)));
                                    for (auto& v : offsets) v = detail::fromBigEndian(v);
                                }
                                else
                                {
                                    std::vector<int32_t> tmp(nOffsets);
                                    in.read(reinterpret_cast<char*>(tmp.data()),
                                            static_cast<std::streamsize>(nOffsets * sizeof(int32_t)));
                                    for (size_t i = 0; i < nOffsets; ++i) offsets[i] = detail::fromBigEndian(tmp[i]);
                                }
                            }
                            else
                            {
                                for (size_t i = 0; i < nOffsets; ++i) in >> offsets[i];
                            }

                            detail::skipWhitespace(in);
                            std::string connHeader;
                            detail::readLineStripCR(in, connHeader);
                            std::istringstream css(detail::trimCopy(connHeader));
                            std::string connKw, connType;
                            css >> connKw >> connType;
                            connType = detail::toLowerCopy(connType);

                            std::vector<int64_t> conn(nConn);
                            if (isBinary)
                            {
                                if (connType == "vtktypeint64" || connType == "long" || connType == "long_long")
                                {
                                    in.read(reinterpret_cast<char*>(conn.data()),
                                            static_cast<std::streamsize>(nConn * sizeof(int64_t)));
                                    for (auto& v : conn) v = detail::fromBigEndian(v);
                                }
                                else
                                {
                                    std::vector<int32_t> tmp(nConn);
                                    in.read(reinterpret_cast<char*>(tmp.data()),
                                            static_cast<std::streamsize>(nConn * sizeof(int32_t)));
                                    for (size_t i = 0; i < nConn; ++i) conn[i] = detail::fromBigEndian(tmp[i]);
                                }
                            }
                            else
                            {
                                for (size_t i = 0; i < nConn; ++i) in >> conn[i];
                            }

                            faces.reserve(nOffsets > 0 ? nOffsets - 1 : 0);
                            for (size_t p = 0; p + 1 < nOffsets; ++p)
                            {
                                const size_t b = static_cast<size_t>(offsets[p]);
                                const size_t e = static_cast<size_t>(offsets[p + 1]);
                                if (e <= b + 2 || e > conn.size()) continue;
                                const size_t v0 = static_cast<size_t>(conn[b]);
                                for (size_t k = b + 1; k + 1 < e; ++k)
                                {
                                    faces.push_back({v0, static_cast<size_t>(conn[k]), static_cast<size_t>(conn[k + 1])});
                                }
                            }
                        }
                    }
                }

                if (!isVtk51)
                {
                    in.clear();
                    in.seekg(afterHeaderPos);

                    faces.reserve(nPolys);
                    if (isBinary)
                    {
                        std::vector<int32_t> buf(totalInts);
                        in.read(reinterpret_cast<char*>(buf.data()),
                                static_cast<std::streamsize>(buf.size() * sizeof(int32_t)));
                        if (!in)
                        {
                            throw std::runtime_error("readVTKManifoldSurfaceMesh: truncated binary POLYGONS in " +
                                                     filename);
                        }
                        size_t cursor = 0;
                        for (size_t p = 0; p < nPolys; ++p)
                        {
                            if (cursor >= totalInts)
                            {
                                throw std::runtime_error("readVTKManifoldSurfaceMesh: polygon buffer overrun in " +
                                                         filename);
                            }
                            const int32_t k = detail::fromBigEndian(buf[cursor++]);
                            if (k < 3 || cursor + static_cast<size_t>(k) > totalInts)
                            {
                                throw std::runtime_error("readVTKManifoldSurfaceMesh: invalid polygon degree " +
                                                         std::to_string(k) + " in " + filename);
                            }
                            const size_t v0 = static_cast<size_t>(detail::fromBigEndian(buf[cursor]));
                            for (int32_t t = 1; t + 1 < k; ++t)
                            {
                                const size_t v1 = static_cast<size_t>(detail::fromBigEndian(buf[cursor + static_cast<size_t>(t)]));
                                const size_t v2 = static_cast<size_t>(detail::fromBigEndian(buf[cursor + static_cast<size_t>(t + 1)]));
                                faces.push_back({v0, v1, v2});
                            }
                            cursor += static_cast<size_t>(k);
                        }
                    }
                    else
                    {
                        for (size_t p = 0; p < nPolys; ++p)
                        {
                            int32_t k = 0;
                            if (!(in >> k) || k < 3)
                            {
                                throw std::runtime_error("readVTKManifoldSurfaceMesh: invalid ASCII polygon at " +
                                                         std::to_string(p) + " in " + filename);
                            }
                            std::vector<size_t> poly(static_cast<size_t>(k));
                            for (int32_t t = 0; t < k; ++t)
                            {
                                int64_t idx = -1;
                                if (!(in >> idx) || idx < 0)
                                {
                                    throw std::runtime_error("readVTKManifoldSurfaceMesh: invalid vertex index in " +
                                                             filename);
                                }
                                poly[static_cast<size_t>(t)] = static_cast<size_t>(idx);
                            }
                            for (int32_t t = 1; t + 1 < k; ++t)
                            {
                                faces.push_back({poly[0], poly[static_cast<size_t>(t)], poly[static_cast<size_t>(t + 1)]});
                            }
                        }
                    }
                }
                hasPolygons = true;
            }
            else if (kwUpper == "VERTICES" || kwUpper == "LINES" || kwUpper == "TRIANGLE_STRIPS")
            {
                size_t nItems = 0, totalInts = 0;
                iss >> nItems >> totalInts;
                if (isBinary)
                    skipBinaryIntSection(totalInts);
                else
                    skipAsciiIntSection(totalInts);
            }
            else if (kwUpper == "POINT_DATA" || kwUpper == "CELL_DATA")
            {
                if (hasPoints && hasPolygons) break;
            }
            else if (kwUpper == "METADATA")
            {
                // Skip metadata lines until an empty line or next known section
                while (detail::readLineStripCR(in, line))
                {
                    if (detail::trimCopy(line).empty()) break;
                }
            }
        }

        if (!hasPoints || !hasPolygons || vertices.empty() || faces.empty())
        {
            throw std::runtime_error("readVTKManifoldSurfaceMesh: missing POINTS or POLYGONS in " + filename);
        }

        for (const auto& f : faces)
        {
            for (size_t idx : f)
            {
                if (idx >= vertices.size())
                {
                    throw std::runtime_error("readVTKManifoldSurfaceMesh: polygon vertex index out of range (" +
                                             std::to_string(idx) + " >= " + std::to_string(vertices.size()) + ")");
                }
            }
        }

        return makeManifoldSurfaceMeshAndGeometry(faces, vertices);
    }

    struct VTKScalarField
    {
        std::string name;
        std::vector<double> values; // size == nVertices
    };

    struct VTKVectorField
    {
        std::string name;
        std::vector<geometrycentral::Vector3> values; // size == nVertices
    };

    struct VTKPointData
    {
        std::vector<VTKScalarField> scalars;
        std::vector<VTKVectorField> vectors;
    };

    namespace detail
    {
        inline std::string sanitizeVTKFieldName(const std::string& raw)
        {
            std::string s = trimCopy(raw);
            if (s.empty()) return "field";
            for (char& c : s)
            {
                if (std::isspace(static_cast<unsigned char>(c))) c = '_';
            }
            return s;
        }
    } // namespace detail

    // Write a legacy VTK PolyData (.vtk) file in BINARY (big-endian) or ASCII format,
    // with optional POINT_DATA SCALARS and VECTORS arrays for immediate 3D Slicer / ParaView display.
    inline void writeVTKSurfaceMesh(geometrycentral::surface::SurfaceMesh& mesh,
                                    geometrycentral::surface::EmbeddedGeometryInterface& geometry,
                                    const std::string& filename,
                                    bool binary = true,
                                    bool writeDouble = false,
                                    const std::string& headerComment = "implicit-minimal-surfaces VTK output",
                                    const VTKPointData* pointData = nullptr)
    {
        using namespace geometrycentral;
        using namespace geometrycentral::surface;

        geometry.requireVertexPositions();
        auto vInd = mesh.getVertexIndices();

        const size_t nV = mesh.nVertices();
        const size_t nF = mesh.nFaces();
        size_t totalPolyInts = 0;
        for (Face f : mesh.faces())
        {
            totalPolyInts += 1 + f.degree();
        }

        std::ofstream out(filename, binary ? (std::ios::binary | std::ios::trunc) : std::ios::trunc);
        if (!out)
        {
            throw std::runtime_error("writeVTKSurfaceMesh: failed to open output file: " + filename);
        }

        out << "# vtk DataFile Version 4.2\n";
        out << headerComment << "\n";
        out << (binary ? "BINARY\n" : "ASCII\n");
        out << "DATASET POLYDATA\n";
        out << "POINTS " << nV << " " << (writeDouble ? "double" : "float") << "\n";

        if (binary)
        {
            if (writeDouble)
            {
                std::vector<double> buf;
                buf.reserve(3 * nV);
                for (Vertex v : mesh.vertices())
                {
                    const Vector3 p = geometry.vertexPositions[v];
                    buf.push_back(detail::toBigEndian(p.x));
                    buf.push_back(detail::toBigEndian(p.y));
                    buf.push_back(detail::toBigEndian(p.z));
                }
                out.write(reinterpret_cast<const char*>(buf.data()),
                          static_cast<std::streamsize>(buf.size() * sizeof(double)));
            }
            else
            {
                std::vector<float> buf;
                buf.reserve(3 * nV);
                for (Vertex v : mesh.vertices())
                {
                    const Vector3 p = geometry.vertexPositions[v];
                    buf.push_back(detail::toBigEndian(static_cast<float>(p.x)));
                    buf.push_back(detail::toBigEndian(static_cast<float>(p.y)));
                    buf.push_back(detail::toBigEndian(static_cast<float>(p.z)));
                }
                out.write(reinterpret_cast<const char*>(buf.data()),
                          static_cast<std::streamsize>(buf.size() * sizeof(float)));
            }
            out << "\n";
            out << "POLYGONS " << nF << " " << totalPolyInts << "\n";

            std::vector<int32_t> pbuf;
            pbuf.reserve(totalPolyInts);
            for (Face f : mesh.faces())
            {
                pbuf.push_back(detail::toBigEndian(static_cast<int32_t>(f.degree())));
                for (Vertex v : f.adjacentVertices())
                {
                    pbuf.push_back(detail::toBigEndian(static_cast<int32_t>(vInd[v])));
                }
            }
            out.write(reinterpret_cast<const char*>(pbuf.data()),
                      static_cast<std::streamsize>(pbuf.size() * sizeof(int32_t)));
            out << "\n";
        }
        else
        {
            out << std::setprecision(writeDouble ? 17 : 9);
            for (Vertex v : mesh.vertices())
            {
                const Vector3 p = geometry.vertexPositions[v];
                if (writeDouble)
                    out << p.x << " " << p.y << " " << p.z << "\n";
                else
                    out << static_cast<float>(p.x) << " " << static_cast<float>(p.y) << " "
                        << static_cast<float>(p.z) << "\n";
            }
            out << "POLYGONS " << nF << " " << totalPolyInts << "\n";
            for (Face f : mesh.faces())
            {
                out << f.degree();
                for (Vertex v : f.adjacentVertices())
                {
                    out << " " << vInd[v];
                }
                out << "\n";
            }
        }

        if (pointData != nullptr && (!pointData->scalars.empty() || !pointData->vectors.empty()))
        {
            // Verify field sizes before writing POINT_DATA section
            for (const auto& sf : pointData->scalars)
            {
                if (sf.values.size() != nV)
                {
                    throw std::runtime_error("writeVTKSurfaceMesh: scalar field '" + sf.name +
                                             "' size (" + std::to_string(sf.values.size()) +
                                             ") != nVertices (" + std::to_string(nV) + ")");
                }
            }
            for (const auto& vf : pointData->vectors)
            {
                if (vf.values.size() != nV)
                {
                    throw std::runtime_error("writeVTKSurfaceMesh: vector field '" + vf.name +
                                             "' size (" + std::to_string(vf.values.size()) +
                                             ") != nVertices (" + std::to_string(nV) + ")");
                }
            }

            const std::string typeStr = writeDouble ? "double" : "float";
            out << "POINT_DATA " << nV << "\n";

            // Build vertex index -> iteration order table (same order as POINTS)
            std::vector<size_t> orderedVertIdx;
            orderedVertIdx.reserve(nV);
            for (Vertex v : mesh.vertices()) orderedVertIdx.push_back(vInd[v]);

            for (const auto& sf : pointData->scalars)
            {
                out << "SCALARS " << detail::sanitizeVTKFieldName(sf.name) << " " << typeStr << " 1\n";
                out << "LOOKUP_TABLE default\n";
                if (binary)
                {
                    if (writeDouble)
                    {
                        std::vector<double> buf(nV);
                        for (size_t i = 0; i < nV; ++i)
                            buf[i] = detail::toBigEndian(sf.values[orderedVertIdx[i]]);
                        out.write(reinterpret_cast<const char*>(buf.data()),
                                  static_cast<std::streamsize>(buf.size() * sizeof(double)));
                    }
                    else
                    {
                        std::vector<float> buf(nV);
                        for (size_t i = 0; i < nV; ++i)
                            buf[i] = detail::toBigEndian(static_cast<float>(sf.values[orderedVertIdx[i]]));
                        out.write(reinterpret_cast<const char*>(buf.data()),
                                  static_cast<std::streamsize>(buf.size() * sizeof(float)));
                    }
                    out << "\n";
                }
                else
                {
                    out << std::setprecision(writeDouble ? 17 : 9);
                    for (size_t i = 0; i < nV; ++i)
                    {
                        if (writeDouble)
                            out << sf.values[orderedVertIdx[i]] << "\n";
                        else
                            out << static_cast<float>(sf.values[orderedVertIdx[i]]) << "\n";
                    }
                }
            }

            for (const auto& vf : pointData->vectors)
            {
                out << "VECTORS " << detail::sanitizeVTKFieldName(vf.name) << " " << typeStr << "\n";
                if (binary)
                {
                    if (writeDouble)
                    {
                        std::vector<double> buf(3 * nV);
                        for (size_t i = 0; i < nV; ++i)
                        {
                            const Vector3& vec = vf.values[orderedVertIdx[i]];
                            buf[3 * i + 0] = detail::toBigEndian(vec.x);
                            buf[3 * i + 1] = detail::toBigEndian(vec.y);
                            buf[3 * i + 2] = detail::toBigEndian(vec.z);
                        }
                        out.write(reinterpret_cast<const char*>(buf.data()),
                                  static_cast<std::streamsize>(buf.size() * sizeof(double)));
                    }
                    else
                    {
                        std::vector<float> buf(3 * nV);
                        for (size_t i = 0; i < nV; ++i)
                        {
                            const Vector3& vec = vf.values[orderedVertIdx[i]];
                            buf[3 * i + 0] = detail::toBigEndian(static_cast<float>(vec.x));
                            buf[3 * i + 1] = detail::toBigEndian(static_cast<float>(vec.y));
                            buf[3 * i + 2] = detail::toBigEndian(static_cast<float>(vec.z));
                        }
                        out.write(reinterpret_cast<const char*>(buf.data()),
                                  static_cast<std::streamsize>(buf.size() * sizeof(float)));
                    }
                    out << "\n";
                }
                else
                {
                    out << std::setprecision(writeDouble ? 17 : 9);
                    for (size_t i = 0; i < nV; ++i)
                    {
                        const Vector3& vec = vf.values[orderedVertIdx[i]];
                        if (writeDouble)
                            out << vec.x << " " << vec.y << " " << vec.z << "\n";
                        else
                            out << static_cast<float>(vec.x) << " " << static_cast<float>(vec.y)
                                << " " << static_cast<float>(vec.z) << "\n";
                    }
                }
            }
        }

        out.close();
        if (!out)
        {
            throw std::runtime_error("writeVTKSurfaceMesh: write error on " + filename);
        }
    }

    // Read POINT_DATA (SCALARS & VECTORS) arrays from a legacy VTK PolyData (.vtk) file (BINARY or ASCII).
    inline VTKPointData readVTKPointData(const std::string& filename)
    {
        using namespace geometrycentral;

        std::ifstream in(filename, std::ios::binary);
        if (!in)
        {
            throw std::runtime_error("readVTKPointData: failed to open file: " + filename);
        }

        std::string line;
        if (!detail::readLineStripCR(in, line) || line.rfind("# vtk DataFile", 0) != 0)
        {
            throw std::runtime_error("readVTKPointData: invalid legacy VTK header in " + filename);
        }
        if (!detail::readLineStripCR(in, line))
        {
            throw std::runtime_error("readVTKPointData: unexpected EOF in " + filename);
        }

        std::string formatStr;
        while (detail::readLineStripCR(in, line))
        {
            formatStr = detail::toLowerCopy(detail::trimCopy(line));
            if (!formatStr.empty()) break;
        }
        const bool isBinary = (formatStr == "binary");
        if (!isBinary && formatStr != "ascii")
        {
            throw std::runtime_error("readVTKPointData: expected ASCII or BINARY in " + filename);
        }

        // Skip DATASET line
        while (detail::readLineStripCR(in, line))
        {
            if (!detail::trimCopy(line).empty()) break;
        }

        auto skipBinaryBytes = [&](size_t nBytes) {
            in.seekg(static_cast<std::streamoff>(nBytes), std::ios::cur);
        };
        auto skipAsciiNumbers = [&](size_t count) {
            double dummy = 0.0;
            for (size_t i = 0; i < count; ++i) in >> dummy;
        };
        auto readScalarsPayload = [&](size_t count, const std::string& dtype) -> std::vector<double> {
            std::vector<double> out(count, 0.0);
            if (isBinary)
            {
                if (dtype == "double")
                {
                    std::vector<double> buf(count);
                    in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(count * sizeof(double)));
                    if (!in) throw std::runtime_error("readVTKPointData: truncated binary double payload in " + filename);
                    for (size_t i = 0; i < count; ++i) out[i] = detail::fromBigEndian(buf[i]);
                }
                else if (dtype == "float")
                {
                    std::vector<float> buf(count);
                    in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(count * sizeof(float)));
                    if (!in) throw std::runtime_error("readVTKPointData: truncated binary float payload in " + filename);
                    for (size_t i = 0; i < count; ++i) out[i] = static_cast<double>(detail::fromBigEndian(buf[i]));
                }
                else
                {
                    throw std::runtime_error("readVTKPointData: unsupported binary type '" + dtype + "' in " + filename);
                }
            }
            else
            {
                for (size_t i = 0; i < count; ++i)
                {
                    if (!(in >> out[i]))
                        throw std::runtime_error("readVTKPointData: truncated ASCII payload in " + filename);
                }
            }
            return out;
        };

        VTKPointData result;
        bool inPointData = false;
        size_t nPointData = 0;

        while (in)
        {
            detail::skipWhitespace(in);
            if (!in || in.peek() == std::char_traits<char>::eof()) break;

            if (!detail::readLineStripCR(in, line)) break;
            std::string trimmed = detail::trimCopy(line);
            if (trimmed.empty()) continue;

            std::istringstream iss(trimmed);
            std::string kw;
            iss >> kw;
            std::string kwUp = kw;
            std::transform(kwUp.begin(), kwUp.end(), kwUp.begin(),
                           [](unsigned char c) { return static_cast<char>(std::toupper(c)); });

            if (!inPointData)
            {
                if (kwUp == "POINTS")
                {
                    size_t nP = 0;
                    std::string dt;
                    iss >> nP >> dt;
                    dt = detail::toLowerCopy(dt);
                    if (isBinary) skipBinaryBytes(3 * nP * (dt == "double" ? sizeof(double) : sizeof(float)));
                    else skipAsciiNumbers(3 * nP);
                }
                else if (kwUp == "POLYGONS" || kwUp == "VERTICES" || kwUp == "LINES" || kwUp == "TRIANGLE_STRIPS")
                {
                    size_t nItems = 0, totalInts = 0;
                    iss >> nItems >> totalInts;
                    if (kwUp == "POLYGONS" && (in.peek() == 'O' || in.peek() == 'o'))
                    {
                        std::streampos pos = in.tellg();
                        std::string peekLine;
                        if (detail::readLineStripCR(in, peekLine) &&
                            detail::toLowerCopy(detail::trimCopy(peekLine)).rfind("offsets", 0) == 0)
                        {
                            std::istringstream oss(detail::trimCopy(peekLine));
                            std::string oKw, oType;
                            oss >> oKw >> oType;
                            oType = detail::toLowerCopy(oType);
                            size_t elemSz = (oType == "vtktypeint64" || oType == "long" || oType == "long_long") ? 8 : 4;
                            if (isBinary) skipBinaryBytes(nItems * elemSz);
                            else skipAsciiNumbers(nItems);
                            detail::skipWhitespace(in);
                            std::string connLine;
                            detail::readLineStripCR(in, connLine);
                            std::istringstream css(detail::trimCopy(connLine));
                            std::string cKw, cType;
                            css >> cKw >> cType;
                            cType = detail::toLowerCopy(cType);
                            size_t cSz = (cType == "vtktypeint64" || cType == "long" || cType == "long_long") ? 8 : 4;
                            if (isBinary) skipBinaryBytes(totalInts * cSz);
                            else skipAsciiNumbers(totalInts);
                            continue;
                        }
                        in.clear();
                        in.seekg(pos);
                    }
                    if (isBinary) skipBinaryBytes(totalInts * sizeof(int32_t));
                    else skipAsciiNumbers(totalInts);
                }
                else if (kwUp == "METADATA")
                {
                    while (detail::readLineStripCR(in, line))
                    {
                        if (detail::trimCopy(line).empty()) break;
                    }
                }
                else if (kwUp == "POINT_DATA")
                {
                    iss >> nPointData;
                    inPointData = true;
                }
                else if (kwUp == "CELL_DATA")
                {
                    break;
                }
            }
            else
            {
                if (kwUp == "CELL_DATA")
                {
                    break;
                }
                else if (kwUp == "SCALARS")
                {
                    std::string name, dtype;
                    int numComp = 1;
                    iss >> name >> dtype;
                    if (!(iss >> numComp)) numComp = 1;
                    dtype = detail::toLowerCopy(dtype);

                    // Consume LOOKUP_TABLE line immediately preceding payload
                    std::string lutLine;
                    while (detail::readLineStripCR(in, lutLine))
                    {
                        if (!detail::trimCopy(lutLine).empty()) break;
                    }
                    std::vector<double> vals = readScalarsPayload(nPointData * static_cast<size_t>(std::max(1, numComp)), dtype);
                    if (numComp == 1)
                    {
                        result.scalars.push_back(VTKScalarField{name, std::move(vals)});
                    }
                }
                else if (kwUp == "VECTORS" || kwUp == "NORMALS")
                {
                    std::string name, dtype;
                    iss >> name >> dtype;
                    dtype = detail::toLowerCopy(dtype);
                    std::vector<double> raw = readScalarsPayload(3 * nPointData, dtype);
                    if (kwUp == "VECTORS")
                    {
                        VTKVectorField vf;
                        vf.name = name;
                        vf.values.resize(nPointData);
                        for (size_t i = 0; i < nPointData; ++i)
                        {
                            vf.values[i] = Vector3{raw[3 * i + 0], raw[3 * i + 1], raw[3 * i + 2]};
                        }
                        result.vectors.push_back(std::move(vf));
                    }
                }
            }
        }
        return result;
    }

    inline std::tuple<std::unique_ptr<geometrycentral::surface::ManifoldSurfaceMesh>,
                      std::unique_ptr<geometrycentral::surface::VertexPositionGeometry>>
    readManifoldSurfaceMeshAuto(const std::string& filename, MeshFileInfo* info = nullptr)
    {
        if (info != nullptr) *info = MeshFileInfo{};
        if (isVTKFilename(filename))
        {
            return readVTKManifoldSurfaceMesh(filename, info);
        }
        return geometrycentral::surface::readManifoldSurfaceMesh(filename);
    }

    inline void writeSurfaceMeshAuto(geometrycentral::surface::SurfaceMesh& mesh,
                                     geometrycentral::surface::EmbeddedGeometryInterface& geometry,
                                     const std::string& filename,
                                     bool binaryVtk = true,
                                     bool doubleVtk = false,
                                     const VTKPointData* pointData = nullptr)
    {
        if (isVTKFilename(filename))
        {
            writeVTKSurfaceMesh(mesh, geometry, filename, binaryVtk, doubleVtk,
                                "implicit-minimal-surfaces VTK output", pointData);
            return;
        }
        geometrycentral::surface::writeSurfaceMesh(mesh, geometry, filename);
    }
} // namespace minimalmatching
