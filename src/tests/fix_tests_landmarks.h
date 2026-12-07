#pragma once

// Regression tests for landmark loading (utilities/landmark_io.h) and for the coordinate-system
// information reported by the mesh reader (utilities/vtk_io.h).
//
// Each check prints one line, "[FIX.LMxx] what: PASS | key=value", and runFixTestsLandmarks()
// returns false if any check fails. The numbers follow the behaviours they cover:
//   LM1 coordinate system, LM2 unplaced points, LM3 snap distance, LM4 pairing,
//   LM5 .pinned index remapping, LM6 .fcsv rows, LM7 mesh file information.

#include "tests/synthetic_meshes.h"
#include "utilities/landmark_io.h"
#include "utilities/vtk_io.h"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

namespace minimalmatching
{
    namespace fix_tests_landmarks_detail
    {
        // A uniquely named folder under the system temporary directory, removed when the tests
        // end, however they end.
        struct TempDir
        {
            std::filesystem::path path;

            TempDir()
            {
                std::random_device rd;
                const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
                path = std::filesystem::temp_directory_path() /
                       ("ims_fix_tests_landmarks_" + std::to_string(stamp) + "_" + std::to_string(rd()));
                std::filesystem::create_directories(path);
            }
            ~TempDir()
            {
                std::error_code ec;
                std::filesystem::remove_all(path, ec);
            }
            TempDir(const TempDir&) = delete;
            TempDir& operator=(const TempDir&) = delete;

            std::string file(const std::string& name) const { return (path / name).string(); }
        };

        // A unit-area icosphere (162 vertices) moved away from the origin, so that negating x and
        // y puts a point far from the mesh instead of onto another part of it.
        inline testing::SyntheticMesh makeOffsetSphere(const geometrycentral::Vector3& offset)
        {
            testing::SyntheticMesh m = testing::makeIcosphere(2);
            for (geometrycentral::surface::Vertex v : m.mesh->vertices())
            {
                m.geom->vertexPositions[v] += offset;
            }
            m.geom->refreshQuantities();
            return m;
        }

        inline geometrycentral::Vector3 vertexPosition(const testing::SyntheticMesh& m, size_t index)
        {
            return m.geom->vertexPositions[m.mesh->vertex(index)];
        }

        inline geometrycentral::Vector3 negateXY(const geometrycentral::Vector3& p)
        {
            return geometrycentral::Vector3{-p.x, -p.y, p.z};
        }

        inline void writeText(const std::string& path, const std::string& text)
        {
            std::ofstream out(path);
            out << text;
        }

        // One control point as 3D Slicer stores it. status is "defined", "undefined" or "missing".
        struct SlicerPoint
        {
            std::string label;
            geometrycentral::Vector3 position{0.0, 0.0, 0.0};
            std::string status = "defined";
            bool writeStatus = true; // false: leave the "positionStatus" key out of a .mrk.json
        };

        // A .mrk.json in the layout 3D Slicer writes, including the keys this code does not use.
        // An "undefined" point gets "position": "" followed by an orientation array, as in Slicer.
        // Pass coordinateSystem "" to leave that key out.
        inline std::string slicerMrkJson(const std::vector<SlicerPoint>& points, const std::string& coordinateSystem)
        {
            std::ostringstream s;
            s << std::setprecision(17);
            s << "{\n";
            s << "    \"@schema\": \"https://raw.githubusercontent.com/slicer/slicer/master/Modules/Loadable/Markups/"
                 "Resources/Schema/markups-schema-v1.0.3.json#\",\n";
            s << "    \"markups\": [\n";
            s << "        {\n";
            s << "            \"type\": \"Fiducial\",\n";
            if (!coordinateSystem.empty())
            {
                s << "            \"coordinateSystem\": \"" << coordinateSystem << "\",\n";
            }
            s << "            \"coordinateUnits\": \"mm\",\n";
            s << "            \"locked\": false,\n";
            s << "            \"fixedNumberOfControlPoints\": false,\n";
            s << "            \"labelFormat\": \"%N-%d\",\n";
            s << "            \"lastUsedControlPointNumber\": " << points.size() << ",\n";
            s << "            \"controlPoints\": [\n";
            for (size_t i = 0; i < points.size(); ++i)
            {
                const SlicerPoint& pt = points[i];
                s << "                {\n";
                s << "                    \"id\": \"" << (i + 1) << "\",\n";
                s << "                    \"label\": \"" << pt.label << "\",\n";
                s << "                    \"description\": \"\",\n";
                s << "                    \"associatedNodeID\": \"\",\n";
                if (pt.status == "undefined")
                {
                    s << "                    \"position\": \"\",\n";
                }
                else
                {
                    s << "                    \"position\": [" << pt.position.x << ", " << pt.position.y << ", "
                      << pt.position.z << "],\n";
                }
                s << "                    \"orientation\": [-1.0, -0.0, -0.0, -0.0, -1.0, -0.0, 0.0, 0.0, 1.0],\n";
                s << "                    \"selected\": true,\n";
                s << "                    \"locked\": false,\n";
                s << "                    \"visibility\": true";
                if (pt.writeStatus)
                {
                    s << ",\n                    \"positionStatus\": \"" << pt.status << "\"";
                }
                s << "\n";
                s << "                }" << ((i + 1 < points.size()) ? "," : "") << "\n";
            }
            s << "            ],\n";
            s << "            \"measurements\": [],\n";
            s << "            \"display\": {\n";
            s << "                \"visibility\": true,\n";
            s << "                \"color\": [0.4, 1.0, 1.0]\n";
            s << "            }\n";
            s << "        }\n";
            s << "    ]\n";
            s << "}\n";
            return s.str();
        }

        // Quote a CSV field the way 3D Slicer does: only if it holds a comma or a quote.
        inline std::string csvField(const std::string& text)
        {
            if (text.find(',') == std::string::npos && text.find('"') == std::string::npos) return text;
            std::string quoted = "\"";
            for (char c : text)
            {
                if (c == '"') quoted += "\"\"";
                else quoted += c;
            }
            quoted += "\"";
            return quoted;
        }

        // An .fcsv in the layout 3D Slicer writes (16 columns; column 14 is the position status,
        // 2 = defined). systemHeader is the text after "# CoordinateSystem = "; pass "" to leave
        // that header line out.
        inline std::string slicerFcsv(const std::vector<SlicerPoint>& points, const std::string& systemHeader)
        {
            std::ostringstream s;
            s << std::setprecision(17);
            s << "# Markups fiducial file version = 5.6\n";
            if (!systemHeader.empty()) s << "# CoordinateSystem = " << systemHeader << "\n";
            s << "# columns = id,x,y,z,ow,ox,oy,oz,vis,sel,lock,label,desc,associatedNodeID\n";
            for (size_t i = 0; i < points.size(); ++i)
            {
                const SlicerPoint& pt = points[i];
                const int statusCode = (pt.status == "defined") ? 2 : ((pt.status == "missing") ? 3 : 0);
                s << (i + 1) << "," << pt.position.x << "," << pt.position.y << "," << pt.position.z
                  << ",0,0,0,1,1,1,0," << csvField(pt.label) << ",,," << statusCode << ",0\n";
            }
            return s.str();
        }

        // Control points labelled labels[k] at the positions of vertices[k] of a mesh. With
        // flipXY the stored coordinates are those of the other coordinate system (x and y negated).
        inline std::vector<SlicerPoint> pointsOnVertices(const testing::SyntheticMesh& m,
                                                         const std::vector<size_t>& vertices,
                                                         const std::vector<std::string>& labels,
                                                         bool flipXY = false)
        {
            std::vector<SlicerPoint> points;
            for (size_t k = 0; k < vertices.size(); ++k)
            {
                SlicerPoint pt;
                pt.label = labels[k];
                pt.position = vertexPosition(m, vertices[k]);
                if (flipXY) pt.position = negateXY(pt.position);
                points.push_back(pt);
            }
            return points;
        }

        inline std::vector<NamedFiducial> toFiducials(const std::vector<SlicerPoint>& points)
        {
            std::vector<NamedFiducial> fids;
            for (const SlicerPoint& pt : points)
            {
                NamedFiducial fid;
                fid.label = pt.label;
                fid.position = pt.position;
                fids.push_back(fid);
            }
            return fids;
        }

        // True if `lms` are point landmarks on exactly the vertex pairs (vA[k], vB[k]), in order.
        inline bool samePairs(const std::vector<Landmark>& lms,
                              const std::vector<size_t>& vA,
                              const std::vector<size_t>& vB)
        {
            if (lms.size() != vA.size() || vA.size() != vB.size()) return false;
            for (size_t k = 0; k < lms.size(); ++k)
            {
                if (lms[k].pt_A.size() != 1 || lms[k].pt_B.size() != 1) return false;
                if (lms[k].pt_A[0].vertex.getIndex() != vA[k]) return false;
                if (lms[k].pt_B[0].vertex.getIndex() != vB[k]) return false;
            }
            return true;
        }

        // Runs fn and tells whether it threw; `message` receives what() or is cleared.
        inline bool throwsWith(const std::function<void()>& fn, std::string& message)
        {
            message.clear();
            try
            {
                fn();
            }
            catch (const std::exception& e)
            {
                message = e.what();
                return true;
            }
            return false;
        }

        inline bool contains(const std::string& text, const std::string& part)
        {
            return text.find(part) != std::string::npos;
        }

        inline bool anyContains(const std::vector<std::string>& texts, const std::string& part)
        {
            for (const std::string& t : texts)
            {
                if (contains(t, part)) return true;
            }
            return false;
        }
    } // namespace fix_tests_landmarks_detail

    inline bool runFixTestsLandmarks()
    {
        namespace ft = fix_tests_landmarks_detail;
        using geometrycentral::Vector3;

        bool allPass = true;
        ft::TempDir tmp;

        // Two spheres placed away from the origin and from each other
        testing::SyntheticMesh sphereA = ft::makeOffsetSphere(Vector3{3.0, 2.0, 1.0});
        testing::SyntheticMesh sphereB = ft::makeOffsetSphere(Vector3{-2.5, 4.0, 0.5});
        geometrycentral::surface::ManifoldSurfaceMesh& meshA = *sphereA.mesh;
        geometrycentral::surface::VertexPositionGeometry& geomA = *sphereA.geom;
        geometrycentral::surface::ManifoldSurfaceMesh& meshB = *sphereB.mesh;
        geometrycentral::surface::VertexPositionGeometry& geomB = *sphereB.geom;

        // Corresponding vertices used as landmarks throughout
        const std::vector<size_t> vA = {0, 17, 40, 77, 120};
        const std::vector<size_t> vB = {3, 21, 50, 90, 130};
        const std::vector<std::string> names = {"Pt-1", "Pt-2", "Pt-3", "Pt-4", "Pt-5"};
        const std::vector<size_t> vA3(vA.begin(), vA.begin() + 3);
        const std::vector<size_t> vB3(vB.begin(), vB.begin() + 3);

        auto load = [&](const std::string& pathA, const std::string& pathB, const LandmarkLoadOptions& opts,
                        LandmarkLoadReport* report) {
            return loadLandmarksPairAuto(pathA, pathB, meshA, geomA, meshB, geomB, 1.0, opts, report);
        };

        // Runs one check, prints its line, and records failure. An exception the check did not
        // expect counts as a failure.
        auto run = [&](const std::string& tag, const std::string& what,
                       const std::function<bool(std::ostringstream&)>& body) {
            bool pass = false;
            std::ostringstream details;
            try
            {
                pass = body(details);
            }
            catch (const std::exception& e)
            {
                pass = false;
                details << "unexpected exception: " << e.what();
            }
            std::cout << tag << " " << what << ": " << (pass ? "PASS" : "FAIL") << " | " << details.str()
                      << std::endl;
            allPass = allPass && pass;
        };

        // ---------------------------------------------------------------- LM1: coordinate system
        run("[FIX.LM1a]", "Same fiducials stored as LPS and as RAS (.mrk.json) snap to the same vertices",
            [&](std::ostringstream& d) {
                const std::string aLps = tmp.file("lm1a_a_lps.mrk.json"), aRas = tmp.file("lm1a_a_ras.mrk.json");
                const std::string bLps = tmp.file("lm1a_b_lps.mrk.json"), bRas = tmp.file("lm1a_b_ras.mrk.json");
                writeSlicerMrkJson(aLps, ft::toFiducials(ft::pointsOnVertices(sphereA, vA, names)), "Fiducial", "LPS");
                writeSlicerMrkJson(aRas, ft::toFiducials(ft::pointsOnVertices(sphereA, vA, names, true)), "Fiducial", "RAS");
                writeSlicerMrkJson(bLps, ft::toFiducials(ft::pointsOnVertices(sphereB, vB, names)), "Fiducial", "LPS");
                writeSlicerMrkJson(bRas, ft::toFiducials(ft::pointsOnVertices(sphereB, vB, names, true)), "Fiducial", "RAS");

                LandmarkLoadReport repLps, repRas, repMixed;
                const auto lmsLps = load(aLps, bLps, LandmarkLoadOptions{}, &repLps);
                const auto lmsRas = load(aRas, bRas, LandmarkLoadOptions{}, &repRas);
                const auto lmsMixed = load(aRas, bLps, LandmarkLoadOptions{}, &repMixed);

                const bool sameVertices =
                    ft::samePairs(lmsLps, vA, vB) && ft::samePairs(lmsRas, vA, vB) && ft::samePairs(lmsMixed, vA, vB);
                const bool reportOk = !repLps.convertedA && !repLps.convertedB && repRas.convertedA &&
                                      repRas.convertedB && repMixed.convertedA && !repMixed.convertedB &&
                                      repLps.coordinateSystemA == "LPS" && repRas.coordinateSystemA == "RAS" &&
                                      repRas.coordinateSystemB == "RAS" && repRas.format == "mrk.json" &&
                                      repRas.pairing == "label" && repRas.nLoaded == vA.size();
                d << "lps=" << lmsLps.size() << ", ras=" << lmsRas.size() << ", mixed=" << lmsMixed.size()
                  << ", sameVertices=" << sameVertices << ", convertedRas=" << repRas.convertedA << "/"
                  << repRas.convertedB << ", report=" << (reportOk ? "OK" : "FAIL");
                return sameVertices && reportOk;
            });

        run("[FIX.LM1b]", "Same fiducials stored as LPS, RAS and numeric codes 1 / 0 (.fcsv) snap to the same vertices",
            [&](std::ostringstream& d) {
                const auto ptsALps = ft::pointsOnVertices(sphereA, vA, names);
                const auto ptsARas = ft::pointsOnVertices(sphereA, vA, names, true);
                const auto ptsBLps = ft::pointsOnVertices(sphereB, vB, names);
                const auto ptsBRas = ft::pointsOnVertices(sphereB, vB, names, true);

                // Written by this project's writer, which states the system by name
                const std::string aRas = tmp.file("lm1b_a_ras.fcsv"), bRas = tmp.file("lm1b_b_ras.fcsv");
                writeSlicerFcsv(aRas, ft::toFiducials(ptsARas), "RAS");
                writeSlicerFcsv(bRas, ft::toFiducials(ptsBRas), "RAS");
                // Old Slicer versions state it by number: 0 = RAS, 1 = LPS
                const std::string aCode0 = tmp.file("lm1b_a_code0.fcsv"), bCode0 = tmp.file("lm1b_b_code0.fcsv");
                const std::string aCode1 = tmp.file("lm1b_a_code1.fcsv"), bCode1 = tmp.file("lm1b_b_code1.fcsv");
                ft::writeText(aCode0, ft::slicerFcsv(ptsARas, "0"));
                ft::writeText(bCode0, ft::slicerFcsv(ptsBRas, "0"));
                ft::writeText(aCode1, ft::slicerFcsv(ptsALps, "1"));
                ft::writeText(bCode1, ft::slicerFcsv(ptsBLps, "1"));

                LandmarkLoadReport repRas, repCode0, repCode1;
                const auto lmsRas = load(aRas, bRas, LandmarkLoadOptions{}, &repRas);
                const auto lmsCode0 = load(aCode0, bCode0, LandmarkLoadOptions{}, &repCode0);
                const auto lmsCode1 = load(aCode1, bCode1, LandmarkLoadOptions{}, &repCode1);

                const bool sameVertices =
                    ft::samePairs(lmsRas, vA, vB) && ft::samePairs(lmsCode0, vA, vB) && ft::samePairs(lmsCode1, vA, vB);
                const bool reportOk = repRas.convertedA && repRas.convertedB && repRas.coordinateSystemA == "RAS" &&
                                      repCode0.convertedA && repCode0.convertedB &&
                                      repCode0.coordinateSystemA == "RAS" && !repCode1.convertedA &&
                                      !repCode1.convertedB && repCode1.coordinateSystemA == "LPS" &&
                                      repCode0.format == "fcsv";
                d << "ras=" << lmsRas.size() << ", code0=" << lmsCode0.size() << ", code1=" << lmsCode1.size()
                  << ", sameVertices=" << sameVertices << ", statedCode0=" << repCode0.coordinateSystemA
                  << ", statedCode1=" << repCode1.coordinateSystemA << ", report=" << (reportOk ? "OK" : "FAIL");
                return sameVertices && reportOk;
            });

        run("[FIX.LM1c]", "A file that states no system is assumed to match the mesh (warning); an RAS mesh converts an LPS file",
            [&](std::ostringstream& d) {
                // No "# CoordinateSystem" line, coordinates in the mesh's own system
                const std::string aNone = tmp.file("lm1c_a_none.fcsv"), bNone = tmp.file("lm1c_b_none.fcsv");
                ft::writeText(aNone, ft::slicerFcsv(ft::pointsOnVertices(sphereA, vA, names), ""));
                ft::writeText(bNone, ft::slicerFcsv(ft::pointsOnVertices(sphereB, vB, names), ""));
                LandmarkLoadReport repNone;
                const auto lmsNone = load(aNone, bNone, LandmarkLoadOptions{}, &repNone);
                const bool noneOk = ft::samePairs(lmsNone, vA, vB) && repNone.coordinateSystemA.empty() &&
                                    repNone.coordinateSystemB.empty() && !repNone.convertedA && !repNone.convertedB &&
                                    ft::anyContains(repNone.warnings, "does not state a coordinate system");

                // Mesh A declared RAS; the file says LPS and therefore holds x and y negated
                const std::string aLps = tmp.file("lm1c_a_lps.mrk.json"), bLps = tmp.file("lm1c_b_lps.mrk.json");
                ft::writeText(aLps, ft::slicerMrkJson(ft::pointsOnVertices(sphereA, vA, names, true), "LPS"));
                ft::writeText(bLps, ft::slicerMrkJson(ft::pointsOnVertices(sphereB, vB, names), "LPS"));
                LandmarkLoadOptions rasMeshA;
                rasMeshA.meshCoordinateSystemA = "RAS";
                LandmarkLoadReport repRasMesh;
                const auto lmsRasMesh = load(aLps, bLps, rasMeshA, &repRasMesh);
                const bool rasMeshOk =
                    ft::samePairs(lmsRasMesh, vA, vB) && repRasMesh.convertedA && !repRasMesh.convertedB;

                d << "unstated=" << lmsNone.size() << " (warnings=" << repNone.warnings.size() << ", "
                  << (noneOk ? "OK" : "FAIL") << "), rasMesh=" << lmsRasMesh.size() << " (convertedA="
                  << repRasMesh.convertedA << ", " << (rasMeshOk ? "OK" : "FAIL") << ")";
                return noneOk && rasMeshOk;
            });

        // ---------------------------------------------------------------- LM2: unplaced points
        run("[FIX.LM2a]", "An unplaced control point (\"position\": \"\" then an orientation array) is skipped, not made a landmark",
            [&](std::ostringstream& d) {
                const std::vector<size_t> vA4(vA.begin(), vA.begin() + 4), vB4(vB.begin(), vB.begin() + 4);
                const std::vector<std::string> labelsF = {"F-1", "F-2", "F-3", "F-4"};
                const std::vector<std::string> labelsG = {"G-1", "G-2", "G-3", "G-4"};
                std::vector<ft::SlicerPoint> ptsA = ft::pointsOnVertices(sphereA, vA4, labelsF);
                ptsA[1].status = "undefined"; // written as "position": ""
                const std::string aPath = tmp.file("lm2a_a.mrk.json");
                const std::string bSame = tmp.file("lm2a_b_same_labels.mrk.json");
                const std::string bOther = tmp.file("lm2a_b_other_labels.mrk.json");
                ft::writeText(aPath, ft::slicerMrkJson(ptsA, "LPS"));
                ft::writeText(bSame, ft::slicerMrkJson(ft::pointsOnVertices(sphereB, vB4, labelsF), "LPS"));
                ft::writeText(bOther, ft::slicerMrkJson(ft::pointsOnVertices(sphereB, vB4, labelsG), "LPS"));

                // The second pair must disappear and the others must keep their partners,
                // whether the files are paired by label or by order
                const std::vector<size_t> expectA = {vA[0], vA[2], vA[3]};
                const std::vector<size_t> expectB = {vB[0], vB[2], vB[3]};
                LandmarkLoadReport repLabel, repOrder;
                const auto lmsLabel = load(aPath, bSame, LandmarkLoadOptions{}, &repLabel);
                const auto lmsOrder = load(aPath, bOther, LandmarkLoadOptions{}, &repOrder);
                const bool labelOk = ft::samePairs(lmsLabel, expectA, expectB) && repLabel.pairing == "label" &&
                                     repLabel.skippedUndefinedA == 1 && repLabel.skippedUndefinedB == 0;
                const bool orderOk = ft::samePairs(lmsOrder, expectA, expectB) && repOrder.pairing == "order" &&
                                     repOrder.skippedUndefinedA == 1;

                // The same file without any "positionStatus" key: only the "" in place of the
                // position array says that the point is unplaced
                std::vector<ft::SlicerPoint> ptsNoStatus = ptsA;
                for (ft::SlicerPoint& pt : ptsNoStatus) pt.writeStatus = false;
                const std::string aNoStatus = tmp.file("lm2a_a_no_status.mrk.json");
                ft::writeText(aNoStatus, ft::slicerMrkJson(ptsNoStatus, "LPS"));
                LandmarkLoadReport repNoStatus;
                const auto lmsNoStatus = load(aNoStatus, bSame, LandmarkLoadOptions{}, &repNoStatus);
                const bool noStatusOk =
                    ft::samePairs(lmsNoStatus, expectA, expectB) && repNoStatus.skippedUndefinedA == 1;

                d << "byLabel=" << lmsLabel.size() << "/3 (" << (labelOk ? "OK" : "FAIL") << "), byOrder="
                  << lmsOrder.size() << "/3 (" << (orderOk ? "OK" : "FAIL") << "), noStatusKey="
                  << lmsNoStatus.size() << "/3 (" << (noStatusOk ? "OK" : "FAIL") << "), skippedA="
                  << repLabel.skippedUndefinedA;
                return labelOk && orderOk && noStatusOk;
            });

        run("[FIX.LM2b]", "A point whose status is not \"defined\" is skipped even if it carries a position (.mrk.json and .fcsv)",
            [&](std::ostringstream& d) {
                const std::vector<size_t> vA4(vA.begin(), vA.begin() + 4), vB4(vB.begin(), vB.begin() + 4);
                const std::vector<std::string> labelsF = {"F-1", "F-2", "F-3", "F-4"};
                std::vector<ft::SlicerPoint> ptsB = ft::pointsOnVertices(sphereB, vB4, labelsF);
                ptsB[2].status = "missing";
                ptsB[2].position = ft::vertexPosition(sphereB, vB[4]); // a stale but valid position
                const auto ptsA = ft::pointsOnVertices(sphereA, vA4, labelsF);

                const std::string aJson = tmp.file("lm2b_a.mrk.json"), bJson = tmp.file("lm2b_b.mrk.json");
                const std::string aFcsv = tmp.file("lm2b_a.fcsv"), bFcsv = tmp.file("lm2b_b.fcsv");
                ft::writeText(aJson, ft::slicerMrkJson(ptsA, "LPS"));
                ft::writeText(bJson, ft::slicerMrkJson(ptsB, "LPS"));
                ft::writeText(aFcsv, ft::slicerFcsv(ptsA, "LPS"));
                ft::writeText(bFcsv, ft::slicerFcsv(ptsB, "LPS")); // status column 14 holds 3

                const std::vector<size_t> expectA = {vA[0], vA[1], vA[3]};
                const std::vector<size_t> expectB = {vB[0], vB[1], vB[3]};
                LandmarkLoadReport repJson, repFcsv;
                const auto lmsJson = load(aJson, bJson, LandmarkLoadOptions{}, &repJson);
                const auto lmsFcsv = load(aFcsv, bFcsv, LandmarkLoadOptions{}, &repFcsv);
                const bool jsonOk = ft::samePairs(lmsJson, expectA, expectB) && repJson.skippedUndefinedB == 1;
                const bool fcsvOk = ft::samePairs(lmsFcsv, expectA, expectB) && repFcsv.skippedUndefinedB == 1;
                d << "mrk.json=" << lmsJson.size() << "/3 (" << (jsonOk ? "OK" : "FAIL") << "), fcsv="
                  << lmsFcsv.size() << "/3 (" << (fcsvOk ? "OK" : "FAIL") << ")";
                return jsonOk && fcsvOk;
            });

        // ---------------------------------------------------------------- LM3: snap distance
        run("[FIX.LM3a]", "A fiducial far from the surface throws, naming its label; not strict drops it with a warning",
            [&](std::ostringstream& d) {
                std::vector<ft::SlicerPoint> ptsA = ft::pointsOnVertices(sphereA, vA, names);
                ptsA[3].label = "FarPoint";
                ptsA[3].position = ptsA[3].position + Vector3{0.0, 0.0, 2.0}; // several sphere diameters away
                std::vector<std::string> namesB = names;
                namesB[3] = "FarPoint";
                const std::string aPath = tmp.file("lm3a_a.mrk.json"), bPath = tmp.file("lm3a_b.mrk.json");
                ft::writeText(aPath, ft::slicerMrkJson(ptsA, "LPS"));
                ft::writeText(bPath, ft::slicerMrkJson(ft::pointsOnVertices(sphereB, vB, namesB), "LPS"));

                std::string message;
                const bool threw = ft::throwsWith([&]() { load(aPath, bPath, LandmarkLoadOptions{}, nullptr); }, message);
                const bool namesLabel = ft::contains(message, "FarPoint") && ft::contains(message, aPath);

                LandmarkLoadOptions lenient;
                lenient.strict = false;
                LandmarkLoadReport rep;
                const auto lms = load(aPath, bPath, lenient, &rep);
                const std::vector<size_t> expectA = {vA[0], vA[1], vA[2], vA[4]};
                const std::vector<size_t> expectB = {vB[0], vB[1], vB[2], vB[4]};
                const bool lenientOk = ft::samePairs(lms, expectA, expectB) && ft::anyContains(rep.warnings, "FarPoint");

                d << "strictThrew=" << threw << ", namesLabelAndFile=" << namesLabel << ", notStrict=" << lms.size()
                  << "/4 (" << (lenientOk ? "OK" : "FAIL") << ")";
                return threw && namesLabel && lenientOk;
            });

        run("[FIX.LM3b]", "Coordinates in the wrong system are reported as an LPS/RAS mismatch; a non-finite coordinate always throws",
            [&](std::ostringstream& d) {
                // The file claims LPS but holds x and y negated
                const std::string aWrong = tmp.file("lm3b_a_wrong.mrk.json"), bPath = tmp.file("lm3b_b.mrk.json");
                ft::writeText(aWrong, ft::slicerMrkJson(ft::pointsOnVertices(sphereA, vA, names, true), "LPS"));
                ft::writeText(bPath, ft::slicerMrkJson(ft::pointsOnVertices(sphereB, vB, names), "LPS"));
                std::string mismatchMessage;
                const bool mismatchThrew =
                    ft::throwsWith([&]() { load(aWrong, bPath, LandmarkLoadOptions{}, nullptr); }, mismatchMessage);
                const bool saysMismatch = ft::contains(mismatchMessage, "LPS/RAS mismatch");

                // "nan" as a coordinate, loaded without strictness
                std::string fcsvText = ft::slicerFcsv(ft::pointsOnVertices(sphereA, vA, names), "LPS");
                fcsvText += "6,nan,0.0,0.0,0,0,0,1,1,1,0,NanPoint,,,2,0\n";
                const std::string aNan = tmp.file("lm3b_a_nan.fcsv"), bFcsv = tmp.file("lm3b_b.fcsv");
                ft::writeText(aNan, fcsvText);
                ft::writeText(bFcsv, ft::slicerFcsv(ft::pointsOnVertices(sphereB, vB, names), "LPS"));
                LandmarkLoadOptions lenient;
                lenient.strict = false;
                std::string nanMessage;
                const bool nanThrew = ft::throwsWith([&]() { load(aNan, bFcsv, lenient, nullptr); }, nanMessage);
                const bool namesNan = ft::contains(nanMessage, "NanPoint");

                d << "mismatchThrew=" << mismatchThrew << ", saysMismatch=" << saysMismatch << ", nanThrew="
                  << nanThrew << ", namesNanPoint=" << namesNan;
                return mismatchThrew && saysMismatch && nanThrew && namesNan;
            });

        // ---------------------------------------------------------------- LM4: pairing
        run("[FIX.LM4a]", "Duplicate labels are not used for pairing: equal counts pair by order, with a warning",
            [&](std::ostringstream& d) {
                const std::string aPath = tmp.file("lm4a_a.mrk.json"), bPath = tmp.file("lm4a_b.mrk.json");
                ft::writeText(aPath, ft::slicerMrkJson(ft::pointsOnVertices(sphereA, vA3, {"P", "P", "Q"}), "LPS"));
                ft::writeText(bPath, ft::slicerMrkJson(ft::pointsOnVertices(sphereB, vB3, {"P", "Q", "P"}), "LPS"));
                LandmarkLoadReport rep;
                const auto lms = load(aPath, bPath, LandmarkLoadOptions{}, &rep);
                const bool ok = ft::samePairs(lms, vA3, vB3) && rep.pairing == "order" &&
                                ft::anyContains(rep.warnings, "duplicated") && ft::anyContains(rep.warnings, "'P'");
                d << "loaded=" << lms.size() << "/3, pairing=" << rep.pairing << ", warnings=" << rep.warnings.size();
                return ok;
            });

        run("[FIX.LM4b]", "Label sets that differ pair by order when counts are equal; equal sets pair by label in any order",
            [&](std::ostringstream& d) {
                const std::string aPath = tmp.file("lm4b_a.mrk.json");
                const std::string bDiffer = tmp.file("lm4b_b_differ.mrk.json");
                const std::string bShuffled = tmp.file("lm4b_b_shuffled.mrk.json");
                ft::writeText(aPath, ft::slicerMrkJson(ft::pointsOnVertices(sphereA, vA3, {"Alpha", "Beta", "Gamma"}), "LPS"));
                ft::writeText(bDiffer, ft::slicerMrkJson(ft::pointsOnVertices(sphereB, vB3, {"Alpha", "Beta", "Delta"}), "LPS"));
                // Same labels, stored in reverse order, each still on its own vertex
                const std::vector<size_t> vB3Reversed = {vB[2], vB[1], vB[0]};
                ft::writeText(bShuffled, ft::slicerMrkJson(ft::pointsOnVertices(sphereB, vB3Reversed, {"gamma", " Beta ", "ALPHA"}), "LPS"));

                LandmarkLoadReport repDiffer, repShuffled;
                const auto lmsDiffer = load(aPath, bDiffer, LandmarkLoadOptions{}, &repDiffer);
                const auto lmsShuffled = load(aPath, bShuffled, LandmarkLoadOptions{}, &repShuffled);
                const bool differOk = ft::samePairs(lmsDiffer, vA3, vB3) && repDiffer.pairing == "order" &&
                                      ft::anyContains(repDiffer.warnings, "'Gamma'") &&
                                      ft::anyContains(repDiffer.warnings, "'Delta'");
                const bool shuffledOk = ft::samePairs(lmsShuffled, vA3, vB3) && repShuffled.pairing == "label";
                d << "differ=" << lmsDiffer.size() << "/3 pairing=" << repDiffer.pairing << " ("
                  << (differOk ? "OK" : "FAIL") << "), shuffled=" << lmsShuffled.size() << "/3 pairing="
                  << repShuffled.pairing << " (" << (shuffledOk ? "OK" : "FAIL") << ")";
                return differOk && shuffledOk;
            });

        run("[FIX.LM4c]", "Different counts that labels cannot pair throw, listing the unmatched label; not strict pairs the common prefix",
            [&](std::ostringstream& d) {
                const std::vector<size_t> vB2(vB.begin(), vB.begin() + 2);
                const std::string aPath = tmp.file("lm4c_a.mrk.json"), bPath = tmp.file("lm4c_b.mrk.json");
                ft::writeText(aPath, ft::slicerMrkJson(ft::pointsOnVertices(sphereA, vA3, {"Alpha", "Beta", "Gamma"}), "LPS"));
                ft::writeText(bPath, ft::slicerMrkJson(ft::pointsOnVertices(sphereB, vB2, {"Alpha", "Beta"}), "LPS"));

                std::string message;
                const bool threw = ft::throwsWith([&]() { load(aPath, bPath, LandmarkLoadOptions{}, nullptr); }, message);
                const bool listsLabel = ft::contains(message, "'Gamma'");

                LandmarkLoadOptions lenient;
                lenient.strict = false;
                LandmarkLoadReport rep;
                const auto lms = load(aPath, bPath, lenient, &rep);
                const std::vector<size_t> vA2(vA.begin(), vA.begin() + 2);
                const bool lenientOk = ft::samePairs(lms, vA2, vB2) && rep.pairing == "order" && !rep.warnings.empty();

                d << "strictThrew=" << threw << ", listsUnmatched=" << listsLabel << ", notStrict=" << lms.size()
                  << "/2 (" << (lenientOk ? "OK" : "FAIL") << ")";
                return threw && listsLabel && lenientOk;
            });

        // ---------------------------------------------------------------- LM5: .pinned remapping
        run("[FIX.LM5a]", ".pinned indices are remapped through oldToNew; a removed or out-of-range index throws",
            [&](std::ostringstream& d) {
                // As if 4 vertices in front of mesh A had been removed: old i -> i - 4
                const size_t nA = meshA.nVertices();
                std::vector<size_t> oldToNewA(nA + 4, static_cast<size_t>(-1));
                for (size_t i = 4; i < nA + 4; ++i) oldToNewA[i] = i - 4;
                LandmarkLoadOptions mapped;
                mapped.oldToNewVertexA = &oldToNewA;

                const std::string aPath = tmp.file("lm5a_a.pinned"), bPath = tmp.file("lm5a_b.pinned");
                ft::writeText(aPath, "14\n24 25 26\n");
                ft::writeText(bPath, "7\n30 31 32\n");
                LandmarkLoadReport rep;
                const auto lms = load(aPath, bPath, mapped, &rep);
                bool remapOk = lms.size() == 2 && rep.format == "pinned" && rep.pairing == "index" && rep.nLoaded == 2;
                if (remapOk)
                {
                    remapOk = lms[0].pt_A.size() == 1 && lms[0].pt_A[0].vertex.getIndex() == 10 &&
                              lms[0].pt_B.size() == 1 && lms[0].pt_B[0].vertex.getIndex() == 7 &&
                              lms[1].pt_A.size() == 3 && lms[1].pt_A[0].vertex.getIndex() == 20 &&
                              lms[1].pt_A[1].vertex.getIndex() == 21 && lms[1].pt_A[2].vertex.getIndex() == 22 &&
                              lms[1].pt_B.size() == 3 && lms[1].pt_B[0].vertex.getIndex() == 30;
                }

                // Old index 2 was removed
                const std::string aRemoved = tmp.file("lm5a_a_removed.pinned");
                ft::writeText(aRemoved, "14\n2\n");
                std::string removedMessage;
                const bool removedThrew = ft::throwsWith([&]() { load(aRemoved, bPath, mapped, nullptr); }, removedMessage);
                LandmarkLoadOptions mappedLenient = mapped;
                mappedLenient.strict = false;
                LandmarkLoadReport repLenient;
                const auto lmsLenient = load(aRemoved, bPath, mappedLenient, &repLenient);
                const bool lenientOk = lmsLenient.size() == 1 && lmsLenient[0].pt_A.size() == 1 &&
                                       lmsLenient[0].pt_A[0].vertex.getIndex() == 10 &&
                                       ft::anyContains(repLenient.warnings, "removed");

                // Without a map, an index beyond the mesh is an error rather than silently dropped
                const std::string aRange = tmp.file("lm5a_a_range.pinned");
                ft::writeText(aRange, "14\n100000\n");
                std::string rangeMessage;
                const bool rangeThrew =
                    ft::throwsWith([&]() { load(aRange, bPath, LandmarkLoadOptions{}, nullptr); }, rangeMessage);

                d << "remap=" << (remapOk ? "OK" : "FAIL") << ", removedThrew=" << removedThrew
                  << " (says removed=" << ft::contains(removedMessage, "removed") << "), notStrict="
                  << lmsLenient.size() << "/1 (" << (lenientOk ? "OK" : "FAIL") << "), outOfRangeThrew=" << rangeThrew;
                return remapOk && removedThrew && ft::contains(removedMessage, "removed") && lenientOk && rangeThrew &&
                       ft::contains(rangeMessage, "out of range");
            });

        // ---------------------------------------------------------------- LM6: .fcsv rows
        run("[FIX.LM6a]", ".fcsv labels with commas and doubled quotes survive and pair by label",
            [&](std::ostringstream& d) {
                const std::vector<std::string> labels = {"Head, medial", "Head, lateral", "He said \"hi\""};
                const std::vector<std::string> labelsReversed = {labels[2], labels[1], labels[0]};
                const std::vector<size_t> vB3Reversed = {vB[2], vB[1], vB[0]};
                const std::string aPath = tmp.file("lm6a_a.fcsv"), bPath = tmp.file("lm6a_b.fcsv");
                ft::writeText(aPath, ft::slicerFcsv(ft::pointsOnVertices(sphereA, vA3, labels), "LPS"));
                ft::writeText(bPath, ft::slicerFcsv(ft::pointsOnVertices(sphereB, vB3Reversed, labelsReversed), "LPS"));

                SlicerMarkupSet setA;
                readSlicerFcsv(aPath, setA);
                bool labelsOk = setA.controlPoints.size() == 3 && setA.malformedRows.empty();
                for (size_t k = 0; k < 3 && labelsOk; ++k) labelsOk = (setA.controlPoints[k].label == labels[k]);

                LandmarkLoadReport rep;
                const auto lms = load(aPath, bPath, LandmarkLoadOptions{}, &rep);
                const bool pairsOk = ft::samePairs(lms, vA3, vB3) && rep.pairing == "label";
                d << "labelsRead=" << (labelsOk ? "OK" : "FAIL") << ", loaded=" << lms.size() << "/3, pairing="
                  << rep.pairing;
                return labelsOk && pairsOk;
            });

        run("[FIX.LM6b]", ".fcsv rows that cannot be parsed are reported: strict throws, not strict warns",
            [&](std::ostringstream& d) {
                const std::vector<std::string> labels = {"Alpha", "Beta", "Gamma"};
                std::string textA = ft::slicerFcsv(ft::pointsOnVertices(sphereA, vA3, labels), "LPS");
                textA += "9,not-a-number,1.0,2.0,0,0,0,1,1,1,0,Broken,,,2,0\n";
                textA += "10,1.0,2.0,3.0,0,0,0,1,1,1,0,\"Unclosed,,,2,0\n";
                const std::string aPath = tmp.file("lm6b_a.fcsv"), bPath = tmp.file("lm6b_b.fcsv");
                ft::writeText(aPath, textA);
                ft::writeText(bPath, ft::slicerFcsv(ft::pointsOnVertices(sphereB, vB3, labels), "LPS"));

                std::string message;
                const bool threw = ft::throwsWith([&]() { load(aPath, bPath, LandmarkLoadOptions{}, nullptr); }, message);
                const bool saysRows = ft::contains(message, "2 row(s) could not be parsed");

                LandmarkLoadOptions lenient;
                lenient.strict = false;
                LandmarkLoadReport rep;
                const auto lms = load(aPath, bPath, lenient, &rep);
                const bool lenientOk = ft::samePairs(lms, vA3, vB3) && ft::anyContains(rep.warnings, "could not be parsed");
                d << "strictThrew=" << threw << ", countsRows=" << saysRows << ", notStrict=" << lms.size() << "/3 ("
                  << (lenientOk ? "OK" : "FAIL") << ")";
                return threw && saysRows && lenientOk;
            });

        // ---------------------------------------------------------------- LM7: mesh file information
        run("[FIX.LM7a]", "readManifoldSurfaceMeshAuto reports SPACE=LPS / RAS from the VTK title and \"\" when it is absent",
            [&](std::ostringstream& d) {
                const std::string lpsPath = tmp.file("lm7a_lps.vtk");
                const std::string rasPath = tmp.file("lm7a_ras.vtk");
                const std::string plainPath = tmp.file("lm7a_plain.vtk");
                const std::string objPath = tmp.file("lm7a_plain.obj");
                const std::string lpsTitle = "3D Slicer output. SPACE=LPS";
                writeVTKSurfaceMesh(meshA, geomA, lpsPath, true, false, lpsTitle);
                writeVTKSurfaceMesh(meshA, geomA, rasPath, false, true, "exported model, space=ras");
                writeVTKSurfaceMesh(meshA, geomA, plainPath, true, false, "implicit-minimal-surfaces VTK output");
                writeSurfaceMeshAuto(meshA, geomA, objPath);

                MeshFileInfo lpsInfo, rasInfo, plainInfo;
                auto lpsMesh = readManifoldSurfaceMeshAuto(lpsPath, &lpsInfo);
                auto rasMesh = readManifoldSurfaceMeshAuto(rasPath, &rasInfo);
                auto plainMesh = readManifoldSurfaceMeshAuto(plainPath, &plainInfo);
                MeshFileInfo objInfo;
                objInfo.title = "stale";
                objInfo.coordinateSystem = "RAS";
                objInfo.filePointCount = 99;
                auto objMesh = readManifoldSurfaceMeshAuto(objPath, &objInfo);

                const size_t nV = meshA.nVertices();
                const bool lpsOk = lpsInfo.coordinateSystem == "LPS" && lpsInfo.title == lpsTitle &&
                                   lpsInfo.filePointCount == nV && std::get<0>(lpsMesh)->nVertices() == nV;
                const bool rasOk = rasInfo.coordinateSystem == "RAS" && rasInfo.filePointCount == nV;
                const bool plainOk = plainInfo.coordinateSystem.empty() && plainInfo.filePointCount == nV &&
                                     plainInfo.title == "implicit-minimal-surfaces VTK output";
                const bool objOk = objInfo.title.empty() && objInfo.coordinateSystem.empty() &&
                                   objInfo.filePointCount == 0 && std::get<0>(objMesh)->nVertices() == nV;
                d << "lps=\"" << lpsInfo.coordinateSystem << "\", ras=\"" << rasInfo.coordinateSystem << "\", absent=\""
                  << plainInfo.coordinateSystem << "\", points=" << lpsInfo.filePointCount << "/" << nV << ", obj="
                  << (objOk ? "OK" : "FAIL");
                (void)rasMesh;
                (void)plainMesh;
                return lpsOk && rasOk && plainOk && objOk;
            });

        std::cout << "FIX TESTS (LANDMARKS) OVERALL: " << (allPass ? "PASS" : "FAIL") << std::endl;
        return allPass;
    }
} // namespace minimalmatching
