#include "atlas/cohort_atlas.h"
#include "atlas/atlas_report.h"

#include "topology/hole_capper.h"
#include "utilities/landmark_io.h"
#include "utilities/parallel_for.h"
#include "utilities/vtk_io.h"

#include "geometrycentral/surface/integer_coordinates_intrinsic_triangulation.h"
#include "geometrycentral/surface/surface_mesh_factories.h"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace minimalmatching
{
    using namespace geometrycentral;
    using namespace geometrycentral::surface;

    namespace
    {
        std::string toLowerCopyLocal(std::string s)
        {
            std::transform(s.begin(), s.end(), s.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            return s;
        }

        // Curves and positional pins are ordered constraints, not named sites.
        void checkNamedSites(const std::vector<Landmark>& lms, const std::string& pathA, const std::string& pathB)
        {
            std::map<size_t, const Landmark*> seenA, seenB;
            for (const auto& lm : lms)
            {
                if (lm.atlasLabel.empty()) continue;
                auto checkSide = [&](bool sideA, auto& seen, const std::string& path) {
                    const auto& points = sideA ? lm.pt_A : lm.pt_B;
                    if (points.size() != 1 || points.front().type != SurfacePointType::Vertex)
                        throw std::runtime_error(path + ": missing vertex for named fiducial " + lm.atlasLabel);
                    const size_t v = points.front().vertex.getIndex();
                    const auto [it, unique] = seen.emplace(v, &lm);
                    if (unique) return;
                    auto describe = [&](const Landmark& site) {
                        return "'" + site.atlasLabel + "' (distance " +
                            landmark_detail::formatNumber(sideA ? site.snapDistanceA : site.snapDistanceB) + ")";
                    };
                    throw std::runtime_error(path + ": named fiducials " + describe(*it->second) + " and " +
                        describe(lm) + " snap to the same vertex " + std::to_string(v) +
                        " on side " + (sideA ? "A" : "B") + ". Check placement and mesh resolution");
                };
                checkSide(true, seenA, pathA);
                checkSide(false, seenB, pathB);
            }
        }

        std::vector<Landmark> loadAtlasLandmarks(
            const std::string& pathA, const std::string& pathB,
            ManifoldSurfaceMesh& a, VertexPositionGeometry& geomA,
            ManifoldSurfaceMesh& b, VertexPositionGeometry& geomB,
            LandmarkLoadOptions options, LandmarkLoadReport& report)
        {
            options.requireAtlasIdentity = true;
            auto lms = loadLandmarksPairAuto(pathA, pathB, a, geomA, b, geomB, 1.0, options, &report);
            if (lms.empty()) throw std::runtime_error("Empty atlas landmarks in " + pathA + " or " + pathB);
            checkNamedSites(lms, pathA, pathB);
            return lms;
        }

        std::vector<std::vector<size_t>> guideGroups(const std::vector<Landmark>& lms)
        {
            std::vector<std::vector<size_t>> groups;
            for (const auto& lm : lms)
            {
                auto& group = groups.emplace_back();
                for (const auto& point : lm.pt_A)
                {
                    if (point == SurfacePoint()) throw std::runtime_error("Unmapped template landmark");
                    group.push_back(point.nearestVertex().getIndex());
                }
                if (group.empty()) throw std::runtime_error("Empty template landmark group");
            }
            return groups;
        }

        std::string jsonEscapeLocal(const std::string& s)
        {
            return landmark_detail::jsonEscape(s);
        }

        // Stage all writes in an exclusively created subdirectory. Publish by
        // no-replace links on the same filesystem, with the QA report last.
        // Old bundles, symlinks and interrupted runs must never be inherited.
        class PendingExport
        {
            using Path = std::filesystem::path;
            Path root, pending;
            std::string report;
        public:
            PendingExport(const Path& dest, const std::string& marker, std::vector<std::string> reserved)
                : root(dest), pending(root / (".ims-" + marker + ".pending")), report(marker)
            {
                namespace fs = std::filesystem;
                fs::create_directories(root);
                reserved.push_back(marker);
                for (const auto& name : reserved)
                    if (fs::symlink_status(root / name).type() != fs::file_type::not_found)
                        throw std::runtime_error("Output conflict at " + (root / name).string() +
                                                 ". Choose a fresh output directory.");
                if (!fs::create_directory(pending))
                    throw std::runtime_error("Pending export exists. Choose a fresh output directory.");
            }

            PendingExport(const PendingExport&) = delete;
            PendingExport& operator=(const PendingExport&) = delete;
            ~PendingExport()
            {
                std::error_code ec;
                std::filesystem::remove_all(pending, ec);
            }
            const Path& directory() const { return pending; }

            void publish() const
            {
                namespace fs = std::filesystem;
                std::vector<Path> paths;
                for (const auto& item : fs::recursive_directory_iterator(pending))
                    if (item.path() != pending / report)
                        paths.push_back(item.path().lexically_relative(pending));
                paths.push_back(report);
                size_t published = 0;
                try
                {
                    for (const auto& name : paths)
                    {
                        if (fs::is_directory(pending / name))
                        {
                            if (!fs::create_directory(root / name))
                                throw std::runtime_error("Output directory appeared during publication");
                        }
                        else fs::create_hard_link(pending / name, root / name);
                        ++published;
                    }
                }
                catch (...)
                {
                    while (published)
                    {
                        const auto& name = paths[--published];
                        std::error_code ec;
                        if (fs::is_directory(pending / name, ec) || fs::equivalent(pending / name, root / name, ec))
                            fs::remove(root / name, ec);
                    }
                    throw;
                }
            }
        };

        // One schema for seed, history, final subjects and out-of-sample registrations.
        void writeRegistration(std::ostream& out, const SubjectRegistrationQA& q)
        {
            out << "\"name\": \"" << jsonEscapeLocal(q.name)
                << "\", \"outerIter\": " << q.outerIter
                << ", \"initialization\": \"" << q.initialization
                << "\", \"autoAnchorCount\": " << q.autoAnchorCount
                << ", \"usedWarmStart\": " << (q.usedWarmStart ? "true" : "false")
                << ", \"originalVerticesA\": " << q.originalVerticesA
                << ", \"originalVerticesB\": " << q.originalVerticesB
                << ", \"slicesUnique\": " << q.slicesUniqueA
                << ", \"slicesTotal\": " << q.slicesTotalA
                << ", \"missing\": " << q.missingA
                << ", \"invertedFaces\": " << q.invertedFacesA
                << ", \"totalFaces\": " << q.totalFacesA
                << ", \"reverseSlices\": " << q.slicesTotalB
                << ", \"reverseUnique\": " << q.slicesUniqueB
                << ", \"reverseMissing\": " << q.missingB
                << ", \"reverseInversions\": " << q.invertedFacesB
                << ", \"reverseFaces\": " << q.totalFacesB
                << ", \"cappedMissingA\": " << q.cappedMissingA
                << ", \"cappedMissingB\": " << q.cappedMissingB
                << ", \"symDirichlet\": " << q.symDirichletA
                << ", \"phiExact\": " << (q.phiExact ? "true" : "false")
                << ", \"namedFiducials\": [";
            for (size_t i = 0; i < q.namedSites.size(); ++i)
            {
                const auto& site = q.namedSites[i];
                out << (i ? ", " : "") << "{\"label\":\"" << landmark_detail::jsonEscape(site.label)
                    << "\",\"vertexA\":" << site.vertexA << ",\"vertexB\":" << site.vertexB
                    << ",\"snapDistanceA\":" << site.snapDistanceA << ",\"snapDistanceB\":" << site.snapDistanceB << "}";
            }
            out << "], \"optimizerStages\": ";
            writeOptimizerStages(out, q.optimizerStages);
            out << ", \"qa\": " << registrationQAToJson(evaluateSubjectQA(q));
        }

        void writeGuideMetadata(std::ostream& out, const CohortAtlasResult& atlas)
        {
            out << "  \"templateLandmarkLabels\": [";
            for (size_t i = 0; i < atlas.templateLandmarkLabels.size(); ++i)
                out << (i ? ", " : "") << '"' << landmark_detail::jsonEscape(atlas.templateLandmarkLabels[i]) << '"';
            out << "],\n  \"templateCurveType\": \"" << atlas.templateCurveType
                << "\",\n  \"templateLandmarkGroups\": [";
            for (size_t i = 0; i < atlas.templateLandmarkGroups.size(); ++i)
            {
                const auto& group = atlas.templateLandmarkGroups[i];
                out << (i ? ", [" : "[");
                for (size_t j = 0; j < group.size(); ++j)
                    out << (j ? ", " : "") << group[j];
                out << "]";
            }
            out << "],\n";
            if (atlas.seedRegistration)
            {
                out << "  \"seedRegistration\": {";
                writeRegistration(out, *atlas.seedRegistration);
                out << "},\n";
            }
        }

        void writeTemplateGuides(const std::filesystem::path& root, const CohortAtlasResult& atlas)
        {
            if (atlas.templateLandmarkGroups.empty()) return;
            const bool named = !atlas.templateLandmarkLabels.empty();
            const bool curve = !atlas.templateCurveType.empty();
            if (named && atlas.templateLandmarkLabels.size() != atlas.templateLandmarkGroups.size())
                throw std::runtime_error("Incomplete template landmark labels");
            atlas.templateGeom->requireVertexPositions();
            std::vector<NamedFiducial> cps;
            std::ofstream pins(root / "atlas_template.pinned");
            for (size_t i = 0; i < atlas.templateLandmarkGroups.size(); ++i)
            {
                const auto& group = atlas.templateLandmarkGroups[i];
                for (size_t j = 0; j < group.size(); ++j)
                {
                    const auto vi = group[j];
                    if (vi >= atlas.templateMesh->nVertices()) throw std::runtime_error("Invalid template guide index");
                    pins << (j ? " " : "") << vi;
                    if (named || curve)
                    {
                        NamedFiducial cp;
                        cp.label = named ? atlas.templateLandmarkLabels[i] : "C-" + std::to_string(j + 1);
                        cp.position = atlas.templateGeom->vertexPositions[atlas.templateMesh->vertex(vi)];
                        cps.push_back(std::move(cp));
                    }
                }
                pins << "\n";
            }
            pins.close();
            if (!pins) throw std::runtime_error("Could not write template pins");
            if (!cps.empty())
                writeSlicerMrkJson((root / "atlas_template.mrk.json").string(), cps,
                                   curve ? atlas.templateCurveType : "Fiducial", "LPS");
        }


        bool isSupportedMeshExtension(const std::filesystem::path& p)
        {
            const std::string ext = toLowerCopyLocal(p.extension().string());
            return ext == ".vtk" || ext == ".obj" || ext == ".ply" || ext == ".off";
        }

        std::string findSidecarLandmark(const std::filesystem::path& meshPath)
        {
            const std::filesystem::path dir = meshPath.parent_path();
            const std::string stem = meshPath.stem().string();
            const char* exts[] = {".mrk.json", ".fcsv", ".pinned"};
            std::error_code ec;
            for (const char* ext : exts)
            {
                std::filesystem::path cand = dir / (stem + ext);
                if (std::filesystem::exists(cand, ec) && std::filesystem::is_regular_file(cand, ec))
                {
                    return cand.string();
                }
            }
            return "";
        }

        // Compute scale-normalized symmetric Dirichlet distortion & face inversion count of mapSrcToDst.
        double computeMapDistortionAndInversions(
            ManifoldSurfaceMesh& meshSrc,
            VertexPositionGeometry& geomSrc,
            ManifoldSurfaceMesh& meshDst,
            VertexPositionGeometry& geomDst,
            const VertexData<SurfacePoint>& mapSrcToDst,
            size_t& outInvertedCount)
        {
            geomSrc.requireFaceAreas();
            geomDst.requireFaceAreas();
            geomDst.requireVertexNormals();
            const double invScaleSrc = 1.0 / std::sqrt(std::max(1e-15, geomSrc.faceAreas.raw().sum()));
            const double invScaleDst = 1.0 / std::sqrt(std::max(1e-15, geomDst.faceAreas.raw().sum()));

            VertexData<Vector3> mappedPos(meshSrc, Vector3{0.0, 0.0, 0.0});
            for (Vertex v : meshSrc.vertices())
            {
                if (mapSrcToDst[v] != SurfacePoint())
                {
                    mappedPos[v] = mapSrcToDst[v].interpolate(geomDst.vertexPositions) * invScaleDst;
                }
            }

            outInvertedCount = 0;
            double weightedSD = 0.0;
            double totalArea = 0.0;
            for (Face f : meshSrc.faces())
            {
                Halfedge h0 = f.halfedge();
                Vertex i = h0.tailVertex();
                Vertex j = h0.next().tailVertex();
                Vertex k = h0.next().next().tailVertex();

                const Vector3 u1 = (geomSrc.vertexPositions[j] - geomSrc.vertexPositions[i]) * invScaleSrc;
                const Vector3 u2 = (geomSrc.vertexPositions[k] - geomSrc.vertexPositions[i]) * invScaleSrc;
                const double A = 0.5 * cross(u1, u2).norm();
                if (A < 1e-14) continue;
                totalArea += A;

                const Vector3 v1 = mappedPos[j] - mappedPos[i];
                const Vector3 v2 = mappedPos[k] - mappedPos[i];

                Vector3 refN{0.0, 0.0, 0.0};
                if (mapSrcToDst[i] != SurfacePoint()) refN += mapSrcToDst[i].interpolate(geomDst.vertexNormals);
                if (mapSrcToDst[j] != SurfacePoint()) refN += mapSrcToDst[j].interpolate(geomDst.vertexNormals);
                if (mapSrcToDst[k] != SurfacePoint()) refN += mapSrcToDst[k].interpolate(geomDst.vertexNormals);

                const Vector3 cr = cross(v1, v2);
                const double mArea = 0.5 * cr.norm();
                if (mArea < 1e-14 || dot(cr, refN) <= 0.0) outInvertedCount++;
                if (mArea < 1e-14 || v1.norm() < 1e-14)
                {
                    weightedSD += 1e6 * A;
                    continue;
                }

                const Vector3 e1 = unit(u1);
                const Vector3 e2 = unit(u2 - dot(u2, e1) * e1);
                const Vector3 f1 = unit(v1);
                const Vector3 f2 = unit(v2 - dot(v2, f1) * f1);

                const Vector3 p1{dot(u1, e1), dot(u1, e2), 0.0};
                const Vector3 p2{dot(u2, e1), dot(u2, e2), 0.0};
                const Vector3 q1{dot(v1, f1), dot(v1, f2), 0.0};
                const Vector3 q2{dot(v2, f1), dot(v2, f2), 0.0};

                const Vector3 Ss = (q1 * p2.y + q2 * (-p1.y)) / (2.0 * A);
                const Vector3 St = (q1 * (-p2.x) + q2 * p1.x) / (2.0 * A);

                const double a = dot(Ss, Ss), b = dot(Ss, St), c = dot(St, St);
                const double disc = std::sqrt(std::max(0.0, (a - c) * (a - c) + 4.0 * b * b));
                const double s1Sq = std::max(1e-12, 0.5 * (a + c + disc));
                const double s2Sq = std::max(1e-12, 0.5 * (a + c - disc));
                weightedSD += 0.5 * (s1Sq + s2Sq + 1.0 / s1Sq + 1.0 / s2Sq) * A;
            }
            return weightedSD / std::max(totalArea, 1e-15);
        }

        // Convert VertexData<SurfacePoint> on meshSrc -> VertexData<Vertex> on meshDst (nearest corner).
        VertexData<Vertex> spMapToNearestVerts(ManifoldSurfaceMesh& srcMesh,
                                               const VertexData<SurfacePoint>& spMap)
        {
            VertexData<Vertex> vMap(srcMesh);
            for (Vertex v : srcMesh.vertices())
            {
                const SurfacePoint sp = spMap[v];
                if (sp.type == SurfacePointType::Vertex) vMap[v] = sp.vertex;
                else if (sp.type == SurfacePointType::Edge)
                    vMap[v] = (sp.tEdge < 0.5) ? sp.edge.firstVertex() : sp.edge.secondVertex();
                else if (sp.type == SurfacePointType::Face)
                {
                    Halfedge h0 = sp.face.halfedge();
                    Vertex vs[3] = {h0.tailVertex(), h0.next().tailVertex(), h0.next().next().tailVertex()};
                    double b[3] = {sp.faceCoords.x, sp.faceCoords.y, sp.faceCoords.z};
                    int best = 0;
                    if (b[1] > b[best]) best = 1;
                    if (b[2] > b[best]) best = 2;
                    vMap[v] = vs[best];
                }
            }
            return vMap;
        }

        // Quality guard on Fréchet mean template update: apply light tangential smoothing steps
        // ONLY on vertices incident to degenerate, sliver, or sharply folded triangles so the
        // averaged template never introduces Arakelov curvature spikes while preserving surface accuracy.
        void applyTemplateQualityGuard(ManifoldSurfaceMesh& mesh, Eigen::MatrixXd& posV3,
                                       const std::vector<size_t>* pinnedVerts = nullptr)
        {
            const size_t nV = mesh.nVertices();
            const size_t nF = mesh.nFaces();
            if (nV == 0 || nF == 0) return;

            std::vector<uint8_t> isPinned(nV, 0);
            if (pinnedVerts != nullptr)
            {
                for (size_t vi : *pinnedVerts)
                {
                    if (vi < nV) isPinned[vi] = 1;
                }
            }

            for (int pass = 0; pass < 3; ++pass)
            {
                std::vector<Eigen::Vector3d> fNorms(nF, Eigen::Vector3d::Zero());
                std::vector<double> fAreas(nF, 0.0);
                double meanArea = 0.0;
                for (Face f : mesh.faces())
                {
                    const size_t fi = f.getIndex();
                    Halfedge h0 = f.halfedge();
                    const Eigen::Vector3d p0 = posV3.row(static_cast<Eigen::Index>(h0.tailVertex().getIndex())).transpose();
                    const Eigen::Vector3d p1 = posV3.row(static_cast<Eigen::Index>(h0.next().tailVertex().getIndex())).transpose();
                    const Eigen::Vector3d p2 = posV3.row(static_cast<Eigen::Index>(h0.next().next().tailVertex().getIndex())).transpose();
                    const Eigen::Vector3d cr = (p1 - p0).cross(p2 - p0);
                    const double nrm = cr.norm();
                    fAreas[fi] = 0.5 * nrm;
                    fNorms[fi] = (nrm > 1e-14) ? Eigen::Vector3d(cr / nrm) : Eigen::Vector3d::Zero();
                    meanArea += fAreas[fi];
                }
                meanArea /= static_cast<double>(nF);
                const double minSafeArea = 0.02 * std::max(1e-12, meanArea);

                std::vector<uint8_t> badVert(nV, 0);
                size_t nBadFaces = 0;
                for (Face f : mesh.faces())
                {
                    const size_t fi = f.getIndex();
                    Halfedge h0 = f.halfedge();
                    const size_t i0 = h0.tailVertex().getIndex();
                    const size_t i1 = h0.next().tailVertex().getIndex();
                    const size_t i2 = h0.next().next().tailVertex().getIndex();
                    const Eigen::Vector3d p0 = posV3.row(static_cast<Eigen::Index>(i0)).transpose();
                    const Eigen::Vector3d p1 = posV3.row(static_cast<Eigen::Index>(i1)).transpose();
                    const Eigen::Vector3d p2 = posV3.row(static_cast<Eigen::Index>(i2)).transpose();
                    const double area = fAreas[fi];
                    const double lMax = std::max({(p1 - p0).norm(), (p2 - p1).norm(), (p0 - p2).norm()});
                    const double aspect = (area > 1e-18) ? ((lMax * lMax) / (4.0 * std::sqrt(3.0) * area)) : 1e9;

                    // Check local normal fold against adjacent faces (eliminates creases/folds on averaged templates)
                    Eigen::Vector3d nbrN = Eigen::Vector3d::Zero();
                    for (Face nf : f.adjacentFaces()) nbrN += fNorms[nf.getIndex()];
                    const double nbrLen = nbrN.norm();
                    const bool normalFold = (nbrLen > 1e-6) && (fNorms[fi].dot(nbrN / nbrLen) < 0.15);

                    if (area < minSafeArea || aspect > 10.0 || normalFold)
                    {
                        ++nBadFaces;
                        badVert[i0] = badVert[i1] = badVert[i2] = 1;
                    }
                }
                if (nBadFaces == 0) break;

                Eigen::MatrixXd nextPos = posV3;
                for (Vertex v : mesh.vertices())
                {
                    const size_t vi = v.getIndex();
                    if (!badVert[vi] || v.isBoundary() || isPinned[vi]) continue;
                    Eigen::Vector3d cur = posV3.row(static_cast<Eigen::Index>(vi)).transpose();
                    Eigen::Vector3d nbrMean = Eigen::Vector3d::Zero();
                    int deg = 0;
                    for (Vertex nb : v.adjacentVertices())
                    {
                        nbrMean += posV3.row(static_cast<Eigen::Index>(nb.getIndex())).transpose();
                        ++deg;
                    }
                    if (deg == 0) continue;
                    nbrMean /= static_cast<double>(deg);

                    // Compute local vertex normal to project displacement tangentially
                    Eigen::Vector3d vNorm = Eigen::Vector3d::Zero();
                    for (Face f : v.adjacentFaces())
                    {
                        Halfedge h0 = f.halfedge();
                        const Eigen::Vector3d a = posV3.row(static_cast<Eigen::Index>(h0.tailVertex().getIndex())).transpose();
                        const Eigen::Vector3d b = posV3.row(static_cast<Eigen::Index>(h0.next().tailVertex().getIndex())).transpose();
                        const Eigen::Vector3d c = posV3.row(static_cast<Eigen::Index>(h0.next().next().tailVertex().getIndex())).transpose();
                        vNorm += (b - a).cross(c - a);
                    }
                    const double nl = vNorm.norm();
                    Eigen::Vector3d delta = nbrMean - cur;
                    if (nl > 1e-14)
                    {
                        vNorm /= nl;
                        delta -= delta.dot(vNorm) * vNorm;
                    }
                    nextPos.row(static_cast<Eigen::Index>(vi)) = (cur + 0.35 * delta).transpose();
                }
                posV3 = std::move(nextPos);
            }
        }

        // Compute the exact Sp(2g, Z) cohomology basis-change matrix Phi_{meshA -> meshB} induced by the
        // identity vertex map v -> v between two closed meshes sharing identical vertex indexing.
        bool computeIdentityBasisChangeBetweenMeshes(
            ManifoldSurfaceMesh& meshA,
            VertexPositionGeometry& geomA,
            ManifoldSurfaceMesh& meshB,
            VertexPositionGeometry& geomB,
            Eigen::MatrixXi& outPhiAtoB)
        {
            if (meshA.nBoundaryLoops() != 0 || meshB.nBoundaryLoops() != 0 ||
                meshA.genus() < 1 || meshA.genus() != meshB.genus() ||
                meshA.nVertices() != meshB.nVertices())
            {
                return false;
            }

            IntegerCoordinatesIntrinsicTriangulation intrA(meshA, geomA, 1e-3);
            IntegerCoordinatesIntrinsicTriangulation intrB(meshB, geomB, 1e-3);
            intrA.requireFaceAreas();
            intrB.requireFaceAreas();
            intrA.inputEdgeLengths *= std::sqrt(1.0 / intrA.faceAreas.raw().sum());
            intrB.inputEdgeLengths *= std::sqrt(1.0 / intrB.faceAreas.raw().sum());
            intrA.flipToDelaunay();
            intrB.flipToDelaunay();
            intrA.refreshQuantities();
            intrB.refreshQuantities();

            CohomologyBasis cohomA, cohomB;
            cohomA.build(*intrA.intrinsicMesh, intrA);
            cohomB.build(*intrB.intrinsicMesh, intrB);

            VertexData<Vertex> idAtoB(*intrA.intrinsicMesh);
            VertexData<Vertex> idBtoA(*intrB.intrinsicMesh);
            for (size_t v = 0; v < meshA.nVertices(); ++v)
            {
                idAtoB[intrA.intrinsicMesh->vertex(v)] = intrB.intrinsicMesh->vertex(v);
                idBtoA[intrB.intrinsicMesh->vertex(v)] = intrA.intrinsicMesh->vertex(v);
            }
            PhiInferenceResult phiRes = CohomologyBasis::inferHomologyMapConsensus(
                *intrA.intrinsicMesh, intrA, cohomA,
                *intrB.intrinsicMesh, intrB, cohomB,
                idAtoB, idBtoA);
            if (!phiRes.symplecticAtoB || !phiRes.reverseConsistent) return false;
            outPhiAtoB = std::move(phiRes.PhiAtoB);
            return true;
        }

        // Compute the exact Sp(2g, Z) cohomology basis-change matrix Psi_{cur -> prev} induced by the
        // identity vertex map v -> v between two geometries sharing identical closed mesh connectivity.
        bool computeTemplateIdentityBasisChange(
            ManifoldSurfaceMesh& mesh,
            VertexPositionGeometry& curGeom,
            const Eigen::MatrixXd& prevPosV3,
            Eigen::MatrixXi& outPsiCurToPrev)
        {
            if (mesh.nBoundaryLoops() != 0 || mesh.genus() < 1) return false;
            VertexData<Vector3> prevPos = matrixToPositions(mesh, prevPosV3);
            VertexPositionGeometry prevGeom(mesh, prevPos);
            return computeIdentityBasisChangeBetweenMeshes(mesh, curGeom, mesh, prevGeom, outPsiCurToPrev);
        }

        // Select medoid template index across cohort (subject 0 for N <= 2; median area + aspect + PCA ratios for N >= 3).
        int selectMedoidTemplateIndex(
            const std::vector<std::unique_ptr<ManifoldSurfaceMesh>>& meshes,
            const std::vector<std::unique_ptr<VertexPositionGeometry>>& geoms,
            const std::vector<MeshTopologyReport>& reports,
            const std::vector<size_t>* candidateIndices = nullptr)
        {
            const size_t N = meshes.size();
            const bool restricted = (candidateIndices != nullptr && !candidateIndices->empty());
            if (N <= 2) return restricted ? static_cast<int>(candidateIndices->front()) : 0;

            std::vector<std::array<double, 4>> feats(N);
            for (size_t i = 0; i < N; ++i)
            {
                const double logArea = std::log(std::max(1e-12, reports[i].surfaceArea));
                const double aspect = reports[i].bboxDiagonal / std::sqrt(std::max(1e-12, reports[i].surfaceArea));
                Eigen::MatrixXd P = positionsToMatrix(*meshes[i], geoms[i]->vertexPositions);
                P.rowwise() -= P.colwise().mean();
                Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es((P.transpose() * P) / static_cast<double>(std::max<size_t>(1, meshes[i]->nVertices())));
                const Eigen::Vector3d ev = es.eigenvalues().cwiseMax(1e-15);
                feats[i] = {logArea, aspect, std::sqrt(ev(1) / ev(2)), std::sqrt(ev(0) / ev(2))};
            }

            std::array<double, 4> med{}, scale{};
            for (int d = 0; d < 4; ++d)
            {
                std::vector<double> vals(N);
                for (size_t i = 0; i < N; ++i) vals[i] = feats[i][static_cast<size_t>(d)];
                std::sort(vals.begin(), vals.end());
                med[static_cast<size_t>(d)] = vals[N / 2];
                double var = 0.0;
                for (double v : vals) var += (v - med[static_cast<size_t>(d)]) * (v - med[static_cast<size_t>(d)]);
                scale[static_cast<size_t>(d)] = std::max(1e-6, std::sqrt(var / static_cast<double>(N)));
            }

            int bestIdx = restricted ? static_cast<int>(candidateIndices->front()) : 0;
            double bestD2 = std::numeric_limits<double>::infinity();
            auto evalCand = [&](size_t i) {
                if (i >= N) return;
                double d2 = 0.0;
                for (int d = 0; d < 4; ++d)
                {
                    const double z = (feats[i][static_cast<size_t>(d)] - med[static_cast<size_t>(d)]) / scale[static_cast<size_t>(d)];
                    d2 += z * z;
                }
                if (d2 < bestD2)
                {
                    bestD2 = d2;
                    bestIdx = static_cast<int>(i);
                }
            };
            if (restricted)
            {
                for (size_t i : *candidateIndices) evalCand(i);
            }
            else
            {
                for (size_t i = 0; i < N; ++i) evalCand(i);
            }
            return bestIdx;
        }

        struct PairRegistrationOutput
        {
            VertexData<SurfacePoint> extPosA;
            VertexData<SurfacePoint> extPosB;
            VertexData<SurfacePoint> capExtPosA; // populated for open surfaces (b >= 1) to warm-start iter >= 2
            VertexData<SurfacePoint> capExtPosB;
            Eigen::MatrixXi finePhi;
            SubjectRegistrationQA qa;
        };

        // Register template (meshA, geomA) -> subject (meshB, geomB), handling closed/open,
        // dense/coarse-to-fine, and fast warm-started banded refinement on outer iterations t >= 2.
        PairRegistrationOutput registerTemplateToSubject(
            ManifoldSurfaceMesh& meshA,
            VertexPositionGeometry& geomA,
            ManifoldSurfaceMesh& meshB,
            VertexPositionGeometry& geomB,
            const std::string& subjectName,
            int outerIter,
            const std::vector<Landmark>& landmarks,
            const CohortAtlasOptions& opts,
            const VertexData<SurfacePoint>* prevExtPosA = nullptr,
            const VertexData<SurfacePoint>* prevExtPosB = nullptr,
            const Eigen::MatrixXi* prevFinePhi = nullptr,
            const Eigen::MatrixXi* exactFinePhi = nullptr,
            const CappedMeshData* cachedCapA = nullptr,
            const CappedMeshData* cachedCapB = nullptr,
            const VertexData<SurfacePoint>* prevCapExtPosA = nullptr,
            const VertexData<SurfacePoint>* prevCapExtPosB = nullptr)
        {
            const auto t0 = std::chrono::high_resolution_clock::now();
            PairRegistrationOutput out;
            out.qa.name = subjectName;
            out.qa.outerIter = outerIter;
            out.qa.originalVerticesA = meshA.nVertices();
            out.qa.originalVerticesB = meshB.nVertices();
            out.qa.totalFacesA = meshA.nFaces();
            out.qa.slicesTotalA = meshA.nVertices();

            const bool isOpen = (meshA.nBoundaryLoops() > 0 || meshB.nBoundaryLoops() > 0);
            out.qa.nLandmarks = landmarks.size();
            for (const auto& lm : landmarks)
                if (!lm.atlasLabel.empty())
                    out.qa.namedSites.push_back({lm.atlasLabel, lm.pt_A.at(0).vertex.getIndex(),
                        lm.pt_B.at(0).vertex.getIndex(), lm.snapDistanceA, lm.snapDistanceB});

            // Filled by runClosedSolve for the shared quality gate.
            int solvedGenus = 0;
            bool stokesChecked = false;
            size_t stokesFailedA = 0, stokesFailedB = 0;
            InitDiagnostics initDiag;
            bool phiUnconfirmed = false; // the homology map rests on repaired or reused evidence
            int phiUnconfirmedCols = 0;
            bool phiRawRevChecked = false;
            bool phiRawRevConsistent = true;
            bool phiPostOptRawRevChecked = false;
            bool phiPostOptRawRevConsistent = true;
            PhiNearbyScreenResult phiNearbyScreen;
            bool usedC2FStats = false;
            auto recordStokes = [&](const CoarseToFineStats& cs) {
                out.qa.coarseFiducialWarnings = cs.coarseFiducialWarnings;
                initDiag = cs.coarseInitDiagnostics;
                phiUnconfirmed = cs.finePhiUnconfirmed;
                phiUnconfirmedCols = cs.finePhiUnconfirmedCols;
                phiRawRevChecked = (cs.finePhiSource != "explicit");
                phiRawRevConsistent = cs.finePhiRawReverseConsistent;
                phiPostOptRawRevChecked = cs.postOptPhiRawReverseChecked;
                phiPostOptRawRevConsistent = cs.postOptPhiRawReverseConsistent;
                phiNearbyScreen = cs.phiNearbyScreen;
                usedC2FStats = true;
                stokesChecked = true;
                stokesFailedA = (cs.fineVA > cs.collarDegOkA) ? (cs.fineVA - cs.collarDegOkA) : 0;
                stokesFailedB = (cs.fineVB > cs.collarDegOkB) ? (cs.fineVB - cs.collarDegOkB) : 0;
            };

            auto runClosedSolve = [&](ManifoldSurfaceMesh& sMeshA,
                                      VertexPositionGeometry& sGeomA,
                                      ManifoldSurfaceMesh& sMeshB,
                                      VertexPositionGeometry& sGeomB,
                                      const std::vector<Landmark>& sLandmarks,
                                      const VertexData<SurfacePoint>* wsPosA,
                                      const VertexData<SurfacePoint>* wsPosB,
                                      const Eigen::MatrixXi* wsPhi,
                                      const Eigen::MatrixXi* wsExactPhi,
                                      VertexData<SurfacePoint>& outMapA,
                                      VertexData<SurfacePoint>& outMapB,
                                      Eigen::MatrixXi& outPhi,
                                      ExtractionStats& outExtStats,
                                      bool& outPhiSymp,
                                      bool& outPhiExact,
                                      bool& outUsedWS) {
                const int g = sMeshA.genus();
                solvedGenus = g;
                const size_t maxV = std::max(sMeshA.nVertices(), sMeshB.nVertices());

                // Fast warm-started banded refinement for closed g >= 1 on outerIter >= 2
                if (g >= 1 && wsPosA != nullptr && wsPosB != nullptr)
                {
                    try
                    {
                        CoarseToFineOptions c2fOpts;
                        c2fOpts.baseCurvature = opts.baseCurvature;
                        c2fOpts.doubleWellCoeff = opts.doubleWellCoeff;
                        c2fOpts.supplementAutoAnchors = opts.supplementAutoAnchors;
                        c2fOpts.numThreads = opts.numThreads;
                        c2fOpts.verbose = false;
                        if (!opts.epsSchedule.empty()) c2fOpts.fineEpsSchedule = opts.epsSchedule;
                        if (opts.maxIterations > 0) c2fOpts.fineMaxIterations = opts.maxIterations;
                        c2fOpts.bandRings = opts.warmStartBandRings;
                        c2fOpts.fineMaxRecenterPasses = (maxV > 5000) ? 1 : 2;

                        WarmStartHint hint;
                        hint.prevExtPosA = wsPosA;
                        hint.prevExtPosB = wsPosB;
                        hint.prevFinePhi = wsPhi;
                        hint.exactFinePhi = wsExactPhi;
                        hint.bandRings = opts.warmStartBandRings;
                        hint.singlePolishStage = false;

                        // Prior-map anchors are heuristic too. Preserve the user's opt-in on warm starts.
                        std::vector<Landmark> wsLandmarks = sLandmarks;
                        if (opts.supplementAutoAnchors && wsLandmarks.empty() && opts.initMode == InitMode::AUTO)
                        {
                            sGeomA.requireVertexPositions();
                            sGeomA.requireMeshLengthScale();
                            sGeomB.requireVertexPositions();
                            sGeomB.requireVertexNormals();
                            const double hA = std::max(1e-12, sGeomA.meshLengthScale);
                            const size_t nVA = sMeshA.nVertices();
                            struct WsCand { size_t vA; size_t vB; double sal; };
                            std::vector<WsCand> cands;
                            cands.reserve(nVA);
                            for (Vertex vA : sMeshA.vertices())
                            {
                                const SurfacePoint spA = (*wsPosA)[vA];
                                if (spA == SurfacePoint()) continue;
                                const size_t iA = vA.getIndex();
                                const size_t iB = spA.nearestVertex().getIndex();
                                const SurfacePoint spBack = (*wsPosB)[sMeshB.vertex(iB)];
                                if (spBack == SurfacePoint()) continue;
                                const Vector3 pA = sGeomA.vertexPositions[vA];
                                const Vector3 pBack = spBack.interpolate(sGeomA.vertexPositions);
                                if ((pBack - pA).norm() > 1.75 * hA) continue;
                                Vector3 nbrMean{0.0, 0.0, 0.0};
                                int deg = 0;
                                for (Vertex nb : vA.adjacentVertices()) { nbrMean += sGeomA.vertexPositions[nb]; ++deg; }
                                if (deg == 0) continue;
                                nbrMean /= static_cast<double>(deg);
                                cands.push_back(WsCand{iA, iB, (pA - nbrMean).norm() / hA});
                            }
                            if (cands.size() >= 8)
                            {
                                std::sort(cands.begin(), cands.end(), [](const WsCand& a, const WsCand& b) {
                                    return a.sal > b.sal;
                                });
                                const size_t skipTop = (cands.size() > 40) ? (cands.size() / 20) : 0;
                                const size_t poolEnd = std::min(cands.size(), skipTop + std::max<size_t>(14, (cands.size() * 65) / 100));
                                std::vector<WsCand> pool(cands.begin() + static_cast<std::ptrdiff_t>(skipTop),
                                                         cands.begin() + static_cast<std::ptrdiff_t>(poolEnd));
                                const size_t kTgt = std::min<size_t>(12, pool.size());
                                std::vector<size_t> picked = {0};
                                std::vector<double> minD2(pool.size(), std::numeric_limits<double>::infinity());
                                for (size_t k = 1; k < kTgt; ++k)
                                {
                                    const Vector3 lp = sGeomA.vertexPositions[sMeshA.vertex(pool[picked.back()].vA)];
                                    size_t bestC = 0;
                                    double bestD2 = -1.0;
                                    for (size_t c = 0; c < pool.size(); ++c)
                                    {
                                        const double d2 = (sGeomA.vertexPositions[sMeshA.vertex(pool[c].vA)] - lp).norm2();
                                        if (d2 < minD2[c]) minD2[c] = d2;
                                        if (minD2[c] > bestD2) { bestD2 = minD2[c]; bestC = c; }
                                    }
                                    if (bestD2 <= (9.0 * hA * hA)) break;
                                    picked.push_back(bestC);
                                }
                                for (size_t ci : picked)
                                {
                                    wsLandmarks.push_back(Landmark{
                                        {SurfacePoint(sMeshA.vertex(pool[ci].vA))},
                                        {SurfacePoint(sMeshB.vertex(pool[ci].vB))},
                                        0.72
                                    });
                                }
                            }
                        }

                        CoarseToFineResult wsRes = runWarmStartedBandedRefinement(
                            sMeshA, sGeomA, sMeshB, sGeomB, hint, wsLandmarks, c2fOpts);

                        const auto& warmStages = wsRes.stats.optimizerStages;
                        out.qa.optimizerStages.insert(out.qa.optimizerStages.end(), warmStages.begin(), warmStages.end());
                        if (!wsRes.stats.stokesAborted &&
                            wsRes.stats.extractionStats.missingA == 0 && wsRes.stats.extractionStats.missingB == 0)
                        {
                            outMapA = std::move(wsRes.extPosA);
                            outMapB = std::move(wsRes.extPosB);
                            outPhi = std::move(wsRes.finePhi);
                            outExtStats = wsRes.stats.extractionStats;
                            outPhiSymp = wsRes.stats.finePhiSymplectic;
                            outPhiExact = wsRes.finePhiExact;
                            outUsedWS = true;
                            out.qa.initialization = "warm";
                            out.qa.autoAnchorCount = wsLandmarks.size() - sLandmarks.size();
                            recordStokes(wsRes.stats);
                            return;
                        }
                        // Always reported: the fallback costs a full registration and used to be invisible.
                        {
                            static std::mutex wsLogMutex;
                            std::lock_guard<std::mutex> lk(wsLogMutex);
                            std::cout << "  [WarmStart fallback] " << subjectName
                                      << (wsRes.stats.stokesAborted ? ": stopped at the winding check" : ": incomplete map")
                                      << ", missing=(" << wsRes.stats.extractionStats.missingA << ","
                                      << wsRes.stats.extractionStats.missingB << "), Stokes=("
                                      << wsRes.stats.collarDegOkA << "/" << wsRes.stats.fineVA << ","
                                      << wsRes.stats.collarDegOkB << "/" << wsRes.stats.fineVB << "), collarTouch=("
                                      << wsRes.stats.collarTouchA << "," << wsRes.stats.collarTouchB
                                      << "), exactPhi=" << (wsExactPhi != nullptr ? "YES" : "NO")
                                      << ", k=" << wsRes.stats.bandRings << std::endl;
                        }
                    }
                    catch (const std::exception& e)
                    {
                        static std::mutex wsExcLogMutex;
                        std::lock_guard<std::mutex> lk(wsExcLogMutex);
                        std::cout << "  [WarmStart fallback] " << subjectName << ": " << e.what() << std::endl;
                    }
                    catch (...)
                    {
                        // Fall through cleanly to full solve if warm-start encountered an edge case
                    }
                }

                outUsedWS = false;

                if (g >= 1 && maxV > opts.denseThresholdVertices)
                {
                    CoarseToFineOptions c2fOpts;
                    c2fOpts.targetCoarseVertices = opts.targetCoarseVertices;
                    c2fOpts.bandRings = opts.bandRings;
                    c2fOpts.initMode = opts.initMode;
                    c2fOpts.baseCurvature = opts.baseCurvature;
                    c2fOpts.doubleWellCoeff = opts.doubleWellCoeff;
                    c2fOpts.supplementAutoAnchors = opts.supplementAutoAnchors;
                    c2fOpts.numThreads = opts.numThreads;
                    c2fOpts.verbose = false;
                    if (!opts.epsSchedule.empty()) c2fOpts.fineEpsSchedule = opts.epsSchedule;
                    if (opts.maxIterations > 0)
                    {
                        c2fOpts.coarseMaxIterations = opts.maxIterations;
                        c2fOpts.fineMaxIterations = opts.maxIterations;
                    }

                    CoarseToFineResult res = runCoarseToFineMatching(
                        sMeshA, sGeomA, sMeshB, sGeomB, sLandmarks, c2fOpts);
                    const auto& stages = res.stats.optimizerStages;
                    out.qa.optimizerStages.insert(out.qa.optimizerStages.end(), stages.begin(), stages.end());
                    outMapA = std::move(res.extPosA);
                    outMapB = std::move(res.extPosB);
                    outPhi = std::move(res.finePhi);
                    outExtStats = res.stats.extractionStats;
                    outPhiSymp = res.stats.finePhiSymplectic;
                    outPhiExact = res.finePhiExact;
                    out.qa.initialization = initModeName(res.stats.chosenInitMode);
                    out.qa.autoAnchorCount = res.stats.coarseInitDiagnostics.autoAnchorCount;
                    recordStokes(res.stats);
                    return;
                }

                // Dense solver path (for g == 0 or medium/small g >= 1 meshes)
                IntegerCoordinatesIntrinsicTriangulation intrA(sMeshA, sGeomA, 1e-3);
                IntegerCoordinatesIntrinsicTriangulation intrB(sMeshB, sGeomB, 1e-3);
                intrA.requireFaceAreas();
                intrB.requireFaceAreas();
                intrA.inputEdgeLengths *= std::sqrt(1.0 / intrA.faceAreas.raw().sum());
                intrB.inputEdgeLengths *= std::sqrt(1.0 / intrB.faceAreas.raw().sum());
                intrA.flipToDelaunay();
                intrB.flipToDelaunay();
                intrA.refreshQuantities();
                intrB.refreshQuantities();

                MinimalMatchingSolver solver(
                    *intrA.intrinsicMesh, *intrB.intrinsicMesh, intrA, intrB, sGeomA, sGeomB);
                solver.options.verbose = false;
                solver.options.numThreads = opts.numThreads;
                solver.options.doubleWellCoeff = opts.doubleWellCoeff;
                solver.options.poincareBaseCurvature = opts.baseCurvature;
                solver.options.supplementAutoAnchors = opts.supplementAutoAnchors;
                solver.options.maxIterations = (opts.maxIterations > 0) ? opts.maxIterations : ((g >= 1) ? 350 : 300);

                if (!sLandmarks.empty())
                {
                    std::vector<Landmark> intrLms;
                    intrLms.reserve(sLandmarks.size());
                    for (const Landmark& lm : sLandmarks)
                    {
                        Landmark clm;
                        clm.weight = lm.weight;
                        clm.atlasLabel = lm.atlasLabel;
                        for (const SurfacePoint& sp : lm.pt_A)
                        {
                            if (sp.type == SurfacePointType::Vertex)
                                clm.pt_A.emplace_back(intrA.intrinsicMesh->vertex(sp.vertex.getIndex()));
                        }
                        for (const SurfacePoint& sp : lm.pt_B)
                        {
                            if (sp.type == SurfacePointType::Vertex)
                                clm.pt_B.emplace_back(intrB.intrinsicMesh->vertex(sp.vertex.getIndex()));
                        }
                        if (!clm.pt_A.empty() && !clm.pt_B.empty()) intrLms.push_back(std::move(clm));
                    }
                    if (!intrLms.empty()) solver.setLandmarks(intrLms);
                }

                PhiInferenceResult phiRes;
                InitMode selectedMode = opts.initMode;
                if (g == 0 && wsPosA != nullptr && wsPosB != nullptr)
                {
                    // Warm-start g=0 directly from previous target faces
                    VertexData<Face> fAB(*intrA.intrinsicMesh), fBA(*intrB.intrinsicMesh);
                    for (Vertex vA : sMeshA.vertices())
                    {
                        SurfacePoint sp = (*wsPosA)[vA];
                        size_t vIdx = (sp != SurfacePoint()) ? sp.nearestVertex().getIndex() : 0;
                        fAB[intrA.intrinsicMesh->vertex(vA.getIndex())] = intrB.intrinsicMesh->vertex(vIdx).halfedge().face();
                    }
                    for (Vertex vB : sMeshB.vertices())
                    {
                        SurfacePoint sp = (*wsPosB)[vB];
                        size_t vIdx = (sp != SurfacePoint()) ? sp.nearestVertex().getIndex() : 0;
                        fBA[intrB.intrinsicMesh->vertex(vB.getIndex())] = intrA.intrinsicMesh->vertex(vIdx).halfedge().face();
                    }
                    solver.initializeFromTargetFaces(fAB, fBA);
                    outUsedWS = true;
                }
                else if (opts.initMode == InitMode::AUTO)
                {
                    selectedMode = solver.autoInitialization(sGeomA.vertexPositions, sGeomB.vertexPositions, true, &phiRes);
                }
                else if (opts.initMode == InitMode::SPECTRAL)
                {
                    solver.spectralInitialization(true, &phiRes);
                }
                else if (opts.initMode == InitMode::PROCRUSTES)
                {
                    solver.procrustesInitialization(sGeomA.vertexPositions, sGeomB.vertexPositions, true, &phiRes);
                }
                else if (opts.initMode == InitMode::CLOSEST)
                {
                    solver.closestPointInitialization(sGeomA.vertexPositions, sGeomB.vertexPositions, true);
                    phiRes.symplecticAtoB = true;
                    phiRes.reverseConsistent = true;
                }
                else
                {
                    throw std::invalid_argument("Unsupported atlas initialization mode");
                }

                initDiag = solver.lastInitDiagnostics;
                out.qa.initialization = outUsedWS ? "warm" : initModeName(selectedMode);
                out.qa.autoAnchorCount = initDiag.autoAnchorCount;
                usedC2FStats = false; // dense solve: the initializer's own report applies
                solver.initializationSection.resize(0);
                releaseUnusedHeapPages();

                auto denseStep = [&](double e) {
                    solver.optimize(e);
                    out.qa.optimizerStages.push_back({"dense", e, solver.lastLbfgsRet, solver.lastLbfgsIters});
                };
                if (!opts.epsSchedule.empty())
                {
                    for (double e : opts.epsSchedule) denseStep(e);
                }
                else if (g >= 1)
                {
                    for (double e : solver.recommendedEpsilonSchedule()) denseStep(e);
                }
                else
                {
                    // Genus 0 keeps the fixed coefficient. The resolution-aware schedule removes the bias on
                    // identical meshes but loosens landmark agreement on the bundled hands example
                    // (0.39 h -> 0.57 h), so it is available through opts.epsSchedule, not the default.
                    denseStep(100.0);
                }

                auto [intrPosA, intrPosB] = solver.extractCorrespondence(&outExtStats);
                outMapA = VertexData<SurfacePoint>(sMeshA);
                for (Vertex vA : sMeshA.vertices())
                {
                    SurfacePoint sp = intrPosA[intrA.intrinsicMesh->vertex(vA.getIndex())];
                    if (sp != SurfacePoint()) outMapA[vA] = intrB.equivalentPointOnInput(sp);
                }
                outMapB = VertexData<SurfacePoint>(sMeshB);
                for (Vertex vB : sMeshB.vertices())
                {
                    SurfacePoint sp = intrPosB[intrB.intrinsicMesh->vertex(vB.getIndex())];
                    if (sp != SurfacePoint()) outMapB[vB] = intrA.equivalentPointOnInput(sp);
                }

                if (g >= 1 && solver.poincare().isBuilt())
                {
                    outPhi = solver.poincare().homologyMap();
                    outPhiSymp = CohomologyBasis::isSymplectic(outPhi, solver.cohomologyA().J, solver.cohomologyB().J);
                    phiNearbyScreen = CohomologyBasis::screenNearbySymplecticCandidates(
                        solver.cohomologyA(), solver.cohomologyB(), outPhi);
                    if (outExtStats.missingA == 0 && outExtStats.missingB == 0)
                    {
                        VertexData<Vertex> vmA = spMapToNearestVerts(*intrA.intrinsicMesh, intrPosA);
                        VertexData<Vertex> vmB = spMapToNearestVerts(*intrB.intrinsicMesh, intrPosB);
                        auto chk = CohomologyBasis::inferHomologyMapConsensus(
                            *intrA.intrinsicMesh, intrA, solver.cohomologyA(),
                            *intrB.intrinsicMesh, intrB, solver.cohomologyB(), vmA, vmB);
                        outPhiExact = (chk.PhiAtoB == outPhi);
                        phiPostOptRawRevChecked = true;
                        phiPostOptRawRevConsistent = chk.rawReverseConsistent;
                    }
                }
                else
                {
                    outPhiSymp = true;
                    outPhiExact = true;
                }
            };

            try
            {
                ExtractionStats extStats;
                bool phiSymp = false, phiExact = false, usedWS = false;

                if (!isOpen)
                {
                    runClosedSolve(meshA, geomA, meshB, geomB, landmarks,
                                   prevExtPosA, prevExtPosB, prevFinePhi, exactFinePhi,
                                   out.extPosA, out.extPosB, out.finePhi,
                                   extStats, phiSymp, phiExact, usedWS);
                }
                else
                {
                    CappedMeshData localCapA, localCapB;
                    const CappedMeshData& capA = (cachedCapA != nullptr && cachedCapA->mesh && cachedCapA->geom)
                                                     ? *cachedCapA
                                                     : (localCapA = capOpenSurfaceMesh(meshA, geomA));
                    const CappedMeshData& capB = (cachedCapB != nullptr && cachedCapB->mesh && cachedCapB->geom)
                                                     ? *cachedCapB
                                                     : (localCapB = capOpenSurfaceMesh(meshB, geomB));

                    std::vector<Landmark> capLms;
                    for (const Landmark& lm : landmarks)
                    {
                        Landmark clm;
                        clm.weight = lm.weight;
                        clm.atlasLabel = lm.atlasLabel;
                        for (const SurfacePoint& sp : lm.pt_A)
                        {
                            if (sp.type == SurfacePointType::Vertex)
                                clm.pt_A.emplace_back(capA.mesh->vertex(sp.vertex.getIndex()));
                        }
                        for (const SurfacePoint& sp : lm.pt_B)
                        {
                            if (sp.type == SurfacePointType::Vertex)
                                clm.pt_B.emplace_back(capB.mesh->vertex(sp.vertex.getIndex()));
                        }
                        if (!clm.pt_A.empty() && !clm.pt_B.empty()) capLms.push_back(std::move(clm));
                    }

                    auto loopPerm = matchBoundaryLoops(capA, capB, capLms, false, opts.numThreads);
                    auto bndLms = buildBoundaryCurveLandmarks(capA, capB, loopPerm, true, 1.0);
                    capLms.insert(capLms.end(), bndLms.begin(), bndLms.end());

                    VertexData<SurfacePoint> capMapA, capMapB;
                    runClosedSolve(*capA.mesh, *capA.geom, *capB.mesh, *capB.geom, capLms,
                                   prevCapExtPosA, prevCapExtPosB, prevFinePhi, exactFinePhi,
                                   capMapA, capMapB, out.finePhi,
                                   extStats, phiSymp, phiExact, usedWS);

                    UncapStats uA, uB;
                    out.extPosA = uncapCorrespondence(meshA, meshB, geomB, capA, capB, capMapA, &uA);
                    out.extPosB = uncapCorrespondence(meshB, meshA, geomA, capB, capA, capMapB, &uB);
                    out.capExtPosA = std::move(capMapA);
                    out.capExtPosB = std::move(capMapB);
                    out.qa.cappedMissingA = extStats.missingA;
                    out.qa.cappedMissingB = extStats.missingB;
                    extStats.missingA = uA.missing;
                    extStats.missingB = uB.missing;
                }

                out.qa.usedWarmStart = usedWS;
                out.qa.phiSymplectic = phiSymp;
                out.qa.phiExact = phiExact;
                out.qa.slicesUniqueA = extStats.uniquePlusOneA;
                out.qa.slicesTotalA = extStats.nSlicesA;
                out.qa.missingA = extStats.missingA;
                out.qa.slicesUniqueB = extStats.uniquePlusOneB;
                out.qa.slicesTotalB = extStats.nSlicesB;
                out.qa.missingB = extStats.missingB;
                out.qa.negativeOnlyB = extStats.negativeOnlyB;
                out.qa.totalFacesB = meshB.nFaces();
                computeMapDistortionAndInversions(meshB, geomB, meshA, geomA, out.extPosB, out.qa.invertedFacesB);
                out.qa.genus = solvedGenus;
                out.qa.negativeOnlyA = extStats.negativeOnlyA;
                out.qa.nonIntegralWindingA = extStats.nonIntegralWindingA;
                out.qa.nonIntegralWindingB = extStats.nonIntegralWindingB;
                out.qa.poseAmbiguous = initDiag.available && initDiag.poseAmbiguous;
                out.qa.phiRepaired = usedC2FStats ? phiUnconfirmed : (initDiag.available && initDiag.phiRepaired);
                out.qa.phiRepairedCols =
                    usedC2FStats ? phiUnconfirmedCols : (initDiag.available ? initDiag.phiRepairedCols : 0);
                out.qa.phiRawReverseChecked =
                    usedC2FStats ? phiRawRevChecked : (initDiag.available && initDiag.phiRawReverseChecked);
                out.qa.phiRawReverseConsistent =
                    usedC2FStats ? phiRawRevConsistent : (!initDiag.available || initDiag.phiRawReverseConsistent);
                out.qa.phiPostOptRawReverseChecked = phiPostOptRawRevChecked;
                out.qa.phiPostOptRawReverseConsistent = phiPostOptRawRevConsistent;
                if (phiNearbyScreen.checked)
                {
                    out.qa.phiNearbyChecked = true;
                    out.qa.phiHodgeDistortion = phiNearbyScreen.activeHodgeDistortion;
                    out.qa.phiBestNearbyHodgeDistortion = phiNearbyScreen.bestNearbyHodgeDistortion;
                    out.qa.phiBestNearbySource = phiNearbyScreen.bestNearbySource;
                }
                out.qa.reflectionFitsBetter = initDiag.available && initDiag.reflectionFitsBetter;
                out.qa.stokesChecked = stokesChecked;
                out.qa.stokesFailedA = stokesFailedA;
                out.qa.stokesFailedB = stokesFailedB;
                out.qa.symDirichletA = computeMapDistortionAndInversions(
                    meshA, geomA, meshB, geomB, out.extPosA, out.qa.invertedFacesA);
                out.qa.succeeded = (out.qa.missingA == 0);
            }
            catch (const std::exception& e)
            {
                out.qa.succeeded = false;
                out.qa.errorMessage = e.what();
            }

            const auto t1 = std::chrono::high_resolution_clock::now();
            out.qa.runtimeMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
            releaseUnusedHeapPages();
            return out;
        }
    } // namespace

    std::vector<SubjectEntry> discoverCohortSubjects(const std::string& dirOrManifest)
    {
        namespace fs = std::filesystem;
        std::vector<SubjectEntry> entries;
        const fs::path p(dirOrManifest);
        std::error_code ec;

        if (fs::is_directory(p, ec))
        {
            std::vector<fs::path> meshPaths;
            for (const auto& item : fs::directory_iterator(p, ec))
            {
                if (!item.is_regular_file(ec)) continue;
                const fs::path fp = item.path();
                if (fp.filename().string().rfind(".", 0) == 0) continue; // skip hidden files
                if (isSupportedMeshExtension(fp)) meshPaths.push_back(fp);
            }
            std::sort(meshPaths.begin(), meshPaths.end(), [](const fs::path& a, const fs::path& b) {
                return a.filename().string() < b.filename().string();
            });
            for (const fs::path& mp : meshPaths)
            {
                SubjectEntry se;
                se.name = mp.stem().string();
                se.meshPath = mp.string();
                se.landmarkPath = findSidecarLandmark(mp);
                entries.push_back(std::move(se));
            }
        }
        else if (fs::is_regular_file(p, ec))
        {
            // Plain text manifest (one mesh path per line, optional tab/comma landmark path)
            std::ifstream in(p);
            if (!in) throw std::runtime_error("discoverCohortSubjects: failed to open manifest " + dirOrManifest);
            const fs::path baseDir = p.parent_path();
            std::string line;
            while (std::getline(in, line))
            {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                size_t b = 0;
                while (b < line.size() && std::isspace(static_cast<unsigned char>(line[b]))) ++b;
                if (b >= line.size() || line[b] == '#') continue;
                line = line.substr(b);

                // Support simple "mesh_path[,landmark_path]" or JSON quoted mesh paths
                if (line.find(".vtk") == std::string::npos && line.find(".obj") == std::string::npos &&
                    line.find(".ply") == std::string::npos && line.find(".off") == std::string::npos)
                {
                    continue;
                }
                // Strip quotes / trailing commas if manifest is a simple JSON array
                std::string cleaned;
                for (char c : line)
                {
                    if (c == '"' || c == '[' || c == ']') continue;
                    cleaned.push_back(c);
                }
                while (!cleaned.empty() && (cleaned.back() == ',' || std::isspace(static_cast<unsigned char>(cleaned.back()))))
                    cleaned.pop_back();

                std::string mPathStr = cleaned;
                std::string lmPathStr;
                const size_t comma = cleaned.find(',');
                if (comma != std::string::npos)
                {
                    mPathStr = cleaned.substr(0, comma);
                    lmPathStr = cleaned.substr(comma + 1);
                }
                fs::path mp(mPathStr);
                if (mp.is_relative() && !baseDir.empty()) mp = baseDir / mp;
                SubjectEntry se;
                se.name = mp.stem().string();
                se.meshPath = mp.string();
                if (!lmPathStr.empty())
                {
                    fs::path lmp(lmPathStr);
                    if (lmp.is_relative() && !baseDir.empty()) lmp = baseDir / lmp;
                    se.landmarkPath = lmp.string();
                }
                else
                {
                    se.landmarkPath = findSidecarLandmark(mp);
                }
                entries.push_back(std::move(se));
            }
        }
        else
        {
            throw std::runtime_error("discoverCohortSubjects: path does not exist: " + dirOrManifest);
        }

        // Subjects are named by file stem and exported as <name>_resampled.vtk. Different files can share a
        // stem (p01/femur.vtk and p02/femur.vtk, or a.vtk next to a.obj), and names that differ only in
        // characters the file-name sanitiser drops collide on disk. Every subject must get a distinct
        // output name, otherwise exports overwrite each other and pc_scores.csv repeats a label.
        {
            std::map<std::string, std::vector<size_t>> groups;
            for (size_t i = 0; i < entries.size(); ++i) groups[sanitizeFilenameStem(entries[i].name)].push_back(i);
            bool renamed = false;
            for (const auto& kv : groups)
            {
                if (kv.second.size() < 2) continue;
                renamed = true;
                std::set<std::string> parents, exts;
                for (size_t i : kv.second)
                {
                    const fs::path mp(entries[i].meshPath);
                    parents.insert(mp.parent_path().filename().string());
                    exts.insert(mp.extension().string());
                }
                const bool byParent = parents.size() == kv.second.size() && parents.count("") == 0;
                const bool byExt = exts.size() == kv.second.size();
                for (size_t i : kv.second)
                {
                    const fs::path mp(entries[i].meshPath);
                    if (byParent)
                    {
                        entries[i].name = mp.parent_path().filename().string() + "_" + entries[i].name;
                    }
                    else if (byExt)
                    {
                        std::string ext = mp.extension().string();
                        if (!ext.empty() && ext[0] == '.') ext.erase(0, 1);
                        entries[i].name += "_" + ext;
                    }
                }
            }
            // Whatever is still ambiguous gets a numeric suffix, in discovery order.
            std::set<std::string> used;
            for (auto& e : entries)
            {
                std::string candidate = e.name;
                int suffix = 2;
                while (!used.insert(sanitizeFilenameStem(candidate)).second)
                {
                    candidate = e.name + "_" + std::to_string(suffix++);
                    renamed = true;
                }
                e.name = candidate;
            }
            if (renamed)
            {
                std::cerr << "[CohortAtlas] Note: some subjects share a file name; they were given distinct names:";
                for (const auto& e : entries) std::cerr << " " << e.name;
                std::cerr << std::endl;
            }
        }

        return entries;
    }

    CohortAtlasResult runCohortAtlas(const std::vector<SubjectEntry>& subjects,
                                     const CohortAtlasOptions& opts)
    {
        CohortAtlasResult res;
        if (subjects.size() < 2)
        {
            res.success = false;
            res.errorMessage = "runCohortAtlas requires at least 2 subjects (got " +
                               std::to_string(subjects.size()) + ").";
            return res;
        }

        const size_t nSub = subjects.size();
        std::vector<std::string> names(nSub);
        std::vector<std::unique_ptr<ManifoldSurfaceMesh>> meshes(nSub);
        std::vector<std::unique_ptr<VertexPositionGeometry>> geoms(nSub);

        // What each file says about its coordinate system, and how component cleanup renumbered its vertices.
        // Landmark loading needs both (fiducial conversion, and remapping of index-based .pinned landmarks).
        std::vector<MeshFileInfo> meshInfos(nSub);
        std::vector<std::vector<size_t>> cleanupOldToNew(nSub);
        std::vector<std::string> cleanupLogs(nSub);

        parallelFor(0, nSub, opts.numThreads, [&](size_t i) {
            const SubjectEntry& se = subjects[i];
            MeshFileInfo info;
            auto [m, g] = readManifoldSurfaceMeshAuto(se.meshPath, &info);
            std::vector<size_t> oldToNew;
            if (opts.keepLargestComponent && m->nConnectedComponents() > 1)
            {
                auto clean = keepLargestConnectedComponent(m, g);
                if (clean.modified) oldToNew = std::move(clean.oldToNewVertex);
                if (opts.verbose && clean.modified)
                {
                    cleanupLogs[i] = "[CohortAtlas] Cleaned '" + se.name + "': " +
                                     std::to_string(clean.originalComponents) + " components -> 1 (removed " +
                                     std::to_string(clean.removedFaces) + " faces)";
                }
            }
            meshInfos[i] = std::move(info);
            cleanupOldToNew[i] = std::move(oldToNew);
            names[i] = se.name.empty() ? std::filesystem::path(se.meshPath).stem().string() : se.name;
            meshes[i] = std::move(m);
            geoms[i] = std::move(g);
        });
        if (opts.verbose)
        {
            for (const auto& msg : cleanupLogs)
            {
                if (!msg.empty()) std::cout << msg << std::endl;
            }
        }

        // Only an omitted selector means "choose a medoid". A bare filename
        // is resolved in the cohort, independent of Houdini's working directory.
        CohortAtlasOptions effOpts = opts;
        int tplIdx = opts.templateIndex;
        if (tplIdx < -1 || (tplIdx >= 0 && static_cast<size_t>(tplIdx) >= nSub))
            throw std::runtime_error("Template index out of range for " + std::to_string(nSub) + " subjects");
        if (opts.fixedTemplate && tplIdx < 0 && opts.templatePath.empty())
            throw std::runtime_error("--fixed-template requires an explicit --template");
        if (!opts.templatePath.empty())
        {
            if (tplIdx >= 0) throw std::runtime_error("Specify either a template index or a path");
            namespace fs = std::filesystem;
            const fs::path tp(opts.templatePath);
            for (size_t i = 0; i < nSub; ++i)
            {
                const fs::path member(subjects[i].meshPath);
                std::error_code ec;
                const bool matches = tp.has_parent_path()
                    ? fs::equivalent(member, tp, ec)
                    : (names[i] == opts.templatePath || member.filename() == tp);
                if (!matches) continue;
                if (tplIdx >= 0)
                    throw std::runtime_error("Ambiguous template '" + opts.templatePath + "'. Use a cohort index.");
                tplIdx = static_cast<int>(i);
            }
            if (tplIdx < 0 && !fs::is_regular_file(tp))
                throw std::runtime_error("Unknown template '" + opts.templatePath +
                                         "'. Supply a cohort index, unique name or existing mesh.");
            effOpts.templateIndex = tplIdx;
            if (tplIdx >= 0) effOpts.templatePath.clear();
        }

        // Load optional paired landmarks between selected template (once known) and subjects.
        // Handles both cohort-member templates (restricting auto-medoid to landmarked subjects)
        // and external templates (with explicit/sidecar template landmarks or 1-shot auto transfer).
        std::vector<std::vector<Landmark>> subjectLms(subjects.size());
        std::vector<size_t> landmarkedIndices;
        LandmarkLoadReport templateSites;
        std::optional<SubjectRegistrationQA> seedRegistration;
        // SurfacePoint handles for an external template must outlive the remapping step.
        std::unique_ptr<ManifoldSurfaceMesh> externalLandmarkMesh;
        for (size_t i = 0; i < subjects.size(); ++i)
        {
            if (!subjects[i].landmarkPath.empty()) landmarkedIndices.push_back(i);
        }
        const bool useExternalTemplate = !effOpts.templatePath.empty();
        if (!opts.templateLandmarkPath.empty())
        {
            if (!useExternalTemplate)
                throw std::runtime_error("--template-landmarks is only for an external template. "
                                         "Use the cohort member's landmark sidecar or manifest entry.");
            if (landmarkedIndices.empty())
                throw std::runtime_error("Template landmarks require at least one subject landmark file");
            if (!std::filesystem::is_regular_file(opts.templateLandmarkPath))
                throw std::runtime_error("Missing template landmarks: " + opts.templateLandmarkPath);
        }

        if (!landmarkedIndices.empty() && !useExternalTemplate)
        {
            std::vector<MeshTopologyReport> preReps;
            preReps.reserve(meshes.size());
            for (size_t i = 0; i < meshes.size(); ++i)
                preReps.push_back(inspectMeshTopology(*meshes[i], *geoms[i], names[i], false));
            const int chosenTpl = tplIdx >= 0
                                      ? tplIdx
                                      : selectMedoidTemplateIndex(meshes, geoms, preReps, &landmarkedIndices);
            effOpts.templateIndex = chosenTpl;
            const size_t tpl = static_cast<size_t>(chosenTpl);
            if (!subjects[tpl].landmarkPath.empty())
            {
                const std::string& tplLmPath = subjects[tpl].landmarkPath;
                std::vector<std::string> withoutLandmarks;
                for (size_t i = 0; i < subjects.size(); ++i)
                {
                    if (i == tpl && landmarkedIndices.size() > 1) continue;
                    if (subjects[i].landmarkPath.empty())
                    {
                        withoutLandmarks.push_back(names[i]);
                        continue;
                    }
                    LandmarkLoadOptions lmOpts;
                    lmOpts.meshCoordinateSystemA = meshInfos[tpl].coordinateSystem;
                    lmOpts.meshCoordinateSystemB = meshInfos[i].coordinateSystem;
                    lmOpts.oldToNewVertexA = cleanupOldToNew[tpl].empty() ? nullptr : &cleanupOldToNew[tpl];
                    lmOpts.oldToNewVertexB = cleanupOldToNew[i].empty() ? nullptr : &cleanupOldToNew[i];
                    LandmarkLoadReport lmReport;
                    try
                    {
                        subjectLms[i] = loadAtlasLandmarks(
                            tplLmPath, subjects[i].landmarkPath,
                            *meshes[tpl], *geoms[tpl], *meshes[i], *geoms[i], lmOpts, lmReport);
                        templateSites = lmReport;
                    }
                    catch (const std::exception& e)
                    {
                        throw std::runtime_error("landmarks of subject '" + names[i] + "' (" + subjects[i].landmarkPath +
                                                 ") against template '" + names[tpl] + "' (" + tplLmPath + "): " + e.what());
                    }
                    for (const std::string& w : lmReport.warnings)
                    {
                        std::cerr << "[CohortAtlas] Landmark warning for '" << names[i] << "': " << w << std::endl;
                    }
                }
                if (!withoutLandmarks.empty())
                {
                    std::cerr << "[CohortAtlas] Warning: " << withoutLandmarks.size()
                              << " subject(s) have no landmark file and are registered without landmarks:";
                    for (const auto& n : withoutLandmarks) std::cerr << " " << n;
                    std::cerr << std::endl;
                }
            }
            else
            {
                throw std::runtime_error("Template '" + names[tpl] + "' has no landmark file for the guided cohort. "
                                         "Supply its sidecar or choose a guided template.");
            }
        }
        else if (!landmarkedIndices.empty() && useExternalTemplate)
        {
            std::string tplLmPath = !opts.templateLandmarkPath.empty()
                                        ? opts.templateLandmarkPath
                                        : findSidecarLandmark(std::filesystem::path(opts.templatePath));
            MeshFileInfo extInfo;
            auto [extM, extG] = readManifoldSurfaceMeshAuto(opts.templatePath, &extInfo);
            std::vector<size_t> extOldToNew;
            if (opts.keepLargestComponent && extM->nConnectedComponents() > 1)
            {
                auto clean = keepLargestConnectedComponent(extM, extG);
                if (clean.modified) extOldToNew = std::move(clean.oldToNewVertex);
            }

            if (!tplLmPath.empty())
            {
                std::vector<std::string> withoutLandmarks;
                for (size_t i = 0; i < subjects.size(); ++i)
                {
                    if (subjects[i].landmarkPath.empty())
                    {
                        withoutLandmarks.push_back(names[i]);
                        continue;
                    }
                    LandmarkLoadOptions lmOpts;
                    lmOpts.meshCoordinateSystemA = extInfo.coordinateSystem;
                    lmOpts.meshCoordinateSystemB = meshInfos[i].coordinateSystem;
                    lmOpts.oldToNewVertexA = extOldToNew.empty() ? nullptr : &extOldToNew;
                    lmOpts.oldToNewVertexB = cleanupOldToNew[i].empty() ? nullptr : &cleanupOldToNew[i];
                    LandmarkLoadReport lmReport;
                    try
                    {
                        subjectLms[i] = loadAtlasLandmarks(
                            tplLmPath, subjects[i].landmarkPath,
                            *extM, *extG, *meshes[i], *geoms[i], lmOpts, lmReport);
                        templateSites = lmReport;
                    }
                    catch (const std::exception& e)
                    {
                        throw std::runtime_error("landmarks of subject '" + names[i] + "' (" + subjects[i].landmarkPath +
                                                 ") against external template '" + opts.templatePath + "' (" + tplLmPath + "): " + e.what());
                    }
                    for (const std::string& w : lmReport.warnings)
                    {
                        std::cerr << "[CohortAtlas] Landmark warning for '" << names[i] << "': " << w << std::endl;
                    }
                }
                if (!withoutLandmarks.empty())
                {
                    std::cerr << "[CohortAtlas] Warning: " << withoutLandmarks.size()
                              << " subject(s) have no landmark file and are registered without landmarks:";
                    for (const auto& n : withoutLandmarks) std::cerr << " " << n;
                    std::cerr << std::endl;
                }
            }
            else
            {
                // External template has no landmark file: 1-shot transfer from medoid landmarked subject.
                std::vector<MeshTopologyReport> preReps;
                preReps.reserve(meshes.size());
                for (size_t i = 0; i < meshes.size(); ++i)
                    preReps.push_back(inspectMeshTopology(*meshes[i], *geoms[i], names[i], false));
                const size_t seedIdx = static_cast<size_t>(
                    selectMedoidTemplateIndex(meshes, geoms, preReps, &landmarkedIndices));
                if (opts.verbose)
                {
                    std::cout << "[CohortAtlas] External template has no landmark file; transferring landmarks "
                              << "from medoid subject '" << names[seedIdx] << "' onto external template..." << std::endl;
                }
                // Pair each subject against the seed itself. The Slicer loader joins by
                // verified label, and positional lines and curves keep their own order.
                for (size_t i : landmarkedIndices)
                {
                    LandmarkLoadOptions lmOpts;
                    lmOpts.meshCoordinateSystemA = meshInfos[seedIdx].coordinateSystem;
                    lmOpts.meshCoordinateSystemB = meshInfos[i].coordinateSystem;
                    lmOpts.oldToNewVertexA = cleanupOldToNew[seedIdx].empty() ? nullptr : &cleanupOldToNew[seedIdx];
                    lmOpts.oldToNewVertexB = cleanupOldToNew[i].empty() ? nullptr : &cleanupOldToNew[i];
                    subjectLms[i] = loadAtlasLandmarks(
                        subjects[seedIdx].landmarkPath, subjects[i].landmarkPath,
                        *meshes[seedIdx], *geoms[seedIdx], *meshes[i], *geoms[i], lmOpts, templateSites);
                }
                PairRegistrationOutput seedReg = registerTemplateToSubject(
                    *extM, *extG, *meshes[seedIdx], *geoms[seedIdx], names[seedIdx], 1, {}, effOpts);
                const auto seedVerdict = evaluateSubjectQA(seedReg.qa);
                if (seedVerdict.passed())
                {
                    seedRegistration = seedReg.qa;
                    extG->requireVertexPositions();
                    for (size_t i : landmarkedIndices)
                    {
                        for (auto& lm : subjectLms[i])
                        {
                            for (auto& point : lm.pt_A)
                            {
                                const auto mapped = seedReg.extPosB[point.nearestVertex()];
                                if (mapped == SurfacePoint())
                                    throw std::runtime_error("Unmapped seed landmark for subject " + names[i]);
                                const Vertex snapped = mapped.nearestVertex();
                                if (!lm.atlasLabel.empty())
                                    lm.snapDistanceA = (mapped.interpolate(extG->vertexPositions) -
                                                       extG->vertexPositions[snapped]).norm();
                                point = SurfacePoint(snapped);
                            }
                        }
                        checkNamedSites(subjectLms[i], "external seed transfer to " + opts.templatePath,
                                        subjects[i].landmarkPath);
                    }
                }
                else
                {
                    CohortAtlasResult rejected;
                    rejected.qaRejected = true;
                    rejected.errorMessage = formatRegistrationQA(seedVerdict, "external landmark transfer");
                    return rejected;
                }
            }
            externalLandmarkMesh = std::move(extM);
        }

        auto result = runCohortAtlasInMemory(names, meshes, geoms, subjectLms, effOpts);
        result.templateLandmarkLabels = std::move(templateSites.pairedLabels);
        result.templateCurveType = std::move(templateSites.curveType);
        result.seedRegistration = std::move(seedRegistration);
        return result;
    }

    CohortAtlasResult runCohortAtlasInMemory(
        const std::vector<std::string>& names,
        std::vector<std::unique_ptr<ManifoldSurfaceMesh>>& meshes,
        std::vector<std::unique_ptr<VertexPositionGeometry>>& geoms,
        const std::vector<std::vector<Landmark>>& subjectLandmarks,
        const CohortAtlasOptions& opts)
    {
        const auto tTotal0 = std::chrono::high_resolution_clock::now();
        CohortAtlasResult res;
        const size_t N = meshes.size();
        if (N < 2 || geoms.size() != N)
        {
            res.success = false;
            res.errorMessage = "runCohortAtlasInMemory requires at least 2 matched (mesh, geom) pairs.";
            return res;
        }

        res.subjectNames.resize(N);
        for (size_t i = 0; i < N; ++i)
        {
            res.subjectNames[i] = (i < names.size() && !names[i].empty())
                                      ? names[i]
                                      : ("subject_" + std::to_string(i));
        }

        // Step 0: Optional component cleanup + Topology Pre-Flight
        // Defer shortest-loop extraction until a topology mismatch is actually detected.
        std::vector<MeshTopologyReport> reports;
        reports.reserve(N);
        for (size_t i = 0; i < N; ++i)
        {
            if (opts.keepLargestComponent && meshes[i]->nConnectedComponents() > 1)
            {
                keepLargestConnectedComponent(meshes[i], geoms[i]);
            }
            reports.push_back(inspectMeshTopology(*meshes[i], *geoms[i], res.subjectNames[i], false));
        }

        res.topologyCheck = validateCohortTopology(reports);
        if (!res.topologyCheck.compatible)
        {
            for (size_t i = 0; i < N; ++i)
            {
                reports[i] = inspectMeshTopology(*meshes[i], *geoms[i], res.subjectNames[i], true, 6);
            }
            res.topologyCheck = validateCohortTopology(reports);
            res.success = false;
            res.errorMessage = res.topologyCheck.diagnosticSummary;
            return res;
        }

        // Step 1: Initial template selection (external file, user-specified cohort member, or automatic medoid)
        int tplIdx = opts.templateIndex;
        bool useExternalTemplate = false;
        std::string templateLabel;
        std::vector<std::vector<size_t>> templateFaces;

        if (tplIdx < -1 || (tplIdx >= 0 && static_cast<size_t>(tplIdx) >= N) ||
            (tplIdx < 0 && !opts.templatePath.empty() && !std::filesystem::is_regular_file(opts.templatePath)) ||
            (tplIdx < 0 && opts.templatePath.empty() && opts.fixedTemplate))
        {
            res.errorMessage = "Invalid explicit atlas template";
            return res;
        }
        if (tplIdx < 0 && !opts.templatePath.empty())
        {
            useExternalTemplate = true;
            templateLabel = std::filesystem::path(opts.templatePath).stem().string();
            auto [extM, extG] = readManifoldSurfaceMeshAuto(opts.templatePath);
            if (opts.keepLargestComponent && extM->nConnectedComponents() > 1)
            {
                keepLargestConnectedComponent(extM, extG);
            }
            MeshTopologyReport extRep = inspectMeshTopology(*extM, *extG, templateLabel, false);
            if (extRep.genus != res.topologyCheck.expectedGenus ||
                extRep.nBoundaryLoops != res.topologyCheck.expectedBoundaryLoops)
            {
                res.success = false;
                res.errorMessage = "External template '" + opts.templatePath + "' topology (g=" +
                                   std::to_string(extRep.genus) + ", b=" + std::to_string(extRep.nBoundaryLoops) +
                                   ") does not match cohort topology (g=" +
                                   std::to_string(res.topologyCheck.expectedGenus) + ", b=" +
                                   std::to_string(res.topologyCheck.expectedBoundaryLoops) + ").";
                return res;
            }
            extG->requireVertexPositions();
            std::vector<Vector3> tVerts(extM->nVertices());
            for (Vertex v : extM->vertices()) tVerts[v.getIndex()] = extG->vertexPositions[v];
            templateFaces = extM->getFaceVertexList();
            std::tie(res.templateMesh, res.templateGeom) = makeManifoldSurfaceMeshAndGeometry(templateFaces, tVerts);
            res.initialTemplateIndex = -1;
        }
        else
        {
            if (tplIdx < 0)
            {
                tplIdx = selectMedoidTemplateIndex(meshes, geoms, reports);
            }
            res.initialTemplateIndex = tplIdx;
            templateLabel = res.subjectNames[static_cast<size_t>(tplIdx)];

            // Build clean copy of initial template connectivity & positions
            // Keep exact templateFaces so any worker-local template clone has identical element ordering.
            auto& srcM = *meshes[static_cast<size_t>(tplIdx)];
            auto& srcG = *geoms[static_cast<size_t>(tplIdx)];
            srcG.requireVertexPositions();
            std::vector<Vector3> tVerts(srcM.nVertices());
            for (Vertex v : srcM.vertices()) tVerts[v.getIndex()] = srcG.vertexPositions[v];
            templateFaces = srcM.getFaceVertexList();
            std::tie(res.templateMesh, res.templateGeom) = makeManifoldSurfaceMeshAndGeometry(templateFaces, tVerts);
        }
        const size_t nVT = res.templateMesh->nVertices();
        res.templateGeom->requireMeshLengthScale();
        const double templateMeanEdge = res.templateGeom->meshLengthScale;

        // Record ordered unique template landmark vertex indices so the Fréchet mean
        // quality guard preserves them and exportCohortAtlasBundle emits atlas_template.mrk.json/.pinned.
        {
            std::set<size_t> seenTplLmVerts;
            for (const auto& lms : subjectLandmarks)
            {
                if (lms.empty()) continue;
                const auto groups = guideGroups(lms);
                if (res.templateLandmarkGroups.empty()) res.templateLandmarkGroups = groups;
                else if (res.templateLandmarkGroups != groups)
                    throw std::runtime_error("Subjects disagree on ordered template landmark groups");
                for (const Landmark& lm : lms)
                {
                    for (const SurfacePoint& sp : lm.pt_A)
                    {
                        if (sp == SurfacePoint()) continue;
                        const size_t vi = sp.nearestVertex().getIndex();
                        if (vi < nVT && seenTplLmVerts.insert(vi).second)
                        {
                            res.templateLandmarkVertices.push_back(vi);
                        }
                    }
                }
            }
        }

        if (opts.verbose)
        {
            std::cout << "[CohortAtlas] Starting "
                      << (opts.fixedTemplate ? "Fixed-Template" : (std::to_string(opts.outerIterations) + "-iter Deterministic Fréchet Mean"))
                      << " Atlas on N=" << N << " subjects (g=" << res.topologyCheck.expectedGenus
                      << ", b=" << res.topologyCheck.expectedBoundaryLoops
                      << ", " << (useExternalTemplate ? "external template='" : "initial template='")
                      << templateLabel << "', V_T=" << nVT
                      << ", mode=" << (opts.shapeSpace ? "ShapeSpace" : "FormSpace") << ")"
                      << std::endl;
        }

        // Keep prior iteration correspondences, template positions, & fine Phi for exact algebraic
        // homology transfer Phi^(t) = Phi^(t-1) * Psi_{T^(t) -> T^(t-1)} in Sp(2g, Z) on iter t >= 2
        std::vector<VertexData<SurfacePoint>> prevExtA(N), prevExtB(N);
        std::vector<VertexData<SurfacePoint>> prevCapExtA(N), prevCapExtB(N);
        std::vector<Eigen::MatrixXi> prevPhi(N);

        // For open-surface cohorts (b >= 1), precompute subject hole caps ONCE across all outer iterations.
        const bool isOpenCohort = (res.topologyCheck.expectedBoundaryLoops > 0);
        std::vector<CappedMeshData> cachedSubjectCaps(isOpenCohort ? N : 0);
        if (isOpenCohort)
        {
            parallelFor(0, N, opts.numThreads, [&](size_t i) {
                cachedSubjectCaps[i] = capOpenSurfaceMesh(*meshes[i], *geoms[i]);
            });
        }
        CappedMeshData prevTemplateCap;
        // A warm start keeps the homology class of the previous iteration, so a map that had no independent
        // confirmation then has none now. These carry that caveat forward until a full solve replaces it.
        std::vector<char> prevPhiUnconfirmed(N, 0);
        std::vector<int> prevPhiUnconfirmedCols(N, 0);
        std::vector<char> prevPhiRawRevFailed(N, 0);
        std::vector<uint8_t> hasPrevMap(N, 0);
        std::vector<uint8_t> prevIsSyntheticIdentity(N, 0);
        double lastTemplateShiftMM = 0.0;
        Eigen::MatrixXd prevTemplatePosV3 = positionsToMatrix(*res.templateMesh, res.templateGeom->vertexPositions);

        const int maxOuter = opts.fixedTemplate ? 1 : std::max(1, opts.outerIterations);
        std::vector<Eigen::MatrixXd> resampledRaw(N, Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(nVT), 3));
        GPAResult lastGPA;

        for (int iter = 1; iter <= maxOuter; ++iter)
        {
            const auto tIter0 = std::chrono::high_resolution_clock::now();
            std::vector<SubjectRegistrationQA> iterQA(N);

            // On outer iter t >= 2 (closed g >= 1), compute ONCE the exact identity-map basis change
            // Psi_{T^(t) -> T^(t-1)} in Sp(2g, Z) so every warm-started subject receives its exact
            // symplectic fine Phi without noisy fine-level loop pushforward!
            Eigen::MatrixXi psiCurToPrev;
            bool hasPsiCurToPrev = false;
            if (iter >= 2 && res.topologyCheck.expectedBoundaryLoops == 0 && res.topologyCheck.expectedGenus >= 1)
            {
                hasPsiCurToPrev = computeTemplateIdentityBasisChange(
                    *res.templateMesh, *res.templateGeom, prevTemplatePosV3, psiCurToPrev);
            }

            // Collect subjects to register in this outer iteration (handling iter-1 self-identity upfront)
            std::vector<size_t> regTasks;
            regTasks.reserve(N);
            for (size_t i = 0; i < N; ++i)
            {
                const bool isSelfOnIter1 = (iter == 1 && static_cast<int>(i) == tplIdx);
                if (isSelfOnIter1)
                {
                    // Exact identity map on iteration 1 for the initial template subject itself (0 ms)
                    resampledRaw[i] = positionsToMatrix(*res.templateMesh, res.templateGeom->vertexPositions);
                    prevExtA[i] = VertexData<SurfacePoint>(*res.templateMesh);
                    prevExtB[i] = VertexData<SurfacePoint>(*meshes[i]);
                    for (size_t v = 0; v < nVT; ++v)
                    {
                        prevExtA[i][res.templateMesh->vertex(v)] = SurfacePoint(meshes[i]->vertex(v));
                        prevExtB[i][meshes[i]->vertex(v)] = SurfacePoint(res.templateMesh->vertex(v));
                    }
                    if (res.topologyCheck.expectedGenus >= 1 && res.topologyCheck.expectedBoundaryLoops == 0)
                    {
                        // Compute exact homology basis-change between freshly reconstructed templateMesh
                        // and meshes[i] (their edge/halfedge ordering can differ after getFaceVertexList(),
                        // so assuming Identity(2g) can silently permute/flip EW basis loops!).
                        Eigen::MatrixXi selfPhi;
                        if (computeIdentityBasisChangeBetweenMeshes(
                                *res.templateMesh, *res.templateGeom, *meshes[i], *geoms[i], selfPhi))
                        {
                            prevPhi[i] = std::move(selfPhi);
                        }
                        else
                        {
                            // The basis change could not be computed; the identity is a guess.
                            const int twoG = 2 * res.topologyCheck.expectedGenus;
                            prevPhi[i] = Eigen::MatrixXi::Identity(twoG, twoG);
                            prevPhiUnconfirmed[i] = 1;
                            prevPhiRawRevFailed[i] = 1;
                        }
                    }
                    hasPrevMap[i] = 1;
                    prevIsSyntheticIdentity[i] = 1;

                    SubjectRegistrationQA qa;
                    qa.name = res.subjectNames[i];
                    qa.outerIter = iter;
                    qa.usedWarmStart = false;
                    qa.initialization = "identity";
                    qa.succeeded = true;
                    qa.phiExact = true;
                    qa.phiSymplectic = true;
                    qa.originalVerticesA = nVT;
                    qa.originalVerticesB = meshes[i]->nVertices();
                    qa.slicesUniqueA = nVT;
                    qa.slicesTotalA = nVT;
                    qa.slicesTotalB = qa.slicesUniqueB = nVT;
                    qa.totalFacesB = meshes[i]->nFaces();
                    qa.missingA = 0;
                    qa.invertedFacesA = 0;
                    qa.totalFacesA = res.templateMesh->nFaces();
                    qa.symDirichletA = 2.0;
                    qa.runtimeMs = 0.0;
                    qa.genus = res.topologyCheck.expectedGenus;
                    qa.nLandmarks = 3; // the template mapped to itself is exact; no landmark caveat applies
                    iterQA[i] = qa;
                    continue;
                }
                regTasks.push_back(i);
            }

            // Precompute template hole cap ONCE per outer iteration for open-surface cohorts.
            CappedMeshData curTemplateCap;
            if (isOpenCohort)
            {
                curTemplateCap = capOpenSurfaceMesh(*res.templateMesh, *res.templateGeom);
            }

            // Determine subject-level worker count (bounded by cores & memory budget for auto mode)
            const size_t totalThreads = resolveNumThreads(opts.numThreads);
            size_t nWorkers = 1;
            if (opts.numThreads != 1 && regTasks.size() > 1)
            {
                if (opts.subjectWorkers > 0)
                {
                    nWorkers = std::min(regTasks.size(), static_cast<size_t>(opts.subjectWorkers));
                }
                else
                {
                    const int gExp = res.topologyCheck.expectedGenus;
                    const double estWorkerMB =
                        (nVT > opts.denseThresholdVertices)
                            ? 1250.0
                            : ((gExp >= 1)
                                   ? (120.0 + (static_cast<double>(nVT) * static_cast<double>(nVT) * 240.0) / (1024.0 * 1024.0))
                                   : (60.0 + (static_cast<double>(nVT) * static_cast<double>(nVT) * 80.0) / (1024.0 * 1024.0)));
                    const size_t maxByMem = std::max<size_t>(
                        1, static_cast<size_t>(std::floor(opts.maxWorkerMemoryMB / std::max(1.0, estWorkerMB))));
                    nWorkers = std::min<size_t>({regTasks.size(), totalThreads, maxByMem, 8});
                }
            }

            auto remapSP = [](const SurfacePoint& sp, ManifoldSurfaceMesh& dstMesh) -> SurfacePoint {
                if (sp == SurfacePoint()) return SurfacePoint();
                if (sp.type == SurfacePointType::Vertex) return SurfacePoint(dstMesh.vertex(sp.vertex.getIndex()));
                if (sp.type == SurfacePointType::Edge) return SurfacePoint(dstMesh.edge(sp.edge.getIndex()), sp.tEdge);
                if (sp.type == SurfacePointType::Face) return SurfacePoint(dstMesh.face(sp.face.getIndex()), sp.faceCoords);
                return SurfacePoint();
            };

            if (nWorkers <= 1)
            {
                // Sequential path (zero template cloning overhead)
                for (size_t i : regTasks)
                {
                    const std::vector<Landmark> emptyLms;
                    const std::vector<Landmark>& srcLms = (i < subjectLandmarks.size()) ? subjectLandmarks[i] : emptyLms;
                    std::vector<Landmark> lms;
                    lms.reserve(srcLms.size());
                    for (const Landmark& lm : srcLms)
                    {
                        Landmark r = lm;
                        r.pt_A.clear();
                        for (const SurfacePoint& sp : lm.pt_A) r.pt_A.push_back(remapSP(sp, *res.templateMesh));
                        lms.push_back(std::move(r));
                    }

                    const bool skipSyntheticWs =
                        (prevIsSyntheticIdentity[i] != 0) &&
                        (nVT > opts.denseThresholdVertices) &&
                        (lastTemplateShiftMM > 0.5 * templateMeanEdge);
                    const VertexData<SurfacePoint>* wsA = (iter >= 2 && hasPrevMap[i] && !skipSyntheticWs) ? &prevExtA[i] : nullptr;
                    const VertexData<SurfacePoint>* wsB = (iter >= 2 && hasPrevMap[i] && !skipSyntheticWs) ? &prevExtB[i] : nullptr;
                    const Eigen::MatrixXi* wsPhi = (iter >= 2 && hasPrevMap[i] && !skipSyntheticWs && prevPhi[i].size() > 0) ? &prevPhi[i] : nullptr;

                    // For open surfaces on iter >= 2, remap previous capped correspondence onto curTemplateCap
                    VertexData<SurfacePoint> remappedCapA, remappedCapB;
                    const VertexData<SurfacePoint>* wsCapA = nullptr;
                    const VertexData<SurfacePoint>* wsCapB = nullptr;
                    if (isOpenCohort && iter >= 2 && hasPrevMap[i] && !skipSyntheticWs &&
                        curTemplateCap.mesh && prevTemplateCap.mesh &&
                        prevCapExtA[i].size() == curTemplateCap.mesh->nVertices() &&
                        prevCapExtB[i].size() == cachedSubjectCaps[i].mesh->nVertices())
                    {
                        remappedCapA = VertexData<SurfacePoint>(*curTemplateCap.mesh);
                        for (size_t v = 0; v < curTemplateCap.mesh->nVertices(); ++v)
                        {
                            remappedCapA[curTemplateCap.mesh->vertex(v)] = prevCapExtA[i][prevTemplateCap.mesh->vertex(v)];
                        }
                        remappedCapB = VertexData<SurfacePoint>(*cachedSubjectCaps[i].mesh);
                        for (Vertex vB : cachedSubjectCaps[i].mesh->vertices())
                        {
                            remappedCapB[vB] = remapSP(prevCapExtB[i][vB], *curTemplateCap.mesh);
                        }
                        wsCapA = &remappedCapA;
                        wsCapB = &remappedCapB;
                    }

                    Eigen::MatrixXi exactComposedPhi;
                    const Eigen::MatrixXi* wsExactPhi = nullptr;
                    if (iter >= 2 && hasPsiCurToPrev && wsPhi != nullptr &&
                        wsPhi->cols() == psiCurToPrev.rows())
                    {
                        Eigen::Matrix<int64_t, Eigen::Dynamic, Eigen::Dynamic> p64 =
                            wsPhi->cast<int64_t>() * psiCurToPrev.cast<int64_t>();
                        exactComposedPhi = p64.cast<int>();
                        wsExactPhi = &exactComposedPhi;
                    }

                    const CappedMeshData* capAPtr = isOpenCohort ? &curTemplateCap : nullptr;
                    const CappedMeshData* capBPtr = isOpenCohort ? &cachedSubjectCaps[i] : nullptr;
                    PairRegistrationOutput reg = registerTemplateToSubject(
                        *res.templateMesh, *res.templateGeom,
                        *meshes[i], *geoms[i],
                        res.subjectNames[i], iter, lms, opts, wsA, wsB, wsPhi, wsExactPhi,
                        capAPtr, capBPtr, wsCapA, wsCapB);

                    if (reg.qa.usedWarmStart && prevPhiUnconfirmed[i] && !reg.qa.phiRepaired)
                    {
                        reg.qa.phiRepaired = true;
                        reg.qa.phiRepairedCols = prevPhiUnconfirmedCols[i];
                    }
                    if (reg.qa.usedWarmStart && prevPhiRawRevFailed[i])
                    {
                        reg.qa.phiRawReverseChecked = true;
                        reg.qa.phiRawReverseConsistent = false;
                    }
                    prevPhiUnconfirmed[i] = reg.qa.phiRepaired ? 1 : 0;
                    prevPhiUnconfirmedCols[i] = reg.qa.phiRepairedCols;
                    prevPhiRawRevFailed[i] = (reg.qa.phiRawReverseChecked && !reg.qa.phiRawReverseConsistent) ? 1 : 0;
                    iterQA[i] = reg.qa;
                    if (!reg.qa.succeeded)
                    {
                        res.success = false;
                        res.errorMessage = "Registration failed on outer iter " + std::to_string(iter) +
                                           " for subject '" + res.subjectNames[i] + "': " + reg.qa.errorMessage;
                        res.allIterQA.push_back(std::move(iterQA));
                        return res;
                    }

                    geoms[i]->requireVertexPositions();
                    Eigen::MatrixXd Xi(static_cast<Eigen::Index>(nVT), 3);
                    for (Vertex v : res.templateMesh->vertices())
                    {
                        const Vector3 p = reg.extPosA[v].interpolate(geoms[i]->vertexPositions);
                        const Eigen::Index vi = static_cast<Eigen::Index>(v.getIndex());
                        Xi(vi, 0) = p.x;
                        Xi(vi, 1) = p.y;
                        Xi(vi, 2) = p.z;
                    }
                    resampledRaw[i] = std::move(Xi);
                    prevExtA[i] = std::move(reg.extPosA);
                    prevExtB[i] = std::move(reg.extPosB);
                    if (isOpenCohort)
                    {
                        prevCapExtA[i] = std::move(reg.capExtPosA);
                        prevCapExtB[i] = std::move(reg.capExtPosB);
                    }
                    prevPhi[i] = std::move(reg.finePhi);
                    hasPrevMap[i] = 1;
                    prevIsSyntheticIdentity[i] = 0;

                    if (opts.verbose)
                    {
                        std::cout << "  [Iter " << iter << "] " << res.subjectNames[i]
                                  << (reg.qa.usedWarmStart ? " (warm-banded)" : " (full)")
                                  << ": slices=" << reg.qa.slicesUniqueA << "/" << reg.qa.slicesTotalA
                                  << ", invF=" << reg.qa.invertedFacesA << "/" << reg.qa.totalFacesA
                                  << ", symDir=" << std::fixed << std::setprecision(3) << reg.qa.symDirichletA
                                  << ", Phi=" << (reg.qa.phiExact ? "EXACT" : "DIFF")
                                  << ", t=" << std::setprecision(0) << reg.qa.runtimeMs << "ms" << std::endl;
                    }
                }
            }
            else
            {
                // Parallel subject registration: each worker owns an independent clone of
                // (templateMesh, templateGeom) so geometry-central caches never race.
                std::vector<Vector3> curTemplateVerts(nVT);
                for (Vertex v : res.templateMesh->vertices())
                {
                    curTemplateVerts[v.getIndex()] = res.templateGeom->vertexPositions[v];
                }

                CohortAtlasOptions workerOpts = opts;
                workerOpts.numThreads = std::max(1, static_cast<int>(totalThreads / nWorkers));

                struct WorkerRegResult
                {
                    bool populated = false;
                    std::vector<SurfacePoint> rawExtA;    // indexed by template vertex id -> on meshes[i]
                    VertexData<SurfacePoint> extPosB;     // attached to meshes[i] -> remapped to res.templateMesh
                    std::vector<SurfacePoint> rawCapExtA; // open surfaces: indexed by cap template vertex id -> on cachedSubjectCaps[i]
                    VertexData<SurfacePoint> capExtPosB;  // open surfaces: attached to cachedSubjectCaps[i] -> remapped to curTemplateCap
                    Eigen::MatrixXi finePhi;
                    SubjectRegistrationQA qa;
                };
                std::vector<WorkerRegResult> workerRes(N);
                std::atomic<size_t> nextTask{0};
                std::atomic<bool> anyFailed{false};
                std::mutex workerExcMutex;
                std::exception_ptr workerExc = nullptr;

                std::vector<std::thread> workers;
                workers.reserve(nWorkers);
                for (size_t w = 0; w < nWorkers; ++w)
                {
                    workers.emplace_back([&]() {
                        try
                        {
                            auto [wTplMesh, wTplGeom] = makeManifoldSurfaceMeshAndGeometry(templateFaces, curTemplateVerts);
                            CappedMeshData wTplCap;
                            if (isOpenCohort)
                            {
                                wTplCap = capOpenSurfaceMesh(*wTplMesh, *wTplGeom);
                            }
                            while (!anyFailed.load(std::memory_order_relaxed))
                            {
                                const size_t tIdx = nextTask.fetch_add(1, std::memory_order_relaxed);
                                if (tIdx >= regTasks.size()) break;
                                const size_t i = regTasks[tIdx];

                                const std::vector<Landmark> emptyLms;
                                const std::vector<Landmark>& srcLms = (i < subjectLandmarks.size()) ? subjectLandmarks[i] : emptyLms;
                                std::vector<Landmark> wLms;
                                wLms.reserve(srcLms.size());
                                for (const Landmark& lm : srcLms)
                                {
                                    Landmark r = lm;
                                    r.pt_A.clear();
                                    for (const SurfacePoint& sp : lm.pt_A) r.pt_A.push_back(remapSP(sp, *wTplMesh));
                                    wLms.push_back(std::move(r));
                                }

                                const bool skipSyntheticWs =
                                    (prevIsSyntheticIdentity[i] != 0) &&
                                    (nVT > opts.denseThresholdVertices) &&
                                    (lastTemplateShiftMM > 0.5 * templateMeanEdge);
                                const bool useWs = (iter >= 2 && hasPrevMap[i] && !skipSyntheticWs);

                                VertexData<SurfacePoint> wPrevA, wPrevB;
                                const VertexData<SurfacePoint>* wsA = nullptr;
                                const VertexData<SurfacePoint>* wsB = nullptr;
                                const Eigen::MatrixXi* wsPhi = nullptr;
                                if (useWs)
                                {
                                    wPrevA = VertexData<SurfacePoint>(*wTplMesh);
                                    for (size_t v = 0; v < nVT; ++v)
                                    {
                                        wPrevA[wTplMesh->vertex(v)] = prevExtA[i][res.templateMesh->vertex(v)];
                                    }
                                    wPrevB = VertexData<SurfacePoint>(*meshes[i]);
                                    for (Vertex vB : meshes[i]->vertices())
                                    {
                                        wPrevB[vB] = remapSP(prevExtB[i][vB], *wTplMesh);
                                    }
                                    wsA = &wPrevA;
                                    wsB = &wPrevB;
                                    if (prevPhi[i].size() > 0) wsPhi = &prevPhi[i];
                                }

                                // For open surfaces on iter >= 2, remap previous capped correspondence onto wTplCap
                                VertexData<SurfacePoint> wPrevCapA, wPrevCapB;
                                const VertexData<SurfacePoint>* wsCapA = nullptr;
                                const VertexData<SurfacePoint>* wsCapB = nullptr;
                                if (isOpenCohort && useWs &&
                                    wTplCap.mesh && prevTemplateCap.mesh &&
                                    prevCapExtA[i].size() == wTplCap.mesh->nVertices() &&
                                    prevCapExtB[i].size() == cachedSubjectCaps[i].mesh->nVertices())
                                {
                                    wPrevCapA = VertexData<SurfacePoint>(*wTplCap.mesh);
                                    for (size_t v = 0; v < wTplCap.mesh->nVertices(); ++v)
                                    {
                                        wPrevCapA[wTplCap.mesh->vertex(v)] = prevCapExtA[i][prevTemplateCap.mesh->vertex(v)];
                                    }
                                    wPrevCapB = VertexData<SurfacePoint>(*cachedSubjectCaps[i].mesh);
                                    for (Vertex vB : cachedSubjectCaps[i].mesh->vertices())
                                    {
                                        wPrevCapB[vB] = remapSP(prevCapExtB[i][vB], *wTplCap.mesh);
                                    }
                                    wsCapA = &wPrevCapA;
                                    wsCapB = &wPrevCapB;
                                }

                                Eigen::MatrixXi exactComposedPhi;
                                const Eigen::MatrixXi* wsExactPhi = nullptr;
                                if (iter >= 2 && hasPsiCurToPrev && wsPhi != nullptr &&
                                    wsPhi->cols() == psiCurToPrev.rows())
                                {
                                    Eigen::Matrix<int64_t, Eigen::Dynamic, Eigen::Dynamic> p64 =
                                        wsPhi->cast<int64_t>() * psiCurToPrev.cast<int64_t>();
                                    exactComposedPhi = p64.cast<int>();
                                    wsExactPhi = &exactComposedPhi;
                                }

                                const CappedMeshData* capAPtr = isOpenCohort ? &wTplCap : nullptr;
                                const CappedMeshData* capBPtr = isOpenCohort ? &cachedSubjectCaps[i] : nullptr;
                                PairRegistrationOutput reg = registerTemplateToSubject(
                                    *wTplMesh, *wTplGeom,
                                    *meshes[i], *geoms[i],
                                    res.subjectNames[i], iter, wLms, workerOpts, wsA, wsB, wsPhi, wsExactPhi,
                                    capAPtr, capBPtr, wsCapA, wsCapB);

                                WorkerRegResult& wr = workerRes[i];
                                wr.populated = true;
                                wr.qa = std::move(reg.qa);
                                if (!wr.qa.succeeded)
                                {
                                    anyFailed.store(true, std::memory_order_relaxed);
                                    break;
                                }

                                geoms[i]->requireVertexPositions();
                                Eigen::MatrixXd Xi(static_cast<Eigen::Index>(nVT), 3);
                                wr.rawExtA.resize(nVT);
                                for (Vertex v : wTplMesh->vertices())
                                {
                                    const size_t vi = v.getIndex();
                                    const SurfacePoint sp = reg.extPosA[v];
                                    wr.rawExtA[vi] = sp;
                                    const Vector3 p = sp.interpolate(geoms[i]->vertexPositions);
                                    Xi(static_cast<Eigen::Index>(vi), 0) = p.x;
                                    Xi(static_cast<Eigen::Index>(vi), 1) = p.y;
                                    Xi(static_cast<Eigen::Index>(vi), 2) = p.z;
                                }
                                resampledRaw[i] = std::move(Xi);

                                // Remap extPosB SurfacePoints from wTplMesh back onto res.templateMesh
                                wr.extPosB = VertexData<SurfacePoint>(*meshes[i]);
                                for (Vertex vB : meshes[i]->vertices())
                                {
                                    wr.extPosB[vB] = remapSP(reg.extPosB[vB], *res.templateMesh);
                                }

                                // For open surfaces, save capped correspondence remapped onto curTemplateCap
                                if (isOpenCohort && wTplCap.mesh && curTemplateCap.mesh &&
                                    reg.capExtPosA.size() == wTplCap.mesh->nVertices() &&
                                    reg.capExtPosB.size() == cachedSubjectCaps[i].mesh->nVertices())
                                {
                                    const size_t nCapV = wTplCap.mesh->nVertices();
                                    wr.rawCapExtA.resize(nCapV);
                                    for (size_t v = 0; v < nCapV; ++v)
                                    {
                                        wr.rawCapExtA[v] = reg.capExtPosA[wTplCap.mesh->vertex(v)];
                                    }
                                    wr.capExtPosB = VertexData<SurfacePoint>(*cachedSubjectCaps[i].mesh);
                                    for (Vertex vB : cachedSubjectCaps[i].mesh->vertices())
                                    {
                                        wr.capExtPosB[vB] = remapSP(reg.capExtPosB[vB], *curTemplateCap.mesh);
                                    }
                                }

                                wr.finePhi = std::move(reg.finePhi);
                            }
                        }
                        catch (...)
                        {
                            std::lock_guard<std::mutex> lk(workerExcMutex);
                            if (!workerExc) workerExc = std::current_exception();
                            anyFailed.store(true, std::memory_order_relaxed);
                        }
                    });
                }
                for (std::thread& th : workers) th.join();
                if (workerExc) std::rethrow_exception(workerExc);

                // Commit worker outputs on main thread in deterministic subject order
                for (size_t i : regTasks)
                {
                    WorkerRegResult& wr = workerRes[i];
                    if (!wr.populated) continue;
                    if (wr.qa.usedWarmStart && prevPhiUnconfirmed[i] && !wr.qa.phiRepaired)
                    {
                        wr.qa.phiRepaired = true;
                        wr.qa.phiRepairedCols = prevPhiUnconfirmedCols[i];
                    }
                    if (wr.qa.usedWarmStart && prevPhiRawRevFailed[i])
                    {
                        wr.qa.phiRawReverseChecked = true;
                        wr.qa.phiRawReverseConsistent = false;
                    }
                    prevPhiUnconfirmed[i] = wr.qa.phiRepaired ? 1 : 0;
                    prevPhiUnconfirmedCols[i] = wr.qa.phiRepairedCols;
                    prevPhiRawRevFailed[i] = (wr.qa.phiRawReverseChecked && !wr.qa.phiRawReverseConsistent) ? 1 : 0;
                    iterQA[i] = wr.qa;
                    if (!wr.qa.succeeded)
                    {
                        res.success = false;
                        res.errorMessage = "Registration failed on outer iter " + std::to_string(iter) +
                                           " for subject '" + res.subjectNames[i] + "': " + wr.qa.errorMessage;
                        res.allIterQA.push_back(std::move(iterQA));
                        return res;
                    }

                    prevExtA[i] = VertexData<SurfacePoint>(*res.templateMesh);
                    for (size_t v = 0; v < nVT; ++v)
                    {
                        prevExtA[i][res.templateMesh->vertex(v)] = wr.rawExtA[v];
                    }
                    prevExtB[i] = std::move(wr.extPosB);
                    if (isOpenCohort && curTemplateCap.mesh &&
                        wr.rawCapExtA.size() == curTemplateCap.mesh->nVertices())
                    {
                        prevCapExtA[i] = VertexData<SurfacePoint>(*curTemplateCap.mesh);
                        for (size_t v = 0; v < curTemplateCap.mesh->nVertices(); ++v)
                        {
                            prevCapExtA[i][curTemplateCap.mesh->vertex(v)] = wr.rawCapExtA[v];
                        }
                        prevCapExtB[i] = std::move(wr.capExtPosB);
                    }
                    prevPhi[i] = std::move(wr.finePhi);
                    hasPrevMap[i] = 1;
                    prevIsSyntheticIdentity[i] = 0;

                    if (opts.verbose)
                    {
                        std::cout << "  [Iter " << iter << "] " << res.subjectNames[i]
                                  << (wr.qa.usedWarmStart ? " (warm-banded)" : " (full)")
                                  << ": slices=" << wr.qa.slicesUniqueA << "/" << wr.qa.slicesTotalA
                                  << ", invF=" << wr.qa.invertedFacesA << "/" << wr.qa.totalFacesA
                                  << ", symDir=" << std::fixed << std::setprecision(3) << wr.qa.symDirichletA
                                  << ", Phi=" << (wr.qa.phiExact ? "EXACT" : "DIFF")
                                  << ", t=" << std::setprecision(0) << wr.qa.runtimeMs << "ms" << std::endl;
                    }
                }
            }

            // Both execution paths have collected all maps and carried forward any
            // unconfirmed warm-start evidence. Gate the whole cohort before GPA.
            for (const auto& q : iterQA)
            {
                const auto verdict = evaluateSubjectQA(q);
                if (verdict.passed()) continue;
                res.diagnosticOnly = true;
                const auto message = formatRegistrationQA(verdict, q.name + ", iteration " + std::to_string(iter));
                if (!opts.allowIncomplete)
                {
                    res.qaRejected = true;
                    res.errorMessage = message;
                    res.allIterQA.push_back(std::move(iterQA));
                    return res;
                }
                std::cerr << message << "\n[CohortAtlas] Diagnostic output only.\n";
            }

            // Step 3: GPA & Fréchet Mean Template update
            prevTemplatePosV3 = positionsToMatrix(*res.templateMesh, res.templateGeom->vertexPositions);
            const Eigen::MatrixXd& prevMeanPos = prevTemplatePosV3;
            lastGPA = runGeneralizedProcrustes(resampledRaw, opts.shapeSpace);
            Eigen::MatrixXd newMeanPos = lastGPA.meanShape;
            applyTemplateQualityGuard(*res.templateMesh, newMeanPos,
                                      res.templateLandmarkVertices.empty() ? nullptr : &res.templateLandmarkVertices);

            // Compute Procrustes-invariant template RMS shift between T^(t-1) and T^(t)
            Eigen::MatrixXd prevAligned;
            alignProcrustesToReference(prevMeanPos, newMeanPos, opts.shapeSpace, &prevAligned);
            const double shiftMM = std::sqrt((newMeanPos - prevAligned).squaredNorm() /
                                             static_cast<double>(std::max<size_t>(1, nVT)));
            lastTemplateShiftMM = shiftMM;

            // Update template geometry in place (preserving exact connectivity!) unless fixedTemplate is requested
            if (!opts.fixedTemplate)
            {
                for (Vertex v : res.templateMesh->vertices())
                {
                    const Eigen::Index vi = static_cast<Eigen::Index>(v.getIndex());
                    res.templateGeom->vertexPositions[v] = Vector3{newMeanPos(vi, 0), newMeanPos(vi, 1), newMeanPos(vi, 2)};
                }
                res.templateGeom->refreshQuantities();
            }

            const auto tIter1 = std::chrono::high_resolution_clock::now();
            const double iterMs = std::chrono::duration<double, std::milli>(tIter1 - tIter0).count();

            res.iterTemplateShiftMM.push_back(shiftMM);
            res.iterWallMs.push_back(iterMs);
            res.completedOuterIterations = iter;
            res.finalSubjectQA = iterQA;
            res.allIterQA.push_back(std::move(iterQA));

            if (opts.verbose)
            {
                std::cout << "[CohortAtlas] Outer iter " << iter << " complete: templateShift="
                          << std::fixed << std::setprecision(3) << shiftMM << "mm ("
                          << (shiftMM / std::max(1e-12, templateMeanEdge)) << "h), wall="
                          << std::setprecision(0) << iterMs << "ms" << std::endl;
            }

            if (isOpenCohort)
            {
                prevTemplateCap = std::move(curTemplateCap);
            }

            const int minOuterForEarlyStop = opts.allowEarlyStopAfterIter1 ? 1 : 2;
            if (iter >= minOuterForEarlyStop && shiftMM < opts.earlyStopShiftInEdges * templateMeanEdge)
            {
                break;
            }
        }

        // Step 5: Final GPA + PCA Shape Model
        res.resampledRawShapes = std::move(resampledRaw);
        res.resampledAlignedShapes = std::move(lastGPA.alignedShapes);
        res.subjectTransforms = std::move(lastGPA.transforms);
        res.shapeModel = buildShapeModel(
            res.resampledAlignedShapes, res.subjectNames,
            opts.shapeSpace, lastGPA.referenceScale, opts.computeLOO);

        res.shapeModel.diagnosticOnly = res.diagnosticOnly;

        // Keep template geometry synchronized with ShapeModel.meanShape unless fixedTemplate is enabled
        if (!opts.fixedTemplate)
        {
            for (Vertex v : res.templateMesh->vertices())
            {
                const Eigen::Index vi = static_cast<Eigen::Index>(v.getIndex());
                res.templateGeom->vertexPositions[v] = Vector3{
                    res.shapeModel.meanShape(vi, 0),
                    res.shapeModel.meanShape(vi, 1),
                    res.shapeModel.meanShape(vi, 2)
                };
            }
            res.templateGeom->refreshQuantities();
        }

        const auto tTotal1 = std::chrono::high_resolution_clock::now();
        res.totalMs = std::chrono::duration<double, std::milli>(tTotal1 - tTotal0).count();
        res.peakRssMB = getProcessPeakRssMB();
        res.success = true;
        return res;
    }

    bool exportCohortAtlasBundle(const CohortAtlasResult& atlas,
                                 const std::string& outputDir,
                                 const CohortAtlasOptions& opts)
    {
        if (!atlas.success || !atlas.templateMesh || !atlas.templateGeom) return false;
        if (atlas.allIterQA.empty() || atlas.allIterQA.size() != static_cast<size_t>(atlas.completedOuterIterations)
            || atlas.finalSubjectQA.size() != atlas.subjectNames.size()) return false;
        bool diagnostic = atlas.diagnosticOnly || atlas.shapeModel.diagnosticOnly;
        for (const auto& iteration : atlas.allIterQA)
        {
            if (iteration.size() != atlas.subjectNames.size()) return false;
            for (const auto& q : iteration)
                if (!evaluateSubjectQA(q).passed()) diagnostic = true;
        }
        for (const auto& q : atlas.finalSubjectQA)
            if (!evaluateSubjectQA(q).passed()) diagnostic = true;
        if (diagnostic && !opts.allowIncomplete) return false;
        namespace fs = std::filesystem;
        PendingExport bundle(outputDir, "atlas_report.json", {
            "atlas_template.vtk", "atlas_template.mrk.json", "atlas_template.fcsv", "atlas_template.pinned",
            "ssm_model.json", "ssm_modes.bin", "atlas_manifest.json", "pc_scores.csv", "subjects", "pca_modes"});
        const auto& outRoot = bundle.directory();
        const fs::path subjDir = outRoot / "subjects";
        const fs::path modesDir = outRoot / "pca_modes";
        fs::create_directories(subjDir);
        fs::create_directories(modesDir);
        std::ofstream report(outRoot / "atlas_report.json", std::ios::trunc);
        if (!report) return false;
        std::set<std::string> writtenSubjectFiles;

        ManifoldSurfaceMesh& tMesh = *atlas.templateMesh;
        const size_t nVT = tMesh.nVertices();

        // 1. Export atlas_template.vtk with POINT_DATA: pointwise_variance & rms_displacement_mm
        {
            VTKPointData pd;
            pd.scalars.push_back(VTKScalarField{"pointwise_variance", atlas.shapeModel.pointwiseVariance});
            pd.scalars.push_back(VTKScalarField{"rms_displacement_mm", atlas.shapeModel.pointwiseRmsDisp});
            writeVTKSurfaceMesh(tMesh, *atlas.templateGeom, (outRoot / "atlas_template.vtk").string(),
                                true, false, "implicit-minimal-surfaces registration template", &pd);
        }

        writeTemplateGuides(outRoot, atlas);

        // Precompute shared binary VTK topology buffer once (read-only across parallel writers,
        // avoiding repeated SurfaceMesh callback registrations and polygon serialization).
        const size_t nFT = tMesh.nFaces();
        auto vInd = tMesh.getVertexIndices();
        std::vector<size_t> orderedVertIdx;
        orderedVertIdx.reserve(nVT);
        for (Vertex v : tMesh.vertices()) orderedVertIdx.push_back(vInd[v]);
        size_t totalPolyInts = 0;
        for (Face f : tMesh.faces()) totalPolyInts += 1 + f.degree();
        std::vector<int32_t> sharedPolyBuf;
        sharedPolyBuf.reserve(totalPolyInts);
        for (Face f : tMesh.faces())
        {
            sharedPolyBuf.push_back(minimalmatching::detail::toBigEndian(static_cast<int32_t>(f.degree())));
            for (Vertex v : f.adjacentVertices())
            {
                sharedPolyBuf.push_back(minimalmatching::detail::toBigEndian(static_cast<int32_t>(vInd[v])));
            }
        }

        auto writeBinaryVtkFromMatrix = [&](const Eigen::MatrixXd& posV3,
                                            const std::string& filename,
                                            const std::string& headerComment,
                                            const std::string& scalarName,
                                            const std::string& vectorName) {
            std::ofstream out(filename, std::ios::binary | std::ios::trunc);
            if (!out)
            {
                throw std::runtime_error("exportCohortAtlasBundle: failed to open output file: " + filename);
            }
            out << "# vtk DataFile Version 4.2\n";
            out << headerComment << "\n";
            out << "BINARY\n";
            out << "DATASET POLYDATA\n";
            out << "POINTS " << nVT << " float\n";

            std::vector<float> ptBuf(3 * nVT);
            std::vector<float> scalBuf(nVT);
            std::vector<float> vecBuf(3 * nVT);
            for (size_t i = 0; i < nVT; ++i)
            {
                const Eigen::Index vi = static_cast<Eigen::Index>(orderedVertIdx[i]);
                const double px = posV3(vi, 0), py = posV3(vi, 1), pz = posV3(vi, 2);
                ptBuf[3 * i + 0] = minimalmatching::detail::toBigEndian(static_cast<float>(px));
                ptBuf[3 * i + 1] = minimalmatching::detail::toBigEndian(static_cast<float>(py));
                ptBuf[3 * i + 2] = minimalmatching::detail::toBigEndian(static_cast<float>(pz));

                const double dx = px - atlas.shapeModel.meanShape(vi, 0);
                const double dy = py - atlas.shapeModel.meanShape(vi, 1);
                const double dz = pz - atlas.shapeModel.meanShape(vi, 2);
                scalBuf[i] = minimalmatching::detail::toBigEndian(static_cast<float>(std::sqrt(dx * dx + dy * dy + dz * dz)));
                vecBuf[3 * i + 0] = minimalmatching::detail::toBigEndian(static_cast<float>(dx));
                vecBuf[3 * i + 1] = minimalmatching::detail::toBigEndian(static_cast<float>(dy));
                vecBuf[3 * i + 2] = minimalmatching::detail::toBigEndian(static_cast<float>(dz));
            }
            out.write(reinterpret_cast<const char*>(ptBuf.data()),
                      static_cast<std::streamsize>(ptBuf.size() * sizeof(float)));
            out << "\nPOLYGONS " << nFT << " " << totalPolyInts << "\n";
            out.write(reinterpret_cast<const char*>(sharedPolyBuf.data()),
                      static_cast<std::streamsize>(sharedPolyBuf.size() * sizeof(int32_t)));
            out << "\nPOINT_DATA " << nVT << "\n";
            out << "SCALARS " << scalarName << " float 1\nLOOKUP_TABLE default\n";
            out.write(reinterpret_cast<const char*>(scalBuf.data()),
                      static_cast<std::streamsize>(scalBuf.size() * sizeof(float)));
            out << "\nVECTORS " << vectorName << " float\n";
            out.write(reinterpret_cast<const char*>(vecBuf.data()),
                      static_cast<std::streamsize>(vecBuf.size() * sizeof(float)));
            out << "\n";
            out.close();
            if (!out)
            {
                throw std::runtime_error("exportCohortAtlasBundle: write error on " + filename);
            }
        };

        // 2. Export subjects/<name>_resampled.vtk in parallel with displacement_mm + displacement_vec
        const size_t nAligned = atlas.resampledAlignedShapes.size();
        std::vector<std::string> subjFnames(nAligned);
        for (size_t i = 0; i < nAligned; ++i)
        {
            const std::string fname = sanitizeFilenameStem(atlas.subjectNames[i]) + "_resampled.vtk";
            if (!writtenSubjectFiles.insert(fname).second)
            {
                throw std::runtime_error("exportCohortAtlasBundle: two subjects map to the same output file '" + fname +
                                         "'; give the subjects distinct names.");
            }
            subjFnames[i] = fname;
        }
        parallelFor(0, nAligned, opts.numThreads, [&](size_t i) {
            writeBinaryVtkFromMatrix(
                atlas.resampledAlignedShapes[i],
                (subjDir / subjFnames[i]).string(),
                "implicit-minimal-surfaces GPA-aligned resampled subject",
                "displacement_mm",
                "displacement_vec");
        });

        // 3. Export pca_modes/mode_XX_minus2sd.vtk & mode_XX_plus2sd.vtk in parallel
        const int nExportModes = std::min(opts.exportPcaModes, atlas.shapeModel.nModes);
        const double sig = opts.pcaExportSigma;
        struct ModeExportTask { int k; int sign; std::string fname; };
        std::vector<ModeExportTask> modeTasks;
        modeTasks.reserve(static_cast<size_t>(std::max(0, nExportModes)) * 2);
        for (int k = 0; k < nExportModes; ++k)
        {
            for (int sign : {-1, 1})
            {
                std::ostringstream fn;
                fn << "mode_" << std::setw(2) << std::setfill('0') << (k + 1)
                   << (sign < 0 ? "_minus" : "_plus") << static_cast<int>(std::llround(sig)) << "sd.vtk";
                modeTasks.push_back(ModeExportTask{k, sign, fn.str()});
            }
        }
        parallelFor(0, modeTasks.size(), opts.numThreads, [&](size_t tIdx) {
            const auto& task = modeTasks[tIdx];
            Eigen::VectorXd scores = Eigen::VectorXd::Zero(atlas.shapeModel.nModes);
            scores(task.k) = static_cast<double>(task.sign) * sig;
            const Eigen::MatrixXd Xm = reconstructShapeFromScores(atlas.shapeModel, scores, true);
            writeBinaryVtkFromMatrix(
                Xm,
                (modesDir / task.fname).string(),
                "implicit-minimal-surfaces PCA shape mode",
                "mode_displacement_mm",
                "mode_displacement_vec");
        });

        // 4. Save SSM model JSON, binary basis, and PC scores CSV
        saveShapeModel(atlas.shapeModel, outRoot.string());

        // 5. Write comprehensive atlas_report.json
        {
            auto& out = report;
            out << std::setprecision(17);
            out << "{\n";
            out << "  \"registrationGate\": 2,\n";
            writeGuideMetadata(out, atlas);
            out << "  \"diagnosticOnly\": " << (diagnostic ? "true" : "false") << ",\n";
            out << "  \"nSubjects\": " << atlas.subjectNames.size() << ",\n";
            out << "  \"genus\": " << atlas.topologyCheck.expectedGenus << ",\n";
            out << "  \"nBoundaryLoops\": " << atlas.topologyCheck.expectedBoundaryLoops << ",\n";
            out << "  \"templateVertices\": " << nVT << ",\n";
            out << "  \"templateFaces\": " << tMesh.nFaces() << ",\n";
            const std::string initTplName =
                (atlas.initialTemplateIndex >= 0 &&
                 static_cast<size_t>(atlas.initialTemplateIndex) < atlas.subjectNames.size())
                    ? atlas.subjectNames[static_cast<size_t>(atlas.initialTemplateIndex)]
                    : (!opts.templatePath.empty()
                           ? std::filesystem::path(opts.templatePath).stem().string()
                           : std::string("external_template"));
            out << "  \"initialTemplateIndex\": " << atlas.initialTemplateIndex << ",\n";
            out << "  \"fixedTemplate\": " << (opts.fixedTemplate ? "true" : "false") << ",\n";
            out << "  \"initialTemplateName\": \"" << jsonEscapeLocal(initTplName) << "\",\n";
            out << "  \"nTemplateLandmarks\": " << atlas.templateLandmarkVertices.size() << ",\n";
            out << "  \"shapeSpace\": " << (atlas.shapeModel.shapeSpace ? "true" : "false") << ",\n";
            out << "  \"completedOuterIterations\": " << atlas.completedOuterIterations << ",\n";
            out << "  \"iterTemplateShiftMM\": [";
            for (size_t i = 0; i < atlas.iterTemplateShiftMM.size(); ++i)
            {
                if (i > 0) out << ", ";
                out << atlas.iterTemplateShiftMM[i];
            }
            out << "],\n";
            out << "  \"iterWallMs\": [";
            for (size_t i = 0; i < atlas.iterWallMs.size(); ++i)
            {
                if (i > 0) out << ", ";
                out << atlas.iterWallMs[i];
            }
            out << "],\n";
            out << "  \"initializationHistory\": [";
            bool firstInit = true;
            for (const auto& iteration : atlas.allIterQA)
                for (const auto& q : iteration)
                {
                    if (!firstInit) out << ",";
                    firstInit = false;
                    out << "\n    {";
                    writeRegistration(out, q);
                    out << "}";
                }
            out << "\n  ],\n";
            out << "  \"subjects\": [\n";
            for (size_t i = 0; i < atlas.finalSubjectQA.size(); ++i)
            {
                const auto& q = atlas.finalSubjectQA[i];
                out << "    {";
                writeRegistration(out, q);
                if (i < atlas.subjectTransforms.size())
                {
                    const auto& xf = atlas.subjectTransforms[i];
                    out << ", \"procrustesTransform\": {\"scale\": " << xf.scale
                        << ", \"rotation\": ["
                        << xf.rotation(0, 0) << ", " << xf.rotation(0, 1) << ", " << xf.rotation(0, 2) << ", "
                        << xf.rotation(1, 0) << ", " << xf.rotation(1, 1) << ", " << xf.rotation(1, 2) << ", "
                        << xf.rotation(2, 0) << ", " << xf.rotation(2, 1) << ", " << xf.rotation(2, 2) << "]"
                        << ", \"translation\": ["
                        << xf.translation(0) << ", " << xf.translation(1) << ", " << xf.translation(2) << "]"
                        << ", \"rmsError\": " << xf.rmsError << "}";
                }
                out << ", \"runtimeMs\": " << q.runtimeMs << "}"
                    << ((i + 1 < atlas.finalSubjectQA.size()) ? "," : "") << "\n";
            }
            out << "  ],\n";
            out << "  \"totalMs\": " << atlas.totalMs << ",\n";
            out << "  \"peakRssMB\": " << atlas.peakRssMB << "\n";
            out << "}\n";
        }

        report.close();
        if (!report) return false;

        writeAtlasManifest(outRoot.string(), atlas.subjectNames);
        if (loadShapeModel(outRoot.string(), true).diagnosticOnly != diagnostic)
            throw std::runtime_error("Exported registration evidence disagrees with atlas eligibility");
        readAtlasGuides(outRoot.string());
        bundle.publish();
        return true;
    }

    OutOfSampleProjectionResult projectSubjectOntoAtlasInMemory(
        ManifoldSurfaceMesh& templateMesh,
        VertexPositionGeometry& templateGeom,
        const ShapeModel& model,
        ManifoldSurfaceMesh& subjectMesh,
        VertexPositionGeometry& subjectGeom,
        const std::string& subjectName,
        const std::vector<Landmark>& landmarks,
        const CohortAtlasOptions& opts)
    {
        const auto t0 = std::chrono::high_resolution_clock::now();
        OutOfSampleProjectionResult out;
        out.subjectName = subjectName;

        // Pre-flight topology compatibility check (defer shortest loops to mismatch only)
        auto repT = inspectMeshTopology(templateMesh, templateGeom, "atlas_template", false);
        auto repS = inspectMeshTopology(subjectMesh, subjectGeom, subjectName, false);
        auto chk = validateCohortTopology({repT, repS});
        if (!chk.compatible)
        {
            repS = inspectMeshTopology(subjectMesh, subjectGeom, subjectName, true, 6);
            chk = validateCohortTopology({repT, repS});
            out.success = false;
            out.errorMessage = chk.diagnosticSummary;
            return out;
        }

        PairRegistrationOutput reg = registerTemplateToSubject(
            templateMesh, templateGeom, subjectMesh, subjectGeom,
            subjectName, 1, landmarks, opts);
        out.registrationQA = reg.qa;
        if (!reg.qa.succeeded)
        {
            out.success = false;
            out.errorMessage = "Out-of-sample registration failed: " + reg.qa.errorMessage;
            return out;
        }

        const auto verdict = evaluateSubjectQA(reg.qa);
        out.diagnosticOnly = model.diagnosticOnly || !verdict.passed();
        if (out.diagnosticOnly && !opts.allowIncomplete)
        {
            out.qaRejected = true;
            out.errorMessage = model.diagnosticOnly ? "Diagnostic atlas" : formatRegistrationQA(verdict, subjectName);
            return out;
        }
        const size_t nVT = templateMesh.nVertices();
        subjectGeom.requireVertexPositions();
        out.resampledRawShape.resize(static_cast<Eigen::Index>(nVT), 3);
        for (Vertex v : templateMesh.vertices())
        {
            const Vector3 p = reg.extPosA[v].interpolate(subjectGeom.vertexPositions);
            const Eigen::Index vi = static_cast<Eigen::Index>(v.getIndex());
            out.resampledRawShape(vi, 0) = p.x;
            out.resampledRawShape(vi, 1) = p.y;
            out.resampledRawShape(vi, 2) = p.z;
        }

        out.projection = projectShapeOntoModel(model, out.resampledRawShape);
        out.success = true;
        const auto t1 = std::chrono::high_resolution_clock::now();
        out.totalMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return out;
    }

    OutOfSampleProjectionResult projectNewSubjectOntoAtlas(
        const std::string& atlasDir,
        const std::string& subjectMeshPath,
        const std::string& outputDir,
        const CohortAtlasOptions& opts,
        const std::string& templateLandmarkPath,
        const std::string& subjectLandmarkPath)
    {
        namespace fs = std::filesystem;
        OutOfSampleProjectionResult out;
        const std::string subjName = fs::path(subjectMeshPath).stem().string();
        out.subjectName = subjName;

        try
        {
            const std::string tplPath = (fs::path(atlasDir) / "atlas_template.vtk").string();
            MeshFileInfo tplInfo, subjInfo;
            ShapeModel model = loadShapeModel(atlasDir, opts.allowIncomplete);
            auto [tplMesh, tplGeom] = readManifoldSurfaceMeshAuto(tplPath, &tplInfo);
            auto [subjMesh, subjGeom] = readManifoldSurfaceMeshAuto(subjectMeshPath, &subjInfo);

            std::vector<size_t> subjOldToNew;
            if (opts.keepLargestComponent && subjMesh->nConnectedComponents() > 1)
            {
                auto clean = keepLargestConnectedComponent(subjMesh, subjGeom);
                if (clean.modified) subjOldToNew = clean.oldToNewVertex;
            }

            std::string effTplLmPath = templateLandmarkPath;
            std::optional<AtlasTemplateGuides> autoGuides;
            if (effTplLmPath.empty() && !subjectLandmarkPath.empty())
            {
                std::error_code ec;
                const fs::path mrkCand = fs::path(atlasDir) / "atlas_template.mrk.json";
                const fs::path pinCand = fs::path(atlasDir) / "atlas_template.pinned";
                // Never silently substitute positional pins for named sites or an ordered markup.
                const bool slicer = landmark_detail::endsWithLower(subjectLandmarkPath, ".json") ||
                                    landmark_detail::endsWithLower(subjectLandmarkPath, ".fcsv");
                autoGuides = readAtlasGuides(atlasDir);
                const bool namedOrCurve = !autoGuides->labels.empty() || !autoGuides->curveType.empty();
                if (autoGuides->groups.empty() || slicer != namedOrCurve)
                    throw std::runtime_error("Atlas has no matching template landmark representation");
                const fs::path& candidate = slicer ? mrkCand : pinCand;
                if (!fs::is_regular_file(candidate, ec))
                    throw std::runtime_error("Missing matching template landmarks: " + candidate.string());
                effTplLmPath = candidate.string();
            }

            std::vector<Landmark> lms;
            if (effTplLmPath.empty() != subjectLandmarkPath.empty())
            {
                throw std::runtime_error("template and subject landmark files must be given together");
            }
            if (!effTplLmPath.empty() && !subjectLandmarkPath.empty())
            {
                // The template lives in the atlas frame (centred, and rescaled in shape space). Fiducials placed
                // on an original scan do not lie on it; the loader's distance check reports that instead of
                // snapping them to unrelated vertices.
                LandmarkLoadOptions lmOpts;
                lmOpts.meshCoordinateSystemA = tplInfo.coordinateSystem;
                lmOpts.meshCoordinateSystemB = subjInfo.coordinateSystem;
                lmOpts.oldToNewVertexB = subjOldToNew.empty() ? nullptr : &subjOldToNew;
                LandmarkLoadReport lmReport;
                lms = loadAtlasLandmarks(
                    effTplLmPath, subjectLandmarkPath,
                    *tplMesh, *tplGeom, *subjMesh, *subjGeom, lmOpts, lmReport);
                if (autoGuides && (guideGroups(lms) != autoGuides->groups ||
                                   lmReport.pairedLabels != autoGuides->labels ||
                                   lmReport.curveType != autoGuides->curveType))
                    throw std::runtime_error("Template guides disagree with the atlas report");
                for (const std::string& w : lmReport.warnings)
                {
                    std::cerr << "[Projection] Landmark warning: " << w << std::endl;
                }
            }

            out = projectSubjectOntoAtlasInMemory(
                *tplMesh, *tplGeom, model, *subjMesh, *subjGeom, subjName, lms, opts);

            if (out.success && !outputDir.empty())
            {
                const auto& scores = out.projection;
                if (!scores.scores.allFinite() || !scores.scoresInStdDevs.allFinite() ||
                    !scores.alignedShape.allFinite() || !scores.reconstructedShape.allFinite() ||
                    !std::isfinite(scores.alignment.scale) || !std::isfinite(scores.alignment.rmsError) ||
                    !std::isfinite(scores.mahalanobisDist) || !std::isfinite(scores.meanResidualMM) ||
                    !std::isfinite(scores.medianResidualMM) || !std::isfinite(scores.p95ResidualMM) ||
                    !std::isfinite(scores.maxResidualMM) || !std::isfinite(out.registrationQA.symDirichletA))
                    throw std::runtime_error("Cannot export a nonfinite projection");
                const std::string stem = sanitizeFilenameStem(subjName);
                PendingExport projection(outputDir, stem + "_projection.json", {stem + "_projected.vtk"});
                const size_t nVT = tplMesh->nVertices();

                // Export <subject>_projected.vtk (aligned subject with residual_mm & displacement_from_mean_mm POINT_DATA)
                VertexData<Vector3> posAligned = matrixToPositions(*tplMesh, out.projection.alignedShape);
                VertexPositionGeometry geomAligned(*tplMesh, posAligned);

                std::vector<double> dispFromMean(nVT, 0.0);
                for (size_t v = 0; v < nVT; ++v)
                {
                    dispFromMean[v] = (out.projection.alignedShape.row(static_cast<Eigen::Index>(v)) -
                                       model.meanShape.row(static_cast<Eigen::Index>(v))).norm();
                }

                VTKPointData pd;
                pd.scalars.push_back(VTKScalarField{"residual_mm", out.projection.residualMag});
                pd.scalars.push_back(VTKScalarField{"displacement_from_mean_mm", dispFromMean});
                pd.vectors.push_back(VTKVectorField{"residual_vec", out.projection.residualVec});

                writeVTKSurfaceMesh(*tplMesh, geomAligned,
                                    (projection.directory() / (stem + "_projected.vtk")).string(),
                                    true, false, "implicit-minimal-surfaces out-of-sample projection", &pd);

                // Export <subject>_projection.json
                const std::string jsonPath = (projection.directory() / (stem + "_projection.json")).string();
                std::ofstream jout(jsonPath);
                if (!jout) throw std::runtime_error("Cannot open projection report " + jsonPath);
                jout << std::setprecision(17);
                jout << "{\n";
                jout << "  \"subjectName\": \"" << jsonEscapeLocal(subjName) << "\",\n";
                jout << "  \"modelIdentity\": {\"schema\":\"ims-ssm1-sha256-v1\",\"sha256\":\""
                     << model.ssmSha256 << "\",\"coordinates\":\""
                     << (model.shapeSpace ? "gpa-shape-xyz" : "gpa-form-xyz")
                     << "\",\"scores\":\"pcScoresMM-raw\",\"nModes\":" << model.nModes << "},\n";
                jout << "  \"registrationGate\": 2,\n  ";
                writeRegistration(jout, out.registrationQA);
                jout << ",\n";
                jout << "  \"procrustesScale\": " << out.projection.alignment.scale << ",\n";
                jout << "  \"procrustesRmsMM\": " << out.projection.alignment.rmsError << ",\n";
                jout << "  \"mahalanobisDist\": " << out.projection.mahalanobisDist << ",\n";
                jout << "  \"meanResidualMM\": " << out.projection.meanResidualMM << ",\n";
                jout << "  \"medianResidualMM\": " << out.projection.medianResidualMM << ",\n";
                jout << "  \"p95ResidualMM\": " << out.projection.p95ResidualMM << ",\n";
                jout << "  \"maxResidualMM\": " << out.projection.maxResidualMM << ",\n";
                jout << "  \"diagnosticOnly\": " << (out.diagnosticOnly ? "true" : "false") << ",\n";
                jout << "  \"pcScoresMM\": [";
                for (Eigen::Index k = 0; k < out.projection.scores.size(); ++k)
                {
                    if (k > 0) jout << ", ";
                    jout << out.projection.scores(k);
                }
                jout << "],\n";
                jout << "  \"pcScoresSD\": [";
                for (Eigen::Index k = 0; k < out.projection.scoresInStdDevs.size(); ++k)
                {
                    if (k > 0) jout << ", ";
                    jout << out.projection.scoresInStdDevs(k);
                }
                jout << "],\n";
                jout << "  \"totalMs\": " << out.totalMs << "\n";
                jout << "}\n";
                jout.close();
                if (!jout) throw std::runtime_error("Could not write projection report " + jsonPath);
                projection.publish();
            }
        }
        catch (const std::exception& e)
        {
            out.success = false;
            out.errorMessage = e.what();
        }
        return out;
    }
} // namespace minimalmatching
