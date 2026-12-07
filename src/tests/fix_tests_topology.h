#pragma once

// Regression tests for two topology fixes:
//   B8  uncapCorrespondence Pass 2 with degenerate anchors / unmapped boundary vertices (hole_capper.cpp)
//   B2  keepLargestConnectedComponent index order and old -> new maps (topology_preflight.cpp)
//
// Each check prints one line, e.g.
//   [FIX.B8a] uncap, one direct anchor on the boundary loop: PASS | key=value ...
// and runFixTestsTopology() returns false if any check fails.
//
// The header also compiles against the code from before the fixes: the checks that need the new
// result fields detect them at compile time and report FAIL when they are missing.

#include "tests/synthetic_meshes.h"
#include "topology/hole_capper.h"
#include "topology/topology_preflight.h"

#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/surface_mesh_factories.h"
#include "geometrycentral/surface/surface_point.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace minimalmatching
{
    namespace fix_tests_topology_detail
    {
        namespace gcs = geometrycentral::surface;
        using geometrycentral::Vector3;

        inline void report(const std::string& tag, const std::string& title, bool pass, const std::string& info)
        {
            std::cout << "[" << tag << "] " << title << ": " << (pass ? "PASS" : "FAIL");
            if (!info.empty()) std::cout << " | " << info;
            std::cout << std::endl;
        }

        // Runs one check, turning any exception into a FAIL line.
        template <typename Fn>
        bool runCase(const std::string& tag, const std::string& title, Fn&& fn)
        {
            bool pass = false;
            std::string info;
            try
            {
                pass = fn(info);
            }
            catch (const std::exception& e)
            {
                pass = false;
                info = std::string("exception=") + e.what();
            }
            catch (...)
            {
                pass = false;
                info = "exception=unknown";
            }
            report(tag, title, pass, info);
            return pass;
        }

        inline double cyclicDist(double du, double period)
        {
            if (period <= 0.0) return std::abs(du);
            double r = std::fmod(std::abs(du), period);
            return std::min(r, period - r);
        }

        // ---------------------------------------------------------------------------------------
        // B8: uncapCorrespondence fault injection
        // ---------------------------------------------------------------------------------------

        struct OpenPatch
        {
            std::unique_ptr<gcs::ManifoldSurfaceMesh> mesh;
            std::unique_ptr<gcs::VertexPositionGeometry> geom;
        };

        // Icosphere (2 subdivisions) with the five faces around vertex 0 removed:
        // 161 vertices and one boundary loop, a regular pentagon of 5 vertices.
        inline OpenPatch makePuncturedIcosphere()
        {
            testing::SyntheticMesh sphere = testing::makeIcosphere(2);
            const size_t nV = sphere.mesh->nVertices();

            std::vector<Vector3> verts;
            verts.reserve(nV - 1);
            for (size_t i = 1; i < nV; ++i)
            {
                verts.push_back(sphere.geom->vertexPositions[sphere.mesh->vertex(i)]);
            }

            std::vector<std::vector<size_t>> faces;
            for (const std::vector<size_t>& f : sphere.mesh->getFaceVertexList())
            {
                bool touchesRemoved = false;
                for (size_t v : f)
                {
                    if (v == 0) touchesRemoved = true;
                }
                if (touchesRemoved) continue;
                std::vector<size_t> g;
                for (size_t v : f) g.push_back(v - 1);
                faces.push_back(std::move(g));
            }

            OpenPatch out;
            std::tie(out.mesh, out.geom) = gcs::makeManifoldSurfaceMeshAndGeometry(faces, verts);
            return out;
        }

        // The open patch, its capped copy, and a correspondence from the capped mesh to itself.
        // The correspondence starts as the identity on all original vertices; each case then
        // overwrites the entries of the boundary-loop vertices.
        struct UncapScenario
        {
            OpenPatch open;
            CappedMeshData cap;
            std::vector<size_t> loop;     // boundary loop vertex indices, in cap.boundaryLoopVertices[0] order
            std::vector<char> onLoop;     // per open-mesh vertex
            std::vector<Vector3> loopPos; // positions of the loop vertices
            std::vector<double> cumArc;   // cumulative arc length along the loop, size M + 1
            double h = 0.0;               // mean boundary edge length
            gcs::VertexData<gcs::SurfacePoint> capMap;
        };

        inline bool buildUncapScenario(UncapScenario& sc, std::string& why)
        {
            sc.open = makePuncturedIcosphere();
            if (sc.open.mesh->nBoundaryLoops() != 1)
            {
                why = "precondition: expected one boundary loop, got " + std::to_string(sc.open.mesh->nBoundaryLoops());
                return false;
            }
            sc.cap = capOpenSurfaceMesh(*sc.open.mesh, *sc.open.geom);
            if (sc.cap.boundaryLoopVertices.size() != 1)
            {
                why = "precondition: capped data lists " + std::to_string(sc.cap.boundaryLoopVertices.size()) + " loops";
                return false;
            }
            sc.loop = sc.cap.boundaryLoopVertices[0];
            const size_t M = sc.loop.size();
            if (M != 5)
            {
                why = "precondition: expected a 5-vertex boundary loop, got " + std::to_string(M);
                return false;
            }

            sc.onLoop.assign(sc.open.mesh->nVertices(), 0);
            sc.loopPos.resize(M);
            for (size_t i = 0; i < M; ++i)
            {
                sc.onLoop[sc.loop[i]] = 1;
                sc.loopPos[i] = sc.open.geom->vertexPositions[sc.open.mesh->vertex(sc.loop[i])];
            }
            sc.cumArc.assign(M + 1, 0.0);
            for (size_t i = 0; i < M; ++i)
            {
                sc.cumArc[i + 1] = sc.cumArc[i] + (sc.loopPos[(i + 1) % M] - sc.loopPos[i]).norm();
            }
            sc.h = sc.cumArc[M] / static_cast<double>(M);

            sc.capMap = gcs::VertexData<gcs::SurfacePoint>(*sc.cap.mesh);
            for (size_t i = 0; i < sc.cap.origNV; ++i)
            {
                sc.capMap[sc.cap.mesh->vertex(i)] = gcs::SurfacePoint(sc.cap.mesh->vertex(i));
            }
            return true;
        }

        // Point of the capped mesh inside the cap face next to boundary edge (loop[i], loop[i+1]),
        // with weights 0.8 / 0.1 / 0.1 on loop[i] / loop[i+1] / the cap vertex. Its closest point on
        // the boundary loop lies on that edge, about 15% of the way from loop[i].
        inline bool capPointNearLoopVertex(const UncapScenario& sc, size_t i, gcs::SurfacePoint& out)
        {
            const size_t M = sc.loop.size();
            const size_t curIdx = sc.loop[i];
            const size_t nextIdx = sc.loop[(i + 1) % M];
            for (gcs::Halfedge he : sc.cap.mesh->vertex(curIdx).outgoingHalfedges())
            {
                if (he.tipVertex().getIndex() != nextIdx) continue;
                if (!he.isInterior()) return false;
                gcs::Face f = he.face();
                if (f.getIndex() < sc.cap.origNF) return false; // must be a cap face
                double w[3] = {0.0, 0.0, 0.0};
                gcs::Halfedge h = f.halfedge();
                for (int c = 0; c < 3; ++c)
                {
                    const size_t idx = h.tailVertex().getIndex();
                    w[c] = (idx == curIdx) ? 0.8 : 0.1;
                    h = h.next();
                }
                out = gcs::SurfacePoint(f, Vector3{w[0], w[1], w[2]});
                return true;
            }
            return false;
        }

        // Midpoint of the original (non-cap) edge between capped-mesh vertices a and b, as a face point.
        inline bool originalEdgeMidpoint(const UncapScenario& sc, size_t a, size_t b, gcs::SurfacePoint& out)
        {
            for (gcs::Halfedge he : sc.cap.mesh->vertex(a).outgoingHalfedges())
            {
                if (he.tipVertex().getIndex() != b) continue;
                if (!he.isInterior()) return false;
                gcs::Face f = he.face();
                if (f.getIndex() >= sc.cap.origNF) return false; // must be an original face
                double w[3] = {0.0, 0.0, 0.0};
                gcs::Halfedge h = f.halfedge();
                for (int c = 0; c < 3; ++c)
                {
                    const size_t idx = h.tailVertex().getIndex();
                    w[c] = (idx == a || idx == b) ? 0.5 : 0.0;
                    h = h.next();
                }
                out = gcs::SurfacePoint(f, Vector3{w[0], w[1], w[2]});
                return true;
            }
            return false;
        }

        // Arc-length coordinate of the point of the closed boundary polyline closest to p.
        inline double arcCoordOnLoop(const UncapScenario& sc, const Vector3& p, Vector3* closest = nullptr)
        {
            const size_t M = sc.loopPos.size();
            double bestD2 = std::numeric_limits<double>::infinity();
            double bestU = 0.0;
            Vector3 bestP = sc.loopPos[0];
            for (size_t i = 0; i < M; ++i)
            {
                const Vector3 p0 = sc.loopPos[i];
                const Vector3 seg = sc.loopPos[(i + 1) % M] - p0;
                const double len2 = seg.norm2();
                const double t = (len2 > 0.0) ? std::clamp(geometrycentral::dot(p - p0, seg) / len2, 0.0, 1.0) : 0.0;
                const Vector3 q = p0 + t * seg;
                const double d2 = (p - q).norm2();
                if (d2 < bestD2)
                {
                    bestD2 = d2;
                    bestU = sc.cumArc[i] + t * (sc.cumArc[i + 1] - sc.cumArc[i]);
                    bestP = q;
                }
            }
            if (closest != nullptr) *closest = bestP;
            return bestU;
        }

        struct UncapEval
        {
            // min arc distance along the target loop between consecutive loop vertices that were both sent into the cap
            double minClampedArcSep = std::numeric_limits<double>::infinity();
            // min 3D distance between the images of consecutive loop vertices
            double minLoopDist = std::numeric_limits<double>::infinity();
            // min mapped area over the source faces that touch the boundary loop
            double minBoundaryArea = std::numeric_limits<double>::infinity();
            size_t nUnmappedOnLoop = 0;
            std::vector<char> mapped;
            std::vector<Vector3> image;
            std::vector<double> arc;
        };

        inline UncapEval evaluateUncap(const UncapScenario& sc,
                                       const gcs::VertexData<gcs::SurfacePoint>& out,
                                       const std::vector<char>& sentIntoCap)
        {
            UncapEval ev;
            const size_t M = sc.loop.size();
            gcs::ManifoldSurfaceMesh& mesh = *sc.open.mesh;
            const gcs::VertexData<Vector3>& pos = sc.open.geom->vertexPositions;
            const double Ls = sc.cumArc[M];

            ev.mapped.assign(M, 0);
            ev.image.assign(M, Vector3{0.0, 0.0, 0.0});
            ev.arc.assign(M, 0.0);
            for (size_t i = 0; i < M; ++i)
            {
                const gcs::SurfacePoint sp = out[mesh.vertex(sc.loop[i])];
                if (sp == gcs::SurfacePoint())
                {
                    ++ev.nUnmappedOnLoop;
                    continue;
                }
                ev.mapped[i] = 1;
                ev.image[i] = sp.interpolate(pos);
                ev.arc[i] = arcCoordOnLoop(sc, ev.image[i]);
            }

            for (size_t i = 0; i < M; ++i)
            {
                const size_t j = (i + 1) % M;
                if (!ev.mapped[i] || !ev.mapped[j]) continue;
                ev.minLoopDist = std::min(ev.minLoopDist, (ev.image[j] - ev.image[i]).norm());
                if (sentIntoCap[i] && sentIntoCap[j])
                {
                    ev.minClampedArcSep = std::min(ev.minClampedArcSep, cyclicDist(ev.arc[j] - ev.arc[i], Ls));
                }
            }

            for (gcs::Face f : mesh.faces())
            {
                gcs::Halfedge h = f.halfedge();
                Vector3 q[3];
                bool touchesLoop = false;
                bool allMapped = true;
                for (int c = 0; c < 3; ++c)
                {
                    gcs::Vertex v = h.tailVertex();
                    if (sc.onLoop[v.getIndex()]) touchesLoop = true;
                    const gcs::SurfacePoint sp = out[v];
                    if (sp == gcs::SurfacePoint())
                    {
                        allMapped = false;
                    }
                    else
                    {
                        q[c] = sp.interpolate(pos);
                    }
                    h = h.next();
                }
                if (!touchesLoop || !allMapped) continue;
                const double area = 0.5 * geometrycentral::cross(q[1] - q[0], q[2] - q[0]).norm();
                ev.minBoundaryArea = std::min(ev.minBoundaryArea, area);
            }
            return ev;
        }

        // UncapStats::boundarySeparationViolations, or -1 when the field does not exist.
        template <typename Stats>
        long long separationViolations(const Stats& st)
        {
            if constexpr (requires { st.boundarySeparationViolations; })
            {
                return static_cast<long long>(st.boundarySeparationViolations);
            }
            else
            {
                return -1;
            }
        }

        inline std::string uncapInfo(const UncapScenario& sc, const UncapStats& st, const UncapEval& ev)
        {
            std::ostringstream oss;
            oss << "clamped=" << st.clampedFromCap << " missing=" << st.missing
                << std::fixed << std::setprecision(4)
                << " minArcSep=" << (ev.minClampedArcSep / sc.h) << "h"
                << " minDist=" << (ev.minLoopDist / sc.h) << "h"
                << " minArea=" << (ev.minBoundaryArea / (sc.h * sc.h)) << "h2"
                << " sepViolations=" << separationViolations(st);
            return oss.str();
        }

        inline bool uncapResultIsSound(const UncapScenario& sc, const UncapStats& st, const UncapEval& ev)
        {
            return (ev.minClampedArcSep > 1e-6 * sc.h) &&
                   (ev.minLoopDist > 1e-6 * sc.h) &&
                   (ev.minBoundaryArea > 1e-9 * sc.h * sc.h) &&
                   (separationViolations(st) == 0);
        }

        // B8a: loop vertex 0 is mapped directly (identity); every other loop vertex is sent into the cap,
        // so the loop has exactly one direct anchor.
        inline bool caseSingleAnchor(std::string& info)
        {
            UncapScenario sc;
            if (!buildUncapScenario(sc, info)) return false;
            const size_t M = sc.loop.size();

            std::vector<char> sentIntoCap(M, 0);
            for (size_t i = 1; i < M; ++i)
            {
                gcs::SurfacePoint sp;
                if (!capPointNearLoopVertex(sc, i, sp))
                {
                    info = "precondition: no cap face next to boundary edge " + std::to_string(i);
                    return false;
                }
                sc.capMap[sc.cap.mesh->vertex(sc.loop[i])] = sp;
                sentIntoCap[i] = 1;
            }

            UncapStats st;
            gcs::VertexData<gcs::SurfacePoint> out =
                uncapCorrespondence(*sc.open.mesh, *sc.open.mesh, *sc.open.geom, sc.cap, sc.cap, sc.capMap, &st);
            const UncapEval ev = evaluateUncap(sc, out, sentIntoCap);

            if (st.clampedFromCap != M - 1 || st.missing != 0 || ev.nUnmappedOnLoop != 0)
            {
                info = "precondition: expected " + std::to_string(M - 1) + " clamped and 0 missing, got clamped=" +
                       std::to_string(st.clampedFromCap) + " missing=" + std::to_string(st.missing);
                return false;
            }
            info = uncapInfo(sc, st, ev);
            return uncapResultIsSound(sc, st, ev);
        }

        // B8b: two direct anchors that project onto the same arc coordinate. Loop vertex 0 maps to
        // itself; loop vertex 1 maps to the midpoint of the edge from loop vertex 0 to its outward
        // neighbour, whose closest boundary point is loop vertex 0. The rest go into the cap.
        inline bool caseCoincidentAnchors(std::string& info)
        {
            UncapScenario sc;
            if (!buildUncapScenario(sc, info)) return false;
            const size_t M = sc.loop.size();
            const gcs::VertexData<Vector3>& pos = sc.open.geom->vertexPositions;

            // Outward neighbour of loop vertex 0: the off-loop neighbour whose direction makes an
            // obtuse angle with both boundary edges at loop vertex 0.
            const Vector3 p0 = sc.loopPos[0];
            const Vector3 e1 = sc.loopPos[1] - p0;
            const Vector3 e2 = sc.loopPos[M - 1] - p0;
            size_t outward = sc.open.mesh->nVertices();
            double bestMaxDot = std::numeric_limits<double>::infinity();
            for (gcs::Vertex nb : sc.open.mesh->vertex(sc.loop[0]).adjacentVertices())
            {
                if (sc.onLoop[nb.getIndex()]) continue;
                const Vector3 d = pos[nb] - p0;
                const double m = std::max(geometrycentral::dot(d, e1), geometrycentral::dot(d, e2));
                if (m < bestMaxDot)
                {
                    bestMaxDot = m;
                    outward = nb.getIndex();
                }
            }
            if (outward >= sc.open.mesh->nVertices() || !(bestMaxDot < 0.0))
            {
                info = "precondition: no outward neighbour at loop vertex 0";
                return false;
            }

            gcs::SurfacePoint mid;
            if (!originalEdgeMidpoint(sc, sc.loop[0], outward, mid))
            {
                info = "precondition: no original face on the outward edge at loop vertex 0";
                return false;
            }
            sc.capMap[sc.cap.mesh->vertex(sc.loop[1])] = mid;

            std::vector<char> sentIntoCap(M, 0);
            for (size_t i = 2; i < M; ++i)
            {
                gcs::SurfacePoint sp;
                if (!capPointNearLoopVertex(sc, i, sp))
                {
                    info = "precondition: no cap face next to boundary edge " + std::to_string(i);
                    return false;
                }
                sc.capMap[sc.cap.mesh->vertex(sc.loop[i])] = sp;
                sentIntoCap[i] = 1;
            }

            UncapStats st;
            gcs::VertexData<gcs::SurfacePoint> out =
                uncapCorrespondence(*sc.open.mesh, *sc.open.mesh, *sc.open.geom, sc.cap, sc.cap, sc.capMap, &st);
            const UncapEval ev = evaluateUncap(sc, out, sentIntoCap);

            if (st.clampedFromCap != M - 2 || st.missing != 0 || ev.nUnmappedOnLoop != 0)
            {
                info = "precondition: expected " + std::to_string(M - 2) + " clamped and 0 missing, got clamped=" +
                       std::to_string(st.clampedFromCap) + " missing=" + std::to_string(st.missing);
                return false;
            }
            // The two anchors keep their direct images; those must share one arc coordinate.
            const double anchorArcGap = cyclicDist(ev.arc[1] - ev.arc[0], sc.cumArc[M]);
            if (!(anchorArcGap <= 1e-12 * sc.cumArc[M]))
            {
                std::ostringstream oss;
                oss << "precondition: anchors do not share an arc coordinate, gap=" << std::scientific
                    << std::setprecision(3) << (anchorArcGap / sc.h) << "h";
                info = oss.str();
                return false;
            }
            info = uncapInfo(sc, st, ev);
            return uncapResultIsSound(sc, st, ev);
        }

        // B8c: loop vertices 0 and 3 are direct anchors, 1 and 4 are sent into the cap, and 2 has no
        // image at all. The unmapped vertex must not move its clamped neighbours: each clamped vertex
        // has to stay at the boundary point closest to where it was sent.
        inline bool caseUnmappedNeighbour(std::string& info)
        {
            UncapScenario sc;
            if (!buildUncapScenario(sc, info)) return false;
            const size_t M = sc.loop.size();
            const gcs::VertexData<Vector3>& capPos = sc.cap.geom->vertexPositions;

            const size_t clampedIdx[2] = {1, 4};
            Vector3 expected[2];
            for (int c = 0; c < 2; ++c)
            {
                gcs::SurfacePoint sp;
                if (!capPointNearLoopVertex(sc, clampedIdx[c], sp))
                {
                    info = "precondition: no cap face next to boundary edge " + std::to_string(clampedIdx[c]);
                    return false;
                }
                sc.capMap[sc.cap.mesh->vertex(sc.loop[clampedIdx[c]])] = sp;
                arcCoordOnLoop(sc, sp.interpolate(capPos), &expected[c]);
            }
            sc.capMap[sc.cap.mesh->vertex(sc.loop[2])] = gcs::SurfacePoint();

            UncapStats st;
            gcs::VertexData<gcs::SurfacePoint> out =
                uncapCorrespondence(*sc.open.mesh, *sc.open.mesh, *sc.open.geom, sc.cap, sc.cap, sc.capMap, &st);
            std::vector<char> sentIntoCap(M, 0);
            sentIntoCap[1] = 1;
            sentIntoCap[4] = 1;
            const UncapEval ev = evaluateUncap(sc, out, sentIntoCap);

            if (st.clampedFromCap != 2 || st.missing != 1 || ev.nUnmappedOnLoop != 1 || ev.mapped[2])
            {
                info = "precondition: expected 2 clamped and 1 missing, got clamped=" +
                       std::to_string(st.clampedFromCap) + " missing=" + std::to_string(st.missing);
                return false;
            }

            double maxDrift = 0.0;
            for (int c = 0; c < 2; ++c)
            {
                maxDrift = std::max(maxDrift, (ev.image[clampedIdx[c]] - expected[c]).norm());
            }
            std::ostringstream oss;
            oss << "clamped=" << st.clampedFromCap << " missing=" << st.missing
                << " maxDrift=" << std::scientific << std::setprecision(3) << (maxDrift / sc.h) << "h"
                << " sepViolations=" << separationViolations(st);
            info = oss.str();
            return (maxDrift < 1e-9 * sc.h) && (separationViolations(st) == 0);
        }

        // ---------------------------------------------------------------------------------------
        // B2: keepLargestConnectedComponent
        // ---------------------------------------------------------------------------------------

        // A 4-vertex tetrahedron island whose vertices come first (0..3), followed by a closed
        // icosphere (42 vertices). Two island faces are first in the face list and two are last.
        struct IslandScenario
        {
            static constexpr size_t kIslandVerts = 4;
            std::vector<Vector3> verts;
            std::vector<std::vector<size_t>> faces;
            std::vector<char> faceIsIsland;
            size_t nKeptVerts = 0;
            size_t nKeptFaces = 0;
            std::unique_ptr<gcs::ManifoldSurfaceMesh> mesh;
            std::unique_ptr<gcs::VertexPositionGeometry> geom;
        };

        inline void buildIslandScenario(IslandScenario& sc)
        {
            testing::SyntheticMesh sphere = testing::makeIcosphere(1);
            sc.nKeptVerts = sphere.mesh->nVertices();

            sc.verts = {Vector3{10.0, 10.0, 10.0}, Vector3{11.0, 10.0, 10.0},
                        Vector3{10.0, 11.0, 10.0}, Vector3{10.0, 10.0, 11.0}};
            for (size_t i = 0; i < sc.nKeptVerts; ++i)
            {
                sc.verts.push_back(sphere.geom->vertexPositions[sphere.mesh->vertex(i)]);
            }

            const std::vector<std::vector<size_t>> islandFaces = {{0, 2, 1}, {0, 1, 3}, {1, 2, 3}, {2, 0, 3}};
            sc.faces.push_back(islandFaces[0]);
            sc.faces.push_back(islandFaces[1]);
            for (const std::vector<size_t>& f : sphere.mesh->getFaceVertexList())
            {
                std::vector<size_t> g;
                for (size_t v : f) g.push_back(v + IslandScenario::kIslandVerts);
                sc.faces.push_back(std::move(g));
            }
            sc.faces.push_back(islandFaces[2]);
            sc.faces.push_back(islandFaces[3]);

            sc.nKeptFaces = sc.faces.size() - islandFaces.size();
            sc.faceIsIsland.assign(sc.faces.size(), 0);
            sc.faceIsIsland[0] = 1;
            sc.faceIsIsland[1] = 1;
            sc.faceIsIsland[sc.faces.size() - 2] = 1;
            sc.faceIsIsland[sc.faces.size() - 1] = 1;

            std::tie(sc.mesh, sc.geom) = gcs::makeManifoldSurfaceMeshAndGeometry(sc.faces, sc.verts);
        }

        // B2a: after cleanup, new vertex i must be old vertex (4 + i): same relative order, same position.
        inline bool caseKeepsVertexOrder(std::string& info)
        {
            IslandScenario sc;
            buildIslandScenario(sc);
            const size_t nOldV = sc.mesh->nVertices();
            const ComponentCleanupResult res = keepLargestConnectedComponent(sc.mesh, sc.geom);

            size_t outOfOrder = 0;
            const size_t nNewV = sc.mesh->nVertices();
            for (size_t i = 0; i < nNewV && i < sc.nKeptVerts; ++i)
            {
                const Vector3 pNew = sc.geom->vertexPositions[sc.mesh->vertex(i)];
                const Vector3 pOld = sc.verts[IslandScenario::kIslandVerts + i];
                if ((pNew - pOld).norm() != 0.0) ++outOfOrder;
            }
            std::ostringstream oss;
            oss << "V=" << nOldV << "->" << nNewV << " F=" << sc.faces.size() << "->" << sc.mesh->nFaces()
                << " removedV=" << res.removedVertices << " removedF=" << res.removedFaces
                << " outOfOrder=" << outOfOrder;
            info = oss.str();
            return res.modified && (res.removedVertices == IslandScenario::kIslandVerts) && (res.removedFaces == 4) &&
                   (nNewV == sc.nKeptVerts) && (sc.mesh->nFaces() == sc.nKeptFaces) && (outOfOrder == 0);
        }

        template <typename Result>
        bool checkVertexMap(const Result& res, const IslandScenario& sc, std::string& info)
        {
            if constexpr (requires { res.oldToNewVertex; Result::kRemoved; })
            {
                const size_t nOldV = sc.verts.size();
                const size_t nNewV = sc.mesh->nVertices();
                size_t removed = 0;
                size_t bad = 0;
                const bool sizeOk = (res.oldToNewVertex.size() == nOldV);
                for (size_t i = 0; sizeOk && i < nOldV; ++i)
                {
                    const size_t ni = res.oldToNewVertex[i];
                    if (i < IslandScenario::kIslandVerts)
                    {
                        if (ni == Result::kRemoved) ++removed;
                        else ++bad;
                        continue;
                    }
                    if (ni == Result::kRemoved || ni >= nNewV || ni != i - IslandScenario::kIslandVerts)
                    {
                        ++bad;
                        continue;
                    }
                    const Vector3 pNew = sc.geom->vertexPositions[sc.mesh->vertex(ni)];
                    if ((pNew - sc.verts[i]).norm() != 0.0) ++bad;
                }
                std::ostringstream oss;
                oss << "mapSize=" << res.oldToNewVertex.size() << "/" << nOldV << " removed=" << removed
                    << " bad=" << bad;
                info = oss.str();
                return sizeOk && (bad == 0) && (removed == IslandScenario::kIslandVerts);
            }
            else
            {
                info = "ComponentCleanupResult has no oldToNewVertex / kRemoved";
                return false;
            }
        }

        template <typename Result>
        bool checkFaceMap(const Result& res, const IslandScenario& sc, std::string& info)
        {
            if constexpr (requires { res.oldToNewVertex; res.oldToNewFace; Result::kRemoved; })
            {
                const size_t nOldF = sc.faces.size();
                const std::vector<std::vector<size_t>> newFaces = sc.mesh->getFaceVertexList();
                size_t removed = 0;
                size_t bad = 0;
                size_t nextNew = 0;
                const bool sizeOk = (res.oldToNewFace.size() == nOldF) && (res.oldToNewVertex.size() == sc.verts.size());
                for (size_t f = 0; sizeOk && f < nOldF; ++f)
                {
                    const size_t nf = res.oldToNewFace[f];
                    if (sc.faceIsIsland[f])
                    {
                        if (nf == Result::kRemoved) ++removed;
                        else ++bad;
                        continue;
                    }
                    // kept faces keep their relative order: new indices 0, 1, 2, ...
                    if (nf == Result::kRemoved || nf >= newFaces.size() || nf != nextNew)
                    {
                        ++bad;
                        ++nextNew;
                        continue;
                    }
                    ++nextNew;

                    // the new face must be the old face with every vertex sent through oldToNewVertex
                    std::vector<size_t> mappedFace;
                    for (size_t v : sc.faces[f]) mappedFace.push_back(res.oldToNewVertex[v]);
                    const std::vector<size_t>& got = newFaces[nf];
                    bool same = false;
                    if (got.size() == mappedFace.size())
                    {
                        const size_t d = got.size();
                        for (size_t shift = 0; shift < d && !same; ++shift)
                        {
                            bool eq = true;
                            for (size_t c = 0; c < d; ++c)
                            {
                                if (got[c] != mappedFace[(c + shift) % d]) eq = false;
                            }
                            same = eq;
                        }
                    }
                    if (!same) ++bad;
                }
                std::ostringstream oss;
                oss << "mapSize=" << res.oldToNewFace.size() << "/" << nOldF << " removed=" << removed
                    << " bad=" << bad;
                info = oss.str();
                return sizeOk && (bad == 0) && (removed == 4);
            }
            else
            {
                info = "ComponentCleanupResult has no oldToNewFace / kRemoved";
                return false;
            }
        }

        template <typename Result>
        bool checkMapsEmpty(const Result& res, std::string& info)
        {
            if constexpr (requires { res.oldToNewVertex; res.oldToNewFace; })
            {
                std::ostringstream oss;
                oss << "modified=" << (res.modified ? 1 : 0) << " vertexMapSize=" << res.oldToNewVertex.size()
                    << " faceMapSize=" << res.oldToNewFace.size();
                info = oss.str();
                return !res.modified && res.oldToNewVertex.empty() && res.oldToNewFace.empty();
            }
            else
            {
                info = "ComponentCleanupResult has no oldToNewVertex / oldToNewFace";
                return false;
            }
        }

        // B2b: oldToNewVertex has one entry per old vertex, kRemoved for the island, and old vertex
        // (4 + i) -> i with its position unchanged.
        inline bool caseVertexMap(std::string& info)
        {
            IslandScenario sc;
            buildIslandScenario(sc);
            const ComponentCleanupResult res = keepLargestConnectedComponent(sc.mesh, sc.geom);
            return checkVertexMap(res, sc, info);
        }

        // B2c: oldToNewFace has one entry per old face, kRemoved for island faces, increasing new
        // indices for kept faces, and each new face equals the old face mapped through oldToNewVertex.
        inline bool caseFaceMap(std::string& info)
        {
            IslandScenario sc;
            buildIslandScenario(sc);
            const ComponentCleanupResult res = keepLargestConnectedComponent(sc.mesh, sc.geom);
            return checkFaceMap(res, sc, info);
        }

        // B2d: a mesh that is already connected is left alone and both maps stay empty.
        inline bool caseConnectedMeshUntouched(std::string& info)
        {
            testing::SyntheticMesh sphere = testing::makeIcosphere(1);
            const size_t nV = sphere.mesh->nVertices();
            const size_t nF = sphere.mesh->nFaces();
            const ComponentCleanupResult res = keepLargestConnectedComponent(sphere.mesh, sphere.geom);
            const bool mapsOk = checkMapsEmpty(res, info);
            return mapsOk && (sphere.mesh->nVertices() == nV) && (sphere.mesh->nFaces() == nF);
        }
    } // namespace fix_tests_topology_detail

    inline bool runFixTestsTopology()
    {
        namespace d = fix_tests_topology_detail;
        bool allPass = true;

        allPass = d::runCase("FIX.B8a", "uncap, one direct anchor on the boundary loop",
                             [](std::string& info) { return d::caseSingleAnchor(info); }) && allPass;
        allPass = d::runCase("FIX.B8b", "uncap, two anchors on the same arc coordinate",
                             [](std::string& info) { return d::caseCoincidentAnchors(info); }) && allPass;
        allPass = d::runCase("FIX.B8c", "uncap, unmapped boundary vertex leaves its neighbours in place",
                             [](std::string& info) { return d::caseUnmappedNeighbour(info); }) && allPass;

        allPass = d::runCase("FIX.B2a", "keepLargestConnectedComponent keeps relative vertex order",
                             [](std::string& info) { return d::caseKeepsVertexOrder(info); }) && allPass;
        allPass = d::runCase("FIX.B2b", "keepLargestConnectedComponent oldToNewVertex map",
                             [](std::string& info) { return d::caseVertexMap(info); }) && allPass;
        allPass = d::runCase("FIX.B2c", "keepLargestConnectedComponent oldToNewFace map",
                             [](std::string& info) { return d::caseFaceMap(info); }) && allPass;
        allPass = d::runCase("FIX.B2d", "keepLargestConnectedComponent leaves a connected mesh untouched",
                             [](std::string& info) { return d::caseConnectedMeshUntouched(info); }) && allPass;

        std::cout << "FIX TESTS (topology) OVERALL: " << (allPass ? "PASS" : "FAIL") << std::endl;
        return allPass;
    }
} // namespace minimalmatching
