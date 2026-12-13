#include "matching/coarse_to_fine.h"

#include "linebundle/coexact_solver.h"
#include "topology/topology_preserving_decimator.h"
#include "utilities/parallel_for.h"

#include "geometrycentral/surface/integer_coordinates_intrinsic_triangulation.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <unordered_map>
#include <sstream>
#include <stdexcept>
#include <sys/resource.h>
#ifdef __APPLE__
#include <malloc/malloc.h>
#endif

namespace minimalmatching
{
    using namespace geometrycentral;
    using namespace geometrycentral::surface;

    double getProcessPeakRssMB()
    {
        struct rusage ru{};
        if (getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
#ifdef __APPLE__
        return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
#else
        return static_cast<double>(ru.ru_maxrss) / 1024.0;
#endif
    }

    void releaseUnusedHeapPages()
    {
#ifdef __APPLE__
        malloc_zone_pressure_relief(nullptr, 0);
#endif
    }

    namespace
    {
        size_t surfacePointToNearestOrigVert(const SurfacePoint& sp)
        {
            if (sp.type == SurfacePointType::Vertex)
            {
                return sp.vertex.getIndex();
            }
            if (sp.type == SurfacePointType::Edge)
            {
                return (sp.tEdge < 0.5) ? sp.edge.firstVertex().getIndex() : sp.edge.secondVertex().getIndex();
            }
            if (sp.type == SurfacePointType::Face)
            {
                Halfedge h0 = sp.face.halfedge();
                Vertex verts[3] = {h0.tailVertex(), h0.next().tailVertex(), h0.next().next().tailVertex()};
                double b[3] = {sp.faceCoords.x, sp.faceCoords.y, sp.faceCoords.z};
                int best = 0;
                if (b[1] > b[best]) best = 1;
                if (b[2] > b[best]) best = 2;
                return verts[best].getIndex();
            }
            return 0;
        }

        VertexData<Vertex> surfacePointMapToNearestVerts(ManifoldSurfaceMesh& srcMesh,
                                                         const VertexData<SurfacePoint>& spMap)
        {
            VertexData<Vertex> vMap(srcMesh);
            for (Vertex v : srcMesh.vertices())
            {
                const SurfacePoint sp = spMap[v];
                if (sp.type == SurfacePointType::Vertex)
                {
                    vMap[v] = sp.vertex;
                }
                else if (sp.type == SurfacePointType::Face)
                {
                    Halfedge h0 = sp.face.halfedge();
                    Vertex verts[3] = {h0.tailVertex(), h0.next().tailVertex(), h0.next().next().tailVertex()};
                    double b[3] = {sp.faceCoords.x, sp.faceCoords.y, sp.faceCoords.z};
                    int best = 0;
                    if (b[1] > b[best]) best = 1;
                    if (b[2] > b[best]) best = 2;
                    vMap[v] = verts[best];
                }
                else if (sp.type == SurfacePointType::Edge)
                {
                    vMap[v] = (sp.tEdge < 0.5) ? sp.edge.firstVertex() : sp.edge.secondVertex();
                }
            }
            return vMap;
        }

        Vector3 clampedBarycentric(const Vector3& a, const Vector3& b, const Vector3& c, const Vector3& proj)
        {
            Vector3 bc = computeBarycentricCoords(a, b, c, proj);
            if (!std::isfinite(bc.x) || !std::isfinite(bc.y) || !std::isfinite(bc.z) ||
                (bc.x < -0.5 && bc.y < -0.5 && bc.z < -0.5))
            {
                // Fallback to closest vertex if degenerate
                const double d0 = (proj - a).norm2();
                const double d1 = (proj - b).norm2();
                const double d2 = (proj - c).norm2();
                if (d0 <= d1 && d0 <= d2) return Vector3{1.0, 0.0, 0.0};
                if (d1 <= d2) return Vector3{0.0, 1.0, 0.0};
                return Vector3{0.0, 0.0, 1.0};
            }
            bc.x = std::max(0.0, bc.x);
            bc.y = std::max(0.0, bc.y);
            bc.z = std::max(0.0, bc.z);
            const double s = bc.x + bc.y + bc.z;
            return (s > 1e-12) ? (bc / s) : Vector3{1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0};
        }

        struct FlatMeshCache
        {
            size_t nV = 0;
            size_t nF = 0;
            std::vector<Vector3> pos;
            std::vector<Vector3> vNorm;
            std::vector<std::array<uint32_t, 3>> faces;
            std::vector<Vector3> fNorm;
            std::vector<uint32_t> adjPtr;
            std::vector<uint32_t> adjNbr;
            std::vector<uint32_t> vfPtr;
            std::vector<uint32_t> vfList;
            double meanEdge = 1.0;

            void build(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom)
            {
                geom.requireVertexNormals();
                geom.requireFaceNormals();
                geom.requireMeshLengthScale();
                nV = mesh.nVertices();
                nF = mesh.nFaces();
                meanEdge = geom.meshLengthScale;

                pos.resize(nV);
                vNorm.resize(nV);
                for (Vertex v : mesh.vertices())
                {
                    const size_t i = v.getIndex();
                    pos[i] = geom.vertexPositions[v];
                    vNorm[i] = geom.vertexNormals[v];
                }

                faces.resize(nF);
                fNorm.resize(nF);
                vfPtr.assign(nV + 1, 0);
                for (Face f : mesh.faces())
                {
                    const size_t iF = f.getIndex();
                    Halfedge h0 = f.halfedge();
                    const uint32_t v0 = static_cast<uint32_t>(h0.tailVertex().getIndex());
                    const uint32_t v1 = static_cast<uint32_t>(h0.next().tailVertex().getIndex());
                    const uint32_t v2 = static_cast<uint32_t>(h0.next().next().tailVertex().getIndex());
                    faces[iF] = {v0, v1, v2};
                    fNorm[iF] = geom.faceNormals[f];
                    vfPtr[v0 + 1]++;
                    vfPtr[v1 + 1]++;
                    vfPtr[v2 + 1]++;
                }
                for (size_t i = 0; i < nV; ++i) vfPtr[i + 1] += vfPtr[i];
                vfList.resize(vfPtr[nV]);
                std::vector<uint32_t> vfCur = vfPtr;
                for (size_t iF = 0; iF < nF; ++iF)
                {
                    vfList[vfCur[faces[iF][0]]++] = static_cast<uint32_t>(iF);
                    vfList[vfCur[faces[iF][1]]++] = static_cast<uint32_t>(iF);
                    vfList[vfCur[faces[iF][2]]++] = static_cast<uint32_t>(iF);
                }

                adjPtr.assign(nV + 1, 0);
                for (Edge e : mesh.edges())
                {
                    adjPtr[e.firstVertex().getIndex() + 1]++;
                    adjPtr[e.secondVertex().getIndex() + 1]++;
                }
                for (size_t i = 0; i < nV; ++i) adjPtr[i + 1] += adjPtr[i];
                adjNbr.resize(adjPtr[nV]);
                std::vector<uint32_t> adjCur = adjPtr;
                for (Edge e : mesh.edges())
                {
                    const uint32_t u = static_cast<uint32_t>(e.firstVertex().getIndex());
                    const uint32_t v = static_cast<uint32_t>(e.secondVertex().getIndex());
                    adjNbr[adjCur[u]++] = v;
                    adjNbr[adjCur[v]++] = u;
                }
            }
        };

        struct UpsampledMap
        {
            std::vector<size_t> extFaceIdx;
            std::vector<Vector3> extBary;
            std::vector<Vector3> extProjPos;
            std::vector<size_t> nearestVertIdx;
        };

        // Normal-aware smooth barycentric upsampling of a coarse correspondence phi_c : Src_c -> Dst_c
        // onto the fine meshes Src -> Dst.
        UpsampledMap upsampleCoarseMapOneWay(const FlatMeshCache& fineSrc,
                                             const FlatMeshCache& fineDst,
                                             const FlatMeshCache& coarseSrc,
                                             const FlatMeshCache& coarseDst,
                                             const DecimateResult& decSrc,
                                             const DecimateResult& decDst,
                                             const VertexData<SurfacePoint>& coarseMapSrcToDst,
                                             int numThreads)
        {
            const size_t nSrcV = fineSrc.nV;
            const size_t nCoarseSrcV = coarseSrc.nV;

            // Precompute mapped 3D position, unit normal, and coarse target support vertices for each coarseSrc vertex
            std::vector<Vector3> mappedPos(nCoarseSrcV, Vector3{0.0, 0.0, 0.0});
            std::vector<Vector3> mappedNorm(nCoarseSrcV, Vector3{0.0, 0.0, 1.0});
            std::vector<std::array<uint32_t, 3>> mappedCoarseVerts(nCoarseSrcV);
            std::vector<uint8_t> mappedCoarseCount(nCoarseSrcV, 0);

            for (Vertex u : decSrc.mesh->vertices())
            {
                const size_t ui = u.getIndex();
                SurfacePoint sp = coarseMapSrcToDst[u];
                if (sp == SurfacePoint())
                {
                    // Fallback to any resolved 1-ring neighbor
                    for (Vertex nb : u.adjacentVertices())
                    {
                        if (coarseMapSrcToDst[nb] != SurfacePoint())
                        {
                            sp = coarseMapSrcToDst[nb];
                            break;
                        }
                    }
                }
                if (sp == SurfacePoint())
                {
                    sp = SurfacePoint(decDst.mesh->vertex(0));
                }

                mappedPos[ui] = sp.interpolate(decDst.geom->vertexPositions);
                Vector3 n = sp.interpolate(decDst.geom->vertexNormals);
                const double nLen = n.norm();
                mappedNorm[ui] = (nLen > 1e-12) ? (n / nLen) : Vector3{0.0, 0.0, 1.0};

                if (sp.type == SurfacePointType::Face)
                {
                    const auto& tri = coarseDst.faces[sp.face.getIndex()];
                    mappedCoarseVerts[ui] = tri;
                    mappedCoarseCount[ui] = 3;
                }
                else if (sp.type == SurfacePointType::Edge)
                {
                    mappedCoarseVerts[ui] = {
                        static_cast<uint32_t>(sp.edge.firstVertex().getIndex()),
                        static_cast<uint32_t>(sp.edge.secondVertex().getIndex()),
                        0
                    };
                    mappedCoarseCount[ui] = 2;
                }
                else
                {
                    mappedCoarseVerts[ui] = {static_cast<uint32_t>(sp.vertex.getIndex()), 0, 0};
                    mappedCoarseCount[ui] = 1;
                }
            }

            UpsampledMap out;
            out.extFaceIdx.resize(nSrcV, 0);
            out.extBary.resize(nSrcV, Vector3{1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0});
            out.extProjPos.resize(nSrcV, Vector3{0.0, 0.0, 0.0});
            out.nearestVertIdx.resize(nSrcV, 0);

            const double gammaSrcNorm = 0.5 * coarseSrc.meanEdge * coarseSrc.meanEdge;
            const double gammaDstNorm = 2.0 * fineDst.meanEdge * fineDst.meanEdge;

            parallelForRange(
                0, nSrcV, numThreads,
                [&](size_t /*tid*/, size_t vBegin, size_t vEnd) {
                    std::vector<uint32_t> cVertStamp(coarseSrc.nV, 0);
                    std::vector<uint32_t> cFaceStamp(coarseSrc.nF, 0);
                    std::vector<uint32_t> fVertStamp(fineDst.nV, 0);
                    std::vector<uint32_t> fFaceStamp(fineDst.nF, 0);
                    uint32_t stamp = 0;

                    std::vector<uint32_t> cRingVerts;
                    std::vector<uint32_t> cCandFaces;
                    std::vector<uint32_t> fQueue;
                    std::vector<int> fQDist;
                    std::vector<uint32_t> fCandFaces;
                    cRingVerts.reserve(64);
                    cCandFaces.reserve(128);
                    fQueue.reserve(512);
                    fQDist.reserve(512);
                    fCandFaces.reserve(1024);

                    for (size_t v = vBegin; v < vEnd; ++v)
                    {
                        ++stamp;
                        const Vector3& xSrc = fineSrc.pos[v];
                        const Vector3& nSrc = fineSrc.vNorm[v];
                        const uint32_t uSeed = static_cast<uint32_t>(decSrc.origToDecimatedVertex[v]);

                        // 1. Gather 2-ring coarse vertices around uSeed on coarseSrc & their incident faces
                        cRingVerts.clear();
                        cCandFaces.clear();
                        cVertStamp[uSeed] = stamp;
                        cRingVerts.push_back(uSeed);
                        const size_t r0End = cRingVerts.size();
                        for (size_t i = 0; i < r0End; ++i)
                        {
                            const uint32_t cur = cRingVerts[i];
                            for (uint32_t p = coarseSrc.adjPtr[cur]; p < coarseSrc.adjPtr[cur + 1]; ++p)
                            {
                                const uint32_t nb = coarseSrc.adjNbr[p];
                                if (cVertStamp[nb] != stamp)
                                {
                                    cVertStamp[nb] = stamp;
                                    cRingVerts.push_back(nb);
                                }
                            }
                        }
                        const size_t r1End = cRingVerts.size();
                        for (size_t i = r0End; i < r1End; ++i)
                        {
                            const uint32_t cur = cRingVerts[i];
                            for (uint32_t p = coarseSrc.adjPtr[cur]; p < coarseSrc.adjPtr[cur + 1]; ++p)
                            {
                                const uint32_t nb = coarseSrc.adjNbr[p];
                                if (cVertStamp[nb] != stamp)
                                {
                                    cVertStamp[nb] = stamp;
                                    cRingVerts.push_back(nb);
                                }
                            }
                        }
                        for (uint32_t cv : cRingVerts)
                        {
                            for (uint32_t p = coarseSrc.vfPtr[cv]; p < coarseSrc.vfPtr[cv + 1]; ++p)
                            {
                                const uint32_t cf = coarseSrc.vfList[p];
                                if (cFaceStamp[cf] != stamp)
                                {
                                    cFaceStamp[cf] = stamp;
                                    cCandFaces.push_back(cf);
                                }
                            }
                        }

                        uint32_t bestCF = cCandFaces.empty() ? 0 : cCandFaces[0];
                        double bestCScore = std::numeric_limits<double>::infinity();
                        Vector3 bestCProj = xSrc;
                        for (uint32_t cf : cCandFaces)
                        {
                            const auto& tri = coarseSrc.faces[cf];
                            const Vector3 proj = point2triangle_projection(
                                xSrc, coarseSrc.pos[tri[0]], coarseSrc.pos[tri[1]], coarseSrc.pos[tri[2]]);
                            const double d2 = (proj - xSrc).norm2();
                            const double nPen = std::max(0.0, 0.25 - dot(nSrc, coarseSrc.fNorm[cf]));
                            const double sc = d2 + gammaSrcNorm * nPen;
                            if (sc < bestCScore)
                            {
                                bestCScore = sc;
                                bestCF = cf;
                                bestCProj = proj;
                            }
                        }

                        const auto& cTri = coarseSrc.faces[bestCF];
                        const Vector3 lam = clampedBarycentric(
                            coarseSrc.pos[cTri[0]], coarseSrc.pos[cTri[1]], coarseSrc.pos[cTri[2]], bestCProj);

                        // 2. Smoothly interpolate mapped target position qHat and target normal nHat
                        const Vector3 qHat = lam.x * mappedPos[cTri[0]] +
                                             lam.y * mappedPos[cTri[1]] +
                                             lam.z * mappedPos[cTri[2]];
                        Vector3 nHat = lam.x * mappedNorm[cTri[0]] +
                                       lam.y * mappedNorm[cTri[1]] +
                                       lam.z * mappedNorm[cTri[2]];
                        const double nHatLen = nHat.norm();
                        nHat = (nHatLen > 1e-12) ? (nHat / nHatLen) : mappedNorm[cTri[0]];

                        // 3. Gather candidate fine faces on fineDst from 2-ring around fine clusters of target coarse faces
                        fQueue.clear();
                        fQDist.clear();
                        fCandFaces.clear();

                        auto addCoarseClusterSeeds = [&](uint32_t wc) {
                            for (size_t ov : decDst.clusterOrigVertices[wc])
                            {
                                const uint32_t fv = static_cast<uint32_t>(ov);
                                if (fVertStamp[fv] != stamp)
                                {
                                    fVertStamp[fv] = stamp;
                                    fQueue.push_back(fv);
                                    fQDist.push_back(0);
                                }
                            }
                        };

                        for (int r = 0; r < 3; ++r)
                        {
                            const uint32_t cu = cTri[r];
                            for (uint8_t k = 0; k < mappedCoarseCount[cu]; ++k)
                            {
                                addCoarseClusterSeeds(mappedCoarseVerts[cu][k]);
                            }
                        }

                        // If cluster coverage is very small (e.g. near a sparsely collapsed vertex), include 1-ring coarse clusters
                        if (fQueue.size() < 12)
                        {
                            const uint32_t cu0 = cTri[0];
                            if (mappedCoarseCount[cu0] > 0)
                            {
                                const uint32_t wc0 = mappedCoarseVerts[cu0][0];
                                for (uint32_t p = coarseDst.adjPtr[wc0]; p < coarseDst.adjPtr[wc0 + 1]; ++p)
                                {
                                    addCoarseClusterSeeds(coarseDst.adjNbr[p]);
                                }
                            }
                        }

                        // Expand 2 rings on fineDst mesh
                        for (size_t qh = 0; qh < fQueue.size(); ++qh)
                        {
                            const uint32_t cur = fQueue[qh];
                            const int d = fQDist[qh];
                            if (d >= 2) continue;
                            for (uint32_t p = fineDst.adjPtr[cur]; p < fineDst.adjPtr[cur + 1]; ++p)
                            {
                                const uint32_t nb = fineDst.adjNbr[p];
                                if (fVertStamp[nb] != stamp)
                                {
                                    fVertStamp[nb] = stamp;
                                    fQueue.push_back(nb);
                                    fQDist.push_back(d + 1);
                                }
                            }
                        }

                        for (uint32_t fv : fQueue)
                        {
                            for (uint32_t p = fineDst.vfPtr[fv]; p < fineDst.vfPtr[fv + 1]; ++p)
                            {
                                const uint32_t ff = fineDst.vfList[p];
                                if (fFaceStamp[ff] != stamp)
                                {
                                    fFaceStamp[ff] = stamp;
                                    fCandFaces.push_back(ff);
                                }
                            }
                        }

                        // 4. Normal-aware projection onto best candidate fine triangle on fineDst
                        uint32_t bestFF = fCandFaces.empty() ? 0 : fCandFaces[0];
                        double bestFScore = std::numeric_limits<double>::infinity();
                        Vector3 bestFProj = qHat;
                        for (uint32_t ff : fCandFaces)
                        {
                            const auto& tri = fineDst.faces[ff];
                            const Vector3 proj = point2triangle_projection(
                                qHat, fineDst.pos[tri[0]], fineDst.pos[tri[1]], fineDst.pos[tri[2]]);
                            const double d2 = (proj - qHat).norm2();
                            const double nPen = std::max(0.0, 0.25 - dot(nHat, fineDst.fNorm[ff]));
                            const double sc = d2 + gammaDstNorm * nPen;
                            if (sc < bestFScore)
                            {
                                bestFScore = sc;
                                bestFF = ff;
                                bestFProj = proj;
                            }
                        }

                        const auto& winTri = fineDst.faces[bestFF];
                        const Vector3 bary = clampedBarycentric(
                            fineDst.pos[winTri[0]], fineDst.pos[winTri[1]], fineDst.pos[winTri[2]], bestFProj);

                        int bestCorner = 0;
                        if (bary.y > bary.x && bary.y >= bary.z) bestCorner = 1;
                        else if (bary.z > bary.x && bary.z > bary.y) bestCorner = 2;

                        out.extFaceIdx[v] = bestFF;
                        out.extBary[v] = bary;
                        out.extProjPos[v] = bestFProj;
                        out.nearestVertIdx[v] = winTri[bestCorner];
                    }
                },
                32);

            return out;
        }
    } // namespace

    CoarseToFineResult runCoarseToFineMatching(ManifoldSurfaceMesh& meshA,
                                               VertexPositionGeometry& geomA,
                                               ManifoldSurfaceMesh& meshB,
                                               VertexPositionGeometry& geomB,
                                               const std::vector<Landmark>& landmarks,
                                               const CoarseToFineOptions& opts)
    {
        const auto tTotal0 = std::chrono::high_resolution_clock::now();

        if (meshA.nBoundaryLoops() != 0 || meshB.nBoundaryLoops() != 0)
        {
            throw std::runtime_error("runCoarseToFineMatching: requires closed meshes (cap open surfaces first)");
        }
        const int g = meshA.genus();
        if (g != meshB.genus())
        {
            throw std::runtime_error("runCoarseToFineMatching: genus mismatch between A and B");
        }
        if (g < 1)
        {
            throw std::runtime_error("runCoarseToFineMatching: requires genus >= 1");
        }

        CoarseToFineResult result;
        result.stats.genus = g;
        result.stats.fineVA = meshA.nVertices();
        result.stats.fineVB = meshB.nVertices();

        geomA.requireMeshLengthScale();
        geomB.requireMeshLengthScale();
        const double fineHA = geomA.meshLengthScale;
        const double fineHB = geomB.meshLengthScale;
        result.stats.fineMeanEdge = 0.5 * (fineHA + fineHB);

        // =====================================================================
        // STAGE A: Topology-Preserving Decimation + Dense Coarse Solve
        // =====================================================================
        const size_t minHealthyCoarse = std::max<size_t>(400, static_cast<size_t>(80 * g));
        const size_t effTarget = std::max(opts.targetCoarseVertices, minHealthyCoarse);

        const auto tDec0 = std::chrono::high_resolution_clock::now();
        DecimateOptions decOpts;
        decOpts.targetVertices = effTarget;
        decOpts.protectShortHomologyLoops = true;
        decOpts.minLoopVertices = 6;
        decOpts.verbose = opts.verbose;

        DecimateResult decA, decB;
        if (opts.numThreads != 1)
        {
            std::exception_ptr excA, excB;
            std::thread tA([&]() {
                try { decA = decimateTopologyPreserving(meshA, geomA, decOpts); }
                catch (...) { excA = std::current_exception(); }
            });
            try { decB = decimateTopologyPreserving(meshB, geomB, decOpts); }
            catch (...) { excB = std::current_exception(); }
            tA.join();
            if (excA) std::rethrow_exception(excA);
            if (excB) std::rethrow_exception(excB);
        }
        else
        {
            decA = decimateTopologyPreserving(meshA, geomA, decOpts);
            decB = decimateTopologyPreserving(meshB, geomB, decOpts);
        }
        const auto tDec1 = std::chrono::high_resolution_clock::now();
        result.stats.coarseDecimateMs = std::chrono::duration<double, std::milli>(tDec1 - tDec0).count();
        result.stats.coarseVA = decA.mesh->nVertices();
        result.stats.coarseVB = decB.mesh->nVertices();

        decA.geom->requireMeshLengthScale();
        decB.geom->requireMeshLengthScale();
        const double coarseHA = decA.geom->meshLengthScale;
        const double coarseHB = decB.geom->meshLengthScale;
        result.stats.coarseMeanEdge = 0.5 * (coarseHA + coarseHB);
        const double hRatio = 0.5 * (coarseHA / std::max(fineHA, 1e-12) + coarseHB / std::max(fineHB, 1e-12));

        if (opts.verbose)
        {
            std::cout << "[CoarseToFine] Stage A decimation: A (" << meshA.nVertices() << " -> "
                      << decA.mesh->nVertices() << " V), B (" << meshB.nVertices() << " -> "
                      << decB.mesh->nVertices() << " V), g=" << g
                      << ", h_c/h_f=" << std::fixed << std::setprecision(2) << hRatio
                      << " (" << std::setprecision(0) << result.stats.coarseDecimateMs << " ms)" << std::endl;
        }

        VertexData<SurfacePoint> coarseExtPosA(*decA.mesh);
        VertexData<SurfacePoint> coarseExtPosB(*decB.mesh);

        // Keep coarse intrinsic triangulations & cohomology bases alive past coarseSolver's scope
        // solely to compose the exact fine homology map Phi_fine = Psi_{Bc->B} * Phi_coarse * Psi_{A->Ac}
        // in Sp(2g, Z), then release them before constructing fine coexact/banded solvers.
        std::unique_ptr<IntegerCoordinatesIntrinsicTriangulation> intrAcPtr;
        std::unique_ptr<IntegerCoordinatesIntrinsicTriangulation> intrBcPtr;
        CohomologyBasis cohomAc, cohomBc;
        Eigen::MatrixXi coarsePhi;
        bool hasCoarsePhi = false;
        std::vector<std::tuple<size_t, size_t, double>> liftedAutoAnchors;

        // Inner scope ensures dense coarse solver memory is completely freed before fine banded solve!
        {
            const auto tCoarse0 = std::chrono::high_resolution_clock::now();
            intrAcPtr = std::make_unique<IntegerCoordinatesIntrinsicTriangulation>(*decA.mesh, *decA.geom, 1e-3);
            intrBcPtr = std::make_unique<IntegerCoordinatesIntrinsicTriangulation>(*decB.mesh, *decB.geom, 1e-3);
            IntegerCoordinatesIntrinsicTriangulation& intrAc = *intrAcPtr;
            IntegerCoordinatesIntrinsicTriangulation& intrBc = *intrBcPtr;
            intrAc.requireFaceAreas();
            intrBc.requireFaceAreas();
            intrAc.inputEdgeLengths *= std::sqrt(1.0 / intrAc.faceAreas.raw().sum());
            intrBc.inputEdgeLengths *= std::sqrt(1.0 / intrBc.faceAreas.raw().sum());
            intrAc.flipToDelaunay();
            intrBc.flipToDelaunay();
            intrAc.refreshQuantities();
            intrBc.refreshQuantities();

            MinimalMatchingSolver coarseSolver(*intrAc.intrinsicMesh, *intrBc.intrinsicMesh,
                                               intrAc, intrBc, *decA.geom, *decB.geom);
            coarseSolver.options.verbose = false;
            coarseSolver.options.maxIterations = opts.coarseMaxIterations;
            coarseSolver.options.doubleWellCoeff = opts.doubleWellCoeff;
            coarseSolver.options.poincareBaseCurvature = opts.baseCurvature;
            coarseSolver.options.optimizeFlatHolonomy = opts.optimizeFlatHolonomy;
            coarseSolver.options.initializeFlatHolonomyFromMap = opts.initializeFlatHolonomyFromMap;
            coarseSolver.options.supplementAutoAnchors = opts.supplementAutoAnchors;
            coarseSolver.options.numThreads = opts.numThreads;

            // Transfer fine landmarks onto coarse intrinsic meshes by nearest coarse vertex position
            // (more accurate than cluster representative origToDecimatedVertex, deduplicating curves)
            if (!landmarks.empty())
            {
                auto nearestCoarseVert = [](ManifoldSurfaceMesh& cMesh,
                                            const VertexData<Vector3>& cPos,
                                            const Vector3& q) -> size_t {
                    size_t bestIdx = 0;
                    double bestD2 = std::numeric_limits<double>::infinity();
                    for (Vertex cv : cMesh.vertices())
                    {
                        const double d2 = (cPos[cv] - q).norm2();
                        if (d2 < bestD2) { bestD2 = d2; bestIdx = cv.getIndex(); }
                    }
                    return bestIdx;
                };

                // Coarsening may merge distinct fine sites. Report the lost information
                // without declaring a fine-mesh collision or changing the optimizer.
                std::unordered_map<size_t, std::string> coarseSitesA, coarseSitesB;
                auto noteCoarseSite = [&](auto& seen, const char* side, size_t v, const std::string& label) {
                    auto [first, distinct] = seen.emplace(v, label);
                    if (!distinct)
                        result.stats.coarseFiducialWarnings.push_back(
                            std::string("coarse mesh ") + side + ": fiducials '" + first->second + "' and '" +
                            label + "' share vertex " + std::to_string(v) + ". Check the coarse resolution");
                };
                std::vector<Landmark> coarseLms;
                coarseLms.reserve(landmarks.size());
                for (const Landmark& lm : landmarks)
                {
                    Landmark clm;
                    clm.weight = lm.weight;
                    for (const SurfacePoint& sp : lm.pt_A)
                    {
                        const Vector3 qA = sp.interpolate(geomA.vertexPositions);
                        const size_t decV = nearestCoarseVert(*decA.mesh, decA.geom->vertexPositions, qA);
                        Vertex vIntr = intrAc.intrinsicMesh->vertex(decV);
                        if (clm.pt_A.empty() || clm.pt_A.back().vertex != vIntr)
                        {
                            clm.pt_A.emplace_back(vIntr);
                        }
                    }
                    if (clm.pt_A.size() > 1 && clm.pt_A.front().vertex == clm.pt_A.back().vertex)
                    {
                        clm.pt_A.pop_back();
                    }
                    for (const SurfacePoint& sp : lm.pt_B)
                    {
                        const Vector3 qB = sp.interpolate(geomB.vertexPositions);
                        const size_t decV = nearestCoarseVert(*decB.mesh, decB.geom->vertexPositions, qB);
                        Vertex vIntr = intrBc.intrinsicMesh->vertex(decV);
                        if (clm.pt_B.empty() || clm.pt_B.back().vertex != vIntr)
                        {
                            clm.pt_B.emplace_back(vIntr);
                        }
                    }
                    if (clm.pt_B.size() > 1 && clm.pt_B.front().vertex == clm.pt_B.back().vertex)
                    {
                        clm.pt_B.pop_back();
                    }
                    if (!clm.pt_A.empty() && !clm.pt_B.empty())
                    {
                        if (!lm.atlasLabel.empty())
                        {
                            noteCoarseSite(coarseSitesA, "A", clm.pt_A.front().vertex.getIndex(), lm.atlasLabel);
                            noteCoarseSite(coarseSitesB, "B", clm.pt_B.front().vertex.getIndex(), lm.atlasLabel);
                        }
                        coarseLms.push_back(std::move(clm));
                    }
                }
                if (!coarseLms.empty())
                {
                    coarseSolver.setLandmarks(coarseLms);
                }
            }

            PhiInferenceResult coarsePhiRes;
            if (opts.initMode == InitMode::AUTO)
            {
                SpectralInitOptions specOpts;
                if (opts.useCustomSpectralOpts)
                {
                    specOpts = opts.spectralOpts;
                }
                else
                {
                    specOpts.numEigenfunctions = 60;
                    specOpts.initialMapDim = 20;
                    specOpts.zoomOutStep = 4;
                    specOpts.landmarkWeight = landmarks.empty() ? 6.0 : 8.0;
                }
                specOpts.numThreads = opts.numThreads;
                specOpts.verbose = false;
                std::vector<Landmark> coarseAutoAnchors;
                coarseSolver.options.verbose = opts.verbose;
                result.stats.chosenInitMode = coarseSolver.autoInitialization(
                    decA.geom->vertexPositions, decB.geom->vertexPositions, specOpts, true, &coarsePhiRes,
                    (landmarks.empty() || opts.supplementAutoAnchors) ? &coarseAutoAnchors : nullptr);
                coarseSolver.options.verbose = false;
                result.stats.coarsePhiSymplectic = coarsePhiRes.symplecticAtoB;
                result.stats.coarsePhiReverseConsistent = coarsePhiRes.reverseConsistent;

                // Lift coarse auto-anchors to nearest fine vertices on meshA & meshB
                auto coarseVertToFineVert = [](ManifoldSurfaceMesh& extFine, const DecimateResult& dec, size_t cIdx) -> size_t {
                    Face ef = extFine.face(dec.origFaceOfDecimatedVertex[cIdx]);
                    Halfedge h0 = ef.halfedge();
                    size_t tri[3] = {
                        h0.tailVertex().getIndex(),
                        h0.next().tailVertex().getIndex(),
                        h0.next().next().tailVertex().getIndex()
                    };
                    const Vector3& b = dec.origBaryOfDecimatedVertex[cIdx];
                    int best = 0;
                    if (b.y > b.x && b.y >= b.z) best = 1;
                    else if (b.z > b.x && b.z > b.y) best = 2;
                    return tri[best];
                };
                for (const Landmark& alm : coarseAutoAnchors)
                {
                    if (alm.pt_A.size() == 1 && alm.pt_B.size() == 1 &&
                        alm.pt_A[0].type == SurfacePointType::Vertex &&
                        alm.pt_B[0].type == SurfacePointType::Vertex)
                    {
                        const size_t fA = coarseVertToFineVert(meshA, decA, alm.pt_A[0].vertex.getIndex());
                        const size_t fB = coarseVertToFineVert(meshB, decB, alm.pt_B[0].vertex.getIndex());
                        liftedAutoAnchors.emplace_back(fA, fB, alm.weight);
                    }
                }
            }
            else if (opts.initMode == InitMode::SPECTRAL)
            {
                SpectralInitOptions specOpts;
                if (opts.useCustomSpectralOpts)
                {
                    specOpts = opts.spectralOpts;
                }
                else
                {
                    specOpts.numEigenfunctions = 60;
                    specOpts.initialMapDim = 20;
                    specOpts.zoomOutStep = 4;
                    specOpts.landmarkWeight = landmarks.empty() ? 6.0 : 8.0;
                }
                specOpts.numThreads = opts.numThreads;
                specOpts.verbose = false;
                coarseSolver.spectralInitialization(specOpts, true, &coarsePhiRes);
                result.stats.chosenInitMode = InitMode::SPECTRAL;
                result.stats.coarsePhiSymplectic = coarsePhiRes.symplecticAtoB;
                result.stats.coarsePhiReverseConsistent = coarsePhiRes.reverseConsistent;
            }
            else if (opts.initMode == InitMode::PROCRUSTES)
            {
                coarseSolver.procrustesInitialization(
                    decA.geom->vertexPositions, decB.geom->vertexPositions, true, &coarsePhiRes);
                result.stats.chosenInitMode = InitMode::PROCRUSTES;
                result.stats.coarsePhiSymplectic = coarsePhiRes.symplecticAtoB;
                result.stats.coarsePhiReverseConsistent = coarsePhiRes.reverseConsistent;
            }
            else
            {
                coarseSolver.closestPointInitialization(
                    decA.geom->vertexPositions, decB.geom->vertexPositions, true);
                result.stats.chosenInitMode = InitMode::CLOSEST;
                result.stats.coarsePhiSymplectic = true;
                result.stats.coarsePhiReverseConsistent = true;
            }

            // Release initializationSection duplicate before coarse L-BFGS to save Peak RSS
            result.stats.coarseInitDiagnostics = coarseSolver.lastInitDiagnostics;
            coarseSolver.initializationSection.resize(0);
            releaseUnusedHeapPages();

            for (double e : coarseSolver.recommendedEpsilonSchedule())
            {
                coarseSolver.optimize(e);
                result.stats.optimizerStages.push_back(
                    {"coarse", e, coarseSolver.lastLbfgsRet, coarseSolver.lastLbfgsIters});
            }

            ExtractionStats cExtStats;
            auto [cIntrA, cIntrB] = coarseSolver.extractCorrespondence(&cExtStats);
            if (opts.verbose)
            {
                std::cout << "[CoarseToFine] Stage A extract: slicesA=" << cExtStats.uniquePlusOneA << "/" << cExtStats.nSlicesA
                          << " (miss=" << cExtStats.missingA << ",extra=" << cExtStats.extraVortexSlicesA << ")"
                          << " slicesB=" << cExtStats.uniquePlusOneB << "/" << cExtStats.nSlicesB
                          << " (miss=" << cExtStats.missingB << ",extra=" << cExtStats.extraVortexSlicesB << ")"
                          << " LBFGS=(ret=" << coarseSolver.lastLbfgsRet << ",iters=" << coarseSolver.lastLbfgsIters
                          << ",E=" << coarseSolver.lastFinalEnergy << ")" << std::endl;
            }
            for (Vertex vA : decA.mesh->vertices())
            {
                SurfacePoint p = cIntrA[intrAc.intrinsicMesh->vertex(vA.getIndex())];
                if (p != SurfacePoint()) coarseExtPosA[vA] = intrBc.equivalentPointOnInput(p);
            }
            for (Vertex vB : decB.mesh->vertices())
            {
                SurfacePoint p = cIntrB[intrBc.intrinsicMesh->vertex(vB.getIndex())];
                if (p != SurfacePoint()) coarseExtPosB[vB] = intrAc.equivalentPointOnInput(p);
            }
            if (opts.explicitFinePhi == nullptr)
            {
                coarsePhi = coarseSolver.poincare().homologyMap();
                cohomAc = coarseSolver.cohomologyA();
                cohomBc = coarseSolver.cohomologyB();
                hasCoarsePhi = (coarsePhi.rows() == 2 * g && coarsePhi.cols() == 2 * g &&
                                CohomologyBasis::isSymplectic(coarsePhi, cohomAc.J, cohomBc.J));
            }
            const auto tCoarse1 = std::chrono::high_resolution_clock::now();
            result.stats.coarseSolveMs = std::chrono::duration<double, std::milli>(tCoarse1 - tCoarse0).count();
        }
        releaseUnusedHeapPages();

        if (opts.verbose)
        {
            std::cout << "[CoarseToFine] Stage A coarse solve complete ("
                      << std::fixed << std::setprecision(0) << result.stats.coarseSolveMs
                      << " ms, symp=" << (result.stats.coarsePhiSymplectic ? "YES" : "NO")
                      << ", revCons=" << (result.stats.coarsePhiReverseConsistent ? "YES" : "NO")
                      << ", PeakRSS=" << std::setprecision(1) << getProcessPeakRssMB() << "MB)" << std::endl;
        }

        // =====================================================================
        // STAGE B: Normal-Aware Smooth Barycentric Coarse-to-Fine Upsampling
        // =====================================================================
        const auto tUp0 = std::chrono::high_resolution_clock::now();
        UpsampledMap upAtoB, upBtoA;
        {
            FlatMeshCache fineCacheA, fineCacheB, coarseCacheA, coarseCacheB;
            fineCacheA.build(meshA, geomA);
            fineCacheB.build(meshB, geomB);
            coarseCacheA.build(*decA.mesh, *decA.geom);
            coarseCacheB.build(*decB.mesh, *decB.geom);

            upAtoB = upsampleCoarseMapOneWay(
                fineCacheA, fineCacheB, coarseCacheA, coarseCacheB,
                decA, decB, coarseExtPosA, opts.numThreads);
            upBtoA = upsampleCoarseMapOneWay(
                fineCacheB, fineCacheA, coarseCacheB, coarseCacheA,
                decB, decA, coarseExtPosB, opts.numThreads);
        }

        // Release coarse correspondence maps (keep decA/decB + intrAc/intrBc briefly for exact Phi composition)
        coarseExtPosA = VertexData<SurfacePoint>();
        coarseExtPosB = VertexData<SurfacePoint>();
        if (opts.explicitFinePhi != nullptr)
        {
            cohomAc = CohomologyBasis{};
            cohomBc = CohomologyBasis{};
            intrAcPtr.reset();
            intrBcPtr.reset();
            decA = DecimateResult{};
            decB = DecimateResult{};
        }
        const auto tUp1 = std::chrono::high_resolution_clock::now();
        result.stats.upsampleMs = std::chrono::duration<double, std::milli>(tUp1 - tUp0).count();

        // =====================================================================
        // STAGE C: Fine Intrinsic Delaunay + Consensus Phi + Banded Poincare Solve
        // =====================================================================
        const auto tFineSetup0 = std::chrono::high_resolution_clock::now();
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

        ManifoldSurfaceMesh& intrMeshA = *intrA.intrinsicMesh;
        ManifoldSurfaceMesh& intrMeshB = *intrB.intrinsicMesh;

        // Map upsampled extrinsic target points -> intrinsic Delaunay target faces & nearest vertices
        // (IntegerCoordinatesIntrinsicTriangulation shares identical vertex indices with the input mesh;
        // check exact vertex-set match in nearestVert's 1-ring first, else closest intrinsic face in 1-ring.)
        auto mapExtrinsicTargetToIntrinsicFace = [](ManifoldSurfaceMesh& extMesh,
                                                    VertexPositionGeometry& extGeom,
                                                    ManifoldSurfaceMesh& intrMesh,
                                                    size_t extFaceIdx,
                                                    const Vector3& extProjPos,
                                                    size_t nearestVertIdx) -> Face {
            Face ef = extMesh.face(extFaceIdx);
            Halfedge eh0 = ef.halfedge();
            std::array<size_t, 3> extTri = {
                eh0.tailVertex().getIndex(),
                eh0.next().tailVertex().getIndex(),
                eh0.next().next().tailVertex().getIndex()
            };
            std::sort(extTri.begin(), extTri.end());

            Vertex wIntr = intrMesh.vertex(nearestVertIdx);
            Face bestF = wIntr.halfedge().face();
            double bestD2 = std::numeric_limits<double>::infinity();
            for (Face fIntr : wIntr.adjacentFaces())
            {
                Halfedge h0 = fIntr.halfedge();
                const size_t i0 = h0.tailVertex().getIndex();
                const size_t i1 = h0.next().tailVertex().getIndex();
                const size_t i2 = h0.next().next().tailVertex().getIndex();
                std::array<size_t, 3> intrTri = {i0, i1, i2};
                std::sort(intrTri.begin(), intrTri.end());
                if (intrTri == extTri)
                {
                    return fIntr;
                }
                const Vector3 p0 = extGeom.vertexPositions[extMesh.vertex(i0)];
                const Vector3 p1 = extGeom.vertexPositions[extMesh.vertex(i1)];
                const Vector3 p2 = extGeom.vertexPositions[extMesh.vertex(i2)];
                const Vector3 proj = point2triangle_projection(extProjPos, p0, p1, p2);
                const double d2 = (proj - extProjPos).norm2();
                if (d2 < bestD2)
                {
                    bestD2 = d2;
                    bestF = fIntr;
                }
            }
            return bestF;
        };

        result.upsampledExtPosA = VertexData<SurfacePoint>(meshA);
        for (size_t v = 0; v < meshA.nVertices(); ++v)
        {
            result.upsampledExtPosA[meshA.vertex(v)] =
                SurfacePoint(meshB.face(upAtoB.extFaceIdx[v]), upAtoB.extBary[v]);
        }

        VertexData<Face> targetFaceAtoB(intrMeshA);
        VertexData<Vertex> intrVMapAtoB(intrMeshA);
        for (size_t v = 0; v < meshA.nVertices(); ++v)
        {
            Vertex vIntrA = intrMeshA.vertex(v);
            targetFaceAtoB[vIntrA] = mapExtrinsicTargetToIntrinsicFace(
                meshB, geomB, intrMeshB, upAtoB.extFaceIdx[v], upAtoB.extProjPos[v], upAtoB.nearestVertIdx[v]);
            intrVMapAtoB[vIntrA] = intrMeshB.vertex(upAtoB.nearestVertIdx[v]);
        }

        VertexData<Face> targetFaceBtoA(intrMeshB);
        VertexData<Vertex> intrVMapBtoA(intrMeshB);
        for (size_t w = 0; w < meshB.nVertices(); ++w)
        {
            Vertex vIntrB = intrMeshB.vertex(w);
            targetFaceBtoA[vIntrB] = mapExtrinsicTargetToIntrinsicFace(
                meshA, geomA, intrMeshA, upBtoA.extFaceIdx[w], upBtoA.extProjPos[w], upBtoA.nearestVertIdx[w]);
            intrVMapBtoA[vIntrB] = intrMeshA.vertex(upBtoA.nearestVertIdx[w]);
        }

        CohomologyBasis cohomA, cohomB;
        cohomA.build(intrMeshA, intrA);
        cohomB.build(intrMeshB, intrB);

        result.finePhiBasisA = cohomA.basisFingerprint();
        result.finePhiBasisB = cohomB.basisFingerprint();

        Eigen::MatrixXi finePhi;
        if (opts.explicitFinePhi != nullptr)
        {
            finePhi = *opts.explicitFinePhi;
            if ((!opts.explicitFinePhiBasisA.empty() && opts.explicitFinePhiBasisA != result.finePhiBasisA) ||
                (!opts.explicitFinePhiBasisB.empty() && opts.explicitFinePhiBasisB != result.finePhiBasisB))
            {
                throw std::runtime_error(
                    "runCoarseToFineMatching: the supplied Phi was written for a different homology basis (file: " +
                    opts.explicitFinePhiBasisA + " / " + opts.explicitFinePhiBasisB + ", these meshes: " +
                    result.finePhiBasisA + " / " + result.finePhiBasisB +
                    "). The meshes were re-exported, remeshed or re-ordered since the .phi file was saved; "
                    "delete the file to infer Phi again.");
            }
            if (!CohomologyBasis::isSymplectic(finePhi, cohomA.J, cohomB.J))
            {
                std::ostringstream oss;
                oss << "runCoarseToFineMatching: provided --phi (" << finePhi.rows() << "x" << finePhi.cols()
                    << ") is NOT symplectic for the fine intrinsic cohomology basis (expected "
                    << (2 * g) << "x" << (2 * g) << " satisfying Phi^T * J_B * Phi == J_A).";
                throw std::runtime_error(oss.str());
            }
            result.stats.finePhiSource = "explicit";
            result.stats.finePhiSymplectic = true;
            result.stats.finePhiReverseConsistent = true;
            result.stats.finePhiRawReverseConsistent = true;
            result.stats.finePhiUnanimousCols = 2 * g;
            result.stats.finePhiRepairedCols = 0;
        }
        else
        {
            // Preferred: exact algebraic homology transfer via the topology-preserving decimation
            // homotopy equivalences:
            //   Phi_fine = Psi_{Bc -> B} * Phi_coarse * Psi_{A -> Ac}  in Sp(2g, Z)
            // Because decimation is a strict homotopy equivalence with zero correspondence drift,
            // Psi_{A -> Ac} and Psi_{Bc -> B} avoid upsampling noise across narrow bridges/foramina.
            bool composedOk = false;
            if (hasCoarsePhi && intrAcPtr && intrBcPtr && decA.mesh && decB.mesh)
            {
                auto buildDecimationVertexMaps = [](ManifoldSurfaceMesh& extFineMesh,
                                                    ManifoldSurfaceMesh& intrFineMesh,
                                                    const DecimateResult& dec,
                                                    ManifoldSurfaceMesh& intrCoarseMesh)
                    -> std::pair<VertexData<Vertex>, VertexData<Vertex>> {
                    VertexData<Vertex> fineToCoarse(intrFineMesh);
                    for (size_t v = 0; v < extFineMesh.nVertices(); ++v)
                    {
                        fineToCoarse[intrFineMesh.vertex(v)] =
                            intrCoarseMesh.vertex(dec.origToDecimatedVertex[v]);
                    }
                    VertexData<Vertex> coarseToFine(intrCoarseMesh);
                    const size_t nC = dec.mesh->nVertices();
                    for (size_t u = 0; u < nC; ++u)
                    {
                        Face ef = extFineMesh.face(dec.origFaceOfDecimatedVertex[u]);
                        Halfedge h0 = ef.halfedge();
                        const std::array<size_t, 3> tri = {
                            h0.tailVertex().getIndex(),
                            h0.next().tailVertex().getIndex(),
                            h0.next().next().tailVertex().getIndex()
                        };
                        const Vector3& b = dec.origBaryOfDecimatedVertex[u];
                        int bestC = 0;
                        if (b.y > b.x && b.y >= b.z) bestC = 1;
                        else if (b.z > b.x && b.z > b.y) bestC = 2;
                        coarseToFine[intrCoarseMesh.vertex(u)] = intrFineMesh.vertex(tri[bestC]);
                    }
                    return {std::move(fineToCoarse), std::move(coarseToFine)};
                };

                auto [f2cA, c2fA] = buildDecimationVertexMaps(meshA, intrMeshA, decA, *intrAcPtr->intrinsicMesh);
                auto [f2cB, c2fB] = buildDecimationVertexMaps(meshB, intrMeshB, decB, *intrBcPtr->intrinsicMesh);

                PhiInferenceResult psiARes = CohomologyBasis::inferHomologyMapConsensus(
                    intrMeshA, intrA, cohomA, *intrAcPtr->intrinsicMesh, *intrAcPtr, cohomAc,
                    f2cA, c2fA);
                PhiInferenceResult psiBRes = CohomologyBasis::inferHomologyMapConsensus(
                    intrMeshB, intrB, cohomB, *intrBcPtr->intrinsicMesh, *intrBcPtr, cohomBc,
                    f2cB, c2fB);

                if (psiARes.symplecticAtoB && psiARes.reverseConsistent &&
                    psiBRes.symplecticBtoA && psiBRes.reverseConsistent)
                {
                    Eigen::Matrix<int64_t, Eigen::Dynamic, Eigen::Dynamic> prod64 =
                        psiBRes.PhiBtoA.cast<int64_t>() *
                        coarsePhi.cast<int64_t>() *
                        psiARes.PhiAtoB.cast<int64_t>();
                    Eigen::MatrixXi composedPhi = prod64.cast<int>();
                    if (CohomologyBasis::isSymplectic(composedPhi, cohomA.J, cohomB.J))
                    {
                        finePhi = std::move(composedPhi);
                        result.stats.finePhiSymplectic = true;
                        result.stats.finePhiReverseConsistent =
                            result.stats.coarsePhiReverseConsistent &&
                            psiARes.reverseConsistent && psiBRes.reverseConsistent;
                        result.stats.finePhiUnanimousCols =
                            std::min(psiARes.unanimousColsAtoB, psiBRes.unanimousColsBtoA);
                        result.stats.finePhiRepairedCols =
                            psiARes.repairedColsAtoB + psiBRes.repairedColsBtoA;
                        // The composition adds no evidence about A <-> B: it inherits whatever the coarse
                        // initializer could not confirm, plus any repair made in the two transfers.
                        const InitDiagnostics& cd = result.stats.coarseInitDiagnostics;
                        const bool coarseRawRevOk = !cd.available || !cd.phiRawReverseChecked || cd.phiRawReverseConsistent;
                        result.stats.finePhiRawReverseConsistent =
                            coarseRawRevOk && psiARes.rawReverseConsistent && psiBRes.rawReverseConsistent;
                        const bool coarseUnconfirmed = cd.available && cd.phiRepaired;
                        const bool psiAUnconfirmed = psiARes.repairedColsAtoB > 0 && !psiARes.rawReverseConsistent;
                        const bool psiBUnconfirmed = psiBRes.repairedColsBtoA > 0 && !psiBRes.rawReverseConsistent;
                        result.stats.finePhiUnconfirmed = coarseUnconfirmed || psiAUnconfirmed || psiBUnconfirmed;
                        result.stats.finePhiUnconfirmedCols = (coarseUnconfirmed ? cd.phiRepairedCols : 0) +
                                                              (psiAUnconfirmed ? psiARes.repairedColsAtoB : 0) +
                                                              (psiBUnconfirmed ? psiBRes.repairedColsBtoA : 0);
                        composedOk = true;
                    }
                }
            }

            if (!composedOk)
            {
                PhiInferenceResult finePhiRes = CohomologyBasis::inferHomologyMapConsensus(
                    intrMeshA, intrA, cohomA, intrMeshB, intrB, cohomB,
                    intrVMapAtoB, intrVMapBtoA);
                result.stats.finePhiSymplectic = finePhiRes.symplecticAtoB;
                result.stats.finePhiReverseConsistent = finePhiRes.reverseConsistent;
                result.stats.finePhiUnanimousCols = finePhiRes.unanimousColsAtoB;
                result.stats.finePhiRepairedCols = finePhiRes.repairedColsAtoB;
                {
                    // The upsampled coarse solution lies in the class the coarse initializer chose, so its
                    // caveat carries over; a repair at this level adds to it.
                    const InitDiagnostics& cd = result.stats.coarseInitDiagnostics;
                    const bool coarseRawRevOk = !cd.available || !cd.phiRawReverseChecked || cd.phiRawReverseConsistent;
                    result.stats.finePhiRawReverseConsistent = coarseRawRevOk && finePhiRes.rawReverseConsistent;
                    const bool coarseUnconfirmed = cd.available && cd.phiRepaired;
                    const bool fineUnconfirmed = (finePhiRes.repairedColsAtoB > 0 || finePhiRes.repairedColsBtoA > 0) &&
                                                 !finePhiRes.rawReverseConsistent;
                    result.stats.finePhiUnconfirmed = coarseUnconfirmed || fineUnconfirmed;
                    result.stats.finePhiUnconfirmedCols =
                        (coarseUnconfirmed ? cd.phiRepairedCols : 0) +
                        (fineUnconfirmed ? finePhiRes.repairedColsAtoB + finePhiRes.repairedColsBtoA : 0);
                }
                if (!finePhiRes.symplecticAtoB)
                {
                    throw std::runtime_error(
                        "runCoarseToFineMatching: fine consensus Phi inference failed symplectic check!");
                }
                finePhi = finePhiRes.PhiAtoB;
            }
        }

        result.stats.phiNearbyScreen =
            CohomologyBasis::screenNearbySymplecticCandidates(cohomA, cohomB, finePhi);

        // Release all coarse-level structures before allocating fine coexact/band memory
        // (upAtoB is released right after lifting smooth auto-anchors below)
        cohomAc = CohomologyBasis{};
        cohomBc = CohomologyBasis{};
        intrAcPtr.reset();
        intrBcPtr.reset();
        decA = DecimateResult{};
        decB = DecimateResult{};
        upBtoA = UpsampledMap{};
        releaseUnusedHeapPages();

        PinnedCoexactSolver coexactA(intrMeshA, intrA);
        PinnedCoexactSolver coexactB(intrMeshB, intrB);

        PoincareBundleConnection poincare;
        poincare.build(intrMeshA, intrA, cohomA, coexactA,
                       intrMeshB, intrB, cohomB, coexactB,
                       finePhi, 1e-2, opts.baseCurvature, 0, 0.25 * M_PI, opts.verbose);
        result.stats.arakelovGuardA = poincare.curvatureGuardStatsA();
        result.stats.arakelovGuardB = poincare.curvatureGuardStatsB();

        const int autoK = std::clamp(static_cast<int>(std::round(1.9 * hRatio)), 5, 7);
        int activeK = (opts.bandRings > 0) ? opts.bandRings : autoK;

        // Reindex fine landmarks onto fine intrinsic meshes
        std::vector<Landmark> fineIntrLandmarks;
        fineIntrLandmarks.reserve(landmarks.size());
        for (const Landmark& lm : landmarks)
        {
            Landmark flm;
            flm.weight = lm.weight;
            for (const SurfacePoint& sp : lm.pt_A)
            {
                if (sp != SurfacePoint())
                    flm.pt_A.emplace_back(intrMeshA.vertex(surfacePointToNearestOrigVert(sp)));
            }
            for (const SurfacePoint& sp : lm.pt_B)
            {
                if (sp != SurfacePoint())
                    flm.pt_B.emplace_back(intrMeshB.vertex(surfacePointToNearestOrigVert(sp)));
            }
            if (!flm.pt_A.empty() && !flm.pt_B.empty())
            {
                fineIntrLandmarks.push_back(std::move(flm));
            }
        }
        if ((fineIntrLandmarks.empty() || opts.supplementAutoAnchors) && !liftedAutoAnchors.empty())
        {
            for (const auto& [fA, fB, w] : liftedAutoAnchors)
            {
                // Use Stage A's smooth upsampled correspondence target at each salient fine anchor site
                // (eliminates coarse vertex-snapping jitter while remaining 100% centered in the fine band!)
                const size_t smoothFB = upAtoB.nearestVertIdx[fA];
                fineIntrLandmarks.push_back(Landmark{
                    {SurfacePoint(intrMeshA.vertex(fA))},
                    {SurfacePoint(intrMeshB.vertex(smoothFB))},
                    std::min(w, 0.78)
                });
                (void)fB;
            }
        }
        upAtoB = UpsampledMap{};
        const auto tFineSetup1 = std::chrono::high_resolution_clock::now();
        result.stats.fineSetupMs = std::chrono::duration<double, std::milli>(tFineSetup1 - tFineSetup0).count();

        BandedPoincareSolver banded(intrMeshA, intrMeshB, intrA, intrB, geomA, geomB,
                                    cohomA, cohomB, coexactA, coexactB, poincare);
        banded.options.bandRings = activeK;
        banded.options.doubleWellCoeff = opts.doubleWellCoeff;
        banded.options.initializeFlatHolonomyFromMap = opts.initializeFlatHolonomyFromMap;
        banded.options.maxIterations = opts.fineMaxIterations;
        banded.options.blopexMaxIterations = 450;
        banded.options.lbfgsMemSize = opts.lbfgsMemSize;
        banded.options.numThreads = opts.numThreads;
        banded.options.verbose = opts.verbose;

        const std::vector<double> epsSchedule =
            opts.fineEpsSchedule.empty() ? banded.recommendedEpsilonSchedule() : opts.fineEpsSchedule;
        result.stats.fineEpsScheduleUsed = epsSchedule;

        auto runBandedPass = [&](int kRings, const std::vector<double>& sched,
                                 VertexData<SurfacePoint>& outIntrA,
                                 VertexData<SurfacePoint>& outIntrB,
                                 ExtractionStats& outExtStats) {
            const auto tI0 = std::chrono::high_resolution_clock::now();
            banded.buildBand(targetFaceAtoB, targetFaceBtoA, kRings);
            if (!fineIntrLandmarks.empty()) banded.setLandmarks(fineIntrLandmarks);
            banded.initializeFromTargetFaces(targetFaceAtoB, targetFaceBtoA);
            const auto tI1 = std::chrono::high_resolution_clock::now();
            result.stats.fineInitMs += std::chrono::duration<double, std::milli>(tI1 - tI0).count();

            if (opts.verbose)
            {
                const auto& bs = banded.stats();
                std::cout << "[CoarseToFine] Band k=" << kRings
                          << ": N_int=" << bs.nInterior << ", N_tot=" << bs.nTotal
                          << ", E=(" << bs.nBandedEdgesA << "," << bs.nBandedEdgesB << ")"
                          << " | Stokes deg+1=(" << bs.collarDegOkA << "/" << bs.nVA
                          << ", " << bs.collarDegOkB << "/" << bs.nVB << ")"
                          << " | BLOPEX=" << bs.blopexMatvecs << " mv ("
                          << std::setprecision(0) << bs.blopexMs << " ms, coex="
                          << bs.coexactStreamMs << " ms, PeakRSS=" << std::setprecision(1)
                          << getProcessPeakRssMB() << "MB)" << std::endl;
            }

            const auto tS0 = std::chrono::high_resolution_clock::now();
            for (double e : sched)
            {
                banded.optimize(e);
                result.stats.optimizerStages.push_back(
                    {"fine", e, banded.stats().lbfgsRet, banded.stats().lbfgsIters});
            }
            const auto tS1 = std::chrono::high_resolution_clock::now();
            result.stats.fineSolveMs += std::chrono::duration<double, std::milli>(tS1 - tS0).count();
            if (opts.verbose)
            {
                std::cout << "[CoarseToFine] Fine L-BFGS done (" << std::setprecision(0) << result.stats.fineSolveMs
                          << " ms, PeakRSS=" << std::setprecision(1) << getProcessPeakRssMB() << "MB)" << std::endl;
            }

            const auto tE0 = std::chrono::high_resolution_clock::now();
            std::tie(outIntrA, outIntrB) = banded.extractCorrespondence(&outExtStats);
            const auto tE1 = std::chrono::high_resolution_clock::now();
            result.stats.fineExtractMs += std::chrono::duration<double, std::milli>(tE1 - tE0).count();
            if (opts.verbose)
            {
                std::cout << "[CoarseToFine] Extract k=" << kRings
                          << ": slicesA=" << outExtStats.uniquePlusOneA << "/" << outExtStats.nSlicesA
                          << " (miss=" << outExtStats.missingA << ",extra=" << outExtStats.extraVortexSlicesA << ")"
                          << " slicesB=" << outExtStats.uniquePlusOneB << "/" << outExtStats.nSlicesB
                          << " (miss=" << outExtStats.missingB << ",extra=" << outExtStats.extraVortexSlicesB << ")"
                          << " collarTouch=(" << banded.stats().collarTouchA << "," << banded.stats().collarTouchB << ")"
                          << std::endl;
            }
        };

        VertexData<SurfacePoint> fineIntrPosA(intrMeshA), fineIntrPosB(intrMeshB);
        ExtractionStats fineExtStats;
        runBandedPass(activeK, epsSchedule, fineIntrPosA, fineIntrPosB, fineExtStats);

        // Optional recentering pass if any extracted vortex landed on a triangle touching the Dirichlet collar
        // (or if any slice had non-+1 Stokes winding before recentering). Widen by +1 ring per recenter pass
        // (buildBand frees the prior pass's mmap buffers first so Peak RSS stays bounded).
        int recenterPasses = 0;
        while ((banded.stats().collarTouchA > 0 || banded.stats().collarTouchB > 0 ||
                banded.stats().collarDegOkA < intrMeshA.nVertices() ||
                banded.stats().collarDegOkB < intrMeshB.nVertices() ||
                fineExtStats.missingA > 0 || fineExtStats.missingB > 0) &&
               recenterPasses < opts.fineMaxRecenterPasses)
        {
            ++recenterPasses;
            activeK += 1;
            if (opts.verbose)
            {
                std::cout << "[CoarseToFine] Recentering triggered (collarTouch=("
                          << banded.stats().collarTouchA << "," << banded.stats().collarTouchB
                          << "), Stokes=(" << banded.stats().collarDegOkA << "/" << intrMeshA.nVertices()
                          << "," << banded.stats().collarDegOkB << "/" << intrMeshB.nVertices()
                          << ")); recentering with k=" << activeK << " (pass " << recenterPasses << ")" << std::endl;
            }
            for (Vertex vA : intrMeshA.vertices())
            {
                if (fineIntrPosA[vA] != SurfacePoint())
                {
                    targetFaceAtoB[vA] = fineIntrPosA[vA].inSomeFace().face;
                }
            }
            for (Vertex vB : intrMeshB.vertices())
            {
                if (fineIntrPosB[vB] != SurfacePoint())
                {
                    targetFaceBtoA[vB] = fineIntrPosB[vB].inSomeFace().face;
                }
            }
            std::vector<double> polishSched = {epsSchedule.back()};
            runBandedPass(activeK, polishSched, fineIntrPosA, fineIntrPosB, fineExtStats);
        }

        // Map fine intrinsic correspondences -> extrinsic input meshes (meshA, meshB)
        result.extPosA = VertexData<SurfacePoint>(meshA);
        for (Vertex vA : meshA.vertices())
        {
            SurfacePoint p = fineIntrPosA[intrMeshA.vertex(vA.getIndex())];
            if (p != SurfacePoint()) result.extPosA[vA] = intrB.equivalentPointOnInput(p);
        }
        result.extPosB = VertexData<SurfacePoint>(meshB);
        for (Vertex vB : meshB.vertices())
        {
            SurfacePoint p = fineIntrPosB[intrMeshB.vertex(vB.getIndex())];
            if (p != SurfacePoint()) result.extPosB[vB] = intrA.equivalentPointOnInput(p);
        }

        // Verify induced homology map of final fine correspondence
        result.finePhi = finePhi;
        result.flatHolonomyA = banded.getFlatHolonomyA();
        result.flatHolonomyB = banded.getFlatHolonomyB();
        if (fineExtStats.missingA == 0)
        {
            VertexData<Vertex> finalVMapA = surfacePointMapToNearestVerts(intrMeshA, fineIntrPosA);
            if (fineExtStats.missingB == 0)
            {
                VertexData<Vertex> finalVMapB = surfacePointMapToNearestVerts(intrMeshB, fineIntrPosB);
                PhiInferenceResult checkRes = CohomologyBasis::inferHomologyMapConsensus(
                    intrMeshA, intrA, cohomA, intrMeshB, intrB, cohomB,
                    finalVMapA, finalVMapB);
                result.inducedFinePhi = checkRes.PhiAtoB;
                result.stats.postOptPhiRawReverseChecked = true;
                result.stats.postOptPhiRawReverseConsistent = checkRes.rawReverseConsistent;
            }
            else
            {
                result.inducedFinePhi = CohomologyBasis::inferHomologyMapConsensusOneWay(
                    intrMeshA, intrA, cohomA, intrMeshB, intrB, cohomB, finalVMapA);
            }
            result.finePhiExact = (result.inducedFinePhi == finePhi);
        }

        const auto& bs = banded.stats();
        const auto tTotal1 = std::chrono::high_resolution_clock::now();
        result.stats.bandRings = bs.bandRings;
        result.stats.bandEntriesInterior = bs.nInterior;
        result.stats.bandEntriesTotal = bs.nTotal;
        result.stats.collarDegOkA = bs.collarDegOkA;
        result.stats.collarDegOkB = bs.collarDegOkB;
        result.stats.collarTouchA = bs.collarTouchA;
        result.stats.collarTouchB = bs.collarTouchB;
        result.stats.recenterPasses = recenterPasses;
        result.stats.finalEnergy = bs.finalEnergy;
        result.stats.lbfgsRet = bs.lbfgsRet;
        result.stats.lbfgsIters = bs.lbfgsIters;
        result.stats.blopexMatvecs = bs.blopexMatvecs;
        result.stats.extractionStats = fineExtStats;
        result.stats.totalMs = std::chrono::duration<double, std::milli>(tTotal1 - tTotal0).count();
        result.stats.peakRssMB = getProcessPeakRssMB();

        return result;
    }

    CoarseToFineResult runWarmStartedBandedRefinement(ManifoldSurfaceMesh& meshA,
                                                      VertexPositionGeometry& geomA,
                                                      ManifoldSurfaceMesh& meshB,
                                                      VertexPositionGeometry& geomB,
                                                      const WarmStartHint& hint,
                                                      const std::vector<Landmark>& landmarks,
                                                      const CoarseToFineOptions& opts)
    {
        const auto tTotal0 = std::chrono::high_resolution_clock::now();

        if (hint.prevExtPosA == nullptr || hint.prevExtPosB == nullptr)
        {
            throw std::runtime_error("runWarmStartedBandedRefinement: prevExtPosA and prevExtPosB are required");
        }
        if (meshA.nBoundaryLoops() != 0 || meshB.nBoundaryLoops() != 0)
        {
            throw std::runtime_error("runWarmStartedBandedRefinement: requires closed meshes");
        }
        const int g = meshA.genus();
        if (g != meshB.genus() || g < 1)
        {
            throw std::runtime_error("runWarmStartedBandedRefinement: requires matching genus >= 1");
        }

        CoarseToFineResult result;
        result.stats.genus = g;
        result.stats.fineVA = meshA.nVertices();
        result.stats.fineVB = meshB.nVertices();
        result.stats.coarseVA = meshA.nVertices();
        result.stats.coarseVB = meshB.nVertices();

        geomA.requireMeshLengthScale();
        geomB.requireMeshLengthScale();
        result.stats.fineMeanEdge = 0.5 * (geomA.meshLengthScale + geomB.meshLengthScale);
        result.stats.coarseMeanEdge = result.stats.fineMeanEdge;

        const auto tFineSetup0 = std::chrono::high_resolution_clock::now();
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

        ManifoldSurfaceMesh& intrMeshA = *intrA.intrinsicMesh;
        ManifoldSurfaceMesh& intrMeshB = *intrB.intrinsicMesh;

        auto mapPrevExtToIntr = [](ManifoldSurfaceMesh& extSrc,
                                   ManifoldSurfaceMesh& extDst,
                                   VertexPositionGeometry& extGeomDst,
                                   ManifoldSurfaceMesh& intrSrc,
                                   ManifoldSurfaceMesh& intrDst,
                                   const VertexData<SurfacePoint>& prevExtMap,
                                   VertexData<Face>& outTargetFace,
                                   VertexData<Vertex>& outVMap,
                                   size_t& outInpainted) {
            outTargetFace = VertexData<Face>(intrSrc);
            outVMap = VertexData<Vertex>(intrSrc);
            outInpainted = 0;
            if (prevExtMap.size() != extSrc.nVertices())
            {
                throw std::runtime_error("runWarmStartedBandedRefinement: the previous correspondence has " +
                                         std::to_string(prevExtMap.size()) + " entries for a mesh of " +
                                         std::to_string(extSrc.nVertices()) + " vertices");
            }
            std::vector<char> hasTarget(extSrc.nVertices(), 0);
            for (size_t v = 0; v < extSrc.nVertices(); ++v)
            {
                Vertex vExt = extSrc.vertex(v);
                Vertex vIntr = intrSrc.vertex(v);
                SurfacePoint sp = prevExtMap[vExt];
                if (sp == SurfacePoint())
                {
                    continue; // filled from mapped neighbours after this loop
                }
                hasTarget[v] = 1;
                const size_t nearestV = surfacePointToNearestOrigVert(sp);
                outVMap[vIntr] = intrDst.vertex(nearestV);
                const Vector3 projPos = sp.interpolate(extGeomDst.vertexPositions);

                // Match intrinsic face in 1-ring of nearestV
                std::array<size_t, 3> extTri = {0, 0, 0};
                bool hasExtTri = false;
                if (sp.type == SurfacePointType::Face)
                {
                    Halfedge eh0 = sp.face.halfedge();
                    extTri = {
                        eh0.tailVertex().getIndex(),
                        eh0.next().tailVertex().getIndex(),
                        eh0.next().next().tailVertex().getIndex()
                    };
                    std::sort(extTri.begin(), extTri.end());
                    hasExtTri = true;
                }

                Vertex wIntr = intrDst.vertex(nearestV);
                Face bestF = wIntr.halfedge().face();
                double bestD2 = std::numeric_limits<double>::infinity();
                bool exactHit = false;
                for (Face fIntr : wIntr.adjacentFaces())
                {
                    Halfedge h0 = fIntr.halfedge();
                    const size_t i0 = h0.tailVertex().getIndex();
                    const size_t i1 = h0.next().tailVertex().getIndex();
                    const size_t i2 = h0.next().next().tailVertex().getIndex();
                    if (hasExtTri)
                    {
                        std::array<size_t, 3> intrTri = {i0, i1, i2};
                        std::sort(intrTri.begin(), intrTri.end());
                        if (intrTri == extTri)
                        {
                            bestF = fIntr;
                            exactHit = true;
                            break;
                        }
                    }
                    const Vector3 p0 = extGeomDst.vertexPositions[extDst.vertex(i0)];
                    const Vector3 p1 = extGeomDst.vertexPositions[extDst.vertex(i1)];
                    const Vector3 p2 = extGeomDst.vertexPositions[extDst.vertex(i2)];
                    const Vector3 proj = point2triangle_projection(projPos, p0, p1, p2);
                    const double d2 = (proj - projPos).norm2();
                    if (d2 < bestD2)
                    {
                        bestD2 = d2;
                        bestF = fIntr;
                    }
                }
                (void)exactHit;
                outTargetFace[vIntr] = bestF;
            }

            // A vertex with no previous correspondence takes the target of the nearest vertex that has one
            // (breadth-first over the source mesh). It used to be sent to vertex 0 / face 0 of the other mesh,
            // which centres its band on an unrelated place: on a 1,550-vertex genus-2 pair with 14 blank
            // entries that lost 101 correspondences (tests/fix_tests_c2f.h), forcing a full re-registration.
            std::vector<size_t> frontier;
            for (size_t v = 0; v < extSrc.nVertices(); ++v)
            {
                if (hasTarget[v]) frontier.push_back(v);
            }
            if (frontier.empty())
            {
                throw std::runtime_error("runWarmStartedBandedRefinement: the previous correspondence is empty");
            }
            for (size_t head = 0; head < frontier.size(); ++head)
            {
                const Vertex vSrc = intrSrc.vertex(frontier[head]);
                for (Vertex nb : vSrc.adjacentVertices())
                {
                    const size_t ni = nb.getIndex();
                    if (hasTarget[ni]) continue;
                    hasTarget[ni] = 1;
                    outVMap[nb] = outVMap[vSrc];
                    outTargetFace[nb] = outTargetFace[vSrc];
                    ++outInpainted;
                    frontier.push_back(ni);
                }
            }
        };

        VertexData<Face> targetFaceAtoB, targetFaceBtoA;
        VertexData<Vertex> intrVMapAtoB, intrVMapBtoA;
        mapPrevExtToIntr(meshA, meshB, geomB, intrMeshA, intrMeshB, *hint.prevExtPosA, targetFaceAtoB, intrVMapAtoB,
                         result.stats.warmStartInpaintedA);
        mapPrevExtToIntr(meshB, meshA, geomA, intrMeshB, intrMeshA, *hint.prevExtPosB, targetFaceBtoA, intrVMapBtoA,
                         result.stats.warmStartInpaintedB);
        result.upsampledExtPosA = *hint.prevExtPosA;

        CohomologyBasis cohomA, cohomB;
        cohomA.build(intrMeshA, intrA);
        cohomB.build(intrMeshB, intrB);

        Eigen::MatrixXi finePhi;
        if (hint.exactFinePhi != nullptr &&
            CohomologyBasis::isSymplectic(*hint.exactFinePhi, cohomA.J, cohomB.J))
        {
            // Exact algebraic homology transfer Phi_t = Phi_{t-1} * Psi_{T_t -> T_{t-1}} in Sp(2g, Z):
            // zero correspondence noise across narrow high-genus bridges!
            finePhi = *hint.exactFinePhi;
            result.stats.finePhiSource = "transferred";
            result.stats.finePhiSymplectic = true;
            result.stats.finePhiReverseConsistent = true;
            result.stats.finePhiRawReverseConsistent = true;
            result.stats.finePhiUnanimousCols = 2 * g;
            result.stats.finePhiRepairedCols = 0;
        }
        else
        {
            PhiInferenceResult finePhiRes = CohomologyBasis::inferHomologyMapConsensus(
                intrMeshA, intrA, cohomA, intrMeshB, intrB, cohomB,
                intrVMapAtoB, intrVMapBtoA);
            if (finePhiRes.symplecticAtoB)
            {
                finePhi = finePhiRes.PhiAtoB;
                result.stats.finePhiSource = "inferred";
                result.stats.finePhiSymplectic = true;
                result.stats.finePhiReverseConsistent = finePhiRes.reverseConsistent;
                result.stats.finePhiRawReverseConsistent = finePhiRes.rawReverseConsistent;
                result.stats.finePhiUnanimousCols = finePhiRes.unanimousColsAtoB;
                result.stats.finePhiRepairedCols = finePhiRes.repairedColsAtoB;
                result.stats.finePhiUnconfirmed = (finePhiRes.repairedColsAtoB > 0 || finePhiRes.repairedColsBtoA > 0) &&
                                                  !finePhiRes.rawReverseConsistent;
                result.stats.finePhiUnconfirmedCols =
                    result.stats.finePhiUnconfirmed ? finePhiRes.repairedColsAtoB + finePhiRes.repairedColsBtoA : 0;
            }
            else if (hint.prevFinePhi != nullptr &&
                     CohomologyBasis::isSymplectic(*hint.prevFinePhi, cohomA.J, cohomB.J))
            {
                // Inference from the warm-start map failed. The previous matrix is reused on symplecticity
                // alone; the flags below are kept for callers that read them, but they are not evidence here,
                // which finePhiSource says.
                finePhi = *hint.prevFinePhi;
                result.stats.finePhiSource = "previous";
                result.stats.finePhiUnconfirmed = true;
                result.stats.finePhiSymplectic = true;
                result.stats.finePhiReverseConsistent = true;
                result.stats.finePhiRawReverseConsistent = false;
                result.stats.finePhiUnanimousCols = 2 * g;
                result.stats.finePhiRepairedCols = 0;
            }
            else
            {
                throw std::runtime_error(
                    "runWarmStartedBandedRefinement: failed to infer symplectic fine Phi from warm-start map");
            }
        }

        result.stats.phiNearbyScreen =
            CohomologyBasis::screenNearbySymplecticCandidates(cohomA, cohomB, finePhi);

        PinnedCoexactSolver coexactA(intrMeshA, intrA);
        PinnedCoexactSolver coexactB(intrMeshB, intrB);

        PoincareBundleConnection poincare;
        poincare.build(intrMeshA, intrA, cohomA, coexactA,
                       intrMeshB, intrB, cohomB, coexactB,
                       finePhi, 1e-2, opts.baseCurvature, 0, 0.25 * M_PI, opts.verbose);
        result.stats.arakelovGuardA = poincare.curvatureGuardStatsA();
        result.stats.arakelovGuardB = poincare.curvatureGuardStatsB();

        std::vector<Landmark> fineIntrLandmarks;
        fineIntrLandmarks.reserve(landmarks.size());
        for (const Landmark& lm : landmarks)
        {
            Landmark flm;
            flm.weight = lm.weight;
            for (const SurfacePoint& sp : lm.pt_A)
                if (sp != SurfacePoint()) flm.pt_A.emplace_back(intrMeshA.vertex(surfacePointToNearestOrigVert(sp)));
            for (const SurfacePoint& sp : lm.pt_B)
                if (sp != SurfacePoint()) flm.pt_B.emplace_back(intrMeshB.vertex(surfacePointToNearestOrigVert(sp)));
            if (!flm.pt_A.empty() && !flm.pt_B.empty()) fineIntrLandmarks.push_back(std::move(flm));
        }

        const auto tFineSetup1 = std::chrono::high_resolution_clock::now();
        result.stats.fineSetupMs = std::chrono::duration<double, std::milli>(tFineSetup1 - tFineSetup0).count();

        int activeK = (opts.bandRings > 0) ? opts.bandRings : std::max(3, hint.bandRings);
        BandedPoincareSolver banded(intrMeshA, intrMeshB, intrA, intrB, geomA, geomB,
                                    cohomA, cohomB, coexactA, coexactB, poincare);
        banded.options.bandRings = activeK;
        banded.options.doubleWellCoeff = opts.doubleWellCoeff;
        banded.options.initializeFlatHolonomyFromMap = opts.initializeFlatHolonomyFromMap;
        banded.options.maxIterations = opts.fineMaxIterations;
        banded.options.blopexMaxIterations = 450;
        banded.options.lbfgsMemSize = opts.lbfgsMemSize;
        banded.options.numThreads = opts.numThreads;
        banded.options.verbose = opts.verbose;

        std::vector<double> epsSchedule;
        if (!opts.fineEpsSchedule.empty())
        {
            epsSchedule = opts.fineEpsSchedule;
        }
        else
        {
            auto fullSched = banded.recommendedEpsilonSchedule();
            epsSchedule = (hint.singlePolishStage && !fullSched.empty())
                              ? std::vector<double>{fullSched.back()}
                              : fullSched;
        }
        result.stats.fineEpsScheduleUsed = epsSchedule;

        bool stokesAborted = false;
        auto runPass = [&](int kRings, const std::vector<double>& sched,
                           VertexData<SurfacePoint>& outIntrA,
                           VertexData<SurfacePoint>& outIntrB,
                           ExtractionStats& outExtStats,
                           bool isFinalPass) {
            stokesAborted = false;
            const auto tI0 = std::chrono::high_resolution_clock::now();
            banded.buildBand(targetFaceAtoB, targetFaceBtoA, kRings);
            if (!fineIntrLandmarks.empty()) banded.setLandmarks(fineIntrLandmarks);
            banded.initializeFromTargetFaces(targetFaceAtoB, targetFaceBtoA);
            const auto tI1 = std::chrono::high_resolution_clock::now();
            result.stats.fineInitMs += std::chrono::duration<double, std::milli>(tI1 - tI0).count();

            // By Stokes' theorem on the frozen Dirichlet collar, if the initial collar winding fails
            // on any slice at the maximum allowed band radius (or severely > 0.5% of slices on Pass 1),
            // L-BFGS cannot create a +1 vortex there; fail fast to avoid wasting cycles before fallback.
            const size_t stokesMissA = intrMeshA.nVertices() - banded.stats().collarDegOkA;
            const size_t stokesMissB = intrMeshB.nVertices() - banded.stats().collarDegOkB;
            const bool stokesBroken = (stokesMissA > 0 || stokesMissB > 0);
            const bool stokesSevere = (stokesMissA + stokesMissB) * 200 >
                                      (intrMeshA.nVertices() + intrMeshB.nVertices());
            if (stokesBroken && (isFinalPass || stokesSevere))
            {
                stokesAborted = true;
                outExtStats = ExtractionStats{};
                outExtStats.nSlicesA = intrMeshA.nVertices();
                outExtStats.nSlicesB = intrMeshB.nVertices();
                outExtStats.missingA = stokesMissA;
                outExtStats.missingB = stokesMissB;
                return;
            }

            const auto tS0 = std::chrono::high_resolution_clock::now();
            for (double e : sched)
            {
                banded.optimize(e);
                result.stats.optimizerStages.push_back(
                    {"fine", e, banded.stats().lbfgsRet, banded.stats().lbfgsIters});
            }
            const auto tS1 = std::chrono::high_resolution_clock::now();
            result.stats.fineSolveMs += std::chrono::duration<double, std::milli>(tS1 - tS0).count();

            const auto tE0 = std::chrono::high_resolution_clock::now();
            std::tie(outIntrA, outIntrB) = banded.extractCorrespondence(&outExtStats);
            const auto tE1 = std::chrono::high_resolution_clock::now();
            result.stats.fineExtractMs += std::chrono::duration<double, std::milli>(tE1 - tE0).count();
        };

        VertexData<SurfacePoint> fineIntrPosA(intrMeshA), fineIntrPosB(intrMeshB);
        ExtractionStats fineExtStats;
        runPass(activeK, epsSchedule, fineIntrPosA, fineIntrPosB, fineExtStats,
                opts.fineMaxRecenterPasses <= 0);

        auto recenterTargetFaces = [](ManifoldSurfaceMesh& srcMesh,
                                      const VertexData<SurfacePoint>& extractedPos,
                                      VertexData<Face>& targetFaces) {
            const size_t nV = srcMesh.nVertices();
            std::vector<uint8_t> valid(nV, 0);
            std::vector<Vertex> queue;
            queue.reserve(nV);
            for (Vertex v : srcMesh.vertices())
            {
                if (extractedPos[v] != SurfacePoint())
                {
                    targetFaces[v] = extractedPos[v].inSomeFace().face;
                    valid[v.getIndex()] = 1;
                    queue.push_back(v);
                }
            }
            // BFS-inpaint any missing slices from valid neighbors so recentering never leaves
            // a discontinuous tear of stale Pass-1 target faces inside the recentered band.
            for (size_t qh = 0; qh < queue.size(); ++qh)
            {
                Vertex u = queue[qh];
                for (Vertex nb : u.adjacentVertices())
                {
                    const size_t ni = nb.getIndex();
                    if (!valid[ni])
                    {
                        valid[ni] = 1;
                        targetFaces[nb] = targetFaces[u];
                        queue.push_back(nb);
                    }
                }
            }
        };

        int recenterPasses = 0;
        while (!stokesAborted &&
               (banded.stats().collarTouchA > 0 || banded.stats().collarTouchB > 0 ||
                banded.stats().collarDegOkA < intrMeshA.nVertices() ||
                banded.stats().collarDegOkB < intrMeshB.nVertices() ||
                fineExtStats.missingA > 0 || fineExtStats.missingB > 0) &&
               recenterPasses < opts.fineMaxRecenterPasses)
        {
            ++recenterPasses;
            activeK += 1;
            recenterTargetFaces(intrMeshA, fineIntrPosA, targetFaceAtoB);
            recenterTargetFaces(intrMeshB, fineIntrPosB, targetFaceBtoA);
            runPass(activeK, epsSchedule, fineIntrPosA, fineIntrPosB, fineExtStats,
                    recenterPasses >= opts.fineMaxRecenterPasses);
        }

        result.stats.stokesAborted = stokesAborted;
        if (stokesAborted)
        {
            // The last pass stopped at the winding check and produced no correspondence. Whatever an earlier
            // pass left in the maps belongs to a different band, so it must not be returned next to this
            // pass's statistics, and nothing below may read it: every vertex is reported unmapped.
            fineIntrPosA = VertexData<SurfacePoint>(intrMeshA);
            fineIntrPosB = VertexData<SurfacePoint>(intrMeshB);
            fineExtStats.missingA = intrMeshA.nVertices();
            fineExtStats.missingB = intrMeshB.nVertices();
        }

        result.extPosA = VertexData<SurfacePoint>(meshA);
        for (Vertex vA : meshA.vertices())
        {
            SurfacePoint p = fineIntrPosA[intrMeshA.vertex(vA.getIndex())];
            if (p != SurfacePoint()) result.extPosA[vA] = intrB.equivalentPointOnInput(p);
        }
        result.extPosB = VertexData<SurfacePoint>(meshB);
        for (Vertex vB : meshB.vertices())
        {
            SurfacePoint p = fineIntrPosB[intrMeshB.vertex(vB.getIndex())];
            if (p != SurfacePoint()) result.extPosB[vB] = intrA.equivalentPointOnInput(p);
        }

        result.finePhi = finePhi;
        result.flatHolonomyA = banded.getFlatHolonomyA();
        result.flatHolonomyB = banded.getFlatHolonomyB();
        if (fineExtStats.missingA == 0)
        {
            VertexData<Vertex> finalVMapA = surfacePointMapToNearestVerts(intrMeshA, fineIntrPosA);
            if (fineExtStats.missingB == 0)
            {
                VertexData<Vertex> finalVMapB = surfacePointMapToNearestVerts(intrMeshB, fineIntrPosB);
                PhiInferenceResult checkRes = CohomologyBasis::inferHomologyMapConsensus(
                    intrMeshA, intrA, cohomA, intrMeshB, intrB, cohomB,
                    finalVMapA, finalVMapB);
                result.inducedFinePhi = checkRes.PhiAtoB;
                result.stats.postOptPhiRawReverseChecked = true;
                result.stats.postOptPhiRawReverseConsistent = checkRes.rawReverseConsistent;
            }
            else
            {
                result.inducedFinePhi = CohomologyBasis::inferHomologyMapConsensusOneWay(
                    intrMeshA, intrA, cohomA, intrMeshB, intrB, cohomB, finalVMapA);
            }
            result.finePhiExact = (result.inducedFinePhi == finePhi);
        }

        const auto& bs = banded.stats();
        const auto tTotal1 = std::chrono::high_resolution_clock::now();
        result.stats.bandRings = bs.bandRings;
        result.stats.bandEntriesInterior = bs.nInterior;
        result.stats.bandEntriesTotal = bs.nTotal;
        result.stats.collarDegOkA = bs.collarDegOkA;
        result.stats.collarDegOkB = bs.collarDegOkB;
        result.stats.collarTouchA = bs.collarTouchA;
        result.stats.collarTouchB = bs.collarTouchB;
        result.stats.recenterPasses = recenterPasses;
        result.stats.finalEnergy = bs.finalEnergy;
        result.stats.lbfgsRet = bs.lbfgsRet;
        result.stats.lbfgsIters = bs.lbfgsIters;
        result.stats.blopexMatvecs = bs.blopexMatvecs;
        result.stats.extractionStats = fineExtStats;
        result.stats.totalMs = std::chrono::duration<double, std::milli>(tTotal1 - tTotal0).count();
        result.stats.peakRssMB = getProcessPeakRssMB();
        return result;
    }
} // namespace minimalmatching
