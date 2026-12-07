#include "topology/hole_capper.h"

#include "matching/spectral_initializer.h"

#include "geometrycentral/surface/heat_method_distance.h"
#include "geometrycentral/surface/surface_mesh_factories.h"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace minimalmatching
{
    using namespace geometrycentral;
    using namespace geometrycentral::surface;

    namespace
    {
        // Map a SurfacePoint on capDst.mesh (known to lie on an original face fIdx < origNF)
        // safely onto origOpenMeshDst.face(fIdx), accounting for any halfedge cycle permutation.
        SurfacePoint transferOriginalFacePoint(
            ManifoldSurfaceMesh& origMesh,
            const SurfacePoint& spCapped,
            const VertexData<size_t>& capVInd)
        {
            const size_t fIdx = spCapped.face.getIndex();
            Face fOrig = origMesh.face(fIdx);

            Halfedge hCap = spCapped.face.halfedge();
            size_t capVerts[3] = {
                capVInd[hCap.tailVertex()],
                capVInd[hCap.next().tailVertex()],
                capVInd[hCap.next().next().tailVertex()]
            };
            double capBary[3] = {spCapped.faceCoords.x, spCapped.faceCoords.y, spCapped.faceCoords.z};

            Halfedge hOrig = fOrig.halfedge();
            size_t origVerts[3] = {
                hOrig.tailVertex().getIndex(),
                hOrig.next().tailVertex().getIndex(),
                hOrig.next().next().tailVertex().getIndex()
            };

            double origBary[3] = {0.0, 0.0, 0.0};
            for (int i = 0; i < 3; ++i)
            {
                for (int j = 0; j < 3; ++j)
                {
                    if (origVerts[i] == capVerts[j])
                    {
                        origBary[i] = capBary[j];
                        break;
                    }
                }
            }
            const double sumB = origBary[0] + origBary[1] + origBary[2];
            if (sumB > 1e-12)
            {
                origBary[0] /= sumB;
                origBary[1] /= sumB;
                origBary[2] /= sumB;
            }
            else
            {
                origBary[0] = origBary[1] = origBary[2] = 1.0 / 3.0;
            }
            return SurfacePoint(fOrig, Vector3{origBary[0], origBary[1], origBary[2]});
        }

        // Helper structure parameterizing a target boundary loop by cyclic arc length in [0, totalLength).
        struct BoundaryLoopParam
        {
            std::vector<size_t> loopVerts;
            std::vector<Halfedge> segInteriorHe;
            std::vector<uint8_t> segMatchesHeDir; // 1 if intHe.tail == loopVerts[i], 0 if intHe.tip == loopVerts[i]
            std::vector<double> cumArc;           // size m + 1
            std::vector<double> segLen;           // size m
            double totalLength = 0.0;
            double meanEdge = 1.0;

            void build(ManifoldSurfaceMesh& origOpenMesh,
                       VertexPositionGeometry& origOpenGeom,
                       const std::vector<size_t>& verts)
            {
                loopVerts = verts;
                const size_t m = loopVerts.size();
                segInteriorHe.assign(m, Halfedge());
                segMatchesHeDir.assign(m, 1);
                cumArc.assign(m + 1, 0.0);
                segLen.assign(m, 0.0);

                for (size_t i = 0; i < m; ++i)
                {
                    const size_t uIdx = loopVerts[i];
                    const size_t vIdx = loopVerts[(i + 1) % m];
                    Vertex u = origOpenMesh.vertex(uIdx);
                    Vertex v = origOpenMesh.vertex(vIdx);

                    Halfedge intHe;
                    for (Halfedge he : u.outgoingHalfedges())
                    {
                        if (he.tipVertex() == v)
                        {
                            intHe = he.isInterior() ? he : he.twin();
                            break;
                        }
                    }
                    segInteriorHe[i] = intHe;
                    segMatchesHeDir[i] = (intHe != Halfedge() && intHe.tailVertex() == u) ? 1 : 0;

                    const Vector3 p0 = origOpenGeom.vertexPositions[u];
                    const Vector3 p1 = origOpenGeom.vertexPositions[v];
                    segLen[i] = (p1 - p0).norm();
                    cumArc[i + 1] = cumArc[i] + segLen[i];
                }
                totalLength = cumArc[m];
                meanEdge = (m > 0 && totalLength > 1e-12) ? (totalLength / static_cast<double>(m)) : 1.0;
            }

            double wrapArc(double u) const
            {
                if (totalLength <= 1e-15) return 0.0;
                u = std::fmod(u, totalLength);
                if (u < 0.0) u += totalLength;
                return u;
            }

            double wrapSigned(double du) const
            {
                if (totalLength <= 1e-15) return 0.0;
                du = std::fmod(du + 0.5 * totalLength, totalLength);
                if (du < 0.0) du += totalLength;
                return du - 0.5 * totalLength;
            }

            // Project 3D point p onto this boundary loop, returning (arcLength in [0, L), Euclidean dist).
            std::pair<double, double> project(const Vector3& p,
                                              ManifoldSurfaceMesh& origOpenMesh,
                                              VertexPositionGeometry& origOpenGeom) const
            {
                const size_t m = loopVerts.size();
                double bestD2 = std::numeric_limits<double>::infinity();
                double bestU = 0.0;
                for (size_t i = 0; i < m; ++i)
                {
                    if (segInteriorHe[i] == Halfedge() || !segInteriorHe[i].isInterior()) continue;
                    const Vector3 p0 = origOpenGeom.vertexPositions[origOpenMesh.vertex(loopVerts[i])];
                    const Vector3 p1 = origOpenGeom.vertexPositions[origOpenMesh.vertex(loopVerts[(i + 1) % m])];
                    const Vector3 seg = p1 - p0;
                    const double len2 = seg.norm2();
                    const double t = (len2 > 1e-20) ? std::clamp(dot(p - p0, seg) / len2, 0.0, 1.0) : 0.0;
                    const Vector3 proj = p0 + t * seg;
                    const double d2 = (p - proj).norm2();
                    if (d2 < bestD2)
                    {
                        bestD2 = d2;
                        bestU = cumArc[i] + t * segLen[i];
                    }
                }
                return {wrapArc(bestU), std::isfinite(bestD2) ? std::sqrt(bestD2) : 0.0};
            }

            // Construct a SurfacePoint on the incident interior boundary face at arc-length u in [0, L),
            // optionally nudged inward toward the opposite interior vertex by inwardFrac in [0, 0.35].
            SurfacePoint surfacePointAt(double u, double inwardFrac = 0.0) const
            {
                const size_t m = loopVerts.size();
                if (m == 0 || totalLength <= 1e-15) return SurfacePoint();
                u = wrapArc(u);
                auto it = std::upper_bound(cumArc.begin(), cumArc.end() - 1, u);
                size_t segIdx = (it == cumArc.begin()) ? 0 : static_cast<size_t>((it - cumArc.begin()) - 1);
                if (segIdx >= m) segIdx = m - 1;

                // Ensure we have a valid interior halfedge
                if (segInteriorHe[segIdx] == Halfedge() || !segInteriorHe[segIdx].isInterior())
                {
                    for (size_t k = 0; k < m; ++k)
                    {
                        if (segInteriorHe[k] != Halfedge() && segInteriorHe[k].isInterior())
                        {
                            segIdx = k;
                            break;
                        }
                    }
                }
                Halfedge intHe = segInteriorHe[segIdx];
                if (intHe == Halfedge() || !intHe.isInterior()) return SurfacePoint();

                const double len = segLen[segIdx];
                double tLoop = (len > 1e-15) ? std::clamp((u - cumArc[segIdx]) / len, 0.0, 1.0) : 0.0;
                // Convert tLoop (along loopVerts[segIdx] -> loopVerts[segIdx+1]) to tHe (along intHe.tail -> intHe.tip)
                const double tHe = segMatchesHeDir[segIdx] ? tLoop : (1.0 - tLoop);
                const double wOpp = std::clamp(inwardFrac, 0.0, 0.35);
                const double wEdge = 1.0 - wOpp;

                Face f = intHe.face();
                Halfedge h0 = f.halfedge();
                Halfedge h1 = h0.next();
                Halfedge h2 = h1.next();
                Vertex tailV = intHe.tailVertex();
                Vertex tipV = intHe.tipVertex();
                Vertex fVerts[3] = {h0.tailVertex(), h1.tailVertex(), h2.tailVertex()};
                double b[3] = {0.0, 0.0, 0.0};
                for (int c = 0; c < 3; ++c)
                {
                    if (fVerts[c] == tailV) b[c] = wEdge * (1.0 - tHe);
                    else if (fVerts[c] == tipV) b[c] = wEdge * tHe;
                    else b[c] = wOpp;
                }
                return SurfacePoint(f, Vector3{b[0], b[1], b[2]});
            }
        };

        // 1D Pool Adjacent Violators Algorithm (isotonic regression) with strict minimum step dSep:
        // Finds y[0..n-1] minimizing sum_i (y[i] - z[i])^2 subject to y[i+1] - y[i] >= dSep and lo <= y[i] <= hi.
        std::vector<double> solveMonotoneSeparated1D(const std::vector<double>& z,
                                                     double lo,
                                                     double hi,
                                                     double dSep)
        {
            const size_t n = z.size();
            if (n == 0) return {};
            const double span = std::max(0.0, hi - lo);
            const double effSep = (n > 1) ? std::min(dSep, span / static_cast<double>(n - 1)) : 0.0;

            // Shift variable w[i] = y[i] - i * effSep so constraint becomes standard non-decreasing
            // w[0] <= w[1] <= ... <= w[n-1] in [lo, hi - (n-1)*effSep].
            const double wLo = lo;
            const double wHi = std::max(lo, hi - static_cast<double>(n - 1) * effSep);

            struct Block
            {
                size_t start;
                size_t end; // inclusive
                double sum;
                double mean;
            };
            std::vector<Block> blocks;
            blocks.reserve(n);
            for (size_t i = 0; i < n; ++i)
            {
                const double val = z[i] - static_cast<double>(i) * effSep;
                blocks.push_back(Block{i, i, val, val});
                while (blocks.size() >= 2 && blocks[blocks.size() - 2].mean > blocks.back().mean)
                {
                    Block b2 = blocks.back();
                    blocks.pop_back();
                    Block& b1 = blocks.back();
                    b1.end = b2.end;
                    b1.sum += b2.sum;
                    b1.mean = b1.sum / static_cast<double>(b1.end - b1.start + 1);
                }
            }

            std::vector<double> y(n);
            for (const Block& blk : blocks)
            {
                const double wVal = std::clamp(blk.mean, wLo, wHi);
                for (size_t i = blk.start; i <= blk.end; ++i)
                {
                    y[i] = wVal + static_cast<double>(i) * effSep;
                }
            }
            return y;
        }

        // Transfer an original edge point sp (whose two endpoints lie in [0, origNV)) directly onto
        // an incident interior face of origOpenMeshDst without throwing interior points onto the boundary.
        SurfacePoint transferOriginalEdgePoint(
            ManifoldSurfaceMesh& origMesh,
            const SurfacePoint& spCapped)
        {
            const size_t uIdx = spCapped.edge.firstVertex().getIndex();
            const size_t vIdx = spCapped.edge.secondVertex().getIndex();
            Vertex u = origMesh.vertex(uIdx);
            Vertex v = origMesh.vertex(vIdx);
            Halfedge intHe;
            for (Halfedge he : u.outgoingHalfedges())
            {
                if (he.tipVertex() == v)
                {
                    intHe = he.isInterior() ? he : he.twin();
                    break;
                }
            }
            if (intHe == Halfedge() || !intHe.isInterior()) return SurfacePoint();

            const double tHe = (intHe.tailVertex() == u) ? spCapped.tEdge : (1.0 - spCapped.tEdge);
            Face f = intHe.face();
            Halfedge h0 = f.halfedge();
            Vertex fVerts[3] = {h0.tailVertex(), h0.next().tailVertex(), h0.next().next().tailVertex()};
            Vertex tailV = intHe.tailVertex();
            Vertex tipV = intHe.tipVertex();
            double b[3] = {0.0, 0.0, 0.0};
            for (int c = 0; c < 3; ++c)
            {
                if (fVerts[c] == tailV) b[c] = 1.0 - tHe;
                else if (fVerts[c] == tipV) b[c] = tHe;
            }
            return SurfacePoint(f, Vector3{b[0], b[1], b[2]});
        }

        // Compute normalized HKS descriptor matrix (nV x nScales) on a closed capped mesh for loop matching.
        Eigen::MatrixXd computeLoopMatchingHKS(ManifoldSurfaceMesh& mesh,
                                               IntrinsicGeometryInterface& geom,
                                               int kMax = 24,
                                               int nScales = 12)
        {
            Eigen::VectorXd evals, massDiag;
            Eigen::MatrixXd evecs;
            double area = 1.0;
            const int kEff = std::max(4, std::min(kMax, static_cast<int>(mesh.nVertices()) - 2));
            computeCotanLaplaceEigenbasis(mesh, geom, kEff, evals, evecs, massDiag, area);

            const double lMin = std::max(1e-6, evals(1));
            const double lMax = std::max(lMin * 2.0, evals(kEff));
            const double tMin = 4.0 * std::log(10.0) / lMax;
            const double tMax = 4.0 * std::log(10.0) / lMin;
            const double logTMin = std::log(tMin);
            const double logTMax = std::log(tMax);

            const Eigen::MatrixXd phiSq = evecs.rightCols(kEff).array().square().matrix();
            const Eigen::VectorXd lam = evals.tail(kEff);

            Eigen::MatrixXd hks(static_cast<Eigen::Index>(mesh.nVertices()), nScales);
            for (int s = 0; s < nScales; ++s)
            {
                const double frac = (nScales > 1) ? (static_cast<double>(s) / static_cast<double>(nScales - 1)) : 0.5;
                const double t = std::exp(logTMin + frac * (logTMax - logTMin));
                Eigen::VectorXd w = (-t * lam).array().exp().matrix();
                const double tr = std::max(1e-30, w.sum());
                Eigen::VectorXd col = (phiSq * w) / tr;
                const double nrm = std::sqrt(std::max(1e-20, col.dot(massDiag.cwiseProduct(col))));
                hks.col(s) = col / nrm;
            }
            return hks;
        }
    } // namespace

    CappedMeshData capOpenSurfaceMesh(ManifoldSurfaceMesh& openMesh,
                                      VertexPositionGeometry& openGeom,
                                      int laplacianSmoothIters)
    {
        if (openMesh.nConnectedComponents() != 1)
        {
            throw std::runtime_error("capOpenSurfaceMesh: mesh must have a single connected component");
        }
        if (!openMesh.isTriangular())
        {
            throw std::runtime_error("capOpenSurfaceMesh: mesh must be triangular");
        }

        openGeom.requireVertexPositions();
        auto vInd = openMesh.getVertexIndices();
        auto fInd = openMesh.getFaceIndices();

        CappedMeshData out;
        out.origNV = openMesh.nVertices();
        out.origNF = openMesh.nFaces();
        out.numBoundaryLoops = openMesh.nBoundaryLoops();
        out.wasOpen = (out.numBoundaryLoops > 0);

        std::vector<Vector3> verts(out.origNV);
        for (Vertex v : openMesh.vertices())
        {
            verts[vInd[v]] = openGeom.vertexPositions[v];
        }

        std::vector<std::vector<size_t>> faces(out.origNF);
        for (Face f : openMesh.faces())
        {
            Halfedge h0 = f.halfedge();
            faces[fInd[f]] = {
                vInd[h0.tailVertex()],
                vInd[h0.next().tailVertex()],
                vInd[h0.next().next().tailVertex()]
            };
        }

        out.vertexToCapLoop.assign(out.origNV, -1);
        out.faceToCapLoop.assign(out.origNF, -1);

        if (out.numBoundaryLoops > 0)
        {
            out.boundaryLoopVertices.reserve(out.numBoundaryLoops);
            out.capCenterVertices.reserve(out.numBoundaryLoops);

            int loopIdx = 0;
            for (BoundaryLoop bl : openMesh.boundaryLoops())
            {
                std::vector<size_t> origRing;
                for (Halfedge he : bl.adjacentHalfedges())
                {
                    origRing.push_back(vInd[he.tailVertex()]);
                }
                if (origRing.size() < 3)
                {
                    throw std::runtime_error("capOpenSurfaceMesh: degenerate boundary loop with < 3 vertices");
                }
                out.boundaryLoopVertices.push_back(origRing);

                // Compute boundary loop centroid
                Vector3 centroid{0.0, 0.0, 0.0};
                for (size_t idx : origRing) centroid += verts[idx];
                centroid /= static_cast<double>(origRing.size());

                const size_t capVertBegin = verts.size();
                const size_t capFaceBegin = faces.size();

                std::vector<size_t> curRing = origRing;

                // Insert smooth shrinking concentric rings until inner ring has <= 10 vertices
                // (avoids high-aspect-ratio fan slivers on large boundary loops)
                while (curRing.size() > 10)
                {
                    const size_t M = curRing.size();
                    const size_t N = std::max<size_t>(6, (M + 1) / 2);
                    std::vector<size_t> nextRing(N);

                    for (size_t j = 0; j < N; ++j)
                    {
                        const double fPos = (static_cast<double>(j) * static_cast<double>(M)) / static_cast<double>(N);
                        const size_t i0 = static_cast<size_t>(std::floor(fPos)) % M;
                        const size_t i1 = (i0 + 1) % M;
                        const double frac = fPos - std::floor(fPos);
                        const Vector3 pInterp = (1.0 - frac) * verts[curRing[i0]] + frac * verts[curRing[i1]];
                        const Vector3 pNew = 0.55 * pInterp + 0.45 * centroid;
                        nextRing[j] = verts.size();
                        verts.push_back(pNew);
                        out.vertexToCapLoop.push_back(loopIdx);
                    }

                    // Monotone zipping strip from curRing (M) -> nextRing (N) with outward orientation
                    for (size_t i = 0; i < M; ++i)
                    {
                        const size_t in = (i + 1) % M;
                        const size_t j0 = (i * N) / M;
                        const size_t j1 = ((i + 1) * N) / M;
                        faces.push_back({curRing[i], curRing[in], nextRing[j0 % N]});
                        out.faceToCapLoop.push_back(loopIdx);
                        if (j1 > j0)
                        {
                            faces.push_back({curRing[in], nextRing[j1 % N], nextRing[j0 % N]});
                            out.faceToCapLoop.push_back(loopIdx);
                        }
                    }

                    curRing = std::move(nextRing);
                }

                // For medium loops (7..10 vertices) with no intermediate ring yet, add 1 smooth inner ring
                if (curRing.size() >= 7 && verts.size() == capVertBegin)
                {
                    const size_t M = curRing.size();
                    std::vector<size_t> nextRing(M);
                    for (size_t i = 0; i < M; ++i)
                    {
                        nextRing[i] = verts.size();
                        verts.push_back(0.55 * verts[curRing[i]] + 0.45 * centroid);
                        out.vertexToCapLoop.push_back(loopIdx);
                    }
                    for (size_t i = 0; i < M; ++i)
                    {
                        const size_t in = (i + 1) % M;
                        faces.push_back({curRing[i], curRing[in], nextRing[i]});
                        out.faceToCapLoop.push_back(loopIdx);
                        faces.push_back({curRing[in], nextRing[in], nextRing[i]});
                        out.faceToCapLoop.push_back(loopIdx);
                    }
                    curRing = std::move(nextRing);
                }

                // Final center vertex & triangle fan
                const size_t vCenter = verts.size();
                verts.push_back(centroid);
                out.vertexToCapLoop.push_back(loopIdx);
                out.capCenterVertices.push_back(vCenter);

                const size_t M = curRing.size();
                for (size_t i = 0; i < M; ++i)
                {
                    const size_t in = (i + 1) % M;
                    faces.push_back({curRing[i], curRing[in], vCenter});
                    out.faceToCapLoop.push_back(loopIdx);
                }

                // Harmonic / uniform Laplacian smoothing of inserted cap vertices (boundary fixed!)
                if (laplacianSmoothIters > 0 && verts.size() > capVertBegin)
                {
                    const size_t nCapV = verts.size() - capVertBegin;
                    std::vector<std::vector<size_t>> adj(nCapV);
                    for (size_t fIdx = capFaceBegin; fIdx < faces.size(); ++fIdx)
                    {
                        const auto& tri = faces[fIdx];
                        for (int e = 0; e < 3; ++e)
                        {
                            const size_t u = tri[e];
                            const size_t v = tri[(e + 1) % 3];
                            if (u >= capVertBegin) adj[u - capVertBegin].push_back(v);
                            if (v >= capVertBegin) adj[v - capVertBegin].push_back(u);
                        }
                    }
                    for (auto& nbrs : adj)
                    {
                        std::sort(nbrs.begin(), nbrs.end());
                        nbrs.erase(std::unique(nbrs.begin(), nbrs.end()), nbrs.end());
                    }

                    std::vector<Vector3> nextPos(nCapV);
                    for (int it = 0; it < laplacianSmoothIters; ++it)
                    {
                        for (size_t k = 0; k < nCapV; ++k)
                        {
                            if (adj[k].empty())
                            {
                                nextPos[k] = verts[capVertBegin + k];
                                continue;
                            }
                            Vector3 sum{0.0, 0.0, 0.0};
                            for (size_t nb : adj[k]) sum += verts[nb];
                            nextPos[k] = sum / static_cast<double>(adj[k].size());
                        }
                        for (size_t k = 0; k < nCapV; ++k)
                        {
                            verts[capVertBegin + k] = nextPos[k];
                        }
                    }
                }

                ++loopIdx;
            }
        }

        std::tie(out.mesh, out.geom) = makeManifoldSurfaceMeshAndGeometry(faces, verts);
        if (out.mesh->nBoundaryLoops() != 0)
        {
            throw std::runtime_error("capOpenSurfaceMesh: capped mesh still has " +
                                     std::to_string(out.mesh->nBoundaryLoops()) + " boundary loops");
        }
        if (out.mesh->nConnectedComponents() != 1)
        {
            throw std::runtime_error("capOpenSurfaceMesh: capped mesh is not connected");
        }
        return out;
    }

    std::vector<size_t> matchBoundaryLoops(
        const CappedMeshData& capA,
        const CappedMeshData& capB,
        const std::vector<Landmark>& userLandmarks,
        bool useExtrinsicProximity,
        int /*numThreads*/)
    {
        if (capA.numBoundaryLoops != capB.numBoundaryLoops)
        {
            throw std::runtime_error("matchBoundaryLoops: boundary loop count mismatch (A has " +
                                     std::to_string(capA.numBoundaryLoops) + ", B has " +
                                     std::to_string(capB.numBoundaryLoops) + ")");
        }
        const size_t b = capA.numBoundaryLoops;
        if (b == 0) return {};
        if (b == 1) return {0};

        capA.geom->requireFaceAreas();
        capB.geom->requireFaceAreas();
        const double areaA = std::max(1e-15, capA.geom->faceAreas.raw().sum());
        const double areaB = std::max(1e-15, capB.geom->faceAreas.raw().sum());
        const double invScaleA = 1.0 / std::sqrt(areaA);
        const double invScaleB = 1.0 / std::sqrt(areaB);

        // 1. Scale-normalized loop perimeters and centroids
        std::vector<double> perimA(b, 0.0), perimB(b, 0.0);
        std::vector<Vector3> centA(b, {0, 0, 0}), centB(b, {0, 0, 0});

        auto computeLoopGeom = [](const CappedMeshData& cap, double invScale,
                                  std::vector<double>& perims, std::vector<Vector3>& cents) {
            for (size_t r = 0; r < cap.numBoundaryLoops; ++r)
            {
                const auto& lv = cap.boundaryLoopVertices[r];
                double p = 0.0;
                Vector3 c{0, 0, 0};
                for (size_t i = 0; i < lv.size(); ++i)
                {
                    Vector3 p0 = cap.geom->vertexPositions[cap.mesh->vertex(lv[i])];
                    Vector3 p1 = cap.geom->vertexPositions[cap.mesh->vertex(lv[(i + 1) % lv.size()])];
                    p += (p1 - p0).norm();
                    c += p0;
                }
                perims[r] = p * invScale;
                cents[r] = c / static_cast<double>(lv.size());
            }
        };
        computeLoopGeom(capA, invScaleA, perimA, centA);
        computeLoopGeom(capB, invScaleB, perimB, centB);

        // 2. Intrinsic spectral HKS signature per loop
        Eigen::MatrixXd hksA = computeLoopMatchingHKS(*capA.mesh, *capA.geom);
        Eigen::MatrixXd hksB = computeLoopMatchingHKS(*capB.mesh, *capB.geom);
        const Eigen::Index nHks = hksA.cols();
        Eigen::MatrixXd loopHksA = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(b), nHks);
        Eigen::MatrixXd loopHksB = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(b), nHks);
        for (size_t r = 0; r < b; ++r)
        {
            for (size_t v : capA.boundaryLoopVertices[r]) loopHksA.row(static_cast<Eigen::Index>(r)) += hksA.row(static_cast<Eigen::Index>(v));
            loopHksA.row(static_cast<Eigen::Index>(r)) /= static_cast<double>(capA.boundaryLoopVertices[r].size());
            for (size_t v : capB.boundaryLoopVertices[r]) loopHksB.row(static_cast<Eigen::Index>(r)) += hksB.row(static_cast<Eigen::Index>(v));
            loopHksB.row(static_cast<Eigen::Index>(r)) /= static_cast<double>(capB.boundaryLoopVertices[r].size());
        }

        // 3. Optional landmark geodesic distances to each loop
        Eigen::MatrixXd lmDistA, lmDistB;
        if (!userLandmarks.empty())
        {
            const size_t nLm = userLandmarks.size();
            lmDistA = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(b), static_cast<Eigen::Index>(nLm));
            lmDistB = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(b), static_cast<Eigen::Index>(nLm));
            HeatMethodDistanceSolver heatA(*capA.geom);
            HeatMethodDistanceSolver heatB(*capB.geom);
            for (size_t l = 0; l < nLm; ++l)
            {
                if (userLandmarks[l].pt_A.empty() || userLandmarks[l].pt_B.empty()) continue;
                std::vector<SurfacePoint> ptsA, ptsB;
                for (const auto& sp : userLandmarks[l].pt_A)
                {
                    if (sp.type == SurfacePointType::Vertex)
                        ptsA.emplace_back(capA.mesh->vertex(sp.vertex.getIndex()));
                }
                for (const auto& sp : userLandmarks[l].pt_B)
                {
                    if (sp.type == SurfacePointType::Vertex)
                        ptsB.emplace_back(capB.mesh->vertex(sp.vertex.getIndex()));
                }
                if (ptsA.empty() || ptsB.empty()) continue;
                VertexData<double> dA = heatA.computeDistance(ptsA);
                VertexData<double> dB = heatB.computeDistance(ptsB);
                for (size_t r = 0; r < b; ++r)
                {
                    double meanDA = 0.0, meanDB = 0.0;
                    for (size_t v : capA.boundaryLoopVertices[r]) meanDA += dA[capA.mesh->vertex(v)];
                    for (size_t v : capB.boundaryLoopVertices[r]) meanDB += dB[capB.mesh->vertex(v)];
                    lmDistA(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(l)) =
                        (meanDA / static_cast<double>(capA.boundaryLoopVertices[r].size())) * invScaleA;
                    lmDistB(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(l)) =
                        (meanDB / static_cast<double>(capB.boundaryLoopVertices[r].size())) * invScaleB;
                }
            }
        }

        // Assemble b x b matching cost matrix
        Eigen::MatrixXd cost = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(b), static_cast<Eigen::Index>(b));
        for (size_t r = 0; r < b; ++r)
        {
            for (size_t s = 0; s < b; ++s)
            {
                double c = 0.0;
                const double pDen = std::max({perimA[r], perimB[s], 1e-6});
                c += 2.0 * std::abs(perimA[r] - perimB[s]) / pDen;
                c += (loopHksA.row(static_cast<Eigen::Index>(r)) - loopHksB.row(static_cast<Eigen::Index>(s))).norm();
                if (lmDistA.cols() > 0)
                {
                    c += 10.0 * (lmDistA.row(static_cast<Eigen::Index>(r)) -
                                 lmDistB.row(static_cast<Eigen::Index>(s))).lpNorm<1>() /
                         static_cast<double>(lmDistA.cols());
                }
                if (useExtrinsicProximity)
                {
                    c += 5.0 * (centA[r] - centB[s]).norm() * 0.5 * (invScaleA + invScaleB);
                }
                cost(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(s)) = c;
            }
        }

        std::vector<size_t> bestPerm(b);
        std::iota(bestPerm.begin(), bestPerm.end(), 0);
        if (b <= 8)
        {
            std::vector<size_t> perm = bestPerm;
            double bestCost = std::numeric_limits<double>::infinity();
            do
            {
                double total = 0.0;
                for (size_t r = 0; r < b; ++r)
                {
                    total += cost(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(perm[r]));
                }
                if (total < bestCost)
                {
                    bestCost = total;
                    bestPerm = perm;
                }
            } while (std::next_permutation(perm.begin(), perm.end()));
        }
        else
        {
            std::vector<char> usedB(b, 0);
            for (size_t r = 0; r < b; ++r)
            {
                size_t bestS = 0;
                double bestC = std::numeric_limits<double>::infinity();
                for (size_t s = 0; s < b; ++s)
                {
                    if (!usedB[s] && cost(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(s)) < bestC)
                    {
                        bestC = cost(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(s));
                        bestS = s;
                    }
                }
                bestPerm[r] = bestS;
                usedB[bestS] = 1;
            }
        }

        return bestPerm;
    }

    std::vector<Landmark> buildBoundaryCurveLandmarks(
        const CappedMeshData& capA,
        const CappedMeshData& capB,
        const std::vector<size_t>& loopMatchAtoB,
        bool includeCapCenterLandmarks,
        double weight)
    {
        std::vector<Landmark> lms;
        if (loopMatchAtoB.size() != capA.numBoundaryLoops || capA.numBoundaryLoops != capB.numBoundaryLoops)
        {
            throw std::runtime_error("buildBoundaryCurveLandmarks: mismatched boundary loop counts");
        }

        for (size_t r = 0; r < capA.numBoundaryLoops; ++r)
        {
            const size_t s = loopMatchAtoB[r];

            Landmark curveLm;
            curveLm.weight = weight;
            curveLm.pt_A.reserve(capA.boundaryLoopVertices[r].size());
            curveLm.pt_B.reserve(capB.boundaryLoopVertices[s].size());
            for (size_t vIdx : capA.boundaryLoopVertices[r])
            {
                curveLm.pt_A.emplace_back(capA.mesh->vertex(vIdx));
            }
            for (size_t vIdx : capB.boundaryLoopVertices[s])
            {
                curveLm.pt_B.emplace_back(capB.mesh->vertex(vIdx));
            }
            lms.push_back(std::move(curveLm));

            if (includeCapCenterLandmarks &&
                r < capA.capCenterVertices.size() &&
                s < capB.capCenterVertices.size())
            {
                Landmark centerLm;
                centerLm.weight = weight;
                centerLm.pt_A.emplace_back(capA.mesh->vertex(capA.capCenterVertices[r]));
                centerLm.pt_B.emplace_back(capB.mesh->vertex(capB.capCenterVertices[s]));
                lms.push_back(std::move(centerLm));
            }
        }

        return lms;
    }

    VertexData<SurfacePoint> uncapCorrespondence(
        ManifoldSurfaceMesh& origOpenMeshSrc,
        ManifoldSurfaceMesh& origOpenMeshDst,
        VertexPositionGeometry& origOpenGeomDst,
        const CappedMeshData& capSrc,
        const CappedMeshData& capDst,
        const VertexData<SurfacePoint>& cappedMapSrcToDst,
        UncapStats* outStats)
    {
        origOpenGeomDst.requireVertexPositions();
        capDst.geom->requireVertexPositions();
        auto capDstVInd = capDst.mesh->getVertexIndices();

        // Build arc-length parameterizations for all boundary loops of origOpenMeshDst
        std::vector<BoundaryLoopParam> dstLoops(capDst.boundaryLoopVertices.size());
        for (size_t s = 0; s < capDst.boundaryLoopVertices.size(); ++s)
        {
            dstLoops[s].build(origOpenMeshDst, origOpenGeomDst, capDst.boundaryLoopVertices[s]);
        }

        auto projectOntoBestDstLoop = [&](const Vector3& p, int preferredLoop,
                                          int& outLoopIdx, double& outU, double& outDist) -> bool {
            outLoopIdx = -1;
            outU = 0.0;
            outDist = std::numeric_limits<double>::infinity();
            if (preferredLoop >= 0 && static_cast<size_t>(preferredLoop) < dstLoops.size())
            {
                auto [u, d] = dstLoops[static_cast<size_t>(preferredLoop)].project(p, origOpenMeshDst, origOpenGeomDst);
                outLoopIdx = preferredLoop;
                outU = u;
                outDist = d;
                return dstLoops[static_cast<size_t>(preferredLoop)].totalLength > 1e-15;
            }
            for (size_t s = 0; s < dstLoops.size(); ++s)
            {
                if (dstLoops[s].totalLength <= 1e-15) continue;
                auto [u, d] = dstLoops[s].project(p, origOpenMeshDst, origOpenGeomDst);
                if (d < outDist)
                {
                    outDist = d;
                    outU = u;
                    outLoopIdx = static_cast<int>(s);
                }
            }
            return outLoopIdx >= 0;
        };

        VertexData<SurfacePoint> outMap(origOpenMeshSrc);
        UncapStats st;
        st.totalOrigVertices = capSrc.origNV;
        double clampDistSum = 0.0;

        std::vector<uint8_t> wasClamped(capSrc.origNV, 0);
        std::vector<int> clampedTargetLoop(capSrc.origNV, -1);
        std::vector<double> clampedTargetArc(capSrc.origNV, 0.0);

        for (size_t iV = 0; iV < capSrc.origNV; ++iV)
        {
            Vertex vOrig = origOpenMeshSrc.vertex(iV);
            Vertex vCap = capSrc.mesh->vertex(iV);
            SurfacePoint sp = cappedMapSrcToDst[vCap];

            if (sp == SurfacePoint())
            {
                st.missing++;
                continue;
            }

            if (sp.type == SurfacePointType::Face && sp.face.getIndex() < capDst.origNF)
            {
                outMap[vOrig] = transferOriginalFacePoint(origOpenMeshDst, sp, capDstVInd);
                st.mappedDirectly++;
            }
            else if (sp.type == SurfacePointType::Vertex && sp.vertex.getIndex() < capDst.origNV)
            {
                outMap[vOrig] = SurfacePoint(origOpenMeshDst.vertex(sp.vertex.getIndex()));
                st.mappedDirectly++;
            }
            else if (sp.type == SurfacePointType::Edge &&
                     sp.edge.firstVertex().getIndex() < capDst.origNV &&
                     sp.edge.secondVertex().getIndex() < capDst.origNV)
            {
                SurfacePoint edgeSP = transferOriginalEdgePoint(origOpenMeshDst, sp);
                if (edgeSP != SurfacePoint())
                {
                    outMap[vOrig] = edgeSP;
                    st.mappedDirectly++;
                }
                else
                {
                    const Vector3 p3 = sp.interpolate(capDst.geom->vertexPositions);
                    int loopIdx = -1;
                    double u = 0.0, d = 0.0;
                    if (projectOntoBestDstLoop(p3, -1, loopIdx, u, d))
                    {
                        const double inward = vOrig.isBoundary() ? 0.0 : 0.22;
                        outMap[vOrig] = dstLoops[static_cast<size_t>(loopIdx)].surfacePointAt(u, inward);
                        st.mappedDirectly++;
                    }
                    else
                    {
                        st.missing++;
                    }
                }
            }
            else
            {
                // Mapped point drifted slightly into a virtual cap face/vertex/edge:
                // clamp boundary vertices onto the target boundary loop and interior vertices
                // slightly inward into the incident target boundary face so boundary triangles
                // never collapse to zero area.
                int targetLoop = -1;
                if (sp.type == SurfacePointType::Face && sp.face.getIndex() < capDst.faceToCapLoop.size())
                {
                    targetLoop = capDst.faceToCapLoop[sp.face.getIndex()];
                }
                else if (sp.type == SurfacePointType::Vertex && sp.vertex.getIndex() < capDst.vertexToCapLoop.size())
                {
                    targetLoop = capDst.vertexToCapLoop[sp.vertex.getIndex()];
                }
                const Vector3 p3 = sp.interpolate(capDst.geom->vertexPositions);
                int chosenLoop = -1;
                double u = 0.0, clampDist = 0.0;
                if (projectOntoBestDstLoop(p3, targetLoop, chosenLoop, u, clampDist))
                {
                    const double inward = vOrig.isBoundary() ? 0.0 : 0.22;
                    outMap[vOrig] = dstLoops[static_cast<size_t>(chosenLoop)].surfacePointAt(u, inward);
                    wasClamped[iV] = 1;
                    clampedTargetLoop[iV] = chosenLoop;
                    clampedTargetArc[iV] = u;
                    st.clampedFromCap++;
                    clampDistSum += clampDist;
                    st.maxClampDist = std::max(st.maxClampDist, clampDist);
                }
                else
                {
                    st.missing++;
                }
            }
        }

        // Pass 2: Monotone arc-length-ordered boundary projection for every source boundary loop.
        // Prevents adjacent boundary vertices that drifted into the cap from collapsing onto the
        // same boundary corner (which previously collapsed boundary triangles and spiked symDir).
        for (size_t r = 0; r < capSrc.boundaryLoopVertices.size(); ++r)
        {
            const auto& srcLoop = capSrc.boundaryLoopVertices[r];
            const size_t M = srcLoop.size();
            if (M < 3 || dstLoops.empty()) continue;

            // Count clamped vertices on this loop and determine matched target loop s
            size_t nClampedOnLoop = 0;
            std::vector<size_t> loopVotes(dstLoops.size(), 0);
            for (size_t k = 0; k < M; ++k)
            {
                const size_t vi = srcLoop[k];
                if (wasClamped[vi])
                {
                    ++nClampedOnLoop;
                    if (clampedTargetLoop[vi] >= 0 && static_cast<size_t>(clampedTargetLoop[vi]) < dstLoops.size())
                    {
                        loopVotes[static_cast<size_t>(clampedTargetLoop[vi])]++;
                    }
                }
            }
            if (nClampedOnLoop == 0) continue;

            size_t sBest = 0;
            size_t bestVotes = 0;
            for (size_t s = 0; s < dstLoops.size(); ++s)
            {
                if (loopVotes[s] > bestVotes)
                {
                    bestVotes = loopVotes[s];
                    sBest = s;
                }
            }
            const BoundaryLoopParam& dstParam = dstLoops[sBest];
            const double Ls = dstParam.totalLength;
            if (Ls <= 1e-15) continue;

            // Project every vertex k on source loop r to arc-length uRaw[k] in [0, Ls).
            // hasCoord[k] stays 0 for unmapped vertices: they have no arc coordinate and must not
            // take part in the orientation vote or in any run.
            std::vector<double> uRaw(M, 0.0);
            std::vector<uint8_t> isFixed(M, 0);
            std::vector<uint8_t> hasCoord(M, 0);
            for (size_t k = 0; k < M; ++k)
            {
                const size_t vi = srcLoop[k];
                Vertex vOrig = origOpenMeshSrc.vertex(vi);
                if (wasClamped[vi] && clampedTargetLoop[vi] == static_cast<int>(sBest))
                {
                    uRaw[k] = clampedTargetArc[vi];
                    hasCoord[k] = 1;
                }
                else if (outMap[vOrig] != SurfacePoint())
                {
                    const Vector3 p = outMap[vOrig].interpolate(origOpenGeomDst.vertexPositions);
                    uRaw[k] = dstParam.project(p, origOpenMeshDst, origOpenGeomDst).first;
                    hasCoord[k] = 1;
                }
                if (!wasClamped[vi] && outMap[vOrig] != SurfacePoint())
                {
                    isFixed[k] = 1;
                }
            }

            // Detect cyclic orientation along target loop s (+1 or -1) from the vertices flagged in `use`
            auto detectReverse = [&](const std::vector<uint8_t>& use) -> bool {
                double signedStepSum = 0.0;
                size_t first = M;
                size_t prev = M;
                for (size_t k = 0; k < M; ++k)
                {
                    if (!use[k]) continue;
                    if (prev == M)
                    {
                        first = k;
                    }
                    else
                    {
                        signedStepSum += dstParam.wrapSigned(uRaw[k] - uRaw[prev]);
                    }
                    prev = k;
                }
                if (prev != M)
                {
                    signedStepSum += dstParam.wrapSigned(uRaw[first] - uRaw[prev]);
                }
                return signedStepSum < 0.0;
            };

            const double dMin = std::min(0.22 * dstParam.meanEdge, 0.5 * Ls / static_cast<double>(M));
            const double zeroSpanTol = 1e-9 * Ls;

            // Validate the fixed anchors before any run is processed. The forward spans between
            // consecutive anchors always add up to a whole number of perimeters. Spans the run loop
            // below treats as a local reversal (same test as its guard) each take one of them; the
            // anchors are usable when at least one perimeter is left for the ordinary runs and no
            // run with free vertices has a zero span. Otherwise anchors are demoted one at a time:
            // a demoted anchor keeps its Pass 1 position and is ignored from here on (inPlay = 0).
            // Loops with usable anchors and no unmapped vertex are processed exactly as before.
            bool reverseDir = detectReverse(hasCoord);
            std::vector<double> uEff(M, 0.0);
            std::vector<uint8_t> inPlay;
            std::vector<size_t> anchors;
            for (int attempt = 0; attempt < 2; ++attempt)
            {
                for (size_t k = 0; k < M; ++k)
                {
                    uEff[k] = reverseDir ? dstParam.wrapArc(Ls - uRaw[k]) : dstParam.wrapArc(uRaw[k]);
                }

                inPlay = hasCoord;
                anchors.clear();
                for (size_t k = 0; k < M; ++k)
                {
                    if (isFixed[k]) anchors.push_back(k);
                }

                bool demotedAny = false;
                while (anchors.size() >= 2)
                {
                    const size_t n = anchors.size();
                    std::vector<uint8_t> isReversal(n, 0);
                    double spanSum = 0.0;
                    size_t nReversal = 0;
                    size_t victim = n;
                    for (size_t i = 0; i < n; ++i)
                    {
                        const size_t a = anchors[i];
                        const size_t b = anchors[(i + 1) % n];
                        size_t nFree = 0;
                        for (size_t k = (a + 1) % M; k != b; k = (k + 1) % M)
                        {
                            if (inPlay[k]) ++nFree;
                        }
                        const double span = dstParam.wrapArc(uEff[b] - uEff[a]);
                        spanSum += span;
                        if (span > 0.90 * Ls && nFree * 2 < M)
                        {
                            isReversal[i] = 1;
                            ++nReversal;
                        }
                        else if (victim == n && nFree > 0 && span <= zeroSpanTol)
                        {
                            // Free vertices between two anchors that share one arc coordinate
                            victim = (i + 1) % n;
                        }
                    }

                    if (victim == n)
                    {
                        // Whole turns left for the ordinary runs once the local reversals are set aside
                        const long long turns = std::llround(spanSum / Ls) - static_cast<long long>(nReversal);
                        if (turns >= 1) break;

                        // The reversal spans use up the whole perimeter, so the remaining runs would be
                        // squeezed into the small gaps between them: drop the end anchor of the first one
                        for (size_t i = 0; i < n; ++i)
                        {
                            if (isReversal[i])
                            {
                                victim = (i + 1) % n;
                                break;
                            }
                        }
                        if (victim == n) victim = n - 1;
                    }

                    inPlay[anchors[victim]] = 0;
                    anchors.erase(anchors.begin() + static_cast<std::vector<size_t>::difference_type>(victim));
                    demotedAny = true;
                }

                // A demoted anchor has already voted on the orientation; vote again without it and
                // redo the validation once if the direction flips
                if (!demotedAny || attempt == 1) break;
                const bool reverseAfter = detectReverse(inPlay);
                if (reverseAfter == reverseDir) break;
                reverseDir = reverseAfter;
            }

            std::vector<double> uNew = uEff;

            if (anchors.size() <= 1)
            {
                // No anchor pair to bound a run: unwrap monotonically once around the full perimeter,
                // [uEff[start], uEff[start] + Ls). With a single anchor the loop starts there, so the
                // anchor keeps its own coordinate and every other vertex gets the whole perimeter.
                const size_t start = anchors.empty() ? 0 : anchors[0];
                std::vector<size_t> order;
                order.reserve(M);
                for (size_t j = 0; j < M; ++j)
                {
                    const size_t k = (start + j) % M;
                    if (inPlay[k]) order.push_back(k);
                }
                const size_t nOrder = order.size();
                if (nOrder > 0)
                {
                    std::vector<double> z(nOrder, 0.0);
                    z[0] = uEff[order[0]];
                    for (size_t i = 1; i < nOrder; ++i)
                    {
                        double step = dstParam.wrapSigned(uEff[order[i]] - uEff[order[i - 1]]);
                        if (step < -0.25 * Ls) step += Ls;
                        z[i] = z[i - 1] + step;
                    }
                    auto y = solveMonotoneSeparated1D(z, z[0], z[0] + Ls - dMin, dMin);
                    for (size_t i = 0; i < nOrder; ++i) uNew[order[i]] = dstParam.wrapArc(y[i]);
                }
            }
            else
            {
                // Process every maximal contiguous run of clamped vertices bounded by fixed anchors a and b
                std::vector<size_t> run;
                run.reserve(M);
                for (size_t fi = 0; fi < anchors.size(); ++fi)
                {
                    const size_t a = anchors[fi];
                    const size_t b = anchors[(fi + 1) % anchors.size()];
                    run.clear();
                    for (size_t k = (a + 1) % M; k != b; k = (k + 1) % M)
                    {
                        if (inPlay[k]) run.push_back(k);
                    }
                    const size_t runLen = run.size();
                    if (runLen == 0) continue;

                    const double uA = uEff[a];
                    const double uB = uEff[b];
                    double forwardSpan = dstParam.wrapArc(uB - uA);

                    // Guard against slight local anchor reversal wrapping around the full perimeter
                    if (forwardSpan > 0.90 * Ls && runLen * 2 < M)
                    {
                        const double signedDiff = dstParam.wrapSigned(uB - uA);
                        const double mid = uA + 0.5 * signedDiff;
                        const double halfSpan = 0.5 * dMin * static_cast<double>(runLen + 1);
                        for (size_t j = 0; j < runLen; ++j)
                        {
                            const size_t k = run[j];
                            const double frac = static_cast<double>(j + 1) / static_cast<double>(runLen + 1);
                            uNew[k] = dstParam.wrapArc(mid - halfSpan + frac * (2.0 * halfSpan));
                        }
                        continue;
                    }

                    // Unwrap each free point inside [uA, uA + forwardSpan]
                    std::vector<double> z(runLen, 0.0);
                    for (size_t j = 0; j < runLen; ++j)
                    {
                        const size_t k = run[j];
                        const double rel = dstParam.wrapArc(uEff[k] - uA);
                        if (rel <= forwardSpan)
                        {
                            z[j] = uA + rel;
                        }
                        else
                        {
                            // Outside the forward arc: snap to whichever endpoint (uA or uA + forwardSpan) is closer
                            const double distToA = Ls - rel;
                            const double distToB = rel - forwardSpan;
                            z[j] = (distToA < distToB) ? uA : (uA + forwardSpan);
                        }
                    }

                    const double dSep = std::min(dMin, forwardSpan / static_cast<double>(runLen + 1));
                    const double lo = uA + dSep;
                    const double hi = uA + forwardSpan - dSep;
                    std::vector<double> y;
                    if (hi >= lo)
                    {
                        y = solveMonotoneSeparated1D(z, lo, hi, dSep);
                    }
                    else
                    {
                        y.resize(runLen);
                        for (size_t j = 0; j < runLen; ++j)
                        {
                            y[j] = uA + forwardSpan * (static_cast<double>(j + 1) / static_cast<double>(runLen + 1));
                        }
                    }
                    for (size_t j = 0; j < runLen; ++j)
                    {
                        const size_t k = run[j];
                        uNew[k] = dstParam.wrapArc(y[j]);
                    }
                }
            }

            // Write back strictly separated SurfacePoints for clamped boundary vertices
            for (size_t k = 0; k < M; ++k)
            {
                const size_t vi = srcLoop[k];
                if (!wasClamped[vi]) continue;
                const double uFinal = reverseDir ? dstParam.wrapArc(Ls - uNew[k]) : dstParam.wrapArc(uNew[k]);
                SurfacePoint spNew = dstParam.surfacePointAt(uFinal, 0.0);
                if (spNew != SurfacePoint())
                {
                    outMap[origOpenMeshSrc.vertex(vi)] = spNew;
                }
            }

            // Verify the separation of consecutive rewritten boundary vertices (recorded, not enforced)
            const double sepTol = 1e-3 * dMin;
            for (size_t k = 0; k < M; ++k)
            {
                const size_t kNext = (k + 1) % M;
                if (!wasClamped[srcLoop[k]] || !wasClamped[srcLoop[kNext]]) continue;
                if (std::abs(dstParam.wrapSigned(uNew[kNext] - uNew[k])) < sepTol)
                {
                    st.boundarySeparationViolations++;
                }
            }
        }

        // Pass 3: Guard against any remaining degenerate incident triangle at clamped interior vertices
        // (e.g., if two adjacent interior vertices drifted into the cap and projected to the same point).
        for (size_t iV = 0; iV < capSrc.origNV; ++iV)
        {
            if (!wasClamped[iV]) continue;
            Vertex vOrig = origOpenMeshSrc.vertex(iV);
            if (vOrig.isBoundary()) continue;
            const int sIdx = clampedTargetLoop[iV];
            if (sIdx < 0 || static_cast<size_t>(sIdx) >= dstLoops.size()) continue;

            // Check if any incident triangle of vOrig has collapsed mapped area
            bool hasDegenerateFace = false;
            const double minAreaSq = std::pow(1e-3 * dstLoops[static_cast<size_t>(sIdx)].meanEdge, 4);
            for (Face f : vOrig.adjacentFaces())
            {
                Halfedge h0 = f.halfedge();
                Vertex v0 = h0.tailVertex(), v1 = h0.next().tailVertex(), v2 = h0.next().next().tailVertex();
                if (outMap[v0] == SurfacePoint() || outMap[v1] == SurfacePoint() || outMap[v2] == SurfacePoint()) continue;
                Vector3 p0 = outMap[v0].interpolate(origOpenGeomDst.vertexPositions);
                Vector3 p1 = outMap[v1].interpolate(origOpenGeomDst.vertexPositions);
                Vector3 p2 = outMap[v2].interpolate(origOpenGeomDst.vertexPositions);
                if (0.25 * cross(p1 - p0, p2 - p0).norm2() < minAreaSq)
                {
                    hasDegenerateFace = true;
                    break;
                }
            }
            if (!hasDegenerateFace) continue;

            // Nudge toward non-clamped 1-ring neighbor centroid along the nearest target original face
            Vector3 nbrMean{0.0, 0.0, 0.0};
            size_t nbrCnt = 0;
            for (Vertex nb : vOrig.adjacentVertices())
            {
                if (!wasClamped[nb.getIndex()] && outMap[nb] != SurfacePoint())
                {
                    nbrMean += outMap[nb].interpolate(origOpenGeomDst.vertexPositions);
                    ++nbrCnt;
                }
            }
            if (nbrCnt > 0)
            {
                nbrMean /= static_cast<double>(nbrCnt);
                // Search faces incident to the target boundary face's vertices for closest interior projection
                SurfacePoint curSP = outMap[vOrig];
                if (curSP.type == SurfacePointType::Face)
                {
                    Face bestF = curSP.face;
                    Vector3 bestProj = nbrMean;
                    double bestD2 = std::numeric_limits<double>::infinity();
                    for (Vertex tv : curSP.face.adjacentVertices())
                    {
                        for (Face tf : tv.adjacentFaces())
                        {
                            Halfedge th = tf.halfedge();
                            Vector3 a = origOpenGeomDst.vertexPositions[th.tailVertex()];
                            Vector3 b = origOpenGeomDst.vertexPositions[th.next().tailVertex()];
                            Vector3 c = origOpenGeomDst.vertexPositions[th.next().next().tailVertex()];
                            Vector3 proj = point2triangle_projection(nbrMean, a, b, c);
                            double d2 = (proj - nbrMean).norm2();
                            if (d2 < bestD2)
                            {
                                bestD2 = d2;
                                bestF = tf;
                                bestProj = proj;
                            }
                        }
                    }
                    Halfedge th = bestF.halfedge();
                    Vector3 a = origOpenGeomDst.vertexPositions[th.tailVertex()];
                    Vector3 b = origOpenGeomDst.vertexPositions[th.next().tailVertex()];
                    Vector3 c = origOpenGeomDst.vertexPositions[th.next().next().tailVertex()];
                    Vector3 bc = computeBarycentricCoords(a, b, c, bestProj);
                    bc.x = std::max(0.05, bc.x);
                    bc.y = std::max(0.05, bc.y);
                    bc.z = std::max(0.05, bc.z);
                    bc /= (bc.x + bc.y + bc.z);
                    outMap[vOrig] = SurfacePoint(bestF, bc);
                }
            }
        }

        if (st.clampedFromCap > 0)
        {
            st.meanClampDist = clampDistSum / static_cast<double>(st.clampedFromCap);
        }
        if (outStats != nullptr) *outStats = st;
        return outMap;
    }
} // namespace minimalmatching
