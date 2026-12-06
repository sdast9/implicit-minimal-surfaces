#include "topology/topology_preserving_decimator.h"

#include "linebundle/cohomology.h"
#include "matching/minimal_matching.h"

#include "geometrycentral/surface/surface_mesh_factories.h"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace minimalmatching
{
    using namespace geometrycentral;
    using namespace geometrycentral::surface;

    namespace
    {
        struct QEMQuadric
        {
            Eigen::Matrix3d A = Eigen::Matrix3d::Zero();
            Eigen::Vector3d b = Eigen::Vector3d::Zero();
            double c = 0.0;

            void addPlane(const Eigen::Vector3d& n, double d, double weight = 1.0)
            {
                A.noalias() += weight * (n * n.transpose());
                b.noalias() += (weight * d) * n;
                c += weight * d * d;
            }

            double evaluate(const Eigen::Vector3d& x) const
            {
                return x.dot(A * x) + 2.0 * b.dot(x) + c;
            }

            QEMQuadric operator+(const QEMQuadric& o) const
            {
                QEMQuadric q;
                q.A = A + o.A;
                q.b = b + o.b;
                q.c = c + o.c;
                return q;
            }

            QEMQuadric& operator+=(const QEMQuadric& o)
            {
                A += o.A;
                b += o.b;
                c += o.c;
                return *this;
            }
        };

        inline Eigen::Vector3d toEigen3(const Vector3& v)
        {
            return Eigen::Vector3d(v.x, v.y, v.z);
        }

        inline Vector3 fromEigen3(const Eigen::Vector3d& v)
        {
            return Vector3{v.x(), v.y(), v.z()};
        }

        inline double triangleAspectRatio(const Vector3& a, const Vector3& b, const Vector3& c, double& outArea)
        {
            const Vector3 ab = b - a;
            const Vector3 bc = c - b;
            const Vector3 ca = a - c;
            const double lMax = std::max({ab.norm(), bc.norm(), ca.norm()});
            outArea = 0.5 * cross(ab, c - a).norm();
            if (outArea <= 1e-18) return std::numeric_limits<double>::infinity();
            // Aspect ratio = longest edge / shortest altitude = lMax^2 / (2 * area)
            return (lMax * lMax) / (2.0 * outArea);
        }

        // Strict link condition check lk(u) \cap lk(v) == lk(uv) + manifold degree guards.
        bool satisfiesStrictLinkCondition(Edge e)
        {
            if (e.isDead()) return false;
            Halfedge he = e.halfedge();
            Vertex u = he.tailVertex();
            Vertex v = he.tipVertex();
            if (u == v) return false;

            if (!e.isBoundary())
            {
                // Interior edge connecting two boundary vertices would pinch the boundary!
                if (u.isBoundary() && v.isBoundary()) return false;

                Halfedge heT = he.twin();
                Vertex w1 = he.next().tipVertex();
                Vertex w2 = heT.next().tipVertex();
                if (w1 == w2) return false;

                // Degree guards: prevent creating degree-2 interior vertices (duplicate edges)
                // or degree-1 boundary ears after collapsing e.
                if (!u.isBoundary() && u.degree() <= 3) return false;
                if (!v.isBoundary() && v.degree() <= 3) return false;
                if ((!w1.isBoundary() && w1.degree() <= 3) || (w1.isBoundary() && w1.degree() <= 2)) return false;
                if ((!w2.isBoundary() && w2.degree() <= 3) || (w2.isBoundary() && w2.degree() <= 2)) return false;

                // Vertex link condition: lk_0(u) \cap lk_0(v) == {w1, w2} (strictly 2 common neighbors)
                std::vector<size_t> uNbrs;
                uNbrs.reserve(u.degree());
                for (Vertex nb : u.adjacentVertices()) uNbrs.push_back(nb.getIndex());

                int commonCount = 0;
                for (Vertex nb : v.adjacentVertices())
                {
                    const size_t idx = nb.getIndex();
                    if (std::find(uNbrs.begin(), uNbrs.end(), idx) != uNbrs.end())
                    {
                        if (nb != w1 && nb != w2) return false;
                        ++commonCount;
                    }
                }
                if (commonCount != 2) return false;

                // Edge link condition: ensure neither (u, w1, w2) nor (v, w1, w2) is already a face
                // (prevents collapsing a tetrahedron or creating a duplicate face).
                auto hasFaceTriple = [](Vertex a, Vertex b, Vertex c) -> bool {
                    for (Halfedge out : a.outgoingHalfedges())
                    {
                        if (!out.isInterior()) continue;
                        Vertex p = out.tipVertex();
                        Vertex q = out.next().tipVertex();
                        if ((p == b && q == c) || (p == c && q == b)) return true;
                    }
                    return false;
                };
                if (hasFaceTriple(u, w1, w2) || hasFaceTriple(v, w1, w2)) return false;
                return true;
            }
            else
            {
                // Boundary edge collapse: ensure boundary loop has >= 4 edges so loop cannot vanish
                Halfedge heBnd = he.isInterior() ? he.twin() : he;
                Halfedge cur = heBnd;
                int bndLen = 0;
                do
                {
                    cur = cur.next();
                    ++bndLen;
                } while (cur != heBnd && bndLen < 4);
                if (bndLen < 4) return false;

                Halfedge heInt = heBnd.twin();
                Vertex w1 = heInt.next().tipVertex();
                if ((!w1.isBoundary() && w1.degree() <= 3) || (w1.isBoundary() && w1.degree() <= 2)) return false;

                std::vector<size_t> uNbrs;
                uNbrs.reserve(u.degree());
                for (Vertex nb : u.adjacentVertices()) uNbrs.push_back(nb.getIndex());

                int commonCount = 0;
                for (Vertex nb : v.adjacentVertices())
                {
                    if (std::find(uNbrs.begin(), uNbrs.end(), nb.getIndex()) != uNbrs.end())
                    {
                        if (nb != w1) return false;
                        ++commonCount;
                    }
                }
                return (commonCount == 1);
            }
        }

        // Compute optimal QEM placement and raw QEM cost for collapsing edge (u, v).
        std::pair<Vector3, double> computeOptimalPlacement(
            Vertex u,
            Vertex v,
            const Vector3& pu,
            const Vector3& pv,
            const QEMQuadric& Qe,
            bool edgeIsBoundary)
        {
            const Eigen::Vector3d eu = toEigen3(pu);
            const Eigen::Vector3d ev = toEigen3(pv);
            const Eigen::Vector3d emid = 0.5 * (eu + ev);

            // If collapsing an interior edge touching a boundary vertex, keep the boundary vertex fixed
            if (!edgeIsBoundary)
            {
                if (u.isBoundary() && !v.isBoundary())
                {
                    return {pu, std::max(0.0, Qe.evaluate(eu))};
                }
                if (v.isBoundary() && !u.isBoundary())
                {
                    return {pv, std::max(0.0, Qe.evaluate(ev))};
                }
            }

            // Evaluate the 3 safe fallback candidates {u, v, midpoint}
            double bestCost = Qe.evaluate(emid);
            Eigen::Vector3d bestX = emid;
            const double cu = Qe.evaluate(eu);
            if (cu < bestCost)
            {
                bestCost = cu;
                bestX = eu;
            }
            const double cv = Qe.evaluate(ev);
            if (cv < bestCost)
            {
                bestCost = cv;
                bestX = ev;
            }

            // Try unconstrained QEM minimum A x = -b if well-conditioned and localized near segment uv
            const double edgeLen = (ev - eu).norm();
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(Qe.A);
            if (es.info() == Eigen::Success)
            {
                const Eigen::Vector3d evals = es.eigenvalues();
                if (evals(2) > 1e-16 && evals(0) > 1e-6 * evals(2))
                {
                    const Eigen::Vector3d xOpt = -Qe.A.ldlt().solve(Qe.b);
                    if (xOpt.allFinite() && (xOpt - emid).norm() <= 1.25 * edgeLen)
                    {
                        const double cOpt = Qe.evaluate(xOpt);
                        if (std::isfinite(cOpt) && cOpt <= bestCost + 1e-12)
                        {
                            bestCost = cOpt;
                            bestX = xOpt;
                        }
                    }
                }
            }

            return {fromEigen3(bestX), std::max(0.0, bestCost)};
        }

        // Check that moving u and v to newPos does not flip any surviving incident triangle normal
        // or introduce severe sliver triangles.
        bool checkGeometryPreservation(
            Edge e,
            const Vector3& newPos,
            const VertexData<Vector3>& positions,
            double minAllowedArea,
            double maxNormalFlipCos,
            double maxAspectRatio)
        {
            Halfedge he = e.halfedge();
            Vertex u = he.tailVertex();
            Vertex v = he.tipVertex();
            Face fDel0 = he.isInterior() ? he.face() : Face();
            Face fDel1 = he.twin().isInterior() ? he.twin().face() : Face();

            auto checkVertexFaces = [&](Vertex center) -> bool {
                for (Face f : center.adjacentFaces())
                {
                    if (f == fDel0 || f == fDel1) continue;
                    Halfedge h0 = f.halfedge();
                    Vertex a = h0.tailVertex();
                    Vertex b = h0.next().tailVertex();
                    Vertex c = h0.next().next().tailVertex();

                    const Vector3 paOld = positions[a];
                    const Vector3 pbOld = positions[b];
                    const Vector3 pcOld = positions[c];

                    const Vector3 paNew = (a == u || a == v) ? newPos : paOld;
                    const Vector3 pbNew = (b == u || b == v) ? newPos : pbOld;
                    const Vector3 pcNew = (c == u || c == v) ? newPos : pcOld;

                    const Vector3 crOld = cross(pbOld - paOld, pcOld - paOld);
                    const Vector3 crNew = cross(pbNew - paNew, pcNew - paNew);
                    const double nOld = crOld.norm();
                    const double nNew = crNew.norm();
                    if (0.5 * nNew < minAllowedArea) return false;
                    if (nOld > 1e-18)
                    {
                        const double cosAngle = dot(crOld, crNew) / (nOld * nNew);
                        if (!std::isfinite(cosAngle) || cosAngle < maxNormalFlipCos) return false;
                    }

                    double oldA = 0.0, newA = 0.0;
                    const double oldAR = triangleAspectRatio(paOld, pbOld, pcOld, oldA);
                    const double newAR = triangleAspectRatio(paNew, pbNew, pcNew, newA);
                    if (!std::isfinite(newAR) || (newAR > maxAspectRatio && newAR > 1.15 * oldAR))
                    {
                        return false;
                    }
                }
                return true;
            };

            return checkVertexFaces(u) && checkVertexFaces(v);
        }
    } // namespace

    DecimateResult decimateTopologyPreserving(
        ManifoldSurfaceMesh& inputMesh,
        VertexPositionGeometry& inputGeom,
        const DecimateOptions& opts)
    {
        if (inputMesh.nConnectedComponents() != 1)
        {
            throw std::runtime_error("decimateTopologyPreserving: input mesh must be a single connected component");
        }
        if (!inputMesh.isTriangular())
        {
            throw std::runtime_error("decimateTopologyPreserving: input mesh must be triangular");
        }

        inputGeom.requireVertexPositions();
        inputGeom.requireFaceAreas();
        auto inVInd = inputMesh.getVertexIndices();
        auto inFInd = inputMesh.getFaceIndices();

        const size_t origNV = inputMesh.nVertices();
        const size_t origNF = inputMesh.nFaces();

        DecimateResult res;
        res.origGenus = inputMesh.genus();
        res.origBoundaryLoops = inputMesh.nBoundaryLoops();

        // Build independent working copy
        std::vector<Vector3> initVerts(origNV);
        for (Vertex v : inputMesh.vertices())
        {
            initVerts[inVInd[v]] = inputGeom.vertexPositions[v];
        }
        std::vector<std::vector<size_t>> initFaces(origNF);
        for (Face f : inputMesh.faces())
        {
            Halfedge h0 = f.halfedge();
            initFaces[inFInd[f]] = {
                inVInd[h0.tailVertex()],
                inVInd[h0.next().tailVertex()],
                inVInd[h0.next().next().tailVertex()]
            };
        }

        std::tie(res.mesh, res.geom) = makeManifoldSurfaceMeshAndGeometry(initFaces, initVerts);
        ManifoldSurfaceMesh& mesh = *res.mesh;
        VertexPositionGeometry& geom = *res.geom;
        geom.requireFaceNormals();
        geom.requireFaceAreas();
        geom.requireEdgeLengths();

        const double totalArea = std::max(1e-15, geom.faceAreas.raw().sum());
        const double meanFaceArea = totalArea / static_cast<double>(std::max<size_t>(1, origNF));
        const double minAllowedArea = 1e-8 * meanFaceArea;
        const double isoScale = opts.isotropicLengthWeight * meanFaceArea;

        // 1. Identify short homology loops via Erickson-Whittlesey CohomologyBasis (closed g >= 1 meshes)
        std::vector<std::vector<int>> vertProtectedLoops(origNV);
        std::vector<size_t> loopVertCount;

        if (opts.protectShortHomologyLoops && res.origBoundaryLoops == 0 && res.origGenus >= 1)
        {
            CohomologyBasis cohom;
            cohom.build(mesh, geom);
            for (size_t k = 0; k < cohom.loops.size(); ++k)
            {
                if (cohom.loops[k].size() <= opts.shortLoopMaxEdges)
                {
                    const int lid = static_cast<int>(loopVertCount.size());
                    std::vector<size_t> loopVerts;
                    loopVerts.reserve(cohom.loops[k].size());
                    for (Halfedge he : cohom.loops[k])
                    {
                        loopVerts.push_back(he.tailVertex().getIndex());
                    }
                    std::sort(loopVerts.begin(), loopVerts.end());
                    loopVerts.erase(std::unique(loopVerts.begin(), loopVerts.end()), loopVerts.end());
                    for (size_t vIdx : loopVerts)
                    {
                        vertProtectedLoops[vIdx].push_back(lid);
                    }
                    loopVertCount.push_back(loopVerts.size());
                }
            }
        }

        // 2. Initialize area-weighted Garland-Heckbert plane quadrics + boundary plane quadrics
        std::vector<QEMQuadric> Q(origNV);
        for (Face f : mesh.faces())
        {
            const double area = geom.faceAreas[f];
            if (!std::isfinite(area) || area <= 1e-16) continue;
            const Eigen::Vector3d n = toEigen3(geom.faceNormals[f]);
            const Eigen::Vector3d p0 = toEigen3(geom.vertexPositions[f.halfedge().tailVertex()]);
            const double d = -n.dot(p0);
            for (Vertex v : f.adjacentVertices())
            {
                Q[v.getIndex()].addPlane(n, d, area);
            }
        }
        // Boundary preservation planes (keeps open boundaries crisp)
        for (Edge e : mesh.edges())
        {
            if (!e.isBoundary()) continue;
            Halfedge he = e.halfedge().isInterior() ? e.halfedge() : e.halfedge().twin();
            Vertex u = he.tailVertex();
            Vertex v = he.tipVertex();
            const Vector3 pu = geom.vertexPositions[u];
            const Vector3 pv = geom.vertexPositions[v];
            const Vector3 nf = geom.faceNormals[he.face()];
            const Vector3 edgeVec = pv - pu;
            const double len2 = edgeVec.norm2();
            Vector3 perp = cross(edgeVec, nf);
            const double perpN = perp.norm();
            if (perpN > 1e-14)
            {
                const Eigen::Vector3d nPerp = toEigen3(perp / perpN);
                const double d = -nPerp.dot(toEigen3(pu));
                Q[u.getIndex()].addPlane(nPerp, d, 10.0 * len2);
                Q[v.getIndex()].addPlane(nPerp, d, 10.0 * len2);
            }
        }

        // Track original vertex clusters and per-vertex versions for lazy priority-queue validation
        std::vector<std::vector<size_t>> clusters(origNV);
        for (size_t i = 0; i < origNV; ++i) clusters[i].push_back(i);
        std::vector<uint32_t> vertVersion(origNV, 0);

        auto loopProtectionCheckAndMultiplier = [&](size_t uIdx, size_t vIdx, double& outMult) -> bool {
            outMult = 1.0;
            const auto& lu = vertProtectedLoops[uIdx];
            const auto& lv = vertProtectedLoops[vIdx];
            if (lu.empty() && lv.empty()) return true;

            for (int lid : lu)
            {
                const bool inBoth = (std::find(lv.begin(), lv.end(), lid) != lv.end());
                if (inBoth)
                {
                    if (loopVertCount[static_cast<size_t>(lid)] <= opts.minLoopVertices)
                    {
                        return false; // hard protection against shrinking foramen below minLoopVertices
                    }
                    const double extra = (loopVertCount[static_cast<size_t>(lid)] <= opts.minLoopVertices + 2) ? 4.0 : 1.0;
                    outMult = std::max(outMult, opts.shortLoopCostMultiplier * extra);
                }
                else
                {
                    outMult = std::max(outMult, 0.5 * opts.shortLoopCostMultiplier);
                }
            }
            for (int lid : lv)
            {
                if (std::find(lu.begin(), lu.end(), lid) == lu.end())
                {
                    outMult = std::max(outMult, 0.5 * opts.shortLoopCostMultiplier);
                }
            }
            return true;
        };

        struct HeapItem
        {
            double cost;
            Edge edge;
            size_t uIdx;
            size_t vIdx;
            uint32_t verU;
            uint32_t verV;
            bool operator>(const HeapItem& o) const
            {
                if (cost != o.cost) return cost > o.cost;
                return edge.getIndex() > o.edge.getIndex();
            }
        };

        std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq;

        auto pushEdge = [&](Edge e) {
            if (e.isDead()) return;
            Halfedge he = e.halfedge();
            Vertex u = he.tailVertex();
            Vertex v = he.tipVertex();
            if (opts.preserveBoundaries && (u.isBoundary() || v.isBoundary())) return;

            const size_t uIdx = u.getIndex();
            const size_t vIdx = v.getIndex();
            double loopMult = 1.0;
            if (!loopProtectionCheckAndMultiplier(uIdx, vIdx, loopMult)) return;

            const Vector3 pu = geom.vertexPositions[u];
            const Vector3 pv = geom.vertexPositions[v];
            const QEMQuadric Qe = Q[uIdx] + Q[vIdx];
            auto [newPos, qemCost] = computeOptimalPlacement(u, v, pu, pv, Qe, e.isBoundary());
            (void)newPos;
            const double len2 = (pv - pu).norm2();
            const double totalCost = loopMult * (qemCost + isoScale * len2);
            if (!std::isfinite(totalCost)) return;

            pq.push(HeapItem{totalCost, e, uIdx, vIdx, vertVersion[uIdx], vertVersion[vIdx]});
        };

        for (Edge e : mesh.edges())
        {
            pushEdge(e);
        }

        // 3. Main greedy topology-preserving QEM collapse loop
        size_t liveVertices = mesh.nVertices();
        while (!pq.empty() && liveVertices > opts.targetVertices)
        {
            HeapItem top = pq.top();
            pq.pop();

            Edge e = top.edge;
            if (e.isDead()) continue;

            Halfedge he = e.halfedge();
            Vertex u = he.tailVertex();
            Vertex v = he.tipVertex();
            const size_t uIdx = u.getIndex();
            const size_t vIdx = v.getIndex();

            // Skip stale heap entries
            const bool sameEndpoints =
                ((uIdx == top.uIdx && vIdx == top.vIdx && vertVersion[uIdx] == top.verU && vertVersion[vIdx] == top.verV) ||
                 (uIdx == top.vIdx && vIdx == top.uIdx && vertVersion[uIdx] == top.verV && vertVersion[vIdx] == top.verU));
            if (!sameEndpoints) continue;

            if (opts.preserveBoundaries && (u.isBoundary() || v.isBoundary())) continue;

            double loopMult = 1.0;
            if (!loopProtectionCheckAndMultiplier(uIdx, vIdx, loopMult))
            {
                res.rejectedByLoopProtection++;
                continue;
            }

            if (!satisfiesStrictLinkCondition(e))
            {
                res.rejectedByLinkCondition++;
                continue;
            }

            const Vector3 pu = geom.vertexPositions[u];
            const Vector3 pv = geom.vertexPositions[v];
            const QEMQuadric Qe = Q[uIdx] + Q[vIdx];
            auto [newPos, qemCost] = computeOptimalPlacement(u, v, pu, pv, Qe, e.isBoundary());
            (void)qemCost;

            if (!checkGeometryPreservation(e, newPos, geom.vertexPositions,
                                           minAllowedArea, opts.maxNormalFlipCos, opts.maxAspectRatio))
            {
                res.rejectedByGeometry++;
                continue;
            }

            Vertex vKeep = mesh.collapseEdgeTriangular(e);
            if (vKeep == Vertex())
            {
                res.rejectedByLinkCondition++;
                continue;
            }

            const size_t keepIdx = vKeep.getIndex();
            const size_t deadIdx = (keepIdx == uIdx) ? vIdx : uIdx;

            geom.inputVertexPositions[vKeep] = newPos;
            Q[keepIdx] = Qe;
            vertVersion[keepIdx]++;
            vertVersion[deadIdx]++;

            // Merge original vertex cluster
            clusters[keepIdx].insert(clusters[keepIdx].end(), clusters[deadIdx].begin(), clusters[deadIdx].end());
            clusters[deadIdx].clear();

            // Update protected short homology loop memberships & active vertex counts
            for (int lid : vertProtectedLoops[deadIdx])
            {
                auto& keepList = vertProtectedLoops[keepIdx];
                if (std::find(keepList.begin(), keepList.end(), lid) != keepList.end())
                {
                    if (loopVertCount[static_cast<size_t>(lid)] > 0)
                    {
                        loopVertCount[static_cast<size_t>(lid)]--;
                    }
                }
                else
                {
                    keepList.push_back(lid);
                }
            }
            vertProtectedLoops[deadIdx].clear();

            --liveVertices;
            res.collapsesPerformed++;

            // Re-evaluate all edges in the 1-ring of vKeep (and boundary edges of its 1-ring whose link status may have changed)
            for (Edge adjE : vKeep.adjacentEdges())
            {
                pushEdge(adjE);
            }
            for (Vertex nb : vKeep.adjacentVertices())
            {
                for (Edge nbE : nb.adjacentEdges())
                {
                    pushEdge(nbE);
                }
            }
        }

        // 4. Compress mesh cleanly and rebuild final dense arrays & ground-truth original SurfacePoints
        std::vector<std::vector<size_t>> survivingClusters;
        survivingClusters.reserve(mesh.nVertices());
        for (Vertex v : mesh.vertices())
        {
            survivingClusters.push_back(std::move(clusters[v.getIndex()]));
        }

        mesh.compress();
        geom.refreshQuantities();

        res.finalGenus = mesh.genus();
        res.finalBoundaryLoops = mesh.nBoundaryLoops();

        if (res.finalGenus != res.origGenus ||
            res.finalBoundaryLoops != res.origBoundaryLoops ||
            mesh.nConnectedComponents() != 1)
        {
            throw std::runtime_error(
                "decimateTopologyPreserving: topology invariant violated (genus " +
                std::to_string(res.origGenus) + " -> " + std::to_string(res.finalGenus) +
                ", boundaryLoops " + std::to_string(res.origBoundaryLoops) + " -> " +
                std::to_string(res.finalBoundaryLoops) + ")");
        }

        const size_t decNV = mesh.nVertices();
        res.clusterOrigVertices = std::move(survivingClusters);
        res.origToDecimatedVertex.assign(origNV, 0);
        for (size_t dIdx = 0; dIdx < decNV; ++dIdx)
        {
            for (size_t oIdx : res.clusterOrigVertices[dIdx])
            {
                res.origToDecimatedVertex[oIdx] = dIdx;
            }
        }

        // Compute exact closest original face & barycentric coords for each decimated vertex
        // (searches faces adjacent to the vertex's original cluster + 1-ring for O(1) speed!)
        res.origFaceOfDecimatedVertex.resize(decNV, 0);
        res.origBaryOfDecimatedVertex.resize(decNV, Vector3{1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0});
        res.maxSurfaceDrift = 0.0;

        std::vector<Vertex> inputVertsByIdx(origNV);
        for (Vertex v : inputMesh.vertices()) inputVertsByIdx[inVInd[v]] = v;
        std::vector<int> faceStamp(origNF, 0);
        int curStamp = 0;

        for (size_t dIdx = 0; dIdx < decNV; ++dIdx)
        {
            const Vector3 p = geom.vertexPositions[mesh.vertex(dIdx)];
            ++curStamp;

            double bestDist2 = std::numeric_limits<double>::infinity();
            size_t bestFIdx = 0;
            Vector3 bestBary{1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0};

            auto testFace = [&](Face f) {
                const size_t fIdx = inFInd[f];
                if (faceStamp[fIdx] == curStamp) return;
                faceStamp[fIdx] = curStamp;

                Halfedge h0 = f.halfedge();
                const Vector3 a = inputGeom.vertexPositions[h0.tailVertex()];
                const Vector3 b = inputGeom.vertexPositions[h0.next().tailVertex()];
                const Vector3 c = inputGeom.vertexPositions[h0.next().next().tailVertex()];
                const Vector3 proj = point2triangle_projection(p, a, b, c);
                const double d2 = (proj - p).norm2();
                if (d2 < bestDist2)
                {
                    bestDist2 = d2;
                    bestFIdx = fIdx;
                    Vector3 bc = computeBarycentricCoords(a, b, c, proj);
                    if (!std::isfinite(bc.x) || !std::isfinite(bc.y) || !std::isfinite(bc.z))
                    {
                        bc = Vector3{1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0};
                    }
                    bc.x = std::max(0.0, bc.x);
                    bc.y = std::max(0.0, bc.y);
                    bc.z = std::max(0.0, bc.z);
                    const double s = bc.x + bc.y + bc.z;
                    bestBary = (s > 1e-12) ? (bc / s) : Vector3{1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0};
                }
            };

            for (size_t oIdx : res.clusterOrigVertices[dIdx])
            {
                Vertex ov = inputVertsByIdx[oIdx];
                for (Face f : ov.adjacentFaces()) testFace(f);
                for (Vertex nb : ov.adjacentVertices())
                {
                    for (Face f : nb.adjacentFaces()) testFace(f);
                }
            }

            res.origFaceOfDecimatedVertex[dIdx] = bestFIdx;
            res.origBaryOfDecimatedVertex[dIdx] = bestBary;
            res.maxSurfaceDrift = std::max(res.maxSurfaceDrift, std::sqrt(bestDist2));
        }

        if (opts.verbose)
        {
            std::cout << "[Decimator] V: " << origNV << " -> " << decNV
                      << ", F: " << origNF << " -> " << mesh.nFaces()
                      << ", g=" << res.finalGenus << ", b=" << res.finalBoundaryLoops
                      << " | collapses=" << res.collapsesPerformed
                      << " (rej link=" << res.rejectedByLinkCondition
                      << ", loop=" << res.rejectedByLoopProtection
                      << ", geom=" << res.rejectedByGeometry
                      << ") | maxSurfDrift=" << res.maxSurfaceDrift << std::endl;
        }

        return res;
    }
} // namespace minimalmatching
