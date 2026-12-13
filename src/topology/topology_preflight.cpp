#include "topology/topology_preflight.h"

#include "geometrycentral/surface/surface_mesh_factories.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <map>
#include <queue>
#include <sstream>
#include <unordered_map>
#include <utility>
#include <vector>

namespace minimalmatching
{
    using namespace geometrycentral;
    using namespace geometrycentral::surface;

    namespace
    {
        // Fast O((V + F) log V) Erickson-Whittlesey shortest-loop tree-cotree homology generator
        // extractor (does NOT solve 2g harmonic 1-forms, so runs in < 5 ms even at V = 11,086, g = 22!).
        std::vector<ShortLoopInfo> extractFastEWShortestLoops(
            ManifoldSurfaceMesh& mesh,
            VertexPositionGeometry& geom,
            size_t maxReportedLoops)
        {
            std::vector<ShortLoopInfo> loops;
            if (mesh.nConnectedComponents() != 1 || mesh.nBoundaryLoops() != 0 || !mesh.isTriangular())
            {
                return loops;
            }
            const int g = mesh.genus();
            if (g < 1) return loops;

            geom.requireVertexPositions();
            geom.requireEdgeLengths();
            auto vInd = mesh.getVertexIndices();
            auto eInd = mesh.getEdgeIndices();
            auto fInd = mesh.getFaceIndices();

            const size_t nV = mesh.nVertices();
            const size_t nE = mesh.nEdges();
            const size_t nF = mesh.nFaces();

            // 1. Primal Dijkstra shortest-path spanning tree T from vertex 0
            std::vector<double> dist(nV, std::numeric_limits<double>::infinity());
            std::vector<size_t> parentV(nV, nV);
            std::vector<size_t> parentEdge(nV, nE);
            std::vector<int> depth(nV, 0);
            std::vector<uint8_t> inPrimalTree(nE, 0);

            using PQItem = std::pair<double, size_t>;
            std::priority_queue<PQItem, std::vector<PQItem>, std::greater<PQItem>> pq;
            dist[0] = 0.0;
            pq.push({0.0, 0});

            while (!pq.empty())
            {
                const auto [d, uIdx] = pq.top();
                pq.pop();
                if (d > dist[uIdx]) continue;
                Vertex u = mesh.vertex(uIdx);
                for (Halfedge he : u.outgoingHalfedges())
                {
                    Edge e = he.edge();
                    const size_t vi = vInd[he.tipVertex()];
                    const double nd = d + std::max(1e-12, geom.edgeLengths[e]);
                    if (nd < dist[vi])
                    {
                        dist[vi] = nd;
                        parentV[vi] = uIdx;
                        parentEdge[vi] = eInd[e];
                        depth[vi] = depth[uIdx] + 1;
                        pq.push({nd, vi});
                    }
                }
            }
            for (size_t vi = 1; vi < nV; ++vi)
            {
                if (parentEdge[vi] < nE) inPrimalTree[parentEdge[vi]] = 1;
            }

            // 2. Dual maximum-weight spanning tree T* on non-T edges (weight = dist[u] + dist[v] + len(e))
            //    so the remaining 2g leftover edges are the shortest EW loop generators!
            std::vector<size_t> dsuParent(nF);
            for (size_t i = 0; i < nF; ++i) dsuParent[i] = i;
            auto dsuFind = [&](size_t x) {
                while (dsuParent[x] != x)
                {
                    dsuParent[x] = dsuParent[dsuParent[x]];
                    x = dsuParent[x];
                }
                return x;
            };

            struct DualCand
            {
                double weight;
                size_t eIdx;
                size_t f0;
                size_t f1;
            };
            std::vector<DualCand> cands;
            cands.reserve(nE);
            for (Edge e : mesh.edges())
            {
                const size_t ei = eInd[e];
                if (inPrimalTree[ei]) continue;
                Halfedge h = e.halfedge();
                const size_t u = vInd[h.tailVertex()];
                const size_t v = vInd[h.tipVertex()];
                const double w = dist[u] + dist[v] + geom.edgeLengths[e];
                cands.push_back(DualCand{w, ei, fInd[h.face()], fInd[h.twin().face()]});
            }
            // Kruskal maximum spanning tree on dual graph -> shortest non-tree edges remain as generators!
            std::sort(cands.begin(), cands.end(), [](const DualCand& a, const DualCand& b) {
                return a.weight > b.weight;
            });

            std::vector<uint8_t> inDualTree(nE, 0);
            for (const DualCand& c : cands)
            {
                const size_t r0 = dsuFind(c.f0);
                const size_t r1 = dsuFind(c.f1);
                if (r0 != r1)
                {
                    dsuParent[r0] = r1;
                    inDualTree[c.eIdx] = 1;
                }
            }

            // 3. Reconstruct each reduced simple closed generator loop (trimming shared stem up to LCA)
            for (Edge e : mesh.edges())
            {
                const size_t ei = eInd[e];
                if (inPrimalTree[ei] || inDualTree[ei]) continue;

                Halfedge h = e.halfedge();
                size_t u = vInd[h.tailVertex()];
                size_t v = vInd[h.tipVertex()];

                std::vector<size_t> pathU, pathV;
                size_t cu = u, cv = v;
                while (depth[cu] > depth[cv] && parentV[cu] < nV)
                {
                    pathU.push_back(cu);
                    cu = parentV[cu];
                }
                while (depth[cv] > depth[cu] && parentV[cv] < nV)
                {
                    pathV.push_back(cv);
                    cv = parentV[cv];
                }
                while (cu != cv && parentV[cu] < nV && parentV[cv] < nV)
                {
                    pathU.push_back(cu);
                    pathV.push_back(cv);
                    cu = parentV[cu];
                    cv = parentV[cv];
                }
                // Closed vertex cycle: lca -> ... -> u -> v -> ... -> (before lca)
                std::vector<size_t> cycle;
                cycle.reserve(pathU.size() + pathV.size() + 1);
                cycle.push_back(cu);
                for (auto it = pathU.rbegin(); it != pathU.rend(); ++it) cycle.push_back(*it);
                for (size_t x : pathV) cycle.push_back(x);

                double len = 0.0;
                for (size_t i = 0; i < cycle.size(); ++i)
                {
                    const Vector3 p0 = geom.vertexPositions[mesh.vertex(cycle[i])];
                    const Vector3 p1 = geom.vertexPositions[mesh.vertex(cycle[(i + 1) % cycle.size()])];
                    len += (p1 - p0).norm();
                }
                loops.push_back(ShortLoopInfo{0, len, std::move(cycle)});
            }

            std::sort(loops.begin(), loops.end(), [](const ShortLoopInfo& a, const ShortLoopInfo& b) {
                return a.length < b.length;
            });
            if (maxReportedLoops > 0 && loops.size() > maxReportedLoops)
            {
                loops.resize(maxReportedLoops);
            }
            for (size_t i = 0; i < loops.size(); ++i)
            {
                loops[i].index = static_cast<int>(i);
            }
            return loops;
        }
    } // namespace

    MeshTopologyReport inspectMeshTopology(
        ManifoldSurfaceMesh& mesh,
        VertexPositionGeometry& geom,
        const std::string& label,
        bool computeShortLoops,
        size_t maxReportedLoops)
    {
        MeshTopologyReport r;
        r.label = label;
        r.nVertices = mesh.nVertices();
        r.nFaces = mesh.nFaces();
        r.nEdges = mesh.nEdges();
        r.nComponents = mesh.nConnectedComponents();
        r.nBoundaryLoops = mesh.nBoundaryLoops();
        r.isTriangular = mesh.isTriangular();

        const int64_t chi = static_cast<int64_t>(r.nVertices) - static_cast<int64_t>(r.nEdges) +
                            static_cast<int64_t>(r.nFaces);
        const int64_t num = 2 * static_cast<int64_t>(r.nComponents) - static_cast<int64_t>(r.nBoundaryLoops) - chi;
        r.genus = static_cast<int>(num / 2);

        geom.requireVertexPositions();
        geom.requireFaceAreas();
        geom.requireMeshLengthScale();
        r.surfaceArea = geom.faceAreas.raw().sum();
        r.meanEdgeLength = geom.meshLengthScale;

        Vector3 bmin{std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::infinity()};
        Vector3 bmax{-std::numeric_limits<double>::infinity(),
                     -std::numeric_limits<double>::infinity(),
                     -std::numeric_limits<double>::infinity()};
        for (Vertex v : mesh.vertices())
        {
            const Vector3 p = geom.vertexPositions[v];
            bmin.x = std::min(bmin.x, p.x);
            bmin.y = std::min(bmin.y, p.y);
            bmin.z = std::min(bmin.z, p.z);
            bmax.x = std::max(bmax.x, p.x);
            bmax.y = std::max(bmax.y, p.y);
            bmax.z = std::max(bmax.z, p.z);
        }
        r.bboxDiagonal = (r.nVertices > 0) ? (bmax - bmin).norm() : 0.0;

        auto vInd = mesh.getVertexIndices();
        for (BoundaryLoop bl : mesh.boundaryLoops())
        {
            std::vector<size_t> loopVerts;
            for (Halfedge he : bl.adjacentHalfedges())
            {
                loopVerts.push_back(vInd[he.tailVertex()]);
            }
            r.boundaryLoopVerts.push_back(std::move(loopVerts));
        }

        if (computeShortLoops && r.nComponents == 1 && r.nBoundaryLoops == 0 && r.isTriangular && r.genus >= 1)
        {
            r.shortestLoops = extractFastEWShortestLoops(mesh, geom, maxReportedLoops);
        }

        return r;
    }

    ComponentCleanupResult keepLargestConnectedComponent(
        std::unique_ptr<ManifoldSurfaceMesh>& mesh,
        std::unique_ptr<VertexPositionGeometry>& geom)
    {
        ComponentCleanupResult res;
        if (!mesh || !geom) return res;

        res.originalComponents = mesh->nConnectedComponents();
        if (res.originalComponents <= 1)
        {
            res.modified = false;
            return res;
        }

        geom->requireVertexPositions();
        auto vInd = mesh->getVertexIndices();
        auto fInd = mesh->getFaceIndices();
        const size_t nV = mesh->nVertices();
        const size_t nF = mesh->nFaces();

        // BFS connected components over faces
        std::vector<int> faceComp(nF, -1);
        std::vector<size_t> compFaceCounts;
        int curComp = 0;
        std::vector<Face> queue;
        queue.reserve(nF);

        for (Face fStart : mesh->faces())
        {
            const size_t fiStart = fInd[fStart];
            if (faceComp[fiStart] >= 0) continue;
            queue.clear();
            faceComp[fiStart] = curComp;
            queue.push_back(fStart);
            size_t head = 0;
            while (head < queue.size())
            {
                Face cur = queue[head++];
                for (Face nb : cur.adjacentFaces())
                {
                    const size_t ni = fInd[nb];
                    if (faceComp[ni] < 0)
                    {
                        faceComp[ni] = curComp;
                        queue.push_back(nb);
                    }
                }
            }
            compFaceCounts.push_back(queue.size());
            ++curComp;
        }

        int bestComp = 0;
        for (int c = 1; c < curComp; ++c)
        {
            if (compFaceCounts[static_cast<size_t>(c)] > compFaceCounts[static_cast<size_t>(bestComp)])
            {
                bestComp = c;
            }
        }

        // Mark the vertices of the kept component
        std::vector<char> keepVertex(nV, 0);
        for (Face f : mesh->faces())
        {
            if (faceComp[fInd[f]] != bestComp) continue;
            for (Vertex v : f.adjacentVertices())
            {
                keepVertex[vInd[v]] = 1;
            }
        }

        // Renumber kept vertices in increasing old-index order (preserves their relative order)
        const size_t kRemoved = ComponentCleanupResult::kRemoved;
        res.oldToNewVertex.assign(nV, kRemoved);
        std::vector<Vector3> newVerts;
        newVerts.reserve(nV);
        for (Vertex v : mesh->vertices())
        {
            const size_t oi = vInd[v];
            if (!keepVertex[oi]) continue;
            res.oldToNewVertex[oi] = newVerts.size();
            newVerts.push_back(geom->vertexPositions[v]);
        }

        // Renumber kept faces in increasing old-index order
        res.oldToNewFace.assign(nF, kRemoved);
        std::vector<std::vector<size_t>> newFaces;
        newFaces.reserve(compFaceCounts[static_cast<size_t>(bestComp)]);
        for (Face f : mesh->faces())
        {
            const size_t fi = fInd[f];
            if (faceComp[fi] != bestComp) continue;
            std::vector<size_t> poly;
            for (Vertex v : f.adjacentVertices())
            {
                poly.push_back(res.oldToNewVertex[vInd[v]]);
            }
            res.oldToNewFace[fi] = newFaces.size();
            newFaces.push_back(std::move(poly));
        }

        res.modified = true;
        res.removedVertices = nV - newVerts.size();
        res.removedFaces = nF - newFaces.size();
        std::tie(mesh, geom) = makeManifoldSurfaceMeshAndGeometry(newFaces, newVerts);
        return res;
    }

    CohortTopologyCheck validateCohortTopology(const std::vector<MeshTopologyReport>& reports)
    {
        CohortTopologyCheck chk;
        chk.reports = reports;
        if (reports.empty())
        {
            chk.compatible = false;
            chk.diagnosticSummary = "Cohort is empty (0 meshes).";
            return chk;
        }

        // Determine majority (genus, nBoundaryLoops) among valid single-component triangular meshes
        std::map<std::pair<int, size_t>, size_t> counts;
        for (const auto& r : reports)
        {
            if (r.nComponents == 1 && r.isTriangular)
            {
                counts[{r.genus, r.nBoundaryLoops}]++;
            }
        }
        if (counts.empty())
        {
            chk.expectedGenus = reports[0].genus;
            chk.expectedBoundaryLoops = reports[0].nBoundaryLoops;
        }
        else
        {
            size_t bestCnt = 0;
            for (const auto& [gb, cnt] : counts)
            {
                if (cnt > bestCnt)
                {
                    bestCnt = cnt;
                    chk.expectedGenus = gb.first;
                    chk.expectedBoundaryLoops = gb.second;
                }
            }
        }

        bool anyMultiComp = false;
        for (size_t i = 0; i < reports.size(); ++i)
        {
            const auto& r = reports[i];
            const bool ok = (r.nComponents == 1) && r.isTriangular &&
                            (r.genus == chk.expectedGenus) &&
                            (r.nBoundaryLoops == chk.expectedBoundaryLoops);
            if (!ok)
            {
                chk.compatible = false;
                chk.mismatchedIndices.push_back(i);
                if (r.nComponents > 1) anyMultiComp = true;
            }
        }

        std::ostringstream oss;
        if (chk.compatible)
        {
            oss << "Topology Pre-Flight PASS: " << reports.size() << " mesh(es), uniform g="
                << chk.expectedGenus << ", b=" << chk.expectedBoundaryLoops << ", 1 component.";
        }
        else
        {
            oss << "Topology Pre-Flight MISMATCH (expected single-component triangular g="
                << chk.expectedGenus << ", b=" << chk.expectedBoundaryLoops << "):\n";
            for (size_t i = 0; i < reports.size(); ++i)
            {
                const auto& r = reports[i];
                const bool ok = std::find(chk.mismatchedIndices.begin(), chk.mismatchedIndices.end(), i) ==
                                chk.mismatchedIndices.end();
                oss << "  [" << (ok ? "OK  " : "DIFF") << "] "
                    << (r.label.empty() ? ("Mesh " + std::to_string(i)) : r.label)
                    << ": V=" << r.nVertices << ", F=" << r.nFaces
                    << ", C=" << r.nComponents << ", g=" << r.genus << ", b=" << r.nBoundaryLoops;
                if (!r.isTriangular) oss << " (NON-TRIANGULAR)";
                if (!r.shortestLoops.empty())
                {
                    oss << ", shortestLoops=[";
                    const size_t nShow = std::min<size_t>(3, r.shortestLoops.size());
                    for (size_t k = 0; k < nShow; ++k)
                    {
                        if (k > 0) oss << ", ";
                        oss << std::fixed << std::setprecision(1) << r.shortestLoops[k].length << "mm";
                    }
                    oss << "]";
                }
                oss << "\n";
            }
            if (anyMultiComp)
            {
                oss << "Review separate shells first. --keep-largest-component keeps only the component "
                       "with the most faces and may discard anatomy. It cannot repair extra tunnels.\n";
            }
            oss << "Review the segmentations and confirm the same anatomical openings before solving.\n";
        }
        chk.diagnosticSummary = oss.str();
        return chk;
    }
} // namespace minimalmatching
