#include "linebundle/cohomology.h"

#include "geometrycentral/numerical/linear_solvers.h"

#include <Eigen/Cholesky>
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace minimalmatching
{
    using namespace geometrycentral;
    using namespace geometrycentral::surface;

    namespace
    {
        struct DisjointSet
        {
            std::vector<size_t> parent;
            std::vector<uint8_t> rank;

            explicit DisjointSet(size_t n) : parent(n), rank(n, 0)
            {
                std::iota(parent.begin(), parent.end(), 0);
            }

            size_t find(size_t x)
            {
                while (parent[x] != x)
                {
                    parent[x] = parent[parent[x]];
                    x = parent[x];
                }
                return x;
            }

            bool unite(size_t a, size_t b)
            {
                a = find(a);
                b = find(b);
                if (a == b) return false;
                if (rank[a] < rank[b]) std::swap(a, b);
                parent[b] = a;
                if (rank[a] == rank[b]) ++rank[a];
                return true;
            }
        };

        struct DijkstraResult
        {
            std::vector<double> dist;
            std::vector<size_t> parent;
            std::vector<Halfedge> parentHe; // halfedge pointing v -> parent[v]
            std::vector<int> depth;
            size_t farthestIdx = 0;
        };

        DijkstraResult runIntrinsicDijkstra(ManifoldSurfaceMesh& mesh,
                                            IntrinsicGeometryInterface& geom,
                                            size_t rootIdx)
        {
            const size_t nV = mesh.nVertices();
            std::vector<Vertex> idxToVert(nV);
            for (Vertex v : mesh.vertices())
            {
                idxToVert[geom.vertexIndices[v]] = v;
            }

            DijkstraResult res;
            res.dist.assign(nV, std::numeric_limits<double>::infinity());
            res.parent.assign(nV, rootIdx);
            res.parentHe.assign(nV, Halfedge());
            res.depth.assign(nV, 0);

            using QItem = std::pair<double, size_t>;
            std::priority_queue<QItem, std::vector<QItem>, std::greater<QItem>> pq;

            res.dist[rootIdx] = 0.0;
            pq.emplace(0.0, rootIdx);

            while (!pq.empty())
            {
                auto [d, uIdx] = pq.top();
                pq.pop();
                if (d > res.dist[uIdx]) continue;

                Vertex u = idxToVert[uIdx];
                for (Halfedge he : u.outgoingHalfedges())
                {
                    Vertex nb = he.tipVertex();
                    const size_t vIdx = geom.vertexIndices[nb];
                    double w = geom.edgeLengths[he.edge()];
                    if (!std::isfinite(w) || w < 1e-12) w = 1e-12;
                    const double nd = d + w;
                    if (nd < res.dist[vIdx])
                    {
                        res.dist[vIdx] = nd;
                        res.parent[vIdx] = uIdx;
                        res.parentHe[vIdx] = he.twin(); // nb -> u
                        res.depth[vIdx] = res.depth[uIdx] + 1;
                        pq.emplace(nd, vIdx);
                    }
                }
            }

            double maxD = -1.0;
            res.farthestIdx = rootIdx;
            for (size_t i = 0; i < nV; ++i)
            {
                if (std::isfinite(res.dist[i]) && res.dist[i] > maxD)
                {
                    maxD = res.dist[i];
                    res.farthestIdx = i;
                }
            }
            return res;
        }

        // Exact int64 product check A * B == I
        bool checkExactIntegerIdentityProduct(const Eigen::MatrixXi& A, const Eigen::MatrixXi& B)
        {
            const Eigen::Index n = A.rows();
            if (A.cols() != n || B.rows() != n || B.cols() != n) return false;
            Eigen::Matrix<int64_t, Eigen::Dynamic, Eigen::Dynamic> prod =
                A.cast<int64_t>() * B.cast<int64_t>();
            for (Eigen::Index i = 0; i < n; ++i)
            {
                for (Eigen::Index j = 0; j < n; ++j)
                {
                    const int64_t expected = (i == j) ? 1LL : 0LL;
                    if (prod(i, j) != expected) return false;
                }
            }
            return true;
        }

        // Exact Bareiss fraction-free Gauss-Jordan elimination in __int128 for unimodular integer matrices.
        Eigen::MatrixXi invertUnimodularBareiss(const Eigen::MatrixXi& C)
        {
            const int n = static_cast<int>(C.rows());
            std::vector<std::vector<__int128>> aug(static_cast<size_t>(n),
                                                   std::vector<__int128>(static_cast<size_t>(2 * n), 0));
            for (int i = 0; i < n; ++i)
            {
                for (int j = 0; j < n; ++j)
                {
                    aug[static_cast<size_t>(i)][static_cast<size_t>(j)] = static_cast<__int128>(C(i, j));
                }
                aug[static_cast<size_t>(i)][static_cast<size_t>(n + i)] = 1;
            }

            auto abs128 = [](__int128 v) -> __int128 { return v < 0 ? -v : v; };

            __int128 prevPivot = 1;
            for (int k = 0; k < n; ++k)
            {
                // Pick row with smallest nonzero |pivot| in column k to minimize intermediate bit growth
                int pivRow = -1;
                __int128 bestAbs = 0;
                for (int i = k; i < n; ++i)
                {
                    const __int128 val = abs128(aug[static_cast<size_t>(i)][static_cast<size_t>(k)]);
                    if (val != 0 && (pivRow < 0 || val < bestAbs))
                    {
                        pivRow = i;
                        bestAbs = val;
                    }
                }
                if (pivRow < 0)
                {
                    throw std::runtime_error("invertUnimodularBareiss: matrix is singular");
                }
                if (pivRow != k)
                {
                    std::swap(aug[static_cast<size_t>(k)], aug[static_cast<size_t>(pivRow)]);
                }

                const __int128 pivot = aug[static_cast<size_t>(k)][static_cast<size_t>(k)];
                for (int i = 0; i < n; ++i)
                {
                    if (i == k) continue;
                    const __int128 factor = aug[static_cast<size_t>(i)][static_cast<size_t>(k)];
                    for (int j = k + 1; j < 2 * n; ++j)
                    {
                        const __int128 num = pivot * aug[static_cast<size_t>(i)][static_cast<size_t>(j)] -
                                             factor * aug[static_cast<size_t>(k)][static_cast<size_t>(j)];
                        if ((num % prevPivot) != 0)
                        {
                            throw std::runtime_error("invertUnimodularBareiss: exact Bareiss divisibility violated");
                        }
                        aug[static_cast<size_t>(i)][static_cast<size_t>(j)] = num / prevPivot;
                    }
                    aug[static_cast<size_t>(i)][static_cast<size_t>(k)] = 0;
                }
                prevPivot = pivot;
            }

            if (prevPivot != 1 && prevPivot != -1)
            {
                throw std::runtime_error("invertUnimodularBareiss: |det(C)| != 1");
            }

            Eigen::MatrixXi inv(n, n);
            for (int i = 0; i < n; ++i)
            {
                for (int j = 0; j < n; ++j)
                {
                    const __int128 q = aug[static_cast<size_t>(i)][static_cast<size_t>(n + j)] / prevPivot;
                    inv(i, j) = static_cast<int>(q);
                }
            }
            return inv;
        }

        // Fast reusable timestamped Dijkstra on a mesh's edge graph (zero per-query heap allocations).
        struct ReusableMeshDijkstra
        {
            struct AdjEntry
            {
                size_t nb;
                Halfedge he;
                double len;
            };

            size_t nV = 0;
            double meanEdgeLen = 1.0;
            std::vector<std::vector<AdjEntry>> adj;
            std::vector<double> dist;
            std::vector<size_t> parent;
            std::vector<Halfedge> parentHe;
            std::vector<int> stamp;
            int curStamp = 0;

            void init(ManifoldSurfaceMesh& mesh, IntrinsicGeometryInterface& geom)
            {
                geom.requireVertexIndices();
                geom.requireEdgeLengths();
                nV = mesh.nVertices();
                adj.assign(nV, {});
                double lenSum = 0.0;
                size_t lenCount = 0;
                for (Vertex v : mesh.vertices())
                {
                    const size_t uIdx = geom.vertexIndices[v];
                    for (Halfedge he : v.outgoingHalfedges())
                    {
                        double w = geom.edgeLengths[he.edge()];
                        if (!std::isfinite(w) || w < 1e-12) w = 1e-12;
                        adj[uIdx].push_back(AdjEntry{geom.vertexIndices[he.tipVertex()], he, w});
                        lenSum += w;
                        ++lenCount;
                    }
                }
                meanEdgeLen = (lenCount > 0) ? (lenSum / static_cast<double>(lenCount)) : 1.0;
                dist.assign(nV, 0.0);
                parent.assign(nV, 0);
                parentHe.assign(nV, Halfedge());
                stamp.assign(nV, 0);
                curStamp = 0;
            }

            // Compute shortest path from srcIdx to dstIdx; returns distance and fills outPath.
            double shortestPath(size_t srcIdx, size_t dstIdx, std::vector<Halfedge>& outPath)
            {
                outPath.clear();
                if (srcIdx == dstIdx) return 0.0;

                // Fast 1-hop check
                for (const auto& e : adj[srcIdx])
                {
                    if (e.nb == dstIdx)
                    {
                        outPath.push_back(e.he);
                        return e.len;
                    }
                }

                ++curStamp;
                if (curStamp == std::numeric_limits<int>::max())
                {
                    std::fill(stamp.begin(), stamp.end(), 0);
                    curStamp = 1;
                }

                using QItem = std::pair<double, size_t>;
                std::priority_queue<QItem, std::vector<QItem>, std::greater<QItem>> pq;

                stamp[srcIdx] = curStamp;
                dist[srcIdx] = 0.0;
                parent[srcIdx] = srcIdx;
                pq.emplace(0.0, srcIdx);

                bool found = false;
                while (!pq.empty())
                {
                    auto [d, u] = pq.top();
                    pq.pop();
                    if (d > dist[u]) continue;
                    if (u == dstIdx)
                    {
                        found = true;
                        break;
                    }
                    for (const auto& e : adj[u])
                    {
                        const double nd = d + e.len;
                        if (stamp[e.nb] != curStamp || nd < dist[e.nb])
                        {
                            stamp[e.nb] = curStamp;
                            dist[e.nb] = nd;
                            parent[e.nb] = u;
                            parentHe[e.nb] = e.he;
                            pq.emplace(nd, e.nb);
                        }
                    }
                }

                if (!found) return std::numeric_limits<double>::infinity();

                size_t cur = dstIdx;
                while (cur != srcIdx)
                {
                    outPath.push_back(parentHe[cur]);
                    cur = parent[cur];
                }
                std::reverse(outPath.begin(), outPath.end());
                return dist[dstIdx];
            }

            double shortestDist(size_t srcIdx, size_t dstIdx)
            {
                if (srcIdx == dstIdx) return 0.0;
                for (const auto& e : adj[srcIdx])
                {
                    if (e.nb == dstIdx) return e.len;
                }
                std::vector<Halfedge> dummy;
                return shortestPath(srcIdx, dstIdx, dummy);
            }
        };

        // Cancel immediate backtracking pairs (h followed by h.twin()) in a closed halfedge cycle.
        std::vector<Halfedge> reduceClosedLoop(const std::vector<Halfedge>& loop)
        {
            std::vector<Halfedge> st;
            st.reserve(loop.size());
            for (Halfedge h : loop)
            {
                if (!st.empty() && st.back() == h.twin())
                {
                    st.pop_back();
                }
                else
                {
                    st.push_back(h);
                }
            }
            // Also cancel cyclic wrap-around backtracking
            size_t front = 0;
            while (st.size() - front >= 2 && st[front] == st.back().twin())
            {
                ++front;
                st.pop_back();
            }
            if (front > 0)
            {
                st.erase(st.begin(), st.begin() + static_cast<std::ptrdiff_t>(front));
            }
            return st;
        }

        // Push every edge of a closed loop across its left (pushLeft=true) or right (pushLeft=false)
        // adjacent triangle. Each replacement adds +/- partial(f), so homology class is strictly preserved.
        std::vector<Halfedge> pushLoopAcrossSide(const std::vector<Halfedge>& loop, bool pushLeft)
        {
            std::vector<Halfedge> expanded;
            expanded.reserve(loop.size() * 2);
            for (Halfedge h : loop)
            {
                if (pushLeft)
                {
                    // Face on left of h=(u->v) has edges (u->v), (v->w), (w->u).
                    // Replacing (u->v) by (u->w) + (w->v) adds -partial(f).
                    Halfedge h1 = h.next();        // v -> w
                    Halfedge h2 = h1.next();       // w -> u
                    expanded.push_back(h2.twin()); // u -> w
                    expanded.push_back(h1.twin()); // w -> v
                }
                else
                {
                    // Face on right of h=(u->v) has edges h.twin()=(v->u), (u->w), (w->v).
                    // Replacing (u->v) by (u->w) + (w->v) adds +partial(f').
                    Halfedge ht = h.twin();
                    Halfedge h1 = ht.next(); // u -> w
                    Halfedge h2 = h1.next(); // w -> v
                    expanded.push_back(h1);
                    expanded.push_back(h2);
                }
            }
            return reduceClosedLoop(expanded);
        }

        // Push alternating edges across left/right faces for an additional homologous representative.
        std::vector<Halfedge> pushLoopAlternating(const std::vector<Halfedge>& loop, size_t phase)
        {
            std::vector<Halfedge> expanded;
            expanded.reserve(loop.size() * 2);
            for (size_t i = 0; i < loop.size(); ++i)
            {
                Halfedge h = loop[i];
                if (((i + phase) % 2) == 0)
                {
                    Halfedge h1 = h.next();
                    Halfedge h2 = h1.next();
                    expanded.push_back(h2.twin());
                    expanded.push_back(h1.twin());
                }
                else
                {
                    expanded.push_back(h);
                }
            }
            return reduceClosedLoop(expanded);
        }

        // Check if a closed halfedge loop is simple (no repeated vertices).
        bool isSimpleClosedLoop(const std::vector<Halfedge>& loop)
        {
            if (loop.size() < 3) return false;
            std::vector<size_t> verts;
            verts.reserve(loop.size());
            for (Halfedge h : loop) verts.push_back(h.tailVertex().getIndex());
            std::sort(verts.begin(), verts.end());
            return std::adjacent_find(verts.begin(), verts.end()) == verts.end();
        }

        // Push a single closed loop on A through vertexMapAtoB onto B with outlier jump bridging,
        // returning (period vector on B, total pushed geodesic length on B).
        std::pair<Eigen::VectorXi, double> pushLoopRobust(
            const std::vector<Halfedge>& loopA,
            const VertexData<Vertex>& vertexMapAtoB,
            const VertexData<size_t>& vIndB,
            const EdgeData<size_t>& eIndB,
            const CohomologyBasis& cohomB,
            ReusableMeshDijkstra& dijkB)
        {
            const int twoG = 2 * cohomB.genus;
            if (loopA.empty())
            {
                return {Eigen::VectorXi::Zero(twoG), 0.0};
            }

            // Collect mapped vertex sequence on B, removing consecutive duplicates
            std::vector<size_t> seq;
            seq.reserve(loopA.size());
            for (Halfedge heA : loopA)
            {
                const size_t wIdx = vIndB[vertexMapAtoB[heA.tailVertex()]];
                if (seq.empty() || seq.back() != wIdx)
                {
                    seq.push_back(wIdx);
                }
            }
            while (seq.size() > 1 && seq.back() == seq.front())
            {
                seq.pop_back();
            }
            if (seq.size() < 2)
            {
                return {Eigen::VectorXi::Zero(twoG), 0.0};
            }

            // Outlier bridging: only apply on loops with > 10 vertices so short 6-10 edge
            // sacral foramina never lose a rim vertex and collapse across the cut locus.
            if (seq.size() > 10)
            {
                const size_t maxRemovals = std::max<size_t>(1, seq.size() / 6);
                size_t removedCount = 0;
                for (int pass = 0; pass < 2 && seq.size() > 10 && removedCount < maxRemovals; ++pass)
                {
                    const size_t m = seq.size();
                    std::vector<double> stepD(m, 0.0);
                    for (size_t i = 0; i < m; ++i)
                    {
                        stepD[i] = dijkB.shortestDist(seq[i], seq[(i + 1) % m]);
                    }
                    std::vector<double> sortedD = stepD;
                    std::sort(sortedD.begin(), sortedD.end());
                    const double medD = sortedD[sortedD.size() / 2];
                    const double thresh = std::max(3.5 * medD, 4.5 * dijkB.meanEdgeLen);

                    std::vector<char> drop(m, 0);
                    bool anyDropped = false;
                    for (size_t i = 0; i < m && removedCount < maxRemovals; ++i)
                    {
                        const size_t prev = (i + m - 1) % m;
                        const size_t next = (i + 1) % m;
                        if (drop[prev] || drop[next]) continue;
                        const double dIn = stepD[prev];
                        const double dOut = stepD[i];
                        if (dIn > thresh && dOut > thresh)
                        {
                            const double dBridge = dijkB.shortestDist(seq[prev], seq[next]);
                            if (dBridge < 0.75 * (dIn + dOut) && dBridge < std::max(dIn, dOut))
                            {
                                drop[i] = 1;
                                ++removedCount;
                                anyDropped = true;
                            }
                        }
                    }
                    if (!anyDropped) break;
                    std::vector<size_t> nextSeq;
                    nextSeq.reserve(m);
                    for (size_t i = 0; i < m; ++i)
                    {
                        if (!drop[i] && (nextSeq.empty() || nextSeq.back() != seq[i]))
                        {
                            nextSeq.push_back(seq[i]);
                        }
                    }
                    while (nextSeq.size() > 1 && nextSeq.back() == nextSeq.front()) nextSeq.pop_back();
                    seq = std::move(nextSeq);
                }
            }

            if (seq.size() < 2)
            {
                return {Eigen::VectorXi::Zero(twoG), 0.0};
            }

            // Concatenate shortest edge paths along cyclic sequence
            std::vector<Halfedge> pushedLoop;
            std::vector<Halfedge> seg;
            double totalLen = 0.0;
            const size_t m = seq.size();
            for (size_t i = 0; i < m; ++i)
            {
                const size_t u = seq[i];
                const size_t v = seq[(i + 1) % m];
                if (u == v) continue;
                const double d = dijkB.shortestPath(u, v, seg);
                if (!std::isfinite(d) || seg.empty())
                {
                    throw std::runtime_error("pushLoopRobust: disconnected target mesh");
                }
                totalLen += d;
                pushedLoop.insert(pushedLoop.end(), seg.begin(), seg.end());
            }

            return {cohomB.evaluateCocycles(pushedLoop, eIndB), totalLen};
        }

        struct CandidatePeriod
        {
            Eigen::VectorXi vec;
            int votes = 0;
            double minLen = std::numeric_limits<double>::infinity();
            bool includesBase = false;
        };

        struct DirectionConsensus
        {
            Eigen::MatrixXi Phi;
            std::vector<std::vector<CandidatePeriod>> colCandidates;
            int unanimousCols = 0;
        };

        DirectionConsensus inferOneDirectionConsensus(
            ManifoldSurfaceMesh& meshA,
            IntrinsicGeometryInterface& geomA,
            const CohomologyBasis& cohomA,
            ManifoldSurfaceMesh& meshB,
            IntrinsicGeometryInterface& geomB,
            const CohomologyBasis& cohomB,
            const VertexData<Vertex>& vertexMapAtoB,
            int maxShiftLayers)
        {
            const int twoG = 2 * cohomA.genus;
            DirectionConsensus out;
            out.Phi = Eigen::MatrixXi::Zero(twoG, twoG);
            out.colCandidates.resize(static_cast<size_t>(twoG));
            if (twoG == 0) return out;

            geomA.requireVertexIndices();
            geomA.requireEdgeIndices();
            geomB.requireVertexIndices();
            geomB.requireEdgeIndices();
            geomB.requireEdgeLengths();

            ReusableMeshDijkstra dijkB;
            dijkB.init(meshB, geomB);

            for (int j = 0; j < twoG; ++j)
            {
                const auto& baseLoop = cohomA.loops[static_cast<size_t>(j)];
                const size_t maxLoopEdges = static_cast<size_t>(1.8 * static_cast<double>(baseLoop.size())) + 8;

                Eigen::VectorXi expectedClass = Eigen::VectorXi::Zero(twoG);
                expectedClass(j) = 1;

                // Collect valid, simple, localized homologous representatives of c_j on A
                std::vector<std::vector<Halfedge>> reps;
                reps.push_back(baseLoop);

                auto tryAddRep = [&](const std::vector<Halfedge>& cand) {
                    if (cand.empty() || cand.size() > maxLoopEdges) return;
                    if (!isSimpleClosedLoop(cand)) return;
                    if (cohomA.evaluateCocycles(cand, geomA.edgeIndices) != expectedClass) return;
                    for (const auto& existing : reps)
                    {
                        if (existing == cand) return;
                    }
                    reps.push_back(cand);
                };

                // Progressive left shifts and right shifts (bounded so loops don't cross neighboring foramina)
                std::vector<Halfedge> curLeft = baseLoop;
                std::vector<Halfedge> curRight = baseLoop;
                for (int layer = 1; layer <= maxShiftLayers; ++layer)
                {
                    if (!curLeft.empty() && curLeft.size() <= maxLoopEdges)
                    {
                        curLeft = pushLoopAcrossSide(curLeft, true);
                        tryAddRep(curLeft);
                    }
                    if (!curRight.empty() && curRight.size() <= maxLoopEdges)
                    {
                        curRight = pushLoopAcrossSide(curRight, false);
                        tryAddRep(curRight);
                    }
                }
                // Two alternating 1-ring pushes for clean local diversity
                tryAddRep(pushLoopAlternating(baseLoop, 0));
                tryAddRep(pushLoopAlternating(baseLoop, 1));

                // Push every representative and tally votes (shortest baseLoop gets weight 2)
                std::vector<CandidatePeriod> pool;
                int totalVoteWeight = 0;
                for (size_t r = 0; r < reps.size(); ++r)
                {
                    auto [per, plen] = pushLoopRobust(
                        reps[r], vertexMapAtoB, geomB.vertexIndices, geomB.edgeIndices, cohomB, dijkB);
                    const int vWeight = (r == 0) ? 2 : 1;
                    totalVoteWeight += vWeight;

                    bool merged = false;
                    for (auto& cp : pool)
                    {
                        if (cp.vec == per)
                        {
                            cp.votes += vWeight;
                            cp.minLen = std::min(cp.minLen, plen);
                            if (r == 0) cp.includesBase = true;
                            merged = true;
                            break;
                        }
                    }
                    if (!merged)
                    {
                        pool.push_back(CandidatePeriod{per, vWeight, plen, (r == 0)});
                    }
                }

                // Also add coordinate-wise median across all reps if distinct
                if (reps.size() >= 3 && pool.size() >= 2)
                {
                    Eigen::VectorXi medVec(twoG);
                    for (int k = 0; k < twoG; ++k)
                    {
                        std::vector<int> vals;
                        vals.reserve(static_cast<size_t>(totalVoteWeight));
                        for (const auto& cp : pool)
                        {
                            for (int c = 0; c < cp.votes; ++c) vals.push_back(cp.vec(k));
                        }
                        if (!vals.empty())
                        {
                            std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(vals.size() / 2), vals.end());
                            medVec(k) = vals[vals.size() / 2];
                        }
                        else
                        {
                            medVec(k) = 0;
                        }
                    }
                    bool exists = false;
                    for (const auto& cp : pool)
                    {
                        if (cp.vec == medVec) { exists = true; break; }
                    }
                    if (!exists)
                    {
                        pool.push_back(CandidatePeriod{medVec, 0, std::numeric_limits<double>::infinity(), false});
                    }
                }

                std::sort(pool.begin(), pool.end(), [](const CandidatePeriod& a, const CandidatePeriod& b) {
                    if (a.votes != b.votes) return a.votes > b.votes;
                    if (a.includesBase != b.includesBase) return a.includesBase;
                    return a.minLen < b.minLen;
                });

                if (pool[0].votes == totalVoteWeight)
                {
                    out.unanimousCols++;
                }

                out.Phi.col(j) = pool[0].vec;
                out.colCandidates[static_cast<size_t>(j)] = std::move(pool);
            }

            return out;
        }

        // Try repairing failing columns of Phi using runner-up candidates from multi-loop vote pools,
        // optionally guided by reverse consistency with PhiRevRef (PhiRevRef * Phi == I).
        int tryRepairColumnsFromPool(Eigen::MatrixXi& Phi,
                                     const std::vector<std::vector<CandidatePeriod>>& pools,
                                     const Eigen::MatrixXi& J_src,
                                     const Eigen::MatrixXi& J_dst,
                                     const Eigen::MatrixXi* PhiRevRef = nullptr)
        {
            const int twoG = static_cast<int>(Phi.cols());
            const Eigen::Matrix<int64_t, Eigen::Dynamic, Eigen::Dynamic> I64 =
                Eigen::Matrix<int64_t, Eigen::Dynamic, Eigen::Dynamic>::Identity(twoG, twoG);
            const Eigen::Matrix<int64_t, Eigen::Dynamic, Eigen::Dynamic> Jsrc64 = J_src.cast<int64_t>();
            const Eigen::Matrix<int64_t, Eigen::Dynamic, Eigen::Dynamic> Jdst64 = J_dst.cast<int64_t>();

            auto sympResidualNorm = [&](const Eigen::MatrixXi& M) -> int64_t {
                Eigen::Matrix<int64_t, Eigen::Dynamic, Eigen::Dynamic> M64 = M.cast<int64_t>();
                return (M64.transpose() * Jdst64 * M64 - Jsrc64).cwiseAbs().sum();
            };
            auto revResidualNorm = [&](const Eigen::MatrixXi& M) -> int64_t {
                if (PhiRevRef == nullptr || PhiRevRef->rows() != twoG) return 0;
                return (PhiRevRef->cast<int64_t>() * M.cast<int64_t>() - I64).cwiseAbs().sum();
            };

            int64_t curSymp = sympResidualNorm(Phi);
            int64_t curRev = revResidualNorm(Phi);
            if (curSymp == 0 && curRev == 0) return 0;

            Eigen::MatrixXi bestPhi = Phi;
            int64_t curScore = curSymp * 4 + curRev;

            for (int sweep = 0; sweep < 6 && (curSymp > 0 || curRev > 0); ++sweep)
            {
                bool improved = false;
                Eigen::Matrix<int64_t, Eigen::Dynamic, Eigen::Dynamic> M64 = bestPhi.cast<int64_t>();
                Eigen::Matrix<int64_t, Eigen::Dynamic, Eigen::Dynamic> R =
                    M64.transpose() * Jdst64 * M64 - Jsrc64;
                Eigen::Matrix<int64_t, Eigen::Dynamic, Eigen::Dynamic> Rrev =
                    Eigen::Matrix<int64_t, Eigen::Dynamic, Eigen::Dynamic>::Zero(twoG, twoG);
                if (PhiRevRef != nullptr && PhiRevRef->rows() == twoG)
                {
                    Rrev = PhiRevRef->cast<int64_t>() * M64 - I64;
                }

                std::vector<std::pair<int64_t, int>> badCols;
                for (int j = 0; j < twoG; ++j)
                {
                    int64_t colErr = 4 * (R.col(j).cwiseAbs().sum() + R.row(j).cwiseAbs().sum()) +
                                     Rrev.col(j).cwiseAbs().sum();
                    if (colErr > 0 && pools[static_cast<size_t>(j)].size() > 1)
                    {
                        badCols.emplace_back(colErr, j);
                    }
                }
                std::sort(badCols.begin(), badCols.end(), std::greater<>());

                for (auto [colErr, j] : badCols)
                {
                    (void)colErr;
                    Eigen::VectorXi savedCol = bestPhi.col(j);
                    int bestCand = -1;
                    int64_t bestCandScore = curScore;
                    for (size_t c = 0; c < pools[static_cast<size_t>(j)].size(); ++c)
                    {
                        bestPhi.col(j) = pools[static_cast<size_t>(j)][c].vec;
                        const int64_t se = sympResidualNorm(bestPhi);
                        const int64_t re = revResidualNorm(bestPhi);
                        const int64_t sc = se * 4 + re;
                        if (sc < bestCandScore)
                        {
                            bestCandScore = sc;
                            bestCand = static_cast<int>(c);
                        }
                    }
                    if (bestCand >= 0)
                    {
                        bestPhi.col(j) = pools[static_cast<size_t>(j)][static_cast<size_t>(bestCand)].vec;
                        curSymp = sympResidualNorm(bestPhi);
                        curRev = revResidualNorm(bestPhi);
                        curScore = bestCandScore;
                        improved = true;
                        if (curSymp == 0 && curRev == 0) break;
                    }
                    else
                    {
                        bestPhi.col(j) = savedCol;
                    }
                }
                if (!improved) break;
            }

            if (curSymp == 0)
            {
                int nRepaired = 0;
                for (int j = 0; j < twoG; ++j)
                {
                    if (bestPhi.col(j) != Phi.col(j)) ++nRepaired;
                }
                Phi = bestPhi;
                return nRepaired;
            }
            return 0;
        }

        // Bidirectional consensus solver with dual-derived cross-direction repair.
        PhiInferenceResult runBidirectionalConsensus(
            ManifoldSurfaceMesh& meshA,
            IntrinsicGeometryInterface& geomA,
            const CohomologyBasis& cohomA,
            ManifoldSurfaceMesh& meshB,
            IntrinsicGeometryInterface& geomB,
            const CohomologyBasis& cohomB,
            const VertexData<Vertex>& vertexMapAtoB,
            const VertexData<Vertex>& vertexMapBtoA,
            int maxShiftLayers)
        {
            if (cohomA.genus != cohomB.genus)
            {
                throw std::runtime_error("inferHomologyMapConsensus: genus mismatch");
            }
            PhiInferenceResult res;
            const int twoG = 2 * cohomA.genus;
            if (twoG == 0)
            {
                res.PhiAtoB = Eigen::MatrixXi::Zero(0, 0);
                res.PhiBtoA = Eigen::MatrixXi::Zero(0, 0);
                res.symplecticAtoB = true;
                res.symplecticBtoA = true;
                res.reverseConsistent = true;
                res.rawSymplecticAtoB = true;
                res.rawSymplecticBtoA = true;
                res.rawReverseConsistent = true;
                res.antiSymplecticAtoB = false; // no homology, hence no orientation evidence
                return res;
            }

            DirectionConsensus fwd = inferOneDirectionConsensus(
                meshA, geomA, cohomA, meshB, geomB, cohomB, vertexMapAtoB, maxShiftLayers);
            DirectionConsensus bwd = inferOneDirectionConsensus(
                meshB, geomB, cohomB, meshA, geomA, cohomA, vertexMapBtoA, maxShiftLayers);

            res.PhiAtoB = fwd.Phi;
            res.PhiBtoA = bwd.Phi;
            res.unanimousColsAtoB = fwd.unanimousCols;
            res.unanimousColsBtoA = bwd.unanimousCols;

            // Raw evidence: computed from the top-vote matrices alone, BEFORE any dual-candidate
            // injection, repair or cross-direction fallback below. Read-only; nothing after this
            // point depends on these four flags.
            res.rawSymplecticAtoB = CohomologyBasis::isSymplectic(fwd.Phi, cohomA.J, cohomB.J);
            res.rawSymplecticBtoA = CohomologyBasis::isSymplectic(bwd.Phi, cohomB.J, cohomA.J);
            res.rawReverseConsistent = checkExactIntegerIdentityProduct(bwd.Phi, fwd.Phi);
            res.antiSymplecticAtoB = CohomologyBasis::isAntiSymplectic(fwd.Phi, cohomA.J, cohomB.J);

            // Inject dual-derived cross-direction candidates into each column's vote pool:
            //   Phi_AtoB_from_B = -cupB * Phi_BtoA^T * J_A
            //   Phi_BtoA_from_A = -cupA * Phi_AtoB^T * J_B
            const Eigen::MatrixXi dualCandAtoB =
                ((-cohomB.cupMatrix.cast<int64_t>()) * bwd.Phi.cast<int64_t>().transpose() * cohomA.J.cast<int64_t>()).cast<int>();
            const Eigen::MatrixXi dualCandBtoA =
                ((-cohomA.cupMatrix.cast<int64_t>()) * fwd.Phi.cast<int64_t>().transpose() * cohomB.J.cast<int64_t>()).cast<int>();

            auto injectCandidate = [](std::vector<std::vector<CandidatePeriod>>& pools, const Eigen::MatrixXi& dualM) {
                for (int j = 0; j < dualM.cols(); ++j)
                {
                    auto& pool = pools[static_cast<size_t>(j)];
                    bool exists = false;
                    for (const auto& cp : pool)
                    {
                        if (cp.vec == dualM.col(j)) { exists = true; break; }
                    }
                    if (!exists)
                    {
                        pool.push_back(CandidatePeriod{dualM.col(j), 1, std::numeric_limits<double>::infinity(), false});
                    }
                }
            };
            injectCandidate(fwd.colCandidates, dualCandAtoB);
            injectCandidate(bwd.colCandidates, dualCandBtoA);

            res.symplecticAtoB = CohomologyBasis::isSymplectic(res.PhiAtoB, cohomA.J, cohomB.J);
            res.symplecticBtoA = CohomologyBasis::isSymplectic(res.PhiBtoA, cohomB.J, cohomA.J);
            res.reverseConsistent = checkExactIntegerIdentityProduct(res.PhiBtoA, res.PhiAtoB);

            // Helper: score a symplectic pair (P_AB, P_BA) symmetrically by total multi-representative
            // consensus votes across both directions, preferring minimal L1 norm (untwisted EW basis).
            auto scoreCandidatePair = [&](const Eigen::MatrixXi& P_AB, const Eigen::MatrixXi& P_BA)
                -> std::pair<int, int64_t> {
                int totalVotes = 0;
                for (int j = 0; j < twoG; ++j)
                {
                    for (const auto& cp : fwd.colCandidates[static_cast<size_t>(j)])
                    {
                        if (cp.vec == P_AB.col(j)) { totalVotes += cp.votes; break; }
                    }
                    for (const auto& cp : bwd.colCandidates[static_cast<size_t>(j)])
                    {
                        if (cp.vec == P_BA.col(j)) { totalVotes += cp.votes; break; }
                    }
                }
                const int64_t totalL1 = P_AB.cast<int64_t>().cwiseAbs().sum() +
                                        P_BA.cast<int64_t>().cwiseAbs().sum();
                return {totalVotes, totalL1};
            };

            // Step 1: If neither direction is symplectic yet, repair each for symplecticity independently
            // first so a broken non-symplectic matrix never pulls the other direction off Sp(2g, Z).
            if (!res.symplecticAtoB && !res.symplecticBtoA)
            {
                res.repairedColsAtoB += tryRepairColumnsFromPool(
                    res.PhiAtoB, fwd.colCandidates, cohomA.J, cohomB.J, nullptr);
                res.symplecticAtoB = CohomologyBasis::isSymplectic(res.PhiAtoB, cohomA.J, cohomB.J);

                res.repairedColsBtoA += tryRepairColumnsFromPool(
                    res.PhiBtoA, bwd.colCandidates, cohomB.J, cohomA.J, nullptr);
                res.symplecticBtoA = CohomologyBasis::isSymplectic(res.PhiBtoA, cohomB.J, cohomA.J);

                // Refresh cross-direction dual candidates if either became symplectic
                if (res.symplecticBtoA)
                {
                    const Eigen::MatrixXi freshDualAB =
                        ((-cohomB.cupMatrix.cast<int64_t>()) * res.PhiBtoA.cast<int64_t>().transpose() * cohomA.J.cast<int64_t>()).cast<int>();
                    injectCandidate(fwd.colCandidates, freshDualAB);
                }
                if (res.symplecticAtoB)
                {
                    const Eigen::MatrixXi freshDualBA =
                        ((-cohomA.cupMatrix.cast<int64_t>()) * res.PhiAtoB.cast<int64_t>().transpose() * cohomB.J.cast<int64_t>()).cast<int>();
                    injectCandidate(bwd.colCandidates, freshDualBA);
                }
            }

            res.reverseConsistent = checkExactIntegerIdentityProduct(res.PhiBtoA, res.PhiAtoB);

            // Step 2: Symmetric repair preserving whichever direction is already symplectic (or better supported).
            if (res.symplecticAtoB && !res.symplecticBtoA)
            {
                // A->B is valid symplectic, B->A is broken: repair B->A against A->B ONLY.
                res.repairedColsBtoA += tryRepairColumnsFromPool(
                    res.PhiBtoA, bwd.colCandidates, cohomB.J, cohomA.J, &res.PhiAtoB);
                res.symplecticBtoA = CohomologyBasis::isSymplectic(res.PhiBtoA, cohomB.J, cohomA.J);
            }
            else if (!res.symplecticAtoB && res.symplecticBtoA)
            {
                // B->A is valid symplectic, A->B is broken: repair A->B against B->A ONLY.
                res.repairedColsAtoB += tryRepairColumnsFromPool(
                    res.PhiAtoB, fwd.colCandidates, cohomA.J, cohomB.J, &res.PhiBtoA);
                res.symplecticAtoB = CohomologyBasis::isSymplectic(res.PhiAtoB, cohomA.J, cohomB.J);
            }
            else if (res.symplecticAtoB && res.symplecticBtoA && !res.reverseConsistent)
            {
                // Both directions are valid symplectic matrices differing by Dehn twist(s).
                // Compare both complete symplectic pairs symmetrically: prefer strictly smaller L1
                // if votes are within 1, or higher total combined votes when clearly separated;
                // specifically, a spurious Dehn twist inflates L1 substantially while keeping similar votes.
                const Eigen::MatrixXi invFromA =
                    ((-cohomA.cupMatrix.cast<int64_t>()) * res.PhiAtoB.cast<int64_t>().transpose() * cohomB.J.cast<int64_t>()).cast<int>();
                const Eigen::MatrixXi invFromB =
                    ((-cohomB.cupMatrix.cast<int64_t>()) * res.PhiBtoA.cast<int64_t>().transpose() * cohomA.J.cast<int64_t>()).cast<int>();

                auto [votesA, l1A] = scoreCandidatePair(res.PhiAtoB, invFromA);
                auto [votesB, l1B] = scoreCandidatePair(invFromB, res.PhiBtoA);

                bool keepA = false;
                if (l1A != l1B && std::abs(votesA - votesB) <= 2)
                {
                    keepA = (l1A < l1B);
                }
                else if (votesA != votesB)
                {
                    keepA = (votesA > votesB);
                }
                else
                {
                    keepA = (l1A <= l1B);
                }

                if (keepA)
                {
                    injectCandidate(bwd.colCandidates, invFromA);
                    res.repairedColsBtoA += tryRepairColumnsFromPool(
                        res.PhiBtoA, bwd.colCandidates, cohomB.J, cohomA.J, &res.PhiAtoB);
                    res.symplecticBtoA = CohomologyBasis::isSymplectic(res.PhiBtoA, cohomB.J, cohomA.J);
                }
                else
                {
                    injectCandidate(fwd.colCandidates, invFromB);
                    res.repairedColsAtoB += tryRepairColumnsFromPool(
                        res.PhiAtoB, fwd.colCandidates, cohomA.J, cohomB.J, &res.PhiBtoA);
                    res.symplecticAtoB = CohomologyBasis::isSymplectic(res.PhiAtoB, cohomA.J, cohomB.J);
                }
            }
            else if (!res.symplecticAtoB && !res.symplecticBtoA)
            {
                // Fallback joint repair if both directions still failed symplecticity
                res.repairedColsAtoB += tryRepairColumnsFromPool(
                    res.PhiAtoB, fwd.colCandidates, cohomA.J, cohomB.J, &bwd.Phi);
                res.symplecticAtoB = CohomologyBasis::isSymplectic(res.PhiAtoB, cohomA.J, cohomB.J);
                res.repairedColsBtoA += tryRepairColumnsFromPool(
                    res.PhiBtoA, bwd.colCandidates, cohomB.J, cohomA.J, &res.PhiAtoB);
                res.symplecticBtoA = CohomologyBasis::isSymplectic(res.PhiBtoA, cohomB.J, cohomA.J);
            }

            // Final cross-direction fallback if one direction is exact symplectic and matches majority of columns
            if (!res.symplecticAtoB && res.symplecticBtoA)
            {
                Eigen::MatrixXi candAtoB =
                    ((-cohomB.cupMatrix.cast<int64_t>()) * res.PhiBtoA.cast<int64_t>().transpose() * cohomA.J.cast<int64_t>()).cast<int>();
                if (CohomologyBasis::isSymplectic(candAtoB, cohomA.J, cohomB.J) &&
                    checkExactIntegerIdentityProduct(res.PhiBtoA, candAtoB))
                {
                    int matchingCols = 0;
                    for (int j = 0; j < twoG; ++j)
                        if (candAtoB.col(j) == res.PhiAtoB.col(j)) ++matchingCols;
                    if (matchingCols * 2 >= twoG)
                    {
                        res.repairedColsAtoB = twoG - matchingCols;
                        res.PhiAtoB = candAtoB;
                        res.symplecticAtoB = true;
                    }
                }
            }
            else if (res.symplecticAtoB && !res.symplecticBtoA)
            {
                Eigen::MatrixXi candBtoA =
                    ((-cohomA.cupMatrix.cast<int64_t>()) * res.PhiAtoB.cast<int64_t>().transpose() * cohomB.J.cast<int64_t>()).cast<int>();
                if (CohomologyBasis::isSymplectic(candBtoA, cohomB.J, cohomA.J) &&
                    checkExactIntegerIdentityProduct(candBtoA, res.PhiAtoB))
                {
                    int matchingCols = 0;
                    for (int j = 0; j < twoG; ++j)
                        if (candBtoA.col(j) == res.PhiBtoA.col(j)) ++matchingCols;
                    if (matchingCols * 2 >= twoG)
                    {
                        res.repairedColsBtoA = twoG - matchingCols;
                        res.PhiBtoA = candBtoA;
                        res.symplecticBtoA = true;
                    }
                }
            }

            res.reverseConsistent = checkExactIntegerIdentityProduct(res.PhiBtoA, res.PhiAtoB);
            return res;
        }
    } // namespace

    Eigen::MatrixXi CohomologyBasis::invertUnimodularIntegerMatrix(const Eigen::MatrixXi& C)
    {
        const Eigen::Index n = C.rows();
        if (n == 0 || C.cols() != n)
        {
            throw std::runtime_error("invertUnimodularIntegerMatrix: expected non-empty square matrix");
        }

        // Fast path: FullPivLU in double + rounding + exact int64 identity check C * inv == I
        Eigen::FullPivLU<Eigen::MatrixXd> lu(C.cast<double>());
        if (lu.isInvertible())
        {
            const Eigen::MatrixXd invD = lu.inverse();
            if (invD.allFinite())
            {
                Eigen::MatrixXi invI(n, n);
                bool finiteRound = true;
                for (Eigen::Index r = 0; r < n; ++r)
                {
                    for (Eigen::Index c = 0; c < n; ++c)
                    {
                        const long long rounded = std::llround(invD(r, c));
                        if (std::abs(static_cast<double>(rounded) - invD(r, c)) > 1e-3 ||
                            rounded > std::numeric_limits<int>::max() ||
                            rounded < std::numeric_limits<int>::min())
                        {
                            finiteRound = false;
                            break;
                        }
                        invI(r, c) = static_cast<int>(rounded);
                    }
                    if (!finiteRound) break;
                }
                if (finiteRound && checkExactIntegerIdentityProduct(C, invI))
                {
                    return invI;
                }
            }
        }

        // Exact fallback: fraction-free Bareiss Gauss-Jordan elimination in __int128
        Eigen::MatrixXi invExact = invertUnimodularBareiss(C);
        if (!checkExactIntegerIdentityProduct(C, invExact))
        {
            throw std::runtime_error("invertUnimodularIntegerMatrix: exact Bareiss verification failed");
        }
        return invExact;
    }

    void CohomologyBasis::build(ManifoldSurfaceMesh& mesh,
                                IntrinsicGeometryInterface& geom,
                                double minCotanWeight)
    {
        if (mesh.nBoundaryLoops() != 0)
        {
            throw std::runtime_error("CohomologyBasis: only closed meshes (zero boundary loops) are supported");
        }
        if (mesh.nConnectedComponents() != 1)
        {
            throw std::runtime_error("CohomologyBasis: mesh must have a single connected component");
        }

        genus = mesh.genus();
        nV = mesh.nVertices();
        nE = mesh.nEdges();
        nF = mesh.nFaces();
        rootVertexIndex = 0;

        generatorEdges.clear();
        generatorEdgeEndpoints.clear();
        loops.clear();
        loopLengths.clear();

        const int twoG = 2 * genus;
        loopChains = Eigen::MatrixXi::Zero(static_cast<Eigen::Index>(nE), twoG);
        integerCocycles = Eigen::MatrixXi::Zero(static_cast<Eigen::Index>(nE), twoG);
        cupMatrix = Eigen::MatrixXi::Zero(twoG, twoG);
        J = Eigen::MatrixXi::Zero(twoG, twoG);
        harmonicForms = DenseMatrix<double>::Zero(static_cast<Eigen::Index>(nE), twoG);
        vertexPotentials = DenseMatrix<double>::Zero(static_cast<Eigen::Index>(nV), twoG);

        if (genus == 0)
        {
            return;
        }

        geom.requireDECOperators();
        geom.requireEdgeCotanWeights();
        geom.requireEdgeLengths();
        geom.requireVertexIndices();
        geom.requireEdgeIndices();
        geom.requireFaceIndices();

        // 1. Erickson-Whittlesey Step 1: pick a deterministic intrinsic central root vertex
        // (geodesic midpoint of a 2-sweep approximate diameter path) and build Dijkstra shortest-path tree T.
        {
            DijkstraResult sweep1 = runIntrinsicDijkstra(mesh, geom, 0);
            const size_t vA = sweep1.farthestIdx;
            DijkstraResult sweep2 = runIntrinsicDijkstra(mesh, geom, vA);
            const size_t vB = sweep2.farthestIdx;
            const double halfDiam = 0.5 * sweep2.dist[vB];

            size_t bestRoot = vA;
            double bestDiff = std::numeric_limits<double>::infinity();
            size_t cur = vB;
            size_t guard = 0;
            while (guard <= nV)
            {
                const double diff = std::abs(sweep2.dist[cur] - halfDiam);
                if (diff < bestDiff)
                {
                    bestDiff = diff;
                    bestRoot = cur;
                }
                if (cur == vA) break;
                cur = sweep2.parent[cur];
                ++guard;
            }
            rootVertexIndex = bestRoot;
        }

        DijkstraResult treeT = runIntrinsicDijkstra(mesh, geom, rootVertexIndex);

        EdgeData<char> inPrimalTree(mesh, 0);
        size_t primalTreeEdges = 0;
        for (size_t i = 0; i < nV; ++i)
        {
            if (!std::isfinite(treeT.dist[i]))
            {
                throw std::runtime_error("CohomologyBasis: Dijkstra primal tree did not span all vertices");
            }
            if (i != rootVertexIndex)
            {
                inPrimalTree[treeT.parentHe[i].edge()] = 1;
                ++primalTreeEdges;
            }
        }
        if (primalTreeEdges != nV - 1)
        {
            throw std::runtime_error("CohomologyBasis: unexpected primal tree edge count");
        }

        // 2. Erickson-Whittlesey Step 2: sort non-T edges descending by cycle weight
        //    w(e) = d_T(u) + d_T(v) + l(e) and build maximum-weight dual spanning tree T* via Union-Find.
        struct NonTreeEdge
        {
            Edge edge;
            size_t edgeIdx;
            double cycleWeight;
        };
        std::vector<NonTreeEdge> nonTreeEdges;
        nonTreeEdges.reserve(nE - primalTreeEdges);

        for (Edge e : mesh.edges())
        {
            if (inPrimalTree[e]) continue;
            Halfedge he = e.halfedge();
            const size_t uIdx = geom.vertexIndices[he.tailVertex()];
            const size_t vIdx = geom.vertexIndices[he.tipVertex()];
            double len = geom.edgeLengths[e];
            if (!std::isfinite(len) || len < 1e-12) len = 1e-12;
            const double weight = treeT.dist[uIdx] + treeT.dist[vIdx] + len;
            nonTreeEdges.push_back(NonTreeEdge{e, geom.edgeIndices[e], weight});
        }

        // Descending cycle weight for max-weight dual tree T* (tie-break deterministically by edgeIdx)
        std::sort(nonTreeEdges.begin(), nonTreeEdges.end(), [](const NonTreeEdge& a, const NonTreeEdge& b) {
            if (a.cycleWeight != b.cycleWeight) return a.cycleWeight > b.cycleWeight;
            return a.edgeIdx < b.edgeIdx;
        });

        EdgeData<char> inDualTree(mesh, 0);
        DisjointSet dsu(nF);
        size_t dualTreeEdges = 0;
        std::vector<NonTreeEdge> genCandidates;
        genCandidates.reserve(static_cast<size_t>(twoG));

        for (const auto& item : nonTreeEdges)
        {
            Halfedge he = item.edge.halfedge();
            const size_t f0 = geom.faceIndices[he.face()];
            const size_t f1 = geom.faceIndices[he.twin().face()];
            if (dsu.unite(f0, f1))
            {
                inDualTree[item.edge] = 1;
                ++dualTreeEdges;
            }
            else
            {
                genCandidates.push_back(item);
            }
        }
        if (dualTreeEdges != nF - 1)
        {
            throw std::runtime_error("CohomologyBasis: maximum-weight dual spanning tree did not span all faces");
        }
        if (static_cast<int>(genCandidates.size()) != twoG)
        {
            throw std::runtime_error("CohomologyBasis: expected 2g=" + std::to_string(twoG) +
                                     " generator edges, found " + std::to_string(genCandidates.size()));
        }

        // Sort generator edges ascending by cycle weight (shortest localized loops first)
        std::sort(genCandidates.begin(), genCandidates.end(), [](const NonTreeEdge& a, const NonTreeEdge& b) {
            if (a.cycleWeight != b.cycleWeight) return a.cycleWeight < b.cycleWeight;
            return a.edgeIdx < b.edgeIdx;
        });
        generatorEdges.reserve(static_cast<size_t>(twoG));
        for (const auto& gc : genCandidates)
        {
            generatorEdges.push_back(gc.edge);
        }

        // Root T* via BFS on dual tree edges to obtain fParent, fParentHe, fDepth for exact cocycle flow
        FaceData<char> fVisited(mesh, 0);
        FaceData<Face> fParent(mesh, Face());
        FaceData<Halfedge> fParentHe(mesh, Halfedge()); // lies on f, twin lies on fParent[f]
        FaceData<int> fDepth(mesh, 0);

        Face fRoot = mesh.face(0);
        fVisited[fRoot] = 1;
        fParent[fRoot] = fRoot;
        std::queue<Face> fq;
        fq.push(fRoot);
        size_t fCount = 0;
        while (!fq.empty())
        {
            Face cur = fq.front();
            fq.pop();
            ++fCount;
            for (Halfedge he : cur.adjacentHalfedges())
            {
                if (!inDualTree[he.edge()]) continue;
                Face nb = he.twin().face();
                if (!fVisited[nb])
                {
                    fVisited[nb] = 1;
                    fParent[nb] = cur;
                    fParentHe[nb] = he.twin(); // lies on nb, twin lies on cur
                    fDepth[nb] = fDepth[cur] + 1;
                    fq.push(nb);
                }
            }
        }
        if (fCount != nF)
        {
            throw std::runtime_error("CohomologyBasis: dual tree BFS did not reach all faces");
        }

        // 4. Construct localized primal basis loops c_k (trimmed at LCA in T) and dual integer 1-cocycles n_k
        loops.resize(static_cast<size_t>(twoG));
        loopLengths.resize(static_cast<size_t>(twoG), 0.0);
        generatorEdgeEndpoints.resize(static_cast<size_t>(twoG));

        for (int k = 0; k < twoG; ++k)
        {
            Edge ek = generatorEdges[static_cast<size_t>(k)];
            Halfedge hk = ek.halfedge(); // u_k -> v_k
            const size_t uIdx = geom.vertexIndices[hk.tailVertex()];
            const size_t vIdx = geom.vertexIndices[hk.tipVertex()];
            generatorEdgeEndpoints[static_cast<size_t>(k)] = {uIdx, vIdx}; // recorded for basisFingerprint()

            // Primal simple loop c_k: hk (u_k -> v_k), then simple tree path in T from v_k back to u_k via LCA
            std::vector<Halfedge> upFromV;
            std::vector<Halfedge> downToU;
            size_t a = vIdx;
            size_t b = uIdx;
            while (treeT.depth[a] > treeT.depth[b])
            {
                upFromV.push_back(treeT.parentHe[a]); // a -> parent(a)
                a = treeT.parent[a];
            }
            while (treeT.depth[b] > treeT.depth[a])
            {
                downToU.push_back(treeT.parentHe[b].twin()); // parent(b) -> b
                b = treeT.parent[b];
            }
            while (a != b)
            {
                upFromV.push_back(treeT.parentHe[a]);
                a = treeT.parent[a];
                downToU.push_back(treeT.parentHe[b].twin());
                b = treeT.parent[b];
            }
            std::reverse(downToU.begin(), downToU.end());

            auto& loop = loops[static_cast<size_t>(k)];
            loop.reserve(1 + upFromV.size() + downToU.size());
            loop.push_back(hk);
            loop.insert(loop.end(), upFromV.begin(), upFromV.end());
            loop.insert(loop.end(), downToU.begin(), downToU.end());

            double totalLen = 0.0;
            for (Halfedge he : loop)
            {
                const Eigen::Index eIdx = static_cast<Eigen::Index>(geom.edgeIndices[he.edge()]);
                const int s = (he == he.edge().halfedge()) ? 1 : -1;
                loopChains(eIdx, k) += s;
                totalLen += geom.edgeLengths[he.edge()];
            }
            loopLengths[static_cast<size_t>(k)] = totalLen;

            // Dual integer 1-cocycle n_k supported on T* \cup {e_k}
            const Eigen::Index ekIdx = static_cast<Eigen::Index>(geom.edgeIndices[ek]);
            integerCocycles(ekIdx, k) = 1;

            Face fa = hk.face();        // fLeft
            Face fb = hk.twin().face(); // fRight

            auto sendDualFlow = [&](Halfedge heFromSrcToDst) {
                const Eigen::Index eIdx = static_cast<Eigen::Index>(geom.edgeIndices[heFromSrcToDst.edge()]);
                const int s = (heFromSrcToDst == heFromSrcToDst.edge().halfedge()) ? 1 : -1;
                integerCocycles(eIdx, k) += -s;
            };

            while (fDepth[fa] > fDepth[fb])
            {
                sendDualFlow(fParentHe[fa]); // fa -> fParent[fa]
                fa = fParent[fa];
            }
            while (fDepth[fb] > fDepth[fa])
            {
                sendDualFlow(fParentHe[fb].twin()); // fParent[fb] -> fb
                fb = fParent[fb];
            }
            while (fa != fb)
            {
                sendDualFlow(fParentHe[fa]);
                fa = fParent[fa];
                sendDualFlow(fParentHe[fb].twin());
                fb = fParent[fb];
            }
        }

        // Verify exact algebraic invariants of {c_k}, {n_k}
        const Eigen::MatrixXi pairing = integerCocycles.transpose() * loopChains;
        if (pairing != Eigen::MatrixXi::Identity(twoG, twoG))
        {
            throw std::runtime_error("CohomologyBasis: duality check <n_j, c_k> = delta_jk failed");
        }
        const double d1nErr = (geom.d1 * integerCocycles.cast<double>()).lpNorm<Eigen::Infinity>();
        if (d1nErr > 1e-12)
        {
            throw std::runtime_error("CohomologyBasis: cocycle closure check d1 * n_k = 0 failed (err=" +
                                     std::to_string(d1nErr) + ")");
        }

        // 5. Fast exact integer cup-product matrix C_{jk} = int_M W(n_j) ^ W(n_k)
        // Collect only nonzero cocycles per face so large g (e.g. g=22) stays O(F * nnz_per_face^2).
        Eigen::Matrix<int64_t, Eigen::Dynamic, Eigen::Dynamic> twoC =
            Eigen::Matrix<int64_t, Eigen::Dynamic, Eigen::Dynamic>::Zero(twoG, twoG);

        struct NonZeroFaceEntry
        {
            int k;
            int64_t v0;
            int64_t v2;
        };
        std::vector<NonZeroFaceEntry> nzEntries;
        nzEntries.reserve(static_cast<size_t>(twoG));

        for (Face f : mesh.faces())
        {
            Halfedge h0 = f.halfedge();
            Halfedge h1 = h0.next();
            Halfedge h2 = h1.next();

            const Eigen::Index e0 = static_cast<Eigen::Index>(geom.edgeIndices[h0.edge()]);
            const Eigen::Index e2 = static_cast<Eigen::Index>(geom.edgeIndices[h2.edge()]);
            const int64_t s0 = (h0 == h0.edge().halfedge()) ? 1LL : -1LL;
            const int64_t s2 = (h2 == h2.edge().halfedge()) ? 1LL : -1LL;

            nzEntries.clear();
            for (int k = 0; k < twoG; ++k)
            {
                const int64_t a0 = s0 * static_cast<int64_t>(integerCocycles(e0, k));
                const int64_t a2 = s2 * static_cast<int64_t>(integerCocycles(e2, k));
                if (a0 != 0 || a2 != 0)
                {
                    nzEntries.push_back(NonZeroFaceEntry{k, a0, a2});
                }
            }
            for (const auto& aj : nzEntries)
            {
                for (const auto& bk : nzEntries)
                {
                    twoC(aj.k, bk.k) += aj.v2 * bk.v0 - aj.v0 * bk.v2;
                }
            }
        }

        for (int j = 0; j < twoG; ++j)
        {
            for (int k = 0; k < twoG; ++k)
            {
                if ((twoC(j, k) % 2) != 0)
                {
                    throw std::runtime_error("CohomologyBasis: non-integer cup product entry");
                }
                cupMatrix(j, k) = static_cast<int>(twoC(j, k) / 2);
            }
        }

        if (cupMatrix != -cupMatrix.transpose())
        {
            throw std::runtime_error("CohomologyBasis: cup product matrix is not skew-symmetric");
        }

        // Exact unimodular integer inversion J = -C^{-1} (FullPivLU + exact int64 verification + Bareiss fallback)
        const Eigen::MatrixXi invC = invertUnimodularIntegerMatrix(cupMatrix);
        J = -invC;
        if (J != -J.transpose() || !checkExactIntegerIdentityProduct(cupMatrix, -J))
        {
            throw std::runtime_error("CohomologyBasis: exact integer inversion J = -C^{-1} failed");
        }

        // 6. Discrete harmonic 1-forms eta_k = n_k + d0 * theta_k via pinned cotan Laplacian
        star1Weights.resize(static_cast<Eigen::Index>(nE));
        for (Edge e : mesh.edges())
        {
            const Eigen::Index iE = static_cast<Eigen::Index>(geom.edgeIndices[e]);
            double w = geom.edgeCotanWeights[e];
            if (!std::isfinite(w) || w < minCotanWeight)
            {
                w = minCotanWeight;
            }
            star1Weights(iE) = w;
        }

        SparseMatrix<double> L = geom.d0.transpose() * star1Weights.asDiagonal() * geom.d0;

        // Symmetrically pin vertex 0 (theta_k(0) = 0)
        std::vector<Eigen::Triplet<double>> triplets;
        triplets.reserve(static_cast<size_t>(L.nonZeros()) + 1);
        triplets.emplace_back(0, 0, 1.0);
        for (int col = 0; col < L.outerSize(); ++col)
        {
            for (SparseMatrix<double>::InnerIterator it(L, col); it; ++it)
            {
                if (it.row() == 0 || it.col() == 0) continue;
                triplets.emplace_back(it.row(), it.col(), it.value());
            }
        }

        SparseMatrix<double> Lpinned(static_cast<Eigen::Index>(nV), static_cast<Eigen::Index>(nV));
        Lpinned.setFromTriplets(triplets.begin(), triplets.end());
        Lpinned.makeCompressed();

        PositiveDefiniteSolver<double> lapSolver(Lpinned);

        for (int k = 0; k < twoG; ++k)
        {
            Vector<double> nk = integerCocycles.col(k).cast<double>();
            Vector<double> rhs = -(geom.d0.transpose() * star1Weights.cwiseProduct(nk));
            rhs(0) = 0.0;

            Vector<double> theta = lapSolver.solve(rhs);
            Vector<double> eta = nk + geom.d0 * theta;

            vertexPotentials.col(k) = theta;
            harmonicForms.col(k) = eta;
        }
    }

    Eigen::VectorXi CohomologyBasis::evaluateCocycles(
        const std::vector<Halfedge>& closedLoop,
        const EdgeData<size_t>& eInd) const
    {
        const int twoG = 2 * genus;
        Eigen::VectorXi periods = Eigen::VectorXi::Zero(twoG);
        for (Halfedge he : closedLoop)
        {
            const Eigen::Index iE = static_cast<Eigen::Index>(eInd[he.edge()]);
            const int s = (he == he.edge().halfedge()) ? 1 : -1;
            periods.noalias() += s * integerCocycles.row(iE).transpose();
        }
        return periods;
    }

    Eigen::MatrixXi CohomologyBasis::inferHomologyMapFromVertexMap(
        ManifoldSurfaceMesh& meshA,
        const CohomologyBasis& cohomA,
        ManifoldSurfaceMesh& meshB,
        IntrinsicGeometryInterface& geomB,
        const CohomologyBasis& cohomB,
        const VertexData<Vertex>& vertexMapAtoB)
    {
        (void)meshA;
        if (cohomA.genus != cohomB.genus)
        {
            throw std::runtime_error("inferHomologyMapFromVertexMap: genus mismatch");
        }
        const int twoG = 2 * cohomA.genus;
        Eigen::MatrixXi Phi = Eigen::MatrixXi::Zero(twoG, twoG);
        if (twoG == 0) return Phi;

        geomB.requireVertexIndices();
        geomB.requireEdgeIndices();
        geomB.requireEdgeLengths();

        ReusableMeshDijkstra dijkB;
        dijkB.init(meshB, geomB);

        std::vector<Halfedge> pushedLoopB;
        std::vector<Halfedge> seg;

        for (int j = 0; j < twoG; ++j)
        {
            const auto& loopA = cohomA.loops[static_cast<size_t>(j)];
            pushedLoopB.clear();

            for (Halfedge heA : loopA)
            {
                const size_t uB = geomB.vertexIndices[vertexMapAtoB[heA.tailVertex()]];
                const size_t vB = geomB.vertexIndices[vertexMapAtoB[heA.tipVertex()]];
                if (uB == vB) continue;

                const double d = dijkB.shortestPath(uB, vB, seg);
                if (!std::isfinite(d) || seg.empty())
                {
                    throw std::runtime_error("inferHomologyMapFromVertexMap: disconnected target mesh");
                }
                pushedLoopB.insert(pushedLoopB.end(), seg.begin(), seg.end());
            }

            Phi.col(j) = cohomB.evaluateCocycles(pushedLoopB, geomB.edgeIndices);
        }

        return Phi;
    }

    Eigen::MatrixXi CohomologyBasis::inferHomologyMapConsensusOneWay(
        ManifoldSurfaceMesh& meshA,
        IntrinsicGeometryInterface& geomA,
        const CohomologyBasis& cohomA,
        ManifoldSurfaceMesh& meshB,
        IntrinsicGeometryInterface& geomB,
        const CohomologyBasis& cohomB,
        const VertexData<Vertex>& vertexMapAtoB,
        int maxShiftLayers)
    {
        if (cohomA.genus != cohomB.genus)
        {
            throw std::runtime_error("inferHomologyMapConsensusOneWay: genus mismatch");
        }
        const int twoG = 2 * cohomA.genus;
        if (twoG == 0) return Eigen::MatrixXi::Zero(0, 0);

        DirectionConsensus fwd = inferOneDirectionConsensus(
            meshA, geomA, cohomA, meshB, geomB, cohomB, vertexMapAtoB, maxShiftLayers);
        Eigen::MatrixXi Phi = fwd.Phi;
        if (!isSymplectic(Phi, cohomA.J, cohomB.J))
        {
            tryRepairColumnsFromPool(Phi, fwd.colCandidates, cohomA.J, cohomB.J);
        }
        return Phi;
    }

    PhiInferenceResult CohomologyBasis::inferHomologyMapConsensus(
        ManifoldSurfaceMesh& meshA,
        IntrinsicGeometryInterface& geomA,
        const CohomologyBasis& cohomA,
        ManifoldSurfaceMesh& meshB,
        IntrinsicGeometryInterface& geomB,
        const CohomologyBasis& cohomB,
        const VertexData<Vertex>& vertexMapAtoB,
        const VertexData<Vertex>& vertexMapBtoA,
        int maxShiftLayers)
    {
        return runBidirectionalConsensus(
            meshA, geomA, cohomA, meshB, geomB, cohomB,
            vertexMapAtoB, vertexMapBtoA, maxShiftLayers);
    }

    bool CohomologyBasis::isSymplectic(const Eigen::MatrixXi& Phi,
                                       const Eigen::MatrixXi& J_A,
                                       const Eigen::MatrixXi& J_B)
    {
        if (Phi.rows() != J_B.rows() || Phi.cols() != J_A.rows()) return false;
        Eigen::Matrix<int64_t, Eigen::Dynamic, Eigen::Dynamic> lhs =
            Phi.cast<int64_t>().transpose() * J_B.cast<int64_t>() * Phi.cast<int64_t>();
        return lhs == J_A.cast<int64_t>();
    }

    bool CohomologyBasis::isAntiSymplectic(const Eigen::MatrixXi& Phi,
                                           const Eigen::MatrixXi& J_A,
                                           const Eigen::MatrixXi& J_B)
    {
        if (Phi.rows() != J_B.rows() || Phi.cols() != J_A.rows()) return false;
        Eigen::Matrix<int64_t, Eigen::Dynamic, Eigen::Dynamic> lhs =
            Phi.cast<int64_t>().transpose() * J_B.cast<int64_t>() * Phi.cast<int64_t>();
        return lhs == -J_A.cast<int64_t>();
    }

    std::string CohomologyBasis::basisFingerprint() const
    {
        // 64-bit FNV-1a; every value is fed as 8 little-endian bytes so the result does not
        // depend on the host byte order or on sizeof(size_t).
        uint64_t h = 14695981039346656037ULL;
        auto feed = [&h](uint64_t value) {
            for (int b = 0; b < 8; ++b)
            {
                h ^= (value >> (8 * b)) & 0xFFULL;
                h *= 1099511628211ULL;
            }
        };

        feed(static_cast<uint64_t>(nV));
        feed(static_cast<uint64_t>(nE));
        feed(static_cast<uint64_t>(nF));
        feed(static_cast<uint64_t>(static_cast<int64_t>(genus)));
        for (const auto& endpoints : generatorEdgeEndpoints)
        {
            feed(static_cast<uint64_t>(endpoints.first));  // tail of e_k.halfedge()
            feed(static_cast<uint64_t>(endpoints.second)); // tip of e_k.halfedge()
        }

        static const char kHexDigits[] = "0123456789abcdef";
        std::string out(16, '0');
        for (int i = 0; i < 16; ++i)
        {
            out[static_cast<size_t>(i)] = kHexDigits[(h >> (60 - 4 * i)) & 0xFULL];
        }
        return out;
    }

    Eigen::MatrixXd CohomologyBasis::harmonicGramMatrix() const
    {
        const int twoG = 2 * genus;
        if (twoG == 0 || harmonicForms.rows() == 0 || star1Weights.size() != harmonicForms.rows())
        {
            return Eigen::MatrixXd::Zero(twoG, twoG);
        }
        Eigen::MatrixXd G = harmonicForms.transpose() * star1Weights.asDiagonal() * harmonicForms;
        return 0.5 * (G + G.transpose());
    }

    Eigen::MatrixXi CohomologyBasis::elementaryDehnTwist(const Eigen::MatrixXi& J, int generatorIdx, int power)
    {
        const int twoG = static_cast<int>(J.rows());
        if (twoG <= 0 || J.cols() != twoG || generatorIdx < 0 || generatorIdx >= twoG)
        {
            throw std::runtime_error("elementaryDehnTwist: invalid intersection matrix or generator index");
        }
        Eigen::MatrixXi T = Eigen::MatrixXi::Identity(twoG, twoG);
        // T = I + power * e_k * (J * e_k)^T; since J^T = -J and (J)_{kk} = 0, T^T J T == J identically.
        const Eigen::VectorXi jCol = J.col(generatorIdx);
        for (int c = 0; c < twoG; ++c)
        {
            T(generatorIdx, c) += power * jCol(c);
        }
        return T;
    }

    namespace
    {
        double hodgeDistortionWithSolvers(const Eigen::MatrixXd& G_A,
                                          const Eigen::LLT<Eigen::MatrixXd>& lltA,
                                          const Eigen::MatrixXd& G_B,
                                          const Eigen::LLT<Eigen::MatrixXd>& lltB,
                                          const Eigen::MatrixXi& cupA,
                                          const Eigen::MatrixXi& J_B,
                                          const Eigen::MatrixXi& Phi)
        {
            const int twoG = static_cast<int>(Phi.rows());
            if (twoG <= 0) return std::numeric_limits<double>::infinity();
            const Eigen::MatrixXd PhiD = Phi.cast<double>();
            const Eigen::MatrixXd pushedGA = PhiD * G_A * PhiD.transpose();
            const double trFwd = lltB.solve(pushedGA).trace();

            // Exact integer inverse for symplectic Phi: Phi^{-1} = -cupA * Phi^T * J_B
            const Eigen::MatrixXd PhiInvD =
                ((-cupA.cast<int64_t>()) * Phi.cast<int64_t>().transpose() * J_B.cast<int64_t>()).cast<double>();
            const Eigen::MatrixXd pulledGB = PhiInvD * G_B * PhiInvD.transpose();
            const double trBwd = lltA.solve(pulledGB).trace();

            const double dist = (trFwd + trBwd) / static_cast<double>(2 * twoG);
            return std::isfinite(dist) ? dist : std::numeric_limits<double>::infinity();
        }
    } // namespace

    double CohomologyBasis::computeHodgeDistortion(const CohomologyBasis& cohomA,
                                                   const CohomologyBasis& cohomB,
                                                   const Eigen::MatrixXi& Phi)
    {
        if (cohomA.genus != cohomB.genus || cohomA.genus < 1)
        {
            return std::numeric_limits<double>::infinity();
        }
        if (!isSymplectic(Phi, cohomA.J, cohomB.J))
        {
            return std::numeric_limits<double>::infinity();
        }
        const Eigen::MatrixXd G_A = cohomA.harmonicGramMatrix();
        const Eigen::MatrixXd G_B = cohomB.harmonicGramMatrix();
        Eigen::LLT<Eigen::MatrixXd> lltA(G_A);
        Eigen::LLT<Eigen::MatrixXd> lltB(G_B);
        if (lltA.info() != Eigen::Success || lltB.info() != Eigen::Success)
        {
            return std::numeric_limits<double>::infinity();
        }
        return hodgeDistortionWithSolvers(G_A, lltA, G_B, lltB, cohomA.cupMatrix, cohomB.J, Phi);
    }

    PhiNearbyScreenResult CohomologyBasis::screenNearbySymplecticCandidates(
        const CohomologyBasis& cohomA,
        const CohomologyBasis& cohomB,
        const Eigen::MatrixXi& activePhi,
        const std::vector<Eigen::MatrixXi>& extraCandidates,
        int maxTopCandidates)
    {
        PhiNearbyScreenResult out;
        if (cohomA.genus != cohomB.genus || cohomA.genus < 1) return out;
        if (!isSymplectic(activePhi, cohomA.J, cohomB.J)) return out;

        const Eigen::MatrixXd G_A = cohomA.harmonicGramMatrix();
        const Eigen::MatrixXd G_B = cohomB.harmonicGramMatrix();
        Eigen::LLT<Eigen::MatrixXd> lltA(G_A);
        Eigen::LLT<Eigen::MatrixXd> lltB(G_B);
        if (lltA.info() != Eigen::Success || lltB.info() != Eigen::Success) return out;

        const double activeDist = hodgeDistortionWithSolvers(
            G_A, lltA, G_B, lltB, cohomA.cupMatrix, cohomB.J, activePhi);
        if (!std::isfinite(activeDist)) return out;

        out.checked = true;
        out.activeHodgeDistortion = activeDist;

        const int twoG = 2 * cohomA.genus;
        std::vector<PhiCandidateScore> scored;
        scored.reserve(static_cast<size_t>(4 * twoG) + extraCandidates.size());

        auto tryAdd = [&](const Eigen::MatrixXi& cand, const std::string& label) {
            if (cand.rows() != twoG || cand.cols() != twoG) return;
            if (cand == activePhi) return;
            for (const auto& existing : scored)
            {
                if (existing.Phi == cand) return;
            }
            if (!isSymplectic(cand, cohomA.J, cohomB.J)) return;
            const double d = hodgeDistortionWithSolvers(
                G_A, lltA, G_B, lltB, cohomA.cupMatrix, cohomB.J, cand);
            if (!std::isfinite(d)) return;
            scored.push_back(PhiCandidateScore{cand, d, label});
        };

        // 1. All elementary Dehn twists around basis curves of A: Phi * T_{A,k}^{+/-1}
        for (int k = 0; k < twoG; ++k)
        {
            const Eigen::MatrixXi Tp = elementaryDehnTwist(cohomA.J, k, +1);
            const Eigen::MatrixXi Tm = elementaryDehnTwist(cohomA.J, k, -1);
            tryAdd((activePhi.cast<int64_t>() * Tp.cast<int64_t>()).cast<int>(),
                   "twistA[" + std::to_string(k) + "]+1");
            tryAdd((activePhi.cast<int64_t>() * Tm.cast<int64_t>()).cast<int>(),
                   "twistA[" + std::to_string(k) + "]-1");
        }

        // 2. All elementary Dehn twists around basis curves of B: T_{B,k}^{+/-1} * Phi
        for (int k = 0; k < twoG; ++k)
        {
            const Eigen::MatrixXi Tp = elementaryDehnTwist(cohomB.J, k, +1);
            const Eigen::MatrixXi Tm = elementaryDehnTwist(cohomB.J, k, -1);
            tryAdd((Tp.cast<int64_t>() * activePhi.cast<int64_t>()).cast<int>(),
                   "twistB[" + std::to_string(k) + "]+1");
            tryAdd((Tm.cast<int64_t>() * activePhi.cast<int64_t>()).cast<int>(),
                   "twistB[" + std::to_string(k) + "]-1");
        }

        // 3. Any caller-supplied extra candidates (e.g. from alternate initializers)
        for (size_t i = 0; i < extraCandidates.size(); ++i)
        {
            tryAdd(extraCandidates[i], "extra[" + std::to_string(i) + "]");
        }

        std::sort(scored.begin(), scored.end(), [](const PhiCandidateScore& a, const PhiCandidateScore& b) {
            if (a.hodgeDistortion != b.hodgeDistortion) return a.hodgeDistortion < b.hodgeDistortion;
            return a.source < b.source;
        });

        out.candidatesEvaluated = static_cast<int>(scored.size());
        if (!scored.empty())
        {
            out.bestNearbyHodgeDistortion = scored.front().hodgeDistortion;
            out.bestNearbyPhi = scored.front().Phi;
            out.bestNearbySource = scored.front().source;
            const size_t keep = (maxTopCandidates > 0)
                ? std::min<size_t>(scored.size(), static_cast<size_t>(maxTopCandidates))
                : scored.size();
            out.topCandidates.assign(scored.begin(), scored.begin() + static_cast<std::ptrdiff_t>(keep));
        }
        return out;
    }
} // namespace minimalmatching
