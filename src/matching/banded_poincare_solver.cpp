#include "matching/penalty_modes.h"
#include "matching/banded_poincare_solver.h"

#include "linebundle/singularity_locator.h"
#include "utilities/blopex.h"
#include "utilities/lbfgs.h"
#include "utilities/parallel_for.h"

#include "geometrycentral/numerical/linear_algebra_utilities.h"
#include "geometrycentral/surface/heat_method_distance.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#ifdef __APPLE__
#include <malloc/malloc.h>
#endif

namespace minimalmatching
{
    using namespace geometrycentral;
    using namespace geometrycentral::surface;

    namespace
    {
        double wrapToPiLocal(double a)
        {
            a = std::fmod(a + M_PI, 2.0 * M_PI);
            if (a <= 0.0) a += 2.0 * M_PI;
            return a - M_PI;
        }

        struct LoopEdgeEntry
        {
            size_t edgeIdx;
            double sign;
        };

        std::vector<std::vector<LoopEdgeEntry>> extractLoopEntriesLocal(
            const CohomologyBasis& cohom,
            const EdgeData<size_t>& eInd)
        {
            std::vector<std::vector<LoopEdgeEntry>> out(cohom.loops.size());
            for (size_t k = 0; k < cohom.loops.size(); ++k)
            {
                out[k].reserve(cohom.loops[k].size());
                for (Halfedge he : cohom.loops[k])
                {
                    out[k].push_back(LoopEdgeEntry{
                        eInd[he.edge()],
                        (he == he.edge().halfedge()) ? 1.0 : -1.0
                    });
                }
            }
            return out;
        }

        Vector<double> evalLoopVecLocal(const std::vector<std::vector<LoopEdgeEntry>>& loops,
                                        const Vector<double>& form)
        {
            Vector<double> out(static_cast<Eigen::Index>(loops.size()));
            for (size_t k = 0; k < loops.size(); ++k)
            {
                double s = 0.0;
                for (const auto& entry : loops[k]) s += entry.sign * form(static_cast<Eigen::Index>(entry.edgeIdx));
                out(static_cast<Eigen::Index>(k)) = s;
            }
            return out;
        }

        Eigen::MatrixXd evalLoopMatLocal(const std::vector<std::vector<LoopEdgeEntry>>& loops,
                                         const DenseMatrix<double>& mat)
        {
            Eigen::MatrixXd out(static_cast<Eigen::Index>(loops.size()), mat.cols());
            for (size_t k = 0; k < loops.size(); ++k)
            {
                for (Eigen::Index c = 0; c < mat.cols(); ++c)
                {
                    double s = 0.0;
                    for (const auto& entry : loops[k]) s += entry.sign * mat(static_cast<Eigen::Index>(entry.edgeIdx), c);
                    out(static_cast<Eigen::Index>(k), c) = s;
                }
            }
            return out;
        }
    } // namespace

    BandedPoincareSolver::BandedPoincareSolver(ManifoldSurfaceMesh& meshA_,
                                               ManifoldSurfaceMesh& meshB_,
                                               IntrinsicGeometryInterface& geomA_,
                                               IntrinsicGeometryInterface& geomB_,
                                               VertexPositionGeometry& extGeomA_,
                                               VertexPositionGeometry& extGeomB_,
                                               const CohomologyBasis& cohomA_,
                                               const CohomologyBasis& cohomB_,
                                               const PinnedCoexactSolver& coexactA_,
                                               const PinnedCoexactSolver& coexactB_,
                                               const PoincareBundleConnection& poincare_)
        : meshA(meshA_), meshB(meshB_), geomA(geomA_), geomB(geomB_),
          extGeomA(extGeomA_), extGeomB(extGeomB_),
          cohomA(cohomA_), cohomB(cohomB_),
          coexactA(coexactA_), coexactB(coexactB_),
          poincare(poincare_)
    {
        if (!poincare.isBuilt())
        {
            throw std::runtime_error("BandedPoincareSolver: PoincareBundleConnection must be built first");
        }
        if (cohomA.genus < 1 || cohomA.genus != cohomB.genus)
        {
            throw std::runtime_error("BandedPoincareSolver: requires matching genus >= 1");
        }

        g = cohomA.genus;
        twoG = 2 * g;
        nVA = meshA.nVertices();
        nVB = meshB.nVertices();
        nEA = meshA.nEdges();
        nEB = meshB.nEdges();
        nFA = meshA.nFaces();
        nFB = meshB.nFaces();

        geomA.requireVertexIndices();
        geomA.requireEdgeIndices();
        geomA.requireFaceIndices();
        geomA.requireMeshLengthScale();
        geomA.requireVertexLumpedMassMatrix();

        geomB.requireVertexIndices();
        geomB.requireEdgeIndices();
        geomB.requireFaceIndices();
        geomB.requireMeshLengthScale();
        geomB.requireVertexLumpedMassMatrix();

        cachedMeanEdgeLength = 0.5 * (geomA.meshLengthScale + geomB.meshLengthScale);
        flatHolA = Vector<double>::Zero(twoG);
        flatHolB = Vector<double>::Zero(twoG);

        // Cache flat triangle arrays once per mesh
        flatFacesA.resize(nFA);
        const Vector<double>& curvA = poincare.baseCurvatureA();
        for (Face f : meshA.faces())
        {
            const size_t fIdx = geomA.faceIndices[f];
            FlatFace& ff = flatFacesA[fIdx];
            ff.face = f;
            ff.curv = curvA(static_cast<Eigen::Index>(fIdx));
            int c = 0;
            for (Halfedge ij : f.adjacentHalfedges())
            {
                ff.v[c] = static_cast<uint32_t>(geomA.vertexIndices[ij.tailVertex()]);
                ff.e[c] = static_cast<uint32_t>(geomA.edgeIndices[ij.edge()]);
                ff.s[c] = (ij == ij.edge().halfedge()) ? 1 : -1;
                ++c;
            }
        }

        flatFacesB.resize(nFB);
        const Vector<double>& curvB = poincare.baseCurvatureB();
        for (Face f : meshB.faces())
        {
            const size_t fIdx = geomB.faceIndices[f];
            FlatFace& ff = flatFacesB[fIdx];
            ff.face = f;
            ff.curv = curvB(static_cast<Eigen::Index>(fIdx));
            int c = 0;
            for (Halfedge ij : f.adjacentHalfedges())
            {
                ff.v[c] = static_cast<uint32_t>(geomB.vertexIndices[ij.tailVertex()]);
                ff.e[c] = static_cast<uint32_t>(geomB.edgeIndices[ij.edge()]);
                ff.s[c] = (ij == ij.edge().halfedge()) ? 1 : -1;
                ++c;
            }
        }

        computeEpsilon0();
    }

    void BandedPoincareSolver::computeEpsilon0()
    {
        SparseMatrix<std::complex<double>> LA0 = poincare.buildSliceLaplacianA(0, flatHolA);
        SparseMatrix<std::complex<double>> LB0 = poincare.buildSliceLaplacianB(0, flatHolB);
        SparseMatrix<std::complex<double>> MA = geomA.vertexLumpedMassMatrix.cast<std::complex<double>>();
        SparseMatrix<std::complex<double>> MB = geomB.vertexLumpedMassMatrix.cast<std::complex<double>>();

        auto [psiA, psiB] = penaltyScaleModes(LA0, MA, LB0, MB);
        const double denomA = (psiA.adjoint() * (MA * psiA))(0).real();
        const double denomB = (psiB.adjoint() * (MB * psiB))(0).real();
        const double lambdaA = (psiA.adjoint() * (LA0 * psiA))(0).real() / std::max(denomA, 1e-15);
        const double lambdaB = (psiB.adjoint() * (LB0 * psiB))(0).real() / std::max(denomB, 1e-15);
        EPSILON0 = lambdaA + lambdaB;
    }

    double BandedPoincareSolver::recommendedEpsilon(double targetCoreRadiusInEdges) const
    {
        const double h = std::max(cachedMeanEdgeLength, 1e-8);
        const double alpha = std::max(targetCoreRadiusInEdges, 0.25);
        const double eps0 = std::max(EPSILON0, 1e-6);
        const double epsCoef = 1.0 / (alpha * alpha * h * h * eps0);
        return std::clamp(epsCoef, 10.0, 2500.0);
    }

    std::vector<double> BandedPoincareSolver::recommendedEpsilonSchedule() const
    {
        const double epsCoarse = recommendedEpsilon(1.15);
        const double epsFine = recommendedEpsilon(0.75);
        if (epsFine <= epsCoarse * 1.15)
        {
            return {epsFine};
        }
        return {epsCoarse, epsFine};
    }

    void BandedPoincareSolver::buildBand(const VertexData<Face>& targetFaceAtoB,
                                         const VertexData<Face>& targetFaceBtoA,
                                         int bandRings)
    {
        const auto t0 = std::chrono::high_resolution_clock::now();
        bandRings = std::max(2, bandRings);
        options.bandRings = bandRings;
        const int nThreads = options.numThreads;

        // Release any previous pass's large mmap-backed buffers before building a new band
        // (avoids holding old + new band buffers simultaneously during recentering passes).
        auto releaseVec = [](auto& v) {
            using VecT = std::decay_t<decltype(v)>;
            VecT().swap(v);
        };
        psi.reset();
        releaseVec(collarPsi);
        releaseVec(pinningV);
        releaseVec(bandedEdgesA);
        releaseVec(bandedEdgesB);
        releaseVec(rEdgeA);
        releaseVec(rEdgeB);
        releaseVec(bandedFacesA);
        releaseVec(bandedFacesB);
        releaseVec(entryA);
        releaseVec(entryB);
        releaseVec(sliceColB);
        releaseVec(sliceIdA);
        releaseVec(sliceRowA);
        releaseVec(sliceIdB);
        hasLandmarks = false;

        const std::vector<IndexedEdge>& edgesA = poincare.edgeListA();
        const std::vector<IndexedEdge>& edgesB = poincare.edgeListB();

        // 1. Build vertex adjacency CSR & vertex-to-incident-edge/face CSR for A and B
        auto buildAdj = [](size_t nV, const std::vector<IndexedEdge>& edges,
                           std::vector<uint32_t>& ptr, std::vector<uint32_t>& nbrs,
                           std::vector<uint32_t>& incEdgeIdx) {
            ptr.assign(nV + 1, 0);
            for (const auto& e : edges)
            {
                ptr[e.iTail + 1]++;
                ptr[e.iTip + 1]++;
            }
            for (size_t i = 0; i < nV; ++i) ptr[i + 1] += ptr[i];
            nbrs.resize(ptr[nV]);
            incEdgeIdx.resize(ptr[nV]);
            std::vector<uint32_t> cur = ptr;
            for (size_t iE = 0; iE < edges.size(); ++iE)
            {
                const auto& e = edges[iE];
                const uint32_t p0 = cur[e.iTail]++;
                nbrs[p0] = static_cast<uint32_t>(e.iTip);
                incEdgeIdx[p0] = static_cast<uint32_t>(iE);
                const uint32_t p1 = cur[e.iTip]++;
                nbrs[p1] = static_cast<uint32_t>(e.iTail);
                incEdgeIdx[p1] = static_cast<uint32_t>(iE);
            }
        };

        std::vector<uint32_t> adjPtrA, adjNbrA, incEdgeA;
        std::vector<uint32_t> adjPtrB, adjNbrB, incEdgeB;
        buildAdj(nVA, edgesA, adjPtrA, adjNbrA, incEdgeA);
        buildAdj(nVB, edgesB, adjPtrB, adjNbrB, incEdgeB);

        // Extract target face corner vertex indices
        std::vector<std::array<uint32_t, 3>> targetVertsAtoB(nVA);
        for (Vertex vA : meshA.vertices())
        {
            const size_t iA = geomA.vertexIndices[vA];
            const FlatFace& ff = flatFacesB[geomB.faceIndices[targetFaceAtoB[vA]]];
            targetVertsAtoB[iA] = {ff.v[0], ff.v[1], ff.v[2]};
        }
        std::vector<std::array<uint32_t, 3>> targetVertsBtoA(nVB);
        for (Vertex vB : meshB.vertices())
        {
            const size_t iB = geomB.vertexIndices[vB];
            const FlatFace& ff = flatFacesA[geomA.faceIndices[targetFaceBtoA[vB]]];
            targetVertsBtoA[iB] = {ff.v[0], ff.v[1], ff.v[2]};
        }

        // 2. Symmetric k-ring interior band B_int
        std::vector<std::vector<uint32_t>> rowsInt(nVA);
        parallelForRange(
            0, nVA, nThreads,
            [&](size_t /*tid*/, size_t aBegin, size_t aEnd) {
                std::vector<uint32_t> vis(nVB, 0);
                std::vector<uint32_t> q;
                std::vector<int> qDist;
                q.reserve(512);
                qDist.reserve(512);
                uint32_t stamp = 0;

                for (size_t iA = aBegin; iA < aEnd; ++iA)
                {
                    ++stamp;
                    q.clear();
                    qDist.clear();
                    for (uint32_t sv : targetVertsAtoB[iA])
                    {
                        if (vis[sv] != stamp)
                        {
                            vis[sv] = stamp;
                            q.push_back(sv);
                            qDist.push_back(0);
                        }
                    }
                    for (size_t qh = 0; qh < q.size(); ++qh)
                    {
                        const uint32_t cur = q[qh];
                        const int d = qDist[qh];
                        if (d >= bandRings) continue;
                        for (uint32_t p = adjPtrB[cur]; p < adjPtrB[cur + 1]; ++p)
                        {
                            const uint32_t nb = adjNbrB[p];
                            if (vis[nb] != stamp)
                            {
                                vis[nb] = stamp;
                                q.push_back(nb);
                                qDist.push_back(d + 1);
                            }
                        }
                    }
                    rowsInt[iA] = q;
                }
            },
            16);

        std::vector<std::vector<uint32_t>> colsInt(nVB);
        parallelForRange(
            0, nVB, nThreads,
            [&](size_t /*tid*/, size_t bBegin, size_t bEnd) {
                std::vector<uint32_t> vis(nVA, 0);
                std::vector<uint32_t> q;
                std::vector<int> qDist;
                q.reserve(512);
                qDist.reserve(512);
                uint32_t stamp = 0;

                for (size_t iB = bBegin; iB < bEnd; ++iB)
                {
                    ++stamp;
                    q.clear();
                    qDist.clear();
                    for (uint32_t sv : targetVertsBtoA[iB])
                    {
                        if (vis[sv] != stamp)
                        {
                            vis[sv] = stamp;
                            q.push_back(sv);
                            qDist.push_back(0);
                        }
                    }
                    for (size_t qh = 0; qh < q.size(); ++qh)
                    {
                        const uint32_t cur = q[qh];
                        const int d = qDist[qh];
                        if (d >= bandRings) continue;
                        for (uint32_t p = adjPtrA[cur]; p < adjPtrA[cur + 1]; ++p)
                        {
                            const uint32_t nb = adjNbrA[p];
                            if (vis[nb] != stamp)
                            {
                                vis[nb] = stamp;
                                q.push_back(nb);
                                qDist.push_back(d + 1);
                            }
                        }
                    }
                    colsInt[iB] = q;
                }
            },
            16);

        // Symmetrize union: add (iA, iB) from colsInt[iB] into rowsInt[iA]
        for (size_t iB = 0; iB < nVB; ++iB)
        {
            const uint32_t uB = static_cast<uint32_t>(iB);
            for (uint32_t uA : colsInt[iB])
            {
                rowsInt[uA].push_back(uB);
            }
        }
        colsInt.clear();
        colsInt.shrink_to_fit();

        parallelForRange(
            0, nVA, nThreads,
            [&](size_t /*tid*/, size_t aBegin, size_t aEnd) {
                for (size_t iA = aBegin; iA < aEnd; ++iA)
                {
                    auto& row = rowsInt[iA];
                    std::sort(row.begin(), row.end());
                    row.erase(std::unique(row.begin(), row.end()), row.end());
                }
            },
            16);

        // 3. Expand by 1 ring along both A-edges and B-edges to form outer Dirichlet collar dB
        std::vector<std::vector<uint32_t>> rowsCollar(nVA);
        parallelForRange(
            0, nVA, nThreads,
            [&](size_t /*tid*/, size_t aBegin, size_t aEnd) {
                std::vector<uint32_t> markInt(nVB, 0);
                std::vector<uint32_t> markCol(nVB, 0);
                uint32_t stamp = 0;

                for (size_t iA = aBegin; iA < aEnd; ++iA)
                {
                    ++stamp;
                    const auto& rInt = rowsInt[iA];
                    for (uint32_t iB : rInt) markInt[iB] = stamp;

                    auto& rCol = rowsCollar[iA];
                    rCol.reserve(rInt.size() / 2 + 32);

                    // 1-ring along B-edges touching B_int[iA]
                    for (uint32_t iB : rInt)
                    {
                        for (uint32_t p = adjPtrB[iB]; p < adjPtrB[iB + 1]; ++p)
                        {
                            const uint32_t nbB = adjNbrB[p];
                            if (markInt[nbB] != stamp && markCol[nbB] != stamp)
                            {
                                markCol[nbB] = stamp;
                                rCol.push_back(nbB);
                            }
                        }
                    }

                    // 1-ring along A-edges touching B_int[nbA]
                    for (uint32_t p = adjPtrA[iA]; p < adjPtrA[iA + 1]; ++p)
                    {
                        const uint32_t nbA = adjNbrA[p];
                        for (uint32_t iB : rowsInt[nbA])
                        {
                            if (markInt[iB] != stamp && markCol[iB] != stamp)
                            {
                                markCol[iB] = stamp;
                                rCol.push_back(iB);
                            }
                        }
                    }

                    std::sort(rCol.begin(), rCol.end());
                }
            },
            16);

        // 4. Compactly index [0, nInt) interior and [nInt, nTotal) collar
        nInt = 0;
        for (size_t iA = 0; iA < nVA; ++iA) nInt += rowsInt[iA].size();
        size_t nCol = 0;
        for (size_t iA = 0; iA < nVA; ++iA) nCol += rowsCollar[iA].size();
        nTotal = nInt + nCol;

        entryA.resize(nTotal);
        entryB.resize(nTotal);

        std::vector<uint32_t> intRowOffset(nVA + 1, 0);
        std::vector<uint32_t> colRowOffset(nVA + 1, 0);
        sliceRowPtrA.assign(nVA + 1, 0);
        for (size_t iA = 0; iA < nVA; ++iA)
        {
            intRowOffset[iA + 1] = intRowOffset[iA] + static_cast<uint32_t>(rowsInt[iA].size());
            colRowOffset[iA + 1] = colRowOffset[iA] + static_cast<uint32_t>(rowsCollar[iA].size());
            sliceRowPtrA[iA + 1] = sliceRowPtrA[iA] +
                                   static_cast<uint32_t>(rowsInt[iA].size() + rowsCollar[iA].size());
        }

        sliceColB.resize(nTotal);
        sliceIdA.resize(nTotal);

        // Merge sorted rowsInt[iA] and rowsCollar[iA] per slice iA into unified sorted sliceRow CSR
        parallelForRange(
            0, nVA, nThreads,
            [&](size_t /*tid*/, size_t aBegin, size_t aEnd) {
                for (size_t iA = aBegin; iA < aEnd; ++iA)
                {
                    const uint32_t uA = static_cast<uint32_t>(iA);
                    const auto& rInt = rowsInt[iA];
                    const auto& rCol = rowsCollar[iA];
                    const uint32_t baseInt = intRowOffset[iA];
                    const uint32_t baseCol = static_cast<uint32_t>(nInt) + colRowOffset[iA];

                    for (size_t k = 0; k < rInt.size(); ++k)
                    {
                        const uint32_t id = baseInt + static_cast<uint32_t>(k);
                        entryA[id] = uA;
                        entryB[id] = rInt[k];
                    }
                    for (size_t k = 0; k < rCol.size(); ++k)
                    {
                        const uint32_t id = baseCol + static_cast<uint32_t>(k);
                        entryA[id] = uA;
                        entryB[id] = rCol[k];
                    }

                    // Two-pointer linear merge into sorted sliceColB / sliceIdA
                    size_t pI = 0, pC = 0;
                    uint32_t dst = sliceRowPtrA[iA];
                    while (pI < rInt.size() && pC < rCol.size())
                    {
                        if (rInt[pI] < rCol[pC])
                        {
                            sliceColB[dst] = rInt[pI];
                            sliceIdA[dst] = baseInt + static_cast<uint32_t>(pI);
                            ++pI;
                        }
                        else
                        {
                            sliceColB[dst] = rCol[pC];
                            sliceIdA[dst] = baseCol + static_cast<uint32_t>(pC);
                            ++pC;
                        }
                        ++dst;
                    }
                    while (pI < rInt.size())
                    {
                        sliceColB[dst] = rInt[pI];
                        sliceIdA[dst] = baseInt + static_cast<uint32_t>(pI);
                        ++pI;
                        ++dst;
                    }
                    while (pC < rCol.size())
                    {
                        sliceColB[dst] = rCol[pC];
                        sliceIdA[dst] = baseCol + static_cast<uint32_t>(pC);
                        ++pC;
                        ++dst;
                    }
                }
            },
            16);

        rowsInt.clear();
        rowsInt.shrink_to_fit();
        rowsCollar.clear();
        rowsCollar.shrink_to_fit();

        // Build transpose CSR grouped by iB (preserving sorted order by iA)
        sliceColPtrB.assign(nVB + 1, 0);
        for (size_t id = 0; id < nTotal; ++id)
        {
            sliceColPtrB[entryB[id] + 1]++;
        }
        for (size_t iB = 0; iB < nVB; ++iB)
        {
            sliceColPtrB[iB + 1] += sliceColPtrB[iB];
        }
        sliceRowA.resize(nTotal);
        sliceIdB.resize(nTotal);
        {
            std::vector<uint32_t> cur = sliceColPtrB;
            // Iterate by iA ascending so each column iB is automatically sorted by iA!
            for (size_t iA = 0; iA < nVA; ++iA)
            {
                const uint32_t uA = static_cast<uint32_t>(iA);
                for (uint32_t k = sliceRowPtrA[iA]; k < sliceRowPtrA[iA + 1]; ++k)
                {
                    const uint32_t uB = sliceColB[k];
                    const uint32_t dst = cur[uB]++;
                    sliceRowA[dst] = uA;
                    sliceIdB[dst] = sliceIdA[k];
                }
            }
        }

        // 5. Build vertex-to-incident-face CSR for O(K|V|) slice-local face extraction
        auto buildVertFaces = [](size_t nV, const std::vector<FlatFace>& faces,
                                 std::vector<uint32_t>& vfPtr, std::vector<uint32_t>& vfList) {
            // Only store faces anchored at their corner v[0] so each active face is emitted once!
            vfPtr.assign(nV + 1, 0);
            for (const auto& ff : faces) vfPtr[ff.v[0] + 1]++;
            for (size_t i = 0; i < nV; ++i) vfPtr[i + 1] += vfPtr[i];
            vfList.resize(faces.size());
            std::vector<uint32_t> cur = vfPtr;
            for (size_t iF = 0; iF < faces.size(); ++iF)
            {
                vfList[cur[faces[iF].v[0]]++] = static_cast<uint32_t>(iF);
            }
        };
        std::vector<uint32_t> vfPtrA, vfListA, vfPtrB, vfListB;
        buildVertFaces(nVA, flatFacesA, vfPtrA, vfListA);
        buildVertFaces(nVB, flatFacesB, vfPtrB, vfListB);

        // Build vertex-to-outgoing-canonical-edge CSR (anchored at e.iTail so each active edge is emitted once!)
        auto buildTailEdges = [](size_t nV, const std::vector<IndexedEdge>& edges,
                                 std::vector<uint32_t>& tePtr, std::vector<uint32_t>& teList) {
            tePtr.assign(nV + 1, 0);
            for (const auto& e : edges) tePtr[e.iTail + 1]++;
            for (size_t i = 0; i < nV; ++i) tePtr[i + 1] += tePtr[i];
            teList.resize(edges.size());
            std::vector<uint32_t> cur = tePtr;
            for (size_t iE = 0; iE < edges.size(); ++iE)
            {
                teList[cur[edges[iE].iTail]++] = static_cast<uint32_t>(iE);
            }
        };
        std::vector<uint32_t> tePtrA, teListA, tePtrB, teListB;
        buildTailEdges(nVA, edgesA, tePtrA, teListA);
        buildTailEdges(nVB, edgesB, tePtrB, teListB);

        // 6. Build bandedEdgesB & bandedFacesB (grouped by iA) in two lock-free parallel passes (count -> fill)
        std::vector<uint32_t> edgeCountB(nVA, 0);
        std::vector<uint32_t> faceCountB(nVA, 0);
        parallelForRange(
            0, nVA, nThreads,
            [&](size_t /*tid*/, size_t aBegin, size_t aEnd) {
                std::vector<uint32_t> vertToId(nVB, UINT32_MAX);
                for (size_t iA = aBegin; iA < aEnd; ++iA)
                {
                    const uint32_t r0 = sliceRowPtrA[iA];
                    const uint32_t r1 = sliceRowPtrA[iA + 1];
                    for (uint32_t k = r0; k < r1; ++k) vertToId[sliceColB[k]] = sliceIdA[k];

                    uint32_t ec = 0, fc = 0;
                    for (uint32_t k = r0; k < r1; ++k)
                    {
                        const uint32_t uB = sliceColB[k];
                        for (uint32_t p = tePtrB[uB]; p < tePtrB[uB + 1]; ++p)
                        {
                            const uint32_t iE = teListB[p];
                            if (vertToId[edgesB[iE].iTip] != UINT32_MAX) ++ec;
                        }
                        for (uint32_t p = vfPtrB[uB]; p < vfPtrB[uB + 1]; ++p)
                        {
                            const FlatFace& ff = flatFacesB[vfListB[p]];
                            if (vertToId[ff.v[1]] != UINT32_MAX && vertToId[ff.v[2]] != UINT32_MAX) ++fc;
                        }
                    }
                    edgeCountB[iA] = ec;
                    faceCountB[iA] = fc;

                    for (uint32_t k = r0; k < r1; ++k) vertToId[sliceColB[k]] = UINT32_MAX;
                }
            },
            16);

        edgePtrB.assign(nVA + 1, 0);
        facePtrB.assign(nVA + 1, 0);
        for (size_t iA = 0; iA < nVA; ++iA)
        {
            edgePtrB[iA + 1] = edgePtrB[iA] + edgeCountB[iA];
            facePtrB[iA + 1] = facePtrB[iA] + faceCountB[iA];
        }
        bandedEdgesB.resize(edgePtrB[nVA]);
        bandedFacesB.resize(facePtrB[nVA]);

        parallelForRange(
            0, nVA, nThreads,
            [&](size_t /*tid*/, size_t aBegin, size_t aEnd) {
                std::vector<uint32_t> vertToId(nVB, UINT32_MAX);
                for (size_t iA = aBegin; iA < aEnd; ++iA)
                {
                    const uint32_t r0 = sliceRowPtrA[iA];
                    const uint32_t r1 = sliceRowPtrA[iA + 1];
                    for (uint32_t k = r0; k < r1; ++k) vertToId[sliceColB[k]] = sliceIdA[k];

                    uint32_t eDst = edgePtrB[iA];
                    uint32_t fDst = facePtrB[iA];
                    for (uint32_t k = r0; k < r1; ++k)
                    {
                        const uint32_t uB = sliceColB[k];
                        const uint32_t idTail = sliceIdA[k];
                        for (uint32_t p = tePtrB[uB]; p < tePtrB[uB + 1]; ++p)
                        {
                            const uint32_t iE = teListB[p];
                            const uint32_t idTip = vertToId[edgesB[iE].iTip];
                            if (idTip != UINT32_MAX)
                            {
                                bandedEdgesB[eDst++] = BandedEdge{idTail, idTip, iE};
                            }
                        }
                        for (uint32_t p = vfPtrB[uB]; p < vfPtrB[uB + 1]; ++p)
                        {
                            const uint32_t fIdx = vfListB[p];
                            const FlatFace& ff = flatFacesB[fIdx];
                            if (vertToId[ff.v[1]] != UINT32_MAX && vertToId[ff.v[2]] != UINT32_MAX)
                            {
                                bandedFacesB[fDst++] = fIdx;
                            }
                        }
                    }

                    for (uint32_t k = r0; k < r1; ++k) vertToId[sliceColB[k]] = UINT32_MAX;
                }
            },
            16);

        // 7. Build bandedEdgesA & bandedFacesA (grouped by iB) in two lock-free parallel passes
        std::vector<uint32_t> edgeCountA(nVB, 0);
        std::vector<uint32_t> faceCountA(nVB, 0);
        parallelForRange(
            0, nVB, nThreads,
            [&](size_t /*tid*/, size_t bBegin, size_t bEnd) {
                std::vector<uint32_t> vertToId(nVA, UINT32_MAX);
                for (size_t iB = bBegin; iB < bEnd; ++iB)
                {
                    const uint32_t c0 = sliceColPtrB[iB];
                    const uint32_t c1 = sliceColPtrB[iB + 1];
                    for (uint32_t k = c0; k < c1; ++k) vertToId[sliceRowA[k]] = sliceIdB[k];

                    uint32_t ec = 0, fc = 0;
                    for (uint32_t k = c0; k < c1; ++k)
                    {
                        const uint32_t uA = sliceRowA[k];
                        for (uint32_t p = tePtrA[uA]; p < tePtrA[uA + 1]; ++p)
                        {
                            const uint32_t iE = teListA[p];
                            if (vertToId[edgesA[iE].iTip] != UINT32_MAX) ++ec;
                        }
                        for (uint32_t p = vfPtrA[uA]; p < vfPtrA[uA + 1]; ++p)
                        {
                            const FlatFace& ff = flatFacesA[vfListA[p]];
                            if (vertToId[ff.v[1]] != UINT32_MAX && vertToId[ff.v[2]] != UINT32_MAX) ++fc;
                        }
                    }
                    edgeCountA[iB] = ec;
                    faceCountA[iB] = fc;

                    for (uint32_t k = c0; k < c1; ++k) vertToId[sliceRowA[k]] = UINT32_MAX;
                }
            },
            16);

        edgePtrA.assign(nVB + 1, 0);
        facePtrA.assign(nVB + 1, 0);
        for (size_t iB = 0; iB < nVB; ++iB)
        {
            edgePtrA[iB + 1] = edgePtrA[iB] + edgeCountA[iB];
            facePtrA[iB + 1] = facePtrA[iB] + faceCountA[iB];
        }
        bandedEdgesA.resize(edgePtrA[nVB]);
        bandedFacesA.resize(facePtrA[nVB]);

        parallelForRange(
            0, nVB, nThreads,
            [&](size_t /*tid*/, size_t bBegin, size_t bEnd) {
                std::vector<uint32_t> vertToId(nVA, UINT32_MAX);
                for (size_t iB = bBegin; iB < bEnd; ++iB)
                {
                    const uint32_t c0 = sliceColPtrB[iB];
                    const uint32_t c1 = sliceColPtrB[iB + 1];
                    for (uint32_t k = c0; k < c1; ++k) vertToId[sliceRowA[k]] = sliceIdB[k];

                    uint32_t eDst = edgePtrA[iB];
                    uint32_t fDst = facePtrA[iB];
                    for (uint32_t k = c0; k < c1; ++k)
                    {
                        const uint32_t uA = sliceRowA[k];
                        const uint32_t idTail = sliceIdB[k];
                        for (uint32_t p = tePtrA[uA]; p < tePtrA[uA + 1]; ++p)
                        {
                            const uint32_t iE = teListA[p];
                            const uint32_t idTip = vertToId[edgesA[iE].iTip];
                            if (idTip != UINT32_MAX)
                            {
                                bandedEdgesA[eDst++] = BandedEdge{idTail, idTip, iE};
                            }
                        }
                        for (uint32_t p = vfPtrA[uA]; p < vfPtrA[uA + 1]; ++p)
                        {
                            const uint32_t fIdx = vfListA[p];
                            const FlatFace& ff = flatFacesA[fIdx];
                            if (vertToId[ff.v[1]] != UINT32_MAX && vertToId[ff.v[2]] != UINT32_MAX)
                            {
                                bandedFacesA[fDst++] = fIdx;
                            }
                        }
                    }

                    for (uint32_t k = c0; k < c1; ++k) vertToId[sliceRowA[k]] = UINT32_MAX;
                }
            },
            16);

        const auto t1 = std::chrono::high_resolution_clock::now();
        solveStats = BandedSolveStats{};
        solveStats.bandRings = bandRings;
        solveStats.nVA = nVA;
        solveStats.nVB = nVB;
        solveStats.nInterior = nInt;
        solveStats.nCollar = nTotal - nInt;
        solveStats.nTotal = nTotal;
        solveStats.nBandedEdgesA = bandedEdgesA.size();
        solveStats.nBandedEdgesB = bandedEdgesB.size();
        solveStats.buildBandMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

        hasLandmarks = false;
        pinningV.clear();
        psi.reset();
        collarPsi.clear();
    }

    void BandedPoincareSolver::setLandmarks(const std::vector<Landmark>& landmarks)
    {
        if (nInt == 0)
        {
            throw std::runtime_error("BandedPoincareSolver::setLandmarks: call buildBand() first");
        }
        if (landmarks.empty())
        {
            hasLandmarks = false;
            pinningV.clear();
            pinningV.shrink_to_fit();
            return;
        }

        hasLandmarks = true;
        pinningV.assign(nInt, std::numeric_limits<double>::infinity());

        HeatMethodDistanceSolver distSolverA(geomA);
        HeatMethodDistanceSolver distSolverB(geomB);

        std::vector<double> distA_vec(nVA);
        std::vector<double> distB_vec(nVB);
        const double coeff = options.doubleWellCoeff;
        const int nThreads = options.numThreads;

        for (const Landmark& lm : landmarks)
        {
            // Reinterpret vertex SurfacePoints onto solver's intrinsic meshes if needed
            std::vector<SurfacePoint> ptA, ptB;
            ptA.reserve(lm.pt_A.size());
            ptB.reserve(lm.pt_B.size());
            for (const SurfacePoint& sp : lm.pt_A)
            {
                if (sp.type == SurfacePointType::Vertex)
                    ptA.emplace_back(meshA.vertex(sp.vertex.getIndex()));
                else
                    ptA.push_back(sp);
            }
            for (const SurfacePoint& sp : lm.pt_B)
            {
                if (sp.type == SurfacePointType::Vertex)
                    ptB.emplace_back(meshB.vertex(sp.vertex.getIndex()));
                else
                    ptB.push_back(sp);
            }

            VertexData<double> dA = distSolverA.computeDistance(ptA);
            VertexData<double> dB = distSolverB.computeDistance(ptB);
            for (Vertex vA : meshA.vertices()) distA_vec[geomA.vertexIndices[vA]] = dA[vA];
            for (Vertex vB : meshB.vertices()) distB_vec[geomB.vertexIndices[vB]] = dB[vB];

            const double wLm = std::clamp(lm.weight, 0.0, 1.0);
            parallelForRange(
                0, nInt, nThreads,
                [&](size_t /*tid*/, size_t pBegin, size_t pEnd) {
                    for (size_t p = pBegin; p < pEnd; ++p)
                    {
                        const double da = distA_vec[entryA[p]];
                        const double db = distB_vec[entryB[p]];
                        const double v0 = 1.0 - wLm * std::exp(-coeff * (da * da + db * db));
                        pinningV[p] = std::fmin(pinningV[p], v0);
                    }
                },
                4096);
        }

        double maxVal = 0.0;
        for (size_t p = 0; p < nInt; ++p)
        {
            if (std::isfinite(pinningV[p]) && pinningV[p] > maxVal) maxVal = pinningV[p];
        }
        if (maxVal > 1e-12)
        {
            const double invMax = 1.0 / maxVal;
            for (size_t p = 0; p < nInt; ++p) pinningV[p] *= invMax;
        }
        else
        {
            std::fill(pinningV.begin(), pinningV.end(), 1.0);
        }
    }

    void BandedPoincareSolver::initializeFromTargetFaces(const VertexData<Face>& targetFaceAtoB,
                                                         const VertexData<Face>& targetFaceBtoA)
    {
        if (nTotal == 0)
        {
            throw std::runtime_error("BandedPoincareSolver::initializeFromTargetFaces: call buildBand() first");
        }

        const int nThreads = options.numThreads;
        const double t = options.trivialConnectionBlendingWeight;

        const Vector<double>& F_A_base = poincare.baseCurvatureA();
        const Vector<double>& F_B_base = poincare.baseCurvatureB();
        const Vector<double>& massA = poincare.lumpedMassA();
        const Vector<double>& massB = poincare.lumpedMassB();
        const std::vector<IndexedEdge>& edgesA = poincare.edgeListA();
        const std::vector<IndexedEdge>& edgesB = poincare.edgeListB();

        const auto loopsA = extractLoopEntriesLocal(cohomA, geomA.edgeIndices);
        const auto loopsB = extractLoopEntriesLocal(cohomB, geomB.edgeIndices);

        // Allocate transport arrays ONCE (initially store streaming alpha in .real(), then rInit, then rPoincare!)
        rEdgeA.assign(bandedEdgesA.size(), std::complex<float>(0.0f, 0.0f));
        rEdgeB.assign(bandedEdgesB.size(), std::complex<float>(0.0f, 0.0f));

        // 1. Streaming low-memory co-exact extraction (never stores nUnique x nE arrays!)
        // Factorize & release B and A sequentially so only one SimplicialLDLT factor is live at a time,
        // and both are released before Banded BLOPEX allocates its multivectors.
        const auto tCoex0 = std::chrono::high_resolution_clock::now();
        coexactB.prepareThreadSafeSolver();

        // 1a. Deduplicate unique target faces on B & stream alphaB onto bandedEdgesB + loopHolAlphaB
        std::vector<size_t> uniqueFaceIdxAtoB(nVA, 0);
        std::vector<size_t> uniqueFacesB;
        std::vector<std::vector<size_t>> slicesForUniqueB;
        {
            std::vector<int> faceToUniqueB(nFB, -1);
            uniqueFacesB.reserve(std::min(nVA, nFB));
            for (Vertex vA : meshA.vertices())
            {
                const size_t iA = geomA.vertexIndices[vA];
                const size_t fIdxB = geomB.faceIndices[targetFaceAtoB[vA]];
                int u = faceToUniqueB[fIdxB];
                if (u < 0)
                {
                    u = static_cast<int>(uniqueFacesB.size());
                    faceToUniqueB[fIdxB] = u;
                    uniqueFacesB.push_back(fIdxB);
                    slicesForUniqueB.emplace_back();
                }
                uniqueFaceIdxAtoB[iA] = static_cast<size_t>(u);
                slicesForUniqueB[static_cast<size_t>(u)].push_back(iA);
            }
        }
        const size_t nUniqueB = uniqueFacesB.size();
        Eigen::MatrixXd loopHolAlphaB(twoG, static_cast<Eigen::Index>(nUniqueB));
        {
            // Pre-solve base potential u0_B once for rhs0 = -t * F_B_base + 2*pi*t * e_0 (with row 0 pinned)
            Eigen::MatrixXd rhs0B(static_cast<Eigen::Index>(nFB), 1);
            Vector<double> fCleanB = F_B_base;
            fCleanB.array() += (2.0 * M_PI - fCleanB.sum()) / static_cast<double>(nFB);
            rhs0B.col(0) = -t * fCleanB;
            rhs0B(0, 0) = 0.0;
            Eigen::MatrixXd u0BMat;
            coexactB.solvePotentialBatchThreadSafe(rhs0B, u0BMat);
            const Vector<double> u0B = u0BMat.col(0);

            constexpr size_t kBatch = 4;
            const size_t nBatchesB = (nUniqueB + kBatch - 1) / kBatch;
            parallelForRange(
                0, nBatchesB, nThreads,
                [&](size_t /*tid*/, size_t b0, size_t b1) {
                    Eigen::MatrixXd uBatch;
                    for (size_t b = b0; b < b1; ++b)
                    {
                        const size_t uStart = b * kBatch;
                        const size_t blk = std::min(kBatch, nUniqueB - uStart);
                        Eigen::MatrixXd rhsSub = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(nFB),
                                                                       static_cast<Eigen::Index>(blk));
                        for (size_t c = 0; c < blk; ++c)
                        {
                            const size_t fIdx = uniqueFacesB[uStart + c];
                            if (fIdx != 0)
                            {
                                rhsSub(static_cast<Eigen::Index>(fIdx), static_cast<Eigen::Index>(c)) = 2.0 * M_PI * t;
                            }
                        }
                        coexactB.solvePotentialBatchThreadSafe(rhsSub, uBatch);
                        uBatch.colwise() += u0B;

                        for (size_t c = 0; c < blk; ++c)
                        {
                            const size_t u = uStart + c;
                            const double* uPtr = uBatch.col(static_cast<Eigen::Index>(c)).data();

                            for (int k = 0; k < twoG; ++k)
                            {
                                double s = 0.0;
                                for (const auto& entry : loopsB[static_cast<size_t>(k)])
                                {
                                    s += entry.sign * coexactB.evalAlphaEdgeFromPotential(entry.edgeIdx, uPtr);
                                }
                                loopHolAlphaB(k, static_cast<Eigen::Index>(u)) = s;
                            }

                            for (size_t iA : slicesForUniqueB[u])
                            {
                                const uint32_t e0 = edgePtrB[iA];
                                const uint32_t e1 = edgePtrB[iA + 1];
                                for (uint32_t idx = e0; idx < e1; ++idx)
                                {
                                    const double aVal = coexactB.evalAlphaEdgeFromPotential(
                                        bandedEdgesB[idx].meshEdgeIdx, uPtr);
                                    rEdgeB[idx] = std::complex<float>(static_cast<float>(aVal), 0.0f);
                                }
                            }
                        }
                    }
                },
                1);
        }

        coexactB.releaseThreadSafeSolver();
        coexactA.prepareThreadSafeSolver();

        // 1b. Deduplicate unique target faces on A & stream alphaA onto bandedEdgesA + loopHolAlphaA
        std::vector<size_t> uniqueFaceIdxBtoA(nVB, 0);
        std::vector<size_t> uniqueFacesA;
        std::vector<std::vector<size_t>> slicesForUniqueA;
        {
            std::vector<int> faceToUniqueA(nFA, -1);
            uniqueFacesA.reserve(std::min(nVB, nFA));
            for (Vertex vB : meshB.vertices())
            {
                const size_t iB = geomB.vertexIndices[vB];
                const size_t fIdxA = geomA.faceIndices[targetFaceBtoA[vB]];
                int u = faceToUniqueA[fIdxA];
                if (u < 0)
                {
                    u = static_cast<int>(uniqueFacesA.size());
                    faceToUniqueA[fIdxA] = u;
                    uniqueFacesA.push_back(fIdxA);
                    slicesForUniqueA.emplace_back();
                }
                uniqueFaceIdxBtoA[iB] = static_cast<size_t>(u);
                slicesForUniqueA[static_cast<size_t>(u)].push_back(iB);
            }
        }
        const size_t nUniqueA = uniqueFacesA.size();
        Eigen::MatrixXd loopHolAlphaA(twoG, static_cast<Eigen::Index>(nUniqueA));
        {
            Eigen::MatrixXd rhs0A(static_cast<Eigen::Index>(nFA), 1);
            Vector<double> fCleanA = F_A_base;
            fCleanA.array() += (2.0 * M_PI - fCleanA.sum()) / static_cast<double>(nFA);
            rhs0A.col(0) = -t * fCleanA;
            rhs0A(0, 0) = 0.0;
            Eigen::MatrixXd u0AMat;
            coexactA.solvePotentialBatchThreadSafe(rhs0A, u0AMat);
            const Vector<double> u0A = u0AMat.col(0);

            constexpr size_t kBatch = 4;
            const size_t nBatchesA = (nUniqueA + kBatch - 1) / kBatch;
            parallelForRange(
                0, nBatchesA, nThreads,
                [&](size_t /*tid*/, size_t b0, size_t b1) {
                    Eigen::MatrixXd uBatch;
                    for (size_t b = b0; b < b1; ++b)
                    {
                        const size_t uStart = b * kBatch;
                        const size_t blk = std::min(kBatch, nUniqueA - uStart);
                        Eigen::MatrixXd rhsSub = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(nFA),
                                                                       static_cast<Eigen::Index>(blk));
                        for (size_t c = 0; c < blk; ++c)
                        {
                            const size_t fIdx = uniqueFacesA[uStart + c];
                            if (fIdx != 0)
                            {
                                rhsSub(static_cast<Eigen::Index>(fIdx), static_cast<Eigen::Index>(c)) = 2.0 * M_PI * t;
                            }
                        }
                        coexactA.solvePotentialBatchThreadSafe(rhsSub, uBatch);
                        uBatch.colwise() += u0A;

                        for (size_t c = 0; c < blk; ++c)
                        {
                            const size_t u = uStart + c;
                            const double* uPtr = uBatch.col(static_cast<Eigen::Index>(c)).data();

                            for (int j = 0; j < twoG; ++j)
                            {
                                double s = 0.0;
                                for (const auto& entry : loopsA[static_cast<size_t>(j)])
                                {
                                    s += entry.sign * coexactA.evalAlphaEdgeFromPotential(entry.edgeIdx, uPtr);
                                }
                                loopHolAlphaA(j, static_cast<Eigen::Index>(u)) = s;
                            }

                            for (size_t iB : slicesForUniqueA[u])
                            {
                                const uint32_t e0 = edgePtrA[iB];
                                const uint32_t e1 = edgePtrA[iB + 1];
                                for (uint32_t idx = e0; idx < e1; ++idx)
                                {
                                    const double aVal = coexactA.evalAlphaEdgeFromPotential(
                                        bandedEdgesA[idx].meshEdgeIdx, uPtr);
                                    rEdgeA[idx] = std::complex<float>(static_cast<float>(aVal), 0.0f);
                                }
                            }
                        }
                    }
                },
                1);
        }
        coexactA.releaseThreadSafeSolver();

        // 2. Compute circular-mean flat holonomies (flatHolA, flatHolB) and per-slice residual holonomies
        DenseMatrix<double> resHolB_T(twoG, static_cast<Eigen::Index>(nVA));
        DenseMatrix<double> resHolA_T(twoG, static_cast<Eigen::Index>(nVB));
        {
            const Vector<double> loopHolBaseB = evalLoopVecLocal(loopsB, poincare.baseEdgeAnglesB());
            const Eigen::MatrixXd loopHolEtaB = evalLoopMatLocal(loopsB, poincare.harmonicFormsB());
            const Eigen::MatrixXd loopHolCrossB = evalLoopMatLocal(loopsB, poincare.crossCoefficientsB());
            const DenseMatrix<double> crossHolB = poincare.vertexPotentialsA() * loopHolCrossB.transpose(); // (nVA x 2g)

            if (options.initializeFlatHolonomyFromMap)
            {
                std::vector<std::complex<double>> meanExpB(static_cast<size_t>(twoG), {0.0, 0.0});
                for (size_t iA = 0; iA < nVA; ++iA)
                {
                    const Eigen::Index rowA = static_cast<Eigen::Index>(iA);
                    const double mA = massA(rowA);
                    const Eigen::Index uB = static_cast<Eigen::Index>(uniqueFaceIdxAtoB[iA]);
                    for (int k = 0; k < twoG; ++k)
                    {
                        const double hol = loopHolBaseB(k) + loopHolAlphaB(k, uB) + crossHolB(rowA, k);
                        meanExpB[static_cast<size_t>(k)] += mA * std::polar(1.0, hol);
                    }
                }
                for (int k = 0; k < twoG; ++k)
                {
                    if (std::abs(meanExpB[static_cast<size_t>(k)]) > 1e-12)
                    {
                        flatHolB(k) = -std::arg(meanExpB[static_cast<size_t>(k)]);
                    }
                }
            }

            if (options.removeResidualSliceHolonomyOnInit)
            {
                const Vector<double> loopHolBasePlusFlatB = loopHolBaseB + loopHolEtaB * flatHolB;
                for (size_t iA = 0; iA < nVA; ++iA)
                {
                    const Eigen::Index rowA = static_cast<Eigen::Index>(iA);
                    const Eigen::Index uB = static_cast<Eigen::Index>(uniqueFaceIdxAtoB[iA]);
                    for (int k = 0; k < twoG; ++k)
                    {
                        const double hol = loopHolBasePlusFlatB(k) + loopHolAlphaB(k, uB) + crossHolB(rowA, k);
                        resHolB_T(k, rowA) = wrapToPiLocal(hol);
                    }
                }
            }
            else
            {
                resHolB_T.setZero();
            }

            const Vector<double> loopHolBaseA = evalLoopVecLocal(loopsA, poincare.baseEdgeAnglesA());
            const Eigen::MatrixXd loopHolEtaA = evalLoopMatLocal(loopsA, poincare.harmonicFormsA());
            const Eigen::MatrixXd loopHolCrossA = evalLoopMatLocal(loopsA, poincare.crossCoefficientsA());
            const DenseMatrix<double> crossHolA = poincare.vertexPotentialsB() * loopHolCrossA.transpose(); // (nVB x 2g)

            if (options.initializeFlatHolonomyFromMap)
            {
                std::vector<std::complex<double>> meanExpA(static_cast<size_t>(twoG), {0.0, 0.0});
                for (size_t iB = 0; iB < nVB; ++iB)
                {
                    const Eigen::Index colB = static_cast<Eigen::Index>(iB);
                    const double mB = massB(colB);
                    const Eigen::Index uA = static_cast<Eigen::Index>(uniqueFaceIdxBtoA[iB]);
                    for (int j = 0; j < twoG; ++j)
                    {
                        const double hol = loopHolBaseA(j) + loopHolAlphaA(j, uA) + crossHolA(colB, j);
                        meanExpA[static_cast<size_t>(j)] += mB * std::polar(1.0, hol);
                    }
                }
                for (int j = 0; j < twoG; ++j)
                {
                    if (std::abs(meanExpA[static_cast<size_t>(j)]) > 1e-12)
                    {
                        flatHolA(j) = -std::arg(meanExpA[static_cast<size_t>(j)]);
                    }
                }
            }

            if (options.removeResidualSliceHolonomyOnInit)
            {
                const Vector<double> loopHolBasePlusFlatA = loopHolBaseA + loopHolEtaA * flatHolA;
                for (size_t iB = 0; iB < nVB; ++iB)
                {
                    const Eigen::Index colB = static_cast<Eigen::Index>(iB);
                    const Eigen::Index uA = static_cast<Eigen::Index>(uniqueFaceIdxBtoA[iB]);
                    for (int j = 0; j < twoG; ++j)
                    {
                        const double hol = loopHolBasePlusFlatA(j) + loopHolAlphaA(j, uA) + crossHolA(colB, j);
                        resHolA_T(j, colB) = wrapToPiLocal(hol);
                    }
                }
            }
            else
            {
                resHolA_T.setZero();
            }
        }

        // 3. Finalize precomputed unit complex trivial-connection transports rInit in-place on rEdgeA, rEdgeB
        {
            const Vector<double> basePlusFlatA = poincare.baseEdgeAnglesA() + poincare.harmonicFormsA() * flatHolA;
            const Vector<double> basePlusFlatB = poincare.baseEdgeAnglesB() + poincare.harmonicFormsB() * flatHolB;
            const DenseMatrix<double>& crossA_T = poincare.crossCoefficientsATransposed();
            const DenseMatrix<double>& crossB_T = poincare.crossCoefficientsBTransposed();
            const DenseMatrix<double>& thetaA_T = poincare.vertexPotentialsATransposed();
            const DenseMatrix<double>& thetaB_T = poincare.vertexPotentialsBTransposed();
            const DenseMatrix<double> etaA_T = poincare.harmonicFormsA().transpose();
            const DenseMatrix<double> etaB_T = poincare.harmonicFormsB().transpose();
            const bool remRes = options.removeResidualSliceHolonomyOnInit;

            parallelForRange(
                0, nVB, nThreads,
                [&](size_t /*tid*/, size_t bBegin, size_t bEnd) {
                    for (size_t iB = bBegin; iB < bEnd; ++iB)
                    {
                        const auto thB = thetaB_T.col(static_cast<Eigen::Index>(iB));
                        const auto rhA = resHolA_T.col(static_cast<Eigen::Index>(iB));
                        for (uint32_t idx = edgePtrA[iB]; idx < edgePtrA[iB + 1]; ++idx)
                        {
                            const Eigen::Index eIdx = static_cast<Eigen::Index>(bandedEdgesA[idx].meshEdgeIdx);
                            double phi = basePlusFlatA(eIdx)
                                       + crossA_T.col(eIdx).dot(thB)
                                       + static_cast<double>(rEdgeA[idx].real());
                            if (remRes) phi -= etaA_T.col(eIdx).dot(rhA);
                            rEdgeA[idx] = std::complex<float>(static_cast<float>(std::cos(phi)),
                                                              static_cast<float>(std::sin(phi)));
                        }
                    }
                },
                16);

            parallelForRange(
                0, nVA, nThreads,
                [&](size_t /*tid*/, size_t aBegin, size_t aEnd) {
                    for (size_t iA = aBegin; iA < aEnd; ++iA)
                    {
                        const auto thA = thetaA_T.col(static_cast<Eigen::Index>(iA));
                        const auto rhB = resHolB_T.col(static_cast<Eigen::Index>(iA));
                        for (uint32_t idx = edgePtrB[iA]; idx < edgePtrB[iA + 1]; ++idx)
                        {
                            const Eigen::Index eIdx = static_cast<Eigen::Index>(bandedEdgesB[idx].meshEdgeIdx);
                            double phi = basePlusFlatB(eIdx)
                                       + crossB_T.col(eIdx).dot(thA)
                                       + static_cast<double>(rEdgeB[idx].real());
                            if (remRes) phi -= etaB_T.col(eIdx).dot(rhB);
                            rEdgeB[idx] = std::complex<float>(static_cast<float>(std::cos(phi)),
                                                              static_cast<float>(std::sin(phi)));
                        }
                    }
                },
                16);
        }
        const auto tCoex1 = std::chrono::high_resolution_clock::now();
        solveStats.coexactStreamMs = std::chrono::duration<double, std::milli>(tCoex1 - tCoex0).count();

        // Free loopHolAlpha & resHol before BLOPEX allocates multivectors
        loopHolAlphaA.resize(0, 0);
        loopHolAlphaB.resize(0, 0);
        resHolA_T.resize(0, 0);
        resHolB_T.resize(0, 0);

        // 4. BFS parallel-transport warm start + Banded BLOPEX (scoped so BLOPEX temps free before L-BFGS!)
        {
            LargeBuffer<std::complex<double>> x0;

            if (options.useBfsWarmStart)
            {
                const auto tWs0 = std::chrono::high_resolution_clock::now();
                x0.resize(nTotal, false);
                std::fill(x0.data(), x0.data() + nTotal, std::complex<double>(1.0, 0.0));
                std::vector<uint8_t> visitedGlobal(nTotal, 0);

                std::vector<uint32_t> seedB(nVA, 0);
                for (Vertex vA : meshA.vertices())
                {
                    seedB[geomA.vertexIndices[vA]] =
                        static_cast<uint32_t>(geomB.vertexIndices[targetFaceAtoB[vA].halfedge().tailVertex()]);
                }

                // Step 4a: Parallel 2D BFS within every B-slice using precomputed rInitB
                parallelForRange(
                    0, nVA, nThreads,
                    [&](size_t /*tid*/, size_t aBegin, size_t aEnd) {
                        std::vector<uint32_t> vertToLoc(nVB, UINT32_MAX);
                        std::vector<uint32_t> locPtr, locNbr, locEdge;
                        std::vector<int8_t> locSign;
                        std::vector<uint8_t> locVis;
                        std::vector<uint32_t> q;

                        for (size_t iA = aBegin; iA < aEnd; ++iA)
                        {
                            const uint32_t r0 = sliceRowPtrA[iA];
                            const uint32_t r1 = sliceRowPtrA[iA + 1];
                            const uint32_t nLoc = r1 - r0;
                            if (nLoc == 0) continue;

                            for (uint32_t l = 0; l < nLoc; ++l) vertToLoc[sliceColB[r0 + l]] = l;

                            const uint32_t e0 = edgePtrB[iA];
                            const uint32_t e1 = edgePtrB[iA + 1];
                            locPtr.assign(nLoc + 1, 0);
                            for (uint32_t idx = e0; idx < e1; ++idx)
                            {
                                const uint32_t u = vertToLoc[entryB[bandedEdgesB[idx].idTail]];
                                const uint32_t v = vertToLoc[entryB[bandedEdgesB[idx].idTip]];
                                locPtr[u + 1]++;
                                locPtr[v + 1]++;
                            }
                            for (uint32_t l = 0; l < nLoc; ++l) locPtr[l + 1] += locPtr[l];
                            const uint32_t nAdj = locPtr[nLoc];
                            locNbr.resize(nAdj);
                            locEdge.resize(nAdj);
                            locSign.resize(nAdj);
                            std::vector<uint32_t> cur = locPtr;
                            for (uint32_t idx = e0; idx < e1; ++idx)
                            {
                                const uint32_t u = vertToLoc[entryB[bandedEdgesB[idx].idTail]];
                                const uint32_t v = vertToLoc[entryB[bandedEdgesB[idx].idTip]];
                                const uint32_t p0 = cur[u]++;
                                locNbr[p0] = v;
                                locEdge[p0] = idx;
                                locSign[p0] = 1;
                                const uint32_t p1 = cur[v]++;
                                locNbr[p1] = u;
                                locEdge[p1] = idx;
                                locSign[p1] = -1;
                            }

                            uint32_t sLoc = vertToLoc[seedB[iA]];
                            if (sLoc == UINT32_MAX) sLoc = 0;
                            locVis.assign(nLoc, 0);
                            q.clear();
                            q.reserve(nLoc);

                            locVis[sLoc] = 1;
                            const uint32_t seedId = sliceIdA[r0 + sLoc];
                            x0[seedId] = std::complex<double>(1.0, 0.0);
                            visitedGlobal[seedId] = 1;
                            q.push_back(sLoc);

                            for (size_t qh = 0; qh < q.size(); ++qh)
                            {
                                const uint32_t uLoc = q[qh];
                                const std::complex<double> zU = x0[sliceIdA[r0 + uLoc]];
                                for (uint32_t p = locPtr[uLoc]; p < locPtr[uLoc + 1]; ++p)
                                {
                                    const uint32_t vLoc = locNbr[p];
                                    if (locVis[vLoc]) continue;
                                    locVis[vLoc] = 1;
                                    const std::complex<float> rf = rEdgeB[locEdge[p]];
                                    const std::complex<double> rd(rf.real(), rf.imag());
                                    const std::complex<double> r = (locSign[p] > 0) ? rd : std::conj(rd);
                                    const uint32_t vId = sliceIdA[r0 + vLoc];
                                    x0[vId] = r * zU;
                                    visitedGlobal[vId] = 1;
                                    q.push_back(vLoc);
                                }
                            }

                            for (uint32_t l = 0; l < nLoc; ++l) vertToLoc[sliceColB[r0 + l]] = UINT32_MAX;
                        }
                    },
                    16);

                // Step 4b: Compute optimal inter-slice phase transport S[iE] across A-edges
                const size_t nChunksB = computeParallelChunkCount(0, nVB, nThreads, 16);
                std::vector<std::vector<std::complex<double>>> partialS(nChunksB);
                parallelForRange(
                    0, nVB, nThreads,
                    [&](size_t tid, size_t bBegin, size_t bEnd) {
                        std::vector<std::complex<double>> localS(nEA, std::complex<double>(0.0, 0.0));
                        for (size_t iB = bBegin; iB < bEnd; ++iB)
                        {
                            const double mB = massB(static_cast<Eigen::Index>(iB));
                            for (uint32_t idx = edgePtrA[iB]; idx < edgePtrA[iB + 1]; ++idx)
                            {
                                const BandedEdge& e = bandedEdgesA[idx];
                                if (visitedGlobal[e.idTail] && visitedGlobal[e.idTip])
                                {
                                    const std::complex<double> rA(rEdgeA[idx].real(), rEdgeA[idx].imag());
                                    localS[e.meshEdgeIdx] +=
                                        mB * (rA * x0[e.idTail]) * std::conj(x0[e.idTip]);
                                }
                            }
                        }
                        partialS[tid] = std::move(localS);
                    },
                    16);

                std::vector<std::complex<double>> edgeS(nEA, std::complex<double>(0.0, 0.0));
                for (size_t tid = 0; tid < nChunksB; ++tid)
                {
                    if (partialS[tid].size() != nEA) continue;
                    for (size_t iE = 0; iE < nEA; ++iE) edgeS[iE] += partialS[tid][iE];
                }
                partialS.clear();

                // Step 4c: 1D BFS + 20 sweeps of weighted angular synchronization on A slice phases
                struct AdjAEntry
                {
                    uint32_t nb;
                    uint32_t edgeIdx;
                    int8_t sign;
                };
                std::vector<std::vector<AdjAEntry>> adjA(nVA);
                for (size_t iE = 0; iE < nEA; ++iE)
                {
                    const auto& e = edgesA[iE];
                    adjA[e.iTail].push_back(AdjAEntry{static_cast<uint32_t>(e.iTip), static_cast<uint32_t>(iE), 1});
                    adjA[e.iTip].push_back(AdjAEntry{static_cast<uint32_t>(e.iTail), static_cast<uint32_t>(iE), -1});
                }

                std::vector<std::complex<double>> slicePhase(nVA, std::complex<double>(1.0, 0.0));
                std::vector<uint8_t> visA(nVA, 0);
                std::vector<uint32_t> qA;
                qA.reserve(nVA);
                visA[0] = 1;
                qA.push_back(0);
                for (size_t qh = 0; qh < qA.size(); ++qh)
                {
                    const uint32_t cur = qA[qh];
                    const std::complex<double> pCur = slicePhase[cur];
                    for (const auto& ae : adjA[cur])
                    {
                        if (visA[ae.nb]) continue;
                        visA[ae.nb] = 1;
                        const std::complex<double> tr =
                            (ae.sign > 0) ? edgeS[ae.edgeIdx] : std::conj(edgeS[ae.edgeIdx]);
                        const double mag = std::abs(tr);
                        slicePhase[ae.nb] = ((mag > 1e-15) ? (tr / mag) : std::complex<double>(1.0, 0.0)) * pCur;
                        qA.push_back(ae.nb);
                    }
                }

                std::vector<std::complex<double>> nextPhase(nVA);
                for (int iter = 0; iter < 20; ++iter)
                {
                    for (size_t iA = 0; iA < nVA; ++iA)
                    {
                        std::complex<double> acc(0.0, 0.0);
                        for (const auto& ae : adjA[iA])
                        {
                            const std::complex<double> tFromNb =
                                (ae.sign > 0) ? std::conj(edgeS[ae.edgeIdx]) : edgeS[ae.edgeIdx];
                            acc += edgesA[ae.edgeIdx].weight * tFromNb * slicePhase[ae.nb];
                        }
                        const double mag = std::abs(acc);
                        nextPhase[iA] = (mag > 1e-15) ? (acc / mag) : slicePhase[iA];
                    }
                    slicePhase.swap(nextPhase);
                }

                // Apply slice phases to all visited entries
                parallelForRange(
                    0, nTotal, nThreads,
                    [&](size_t /*tid*/, size_t pBegin, size_t pEnd) {
                        for (size_t p = pBegin; p < pEnd; ++p)
                        {
                            if (visitedGlobal[p])
                            {
                                x0[p] *= slicePhase[entryA[p]];
                            }
                        }
                    },
                    4096);

                // Fill any collar vertices disconnected within their B-slice by propagating along bandedEdgesA
                for (int pass = 0; pass < 4; ++pass)
                {
                    size_t filled = 0;
                    for (size_t idx = 0; idx < bandedEdgesA.size(); ++idx)
                    {
                        const BandedEdge& e = bandedEdgesA[idx];
                        if (visitedGlobal[e.idTail] && !visitedGlobal[e.idTip])
                        {
                            const std::complex<double> rA(rEdgeA[idx].real(), rEdgeA[idx].imag());
                            x0[e.idTip] = rA * x0[e.idTail];
                            visitedGlobal[e.idTip] = 1;
                            ++filled;
                        }
                        else if (visitedGlobal[e.idTip] && !visitedGlobal[e.idTail])
                        {
                            const std::complex<double> rA(rEdgeA[idx].real(), rEdgeA[idx].imag());
                            x0[e.idTail] = std::conj(rA) * x0[e.idTip];
                            visitedGlobal[e.idTail] = 1;
                            ++filled;
                        }
                    }
                    if (filled == 0) break;
                }

                const auto tWs1 = std::chrono::high_resolution_clock::now();
                solveStats.warmStartMs = std::chrono::duration<double, std::milli>(tWs1 - tWs0).count();
            }

            // Build exact banded mass diagonal & exact banded Laplacian diagonal (Jacobi preconditioner)
            LargeBuffer<double> massDiag(nTotal, false);
            LargeBuffer<double> lapDiag(nTotal, true);

            parallelForRange(
                0, nTotal, nThreads,
                [&](size_t /*tid*/, size_t pBegin, size_t pEnd) {
                    for (size_t p = pBegin; p < pEnd; ++p)
                    {
                        massDiag[p] = massA(static_cast<Eigen::Index>(entryA[p])) *
                                      massB(static_cast<Eigen::Index>(entryB[p]));
                    }
                },
                4096);

            // Accumulate exact subgraph Laplacian diagonal cleanly (Pass 1 disjoint iB, Pass 2 disjoint iA)
            parallelForRange(
                0, nVB, nThreads,
                [&](size_t /*tid*/, size_t bBegin, size_t bEnd) {
                    for (size_t iB = bBegin; iB < bEnd; ++iB)
                    {
                        const double mB = massB(static_cast<Eigen::Index>(iB));
                        for (uint32_t idx = edgePtrA[iB]; idx < edgePtrA[iB + 1]; ++idx)
                        {
                            const BandedEdge& e = bandedEdgesA[idx];
                            const double W = mB * edgesA[e.meshEdgeIdx].weight;
                            lapDiag[e.idTail] += W;
                            lapDiag[e.idTip] += W;
                        }
                    }
                },
                16);
            parallelForRange(
                0, nVA, nThreads,
                [&](size_t /*tid*/, size_t aBegin, size_t aEnd) {
                    for (size_t iA = aBegin; iA < aEnd; ++iA)
                    {
                        const double mA = massA(static_cast<Eigen::Index>(iA));
                        for (uint32_t idx = edgePtrB[iA]; idx < edgePtrB[iA + 1]; ++idx)
                        {
                            const BandedEdge& e = bandedEdgesB[idx];
                            const double W = mA * edgesB[e.meshEdgeIdx].weight;
                            lapDiag[e.idTail] += W;
                            lapDiag[e.idTip] += W;
                        }
                    }
                },
                16);

            LargeBuffer<double> jacobiInv(nTotal, false);
            parallelForRange(
                0, nTotal, nThreads,
                [&](size_t /*tid*/, size_t pBegin, size_t pEnd) {
                    for (size_t p = pBegin; p < pEnd; ++p)
                    {
                        const double d = lapDiag[p];
                        jacobiInv[p] = (d > 1e-12) ? (1.0 / d) : 1.0;
                    }
                },
                4096);
            lapDiag.reset();

            int matvecCount = 0;
            auto energyMatvecInPlace = [&](Eigen::Ref<const ComplexVector> x, Eigen::Ref<ComplexVector> y) {
                const std::complex<double>* xp = x.data();
                std::complex<double>* yp = y.data();

                // Zero y in parallel
                parallelForRange(
                    0, nTotal, nThreads,
                    [yp](size_t, size_t b0, size_t b1) {
                        std::fill(yp + b0, yp + b1, std::complex<double>(0.0, 0.0));
                    },
                    8192);

                // Pass 1: A-edges grouped by iB (disjoint IDs per iB -> lock-free & deterministic)
                parallelForRange(
                    0, nVB, nThreads,
                    [&](size_t /*tid*/, size_t bBegin, size_t bEnd) {
                        for (size_t iB = bBegin; iB < bEnd; ++iB)
                        {
                            const double mB = massB(static_cast<Eigen::Index>(iB));
                            for (uint32_t idx = edgePtrA[iB]; idx < edgePtrA[iB + 1]; ++idx)
                            {
                                const BandedEdge& e = bandedEdgesA[idx];
                                const std::complex<double> r(rEdgeA[idx].real(), rEdgeA[idx].imag());
                                const double W = mB * edgesA[e.meshEdgeIdx].weight;
                                const std::complex<double> diff = xp[e.idTip] - r * xp[e.idTail];
                                yp[e.idTip] += W * diff;
                                yp[e.idTail] -= W * std::conj(r) * diff;
                            }
                        }
                    },
                    16);

                // Pass 2: B-edges grouped by iA (disjoint IDs per iA -> lock-free & deterministic)
                parallelForRange(
                    0, nVA, nThreads,
                    [&](size_t /*tid*/, size_t aBegin, size_t aEnd) {
                        for (size_t iA = aBegin; iA < aEnd; ++iA)
                        {
                            const double mA = massA(static_cast<Eigen::Index>(iA));
                            for (uint32_t idx = edgePtrB[iA]; idx < edgePtrB[iA + 1]; ++idx)
                            {
                                const BandedEdge& e = bandedEdgesB[idx];
                                const std::complex<double> r(rEdgeB[idx].real(), rEdgeB[idx].imag());
                                const double W = mA * edgesB[e.meshEdgeIdx].weight;
                                const std::complex<double> diff = xp[e.idTip] - r * xp[e.idTail];
                                yp[e.idTip] += W * diff;
                                yp[e.idTail] -= W * std::conj(r) * diff;
                            }
                        }
                    },
                    16);

                ++matvecCount;
            };

            auto massMatvecInPlace = [&](Eigen::Ref<const ComplexVector> x, Eigen::Ref<ComplexVector> y) {
                const double* mp = massDiag.data();
                const std::complex<double>* xp = x.data();
                std::complex<double>* yp = y.data();
                parallelForRange(
                    0, nTotal, nThreads,
                    [mp, xp, yp](size_t, size_t b0, size_t b1) {
                        for (size_t i = b0; i < b1; ++i) yp[i] = mp[i] * xp[i];
                    },
                    8192);
            };

            auto precondMatvecInPlace = [&](Eigen::Ref<const ComplexVector> x, Eigen::Ref<ComplexVector> y) {
                const double* pp = jacobiInv.data();
                const std::complex<double>* xp = x.data();
                std::complex<double>* yp = y.data();
                parallelForRange(
                    0, nTotal, nThreads,
                    [pp, xp, yp](size_t, size_t b0, size_t b1) {
                        for (size_t i = b0; i < b1; ++i) yp[i] = pp[i] * xp[i];
                    },
                    8192);
            };

            const auto tBlop0 = std::chrono::high_resolution_clock::now();
            psi.resize(nTotal, false);
            smallestEigenvectorBLOPEXInPlaceRaw(
                energyMatvecInPlace, massMatvecInPlace, nTotal,
                static_cast<size_t>(options.blopexMaxIterations), psi.data(),
                options.blopexTol, options.verbose, 1, nThreads,
                precondMatvecInPlace,
                x0.empty() ? nullptr : x0.data(), x0.size());
            const auto tBlop1 = std::chrono::high_resolution_clock::now();
            solveStats.blopexMs = std::chrono::duration<double, std::milli>(tBlop1 - tBlop0).count();
            solveStats.blopexMatvecs = matvecCount;

            // Rescale psi so band-mass-weighted RMS modulus is 1.0 (matches unit-modulus collar & double well!)
            double totalMass = 0.0;
            double weightedNorm2 = 0.0;
            for (size_t p = 0; p < nTotal; ++p)
            {
                const double m = massDiag[p];
                totalMass += m;
                weightedNorm2 += m * std::norm(psi[p]);
            }
            const double rms = std::sqrt(weightedNorm2 / std::max(totalMass, 1e-30));
            if (std::isfinite(rms) && rms > 1e-15)
            {
                const double invRms = 1.0 / rms;
                for (size_t p = 0; p < nTotal; ++p) psi[p] *= invRms;
            }
        }
#ifdef __APPLE__
        malloc_zone_pressure_relief(nullptr, 0);
#endif

        // 5. Overwrite rEdgeA, rEdgeB in-place with exact fine Poincare edge transports using (flatHolA, flatHolB)
        const auto tPoin0 = std::chrono::high_resolution_clock::now();
        {
            const Vector<double> basePlusFlatA = poincare.baseEdgeAnglesA() + poincare.harmonicFormsA() * flatHolA;
            const Vector<double> basePlusFlatB = poincare.baseEdgeAnglesB() + poincare.harmonicFormsB() * flatHolB;
            const DenseMatrix<double>& crossA_T = poincare.crossCoefficientsATransposed();
            const DenseMatrix<double>& crossB_T = poincare.crossCoefficientsBTransposed();
            const DenseMatrix<double>& thetaA_T = poincare.vertexPotentialsATransposed();
            const DenseMatrix<double>& thetaB_T = poincare.vertexPotentialsBTransposed();

            parallelForRange(
                0, nVB, nThreads,
                [&](size_t /*tid*/, size_t bBegin, size_t bEnd) {
                    for (size_t iB = bBegin; iB < bEnd; ++iB)
                    {
                        const auto thB = thetaB_T.col(static_cast<Eigen::Index>(iB));
                        for (uint32_t idx = edgePtrA[iB]; idx < edgePtrA[iB + 1]; ++idx)
                        {
                            const Eigen::Index eIdx = static_cast<Eigen::Index>(bandedEdgesA[idx].meshEdgeIdx);
                            const double phi = basePlusFlatA(eIdx) + crossA_T.col(eIdx).dot(thB);
                            rEdgeA[idx] = std::complex<float>(static_cast<float>(std::cos(phi)),
                                                              static_cast<float>(std::sin(phi)));
                        }
                    }
                },
                16);

            parallelForRange(
                0, nVA, nThreads,
                [&](size_t /*tid*/, size_t aBegin, size_t aEnd) {
                    for (size_t iA = aBegin; iA < aEnd; ++iA)
                    {
                        const auto thA = thetaA_T.col(static_cast<Eigen::Index>(iA));
                        for (uint32_t idx = edgePtrB[iA]; idx < edgePtrB[iA + 1]; ++idx)
                        {
                            const Eigen::Index eIdx = static_cast<Eigen::Index>(bandedEdgesB[idx].meshEdgeIdx);
                            const double phi = basePlusFlatB(eIdx) + crossB_T.col(eIdx).dot(thA);
                            rEdgeB[idx] = std::complex<float>(static_cast<float>(std::cos(phi)),
                                                              static_cast<float>(std::sin(phi)));
                        }
                    }
                },
                16);
        }

        // Normalize outer 1-ring Dirichlet collar to unit modulus and freeze
        collarPsi.resize(nTotal - nInt);
        for (size_t p = nInt; p < nTotal; ++p)
        {
            const std::complex<double> z = psi[p];
            const double mag = std::abs(z);
            const std::complex<double> zUnit = (mag > 1e-12) ? (z / mag) : std::complex<double>(1.0, 0.0);
            psi[p] = zUnit;
            collarPsi[p - nInt] = zUnit;
        }
        const auto tPoin1 = std::chrono::high_resolution_clock::now();
        solveStats.poincarePrepMs = std::chrono::duration<double, std::milli>(tPoin1 - tPoin0).count();

        // 6. Pre-solve exact Stokes' theorem winding verification on all slices
        const auto tStk0 = std::chrono::high_resolution_clock::now();
        verifyStokesWinding();
        const auto tStk1 = std::chrono::high_resolution_clock::now();
        solveStats.stokesCheckMs = std::chrono::duration<double, std::milli>(tStk1 - tStk0).count();
    }

    void BandedPoincareSolver::verifyStokesWinding()
    {
        const int nThreads = options.numThreads;
        const std::complex<double>* zPtr = psi.data();

        // A -> B slices (sum discrete vortex degrees over bandedFacesB[iA])
        const size_t nChunksA = computeParallelChunkCount(0, nVA, nThreads, 16);
        std::vector<size_t> okChunksA(nChunksA, 0);
        parallelForRange(
            0, nVA, nThreads,
            [&](size_t tid, size_t aBegin, size_t aEnd) {
                std::vector<uint32_t> vertToId(nVB, UINT32_MAX);
                std::vector<uint32_t> edgeToRIdx(nEB, UINT32_MAX);
                size_t localOk = 0;

                for (size_t iA = aBegin; iA < aEnd; ++iA)
                {
                    const uint32_t r0 = sliceRowPtrA[iA];
                    const uint32_t r1 = sliceRowPtrA[iA + 1];
                    for (uint32_t k = r0; k < r1; ++k) vertToId[sliceColB[k]] = sliceIdA[k];

                    const uint32_t e0 = edgePtrB[iA];
                    const uint32_t e1 = edgePtrB[iA + 1];
                    for (uint32_t k = e0; k < e1; ++k) edgeToRIdx[bandedEdgesB[k].meshEdgeIdx] = k;

                    int netDeg = 0;
                    bool sliceIntegral = true;
                    for (uint32_t fK = facePtrB[iA]; fK < facePtrB[iA + 1]; ++fK)
                    {
                        const FlatFace& ff = flatFacesB[bandedFacesB[fK]];
                        double indexTwoform = ff.curv;
                        for (int c = 0; c < 3; ++c)
                        {
                            const uint32_t idU = vertToId[ff.v[c]];
                            const uint32_t idV = vertToId[ff.v[(c + 1) % 3]];
                            const uint32_t rIdx = edgeToRIdx[ff.e[c]];
                            const std::complex<double> rBase(rEdgeB[rIdx].real(), rEdgeB[rIdx].imag());
                            const std::complex<double> rho = (ff.s[c] > 0) ? rBase : std::conj(rBase);
                            indexTwoform += std::arg(zPtr[idV] * std::conj(rho * zPtr[idU]));
                        }
                        const CheckedWinding cw = roundCheckedWinding(indexTwoform / (2.0 * M_PI));
                        if (!cw.integral) sliceIntegral = false;
                        netDeg += cw.degree;
                    }
                    if (sliceIntegral && netDeg == 1) ++localOk;

                    for (uint32_t k = r0; k < r1; ++k) vertToId[sliceColB[k]] = UINT32_MAX;
                    for (uint32_t k = e0; k < e1; ++k) edgeToRIdx[bandedEdgesB[k].meshEdgeIdx] = UINT32_MAX;
                }
                okChunksA[tid] = localOk;
            },
            16);

        size_t degOkA = 0;
        for (size_t c : okChunksA) degOkA += c;

        // B -> A slices (sum discrete vortex degrees over bandedFacesA[iB])
        const size_t nChunksB = computeParallelChunkCount(0, nVB, nThreads, 16);
        std::vector<size_t> okChunksB(nChunksB, 0);
        parallelForRange(
            0, nVB, nThreads,
            [&](size_t tid, size_t bBegin, size_t bEnd) {
                std::vector<uint32_t> vertToId(nVA, UINT32_MAX);
                std::vector<uint32_t> edgeToRIdx(nEA, UINT32_MAX);
                size_t localOk = 0;

                for (size_t iB = bBegin; iB < bEnd; ++iB)
                {
                    const uint32_t c0 = sliceColPtrB[iB];
                    const uint32_t c1 = sliceColPtrB[iB + 1];
                    for (uint32_t k = c0; k < c1; ++k) vertToId[sliceRowA[k]] = sliceIdB[k];

                    const uint32_t e0 = edgePtrA[iB];
                    const uint32_t e1 = edgePtrA[iB + 1];
                    for (uint32_t k = e0; k < e1; ++k) edgeToRIdx[bandedEdgesA[k].meshEdgeIdx] = k;

                    int netDeg = 0;
                    bool sliceIntegral = true;
                    for (uint32_t fK = facePtrA[iB]; fK < facePtrA[iB + 1]; ++fK)
                    {
                        const FlatFace& ff = flatFacesA[bandedFacesA[fK]];
                        double indexTwoform = ff.curv;
                        for (int c = 0; c < 3; ++c)
                        {
                            const uint32_t idU = vertToId[ff.v[c]];
                            const uint32_t idV = vertToId[ff.v[(c + 1) % 3]];
                            const uint32_t rIdx = edgeToRIdx[ff.e[c]];
                            const std::complex<double> rBase(rEdgeA[rIdx].real(), rEdgeA[rIdx].imag());
                            const std::complex<double> rho = (ff.s[c] > 0) ? rBase : std::conj(rBase);
                            indexTwoform += std::arg(zPtr[idV] * std::conj(rho * zPtr[idU]));
                        }
                        const CheckedWinding cw = roundCheckedWinding(indexTwoform / (2.0 * M_PI));
                        if (!cw.integral) sliceIntegral = false;
                        netDeg += cw.degree;
                    }
                    if (sliceIntegral && netDeg == 1) ++localOk;

                    for (uint32_t k = c0; k < c1; ++k) vertToId[sliceRowA[k]] = UINT32_MAX;
                    for (uint32_t k = e0; k < e1; ++k) edgeToRIdx[bandedEdgesA[k].meshEdgeIdx] = UINT32_MAX;
                }
                okChunksB[tid] = localOk;
            },
            16);

        size_t degOkB = 0;
        for (size_t c : okChunksB) degOkB += c;

        solveStats.collarDegOkA = degOkA;
        solveStats.collarDegOkB = degOkB;
    }

    double BandedPoincareSolver::evaluateDirichletAndDW(const std::complex<double>* xInterior,
                                                        std::complex<double>* gInterior,
                                                        double eps,
                                                        int numThreads) const
    {
        const Vector<double>& massA = poincare.lumpedMassA();
        const Vector<double>& massB = poincare.lumpedMassB();
        const std::vector<IndexedEdge>& edgesA = poincare.edgeListA();
        const std::vector<IndexedEdge>& edgesB = poincare.edgeListB();
        const std::complex<double>* colPtr = collarPsi.data();
        const uint32_t nInt32 = static_cast<uint32_t>(nInt);

        auto getZ = [xInterior, colPtr, nInt32](uint32_t id) -> std::complex<double> {
            return (id < nInt32) ? xInterior[id] : colPtr[id - nInt32];
        };

        // Zero gradient buffer in parallel
        parallelForRange(
            0, nInt, numThreads,
            [gInterior](size_t, size_t b0, size_t b1) {
                std::fill(gInterior + b0, gInterior + b1, std::complex<double>(0.0, 0.0));
            },
            8192);

        double energy = 0.0;

        // Pass 1: A-edges grouped by iB (disjoint entry IDs per iB -> lock-free, bit-exact 1T vs NT)
        {
            const size_t nChunks = computeParallelChunkCount(0, nVB, numThreads, 16);
            std::vector<double> localE(nChunks, 0.0);
            parallelForRange(
                0, nVB, numThreads,
                [&](size_t tid, size_t bBegin, size_t bEnd) {
                    double eLoc = 0.0;
                    for (size_t iB = bBegin; iB < bEnd; ++iB)
                    {
                        const double mB = massB(static_cast<Eigen::Index>(iB));
                        for (uint32_t idx = edgePtrA[iB]; idx < edgePtrA[iB + 1]; ++idx)
                        {
                            const BandedEdge& e = bandedEdgesA[idx];
                            if (e.idTail >= nInt32 && e.idTip >= nInt32) continue;
                            const std::complex<double> r(rEdgeA[idx].real(), rEdgeA[idx].imag());
                            const std::complex<double> zTail = getZ(e.idTail);
                            const std::complex<double> zTip = getZ(e.idTip);
                            const std::complex<double> diff = zTip - r * zTail;
                            const double W = mB * edgesA[e.meshEdgeIdx].weight;
                            eLoc += 0.5 * W * std::norm(diff);
                            if (e.idTip < nInt32) gInterior[e.idTip] += W * diff;
                            if (e.idTail < nInt32) gInterior[e.idTail] -= W * std::conj(r) * diff;
                        }
                    }
                    localE[tid] = eLoc;
                },
                16);
            for (double v : localE) energy += v;
        }

        // Pass 2: B-edges grouped by iA (disjoint entry IDs per iA -> lock-free, bit-exact 1T vs NT)
        {
            const size_t nChunks = computeParallelChunkCount(0, nVA, numThreads, 16);
            std::vector<double> localE(nChunks, 0.0);
            parallelForRange(
                0, nVA, numThreads,
                [&](size_t tid, size_t aBegin, size_t aEnd) {
                    double eLoc = 0.0;
                    for (size_t iA = aBegin; iA < aEnd; ++iA)
                    {
                        const double mA = massA(static_cast<Eigen::Index>(iA));
                        for (uint32_t idx = edgePtrB[iA]; idx < edgePtrB[iA + 1]; ++idx)
                        {
                            const BandedEdge& e = bandedEdgesB[idx];
                            if (e.idTail >= nInt32 && e.idTip >= nInt32) continue;
                            const std::complex<double> r(rEdgeB[idx].real(), rEdgeB[idx].imag());
                            const std::complex<double> zTail = getZ(e.idTail);
                            const std::complex<double> zTip = getZ(e.idTip);
                            const std::complex<double> diff = zTip - r * zTail;
                            const double W = mA * edgesB[e.meshEdgeIdx].weight;
                            eLoc += 0.5 * W * std::norm(diff);
                            if (e.idTip < nInt32) gInterior[e.idTip] += W * diff;
                            if (e.idTail < nInt32) gInterior[e.idTail] -= W * std::conj(r) * diff;
                        }
                    }
                    localE[tid] = eLoc;
                },
                16);
            for (double v : localE) energy += v;
        }

        // Pass 3: Double-well potential on interior entries p in [0, nInt)
        {
            const bool usePin = hasLandmarks && pinningV.size() == nInt;
            const double* vPtr = usePin ? pinningV.data() : nullptr;
            const uint32_t* eAPtr = entryA.data();
            const uint32_t* eBPtr = entryB.data();
            const double* mAPtr = massA.data();
            const double* mBPtr = massB.data();

            const size_t nChunks = computeParallelChunkCount(0, nInt, numThreads, 4096);
            std::vector<double> localDW(nChunks, 0.0);
            parallelForRange(
                0, nInt, numThreads,
                [&](size_t tid, size_t pBegin, size_t pEnd) {
                    double dwLoc = 0.0;
                    for (size_t p = pBegin; p < pEnd; ++p)
                    {
                        const std::complex<double> zVal = xInterior[p];
                        const double Vp = usePin ? vPtr[p] : 1.0;
                        const double u = std::norm(zVal) - Vp;
                        const double mAB = mAPtr[eAPtr[p]] * mBPtr[eBPtr[p]];
                        dwLoc += mAB * u * u;
                        gInterior[p] += (eps * mAB * u) * zVal;
                    }
                    localDW[tid] = dwLoc;
                },
                4096);

            double dwSum = 0.0;
            for (double v : localDW) dwSum += v;
            energy += 0.25 * eps * dwSum;
        }

        return energy;
    }

    double BandedPoincareSolver::evaluateEnergyAndGradient(const Vector<double>& x,
                                                           Vector<double>& gOut,
                                                           double epsilonCoef,
                                                           int numThreadsOverride) const
    {
        if (static_cast<size_t>(x.size()) != 2 * nInt)
        {
            throw std::runtime_error("BandedPoincareSolver::evaluateEnergyAndGradient: x size mismatch");
        }
        if (gOut.size() != x.size()) gOut.resize(x.size());

        const int nt = (numThreadsOverride >= 0) ? numThreadsOverride : options.numThreads;
        const auto* xC = reinterpret_cast<const std::complex<double>*>(x.data());
        auto* gC = reinterpret_cast<std::complex<double>*>(gOut.data());
        return evaluateDirichletAndDW(xC, gC, epsilonCoef * EPSILON0, nt);
    }

    double BandedPoincareSolver::lbfgsCostFunctionRaw(void* instance,
                                                      const double* x,
                                                      double* gOut,
                                                      int /*n*/)
    {
        auto* self = static_cast<BandedPoincareSolver*>(instance);
        self->solveStats.costFnCalls++;
        const auto* xC = reinterpret_cast<const std::complex<double>*>(x);
        auto* gC = reinterpret_cast<std::complex<double>*>(gOut);
        return self->evaluateDirichletAndDW(xC, gC, self->activeEpsilon, self->options.numThreads);
    }

    Vector<double> BandedPoincareSolver::packInteriorReal() const
    {
        Vector<double> x(static_cast<Eigen::Index>(2 * nInt));
        auto* dst = reinterpret_cast<std::complex<double>*>(x.data());
        std::copy(psi.data(), psi.data() + nInt, dst);
        return x;
    }

    void BandedPoincareSolver::unpackInteriorReal(const Vector<double>& x)
    {
        if (static_cast<size_t>(x.size()) != 2 * nInt)
        {
            throw std::runtime_error("BandedPoincareSolver::unpackInteriorReal: size mismatch");
        }
        if (psi.size() != nTotal) psi.resize(nTotal, false);
        const auto* src = reinterpret_cast<const std::complex<double>*>(x.data());
        std::copy(src, src + nInt, psi.data());
        std::copy(collarPsi.begin(), collarPsi.end(), psi.data() + nInt);
    }

    void BandedPoincareSolver::optimize(double epsilonCoef)
    {
        if (psi.size() != nTotal || collarPsi.size() != nTotal - nInt)
        {
            throw std::runtime_error("BandedPoincareSolver::optimize: call initializeFromTargetFaces() first");
        }

        const auto t0 = std::chrono::high_resolution_clock::now();
        activeEpsilon = epsilonCoef * EPSILON0;

        LargeBuffer<double> xBuf(2 * nInt, false);
        std::copy(psi.data(), psi.data() + nInt, reinterpret_cast<std::complex<double>*>(xBuf.data()));
        // Release full psi buffer during L-BFGS to minimize Peak RSS
        psi.reset();

        lbfgs::lbfgs_parameter_t params;
        params.mem_size = std::max(3, options.lbfgsMemSize);
        params.g_epsilon = 1.0e-6;
        params.past = 3;
        params.delta = 1.0e-8;
        params.max_iterations = options.maxIterations;
        params.num_threads = options.numThreads;

        solveStats.lbfgsIters = 0;
        auto progressCb = [](void* inst, const double*, const double* gPtr, int n,
                             const double fx, const double, const int k, const int) -> int {
            auto* self = static_cast<BandedPoincareSolver*>(inst);
            self->solveStats.lbfgsIters = k;
            if (self->options.verbose && (k == 1 || k % 25 == 0))
            {
                const double gInf = Eigen::Map<const Vector<double>>(gPtr, n).cwiseAbs().maxCoeff();
                std::cout << "  [Banded L-BFGS] iter=" << k
                          << " f=" << std::setprecision(6) << fx
                          << " |g|_inf=" << std::setprecision(3) << gInf << std::endl;
            }
            return 0;
        };

        double finalEnergy = 0.0;
        int ret = lbfgs::lbfgs_optimize_raw(
            xBuf.data(), static_cast<int>(2 * nInt), finalEnergy,
            lbfgsCostFunctionRaw, progressCb, this, params);

        psi.resize(nTotal, false);
        std::copy(reinterpret_cast<const std::complex<double>*>(xBuf.data()),
                  reinterpret_cast<const std::complex<double>*>(xBuf.data()) + nInt,
                  psi.data());
        std::copy(collarPsi.begin(), collarPsi.end(), psi.data() + nInt);
        xBuf.reset();
#ifdef __APPLE__
        malloc_zone_pressure_relief(nullptr, 0);
#endif
        const auto t1 = std::chrono::high_resolution_clock::now();
        solveStats.solveMs += std::chrono::duration<double, std::milli>(t1 - t0).count();
        solveStats.finalEnergy = finalEnergy;
        solveStats.lbfgsRet = ret;
    }

    std::pair<VertexData<SurfacePoint>, VertexData<SurfacePoint>>
    BandedPoincareSolver::extractCorrespondence(ExtractionStats* outStats)
    {
        const auto t0 = std::chrono::high_resolution_clock::now();
        const int nThreads = options.numThreads;
        const std::complex<double>* zPtr = psi.data();
        const uint32_t nInt32 = static_cast<uint32_t>(nInt);

        VertexData<SurfacePoint> posA(meshA);
        VertexData<SurfacePoint> posB(meshB);

        ExtractionStats localStats;
        localStats.nSlicesA = nVA;
        localStats.nSlicesB = nVB;

        std::vector<Vertex> vertsA(nVA), vertsB(nVB);
        for (Vertex v : meshA.vertices()) vertsA[geomA.vertexIndices[v]] = v;
        for (Vertex v : meshB.vertices()) vertsB[geomB.vertexIndices[v]] = v;

        const bool haveExtA = (extGeomA.mesh.nVertices() == nVA);
        const bool haveExtB = (extGeomB.mesh.nVertices() == nVB);
        std::vector<Vector3> extPosA(haveExtA ? nVA : 0, Vector3{0.0, 0.0, 0.0});
        std::vector<Vector3> extPosB(haveExtB ? nVB : 0, Vector3{0.0, 0.0, 0.0});
        if (haveExtA)
        {
            for (Vertex v : meshA.vertices())
            {
                extPosA[geomA.vertexIndices[v]] = extGeomA.vertexPositions[extGeomA.mesh.vertex(v.getIndex())];
            }
        }
        if (haveExtB)
        {
            for (Vertex v : meshB.vertices())
            {
                extPosB[geomB.vertexIndices[v]] = extGeomB.vertexPositions[extGeomB.mesh.vertex(v.getIndex())];
            }
        }

        struct VortexCand
        {
            uint32_t faceIdx;
            int degree;
            SurfacePoint sp;
            double minAbs;
            Vector3 pos3D;
            bool touchesCollar;
        };

        auto resolveMulti = [&](const std::vector<Vertex>& srcVerts,
                                const VertexData<size_t>& srcVInd,
                                const std::vector<FlatFace>& dstFaces,
                                bool haveDstExt,
                                std::vector<SurfacePoint>& outSP,
                                std::vector<uint8_t>& outTouchesCollar,
                                const std::vector<Vector3>& resolvedPos,
                                const std::vector<uint8_t>& resolvedKind,
                                const std::vector<std::vector<VortexCand>>& multiPos,
                                const std::vector<std::vector<VortexCand>>& multiNeg) {
            auto sharesVert = [&](uint32_t f1, uint32_t f2) -> bool {
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b)
                        if (dstFaces[f1].v[a] == dstFaces[f2].v[b]) return true;
                return false;
            };

            const size_t nSrc = srcVerts.size();
            for (size_t iS = 0; iS < nSrc; ++iS)
            {
                const auto& posCands = multiPos[iS];
                if (posCands.size() <= 1) continue;
                const auto& negCands = multiNeg[iS];

                Vector3 centroid{0.0, 0.0, 0.0};
                size_t nNbr = 0;
                if (haveDstExt)
                {
                    for (Vertex nb : srcVerts[iS].adjacentVertices())
                    {
                        const size_t nbIdx = srcVInd[nb];
                        if (resolvedKind[nbIdx] == 2)
                        {
                            centroid += resolvedPos[nbIdx];
                            ++nNbr;
                        }
                    }
                    if (nNbr == 0)
                    {
                        for (Vertex nb : srcVerts[iS].adjacentVertices())
                        {
                            const size_t nbIdx = srcVInd[nb];
                            if (resolvedKind[nbIdx] >= 1)
                            {
                                centroid += resolvedPos[nbIdx];
                                ++nNbr;
                            }
                        }
                    }
                    if (nNbr > 0) centroid /= static_cast<double>(nNbr);
                }
                const bool hasCentroid = (haveDstExt && nNbr > 0);

                size_t bestIdx = 0;
                bool bestIso = false;
                double bestDist = std::numeric_limits<double>::infinity();
                double bestMinAbs = std::numeric_limits<double>::infinity();

                for (size_t k = 0; k < posCands.size(); ++k)
                {
                    bool iso = true;
                    for (const auto& nc : negCands)
                    {
                        if (sharesVert(posCands[k].faceIdx, nc.faceIdx))
                        {
                            iso = false;
                            break;
                        }
                    }
                    const double dist = hasCentroid ? (posCands[k].pos3D - centroid).norm() : 0.0;
                    bool better = false;
                    if (k == 0) better = true;
                    else if (iso != bestIso) better = iso;
                    else if (hasCentroid && std::abs(dist - bestDist) > 1e-9 * std::max(1.0, bestDist))
                        better = (dist < bestDist);
                    else if (posCands[k].minAbs < bestMinAbs) better = true;

                    if (better)
                    {
                        bestIdx = k;
                        bestIso = iso;
                        bestDist = dist;
                        bestMinAbs = posCands[k].minAbs;
                    }
                }
                outSP[iS] = posCands[bestIdx].sp;
                outTouchesCollar[iS] = posCands[bestIdx].touchesCollar ? 1 : 0;
            }
        };

        // A -> B banded extraction
        std::vector<SurfacePoint> outA(nVA);
        std::vector<uint8_t> touchA(nVA, 0);
        std::vector<Vector3> resolvedPosA(nVA, Vector3{0.0, 0.0, 0.0});
        std::vector<uint8_t> resolvedKindA(nVA, 0);
        std::vector<std::vector<VortexCand>> multiPosA(nVA), multiNegA(nVA);
        const size_t nChunksA = computeParallelChunkCount(0, nVA, nThreads, 16);
        std::vector<ExtractionStats> chunkStatsA(nChunksA);

        parallelForRange(
            0, nVA, nThreads,
            [&](size_t tid, size_t aBegin, size_t aEnd) {
                ExtractionStats st;
                std::vector<uint32_t> vertToId(nVB, UINT32_MAX);
                std::vector<uint32_t> edgeToRIdx(nEB, UINT32_MAX);

                for (size_t iA = aBegin; iA < aEnd; ++iA)
                {
                    const uint32_t r0 = sliceRowPtrA[iA];
                    const uint32_t r1 = sliceRowPtrA[iA + 1];
                    for (uint32_t k = r0; k < r1; ++k) vertToId[sliceColB[k]] = sliceIdA[k];

                    const uint32_t e0 = edgePtrB[iA];
                    const uint32_t e1 = edgePtrB[iA + 1];
                    for (uint32_t k = e0; k < e1; ++k) edgeToRIdx[bandedEdgesB[k].meshEdgeIdx] = k;

                    std::vector<VortexCand> posCands, negCands;
                    int posCount = 0, negCount = 0, totalNonZero = 0;

                    for (uint32_t fK = facePtrB[iA]; fK < facePtrB[iA + 1]; ++fK)
                    {
                        const uint32_t fIdx = bandedFacesB[fK];
                        const FlatFace& ff = flatFacesB[fIdx];
                        double xi[3];
                        double indexTwoform = ff.curv;
                        uint32_t ids[3];
                        for (int c = 0; c < 3; ++c)
                        {
                            ids[c] = vertToId[ff.v[c]];
                        }
                        for (int c = 0; c < 3; ++c)
                        {
                            const uint32_t idU = ids[c];
                            const uint32_t idV = ids[(c + 1) % 3];
                            const uint32_t rIdx = edgeToRIdx[ff.e[c]];
                            const std::complex<double> rBase(rEdgeB[rIdx].real(), rEdgeB[rIdx].imag());
                            const std::complex<double> rho = (ff.s[c] > 0) ? rBase : std::conj(rBase);
                            xi[c] = std::arg(zPtr[idV] * std::conj(rho * zPtr[idU]));
                            indexTwoform += xi[c];
                        }
                        const CheckedWinding cw = roundCheckedWinding(indexTwoform / (2.0 * M_PI));
                        if (cw.residual > st.maxWindingResidual) st.maxWindingResidual = cw.residual;
                        if (!cw.integral) st.nonIntegralWindingA++;
                        const int deg = cw.degree;
                        if (deg != 0)
                        {
                            totalNonZero++;
                            const double a0 = std::abs(zPtr[ids[0]]);
                            const double a1 = std::abs(zPtr[ids[1]]);
                            const double a2 = std::abs(zPtr[ids[2]]);
                            Vector3 bc = locateSingularity(xi[0], xi[1], xi[2], ff.curv, a0, a1, a2);
                            const double minA = std::min({a0, a1, a2});
                            const Vector3 p3 = haveExtB
                                ? (bc.x * extPosB[ff.v[0]] + bc.y * extPosB[ff.v[1]] + bc.z * extPosB[ff.v[2]])
                                : Vector3{0.0, 0.0, 0.0};
                            const bool tCol = (ids[0] >= nInt32 || ids[1] >= nInt32 || ids[2] >= nInt32);
                            if (deg > 0)
                            {
                                posCount += deg;
                                posCands.push_back(VortexCand{fIdx, deg, SurfacePoint(ff.face, bc), minA, p3, tCol});
                            }
                            else
                            {
                                negCount += -deg;
                                negCands.push_back(VortexCand{fIdx, deg, SurfacePoint(ff.face, bc), minA, p3, tCol});
                            }
                        }
                    }

                    if (posCands.size() == 1)
                    {
                        outA[iA] = posCands[0].sp;
                        touchA[iA] = posCands[0].touchesCollar ? 1 : 0;
                        resolvedPosA[iA] = posCands[0].pos3D;
                        resolvedKindA[iA] = negCands.empty() ? 2 : 1;
                    }
                    else if (posCands.size() > 1)
                    {
                        multiPosA[iA] = std::move(posCands);
                        multiNegA[iA] = std::move(negCands);
                    }
                    else if (!negCands.empty())
                    {
                        outA[iA] = negCands[0].sp;
                        touchA[iA] = negCands[0].touchesCollar ? 1 : 0;
                        st.negativeOnlyA++; // not a correspondence; reported so the caller can fail the run
                    }

                    st.totalPosZerosA += posCount;
                    st.totalNegZerosA += negCount;
                    if (totalNonZero == 0) st.missingA++;
                    else if (posCount == 1 && negCount == 0 && totalNonZero == 1) st.uniquePlusOneA++;
                    else st.extraVortexSlicesA++;

                    for (uint32_t k = r0; k < r1; ++k) vertToId[sliceColB[k]] = UINT32_MAX;
                    for (uint32_t k = e0; k < e1; ++k) edgeToRIdx[bandedEdgesB[k].meshEdgeIdx] = UINT32_MAX;
                }
                chunkStatsA[tid] = st;
            },
            16);

        resolveMulti(vertsA, geomA.vertexIndices, flatFacesB, haveExtB,
                     outA, touchA, resolvedPosA, resolvedKindA, multiPosA, multiNegA);

        size_t collarTouchCountA = 0;
        for (size_t iA = 0; iA < nVA; ++iA)
        {
            posA[vertsA[iA]] = outA[iA];
            collarTouchCountA += touchA[iA];
        }
        for (const auto& cs : chunkStatsA)
        {
            localStats.totalPosZerosA += cs.totalPosZerosA;
            localStats.totalNegZerosA += cs.totalNegZerosA;
            localStats.missingA += cs.missingA;
            localStats.uniquePlusOneA += cs.uniquePlusOneA;
            localStats.negativeOnlyA += cs.negativeOnlyA;
            localStats.extraVortexSlicesA += cs.extraVortexSlicesA;
            localStats.nonIntegralWindingA += cs.nonIntegralWindingA;
            if (cs.maxWindingResidual > localStats.maxWindingResidual)
                localStats.maxWindingResidual = cs.maxWindingResidual;
        }

        // B -> A banded extraction
        std::vector<SurfacePoint> outB(nVB);
        std::vector<uint8_t> touchB(nVB, 0);
        std::vector<Vector3> resolvedPosB(nVB, Vector3{0.0, 0.0, 0.0});
        std::vector<uint8_t> resolvedKindB(nVB, 0);
        std::vector<std::vector<VortexCand>> multiPosB(nVB), multiNegB(nVB);
        const size_t nChunksB = computeParallelChunkCount(0, nVB, nThreads, 16);
        std::vector<ExtractionStats> chunkStatsB(nChunksB);

        parallelForRange(
            0, nVB, nThreads,
            [&](size_t tid, size_t bBegin, size_t bEnd) {
                ExtractionStats st;
                std::vector<uint32_t> vertToId(nVA, UINT32_MAX);
                std::vector<uint32_t> edgeToRIdx(nEA, UINT32_MAX);

                for (size_t iB = bBegin; iB < bEnd; ++iB)
                {
                    const uint32_t c0 = sliceColPtrB[iB];
                    const uint32_t c1 = sliceColPtrB[iB + 1];
                    for (uint32_t k = c0; k < c1; ++k) vertToId[sliceRowA[k]] = sliceIdB[k];

                    const uint32_t e0 = edgePtrA[iB];
                    const uint32_t e1 = edgePtrA[iB + 1];
                    for (uint32_t k = e0; k < e1; ++k) edgeToRIdx[bandedEdgesA[k].meshEdgeIdx] = k;

                    std::vector<VortexCand> posCands, negCands;
                    int posCount = 0, negCount = 0, totalNonZero = 0;

                    for (uint32_t fK = facePtrA[iB]; fK < facePtrA[iB + 1]; ++fK)
                    {
                        const uint32_t fIdx = bandedFacesA[fK];
                        const FlatFace& ff = flatFacesA[fIdx];
                        double xi[3];
                        double indexTwoform = ff.curv;
                        uint32_t ids[3];
                        for (int c = 0; c < 3; ++c)
                        {
                            ids[c] = vertToId[ff.v[c]];
                        }
                        for (int c = 0; c < 3; ++c)
                        {
                            const uint32_t idU = ids[c];
                            const uint32_t idV = ids[(c + 1) % 3];
                            const uint32_t rIdx = edgeToRIdx[ff.e[c]];
                            const std::complex<double> rBase(rEdgeA[rIdx].real(), rEdgeA[rIdx].imag());
                            const std::complex<double> rho = (ff.s[c] > 0) ? rBase : std::conj(rBase);
                            xi[c] = std::arg(zPtr[idV] * std::conj(rho * zPtr[idU]));
                            indexTwoform += xi[c];
                        }
                        const CheckedWinding cw = roundCheckedWinding(indexTwoform / (2.0 * M_PI));
                        if (cw.residual > st.maxWindingResidual) st.maxWindingResidual = cw.residual;
                        if (!cw.integral) st.nonIntegralWindingB++;
                        const int deg = cw.degree;
                        if (deg != 0)
                        {
                            totalNonZero++;
                            const double a0 = std::abs(zPtr[ids[0]]);
                            const double a1 = std::abs(zPtr[ids[1]]);
                            const double a2 = std::abs(zPtr[ids[2]]);
                            Vector3 bc = locateSingularity(xi[0], xi[1], xi[2], ff.curv, a0, a1, a2);
                            const double minA = std::min({a0, a1, a2});
                            const Vector3 p3 = haveExtA
                                ? (bc.x * extPosA[ff.v[0]] + bc.y * extPosA[ff.v[1]] + bc.z * extPosA[ff.v[2]])
                                : Vector3{0.0, 0.0, 0.0};
                            const bool tCol = (ids[0] >= nInt32 || ids[1] >= nInt32 || ids[2] >= nInt32);
                            if (deg > 0)
                            {
                                posCount += deg;
                                posCands.push_back(VortexCand{fIdx, deg, SurfacePoint(ff.face, bc), minA, p3, tCol});
                            }
                            else
                            {
                                negCount += -deg;
                                negCands.push_back(VortexCand{fIdx, deg, SurfacePoint(ff.face, bc), minA, p3, tCol});
                            }
                        }
                    }

                    if (posCands.size() == 1)
                    {
                        outB[iB] = posCands[0].sp;
                        touchB[iB] = posCands[0].touchesCollar ? 1 : 0;
                        resolvedPosB[iB] = posCands[0].pos3D;
                        resolvedKindB[iB] = negCands.empty() ? 2 : 1;
                    }
                    else if (posCands.size() > 1)
                    {
                        multiPosB[iB] = std::move(posCands);
                        multiNegB[iB] = std::move(negCands);
                    }
                    else if (!negCands.empty())
                    {
                        outB[iB] = negCands[0].sp;
                        touchB[iB] = negCands[0].touchesCollar ? 1 : 0;
                        st.negativeOnlyB++;
                    }

                    st.totalPosZerosB += posCount;
                    st.totalNegZerosB += negCount;
                    if (totalNonZero == 0) st.missingB++;
                    else if (posCount == 1 && negCount == 0 && totalNonZero == 1) st.uniquePlusOneB++;
                    else st.extraVortexSlicesB++;

                    for (uint32_t k = c0; k < c1; ++k) vertToId[sliceRowA[k]] = UINT32_MAX;
                    for (uint32_t k = e0; k < e1; ++k) edgeToRIdx[bandedEdgesA[k].meshEdgeIdx] = UINT32_MAX;
                }
                chunkStatsB[tid] = st;
            },
            16);

        resolveMulti(vertsB, geomB.vertexIndices, flatFacesA, haveExtA,
                     outB, touchB, resolvedPosB, resolvedKindB, multiPosB, multiNegB);

        size_t collarTouchCountB = 0;
        for (size_t iB = 0; iB < nVB; ++iB)
        {
            posB[vertsB[iB]] = outB[iB];
            collarTouchCountB += touchB[iB];
        }
        for (const auto& cs : chunkStatsB)
        {
            localStats.totalPosZerosB += cs.totalPosZerosB;
            localStats.totalNegZerosB += cs.totalNegZerosB;
            localStats.missingB += cs.missingB;
            localStats.uniquePlusOneB += cs.uniquePlusOneB;
            localStats.negativeOnlyB += cs.negativeOnlyB;
            localStats.extraVortexSlicesB += cs.extraVortexSlicesB;
            localStats.nonIntegralWindingB += cs.nonIntegralWindingB;
            if (cs.maxWindingResidual > localStats.maxWindingResidual)
                localStats.maxWindingResidual = cs.maxWindingResidual;
        }

        const auto t1 = std::chrono::high_resolution_clock::now();
        solveStats.extractMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        solveStats.collarTouchA = collarTouchCountA;
        solveStats.collarTouchB = collarTouchCountB;

        if (outStats != nullptr) *outStats = localStats;
        return std::make_pair(posA, posB);
    }
} // namespace minimalmatching
