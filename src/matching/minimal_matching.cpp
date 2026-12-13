#include "matching/penalty_modes.h"
#include "minimal_matching.h"
#include "matching/spectral_initializer.h"

#include "linebundle/connection_laplacian.h"
#include "linebundle/singularity_locator.h"

#include "geometrycentral/numerical/linear_algebra_utilities.h"
#include "geometrycentral/surface/heat_method_distance.h"
#include "geometrycentral/utilities/timing.h"

#include "utilities/lbfgs.h"
#include "utilities/blopex.h"
#include "utilities/parallel_for.h"

#include <array>
#include <queue>
#include <algorithm>
#include <cassert>
#include <limits>
#include <sstream>
#include <vector>
#ifdef __APPLE__
#include <malloc/malloc.h>
#endif

namespace
{
    ComplexVector slicewiseMatrixVectorProduct(const std::vector<SparseMatrix<Complex>>& matrixASlice,
                                 const std::vector<SparseMatrix<Complex>>& matrixBSlice,
                                 const Vector<double>& massA,
                                 const Vector<double>& massB,
                                 const ComplexVector* potentialDiag,
                                 double potentialScale,
                                 size_t nA,
                                 size_t nB,
                                 const ComplexVector& x)
    {
        ComplexVector y = ComplexVector::Zero(static_cast<Eigen::Index>(nA * nB));

        ComplexVector xB(static_cast<Eigen::Index>(nB));
        for (size_t iA = 0; iA < nA; ++iA) {
            for (size_t iB = 0; iB < nB; ++iB) {
                xB(static_cast<Eigen::Index>(iB)) = x(static_cast<Eigen::Index>(iA + iB * nA));
            }

            ComplexVector yB = matrixASlice[iA] * xB;
            for (size_t iB = 0; iB < nB; ++iB) {
                y(static_cast<Eigen::Index>(iA + iB * nA)) += massA(static_cast<Eigen::Index>(iA)) * yB(static_cast<Eigen::Index>(iB));
            }
        }

        for (size_t iB = 0; iB < nB; ++iB) {
            Eigen::Index offset = static_cast<Eigen::Index>(iB * nA);
            ComplexVector xA = x.segment(offset, static_cast<Eigen::Index>(nA));
            ComplexVector yA = matrixBSlice[iB] * xA;
            y.segment(offset, static_cast<Eigen::Index>(nA)) += massB(static_cast<Eigen::Index>(iB)) * yA;
        }

        if (potentialDiag != nullptr && potentialScale != 0.) {
            y += potentialScale * potentialDiag->cwiseProduct(x);
        }

        return y;
    }
}

namespace minimalmatching
{
    namespace
    {
        double wrapToPi(double a)
        {
            a = std::fmod(a + M_PI, 2.0 * M_PI);
            if (a <= 0.0) a += 2.0 * M_PI;
            return a - M_PI;
        }

        // The solver computes orientation-preserving maps only; a mirrored target cannot be matched as given.
        std::string mirroredInputMessage(const char* context, const std::string& evidence)
        {
            std::ostringstream oss;
            oss << context << ": the target looks like a mirror image of the source (" << evidence << "). "
                << "This solver computes orientation-preserving maps, so a left/right pair cannot be matched as given. "
                << "Mirror one mesh first (negate one coordinate and reverse the vertex order of every face), "
                << "then run again.";
            return oss.str();
        }

        // True when a reflected pose fits at least 3 % better than the best rotation.
        bool reflectionClearlyBetter(double properCost, double improperCost)
        {
            return properCost > 0.0 && improperCost < 0.97 * properCost;
        }

        // Evidence about the inferred homology map that every initializer must act on or record.
        void recordPhiEvidence(const char* context, const PhiInferenceResult& phiRes, InitDiagnostics& diag)
        {
            if (phiRes.antiSymplecticAtoB)
            {
                // The repair step can turn a reflection into a symplectic matrix, so this is a stop even when
                // the returned Phi passes the symplectic check.
                throw std::runtime_error(mirroredInputMessage(
                    context, "the initial map reverses orientation on the handles: Phi^T J_B Phi == -J_A"));
            }
            diag.phiRepaired = (phiRes.repairedColsAtoB > 0 || phiRes.repairedColsBtoA > 0) &&
                               !phiRes.rawReverseConsistent;
            diag.phiRepairedCols = phiRes.repairedColsAtoB + phiRes.repairedColsBtoA;
            diag.phiRawReverseChecked = true;
            diag.phiRawReverseConsistent = phiRes.rawReverseConsistent;
        }

        // Records the rigid pose search of PROCRUSTES mode.
        //
        // The pose costs alone never stop a run. On a near-symmetric bone a reflected pose can fit far better
        // than every rotation the search tried simply because the search missed the right rotation: the
        // six-subject pelvis atlas test (P3.4a) has a correctly oriented subject with a reflection cost of
        // 1.5e2 against 4.4e2, and it registers to 0.15 mean edge lengths. The costs raise a warning; a stop
        // needs homological evidence (recordPhiEvidence, or no symplectic map at all).
        void recordPoseSearchResult(const char* context, const ProcrustesInitResult& procRes, InitDiagnostics& diag)
        {
            diag.poseSearchRan = true;
            diag.bestProperPoseCost = procRes.bestProperPoseCost;
            diag.bestImproperPoseCost = procRes.bestImproperPoseCost;
            diag.poseAmbiguous = procRes.poseAmbiguous;
            diag.nearTiedProperPoses = procRes.nearTiedProperPoses;
            diag.reflectionFitsBetter = !procRes.poseAmbiguous &&
                                        reflectionClearlyBetter(procRes.bestProperPoseCost, procRes.bestImproperPoseCost);
            std::cout << std::scientific << std::setprecision(3) << "[" << context << "] Pose check: best rotation cost="
                      << procRes.bestProperPoseCost << ", best reflection cost=" << procRes.bestImproperPoseCost
                      << ", tied rotations=" << procRes.nearTiedProperPoses << std::defaultfloat << std::endl;
        }

        // A supplied Phi is kept even when the initial correspondence implies a different one; say so.
        void noteExplicitPhiDisagreementImpl(const char* context, const PhiInferenceResult& phiRes, bool explicitPhiActive,
                                             const Eigen::MatrixXi& activePhi, InitDiagnostics& diag)
        {
            if (explicitPhiActive)
            {
                // The inferred map is not the one used, so how it was obtained is not a caveat on the result.
                diag.phiRepaired = false;
                diag.phiRepairedCols = 0;
                diag.phiRawReverseChecked = false;
                diag.phiRawReverseConsistent = true;
            }
            if (!explicitPhiActive || phiRes.PhiAtoB.size() == 0 || phiRes.PhiAtoB == activePhi) return;
            diag.explicitPhiDisagrees = true;
            std::cerr << "[" << context << "] Warning: the supplied homology map (--phi) differs from the one implied by "
                      << "the initial correspondence" << (phiRes.symplecticAtoB ? "" : " (which is itself not symplectic)")
                      << ". The supplied map is used; check that the .phi file belongs to this pair of meshes."
                      << std::endl;
        }

        std::string formatNonSymplecticDiagnostic(const char* context,
                                                  const Eigen::MatrixXi& Phi,
                                                  const Eigen::MatrixXi& J_A,
                                                  const Eigen::MatrixXi& J_B)
        {
            std::ostringstream oss;
            oss << context << ": homology map Phi is NOT symplectic (Phi^T * J_B * Phi != J_A).\n"
                << "Inferred/provided Phi (" << Phi.rows() << "x" << Phi.cols() << "):\n"
                << Phi << "\n";
            if (Phi.rows() == J_B.rows() && Phi.cols() == J_A.rows())
            {
                const Eigen::MatrixXi residual = Phi.transpose() * J_B * Phi - J_A;
                oss << "Residual (Phi^T * J_B * Phi - J_A):\n" << residual << "\n";
            }
            else
            {
                oss << "Dimension mismatch: expected " << J_B.rows() << "x" << J_A.rows() << ".\n";
            }
            if (Phi.rows() == J_B.rows() && Phi.cols() == J_A.rows() &&
                CohomologyBasis::isAntiSymplectic(Phi, J_A, J_B))
            {
                oss << "This matrix reverses orientation (Phi^T * J_B * Phi == -J_A): the target is a mirror image of "
                    << "the source, or one mesh has inverted face winding. Mirror one mesh (negate one coordinate and "
                    << "reverse the vertex order of every face) and run again.";
            }
            else
            {
                oss << "Likely causes, most common first: (1) the target is a mirror image of the source (a left/right "
                    << "pair); (2) the initial correspondence is too poor near a handle - add landmarks or try another "
                    << "--init-mode; (3) an explicit --phi file that does not belong to this pair of meshes.";
            }
            return oss.str();
        }

        void computeClosestFacesParallel(ManifoldSurfaceMesh& srcMesh,
                                         const VertexData<Vector3>& srcPos,
                                         ManifoldSurfaceMesh& dstMesh,
                                         const VertexData<Vector3>& dstPos,
                                         int numThreads,
                                         VertexData<Face>& outTargetFaces,
                                         VertexData<Vertex>* outNearestVerts)
        {
            const size_t nSrc = srcMesh.nVertices();
            const size_t nDstF = dstMesh.nFaces();

            // Pre-extract flat vertex/triangle arrays so worker threads never chase mesh pointers
            std::vector<Vertex> srcVerts(nSrc);
            std::vector<Vector3> srcCoords(nSrc);
            size_t idx = 0;
            for (Vertex v : srcMesh.vertices())
            {
                srcVerts[idx] = v;
                srcCoords[idx] = srcPos[v];
                ++idx;
            }

            struct FlatTri
            {
                Face face;
                std::array<Vertex, 3> verts;
                std::array<Vector3, 3> pts;
            };
            std::vector<FlatTri> dstTris(nDstF);
            idx = 0;
            for (Face f : dstMesh.faces())
            {
                Halfedge ij = f.halfedge();
                Halfedge jk = ij.next();
                Halfedge ki = jk.next();
                Vertex i = ij.vertex();
                Vertex j = jk.vertex();
                Vertex k = ki.vertex();
                dstTris[idx] = FlatTri{f, {i, j, k}, {dstPos[i], dstPos[j], dstPos[k]}};
                ++idx;
            }

            std::vector<Face> bestFaces(nSrc);
            std::vector<Vertex> bestVerts(outNearestVerts ? nSrc : 0);

            parallelForRange(
                0,
                nSrc,
                numThreads,
                [&](size_t /*tid*/, size_t begin, size_t end) {
                    for (size_t iv = begin; iv < end; ++iv)
                    {
                        const Vector3& q = srcCoords[iv];
                        double minDist2 = std::numeric_limits<double>::max();
                        size_t bestTriIdx = 0;
                        Vector3 bestProj{0.0, 0.0, 0.0};

                        for (size_t iF = 0; iF < nDstF; ++iF)
                        {
                            const FlatTri& tri = dstTris[iF];
                            const Vector3 proj = point2triangle_projection(q, tri.pts[0], tri.pts[1], tri.pts[2]);
                            const double d2 = (proj - q).norm2();
                            if (d2 < minDist2)
                            {
                                minDist2 = d2;
                                bestTriIdx = iF;
                                bestProj = proj;
                            }
                        }

                        const FlatTri& win = dstTris[bestTriIdx];
                        bestFaces[iv] = win.face;
                        if (outNearestVerts != nullptr)
                        {
                            double bestVD2 = (win.pts[0] - bestProj).norm2();
                            int bestCorner = 0;
                            for (int c = 1; c < 3; ++c)
                            {
                                const double vd2 = (win.pts[c] - bestProj).norm2();
                                if (vd2 < bestVD2)
                                {
                                    bestVD2 = vd2;
                                    bestCorner = c;
                                }
                            }
                            bestVerts[iv] = win.verts[bestCorner];
                        }
                    }
                },
                8);

            for (size_t iv = 0; iv < nSrc; ++iv)
            {
                outTargetFaces[srcVerts[iv]] = bestFaces[iv];
                if (outNearestVerts != nullptr)
                {
                    (*outNearestVerts)[srcVerts[iv]] = bestVerts[iv];
                }
            }
        }

        struct LoopEdgeEntry
        {
            Eigen::Index edgeIdx;
            double sign;
        };

        std::vector<std::vector<LoopEdgeEntry>> extractLoopEntries(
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
                        static_cast<Eigen::Index>(eInd[he.edge()]),
                        (he == he.edge().halfedge()) ? 1.0 : -1.0
                    });
                }
            }
            return out;
        }

        // Matrix-free slicewise connection Laplacian operator for g >= 1 BLOPEX initialization.
        // Deduplicates co-exact solves by unique target face and evaluates edge transport on the fly
        // in O((|F_unique| + g)|E| + g|V|) memory instead of O(|V||E|) sparse slice matrices.
        struct MatrixFreeInitOperator
        {
            const PoincareBundleConnection* pb = nullptr;
            size_t nA = 0, nB = 0, nEA = 0, nEB = 0;
            int twoG = 0;
            bool removeResHol = true;

            std::vector<size_t> uniqueFaceIdxAtoB; // size nA -> [0, nUniqueB)
            std::vector<size_t> uniqueFaceIdxBtoA; // size nB -> [0, nUniqueA)
            LargeBuffer<double> alphaB_flat; // nUniqueB * nEB (mmap-backed for instant OS release)
            LargeBuffer<double> alphaA_flat; // nUniqueA * nEA (mmap-backed for instant OS release)

            Vector<double> flatHolA, flatHolB;
            Vector<double> basePlusFlatA, basePlusFlatB;
            DenseMatrix<double> resHolB; // (nA x 2g)
            DenseMatrix<double> resHolA; // (nB x 2g)

            // Stacked GEMM operands for fast high-genus evaluation:
            //   basisA * coeffB_T = crossA * thetaB^T [- etaA * resHolA^T]
            //   basisB * coeffA_T = crossB * thetaA^T [- etaB * resHolB^T]
            DenseMatrix<double> basisA;   // (nEA x D)
            DenseMatrix<double> coeffB_T; // (D x nB)
            DenseMatrix<double> basisB;   // (nEB x D)
            DenseMatrix<double> coeffA_T; // (D x nA)

            void build(ManifoldSurfaceMesh& meshA,
                       ManifoldSurfaceMesh& meshB,
                       const ProductMesh& productMesh,
                       const CohomologyBasis& cohomA,
                       const CohomologyBasis& cohomB,
                       const PinnedCoexactSolver& coexactA,
                       const PinnedCoexactSolver& coexactB,
                       const PoincareBundleConnection& poincareBundle,
                       const VertexData<Face>& targetFaceAtoB,
                       const VertexData<Face>& targetFaceBtoA,
                       double blendWeight,
                       bool initFlatHolonomyFromMap,
                       bool removeResidualHolonomy,
                       const Vector<double>& currentFlatHolA,
                       const Vector<double>& currentFlatHolB)
            {
                pb = &poincareBundle;
                nA = meshA.nVertices();
                nB = meshB.nVertices();
                nEA = meshA.nEdges();
                nEB = meshB.nEdges();
                twoG = 2 * cohomA.genus;
                removeResHol = removeResidualHolonomy;

                const Vector<double>& F_A_base = poincareBundle.baseCurvatureA();
                const Vector<double>& F_B_base = poincareBundle.baseCurvatureB();
                const Vector<double>& massA = poincareBundle.lumpedMassA();
                const Vector<double>& massB = poincareBundle.lumpedMassB();

                // 1. Deduplicate unique target faces in targetFaceAtoB and solve co-exact 1-forms once each
                uniqueFaceIdxAtoB.assign(nA, 0);
                std::vector<int> faceToUniqueB(meshB.nFaces(), -1);
                std::vector<size_t> uniqueFacesB;
                uniqueFacesB.reserve(std::min(nA, meshB.nFaces()));
                for (Vertex vA : meshA.vertices())
                {
                    const size_t iA = productMesh.vInd_A[vA];
                    const size_t fIdxB = productMesh.fInd_B[targetFaceAtoB[vA]];
                    int u = faceToUniqueB[fIdxB];
                    if (u < 0)
                    {
                        u = static_cast<int>(uniqueFacesB.size());
                        faceToUniqueB[fIdxB] = u;
                        uniqueFacesB.push_back(fIdxB);
                    }
                    uniqueFaceIdxAtoB[iA] = static_cast<size_t>(u);
                }

                const size_t nUniqueB = uniqueFacesB.size();
                alphaB_flat.resize(nUniqueB * nEB, false);
                Vector<double> curvChangeB(static_cast<Eigen::Index>(meshB.nFaces()));
                for (size_t u = 0; u < nUniqueB; ++u)
                {
                    curvChangeB = -blendWeight * F_B_base;
                    curvChangeB(static_cast<Eigen::Index>(uniqueFacesB[u])) += blendWeight * (2.0 * M_PI);
                    Vector<double> aB = coexactB.solve1Form(curvChangeB);
                    std::copy(aB.data(), aB.data() + nEB, alphaB_flat.data() + u * nEB);
                }

                // 2. Deduplicate unique target faces in targetFaceBtoA and solve co-exact 1-forms once each
                uniqueFaceIdxBtoA.assign(nB, 0);
                std::vector<int> faceToUniqueA(meshA.nFaces(), -1);
                std::vector<size_t> uniqueFacesA;
                uniqueFacesA.reserve(std::min(nB, meshA.nFaces()));
                for (Vertex vB : meshB.vertices())
                {
                    const size_t iB = productMesh.vInd_B[vB];
                    const size_t fIdxA = productMesh.fInd_A[targetFaceBtoA[vB]];
                    int u = faceToUniqueA[fIdxA];
                    if (u < 0)
                    {
                        u = static_cast<int>(uniqueFacesA.size());
                        faceToUniqueA[fIdxA] = u;
                        uniqueFacesA.push_back(fIdxA);
                    }
                    uniqueFaceIdxBtoA[iB] = static_cast<size_t>(u);
                }

                const size_t nUniqueA = uniqueFacesA.size();
                alphaA_flat.resize(nUniqueA * nEA, false);
                Vector<double> curvChangeA(static_cast<Eigen::Index>(meshA.nFaces()));
                for (size_t u = 0; u < nUniqueA; ++u)
                {
                    curvChangeA = -blendWeight * F_A_base;
                    curvChangeA(static_cast<Eigen::Index>(uniqueFacesA[u])) += blendWeight * (2.0 * M_PI);
                    Vector<double> aA = coexactA.solve1Form(curvChangeA);
                    std::copy(aA.data(), aA.data() + nEA, alphaA_flat.data() + u * nEA);
                }

                // 3. Precompute linear loop integrals for O(g^2) per-slice holonomy evaluation
                auto loopsB = extractLoopEntries(cohomB, productMesh.eInd_B);
                auto loopsA = extractLoopEntries(cohomA, productMesh.eInd_A);

                auto evalLoopRaw = [](const std::vector<std::vector<LoopEdgeEntry>>& loops,
                                      const double* form) {
                    Vector<double> out(static_cast<Eigen::Index>(loops.size()));
                    for (size_t k = 0; k < loops.size(); ++k)
                    {
                        double s = 0.0;
                        for (const auto& entry : loops[k]) s += entry.sign * form[entry.edgeIdx];
                        out(static_cast<Eigen::Index>(k)) = s;
                    }
                    return out;
                };
                auto evalLoopVec = [&](const std::vector<std::vector<LoopEdgeEntry>>& loops,
                                       const Vector<double>& form) {
                    return evalLoopRaw(loops, form.data());
                };
                auto evalLoopMat = [](const std::vector<std::vector<LoopEdgeEntry>>& loops,
                                      const DenseMatrix<double>& mat) {
                    Eigen::MatrixXd out(static_cast<Eigen::Index>(loops.size()), mat.cols());
                    for (size_t k = 0; k < loops.size(); ++k)
                    {
                        for (Eigen::Index c = 0; c < mat.cols(); ++c)
                        {
                            double s = 0.0;
                            for (const auto& entry : loops[k]) s += entry.sign * mat(entry.edgeIdx, c);
                            out(static_cast<Eigen::Index>(k), c) = s;
                        }
                    }
                    return out;
                };

                // B-slice holonomies -> flatHolB and resHolB
                const Vector<double> loopHolBaseB = evalLoopVec(loopsB, poincareBundle.baseEdgeAnglesB());
                const Eigen::MatrixXd loopHolEtaB = evalLoopMat(loopsB, poincareBundle.harmonicFormsB());
                const Eigen::MatrixXd loopHolCrossB = evalLoopMat(loopsB, poincareBundle.crossCoefficientsB());
                Eigen::MatrixXd loopHolAlphaB(twoG, static_cast<Eigen::Index>(nUniqueB));
                for (size_t u = 0; u < nUniqueB; ++u)
                {
                    loopHolAlphaB.col(static_cast<Eigen::Index>(u)) = evalLoopRaw(loopsB, alphaB_flat.data() + u * nEB);
                }

                const DenseMatrix<double>& thetaA = poincareBundle.vertexPotentialsA();
                const DenseMatrix<double> crossHolB = thetaA * loopHolCrossB.transpose(); // (nA x 2g)
                flatHolB = currentFlatHolB;
                if (initFlatHolonomyFromMap)
                {
                    std::vector<std::complex<double>> meanExpB(static_cast<size_t>(twoG), {0.0, 0.0});
                    for (size_t iA = 0; iA < nA; ++iA)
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

                basePlusFlatB = poincareBundle.baseEdgeAnglesB() + poincareBundle.harmonicFormsB() * flatHolB;
                if (removeResHol)
                {
                    const Vector<double> loopHolBasePlusFlatB = loopHolBaseB + loopHolEtaB * flatHolB;
                    resHolB.resize(static_cast<Eigen::Index>(nA), twoG);
                    for (size_t iA = 0; iA < nA; ++iA)
                    {
                        const Eigen::Index rowA = static_cast<Eigen::Index>(iA);
                        const Eigen::Index uB = static_cast<Eigen::Index>(uniqueFaceIdxAtoB[iA]);
                        for (int k = 0; k < twoG; ++k)
                        {
                            const double hol = loopHolBasePlusFlatB(k) + loopHolAlphaB(k, uB) + crossHolB(rowA, k);
                            resHolB(rowA, k) = wrapToPi(hol);
                        }
                    }
                }

                // A-slice holonomies -> flatHolA and resHolA
                const Vector<double> loopHolBaseA = evalLoopVec(loopsA, poincareBundle.baseEdgeAnglesA());
                const Eigen::MatrixXd loopHolEtaA = evalLoopMat(loopsA, poincareBundle.harmonicFormsA());
                const Eigen::MatrixXd loopHolCrossA = evalLoopMat(loopsA, poincareBundle.crossCoefficientsA());
                Eigen::MatrixXd loopHolAlphaA(twoG, static_cast<Eigen::Index>(nUniqueA));
                for (size_t u = 0; u < nUniqueA; ++u)
                {
                    loopHolAlphaA.col(static_cast<Eigen::Index>(u)) = evalLoopRaw(loopsA, alphaA_flat.data() + u * nEA);
                }

                const DenseMatrix<double>& thetaB = poincareBundle.vertexPotentialsB();
                const DenseMatrix<double> crossHolA = thetaB * loopHolCrossA.transpose(); // (nB x 2g)
                flatHolA = currentFlatHolA;
                if (initFlatHolonomyFromMap)
                {
                    std::vector<std::complex<double>> meanExpA(static_cast<size_t>(twoG), {0.0, 0.0});
                    for (size_t iB = 0; iB < nB; ++iB)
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

                basePlusFlatA = poincareBundle.baseEdgeAnglesA() + poincareBundle.harmonicFormsA() * flatHolA;
                if (removeResHol)
                {
                    const Vector<double> loopHolBasePlusFlatA = loopHolBaseA + loopHolEtaA * flatHolA;
                    resHolA.resize(static_cast<Eigen::Index>(nB), twoG);
                    for (size_t iB = 0; iB < nB; ++iB)
                    {
                        const Eigen::Index colB = static_cast<Eigen::Index>(iB);
                        const Eigen::Index uA = static_cast<Eigen::Index>(uniqueFaceIdxBtoA[iB]);
                        for (int j = 0; j < twoG; ++j)
                        {
                            const double hol = loopHolBasePlusFlatA(j) + loopHolAlphaA(j, uA) + crossHolA(colB, j);
                            resHolA(colB, j) = wrapToPi(hol);
                        }
                    }
                }

                // Pack stacked GEMM matrices for fast blocked phase evaluation in applyInPlace()
                const Eigen::Index nEA_idx = static_cast<Eigen::Index>(nEA);
                const Eigen::Index nEB_idx = static_cast<Eigen::Index>(nEB);
                const Eigen::Index nA_idx = static_cast<Eigen::Index>(nA);
                const Eigen::Index nB_idx = static_cast<Eigen::Index>(nB);
                if (removeResHol)
                {
                    basisA.resize(nEA_idx, 2 * twoG);
                    basisA.leftCols(twoG) = poincareBundle.crossCoefficientsA();
                    basisA.rightCols(twoG) = -poincareBundle.harmonicFormsA();
                    coeffB_T.resize(2 * twoG, nB_idx);
                    coeffB_T.topRows(twoG) = poincareBundle.vertexPotentialsBTransposed();
                    coeffB_T.bottomRows(twoG) = resHolA.transpose();

                    basisB.resize(nEB_idx, 2 * twoG);
                    basisB.leftCols(twoG) = poincareBundle.crossCoefficientsB();
                    basisB.rightCols(twoG) = -poincareBundle.harmonicFormsB();
                    coeffA_T.resize(2 * twoG, nA_idx);
                    coeffA_T.topRows(twoG) = poincareBundle.vertexPotentialsATransposed();
                    coeffA_T.bottomRows(twoG) = resHolB.transpose();
                }
                else
                {
                    basisA = poincareBundle.crossCoefficientsA();
                    coeffB_T = poincareBundle.vertexPotentialsBTransposed();
                    basisB = poincareBundle.crossCoefficientsB();
                    coeffA_T = poincareBundle.vertexPotentialsATransposed();
                }
            }

            void applyInPlaceRaw(const std::complex<double>* xPtr, std::complex<double>* yPtr, int numThreads) const
            {
                const Vector<double>& massA = pb->lumpedMassA();
                const Vector<double>& massB = pb->lumpedMassB();
                const std::vector<IndexedEdge>& edgesA = pb->edgeListA();
                const std::vector<IndexedEdge>& edgesB = pb->edgeListB();

                const Eigen::Index nA_idx = static_cast<Eigen::Index>(nA);
                const Eigen::Index nEA_idx = static_cast<Eigen::Index>(nEA);
                const Eigen::Index nEB_idx = static_cast<Eigen::Index>(nEB);
                constexpr Eigen::Index kSliceBlock = 16;

                // Pass 1: A-slices (column-parallel over iB in [0, nB), blocked GEMM, zero contention)
                parallelForRange(
                    0,
                    nB,
                    numThreads,
                    [&](size_t /*tid*/, size_t bBegin, size_t bEnd) {
                        DenseMatrix<double> phiBlock(nEA_idx, kSliceBlock);
                        for (size_t iB0 = bBegin; iB0 < bEnd; iB0 += static_cast<size_t>(kSliceBlock))
                        {
                            const Eigen::Index colB0 = static_cast<Eigen::Index>(iB0);
                            const Eigen::Index blk = std::min(kSliceBlock, static_cast<Eigen::Index>(bEnd - iB0));

                            phiBlock.leftCols(blk).noalias() = basisA * coeffB_T.middleCols(colB0, blk);
                            phiBlock.leftCols(blk).colwise() += basePlusFlatA;

                            for (Eigen::Index c = 0; c < blk; ++c)
                            {
                                const size_t iB = iB0 + static_cast<size_t>(c);
                                const Eigen::Index colB = colB0 + c;
                                const double mB = massB(colB);
                                const std::complex<double>* xCol = xPtr + colB * nA_idx;
                                std::complex<double>* yCol = yPtr + colB * nA_idx;
                                std::fill(yCol, yCol + nA_idx, std::complex<double>(0.0, 0.0));

                                const double* phiCol = phiBlock.col(c).data();
                                const double* alphaCol = alphaA_flat.data() + uniqueFaceIdxBtoA[iB] * nEA;

                                for (size_t iE = 0; iE < nEA; ++iE)
                                {
                                    const double phi = phiCol[iE] + alphaCol[iE];
                                    const std::complex<double> r(std::cos(phi), std::sin(phi));
                                    const IndexedEdge& edge = edgesA[iE];
                                    const double W = mB * edge.weight;
                                    const std::complex<double> diff = xCol[edge.iTip] - r * xCol[edge.iTail];
                                    yCol[edge.iTip] += W * diff;
                                    yCol[edge.iTail] -= W * std::conj(r) * diff;
                                }
                            }
                        }
                    },
                    8);

                // Pass 2: B-slices (row-parallel over iA in [0, nA), blocked GEMM, zero contention)
                parallelForRange(
                    0,
                    nA,
                    numThreads,
                    [&](size_t /*tid*/, size_t aBegin, size_t aEnd) {
                        std::vector<std::complex<double>> xRow(nB);
                        std::vector<std::complex<double>> yRow(nB);
                        DenseMatrix<double> phiBlock(nEB_idx, kSliceBlock);

                        for (size_t iA0 = aBegin; iA0 < aEnd; iA0 += static_cast<size_t>(kSliceBlock))
                        {
                            const Eigen::Index rowA0 = static_cast<Eigen::Index>(iA0);
                            const Eigen::Index blk = std::min(kSliceBlock, static_cast<Eigen::Index>(aEnd - iA0));

                            phiBlock.leftCols(blk).noalias() = basisB * coeffA_T.middleCols(rowA0, blk);
                            phiBlock.leftCols(blk).colwise() += basePlusFlatB;

                            for (Eigen::Index c = 0; c < blk; ++c)
                            {
                                const size_t iA = iA0 + static_cast<size_t>(c);
                                const Eigen::Index rowA = rowA0 + c;
                                const double mA = massA(rowA);

                                for (size_t iB = 0; iB < nB; ++iB)
                                {
                                    xRow[iB] = xPtr[rowA + static_cast<Eigen::Index>(iB) * nA_idx];
                                }
                                std::fill(yRow.begin(), yRow.end(), std::complex<double>(0.0, 0.0));

                                const double* phiCol = phiBlock.col(c).data();
                                const double* alphaCol = alphaB_flat.data() + uniqueFaceIdxAtoB[iA] * nEB;

                                for (size_t iE = 0; iE < nEB; ++iE)
                                {
                                    const double phi = phiCol[iE] + alphaCol[iE];
                                    const std::complex<double> r(std::cos(phi), std::sin(phi));
                                    const IndexedEdge& edge = edgesB[iE];
                                    const double W = mA * edge.weight;
                                    const std::complex<double> diff = xRow[edge.iTip] - r * xRow[edge.iTail];
                                    yRow[edge.iTip] += W * diff;
                                    yRow[edge.iTail] -= W * std::conj(r) * diff;
                                }

                                for (size_t iB = 0; iB < nB; ++iB)
                                {
                                    yPtr[rowA + static_cast<Eigen::Index>(iB) * nA_idx] += yRow[iB];
                                }
                            }
                        }
                    },
                    8,
                    8);
            }

            void applyInPlace(Eigen::Ref<const ComplexVector> x, Eigen::Ref<ComplexVector> y, int numThreads) const
            {
                applyInPlaceRaw(x.data(), y.data(), numThreads);
            }

            ComplexVector apply(const ComplexVector& x, int numThreads) const
            {
                ComplexVector y(static_cast<Eigen::Index>(nA * nB));
                applyInPlaceRaw(x.data(), y.data(), numThreads);
                return y;
            }

            // Build a smooth unit-modulus BFS parallel-transported initial section for the flat
            // trivial connection:
            //   1. Parallel 2D BFS along every B-slice (exact zero B-slice Dirichlet energy for t=1),
            //   2. Exact optimal inter-slice phase transport across every A-edge + 1D phase sync on A.
            LargeBuffer<std::complex<double>> buildBfsWarmStart(const VertexData<Face>& targetFaceAtoB,
                                                                const ProductMesh& productMesh,
                                                                int numThreads) const
            {
                const Eigen::Index nA_idx = static_cast<Eigen::Index>(nA);
                const Eigen::Index nEA_idx = static_cast<Eigen::Index>(nEA);
                const Eigen::Index nEB_idx = static_cast<Eigen::Index>(nEB);
                LargeBuffer<std::complex<double>> x0(nA * nB, false);
                std::fill(x0.data(), x0.data() + nA * nB, std::complex<double>(1.0, 0.0));

                const Vector<double>& massB = pb->lumpedMassB();
                const std::vector<IndexedEdge>& edgesA = pb->edgeListA();
                const std::vector<IndexedEdge>& edgesB = pb->edgeListB();

                // Build CSR adjacency for meshB and meshA
                struct AdjEdge
                {
                    size_t nb;
                    size_t edgeIdx;
                    int8_t sign; // +1 if cur == iTail -> iTip, -1 if cur == iTip -> iTail
                };
                std::vector<std::vector<AdjEdge>> adjB(nB);
                for (size_t iE = 0; iE < nEB; ++iE)
                {
                    const IndexedEdge& e = edgesB[iE];
                    adjB[e.iTail].push_back(AdjEdge{e.iTip, iE, 1});
                    adjB[e.iTip].push_back(AdjEdge{e.iTail, iE, -1});
                }
                std::vector<std::vector<AdjEdge>> adjA(nA);
                for (size_t iE = 0; iE < nEA; ++iE)
                {
                    const IndexedEdge& e = edgesA[iE];
                    adjA[e.iTail].push_back(AdjEdge{e.iTip, iE, 1});
                    adjA[e.iTip].push_back(AdjEdge{e.iTail, iE, -1});
                }

                // Seed vertex on B per slice iA (corner 0 of targetFaceAtoB[vA])
                std::vector<size_t> seedB(nA, 0);
                for (Vertex vA : targetFaceAtoB.getMesh()->vertices())
                {
                    const size_t iA = productMesh.vInd_A[vA];
                    seedB[iA] = productMesh.vInd_B[targetFaceAtoB[vA].halfedge().tailVertex()];
                }

                constexpr Eigen::Index kSliceBlock = 16;

                // Pass 1: Parallel 2D BFS along every B-slice (exact zero B-slice energy when t=1)
                parallelForRange(
                    0,
                    nA,
                    numThreads,
                    [&](size_t /*tid*/, size_t aBegin, size_t aEnd) {
                        DenseMatrix<double> phiBlock(nEB_idx, kSliceBlock);
                        std::vector<std::complex<double>> rB(nEB);
                        std::vector<std::complex<double>> zSlice(nB);
                        std::vector<uint32_t> visited(nB, 0);
                        std::vector<size_t> queue(nB);
                        uint32_t stamp = 0;

                        for (size_t iA0 = aBegin; iA0 < aEnd; iA0 += static_cast<size_t>(kSliceBlock))
                        {
                            const Eigen::Index rowA0 = static_cast<Eigen::Index>(iA0);
                            const Eigen::Index blk = std::min(kSliceBlock, static_cast<Eigen::Index>(aEnd - iA0));

                            phiBlock.leftCols(blk).noalias() = basisB * coeffA_T.middleCols(rowA0, blk);
                            phiBlock.leftCols(blk).colwise() += basePlusFlatB;

                            for (Eigen::Index c = 0; c < blk; ++c)
                            {
                                const size_t iA = iA0 + static_cast<size_t>(c);
                                const Eigen::Index rowA = rowA0 + c;
                                const double* phiCol = phiBlock.col(c).data();
                                const double* alphaCol = alphaB_flat.data() + uniqueFaceIdxAtoB[iA] * nEB;

                                for (size_t iE = 0; iE < nEB; ++iE)
                                {
                                    const double phi = phiCol[iE] + alphaCol[iE];
                                    rB[iE] = std::complex<double>(std::cos(phi), std::sin(phi));
                                }

                                ++stamp;
                                const size_t sB = seedB[iA];
                                visited[sB] = stamp;
                                zSlice[sB] = std::complex<double>(1.0, 0.0);
                                size_t qHead = 0, qTail = 0;
                                queue[qTail++] = sB;
                                while (qHead < qTail)
                                {
                                    const size_t cur = queue[qHead++];
                                    const std::complex<double> zCur = zSlice[cur];
                                    for (const AdjEdge& ae : adjB[cur])
                                    {
                                        if (visited[ae.nb] == stamp) continue;
                                        visited[ae.nb] = stamp;
                                        const std::complex<double> r = (ae.sign > 0) ? rB[ae.edgeIdx] : std::conj(rB[ae.edgeIdx]);
                                        zSlice[ae.nb] = r * zCur;
                                        queue[qTail++] = ae.nb;
                                    }
                                }
                                for (size_t iB = 0; iB < nB; ++iB)
                                {
                                    x0[static_cast<size_t>(rowA + static_cast<Eigen::Index>(iB) * nA_idx)] =
                                        (visited[iB] == stamp) ? zSlice[iB] : std::complex<double>(1.0, 0.0);
                                }
                            }
                        }
                    },
                    8,
                    8);

                // Pass 2: Compute optimal inter-slice phase transport S[iE] across every A-edge
                const size_t nChunksB = computeParallelChunkCount(0, nB, numThreads, 8);
                std::vector<std::vector<std::complex<double>>> partialS(nChunksB);

                parallelForRange(
                    0,
                    nB,
                    numThreads,
                    [&](size_t tid, size_t bBegin, size_t bEnd) {
                        std::vector<std::complex<double>> localS(nEA, std::complex<double>(0.0, 0.0));
                        DenseMatrix<double> phiBlock(nEA_idx, kSliceBlock);

                        for (size_t iB0 = bBegin; iB0 < bEnd; iB0 += static_cast<size_t>(kSliceBlock))
                        {
                            const Eigen::Index colB0 = static_cast<Eigen::Index>(iB0);
                            const Eigen::Index blk = std::min(kSliceBlock, static_cast<Eigen::Index>(bEnd - iB0));

                            phiBlock.leftCols(blk).noalias() = basisA * coeffB_T.middleCols(colB0, blk);
                            phiBlock.leftCols(blk).colwise() += basePlusFlatA;

                            for (Eigen::Index c = 0; c < blk; ++c)
                            {
                                const size_t iB = iB0 + static_cast<size_t>(c);
                                const Eigen::Index colB = colB0 + c;
                                const double mB = massB(colB);
                                const std::complex<double>* xCol = x0.data() + colB * nA_idx;
                                const double* phiCol = phiBlock.col(c).data();
                                const double* alphaCol = alphaA_flat.data() + uniqueFaceIdxBtoA[iB] * nEA;

                                for (size_t iE = 0; iE < nEA; ++iE)
                                {
                                    const double phi = phiCol[iE] + alphaCol[iE];
                                    const std::complex<double> r(std::cos(phi), std::sin(phi));
                                    const IndexedEdge& edge = edgesA[iE];
                                    localS[iE] += mB * (r * xCol[edge.iTail]) * std::conj(xCol[edge.iTip]);
                                }
                            }
                        }
                        partialS[tid] = std::move(localS);
                    },
                    8);

                std::vector<std::complex<double>> edgeS(nEA, std::complex<double>(0.0, 0.0));
                for (size_t tid = 0; tid < nChunksB; ++tid)
                {
                    if (partialS[tid].size() != nEA) continue;
                    for (size_t iE = 0; iE < nEA; ++iE) edgeS[iE] += partialS[tid][iE];
                }

                // Pass 3: BFS initialization + weighted angular synchronization of per-slice global phases on A
                std::vector<std::complex<double>> slicePhase(nA, std::complex<double>(1.0, 0.0));
                {
                    std::vector<char> visA(nA, 0);
                    std::vector<size_t> qA;
                    qA.reserve(nA);
                    visA[0] = 1;
                    qA.push_back(0);
                    for (size_t qh = 0; qh < qA.size(); ++qh)
                    {
                        const size_t cur = qA[qh];
                        const std::complex<double> pCur = slicePhase[cur];
                        for (const AdjEdge& ae : adjA[cur])
                        {
                            if (visA[ae.nb]) continue;
                            visA[ae.nb] = 1;
                            const std::complex<double> t = (ae.sign > 0) ? edgeS[ae.edgeIdx] : std::conj(edgeS[ae.edgeIdx]);
                            const double mag = std::abs(t);
                            slicePhase[ae.nb] = ((mag > 1e-15) ? (t / mag) : std::complex<double>(1.0, 0.0)) * pCur;
                            qA.push_back(ae.nb);
                        }
                    }

                    std::vector<std::complex<double>> nextPhase(nA);
                    for (int iter = 0; iter < 20; ++iter)
                    {
                        for (size_t iA = 0; iA < nA; ++iA)
                        {
                            std::complex<double> acc(0.0, 0.0);
                            for (const AdjEdge& ae : adjA[iA])
                            {
                                // Transport from nb -> iA: opposite direction of cur(iA) -> nb
                                const std::complex<double> tFromNb =
                                    (ae.sign > 0) ? std::conj(edgeS[ae.edgeIdx]) : edgeS[ae.edgeIdx];
                                acc += edgesA[ae.edgeIdx].weight * tFromNb * slicePhase[ae.nb];
                            }
                            const double mag = std::abs(acc);
                            nextPhase[iA] = (mag > 1e-15) ? (acc / mag) : slicePhase[iA];
                        }
                        slicePhase.swap(nextPhase);
                    }
                }

                // Pass 4: Apply synchronized slice phases across all columns iB
                parallelForRange(
                    0,
                    nB,
                    numThreads,
                    [&](size_t /*tid*/, size_t bBegin, size_t bEnd) {
                        for (size_t iB = bBegin; iB < bEnd; ++iB)
                        {
                            std::complex<double>* xCol = x0.data() + static_cast<Eigen::Index>(iB) * nA_idx;
                            for (size_t iA = 0; iA < nA; ++iA)
                            {
                                xCol[iA] *= slicePhase[iA];
                            }
                        }
                    },
                    16);

                return x0;
            }
        };
    }

    MinimalMatchingSolver::MinimalMatchingSolver(
        ManifoldSurfaceMesh& mesh_A_,
        ManifoldSurfaceMesh& mesh_B_,

        IntrinsicGeometryInterface& geometry_A_,
        IntrinsicGeometryInterface& geometry_B_,

        VertexPositionGeometry& extrinsic_geometry_A_,
        VertexPositionGeometry& extrinsic_geometry_B_
        ) :
    mesh_A(mesh_A_), mesh_B(mesh_B_), geometry_A(geometry_A_), geometry_B(geometry_B_), extrinsic_geometry_A(extrinsic_geometry_A_), extrinsic_geometry_B(extrinsic_geometry_B_), productMesh(mesh_A, mesh_B)
    {
        if (mesh_A.nBoundaryLoops() != 0 || mesh_B.nBoundaryLoops() != 0)
        {
            throw std::runtime_error("Only closed surfaces (zero boundary loops) are supported");
        }
        if (mesh_A.genus() != mesh_B.genus())
        {
            throw std::runtime_error("Source and target meshes must have equal genus");
        }

        surfaceGenus = mesh_A.genus();

        geometry_A.requireDECOperators();
        geometry_B.requireDECOperators();
        geometry_A.requireFaceAreas();
        geometry_B.requireFaceAreas();
        geometry_A.requireMeshLengthScale();
        geometry_B.requireMeshLengthScale();
        geometry_A.requireVertexDualAreas();
        geometry_B.requireVertexDualAreas();
        geometry_A.requireVertexLumpedMassMatrix();
        geometry_B.requireVertexLumpedMassMatrix();
        massMatrixReal_A = geometry_A.vertexLumpedMassMatrix;
        massMatrixReal_B = geometry_B.vertexLumpedMassMatrix;
        cachedMeanEdgeLength = 0.5 * (geometry_A.meshLengthScale + geometry_B.meshLengthScale);
        cachedAreaA = geometry_A.faceAreas.raw().sum();
        cachedAreaB = geometry_B.faceAreas.raw().sum();

        coexactSolver_A.build(mesh_A, geometry_A);
        coexactSolver_B.build(mesh_B, geometry_B);

        if (surfaceGenus == 0)
        {
            buildSpinConnections();
            if (options.bundleType == BundleType::SKYSCRAPER)
                buildSkyscraperConnections();
        }
        else
        {
            options.laplacianType = DiscretizationType::DEC;
            options.massMatrixType = DiscretizationType::DEC;
            options.curvatureAType = CurvatureType::AREA;
            options.curvatureBType = CurvatureType::AREA;
            options.doubleWellType = DoubleWellDiscretizationType::VERTEX;

            cohom_A.build(mesh_A, geometry_A);
            cohom_B.build(mesh_B, geometry_B);

            flatHolonomyA = Vector<double>::Zero(2 * surfaceGenus);
            flatHolonomyB = Vector<double>::Zero(2 * surfaceGenus);
            flatHolonomyScale = std::sqrt(std::sqrt(static_cast<double>(mesh_A.nVertices()) *
                                                    static_cast<double>(mesh_B.nVertices())));

            // If both bases already share the same intersection form, default to Phi = I_{2g}
            // while leaving homologyMapExplicitlySet = false so closestPointInitialization can still
            // verify/infer the true geometric Phi on non-isomorphic meshes.
            if (cohom_A.J == cohom_B.J)
            {
                buildPoincareBundleInternal(Eigen::MatrixXi::Identity(2 * surfaceGenus, 2 * surfaceGenus));
            }
        }

        computeSingularityPinningPotential();
    }

    void MinimalMatchingSolver::buildPoincareBundleInternal(const Eigen::MatrixXi& Phi)
    {
        if (surfaceGenus < 1)
        {
            throw std::runtime_error("Poincare bundle is only applicable for genus >= 1 surfaces");
        }
        if (!CohomologyBasis::isSymplectic(Phi, cohom_A.J, cohom_B.J))
        {
            throw std::runtime_error(formatNonSymplecticDiagnostic("buildPoincareBundle", Phi, cohom_A.J, cohom_B.J));
        }

        poincareBundle.build(mesh_A, geometry_A, cohom_A, coexactSolver_A,
                             mesh_B, geometry_B, cohom_B, coexactSolver_B,
                             Phi, 1e-2, options.poincareBaseCurvature,
                             options.arakelovSmoothingSteps, options.maxSafeFaceCurvature,
                             options.verbose);

        flatHolonomyA = Vector<double>::Zero(2 * surfaceGenus);
        flatHolonomyB = Vector<double>::Zero(2 * surfaceGenus);

        // Estimate characteristic eigenvalue scale EPSILON0 = lambda_A + lambda_B from base slices
        SparseMatrix<std::complex<double>> LA0 = poincareBundle.buildSliceLaplacianA(0, flatHolonomyA);
        SparseMatrix<std::complex<double>> LB0 = poincareBundle.buildSliceLaplacianB(0, flatHolonomyB);
        SparseMatrix<std::complex<double>> MA = massMatrixReal_A.cast<std::complex<double>>();
        SparseMatrix<std::complex<double>> MB = massMatrixReal_B.cast<std::complex<double>>();

        auto [psi_A, psi_B] = penaltyScaleModes(LA0, MA, LB0, MB);
        double denomA = (psi_A.adjoint() * (MA * psi_A))(0).real();
        double denomB = (psi_B.adjoint() * (MB * psi_B))(0).real();
        double lambda_A = (psi_A.adjoint() * (LA0 * psi_A))(0).real() / std::max(denomA, 1e-15);
        double lambda_B = (psi_B.adjoint() * (LB0 * psi_B))(0).real() / std::max(denomB, 1e-15);
        EPSILON0 = lambda_A + lambda_B;
    }

    void MinimalMatchingSolver::setHomologyMap(const Eigen::MatrixXi& Phi)
    {
        if (surfaceGenus < 1)
        {
            throw std::runtime_error("setHomologyMap is only applicable for genus >= 1 surfaces");
        }
        buildPoincareBundleInternal(Phi);
        homologyMapExplicitlySet = true;
    }

    void MinimalMatchingSolver::rebuildPoincareBundle()
    {
        if (surfaceGenus < 1)
        {
            throw std::runtime_error("rebuildPoincareBundle is only applicable for genus >= 1 surfaces");
        }
        if (!poincareBundle.isBuilt())
        {
            throw std::runtime_error("rebuildPoincareBundle: Poincare bundle has not been built yet");
        }
        const Eigen::MatrixXi activePhi = poincareBundle.homologyMap();
        buildPoincareBundleInternal(activePhi);
    }

    Eigen::MatrixXi MinimalMatchingSolver::inferAndSetHomologyMap(const VertexData<Vertex>& vertexMapAtoB)
    {
        Eigen::MatrixXi Phi = CohomologyBasis::inferHomologyMapConsensusOneWay(
            mesh_A, geometry_A, cohom_A, mesh_B, geometry_B, cohom_B, vertexMapAtoB);
        if (!CohomologyBasis::isSymplectic(Phi, cohom_A.J, cohom_B.J))
        {
            throw std::runtime_error(formatNonSymplecticDiagnostic("inferAndSetHomologyMap", Phi, cohom_A.J, cohom_B.J));
        }
        setHomologyMap(Phi);
        return Phi;
    }

    PhiInferenceResult MinimalMatchingSolver::inferAndSetHomologyMapConsensus(
        const VertexData<Vertex>& vertexMapAtoB,
        const VertexData<Vertex>& vertexMapBtoA,
        bool requireReverseConsistent)
    {
        PhiInferenceResult res = CohomologyBasis::inferHomologyMapConsensus(
            mesh_A, geometry_A, cohom_A, mesh_B, geometry_B, cohom_B,
            vertexMapAtoB, vertexMapBtoA);
        if (!res.symplecticAtoB)
        {
            throw std::runtime_error(formatNonSymplecticDiagnostic(
                "inferAndSetHomologyMapConsensus", res.PhiAtoB, cohom_A.J, cohom_B.J));
        }
        if (requireReverseConsistent && !res.reverseConsistent)
        {
            std::ostringstream oss;
            oss << "inferAndSetHomologyMapConsensus: reverse homology consistency check failed "
                << "(Phi_{B->A} * Phi_{A->B} != I_{" << (2 * surfaceGenus) << "}).";
            throw std::runtime_error(oss.str());
        }
        setHomologyMap(res.PhiAtoB);
        return res;
    }

    Eigen::MatrixXi MinimalMatchingSolver::inferAndSetHomologyMapFromPositions(VertexData<Vector3>& pos_A_,
                                                                               VertexData<Vector3>& pos_B_)
    {
        if (surfaceGenus < 1)
        {
            throw std::runtime_error("inferAndSetHomologyMapFromPositions is only applicable for genus >= 1 surfaces");
        }
        auto pos_A = pos_A_.reinterpretTo(mesh_A);
        auto pos_B = pos_B_.reinterpretTo(mesh_B);

        VertexData<Face> targetFaceAtoB(mesh_A);
        VertexData<Vertex> nearestVertAtoB(mesh_A);
        computeClosestFacesParallel(mesh_A, pos_A, mesh_B, pos_B, options.numThreads,
                                    targetFaceAtoB, &nearestVertAtoB);

        VertexData<Face> targetFaceBtoA(mesh_B);
        VertexData<Vertex> nearestVertBtoA(mesh_B);
        computeClosestFacesParallel(mesh_B, pos_B, mesh_A, pos_A, options.numThreads,
                                    targetFaceBtoA, &nearestVertBtoA);

        PhiInferenceResult res = inferAndSetHomologyMapConsensus(nearestVertAtoB, nearestVertBtoA, false);
        return res.PhiAtoB;
    }

    double MinimalMatchingSolver::recommendedEpsilon(double targetCoreRadiusInEdges) const
    {
        const double h = std::max(cachedMeanEdgeLength, 1e-8);
        const double alpha = std::max(targetCoreRadiusInEdges, 0.25);
        double eps0 = EPSILON0;
        if (surfaceGenus >= 1 && !poincareBundle.isBuilt())
        {
            // Lowest Landau level scale on A x B before Poincare bundle eigenvalue estimation
            eps0 = 4.0 * M_PI / std::max(0.5 * (cachedAreaA + cachedAreaB), 1e-12);
        }
        eps0 = std::max(eps0, 1e-6);
        const double epsCoef = 1.0 / (alpha * alpha * h * h * eps0);
        return std::clamp(epsCoef, 10.0, 500.0);
    }

    std::vector<double> MinimalMatchingSolver::recommendedEpsilonSchedule() const
    {
        const double epsCoarse = recommendedEpsilon(1.15);
        const double epsFine = recommendedEpsilon(0.75);
        if (epsFine <= epsCoarse * 1.15)
        {
            return {epsFine};
        }
        return {epsCoarse, epsFine};
    }

    void MinimalMatchingSolver::setFlatHolonomy(const Vector<double>& cA, const Vector<double>& cB)
    {
        if (cA.size() != 2 * surfaceGenus || cB.size() != 2 * surfaceGenus)
        {
            throw std::runtime_error("setFlatHolonomy: expected vectors of size 2g");
        }
        flatHolonomyA = cA;
        flatHolonomyB = cB;
    }


    HalfedgeData<Vector2> liftToSpinConnection(ManifoldSurfaceMesh &mesh, HalfedgeData<Vector2> &leviCivita, FaceData<double> &curvature)
    {
        HalfedgeData<Vector2> spin(mesh, Vector2{1,0});
        for (Halfedge h : mesh.interiorHalfedges())
        {
            if (!leviCivita[h].isFinite() || !leviCivita[h].isDefined())
                std::cerr << "Non-finite Levi-Civita connection" << std::endl;
            spin[h] = leviCivita[h].pow(0.5);
            if (!spin[h].isFinite() || !spin[h].isDefined())
                std::cerr << "Non-finite spin connection" << std::endl;
        }

        FaceData<int> q(mesh, 0);
        FaceData<int> q_total(mesh, 0);

        for (Face f : mesh.faces())
        {
            Vector2 monodromy{1,0};
            for (Halfedge ij : f.adjacentHalfedges())
                monodromy *= spin[ij];

            Vector2 exp_iK = Vector2::fromAngle(curvature[f] / 2.);
            double angle = (monodromy / exp_iK).arg();
            if (fabs(angle) < 1e-1)
                q[f] = 0;
            else
                q[f] = 1;

            q_total[f] = q[f];
        }

        long max_dist = 0;
        FaceData<long> dual_tree_dist(mesh, -1);
        FaceData<Face> triangle_parent(mesh, Face());
        for (Face f : mesh.faces())
            triangle_parent[f] = f;

        Face root = mesh.face(0);
        dual_tree_dist[root] = 0;

        std::queue<Face> queue;
        queue.push(root);

        while (!queue.empty())
        {
            Face f = queue.front();
            queue.pop();

            for (Halfedge ij : f.adjacentHalfedges())
            {
                Halfedge ji = ij.twin();

                Face g = ji.face();
                if (triangle_parent[g] == g && g != root)
                {
                    dual_tree_dist[g] = dual_tree_dist[f] + 1;
                    max_dist = std::max(max_dist, dual_tree_dist[g]);
                    triangle_parent[g] = f;
                    queue.push(g);
                }
            }
        }

        // Count the sum of q_A (mod 2) for the descendents of an edge in a
        // dual spanning tree
        for (long d = max_dist; d >= 0; d--)
        {
            for (Face f : mesh.faces())
                if (dual_tree_dist[f] == d)
                {
                    Face g = triangle_parent[f];
                    q_total[g] += q_total[f];
                }
        }

        for (Face f : mesh.faces())
        {
            for (Halfedge ij : f.adjacentHalfedges())
            {
                Halfedge ji = ij.twin();
                Face g = ji.face();

                if (g == triangle_parent[f])
                {
                    if (q_total[f] % 2 == 1)
                    {
                        spin[ij] *= -1;
                        spin[ji] *= -1;
                    }
                    break;
                }
            }
        }

        return spin;
    }

    void MinimalMatchingSolver::buildSpinConnections()
    {
        geometry_A.requireTransportVectorsAlongHalfedge();
        geometry_B.requireTransportVectorsAlongHalfedge();

        geometry_A.requireFaceGaussianCurvatures();
        geometry_B.requireFaceGaussianCurvatures();

        leviCivita_A = geometry_A.transportVectorsAlongHalfedge;
        leviCivita_B = geometry_B.transportVectorsAlongHalfedge;

        gaussCurvature_A = geometry_A.faceGaussianCurvatures;
        gaussCurvature_B = geometry_B.faceGaussianCurvatures;

        for (Face f : mesh_A.faces())
        {
            Vector2 monodromy{1,0};
            for (Halfedge ij : f.adjacentHalfedges())
            {
                monodromy *= leviCivita_A[ij];
            }

            Vector2 diff = monodromy / Vector2::fromAngle(gaussCurvature_A[f]);
            if (diff.arg() > 1e-2)
                std::cerr << "Levi-Civita curvature is not compatible with the connection! " << diff.arg() << std::endl;
        }

        spinConnection_A = liftToSpinConnection(mesh_A, leviCivita_A, gaussCurvature_A);
        spinConnection_B = liftToSpinConnection(mesh_B, leviCivita_B, gaussCurvature_B);

        spinCurvature_A = FaceData<double>(mesh_A, gaussCurvature_A.raw() / 2.);
        spinCurvature_B = FaceData<double>(mesh_B, gaussCurvature_B.raw() / 2.);

        geometry_A.requireFaceAreas();
        geometry_B.requireFaceAreas();

        areaCurvature_A = geometry_A.faceAreas;
        areaCurvature_A *= (2. * M_PI) / (areaCurvature_A.raw().sum());
        areaCurvature_B = geometry_B.faceAreas;
        areaCurvature_B *= (2. * M_PI) / (areaCurvature_B.raw().sum());

        correspondenceConnection_A = spinConnection_A;
        correspondenceConnection_B = spinConnection_B;

        correspondenceCurvature_A = spinCurvature_A;
        correspondenceCurvature_B = spinCurvature_B;

        if (options.curvatureAType == CurvatureType::AREA)
        {
            geometrycentral::Vector<double> curvature_change = areaCurvature_A.raw() - spinCurvature_A.raw();
            geometrycentral::Vector<double> star_du = coexactSolver_A.solve1Form(curvature_change);

            for (Halfedge ij : mesh_A.halfedges())
            {
                size_t iIJ = productMesh.eInd_A[ij.edge()];
                int s = ij.edge().halfedge() == ij ? 1 : -1;
                correspondenceConnection_A[ij] = Vector2::fromAngle(s * star_du(iIJ)) * spinConnection_A[ij];
            }

            correspondenceCurvature_A = areaCurvature_A;
        }

        if (options.curvatureBType == CurvatureType::AREA)
        {
            geometrycentral::Vector<double> curvature_change = areaCurvature_B.raw() - spinCurvature_B.raw();
            geometrycentral::Vector<double> star_du = coexactSolver_B.solve1Form(curvature_change);

            for (Halfedge ij : mesh_B.halfedges())
            {
                size_t iIJ = productMesh.eInd_B[ij.edge()];
                int s = ij.edge().halfedge() == ij ? 1 : -1;
                correspondenceConnection_B[ij] = Vector2::fromAngle(s * star_du(iIJ)) * spinConnection_B[ij];
            }

            correspondenceCurvature_B = areaCurvature_B;
        }

        buildProductConnectionLaplacian();
    }

    void MinimalMatchingSolver::buildProductConnectionLaplacian()
    {
        for (Face f : mesh_A.faces())
        {
            Vector2 monodromy{1,0};
            for (Halfedge ij : f.adjacentHalfedges())
            {
                monodromy *= correspondenceConnection_A[ij];
            }

            Vector2 diff = monodromy / Vector2::fromAngle(correspondenceCurvature_A[f]);
            if (diff.arg() > 1e-2)
                std::cerr << "Curvature is not compatible with the connection! " << diff.arg() << std::endl;
        }

        if (options.laplacianType == FEM)
        {
            connectionLaplacian_A = complexBundleLaplacian(mesh_A, geometry_A, correspondenceConnection_A, correspondenceCurvature_A, false);
            connectionLaplacian_B = complexBundleLaplacian(mesh_B, geometry_B, correspondenceConnection_B, correspondenceCurvature_B, false);
        }
        else if (options.laplacianType == DEC)
        {
            connectionLaplacian_A = complexBundleLaplacianDEC(mesh_A, geometry_A, correspondenceConnection_A, correspondenceCurvature_A);
            connectionLaplacian_B = complexBundleLaplacianDEC(mesh_B, geometry_B, correspondenceConnection_B, correspondenceCurvature_B);

        }

        if (options.massMatrixType == FEM)
        {
            massMatrix_A = complexBundleMassMatrix(mesh_A, geometry_A, correspondenceConnection_A, correspondenceCurvature_A);
            massMatrix_B = complexBundleMassMatrix(mesh_B, geometry_B, correspondenceConnection_B, correspondenceCurvature_B);
        }
        else
        {
            massMatrix_A = complexBundleMassMatrixDEC(mesh_A, geometry_A, correspondenceConnection_A, correspondenceCurvature_A);
            massMatrix_B = complexBundleMassMatrixDEC(mesh_B, geometry_B, correspondenceConnection_B, correspondenceCurvature_B);
        }

        geometry_A.requireVertexLumpedMassMatrix();
        geometry_B.requireVertexLumpedMassMatrix();
        massMatrixReal_A = geometry_A.vertexLumpedMassMatrix;
        massMatrixReal_B = geometry_B.vertexLumpedMassMatrix;

        auto [psi_A, psi_B] = penaltyScaleModes(connectionLaplacian_A, massMatrix_A,
                                                  connectionLaplacian_B, massMatrix_B);

        double lambda_A = (psi_A.adjoint() * (connectionLaplacian_A * psi_A))(0).real();
        double lambda_B = (psi_B.adjoint() * (connectionLaplacian_B * psi_B))(0).real();

        std::cerr << "lambda_A = " << lambda_A << " / " << (psi_A.adjoint() * (connectionLaplacian_A * psi_A))(0) << std::endl;
        std::cerr << "lambda_B = " << lambda_B << " / " << (psi_B.adjoint() * (connectionLaplacian_B * psi_B))(0) <<  std::endl;

        geometry_A.requireMeshLengthScale();
        geometry_B.requireMeshLengthScale();
        double h = (geometry_A.meshLengthScale + geometry_B.meshLengthScale) / 2.;
        EPSILON0 = (lambda_A + lambda_B);
    }


    void MinimalMatchingSolver::buildSkyscraperConnections()
    {
        skyscraperConnection_A = HalfedgeData<Vector2>(mesh_A, Vector2{1,0});
        skyscraperConnection_B = HalfedgeData<Vector2>(mesh_B, Vector2{0,1});
        geometrycentral::Vector<double> curvature_A = spinCurvature_A.raw();
        if (options.curvatureAType == CurvatureType::AREA)
            curvature_A = areaCurvature_A.raw();

        Face f_A = mesh_A.face(0);

        Face root_A = f_A;
        curvature_A(root_A.getIndex()) -= 2. * M_PI;

        geometrycentral::Vector<double> star_du_A = coexactSolver_A.solve1Form(curvature_A);

        for (Halfedge ij : mesh_A.halfedges())
        {
            size_t iIJ = productMesh.eInd_A[ij.edge()];
            int s = ij.edge().halfedge() == ij ? 1 : -1;
            skyscraperConnection_A[ij] = Vector2::fromAngle(s * star_du_A(iIJ));
        }

        geometrycentral::Vector<double> curvature_B = spinCurvature_B.raw();
        if (options.curvatureBType == CurvatureType::AREA)
            curvature_B = areaCurvature_B.raw();

        Face f_B = mesh_B.face(0);

        Face root_B = f_B;
        curvature_B(root_B.getIndex()) -= 2. * M_PI;

        geometrycentral::Vector<double> star_du_B = coexactSolver_B.solve1Form(curvature_B);

        for (Halfedge ij : mesh_B.halfedges())
        {
            size_t iIJ = productMesh.eInd_B[ij.edge()];
            int s = ij.edge().halfedge() == ij ? 1 : -1;
            skyscraperConnection_B[ij] = Vector2::fromAngle(s * star_du_B(iIJ));
        }

        correspondenceConnection_A = skyscraperConnection_A;
        correspondenceConnection_B = skyscraperConnection_B;

        if (options.curvatureAType == CurvatureType::AREA)
            correspondenceCurvature_A = areaCurvature_A;
        else
            correspondenceCurvature_A = spinCurvature_A;

        if (options.curvatureBType == CurvatureType::AREA)
            correspondenceCurvature_B = areaCurvature_B;
        else
            correspondenceCurvature_B = spinCurvature_B;

        buildProductConnectionLaplacian();
    }

    void MinimalMatchingSolver::closestPointInitialization(VertexData<Vector3>& pos_A_,
                                                           VertexData<Vector3>& pos_B_,
                                                           bool allowAutoInferPhi)
    {
        auto pos_A = pos_A_.reinterpretTo(mesh_A);
        auto pos_B = pos_B_.reinterpretTo(mesh_B);

        VertexData<Face> targetFaceAtoB(mesh_A);
        VertexData<Vertex> nearestVertAtoB(mesh_A);
        computeClosestFacesParallel(mesh_A, pos_A, mesh_B, pos_B, options.numThreads,
                                    targetFaceAtoB, (surfaceGenus >= 1) ? &nearestVertAtoB : nullptr);

        VertexData<Face> targetFaceBtoA(mesh_B);
        VertexData<Vertex> nearestVertBtoA(mesh_B);
        computeClosestFacesParallel(mesh_B, pos_B, mesh_A, pos_A, options.numThreads,
                                    targetFaceBtoA, (surfaceGenus >= 1) ? &nearestVertBtoA : nullptr);

        if (surfaceGenus >= 1 && (!poincareBundle.isBuilt() || (!homologyMapExplicitlySet && allowAutoInferPhi)))
        {
            if (!allowAutoInferPhi)
            {
                throw std::runtime_error(
                    "closestPointInitialization: Poincare bundle is not built and allowAutoInferPhi is false; "
                    "call setHomologyMap() or provide a .phi file first.");
            }
            PhiInferenceResult phiRes = CohomologyBasis::inferHomologyMapConsensus(
                mesh_A, geometry_A, cohom_A, mesh_B, geometry_B, cohom_B,
                nearestVertAtoB, nearestVertBtoA);
            lastInitDiagnostics = InitDiagnostics{};
            lastInitDiagnostics.available = true;
            recordPhiEvidence("closestPointInitialization", phiRes, lastInitDiagnostics);
            if (!phiRes.symplecticAtoB)
            {
                throw std::runtime_error(formatNonSymplecticDiagnostic(
                    "closestPointInitialization (auto-Phi)", phiRes.PhiAtoB, cohom_A.J, cohom_B.J));
            }
            if (!poincareBundle.isBuilt() || phiRes.PhiAtoB != poincareBundle.homologyMap())
            {
                buildPoincareBundleInternal(phiRes.PhiAtoB);
            }
        }

        initializeFromTargetFaces(targetFaceAtoB, targetFaceBtoA);
    }

    void MinimalMatchingSolver::spectralInitialization(bool allowAutoInferPhi,
                                                       PhiInferenceResult* outPhiResult)
    {
        SpectralInitOptions initOpts;
        initOpts.numThreads = options.numThreads;
        initOpts.verbose = options.verbose;
        (void)spectralInitialization(initOpts, allowAutoInferPhi, outPhiResult);
    }

        // Reconstruct a topologically consistent inverse vertex/face map dst -> src from a clean
        // symplectic map src -> dst via multi-source intrinsic Dijkstra on dstMesh.
        static void reconstructConsistentInverseMap(
            ManifoldSurfaceMesh& srcMesh,
            ManifoldSurfaceMesh& dstMesh,
            IntrinsicGeometryInterface& dstGeom,
            const VertexData<Vertex>& srcToDst,
            VertexData<Vertex>& dstToSrc,
            VertexData<Face>& dstToSrcFace)
        {
            dstGeom.requireVertexIndices();
            dstGeom.requireEdgeLengths();
            const size_t nDst = dstMesh.nVertices();
            std::vector<double> dist(nDst, std::numeric_limits<double>::infinity());
            std::vector<Vertex> owner(nDst, Vertex());
            std::vector<char> exactHintMatch(nDst, 0);

            for (Vertex vSrc : srcMesh.vertices())
            {
                Vertex wDst = srcToDst[vSrc];
                if (wDst == Vertex()) continue;
                const size_t wIdx = dstGeom.vertexIndices[wDst];
                const bool isHint = (dstToSrc[wDst] == vSrc);
                if (owner[wIdx] == Vertex() || (isHint && !exactHintMatch[wIdx]))
                {
                    owner[wIdx] = vSrc;
                    dist[wIdx] = 0.0;
                    exactHintMatch[wIdx] = isHint ? 1 : 0;
                }
            }

            using PQItem = std::pair<double, size_t>;
            std::priority_queue<PQItem, std::vector<PQItem>, std::greater<PQItem>> pq;
            for (size_t i = 0; i < nDst; ++i)
            {
                if (owner[i] != Vertex())
                {
                    pq.push({0.0, i});
                }
            }

            while (!pq.empty())
            {
                const auto [d, uIdx] = pq.top();
                pq.pop();
                if (d > dist[uIdx]) continue;
                Vertex u = dstMesh.vertex(uIdx);
                for (Halfedge he : u.outgoingHalfedges())
                {
                    Vertex v = he.tipVertex();
                    const size_t vIdx = dstGeom.vertexIndices[v];
                    const double nd = d + std::max(1e-12, dstGeom.edgeLengths[he.edge()]);
                    if (nd < dist[vIdx])
                    {
                        dist[vIdx] = nd;
                        owner[vIdx] = owner[uIdx];
                        pq.push({nd, vIdx});
                    }
                }
            }

            for (Vertex wDst : dstMesh.vertices())
            {
                const size_t wIdx = dstGeom.vertexIndices[wDst];
                if (owner[wIdx] != Vertex())
                {
                    dstToSrc[wDst] = owner[wIdx];
                    dstToSrcFace[wDst] = owner[wIdx].halfedge().face();
                }
            }
        }

    SpectralInitResult MinimalMatchingSolver::spectralInitialization(const SpectralInitOptions& initOpts,
                                                                     bool allowAutoInferPhi,
                                                                     PhiInferenceResult* outPhiResult)
    {
        // Reinterpret vertex landmarks onto solver's intrinsic meshes if needed
        std::vector<Landmark> solverLandmarks;
        solverLandmarks.reserve(landmarks.size());
        for (const Landmark& lm : landmarks)
        {
            Landmark conv;
            conv.weight = lm.weight;
            for (const SurfacePoint& sp : lm.pt_A)
            {
                if (sp.type == SurfacePointType::Vertex)
                    conv.pt_A.emplace_back(mesh_A.vertex(sp.vertex.getIndex()));
                else
                    conv.pt_A.push_back(sp);
            }
            for (const SurfacePoint& sp : lm.pt_B)
            {
                if (sp.type == SurfacePointType::Vertex)
                    conv.pt_B.emplace_back(mesh_B.vertex(sp.vertex.getIndex()));
                else
                    conv.pt_B.push_back(sp);
            }
            solverLandmarks.push_back(std::move(conv));
        }

        SpectralInitOptions effOpts = initOpts;
        if (effOpts.numThreads == 0 && options.numThreads != 0)
        {
            effOpts.numThreads = options.numThreads;
        }

        SpectralInitResult specRes = computeSpectralInitialization(
            mesh_A, geometry_A, mesh_B, geometry_B, solverLandmarks, effOpts);

        if (effOpts.localSimilarityRefinement &&
            extrinsic_geometry_A.mesh.nVertices() == mesh_A.nVertices() &&
            extrinsic_geometry_B.mesh.nVertices() == mesh_B.nVertices())
        {
            refineSpectralCorrespondenceLocalSimilarity(
                mesh_A, geometry_A, mesh_B, geometry_B,
                extrinsic_geometry_A, extrinsic_geometry_B,
                specRes, effOpts.localSimilarityRings, effOpts.numThreads);
        }

        if (surfaceGenus >= 1)
        {
            PhiInferenceResult phiRes = CohomologyBasis::inferHomologyMapConsensus(
                mesh_A, geometry_A, cohom_A, mesh_B, geometry_B, cohom_B,
                specRes.vertexMapAtoB, specRes.vertexMapBtoA);
            if (outPhiResult != nullptr) *outPhiResult = phiRes;
            lastInitDiagnostics = InitDiagnostics{};
            lastInitDiagnostics.available = true;
            recordPhiEvidence("spectralInitialization", phiRes, lastInitDiagnostics);
            noteExplicitPhiDisagreementImpl("spectralInitialization", phiRes,
                                            poincareBundle.isBuilt() && homologyMapExplicitlySet,
                                            poincareBundle.isBuilt() ? poincareBundle.homologyMap() : Eigen::MatrixXi(),
                                            lastInitDiagnostics);

            if (!poincareBundle.isBuilt() || (!homologyMapExplicitlySet && allowAutoInferPhi))
            {
                if (!allowAutoInferPhi)
                {
                    throw std::runtime_error(
                        "spectralInitialization: Poincare bundle is not built and allowAutoInferPhi is false; "
                        "call setHomologyMap() or provide a .phi file first.");
                }
                if (!phiRes.symplecticAtoB)
                {
                    throw std::runtime_error(formatNonSymplecticDiagnostic(
                        "spectralInitialization (consensus auto-Phi)", phiRes.PhiAtoB, cohom_A.J, cohom_B.J));
                }
                if (!poincareBundle.isBuilt() || phiRes.PhiAtoB != poincareBundle.homologyMap())
                {
                    buildPoincareBundleInternal(phiRes.PhiAtoB);
                }
            }

            // If one raw direction matched the chosen symplectic Phi with zero repairs while the opposite
            // direction had topological branch errors, reconstruct the opposite direction's target faces
            // as an intrinsic homotopy inverse so initializeFromTargetFaces sees zero conflicting holonomy.
            if (poincareBundle.isBuilt() && phiRes.symplecticAtoB &&
                phiRes.PhiAtoB == poincareBundle.homologyMap())
            {
                if (phiRes.repairedColsAtoB == 0 && phiRes.repairedColsBtoA > 0)
                {
                    reconstructConsistentInverseMap(
                        mesh_A, mesh_B, geometry_B,
                        specRes.vertexMapAtoB, specRes.vertexMapBtoA, specRes.targetFaceBtoA);
                }
                else if (phiRes.repairedColsBtoA == 0 && phiRes.repairedColsAtoB > 0)
                {
                    reconstructConsistentInverseMap(
                        mesh_B, mesh_A, geometry_A,
                        specRes.vertexMapBtoA, specRes.vertexMapAtoB, specRes.targetFaceAtoB);
                }
            }
        }
        else if (outPhiResult != nullptr)
        {
            *outPhiResult = PhiInferenceResult{};
            outPhiResult->symplecticAtoB = true;
            outPhiResult->symplecticBtoA = true;
            outPhiResult->reverseConsistent = true;
        }

        initializeFromTargetFaces(specRes.targetFaceAtoB, specRes.targetFaceBtoA);
        return specRes;
    }

    ProcrustesInitResult MinimalMatchingSolver::procrustesInitialization(VertexData<Vector3>& pos_A_,
                                                                         VertexData<Vector3>& pos_B_,
                                                                         bool allowAutoInferPhi,
                                                                         PhiInferenceResult* outPhiResult)
    {
        auto pos_A = pos_A_.reinterpretTo(mesh_A);
        auto pos_B = pos_B_.reinterpretTo(mesh_B);

        ProcrustesInitResult procRes = computeProcrustesInitialization(
            mesh_A, pos_A, mesh_B, pos_B, landmarks, 25, options.numThreads,
            &extrinsic_geometry_A, &extrinsic_geometry_B);

        lastInitDiagnostics = InitDiagnostics{};
        lastInitDiagnostics.available = true;
        recordPoseSearchResult("procrustesInitialization", procRes, lastInitDiagnostics);

        if (surfaceGenus >= 1)
        {
            PhiInferenceResult phiRes = CohomologyBasis::inferHomologyMapConsensus(
                mesh_A, geometry_A, cohom_A, mesh_B, geometry_B, cohom_B,
                procRes.vertexMapAtoB, procRes.vertexMapBtoA);
            if (outPhiResult != nullptr) *outPhiResult = phiRes;
            recordPhiEvidence("procrustesInitialization", phiRes, lastInitDiagnostics);
            noteExplicitPhiDisagreementImpl("procrustesInitialization", phiRes,
                                            poincareBundle.isBuilt() && homologyMapExplicitlySet,
                                            poincareBundle.isBuilt() ? poincareBundle.homologyMap() : Eigen::MatrixXi(),
                                            lastInitDiagnostics);

            if (!poincareBundle.isBuilt() || (!homologyMapExplicitlySet && allowAutoInferPhi))
            {
                if (!allowAutoInferPhi)
                {
                    throw std::runtime_error(
                        "procrustesInitialization: Poincare bundle is not built and allowAutoInferPhi is false; "
                        "call setHomologyMap() or provide a .phi file first.");
                }
                if (!phiRes.symplecticAtoB)
                {
                    if (lastInitDiagnostics.reflectionFitsBetter)
                    {
                        throw std::runtime_error(mirroredInputMessage(
                            "procrustesInitialization",
                            "a reflected pose fits better than any rotation, and no orientation-preserving homology map "
                            "could be inferred"));
                    }
                    throw std::runtime_error(formatNonSymplecticDiagnostic(
                        "procrustesInitialization (consensus auto-Phi)", phiRes.PhiAtoB, cohom_A.J, cohom_B.J));
                }
                if (!poincareBundle.isBuilt() || phiRes.PhiAtoB != poincareBundle.homologyMap())
                {
                    buildPoincareBundleInternal(phiRes.PhiAtoB);
                }
            }

            // If one raw direction matched the chosen symplectic Phi with zero repairs while the opposite
            // direction had topological branch errors, reconstruct the opposite direction's target faces
            // as an intrinsic homotopy inverse so initializeFromTargetFaces sees zero conflicting holonomy.
            if (poincareBundle.isBuilt() && phiRes.symplecticAtoB &&
                phiRes.PhiAtoB == poincareBundle.homologyMap())
            {
                if (phiRes.repairedColsAtoB == 0 && phiRes.repairedColsBtoA > 0)
                {
                    reconstructConsistentInverseMap(
                        mesh_A, mesh_B, geometry_B,
                        procRes.vertexMapAtoB, procRes.vertexMapBtoA, procRes.targetFaceBtoA);
                }
                else if (phiRes.repairedColsBtoA == 0 && phiRes.repairedColsAtoB > 0)
                {
                    reconstructConsistentInverseMap(
                        mesh_B, mesh_A, geometry_A,
                        procRes.vertexMapBtoA, procRes.vertexMapAtoB, procRes.targetFaceAtoB);
                }
            }
        }
        else if (outPhiResult != nullptr)
        {
            *outPhiResult = PhiInferenceResult{};
            outPhiResult->symplecticAtoB = true;
            outPhiResult->symplecticBtoA = true;
            outPhiResult->reverseConsistent = true;
        }

        initializeFromTargetFaces(procRes.targetFaceAtoB, procRes.targetFaceBtoA);
        return procRes;
    }

    InitMode MinimalMatchingSolver::autoInitialization(VertexData<Vector3>& pos_A_,
                                                       VertexData<Vector3>& pos_B_,
                                                       bool allowAutoInferPhi,
                                                       PhiInferenceResult* outPhiResult,
                                                       std::vector<Landmark>* outAutoAnchors)
    {
        SpectralInitOptions specOpts;
        specOpts.numThreads = options.numThreads;
        specOpts.verbose = options.verbose;
        return autoInitialization(pos_A_, pos_B_, specOpts, allowAutoInferPhi, outPhiResult, outAutoAnchors);
    }

    InitMode MinimalMatchingSolver::autoInitialization(VertexData<Vector3>& pos_A_,
                                                       VertexData<Vector3>& pos_B_,
                                                       const SpectralInitOptions& specOpts,
                                                       bool allowAutoInferPhi,
                                                       PhiInferenceResult* outPhiResult,
                                                       std::vector<Landmark>* outAutoAnchors)
    {
        auto pos_A = pos_A_.reinterpretTo(mesh_A);
        auto pos_B = pos_B_.reinterpretTo(mesh_B);

        // Reinterpret landmarks onto solver's intrinsic meshes
        std::vector<Landmark> solverLandmarks;
        solverLandmarks.reserve(landmarks.size());
        for (const Landmark& lm : landmarks)
        {
            Landmark conv;
            conv.weight = lm.weight;
            for (const SurfacePoint& sp : lm.pt_A)
            {
                if (sp.type == SurfacePointType::Vertex)
                    conv.pt_A.emplace_back(mesh_A.vertex(sp.vertex.getIndex()));
                else
                    conv.pt_A.push_back(sp);
            }
            for (const SurfacePoint& sp : lm.pt_B)
            {
                if (sp.type == SurfacePointType::Vertex)
                    conv.pt_B.emplace_back(mesh_B.vertex(sp.vertex.getIndex()));
                else
                    conv.pt_B.push_back(sp);
            }
            solverLandmarks.push_back(std::move(conv));
        }

        const bool canLocalRefine = (extrinsic_geometry_A.mesh.nVertices() == mesh_A.nVertices() &&
                                     extrinsic_geometry_B.mesh.nVertices() == mesh_B.nVertices());

        struct AutoCandidate
        {
            InitMode mode = InitMode::SPECTRAL;
            bool valid = false;
            int topoTier = 0; // 3 = symp + revCons + 0 repairs, 2 = symp + revCons, 1 = symp, 0 = invalid
            bool orientationReversing = false; // raw Phi is anti-symplectic: this candidate maps onto a mirror image
            double totalScore = std::numeric_limits<double>::infinity();
            PhiInferenceResult phiRes;
            InitCandidateMetrics geomMetrics;
            VertexData<Vertex> vMapAtoB;
            VertexData<Vertex> vMapBtoA;
            VertexData<Face> fMapAtoB;
            VertexData<Face> fMapBtoA;
        };

        auto evaluateCandidate = [&](AutoCandidate& cand) {
            cand.valid = true;
            if (surfaceGenus >= 1)
            {
                cand.phiRes = CohomologyBasis::inferHomologyMapConsensus(
                    mesh_A, geometry_A, cohom_A, mesh_B, geometry_B, cohom_B,
                    cand.vMapAtoB, cand.vMapBtoA);
                if (cand.phiRes.symplecticAtoB && cand.phiRes.reverseConsistent &&
                    cand.phiRes.repairedColsAtoB == 0 && cand.phiRes.repairedColsBtoA == 0)
                    cand.topoTier = 3;
                else if (cand.phiRes.symplecticAtoB && cand.phiRes.reverseConsistent)
                    cand.topoTier = 2;
                else if (cand.phiRes.symplecticAtoB)
                    cand.topoTier = 1;
                else
                    cand.topoTier = 0;
                if (cand.phiRes.antiSymplecticAtoB)
                {
                    // Never preferred over a candidate that preserves orientation; if it is all there is,
                    // the selection below reports a mirrored pair.
                    cand.orientationReversing = true;
                    cand.topoTier = 0;
                }
            }
            else
            {
                cand.phiRes.symplecticAtoB = true;
                cand.phiRes.symplecticBtoA = true;
                cand.phiRes.reverseConsistent = true;
                cand.topoTier = 3;
            }

            if (canLocalRefine)
            {
                cand.geomMetrics = evaluateInitCandidateGeometry(
                    mesh_A, geometry_A, mesh_B, geometry_B,
                    extrinsic_geometry_A, extrinsic_geometry_B,
                    cand.vMapAtoB, cand.vMapBtoA);
            }
            else
            {
                cand.geomMetrics = InitCandidateMetrics{0.0, 0.0, 0.0, 0.0};
            }

            double unanimBonus = 0.0;
            if (surfaceGenus >= 1)
            {
                const double denom = static_cast<double>(std::max(1, 4 * surfaceGenus));
                unanimBonus = 0.15 * static_cast<double>(cand.phiRes.unanimousColsAtoB + cand.phiRes.unanimousColsBtoA) / denom;
            }
            cand.totalScore = cand.geomMetrics.combinedScore() - unanimBonus;
        };

        lastInitDiagnostics = InitDiagnostics{};
        lastInitDiagnostics.available = true;
        bool poseMirrorSuspected = false;
        std::string failureProc, failureSpec; // why a candidate could not be built

        auto buildSpectralCandidate = [&]() -> AutoCandidate {
            AutoCandidate cand;
            cand.mode = InitMode::SPECTRAL;
            try
            {
                SpectralInitOptions effOpts = specOpts;
                if (effOpts.numThreads == 0 && options.numThreads != 0) effOpts.numThreads = options.numThreads;
                SpectralInitResult specRes = computeSpectralInitialization(
                    mesh_A, geometry_A, mesh_B, geometry_B, solverLandmarks, effOpts,
                    canLocalRefine ? &extrinsic_geometry_A : nullptr,
                    canLocalRefine ? &extrinsic_geometry_B : nullptr);
                if (effOpts.localSimilarityRefinement && canLocalRefine)
                {
                    refineSpectralCorrespondenceLocalSimilarity(
                        mesh_A, geometry_A, mesh_B, geometry_B,
                        extrinsic_geometry_A, extrinsic_geometry_B,
                        specRes, effOpts.localSimilarityRings, effOpts.numThreads);
                }
                cand.vMapAtoB = std::move(specRes.vertexMapAtoB);
                cand.vMapBtoA = std::move(specRes.vertexMapBtoA);
                cand.fMapAtoB = std::move(specRes.targetFaceAtoB);
                cand.fMapBtoA = std::move(specRes.targetFaceBtoA);
                evaluateCandidate(cand);
            }
            catch (const std::bad_alloc&)
            {
                throw;
            }
            catch (const std::exception& e)
            {
                cand.valid = false;
                failureSpec = e.what();
            }
            catch (...)
            {
                cand.valid = false;
                failureSpec = "unknown error";
            }
            return cand;
        };

        auto buildProcrustesCandidate = [&]() -> AutoCandidate {
            AutoCandidate cand;
            cand.mode = InitMode::PROCRUSTES;
            try
            {
                ProcrustesInitResult procRes = computeProcrustesInitialization(
                    mesh_A, pos_A, mesh_B, pos_B, solverLandmarks, 25, options.numThreads,
                    &extrinsic_geometry_A, &extrinsic_geometry_B);
                lastInitDiagnostics.poseSearchRan = true;
                lastInitDiagnostics.bestProperPoseCost = procRes.bestProperPoseCost;
                lastInitDiagnostics.bestImproperPoseCost = procRes.bestImproperPoseCost;
                lastInitDiagnostics.poseAmbiguous = procRes.poseAmbiguous;
                lastInitDiagnostics.nearTiedProperPoses = procRes.nearTiedProperPoses;
                lastInitDiagnostics.reflectionFitsBetter =
                    !procRes.poseAmbiguous &&
                    reflectionClearlyBetter(procRes.bestProperPoseCost, procRes.bestImproperPoseCost);
                poseMirrorSuspected = procRes.mirrorSuspected;
                if (canLocalRefine)
                {
                    refineVertexMapLocalSimilarity(
                        mesh_A, geometry_A, mesh_B, geometry_B,
                        extrinsic_geometry_A, extrinsic_geometry_B,
                        procRes.vertexMapAtoB, procRes.vertexMapBtoA,
                        procRes.targetFaceAtoB, procRes.targetFaceBtoA,
                        3, options.numThreads);
                }
                cand.vMapAtoB = std::move(procRes.vertexMapAtoB);
                cand.vMapBtoA = std::move(procRes.vertexMapBtoA);
                cand.fMapAtoB = std::move(procRes.targetFaceAtoB);
                cand.fMapBtoA = std::move(procRes.targetFaceBtoA);
                evaluateCandidate(cand);
            }
            catch (const std::bad_alloc&)
            {
                throw; // out of memory is not "this candidate did not work"
            }
            catch (const std::exception& e)
            {
                cand.valid = false;
                failureProc = e.what();
            }
            catch (...)
            {
                cand.valid = false;
                failureProc = "unknown error";
            }
            return cand;
        };

        AutoCandidate chosen;
        if (!solverLandmarks.empty())
        {
            // Landmarked regime: Spectral + ZoomOut + local similarity is primary; fall back to
            // landmark-anchored Procrustes if Spectral fails full Tier-3 consensus.
            AutoCandidate specCand = buildSpectralCandidate();
            if (specCand.valid && (surfaceGenus == 0 || specCand.topoTier == 3))
            {
                chosen = std::move(specCand);
            }
            else
            {
                AutoCandidate procCand = buildProcrustesCandidate();
                if (!specCand.valid)
                {
                    chosen = std::move(procCand);
                }
                else if (!procCand.valid)
                {
                    chosen = std::move(specCand);
                }
                else if (procCand.topoTier > specCand.topoTier ||
                         (procCand.topoTier == specCand.topoTier && procCand.totalScore < specCand.totalScore))
                {
                    chosen = std::move(procCand);
                }
                else
                {
                    chosen = std::move(specCand);
                }
            }
        }
        else
        {
            // 0-landmark Full-Auto regime: evaluate BOTH Procrustes+LocalSim (symmetry-safe on chiral
            // anatomy like pelvises) AND Spectral+ZoomOut+LocalSim (intrinsic bending-invariant),
            // and select the strictly cleaner valid candidate.
            AutoCandidate procCand = buildProcrustesCandidate();
            AutoCandidate specCand = buildSpectralCandidate();

            if (!procCand.valid && !specCand.valid)
            {
                throw std::runtime_error("autoInitialization: both candidates failed. Procrustes: " + failureProc +
                                         ". Spectral: " + failureSpec + ".");
            }
            else if (!specCand.valid)
            {
                chosen = std::move(procCand);
            }
            else if (!procCand.valid)
            {
                chosen = std::move(specCand);
            }
            else
            {
                if (procCand.topoTier > specCand.topoTier)
                {
                    chosen = std::move(procCand);
                }
                else if (specCand.topoTier > procCand.topoTier)
                {
                    chosen = std::move(specCand);
                }
                else if (procCand.totalScore <= specCand.totalScore)
                {
                    chosen = std::move(procCand);
                }
                else
                {
                    chosen = std::move(specCand);
                }
            }

            if (options.verbose)
            {
                std::cout << std::fixed << std::setprecision(4)
                          << "[AutoInit] 0-landmark selection -> "
                          << (chosen.mode == InitMode::PROCRUSTES ? "PROCRUSTES" : "SPECTRAL")
                          << " | Proc(tier=" << procCand.topoTier << ", score=" << procCand.totalScore
                          << ", flip=" << procCand.geomMetrics.flipFraction
                          << ", rt=" << procCand.geomMetrics.roundTripErr
                          << ", edge=" << procCand.geomMetrics.localEdgeDist
                          << ", rms=" << procCand.geomMetrics.globalRmsAlign << ")"
                          << " vs Spec(tier=" << specCand.topoTier << ", score=" << specCand.totalScore
                          << ", flip=" << specCand.geomMetrics.flipFraction
                          << ", rt=" << specCand.geomMetrics.roundTripErr
                          << ", edge=" << specCand.geomMetrics.localEdgeDist
                          << ", rms=" << specCand.geomMetrics.globalRmsAlign << ")" << std::endl;
            }
        }

        if (!chosen.valid)
        {
            throw std::runtime_error("autoInitialization: failed to produce a valid initialization candidate." +
                                     (failureProc.empty() ? std::string() : " Procrustes: " + failureProc + ".") +
                                     (failureSpec.empty() ? std::string() : " Spectral: " + failureSpec + "."));
        }

        // A reflected pose that fits clearly better than every rotation means the target is a mirror image.
        if (lastInitDiagnostics.poseSearchRan)
        {
            std::cout << std::scientific << std::setprecision(3) << "[AutoInit] Pose check: best rotation cost="
                      << lastInitDiagnostics.bestProperPoseCost << ", best reflection cost="
                      << lastInitDiagnostics.bestImproperPoseCost << ", tied rotations="
                      << lastInitDiagnostics.nearTiedProperPoses << std::defaultfloat << std::endl;
        }
        // A decisive pose result (poseMirrorSuspected) is reported through reflectionFitsBetter, not thrown:
        // see recordPoseSearchResult for the measured false positive.
        if (chosen.orientationReversing)
        {
            throw std::runtime_error(mirroredInputMessage(
                "autoInitialization", "the initial map reverses orientation on the handles: Phi^T J_B Phi == -J_A"));
        }

        if (surfaceGenus >= 1)
        {
            if (outPhiResult != nullptr) *outPhiResult = chosen.phiRes;
            lastInitDiagnostics.phiRepaired =
                (chosen.phiRes.repairedColsAtoB > 0 || chosen.phiRes.repairedColsBtoA > 0) &&
                !chosen.phiRes.rawReverseConsistent;
            lastInitDiagnostics.phiRepairedCols = chosen.phiRes.repairedColsAtoB + chosen.phiRes.repairedColsBtoA;
            lastInitDiagnostics.phiRawReverseChecked = true;
            lastInitDiagnostics.phiRawReverseConsistent = chosen.phiRes.rawReverseConsistent;
            noteExplicitPhiDisagreementImpl("autoInitialization", chosen.phiRes,
                                            poincareBundle.isBuilt() && homologyMapExplicitlySet,
                                            poincareBundle.isBuilt() ? poincareBundle.homologyMap() : Eigen::MatrixXi(),
                                            lastInitDiagnostics);
            if (!poincareBundle.isBuilt() || (!homologyMapExplicitlySet && allowAutoInferPhi))
            {
                if (!allowAutoInferPhi)
                {
                    throw std::runtime_error(
                        "autoInitialization: Poincare bundle is not built and allowAutoInferPhi is false; "
                        "call setHomologyMap() or provide a .phi file first.");
                }
                if (!chosen.phiRes.symplecticAtoB)
                {
                    if (lastInitDiagnostics.reflectionFitsBetter)
                    {
                        // Near-symmetric anatomy: the pose test alone cannot prove a mirrored pair, but together
                        // with a homology map that cannot be made orientation-preserving it does.
                        std::ostringstream ev;
                        ev << std::scientific << std::setprecision(2) << "a reflected pose fits better than any rotation (cost "
                           << lastInitDiagnostics.bestImproperPoseCost << " against " << lastInitDiagnostics.bestProperPoseCost
                           << "), and no orientation-preserving homology map could be inferred";
                        throw std::runtime_error(mirroredInputMessage("autoInitialization", ev.str()));
                    }
                    throw std::runtime_error(formatNonSymplecticDiagnostic(
                        "autoInitialization (consensus auto-Phi)", chosen.phiRes.PhiAtoB, cohom_A.J, cohom_B.J));
                }
                if (!poincareBundle.isBuilt() || chosen.phiRes.PhiAtoB != poincareBundle.homologyMap())
                {
                    buildPoincareBundleInternal(chosen.phiRes.PhiAtoB);
                }
            }

            if (poincareBundle.isBuilt() && chosen.phiRes.symplecticAtoB &&
                chosen.phiRes.PhiAtoB == poincareBundle.homologyMap())
            {
                if (chosen.phiRes.repairedColsAtoB == 0 && chosen.phiRes.repairedColsBtoA > 0)
                {
                    reconstructConsistentInverseMap(
                        mesh_A, mesh_B, geometry_B,
                        chosen.vMapAtoB, chosen.vMapBtoA, chosen.fMapBtoA);
                }
                else if (chosen.phiRes.repairedColsBtoA == 0 && chosen.phiRes.repairedColsAtoB > 0)
                {
                    reconstructConsistentInverseMap(
                        mesh_B, mesh_A, geometry_A,
                        chosen.vMapBtoA, chosen.vMapAtoB, chosen.fMapAtoB);
                }
            }
        }
        else if (outPhiResult != nullptr)
        {
            *outPhiResult = chosen.phiRes;
        }

        // In 0-landmark Full-Auto mode (or opt-in --supplement-auto-anchors with sparse user landmarks)
        // on g >= 1 anatomy, extract up to 14 total well-spread, mutually-bijective, salient-curvature
        // soft auto-anchors (weight 0.82) from the winning correspondence to anchor extrinsic ridges/crests
        // (preventing tangential minimal-surface drift across broad smooth genus-0 regions like iliac wings).
        const bool wantAutoAnchors =
            solverLandmarks.empty() || (options.supplementAutoAnchors && solverLandmarks.size() < 14);
        if (wantAutoAnchors && surfaceGenus >= 1 && canLocalRefine &&
            chosen.topoTier >= 2 && chosen.geomMetrics.flipFraction < 0.20)
        {
            SurfaceMesh& extMeshA = extrinsic_geometry_A.mesh;
            SurfaceMesh& extMeshB = extrinsic_geometry_B.mesh;
            extrinsic_geometry_A.requireVertexPositions();
            extrinsic_geometry_B.requireVertexPositions();
            extrinsic_geometry_B.requireVertexNormals();
            extrinsic_geometry_A.requireMeshLengthScale();
            extrinsic_geometry_B.requireMeshLengthScale();
            const double hA = std::max(1e-12, extrinsic_geometry_A.meshLengthScale);
            const double hB = std::max(1e-12, extrinsic_geometry_B.meshLengthScale);
            const size_t nVA = extMeshA.nVertices();

            std::vector<Vector3> userLmPosA;
            double userExclRad2 = 0.0;
            if (!solverLandmarks.empty())
            {
                Vector3 bbMin{std::numeric_limits<double>::infinity(),
                              std::numeric_limits<double>::infinity(),
                              std::numeric_limits<double>::infinity()};
                Vector3 bbMax{-std::numeric_limits<double>::infinity(),
                              -std::numeric_limits<double>::infinity(),
                              -std::numeric_limits<double>::infinity()};
                for (Vertex v : extMeshA.vertices())
                {
                    const Vector3 p = extrinsic_geometry_A.vertexPositions[v];
                    bbMin.x = std::min(bbMin.x, p.x); bbMax.x = std::max(bbMax.x, p.x);
                    bbMin.y = std::min(bbMin.y, p.y); bbMax.y = std::max(bbMax.y, p.y);
                    bbMin.z = std::min(bbMin.z, p.z); bbMax.z = std::max(bbMax.z, p.z);
                }
                const double diagA = (bbMax - bbMin).norm();
                const double exclRad = std::max(4.0 * hA, 0.12 * diagA);
                userExclRad2 = exclRad * exclRad;

                userLmPosA.reserve(solverLandmarks.size());
                for (const Landmark& lm : solverLandmarks)
                {
                    for (const SurfacePoint& sp : lm.pt_A)
                    {
                        if (sp.type == SurfacePointType::Vertex)
                        {
                            userLmPosA.push_back(
                                extrinsic_geometry_A.vertexPositions[extMeshA.vertex(sp.vertex.getIndex())]);
                        }
                    }
                }
            }

            std::vector<size_t> mapAB(nVA, 0), mapBA(extMeshB.nVertices(), 0);
            for (Vertex v : mesh_A.vertices()) mapAB[v.getIndex()] = chosen.vMapAtoB[v].getIndex();
            for (Vertex v : mesh_B.vertices()) mapBA[v.getIndex()] = chosen.vMapBtoA[v].getIndex();

            struct AnchorCand
            {
                size_t vA;
                size_t vB;
                double saliency;
            };
            std::vector<AnchorCand> cands;
            cands.reserve(nVA);

            for (size_t i = 0; i < nVA; ++i)
            {
                const size_t j = mapAB[i];
                const size_t iBack = mapBA[j];
                const Vector3 pA = extrinsic_geometry_A.vertexPositions[extMeshA.vertex(i)];
                if (!userLmPosA.empty())
                {
                    bool tooCloseToUser = false;
                    for (const Vector3& up : userLmPosA)
                    {
                        if ((pA - up).norm2() < userExclRad2) { tooCloseToUser = true; break; }
                    }
                    if (tooCloseToUser) continue;
                }
                const Vector3 pBack = extrinsic_geometry_A.vertexPositions[extMeshA.vertex(iBack)];
                if ((pBack - pA).norm() > 1.15 * hA) continue;

                // Require local continuity (no jump across sheets) and zero negatively-oriented
                // non-degenerate incident triangles (skipping Voronoi vertex-snapping collisions k0==k1).
                Vertex vi = extMeshA.vertex(i);
                const Vector3 qCenter = extrinsic_geometry_B.vertexPositions[extMeshB.vertex(j)];
                bool localJump = false;
                for (Vertex nb : vi.adjacentVertices())
                {
                    const Vector3 qNb = extrinsic_geometry_B.vertexPositions[extMeshB.vertex(mapAB[nb.getIndex()])];
                    if ((qNb - qCenter).norm() > 2.75 * hB) { localJump = true; break; }
                }
                if (localJump) continue;

                int nPos = 0, nNeg = 0;
                for (Face f : vi.adjacentFaces())
                {
                    Halfedge h0 = f.halfedge();
                    const size_t k0 = mapAB[h0.tailVertex().getIndex()];
                    const size_t k1 = mapAB[h0.next().tailVertex().getIndex()];
                    const size_t k2 = mapAB[h0.next().next().tailVertex().getIndex()];
                    if (k0 == k1 || k1 == k2 || k2 == k0) continue;
                    const Vector3 q0 = extrinsic_geometry_B.vertexPositions[extMeshB.vertex(k0)];
                    const Vector3 q1 = extrinsic_geometry_B.vertexPositions[extMeshB.vertex(k1)];
                    const Vector3 q2 = extrinsic_geometry_B.vertexPositions[extMeshB.vertex(k2)];
                    const Vector3 cr = cross(q1 - q0, q2 - q0);
                    if (cr.norm2() <= 1e-24) continue;
                    const Vector3 refN = extrinsic_geometry_B.vertexNormals[extMeshB.vertex(k0)] +
                                         extrinsic_geometry_B.vertexNormals[extMeshB.vertex(k1)] +
                                         extrinsic_geometry_B.vertexNormals[extMeshB.vertex(k2)];
                    if (dot(cr, refN) > 0.0) ++nPos;
                    else ++nNeg;
                }
                if (nNeg > 0 || nPos < 3) continue;

                // Extrinsic ridge/crest saliency: normalized mean-curvature displacement ||p - avg(nbrs)|| / hA
                Vector3 nbrMean{0.0, 0.0, 0.0};
                int deg = 0;
                for (Vertex nb : vi.adjacentVertices())
                {
                    nbrMean += extrinsic_geometry_A.vertexPositions[nb];
                    ++deg;
                }
                if (deg == 0) continue;
                nbrMean /= static_cast<double>(deg);
                const double sal = (pA - nbrMean).norm() / hA;
                cands.push_back(AnchorCand{i, j, sal});
            }

            if (cands.size() >= 8)
            {
                // Drop top 5% sharp single-vertex spikes (often thin foramina edges) and keep broad ridges
                // across the upper 65% of mutually consistent vertices for well-spread FPS anchors.
                std::sort(cands.begin(), cands.end(), [](const AnchorCand& a, const AnchorCand& b) {
                    return a.saliency > b.saliency;
                });
                const size_t skipTop = (cands.size() > 40) ? (cands.size() / 20) : 0;
                const size_t poolEnd = std::min(cands.size(), skipTop + std::max<size_t>(16, (cands.size() * 65) / 100));
                std::vector<AnchorCand> pool(cands.begin() + static_cast<std::ptrdiff_t>(skipTop),
                                             cands.begin() + static_cast<std::ptrdiff_t>(poolEnd));

                const size_t maxAdd = solverLandmarks.empty()
                    ? size_t{14}
                    : ((solverLandmarks.size() < 14) ? (14 - solverLandmarks.size()) : size_t{0});
                const size_t kTarget = std::min(maxAdd, pool.size());
                std::vector<size_t> pickedIdx;
                pickedIdx.reserve(kTarget);

                std::vector<double> minD2(pool.size(), std::numeric_limits<double>::infinity());
                if (kTarget > 0)
                {
                    if (userLmPosA.empty())
                    {
                        pickedIdx.push_back(0);
                    }
                    else
                    {
                        size_t firstBestC = 0;
                        double firstBestD2 = -1.0;
                        for (size_t c = 0; c < pool.size(); ++c)
                        {
                            const Vector3 pc = extrinsic_geometry_A.vertexPositions[extMeshA.vertex(pool[c].vA)];
                            for (const Vector3& up : userLmPosA)
                            {
                                const double d2 = (pc - up).norm2();
                                if (d2 < minD2[c]) minD2[c] = d2;
                            }
                            if (minD2[c] > firstBestD2)
                            {
                                firstBestD2 = minD2[c];
                                firstBestC = c;
                            }
                        }
                        if (firstBestD2 > (9.0 * hA * hA))
                        {
                            pickedIdx.push_back(firstBestC);
                        }
                    }

                    for (size_t k = pickedIdx.size(); k < kTarget && !pickedIdx.empty(); ++k)
                    {
                        const Vector3 lastP = extrinsic_geometry_A.vertexPositions[extMeshA.vertex(pool[pickedIdx.back()].vA)];
                        size_t bestC = 0;
                        double bestD2 = -1.0;
                        for (size_t c = 0; c < pool.size(); ++c)
                        {
                            const Vector3 pc = extrinsic_geometry_A.vertexPositions[extMeshA.vertex(pool[c].vA)];
                            const double d2 = (pc - lastP).norm2();
                            if (d2 < minD2[c]) minD2[c] = d2;
                            if (minD2[c] > bestD2)
                            {
                                bestD2 = minD2[c];
                                bestC = c;
                            }
                        }
                        if (bestD2 <= (9.0 * hA * hA)) break; // enforce >= 3h separation between auto-anchors
                        pickedIdx.push_back(bestC);
                    }
                }

                std::vector<Landmark> autoLms;
                autoLms.reserve(pickedIdx.size());
                for (size_t ci : pickedIdx)
                {
                    autoLms.push_back(Landmark{
                        {SurfacePoint(mesh_A.vertex(pool[ci].vA))},
                        {SurfacePoint(mesh_B.vertex(pool[ci].vB))},
                        0.82
                    });
                }
                if (!autoLms.empty())
                {
                    if (solverLandmarks.empty())
                    {
                        setLandmarks(autoLms);
                    }
                    else
                    {
                        std::vector<Landmark> combinedLms = landmarks;
                        combinedLms.insert(combinedLms.end(), autoLms.begin(), autoLms.end());
                        setLandmarks(combinedLms);
                    }
                    lastInitDiagnostics.autoAnchorCount = autoLms.size();
                    if (outAutoAnchors != nullptr) *outAutoAnchors = autoLms;
                    if (options.verbose)
                    {
                        std::cout << "[AutoInit] Extracted " << autoLms.size()
                                  << (solverLandmarks.empty() ? "" : " supplementary")
                                  << " soft salient auto-anchors (pool=" << pool.size()
                                  << ", flip=" << chosen.geomMetrics.flipFraction << ")" << std::endl;
                    }
                }
            }
        }

        initializeFromTargetFaces(chosen.fMapAtoB, chosen.fMapBtoA);
        return chosen.mode;
    }

    geometrycentral::Vector<std::complex<double>> MinimalMatchingSolver::applyMatrixFreeInitMatvec(
        const VertexData<Face>& targetFaceAtoB,
        const VertexData<Face>& targetFaceBtoA,
        const geometrycentral::Vector<std::complex<double>>& x,
        Vector<double>* outFlatHolA,
        Vector<double>* outFlatHolB) const
    {
        if (surfaceGenus < 1 || !poincareBundle.isBuilt())
        {
            throw std::runtime_error("applyMatrixFreeInitMatvec: requires genus >= 1 with built Poincare bundle");
        }
        MatrixFreeInitOperator op;
        op.build(mesh_A, mesh_B, productMesh, cohom_A, cohom_B, coexactSolver_A, coexactSolver_B,
                 poincareBundle, targetFaceAtoB, targetFaceBtoA,
                 options.trivialConnectionBlendingWeight,
                 options.initializeFlatHolonomyFromMap,
                 options.removeResidualSliceHolonomyOnInit,
                 flatHolonomyA, flatHolonomyB);
        if (outFlatHolA != nullptr) *outFlatHolA = op.flatHolA;
        if (outFlatHolB != nullptr) *outFlatHolB = op.flatHolB;
        return op.apply(x, options.numThreads);
    }

    void MinimalMatchingSolver::initializeFromTargetFaces(const VertexData<Face>& targetFaceAtoB,
                                                          const VertexData<Face>& targetFaceBtoA)
    {
        const size_t nv_prod = productMesh.nCells(0);
        const size_t nA = mesh_A.nVertices();
        const size_t nB = mesh_B.nVertices();
        const double t = options.trivialConnectionBlendingWeight;

        if (surfaceGenus == 0)
        {
            geometrycentral::Vector<double> massA(nA);
            geometrycentral::Vector<double> massB(nB);
            std::vector<SparseMatrix<std::complex<double>>> connectionLaplacianASlices(nA);
            std::vector<SparseMatrix<std::complex<double>>> connectionLaplacianBSlices(nB);

            // Deduplicate co-exact solves by unique target face on B
            std::vector<Vector<double>> cachedStarDuB(mesh_B.nFaces());
            std::vector<char> hasCachedStarDuB(mesh_B.nFaces(), 0);
            const double totalCurvB = correspondenceCurvature_B.raw().sum();

            closestPointConnection_A = VertexData<HalfedgeData<Vector2>>(mesh_A, HalfedgeData<Vector2>(mesh_B, Vector2{1,0}));
            closestPointCurvature_A = VertexData<FaceData<double>>(mesh_A, FaceData<double>(mesh_B, 0));
            for (Vertex v_A : mesh_A.vertices())
            {
                Face target_face = targetFaceAtoB[v_A];
                const size_t fIdx = productMesh.fInd_B[target_face];
                FaceData<double> target_curvature(mesh_B, 0);
                target_curvature[target_face] += totalCurvB;
                target_curvature = t * target_curvature + (1. - t) * correspondenceCurvature_B;
                closestPointCurvature_A[v_A] = target_curvature;

                if (!hasCachedStarDuB[fIdx])
                {
                    geometrycentral::Vector<double> curvature_change = target_curvature.raw() - correspondenceCurvature_B.raw();
                    cachedStarDuB[fIdx] = coexactSolver_B.solve1Form(curvature_change);
                    hasCachedStarDuB[fIdx] = 1;
                }
                const geometrycentral::Vector<double>& star_du = cachedStarDuB[fIdx];

                for (Halfedge ij : mesh_B.halfedges())
                {
                    size_t iIJ = productMesh.eInd_B[ij.edge()];
                    int s = ij.edge().halfedge() == ij ? 1 : -1;
                    closestPointConnection_A[v_A][ij] = Vector2::fromAngle(s * star_du(iIJ)) * correspondenceConnection_B[ij];
                }
            }

            // Deduplicate co-exact solves by unique target face on A
            std::vector<Vector<double>> cachedStarDuA(mesh_A.nFaces());
            std::vector<char> hasCachedStarDuA(mesh_A.nFaces(), 0);
            const double totalCurvA = correspondenceCurvature_A.raw().sum();

            closestPointConnection_B = VertexData<HalfedgeData<Vector2>>(mesh_B, HalfedgeData<Vector2>(mesh_A, Vector2{1,0}));
            closestPointCurvature_B = VertexData<FaceData<double>>(mesh_B, FaceData<double>(mesh_A, 0));
            for (Vertex v_B : mesh_B.vertices())
            {
                Face target_face = targetFaceBtoA[v_B];
                const size_t fIdx = productMesh.fInd_A[target_face];
                FaceData<double> target_curvature(mesh_A, 0);
                target_curvature[target_face] += totalCurvA;
                target_curvature = t * target_curvature + (1. - t) * correspondenceCurvature_A;
                closestPointCurvature_B[v_B] = target_curvature;

                if (!hasCachedStarDuA[fIdx])
                {
                    geometrycentral::Vector<double> curvature_change = target_curvature.raw() - correspondenceCurvature_A.raw();
                    cachedStarDuA[fIdx] = coexactSolver_A.solve1Form(curvature_change);
                    hasCachedStarDuA[fIdx] = 1;
                }
                const geometrycentral::Vector<double>& star_du = cachedStarDuA[fIdx];

                for (Halfedge ij : mesh_A.halfedges())
                {
                    size_t iIJ = productMesh.eInd_A[ij.edge()];
                    int s = ij.edge().halfedge() == ij ? 1 : -1;
                    closestPointConnection_B[v_B][ij] = Vector2::fromAngle(s * star_du(iIJ)) * correspondenceConnection_A[ij];
                }
            }

            for (Vertex v_A : mesh_A.vertices())
            {
                size_t iA = productMesh.vInd_A[v_A];
                massA(static_cast<Eigen::Index>(iA)) = geometry_A.vertexDualAreas[v_A];
                connectionLaplacianASlices[iA] =
                    complexBundleLaplacianDEC(mesh_B, geometry_B, closestPointConnection_A[v_A], closestPointCurvature_A[v_A]);
            }

            for (Vertex v_B : mesh_B.vertices())
            {
                size_t iB = productMesh.vInd_B[v_B];
                massB(static_cast<Eigen::Index>(iB)) = geometry_B.vertexDualAreas[v_B];
                connectionLaplacianBSlices[iB] =
                    complexBundleLaplacianDEC(mesh_A, geometry_A, closestPointConnection_B[v_B], closestPointCurvature_B[v_B]);
            }

            // The per-slice connections and curvatures were only needed to assemble the slice Laplacians above.
            // They are members, so without this they stay allocated (about 224 bytes per vertex pair, 5.6 GB at
            // 5,000 x 5,000 vertices) for the lifetime of the solver.
            closestPointConnection_A = VertexData<HalfedgeData<Vector2>>();
            closestPointConnection_B = VertexData<HalfedgeData<Vector2>>();
            closestPointCurvature_A = VertexData<FaceData<double>>();
            closestPointCurvature_B = VertexData<FaceData<double>>();

            geometrycentral::Vector<std::complex<double>> mass_diag(nv_prod);
            for (Vertex v_A : mesh_A.vertices())
                for (Vertex v_B : mesh_B.vertices())
                {
                    mass_diag(productMesh.vertexIndex(v_A, v_B)) =
                        geometry_A.vertexDualAreas[v_A] * geometry_B.vertexDualAreas[v_B];
                }

            auto energyMatvec = [&](const geometrycentral::Vector<std::complex<double>>& x) {
                return slicewiseMatrixVectorProduct(connectionLaplacianASlices, connectionLaplacianBSlices, massA, massB, nullptr, 0., nA, nB, x);
            };
            auto massMatvec = [&](const geometrycentral::Vector<std::complex<double>>& x) {
                return mass_diag.cwiseProduct(x);
            };
            initializationSection = smallestEigenvectorBLOPEX(energyMatvec, massMatvec, nv_prod, 1000, 1e-6, options.verbose);
            currentSection = initializationSection;
            return;
        }

        // Genus >= 1: matrix-free BLOPEX initialization with unique target-face deduplication
        if (!poincareBundle.isBuilt())
        {
            throw std::runtime_error("initializeFromTargetFaces: Poincare bundle not built; call setHomologyMap first");
        }

        auto tBuild0 = std::chrono::high_resolution_clock::now();
        MatrixFreeInitOperator initOp;
        initOp.build(mesh_A, mesh_B, productMesh, cohom_A, cohom_B, coexactSolver_A, coexactSolver_B,
                     poincareBundle, targetFaceAtoB, targetFaceBtoA,
                     t, options.initializeFlatHolonomyFromMap,
                     options.removeResidualSliceHolonomyOnInit,
                     flatHolonomyA, flatHolonomyB);
        auto tBuild1 = std::chrono::high_resolution_clock::now();
        lastInitBuildMs = std::chrono::duration<double, std::milli>(tBuild1 - tBuild0).count();
        flatHolonomyA = initOp.flatHolA;
        flatHolonomyB = initOp.flatHolB;

        const Vector<double>& mA = poincareBundle.lumpedMassA();
        const Vector<double>& mB = poincareBundle.lumpedMassB();
        Vector<double> degA = Vector<double>::Zero(static_cast<Eigen::Index>(nA));
        for (const auto& e : poincareBundle.edgeListA())
        {
            degA(static_cast<Eigen::Index>(e.iTail)) += e.weight;
            degA(static_cast<Eigen::Index>(e.iTip)) += e.weight;
        }
        Vector<double> degB = Vector<double>::Zero(static_cast<Eigen::Index>(nB));
        for (const auto& e : poincareBundle.edgeListB())
        {
            degB(static_cast<Eigen::Index>(e.iTail)) += e.weight;
            degB(static_cast<Eigen::Index>(e.iTip)) += e.weight;
        }

        LargeBuffer<double> mass_diag(nv_prod, false);
        LargeBuffer<double> jacobi_inv_diag(nv_prod, false);
        const Eigen::Index nA_idx = static_cast<Eigen::Index>(nA);
        parallelForRange(
            0,
            nB,
            options.numThreads,
            [&](size_t /*tid*/, size_t bBegin, size_t bEnd) {
                for (size_t iB = bBegin; iB < bEnd; ++iB)
                {
                    const Eigen::Index colB = static_cast<Eigen::Index>(iB);
                    const double massB_i = mB(colB);
                    const double degB_i = degB(colB);
                    const size_t offset = static_cast<size_t>(colB * nA_idx);
                    double* dstM = mass_diag.data() + offset;
                    double* dstP = jacobi_inv_diag.data() + offset;
                    for (Eigen::Index iA = 0; iA < nA_idx; ++iA)
                    {
                        dstM[iA] = mA(iA) * massB_i;
                        const double d = mA(iA) * degB_i + massB_i * degA(iA);
                        dstP[iA] = (d > 1e-12) ? (1.0 / d) : 1.0;
                    }
                }
            },
            16);

        const int nThreads = options.numThreads;
        lastInitWarmStartMs = 0.0;
        LargeBuffer<std::complex<double>> bfsGuess;
        if (options.useBfsWarmStart)
        {
            auto tWs0 = std::chrono::high_resolution_clock::now();
            bfsGuess = initOp.buildBfsWarmStart(targetFaceAtoB, productMesh, nThreads);
            auto tWs1 = std::chrono::high_resolution_clock::now();
            lastInitWarmStartMs = std::chrono::duration<double, std::milli>(tWs1 - tWs0).count();
        }

        lastInitMatvecMs = 0.0;
        lastInitMatvecCalls = 0;
        auto energyMatvecInPlace = [&](Eigen::Ref<const ComplexVector> x,
                                       Eigen::Ref<ComplexVector> y) {
            auto tm0 = std::chrono::high_resolution_clock::now();
            initOp.applyInPlaceRaw(x.data(), y.data(), nThreads);
            auto tm1 = std::chrono::high_resolution_clock::now();
            lastInitMatvecMs += std::chrono::duration<double, std::milli>(tm1 - tm0).count();
            ++lastInitMatvecCalls;
        };
        auto massMatvecInPlace = [&](Eigen::Ref<const ComplexVector> x,
                                     Eigen::Ref<ComplexVector> y) {
            const double* mp = mass_diag.data();
            const std::complex<double>* xp = x.data();
            std::complex<double>* yp = y.data();
            if (nThreads != 1 && nv_prod >= 16384)
            {
                parallelForRange(
                    0, nv_prod, nThreads,
                    [mp, xp, yp](size_t, size_t b0, size_t b1) {
                        for (size_t i = b0; i < b1; ++i) yp[i] = mp[i] * xp[i];
                    },
                    4096, 8);
            }
            else
            {
                for (size_t i = 0; i < nv_prod; ++i) yp[i] = mp[i] * xp[i];
            }
        };
        auto precondMatvecInPlace = [&](Eigen::Ref<const ComplexVector> x,
                                        Eigen::Ref<ComplexVector> y) {
            const double* pp = jacobi_inv_diag.data();
            const std::complex<double>* xp = x.data();
            std::complex<double>* yp = y.data();
            if (nThreads != 1 && nv_prod >= 16384)
            {
                parallelForRange(
                    0, nv_prod, nThreads,
                    [pp, xp, yp](size_t, size_t b0, size_t b1) {
                        for (size_t i = b0; i < b1; ++i) yp[i] = pp[i] * xp[i];
                    },
                    4096, 8);
            }
            else
            {
                for (size_t i = 0; i < nv_prod; ++i) yp[i] = pp[i] * xp[i];
            }
        };
        auto tBlop0 = std::chrono::high_resolution_clock::now();
        initializationSection.resize(static_cast<Eigen::Index>(nv_prod));
        smallestEigenvectorBLOPEXInPlaceRaw(
            energyMatvecInPlace, massMatvecInPlace, nv_prod, 1000, initializationSection.data(),
            1e-6, options.verbose, 1, nThreads, precondMatvecInPlace,
            bfsGuess.empty() ? nullptr : bfsGuess.data(), bfsGuess.size());
        auto tBlop1 = std::chrono::high_resolution_clock::now();
        lastInitBlopexMs = std::chrono::duration<double, std::milli>(tBlop1 - tBlop0).count();
        currentSection = initializationSection;
        bfsGuess.reset();
        mass_diag.reset();
        jacobi_inv_diag.reset();
#ifdef __APPLE__
        malloc_zone_pressure_relief(nullptr, 0);
#endif
    }

    // The section must exist and match the product mesh, and for genus >= 1 the bundle must be built. Called
    // before anything reads the section, so "Refine" or "Extract" before "Initialize" is an error message
    // instead of an out-of-bounds read.
    void MinimalMatchingSolver::requireSectionOrThrow(const char* what) const
    {
        const size_t expected = mesh_A.nVertices() * mesh_B.nVertices();
        if (static_cast<size_t>(currentSection.size()) != expected)
        {
            throw std::runtime_error(std::string(what) + ": there is no section to work on (size " +
                                     std::to_string(currentSection.size()) + ", expected " + std::to_string(expected) +
                                     "). Run an initialization first.");
        }
        if (surfaceGenus >= 1 && !poincareBundle.isBuilt())
        {
            throw std::runtime_error(std::string(what) + ": the Poincare bundle is not built; run an initialization or "
                                                        "set the homology map first.");
        }
    }

    std::pair<VertexData<SurfacePoint>, VertexData<SurfacePoint>> MinimalMatchingSolver::extractCorrespondence(ExtractionStats* stats)
    {
        auto &psi = currentSection;
        requireSectionOrThrow("extractCorrespondence");

        VertexData<SurfacePoint> pos_A(mesh_A);
        VertexData<SurfacePoint> pos_B(mesh_B);

        ExtractionStats localStats;
        localStats.nSlicesA = mesh_A.nVertices();
        localStats.nSlicesB = mesh_B.nVertices();

        if (surfaceGenus >= 1)
        {
            // Fast vectorized & parallelized slice extraction for g >= 1 (avoids redundant 2g dot products per face)
            const size_t nA = mesh_A.nVertices();
            const size_t nB = mesh_B.nVertices();
            const Eigen::Index nA_idx = static_cast<Eigen::Index>(nA);
            const size_t nEA = mesh_A.nEdges();
            const size_t nEB = mesh_B.nEdges();
            const size_t nFA = mesh_A.nFaces();
            const size_t nFB = mesh_B.nFaces();

            struct FlatFace
            {
                Face face;
                size_t v[3];
                size_t e[3];
                int8_t s[3];
                double curv;
            };

            std::vector<Vertex> vertsA(nA), vertsB(nB);
            for (Vertex v : mesh_A.vertices()) vertsA[productMesh.vInd_A[v]] = v;
            for (Vertex v : mesh_B.vertices()) vertsB[productMesh.vInd_B[v]] = v;

            std::vector<FlatFace> facesA(nFA), facesB(nFB);
            const Vector<double>& curvA = poincareBundle.baseCurvatureA();
            const Vector<double>& curvB = poincareBundle.baseCurvatureB();

            for (Face f : mesh_A.faces())
            {
                const size_t fIdx = productMesh.fInd_A[f];
                FlatFace& ff = facesA[fIdx];
                ff.face = f;
                ff.curv = curvA(static_cast<Eigen::Index>(fIdx));
                int c = 0;
                for (Halfedge ij : f.adjacentHalfedges())
                {
                    ff.v[c] = productMesh.vInd_A[ij.tailVertex()];
                    ff.e[c] = productMesh.eInd_A[ij.edge()];
                    ff.s[c] = (ij == ij.edge().halfedge()) ? 1 : -1;
                    ++c;
                }
            }
            for (Face f : mesh_B.faces())
            {
                const size_t fIdx = productMesh.fInd_B[f];
                FlatFace& ff = facesB[fIdx];
                ff.face = f;
                ff.curv = curvB(static_cast<Eigen::Index>(fIdx));
                int c = 0;
                for (Halfedge ij : f.adjacentHalfedges())
                {
                    ff.v[c] = productMesh.vInd_B[ij.tailVertex()];
                    ff.e[c] = productMesh.eInd_B[ij.edge()];
                    ff.s[c] = (ij == ij.edge().halfedge()) ? 1 : -1;
                    ++c;
                }
            }

            const Vector<double> basePlusFlatA = poincareBundle.baseEdgeAnglesA() + poincareBundle.harmonicFormsA() * flatHolonomyA;
            const Vector<double> basePlusFlatB = poincareBundle.baseEdgeAnglesB() + poincareBundle.harmonicFormsB() * flatHolonomyB;
            const DenseMatrix<double>& crossA = poincareBundle.crossCoefficientsA();
            const DenseMatrix<double>& crossB = poincareBundle.crossCoefficientsB();
            const DenseMatrix<double>& thetaA_T = poincareBundle.vertexPotentialsATransposed();
            const DenseMatrix<double>& thetaB_T = poincareBundle.vertexPotentialsBTransposed();

            // Pre-extract flat extrinsic vertex coordinates indexed by mesh_A / mesh_B vertex index
            // for Pass-2 neighbor-coherence tie-breaking on multi-vortex slices.
            const bool haveExtA = (extrinsic_geometry_A.mesh.nVertices() == nA);
            const bool haveExtB = (extrinsic_geometry_B.mesh.nVertices() == nB);
            std::vector<Vector3> extPosA(haveExtA ? nA : 0, Vector3{0.0, 0.0, 0.0});
            std::vector<Vector3> extPosB(haveExtB ? nB : 0, Vector3{0.0, 0.0, 0.0});
            if (haveExtA)
            {
                for (Vertex v : mesh_A.vertices())
                {
                    extPosA[productMesh.vInd_A[v]] =
                        extrinsic_geometry_A.vertexPositions[extrinsic_geometry_A.mesh.vertex(v.getIndex())];
                }
            }
            if (haveExtB)
            {
                for (Vertex v : mesh_B.vertices())
                {
                    extPosB[productMesh.vInd_B[v]] =
                        extrinsic_geometry_B.vertexPositions[extrinsic_geometry_B.mesh.vertex(v.getIndex())];
                }
            }

            struct VortexCand
            {
                size_t faceIdx;
                int degree;
                SurfacePoint sp;
                double minAbs;
                Vector3 pos3D;
            };

            auto resolveMultiVortexSlices = [&](const std::vector<Vertex>& srcVerts,
                                                const VertexData<size_t>& srcVInd,
                                                const std::vector<FlatFace>& dstFaces,
                                                bool haveDstExt,
                                                std::vector<SurfacePoint>& outSP,
                                                const std::vector<Vector3>& resolvedPos,
                                                const std::vector<uint8_t>& resolvedKind,
                                                const std::vector<std::vector<VortexCand>>& multiPos,
                                                const std::vector<std::vector<VortexCand>>& multiNeg) {
                auto sharesVert = [&](size_t f1, size_t f2) -> bool {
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

                    // Compute 1-ring neighbor centroid on destination surface (preferring unique +1 neighbors)
                    Vector3 centroid{0.0, 0.0, 0.0};
                    size_t nUniqueNbr = 0;
                    if (haveDstExt)
                    {
                        for (Vertex nb : srcVerts[iS].adjacentVertices())
                        {
                            const size_t nbIdx = srcVInd[nb];
                            if (resolvedKind[nbIdx] == 2)
                            {
                                centroid += resolvedPos[nbIdx];
                                ++nUniqueNbr;
                            }
                        }
                        if (nUniqueNbr == 0)
                        {
                            for (Vertex nb : srcVerts[iS].adjacentVertices())
                            {
                                const size_t nbIdx = srcVInd[nb];
                                if (resolvedKind[nbIdx] >= 1)
                                {
                                    centroid += resolvedPos[nbIdx];
                                    ++nUniqueNbr;
                                }
                            }
                        }
                        if (nUniqueNbr > 0)
                        {
                            centroid /= static_cast<double>(nUniqueNbr);
                        }
                    }
                    const bool hasCentroid = (haveDstExt && nUniqueNbr > 0);

                    size_t bestIdx = 0;
                    bool bestIsolated = false;
                    double bestDist = std::numeric_limits<double>::infinity();
                    double bestMinAbs = std::numeric_limits<double>::infinity();

                    for (size_t k = 0; k < posCands.size(); ++k)
                    {
                        bool isolated = true;
                        for (const auto& nc : negCands)
                        {
                            if (sharesVert(posCands[k].faceIdx, nc.faceIdx))
                            {
                                isolated = false;
                                break;
                            }
                        }
                        const double dist = hasCentroid ? (posCands[k].pos3D - centroid).norm() : 0.0;
                        bool better = false;
                        if (k == 0)
                        {
                            better = true;
                        }
                        else if (isolated != bestIsolated)
                        {
                            better = isolated;
                        }
                        else if (hasCentroid && std::abs(dist - bestDist) > 1e-9 * std::max(1.0, bestDist))
                        {
                            better = (dist < bestDist);
                        }
                        else if (posCands[k].minAbs < bestMinAbs)
                        {
                            better = true;
                        }

                        if (better)
                        {
                            bestIdx = k;
                            bestIsolated = isolated;
                            bestDist = dist;
                            bestMinAbs = posCands[k].minAbs;
                        }
                    }
                    outSP[iS] = posCands[bestIdx].sp;
                }
            };

            // A -> B slices (Pass 1: parallel extraction; Pass 2: neighbor-coherence tie-breaking)
            std::vector<SurfacePoint> outA(nA);
            std::vector<Vector3> resolvedPosA(nA, Vector3{0.0, 0.0, 0.0});
            std::vector<uint8_t> resolvedKindA(nA, 0); // 0=unresolved/multi, 1=single +1 w/ dipole, 2=unique +1
            std::vector<std::vector<VortexCand>> multiPosA(nA), multiNegA(nA);
            const size_t nChunksA = computeParallelChunkCount(0, nA, options.numThreads, 8);
            std::vector<ExtractionStats> chunkStatsA(nChunksA);

            parallelForRange(
                0, nA, options.numThreads,
                [&](size_t tid, size_t aBegin, size_t aEnd) {
                    ExtractionStats st;
                    Vector<double> phiEdge(static_cast<Eigen::Index>(nEB));
                    std::vector<std::complex<double>> rhoEdge(nEB);
                    std::vector<std::complex<double>> slicePsi(nB);
                    std::vector<double> sliceAbs(nB);

                    for (size_t iA = aBegin; iA < aEnd; ++iA)
                    {
                        phiEdge = basePlusFlatB;
                        phiEdge.noalias() += crossB * thetaA_T.col(static_cast<Eigen::Index>(iA));
                        for (size_t iE = 0; iE < nEB; ++iE)
                        {
                            const double ph = phiEdge(static_cast<Eigen::Index>(iE));
                            rhoEdge[iE] = std::complex<double>(std::cos(ph), std::sin(ph));
                        }
                        for (size_t iB = 0; iB < nB; ++iB)
                        {
                            const std::complex<double> z = psi(static_cast<Eigen::Index>(iA) + static_cast<Eigen::Index>(iB) * nA_idx);
                            slicePsi[iB] = z;
                            sliceAbs[iB] = std::abs(z);
                        }

                        std::vector<VortexCand> posCands, negCands;
                        int posCount = 0, negCount = 0, totalNonZeroFaces = 0;

                        for (size_t iF = 0; iF < nFB; ++iF)
                        {
                            const FlatFace& ff = facesB[iF];
                            double xi[3];
                            double indexTwoform = ff.curv;
                            for (int c = 0; c < 3; ++c)
                            {
                                const size_t u = ff.v[c];
                                const size_t v = ff.v[(c + 1) % 3];
                                const std::complex<double> rho = (ff.s[c] > 0) ? rhoEdge[ff.e[c]] : std::conj(rhoEdge[ff.e[c]]);
                                xi[c] = std::arg(slicePsi[v] / (rho * slicePsi[u]));
                                indexTwoform += xi[c];
                            }
                            const CheckedWinding cw = roundCheckedWinding(indexTwoform / (2.0 * M_PI));
                            if (cw.residual > st.maxWindingResidual) st.maxWindingResidual = cw.residual;
                            if (!cw.integral) st.nonIntegralWindingA++;
                            const int degree = cw.degree;
                            if (degree != 0)
                            {
                                totalNonZeroFaces++;
                                Vector3 barycoords = locateSingularity(
                                    xi[0], xi[1], xi[2], ff.curv,
                                    sliceAbs[ff.v[0]], sliceAbs[ff.v[1]], sliceAbs[ff.v[2]]);
                                const double minA = std::min({sliceAbs[ff.v[0]], sliceAbs[ff.v[1]], sliceAbs[ff.v[2]]});
                                const Vector3 p3 = haveExtB
                                    ? (barycoords.x * extPosB[ff.v[0]] + barycoords.y * extPosB[ff.v[1]] + barycoords.z * extPosB[ff.v[2]])
                                    : Vector3{0.0, 0.0, 0.0};
                                if (degree > 0)
                                {
                                    posCount += degree;
                                    posCands.push_back(VortexCand{iF, degree, SurfacePoint(ff.face, barycoords), minA, p3});
                                }
                                else
                                {
                                    negCount += -degree;
                                    negCands.push_back(VortexCand{iF, degree, SurfacePoint(ff.face, barycoords), minA, p3});
                                }
                            }
                        }

                        if (posCands.size() == 1)
                        {
                            outA[iA] = posCands[0].sp;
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
                            st.negativeOnlyA++; // not a correspondence; reported so the caller can fail the run
                        }

                        st.totalPosZerosA += posCount;
                        st.totalNegZerosA += negCount;
                        if (totalNonZeroFaces == 0) st.missingA++;
                        else if (posCount == 1 && negCount == 0 && totalNonZeroFaces == 1) st.uniquePlusOneA++;
                        else st.extraVortexSlicesA++;
                    }
                    chunkStatsA[tid] = st;
                },
                8);

            resolveMultiVortexSlices(vertsA, productMesh.vInd_A, facesB, haveExtB,
                                     outA, resolvedPosA, resolvedKindA, multiPosA, multiNegA);

            for (size_t iA = 0; iA < nA; ++iA) pos_A[vertsA[iA]] = outA[iA];
            for (const auto& cs : chunkStatsA)
            {
                localStats.totalPosZerosA += cs.totalPosZerosA;
                localStats.totalNegZerosA += cs.totalNegZerosA;
                localStats.missingA += cs.missingA;
                localStats.uniquePlusOneA += cs.uniquePlusOneA;
                localStats.extraVortexSlicesA += cs.extraVortexSlicesA;
                localStats.negativeOnlyA += cs.negativeOnlyA;
                localStats.nonIntegralWindingA += cs.nonIntegralWindingA;
                if (cs.maxWindingResidual > localStats.maxWindingResidual)
                    localStats.maxWindingResidual = cs.maxWindingResidual;
            }

            // B -> A slices (Pass 1: parallel extraction; Pass 2: neighbor-coherence tie-breaking)
            std::vector<SurfacePoint> outB(nB);
            std::vector<Vector3> resolvedPosB(nB, Vector3{0.0, 0.0, 0.0});
            std::vector<uint8_t> resolvedKindB(nB, 0);
            std::vector<std::vector<VortexCand>> multiPosB(nB), multiNegB(nB);
            const size_t nChunksB = computeParallelChunkCount(0, nB, options.numThreads, 8);
            std::vector<ExtractionStats> chunkStatsB(nChunksB);

            parallelForRange(
                0, nB, options.numThreads,
                [&](size_t tid, size_t bBegin, size_t bEnd) {
                    ExtractionStats st;
                    Vector<double> phiEdge(static_cast<Eigen::Index>(nEA));
                    std::vector<std::complex<double>> rhoEdge(nEA);
                    std::vector<double> sliceAbs(nA);

                    for (size_t iB = bBegin; iB < bEnd; ++iB)
                    {
                        phiEdge = basePlusFlatA;
                        phiEdge.noalias() += crossA * thetaB_T.col(static_cast<Eigen::Index>(iB));
                        for (size_t iE = 0; iE < nEA; ++iE)
                        {
                            const double ph = phiEdge(static_cast<Eigen::Index>(iE));
                            rhoEdge[iE] = std::complex<double>(std::cos(ph), std::sin(ph));
                        }
                        const std::complex<double>* zCol = psi.data() + static_cast<Eigen::Index>(iB) * nA_idx;
                        for (size_t iA = 0; iA < nA; ++iA)
                        {
                            sliceAbs[iA] = std::abs(zCol[iA]);
                        }

                        std::vector<VortexCand> posCands, negCands;
                        int posCount = 0, negCount = 0, totalNonZeroFaces = 0;

                        for (size_t iF = 0; iF < nFA; ++iF)
                        {
                            const FlatFace& ff = facesA[iF];
                            double xi[3];
                            double indexTwoform = ff.curv;
                            for (int c = 0; c < 3; ++c)
                            {
                                const size_t u = ff.v[c];
                                const size_t v = ff.v[(c + 1) % 3];
                                const std::complex<double> rho = (ff.s[c] > 0) ? rhoEdge[ff.e[c]] : std::conj(rhoEdge[ff.e[c]]);
                                xi[c] = std::arg(zCol[v] / (rho * zCol[u]));
                                indexTwoform += xi[c];
                            }
                            const CheckedWinding cw = roundCheckedWinding(indexTwoform / (2.0 * M_PI));
                            if (cw.residual > st.maxWindingResidual) st.maxWindingResidual = cw.residual;
                            if (!cw.integral) st.nonIntegralWindingB++;
                            const int degree = cw.degree;
                            if (degree != 0)
                            {
                                totalNonZeroFaces++;
                                Vector3 barycoords = locateSingularity(
                                    xi[0], xi[1], xi[2], ff.curv,
                                    sliceAbs[ff.v[0]], sliceAbs[ff.v[1]], sliceAbs[ff.v[2]]);
                                const double minA = std::min({sliceAbs[ff.v[0]], sliceAbs[ff.v[1]], sliceAbs[ff.v[2]]});
                                const Vector3 p3 = haveExtA
                                    ? (barycoords.x * extPosA[ff.v[0]] + barycoords.y * extPosA[ff.v[1]] + barycoords.z * extPosA[ff.v[2]])
                                    : Vector3{0.0, 0.0, 0.0};
                                if (degree > 0)
                                {
                                    posCount += degree;
                                    posCands.push_back(VortexCand{iF, degree, SurfacePoint(ff.face, barycoords), minA, p3});
                                }
                                else
                                {
                                    negCount += -degree;
                                    negCands.push_back(VortexCand{iF, degree, SurfacePoint(ff.face, barycoords), minA, p3});
                                }
                            }
                        }

                        if (posCands.size() == 1)
                        {
                            outB[iB] = posCands[0].sp;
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
                            st.negativeOnlyB++;
                        }

                        st.totalPosZerosB += posCount;
                        st.totalNegZerosB += negCount;
                        if (totalNonZeroFaces == 0) st.missingB++;
                        else if (posCount == 1 && negCount == 0 && totalNonZeroFaces == 1) st.uniquePlusOneB++;
                        else st.extraVortexSlicesB++;
                    }
                    chunkStatsB[tid] = st;
                },
                8);

            resolveMultiVortexSlices(vertsB, productMesh.vInd_B, facesA, haveExtA,
                                     outB, resolvedPosB, resolvedKindB, multiPosB, multiNegB);

            for (size_t iB = 0; iB < nB; ++iB) pos_B[vertsB[iB]] = outB[iB];
            for (const auto& cs : chunkStatsB)
            {
                localStats.totalPosZerosB += cs.totalPosZerosB;
                localStats.totalNegZerosB += cs.totalNegZerosB;
                localStats.missingB += cs.missingB;
                localStats.uniquePlusOneB += cs.uniquePlusOneB;
                localStats.extraVortexSlicesB += cs.extraVortexSlicesB;
                localStats.negativeOnlyB += cs.negativeOnlyB;
                localStats.nonIntegralWindingB += cs.nonIntegralWindingB;
                if (cs.maxWindingResidual > localStats.maxWindingResidual)
                    localStats.maxWindingResidual = cs.maxWindingResidual;
            }

            if (stats != nullptr) *stats = localStats;
            return std::make_pair(pos_A, pos_B);
        }

        // Find the positions inside of B where the points of A are mapped
        for (Vertex v_A : mesh_A.vertices())
        {
            const size_t iA = productMesh.vInd_A[v_A];
            int posCount = 0;
            int negCount = 0;
            int totalNonZeroFaces = 0;
            bool foundPos = false;

            for (Face f_B : mesh_B.faces())
            {
                geometrycentral::Vector<double> singularity_locator_aux_data(7);
                double index_twoform = 0;

                int h_count = 0;
                for (Halfedge ij : f_B.adjacentHalfedges())
                {
                    Vertex vi_B = ij.tailVertex();
                    Vertex vj_B = ij.tipVertex();

                    size_t src_AxB = productMesh.vertexIndex(v_A, vi_B);
                    size_t dst_AxB = productMesh.vertexIndex(v_A, vj_B);

                    std::complex<double> rho = (surfaceGenus == 0)
                        ? std::complex<double>(correspondenceConnection_B[ij])
                        : std::complex<double>(poincareBundle.transportB(iA, ij, productMesh.eInd_B, flatHolonomyB));
                    double xi_ij = std::arg(psi(dst_AxB) / (rho * psi(src_AxB)));
                    index_twoform += xi_ij;

                    singularity_locator_aux_data(h_count) = std::abs(psi(src_AxB));
                    singularity_locator_aux_data(h_count + 3) = xi_ij;

                    h_count++;
                }

                const double faceCurv = (surfaceGenus == 0)
                    ? correspondenceCurvature_B[f_B]
                    : poincareBundle.baseCurvatureB()(static_cast<Eigen::Index>(productMesh.fInd_B[f_B]));
                singularity_locator_aux_data(6) = faceCurv;
                index_twoform += faceCurv;
                index_twoform /= 2. * M_PI;

                const CheckedWinding cw = roundCheckedWinding(index_twoform);
                if (cw.residual > localStats.maxWindingResidual) localStats.maxWindingResidual = cw.residual;
                if (!cw.integral) localStats.nonIntegralWindingA++;
                int degree = cw.degree;
                if (degree != 0 && degree != +1 && options.verbose)
                    std::cerr << "Found a singularity on face " << v_A << " x " << f_B << " with degree = " << degree << std::endl;

                if (degree != 0)
                {
                    totalNonZeroFaces++;
                    if (degree > 0) posCount += degree;
                    else negCount += -degree;

                    if (degree > 0 || !foundPos)
                    {
                        Vector3 barycoords = locateSingularity(
                            singularity_locator_aux_data(3), singularity_locator_aux_data(4), singularity_locator_aux_data(5),
                            singularity_locator_aux_data(6), singularity_locator_aux_data(0), singularity_locator_aux_data(1), singularity_locator_aux_data(2));
                        pos_A[v_A] = SurfacePoint(f_B, barycoords);
                        if (degree > 0) foundPos = true;
                    }
                }
            }

            localStats.totalPosZerosA += posCount;
            localStats.totalNegZerosA += negCount;
            if (posCount == 0 && negCount > 0) localStats.negativeOnlyA++;
            if (totalNonZeroFaces == 0)
            {
                localStats.missingA++;
                if (options.verbose)
                    std::cerr << "Failed to find a point where the vertex " << v_A << " is mapped to inside of B" << std::endl;
            }
            else if (posCount == 1 && negCount == 0 && totalNonZeroFaces == 1)
            {
                localStats.uniquePlusOneA++;
            }
            else
            {
                localStats.extraVortexSlicesA++;
            }
        }

        // Find the positions inside of A where the points of B are mapped
        for (Vertex v_B : mesh_B.vertices())
        {
            const size_t iB = productMesh.vInd_B[v_B];
            int posCount = 0;
            int negCount = 0;
            int totalNonZeroFaces = 0;
            bool foundPos = false;

            for (Face f_A : mesh_A.faces())
            {
                geometrycentral::Vector<double> singularity_locator_aux_data(7);
                double index_twoform = 0;

                int h_count = 0;
                for (Halfedge ij : f_A.adjacentHalfedges())
                {
                    Vertex vi_A = ij.tailVertex();
                    Vertex vj_A = ij.tipVertex();

                    size_t src_AxB = productMesh.vertexIndex(vi_A, v_B);
                    size_t dst_AxB = productMesh.vertexIndex(vj_A, v_B);

                    std::complex<double> rho = (surfaceGenus == 0)
                        ? std::complex<double>(correspondenceConnection_A[ij])
                        : std::complex<double>(poincareBundle.transportA(ij, iB, productMesh.eInd_A, flatHolonomyA));
                    double xi_ij = std::arg(psi(dst_AxB) / (rho * psi(src_AxB)));
                    index_twoform += xi_ij;

                    singularity_locator_aux_data(h_count) = std::abs(psi(src_AxB));
                    singularity_locator_aux_data(h_count + 3) = xi_ij;

                    h_count++;
                }

                const double faceCurv = (surfaceGenus == 0)
                    ? correspondenceCurvature_A[f_A]
                    : poincareBundle.baseCurvatureA()(static_cast<Eigen::Index>(productMesh.fInd_A[f_A]));
                singularity_locator_aux_data(6) = faceCurv;
                index_twoform += faceCurv;
                index_twoform /= 2. * M_PI;

                const CheckedWinding cw = roundCheckedWinding(index_twoform);
                if (cw.residual > localStats.maxWindingResidual) localStats.maxWindingResidual = cw.residual;
                if (!cw.integral) localStats.nonIntegralWindingB++;
                int degree = cw.degree;
                if (degree != 0 && degree != +1 && options.verbose)
                    std::cerr << "Found a singularity on face " << f_A << " x " << v_B << " with degree = " << degree << std::endl;

                if (degree != 0)
                {
                    totalNonZeroFaces++;
                    if (degree > 0) posCount += degree;
                    else negCount += -degree;

                    if (degree > 0 || !foundPos)
                    {
                        Vector3 barycoords = locateSingularity(
                            singularity_locator_aux_data(3), singularity_locator_aux_data(4), singularity_locator_aux_data(5),
                            singularity_locator_aux_data(6), singularity_locator_aux_data(0), singularity_locator_aux_data(1), singularity_locator_aux_data(2));
                        pos_B[v_B] = SurfacePoint(f_A, barycoords);
                        if (degree > 0) foundPos = true;
                    }
                }
            }

            localStats.totalPosZerosB += posCount;
            localStats.totalNegZerosB += negCount;
            if (posCount == 0 && negCount > 0) localStats.negativeOnlyB++;
            if (totalNonZeroFaces == 0)
            {
                localStats.missingB++;
                if (options.verbose)
                    std::cerr << "Failed to find a point where the vertex " << v_B << " is mapped to inside of A" << std::endl;
            }
            else if (posCount == 1 && negCount == 0 && totalNonZeroFaces == 1)
            {
                localStats.uniquePlusOneB++;
            }
            else
            {
                localStats.extraVortexSlicesB++;
            }
        }

        if (stats != nullptr) *stats = localStats;
        return std::make_pair(pos_A, pos_B);
    }

    std::pair<EdgeData<std::vector<SurfacePoint>>, EdgeData<std::vector<SurfacePoint>>> MinimalMatchingSolver::extractEdgeCorrespondence()
    {
        auto &psi = currentSection;

        EdgeData<std::vector<SurfacePoint>> edgePath_A(mesh_A);
        EdgeData<std::vector<SurfacePoint>> edgePath_B(mesh_B);

        auto [pos_A, pos_B] = extractCorrespondence();

        auto edgeEdgeIntersection = [&](Edge e_A, Edge e_B)
        {
            SurfacePoint p{};

            Halfedge ij_A = e_A.halfedge();
            Vertex i_A = ij_A.tailVertex();
            Vertex j_A = ij_A.tipVertex();

            Halfedge xy_B = e_B.halfedge();
            Vertex x_B = xy_B.tailVertex();
            Vertex y_B = xy_B.tipVertex();

            double index_twoform = 0;

            size_t i_AxB = productMesh.vertexIndex(i_A, x_B);
            size_t j_AxB = productMesh.vertexIndex(j_A, x_B);
            size_t k_AxB = productMesh.vertexIndex(j_A, y_B);
            size_t l_AxB = productMesh.vertexIndex(i_A, y_B);

            std::complex<double> rho1, rho2, rho3, rho4;
            double quadCurv = 0.0;
            if (surfaceGenus == 0)
            {
                rho1 = correspondenceConnection_A[ij_A];
                rho2 = correspondenceConnection_B[xy_B];
                rho3 = correspondenceConnection_A[ij_A].conj();
                rho4 = correspondenceConnection_B[xy_B].conj();
            }
            else
            {
                const size_t iI = productMesh.vInd_A[i_A];
                const size_t iJ = productMesh.vInd_A[j_A];
                const size_t iX = productMesh.vInd_B[x_B];
                const size_t iY = productMesh.vInd_B[y_B];
                rho1 = poincareBundle.transportA(ij_A, iX, productMesh.eInd_A, flatHolonomyA);
                rho2 = poincareBundle.transportB(iJ, xy_B, productMesh.eInd_B, flatHolonomyB);
                rho3 = poincareBundle.transportA(ij_A, iY, productMesh.eInd_A, flatHolonomyA).conj();
                rho4 = poincareBundle.transportB(iI, xy_B, productMesh.eInd_B, flatHolonomyB).conj();
                quadCurv = poincareBundle.mixedQuadCurvature(productMesh.eInd_A[e_A], productMesh.eInd_B[e_B]);
            }

            double xi;

            // ij_A at x_B
            xi = std::arg(psi(j_AxB) / (rho1 * psi(i_AxB)));
            index_twoform += xi;

            // xy_B at j_A
            xi = std::arg(psi(k_AxB) / (rho2 * psi(j_AxB)));
            index_twoform += xi;

            // -ij_A at y_B
            xi = std::arg(psi(l_AxB) / (rho3 * psi(k_AxB)));
            index_twoform += xi;

            // -xy_B at i_A
            xi = std::arg(psi(i_AxB) / (rho4 * psi(l_AxB)));
            index_twoform += xi;

            index_twoform += quadCurv;
            index_twoform /= 2. * M_PI;

            const CheckedWinding cw = roundCheckedWinding(index_twoform);
            if (!cw.integral)
            {
                throw std::runtime_error("extractEdgeCorrespondence: non-integral or non-finite quad winding");
            }
            int degree = cw.degree;
            if (degree != 0 && options.verbose)
                std::cerr << "Found a singularity on edge-edge face " << e_A << " x " << e_B << " with degree = " << degree << std::endl;

            if (degree == 0) return SurfacePoint();

            Vector2 rij = Vector2::fromComplex(rho1);
            Vector2 rxy = Vector2::fromComplex(std::conj(rho4));

            Vector2 z0 = Vector2::fromComplex(psi(i_AxB));
            Vector2 z1 = Vector2::fromComplex(psi(j_AxB));
            // Center-transport opposite corner (j_A, y_B) splitting curvature symmetrically between the two paths
            Vector2 z2 = Vector2::fromComplex(psi(k_AxB) * std::polar(1.0, 0.5 * quadCurv) * std::conj(rho1 * rho2) * (rho1 * std::conj(rho4)));
            Vector2 z3 = Vector2::fromComplex(psi(l_AxB));

            Vector2 st = locateEdgeEdgeSingularity(rij, rxy, z0, z1, z2, z3);

            double t = st.y;
            p = SurfacePoint(e_B, t);

            return p;
        };

        for (Edge e_A : mesh_A.edges())
        {
            Vertex i_A = e_A.firstVertex();
            Vertex j_A = e_A.secondVertex();

            SurfacePoint p_i = pos_A[i_A];
            SurfacePoint p_j = pos_A[j_A];

            std::vector<SurfacePoint> path;
            path.emplace_back(p_i);

            if (p_i.face == p_j.face)
            {
                path.emplace_back(p_j);
                edgePath_A[e_A] = path;
                continue;
            }

            Face f = p_i.face;

            // Find the first intersection
            SurfacePoint p;
            Halfedge h_p;

            for (Edge e_B : f.adjacentEdges())
            {
                p = edgeEdgeIntersection(e_A,e_B);
                if ( p != SurfacePoint() )
                {
                    h_p = e_B.halfedge();
                    break;
                }
            }

            if (p == SurfacePoint())
            {
                std::cerr << "Failed to find a first intersection" << std::endl;
                continue;
            }

            path.emplace_back(p);

            // Continue looking for intersections until we reach the endpoint
            if (h_p.face() == f)
                h_p = h_p.twin();

            while (h_p.face() != p_j.face)
            {
                f = h_p.face();
                for (Edge e_B : f.adjacentEdges())
                {
                    if (e_B == h_p.edge()) continue;

                    p = edgeEdgeIntersection(e_A,e_B);
                    if ( p != SurfacePoint() )
                    {
                        if (options.verbose)
                            std::cerr << "Face " << f << std::endl;
                        h_p = e_B.halfedge();
                        break;
                    }
                }

                if (p == SurfacePoint())
                {
                    std::cerr << "Failed to find an edge-edge intersection" << std::endl;
                    break;
                }

                path.emplace_back(p);

                if (h_p.face() == f)
                    h_p = h_p.twin();
            }

            path.emplace_back(p_j);
            edgePath_A[e_A] = path;

        }

        return std::make_pair(edgePath_A, edgePath_B);
    }


    double MinimalMatchingSolver::dirichletEnergy(geometrycentral::Vector<std::complex<double>>& psi)
    {
        auto Z = psi.reshaped(productMesh.nV_A, productMesh.nV_B);

        double e = 0;

        e += 0.5 * ((Z * massMatrix_B.conjugate()).adjoint() * (connectionLaplacian_A * Z)).trace().real();
        e += 0.5 * ((Z * connectionLaplacian_B.conjugate()).adjoint() * (massMatrix_A * Z)).trace().real();

        if (e < 0) std::cerr << "SOMETHING IS CATASTROPICALLY WRONG WITH THE DIRICHLET ENERGY, SINCE IT IS NEGATIVE: " << e << std::endl;
        return e;
    }

    double MinimalMatchingSolver::dirichletEnergy(DenseMatrix<std::complex<double>>& psi)
    {
        double e = 0;

        e += 0.5 * ((psi * massMatrix_B.conjugate()).adjoint() * (connectionLaplacian_A * psi)).trace().real();
        e += 0.5 * ((psi * connectionLaplacian_B.conjugate()).adjoint() * (massMatrix_A * psi)).trace().real();

        if (e < 0) std::cerr << "SOMETHING IS CATASTROPICALLY WRONG WITH THE DIRICHLET ENERGY, SINCE IT IS NEGATIVE: " << e << std::endl;
        return e;
    }

    geometrycentral::Vector<std::complex<double>> MinimalMatchingSolver::dirichletEnergyGradient(geometrycentral::Vector<std::complex<double>>& psi)
    {
        auto Z = psi.reshaped(productMesh.nV_A, productMesh.nV_B);
        DenseMatrix<std::complex<double>> g = (connectionLaplacian_A * Z * massMatrix_B.transpose() + massMatrix_A * Z * connectionLaplacian_B.transpose());
        return g.reshaped();
    }

    DenseMatrix<std::complex<double>> MinimalMatchingSolver::dirichletEnergyGradient(DenseMatrix<std::complex<double>>& psi)
    {
        return connectionLaplacian_A * psi * massMatrix_B.transpose() + massMatrix_A * psi * connectionLaplacian_B.transpose();
    }

    double MinimalMatchingSolver::doubleWellPotential(geometrycentral::Vector<std::complex<double>>& psi)
    {
        double e = 0;

        if (options.doubleWellType == VERTEX)
        {
            for (Vertex v_A : mesh_A.vertices())
            {
                double m_A = geometry_A.vertexDualAreas[v_A];
                for (Vertex v_B : mesh_B.vertices())
                {
                    double m_B = geometry_B.vertexDualAreas[v_B];
                    double lumped_mass = m_A * m_B;

                    size_t v = productMesh.vertexIndex(v_A, v_B);
                    double modulus = std::abs(psi(v));

                    size_t v_AxB = productMesh.vertexIndex(v_A, v_B);
                    e += lumped_mass * pow(singularityPinningPotential(geometry_A.vertexIndices[v_A], geometry_B.vertexIndices[v_B]) - modulus * modulus, 2);
                }
            }
        }

        if (options.doubleWellType == EDGE)
        {
            for (Vertex v_A : mesh_A.vertices())
            {
                double m_A = geometry_A.vertexDualAreas[v_A];
                for (Edge e_B : mesh_B.edges())
                {
                    Halfedge ij_B = e_B.halfedge();
                    Halfedge ji_B = ij_B.twin();
                    double m_B = (geometry_B.faceAreas[ij_B.face()] + geometry_B.faceAreas[ji_B.face()]) / 3.;
                    double lumped_mass = m_A * m_B;

                    Vertex vi_B = ij_B.tailVertex();
                    Vertex vj_B = ij_B.tipVertex();

                    size_t vi = productMesh.vertexIndex(v_A, vi_B);
                    size_t vj = productMesh.vertexIndex(v_A, vj_B);

                    size_t ivi_A = geometry_A.vertexIndices[v_A];
                    size_t ivi_B = geometry_B.vertexIndices[vi_B];

                    size_t ivj_A = geometry_A.vertexIndices[v_A];
                    size_t ivj_B = geometry_B.vertexIndices[vj_B];

                    Vector2 psi_i = Vector2::fromComplex(psi(vi));
                    Vector2 psi_j = Vector2::fromComplex(psi(vj));

                    Vector2 psi_ij = 0.5 * psi_i + 0.5 * correspondenceConnection_B[ji_B] * psi_j;

                    double V_ij = 0.5 * (singularityPinningPotential(ivi_A,ivi_B) + singularityPinningPotential(ivj_A,ivj_B));
                    e += lumped_mass * pow(V_ij - psi_ij.norm2(), 2);
                }
            }

            for (Vertex v_B : mesh_B.vertices())
            {
                double m_B = geometry_B.vertexDualAreas[v_B];
                for (Edge e_A : mesh_A.edges())
                {
                    Halfedge ij_A = e_A.halfedge();
                    Halfedge ji_A = ij_A.twin();
                    double m_A = (geometry_A.faceAreas[ij_A.face()] + geometry_A.faceAreas[ji_A.face()]) / 3.;
                    double lumped_mass = m_A * m_B;

                    Vertex vi_A = ij_A.tailVertex();
                    Vertex vj_A = ij_A.tipVertex();

                    size_t vi = productMesh.vertexIndex(vi_A, v_B);
                    size_t vj = productMesh.vertexIndex(vj_A, v_B);

                    size_t ivi_A = geometry_A.vertexIndices[vi_A];
                    size_t ivi_B = geometry_B.vertexIndices[v_B];

                    size_t ivj_A = geometry_A.vertexIndices[vj_A];
                    size_t ivj_B = geometry_B.vertexIndices[v_B];


                    Vector2 psi_i = Vector2::fromComplex(psi(vi));
                    Vector2 psi_j = Vector2::fromComplex(psi(vj));

                    Vector2 psi_ij = 0.5 * psi_i + 0.5 * correspondenceConnection_A[ji_A] * psi_j;

                    double V_ij = 0.5 * (singularityPinningPotential(ivi_A,ivi_B) + singularityPinningPotential(ivj_A,ivj_B));
                    e += lumped_mass * pow(V_ij - psi_ij.norm2(), 2);
                }
            }
        }

        return e / 4.;
    }

    geometrycentral::Vector<std::complex<double>> MinimalMatchingSolver::doubleWellPotentialGradient(geometrycentral::Vector<std::complex<double>>& psi)
    {
        geometrycentral::Vector<std::complex<double>> gradient(psi.size());
        gradient.setZero();
        double e = 0;

        if (options.doubleWellType == VERTEX)
        {
            for (Vertex v_A : mesh_A.vertices())
            {
                double m_A = geometry_A.vertexDualAreas[v_A];
                for (Vertex v_B : mesh_B.vertices())
                {
                    double m_B = geometry_B.vertexDualAreas[v_B];
                    double lumped_mass = m_A * m_B;

                    size_t v = productMesh.vertexIndex(v_A, v_B);
                    double modulus = std::abs(psi(v));

                    double Vv = singularityPinningPotential(geometry_A.vertexIndices[v_A], geometry_B.vertexIndices[v_B]);

                    size_t v_AxB = productMesh.vertexIndex(v_A, v_B);
                    e += lumped_mass * pow(Vv - modulus * modulus, 2);

                    gradient(v) = -lumped_mass * (Vv - modulus * modulus) * psi(v);
                }
            }
        }

        if (options.doubleWellType == EDGE)
        {
            for (Vertex v_A : mesh_A.vertices())
            {
                double m_A = geometry_A.vertexDualAreas[v_A];
                for (Edge e_B : mesh_B.edges())
                {
                    Halfedge ij_B = e_B.halfedge();
                    Halfedge ji_B = ij_B.twin();
                    double m_B = (geometry_B.faceAreas[ij_B.face()] + geometry_B.faceAreas[ji_B.face()]) / 3.;
                    double lumped_mass = m_A * m_B;

                    Vertex vi_B = ij_B.tailVertex();
                    Vertex vj_B = ij_B.tipVertex();

                    size_t vi = productMesh.vertexIndex(v_A, vi_B);
                    size_t vj = productMesh.vertexIndex(v_A, vj_B);

                    size_t ivi_A = geometry_A.vertexIndices[v_A];
                    size_t ivi_B = geometry_B.vertexIndices[vi_B];

                    size_t ivj_A = geometry_A.vertexIndices[v_A];
                    size_t ivj_B = geometry_B.vertexIndices[vj_B];

                    Vector2 psi_i = Vector2::fromComplex(psi(vi));
                    Vector2 psi_j = Vector2::fromComplex(psi(vj));

                    Vector2 psi_ij = 0.5 * psi_i + 0.5 * correspondenceConnection_B[ji_B] * psi_j;
                    Vector2 psi_ji = correspondenceConnection_B[ij_B] * psi_ij;

                    double V_ij = 0.5 * (singularityPinningPotential(ivi_A,ivi_B) + singularityPinningPotential(ivj_A,ivj_B));

                    e += lumped_mass * pow(V_ij - psi_ij.norm2(), 2);

                    gradient(vi) -= lumped_mass * (V_ij - psi_ij.norm2()) * std::complex<double>(psi_ij) / 2.;
                    gradient(vj) -= lumped_mass * (V_ij - psi_ij.norm2()) * std::complex<double>(psi_ji) / 2.;
                }
            }

            for (Vertex v_B : mesh_B.vertices())
            {
                double m_B = geometry_B.vertexDualAreas[v_B];
                for (Edge e_A : mesh_A.edges())
                {
                    Halfedge ij_A = e_A.halfedge();
                    Halfedge ji_A = ij_A.twin();
                    double m_A = (geometry_A.faceAreas[ij_A.face()] + geometry_A.faceAreas[ji_A.face()]) / 3.;
                    double lumped_mass = m_A * m_B;

                    Vertex vi_A = ij_A.tailVertex();
                    Vertex vj_A = ij_A.tipVertex();

                    size_t vi = productMesh.vertexIndex(vi_A, v_B);
                    size_t vj = productMesh.vertexIndex(vj_A, v_B);

                    size_t ivi_A = geometry_A.vertexIndices[vi_A];
                    size_t ivi_B = geometry_B.vertexIndices[v_B];

                    size_t ivj_A = geometry_A.vertexIndices[vj_A];
                    size_t ivj_B = geometry_B.vertexIndices[v_B];

                    Vector2 psi_i = Vector2::fromComplex(psi(vi));
                    Vector2 psi_j = Vector2::fromComplex(psi(vj));

                    Vector2 psi_ij = 0.5 * psi_i + 0.5 * correspondenceConnection_A[ji_A] * psi_j;
                    Vector2 psi_ji = correspondenceConnection_A[ij_A] * psi_ij;

                    double V_ij = 0.5 * (singularityPinningPotential(ivi_A,ivi_B) + singularityPinningPotential(ivj_A,ivj_B));

                    e += lumped_mass * pow(V_ij - psi_ij.norm2(), 2);

                    gradient(vi) -= lumped_mass * (V_ij - psi_ij.norm2()) * std::complex<double>(psi_ij) / 2.;
                    gradient(vj) -= lumped_mass * (V_ij - psi_ij.norm2()) * std::complex<double>(psi_ji) / 2.;
                }
            }
        }

        return gradient;
    }

    double MinimalMatchingSolver::doubleWellPotential(DenseMatrix<std::complex<double>>& psi)
    {
        DenseMatrix<double> U = psi.cwiseAbs2() - singularityPinningPotential;
        double e = (U.transpose() * (massMatrixReal_A * U * massMatrixReal_B)).trace();
        return e / 4.;
    }

    DenseMatrix<std::complex<double>> MinimalMatchingSolver::doubleWellPotentialGradient(DenseMatrix<std::complex<double>>& psi)
    {
        DenseMatrix<double> U = psi.cwiseAbs2() - singularityPinningPotential;
        double e = (U.transpose() * (massMatrixReal_A * U * massMatrixReal_B)).trace();

        DenseMatrix<double> grad_R = massMatrixReal_A * U * massMatrixReal_B;
        return grad_R.cast <std::complex<double>> ().array() * psi.array();
    }


    double MinimalMatchingSolver::ginzburgLandauEnergy(double epsilon, geometrycentral::Vector<std::complex<double>>& psi)
    {
        return dirichletEnergy(psi) + epsilon * doubleWellPotential(psi);
    }

    geometrycentral::Vector<std::complex<double>> MinimalMatchingSolver::ginzburgLandauGradient(double epsilon, geometrycentral::Vector<std::complex<double>>& psi)
    {
        return dirichletEnergyGradient(psi) + epsilon * doubleWellPotentialGradient(psi);
    }

    double MinimalMatchingSolver::ginzburgLandauEnergy(double epsilon, DenseMatrix<std::complex<double>>& psi)
    {
        return dirichletEnergy(psi) + epsilon * doubleWellPotential(psi);
    }

    DenseMatrix<std::complex<double>> MinimalMatchingSolver::ginzburgLandauGradient(double epsilon, DenseMatrix<std::complex<double>>& psi)
    {
        return dirichletEnergyGradient(psi) + epsilon * doubleWellPotentialGradient(psi);
    }


    static int monitorProgress(void *instance,
                       const geometrycentral::Vector<double> &x,
                       const geometrycentral::Vector<double> &g,
                       const double fx,
                       const double step,
                       const int k,
                       const int ls)
    {
        MinimalMatchingSolver *self = (MinimalMatchingSolver *)instance;
        self->lastLbfgsIters = k;
        if (self->options.verbose)
        {
            std::cout << std::setprecision(4)
                      << "================================" << std::endl
                      << "Iteration: " << k << std::endl
                      << "EPSILON: " << self->EPSILON << std::endl
                      << "Function Value: " << fx << std::endl
                      << "Gradient Inf Norm: " << g.cwiseAbs().maxCoeff() << std::endl;
        }
        return 0;
    }

    double MinimalMatchingSolver::evaluateDirichletEnergy() const
    {
        if (surfaceGenus == 0)
        {
            DenseMatrix<std::complex<double>> Z = currentSection.reshaped(mesh_A.nVertices(), mesh_B.nVertices());
            double e = 0.0;
            e += 0.5 * ((Z * massMatrix_B.conjugate()).adjoint() * (connectionLaplacian_A * Z)).trace().real();
            e += 0.5 * ((Z * connectionLaplacian_B.conjugate()).adjoint() * (massMatrix_A * Z)).trace().real();
            return e;
        }
        DenseMatrix<std::complex<double>> Z = currentSection.reshaped(mesh_A.nVertices(), mesh_B.nVertices());
        return poincareBundle.dirichletEnergy(Z, flatHolonomyA, flatHolonomyB, options.numThreads);
    }

    double MinimalMatchingSolver::evaluateDoubleWellEnergy() const
    {
        if (surfaceGenus == 0)
        {
            DenseMatrix<std::complex<double>> Z = currentSection.reshaped(mesh_A.nVertices(), mesh_B.nVertices());
            DenseMatrix<double> U = Z.cwiseAbs2() - singularityPinningPotential;
            return 0.25 * (U.transpose() * (massMatrixReal_A * U * massMatrixReal_B)).trace();
        }

        const Eigen::Index nA = static_cast<Eigen::Index>(mesh_A.nVertices());
        const size_t nB = mesh_B.nVertices();
        const Vector<double>& mA = poincareBundle.lumpedMassA();
        const Vector<double>& mB = poincareBundle.lumpedMassB();
        const bool uniformPinning = landmarks.empty();
        const std::complex<double>* zPtr = currentSection.data();
        const double* vPtr = singularityPinningPotential.data();

        const size_t nChunks = computeParallelChunkCount(0, nB, options.numThreads, 16);
        std::vector<double> localDW(nChunks, 0.0);
        parallelForRange(
            0,
            nB,
            options.numThreads,
            [&](size_t tid, size_t bBegin, size_t bEnd) {
                double dwLocal = 0.0;
                for (size_t iB = bBegin; iB < bEnd; ++iB)
                {
                    const double massB_i = mB(static_cast<Eigen::Index>(iB));
                    const size_t base = iB * static_cast<size_t>(nA);
                    const std::complex<double>* zCol = zPtr + base;
                    const double* vCol = vPtr + base;
                    for (Eigen::Index iA = 0; iA < nA; ++iA)
                    {
                        const double u = std::norm(zCol[iA]) - (uniformPinning ? 1.0 : vCol[iA]);
                        dwLocal += (mA(iA) * massB_i) * u * u;
                    }
                }
                localDW[tid] = dwLocal;
            },
            16);

        double dwSum = 0.0;
        for (size_t tid = 0; tid < nChunks; ++tid) dwSum += localDW[tid];
        return 0.25 * dwSum;
    }

    double MinimalMatchingSolver::evaluateGinzburgLandauEnergy(double epsilon) const
    {
        return evaluateDirichletEnergy() + (epsilon * EPSILON0) * evaluateDoubleWellEnergy();
    }

    // Optimize the section (and 4g flat-connection parameters for g >= 1) using L-BFGS
    void MinimalMatchingSolver::optimize(double epsilon)
    {
        auto &psi = currentSection;
        requireSectionOrThrow("optimize");
        EPSILON = epsilon * EPSILON0;
        lastLbfgsIters = 0;
        lastCostFnCalls = 0;
        lastCostFnMs = 0.0;
        lastDirichletMs = 0.0;

        double final_energy = 0.0;
        const Eigen::Index nPsiReal = 2 * psi.size();
        const bool jointFlat = (surfaceGenus >= 1 && options.optimizeFlatHolonomy);
        const int twoG = 2 * surfaceGenus;

        /* Set the minimization parameters */
        lbfgs::lbfgs_parameter_t params;
        params.mem_size = (nPsiReal >= 2000000) ? 4 : 8;
        params.g_epsilon = 1.0e-6;
        params.past = 3;
        params.delta = 1.0e-8;
        params.max_iterations = options.maxIterations;
        params.num_threads = options.numThreads;

        int ret = 0;
        if (surfaceGenus >= 1)
        {
            const Eigen::Index nTotalReal = jointFlat ? (nPsiReal + 4 * surfaceGenus) : nPsiReal;
            LargeBuffer<double> xBuf(static_cast<size_t>(nTotalReal), false);
            std::copy(reinterpret_cast<const double*>(psi.data()),
                      reinterpret_cast<const double*>(psi.data()) + nPsiReal,
                      xBuf.data());
            if (jointFlat)
            {
                Eigen::Map<Vector<double>>(xBuf.data() + nPsiReal, twoG) = flatHolonomyScale * flatHolonomyA;
                Eigen::Map<Vector<double>>(xBuf.data() + nPsiReal + twoG, twoG) = flatHolonomyScale * flatHolonomyB;
            }
            psi.resize(0);

            auto progRaw = [](void* inst, const double*, const double* gPtr, int n,
                              const double fx, const double, const int k, const int) -> int {
                auto* self = static_cast<MinimalMatchingSolver*>(inst);
                self->lastLbfgsIters = k;
                if (self->options.verbose)
                {
                    const double gInf = Eigen::Map<const Vector<double>>(gPtr, n).cwiseAbs().maxCoeff();
                    std::cout << std::setprecision(4)
                              << "================================" << std::endl
                              << "Iteration: " << k << std::endl
                              << "EPSILON: " << self->EPSILON << std::endl
                              << "Function Value: " << fx << std::endl
                              << "Gradient Inf Norm: " << gInf << std::endl;
                }
                return 0;
            };

            START_TIMING(LBFGS)
            ret = lbfgs::lbfgs_optimize_raw(
                xBuf.data(), static_cast<int>(nTotalReal), final_energy,
                costFunctionRaw, progRaw, this, params);
            if (options.verbose)
            {
                FINISH_TIMING_PRINT(LBFGS)
                std::cout << std::setprecision(4)
                          << "================================" << std::endl
                          << "L-BFGS Optimization Returned: " << ret << std::endl
                          << "Minimized Cost: " << final_energy << std::endl;
            }

            psi.resize(nPsiReal / 2);
            std::copy(xBuf.data(), xBuf.data() + nPsiReal, reinterpret_cast<double*>(psi.data()));
            if (jointFlat)
            {
                flatHolonomyA = Eigen::Map<const Vector<double>>(xBuf.data() + nPsiReal, twoG) / flatHolonomyScale;
                flatHolonomyB = Eigen::Map<const Vector<double>>(xBuf.data() + nPsiReal + twoG, twoG) / flatHolonomyScale;
            }
            xBuf.reset();
        }
        else
        {
            geometrycentral::Vector<double> x = geometrycentral::complexToReal(psi);
            psi.resize(0);

            START_TIMING(LBFGS)
            ret = lbfgs::lbfgs_optimize(x,
                                        final_energy,
                                        costFunction,
                                        nullptr,
                                        monitorProgress,
                                        this,
                                        params);
            if (options.verbose)
            {
                FINISH_TIMING_PRINT(LBFGS)
                std::cout << std::setprecision(4)
                          << "================================" << std::endl
                          << "L-BFGS Optimization Returned: " << ret << std::endl
                          << "Minimized Cost: " << final_energy << std::endl;
            }

            psi = geometrycentral::realToComplex(x);
            x.resize(0);
        }

        lastFinalEnergy = final_energy;
        lastLbfgsRet = ret;
        workZ.resize(0, 0);
        workGradZ.resize(0, 0);
#ifdef __APPLE__
        malloc_zone_pressure_relief(nullptr, 0);
#endif
    }

    double MinimalMatchingSolver::costFunctionRaw(void* instance, const double* xData, double* gData, int /*n*/)
    {
        MinimalMatchingSolver* self = static_cast<MinimalMatchingSolver*>(instance);
        const auto tCost0 = std::chrono::high_resolution_clock::now();
        ++self->lastCostFnCalls;
        const Eigen::Index nA = static_cast<Eigen::Index>(self->mesh_A.nVertices());
        const Eigen::Index nB = static_cast<Eigen::Index>(self->mesh_B.nVertices());
        const Eigen::Index nPsiReal = 2 * nA * nB;
        const int twoG = 2 * self->surfaceGenus;
        const bool jointFlat = self->options.optimizeFlatHolonomy;
        const int nThreads = self->options.numThreads;

        const auto* zPtr = reinterpret_cast<const std::complex<double>*>(xData);
        auto* gZPtr = reinterpret_cast<std::complex<double>*>(gData);

        Vector<double> cA = jointFlat
            ? Vector<double>(Eigen::Map<const Vector<double>>(xData + nPsiReal, twoG) / self->flatHolonomyScale)
            : self->flatHolonomyA;
        Vector<double> cB = jointFlat
            ? Vector<double>(Eigen::Map<const Vector<double>>(xData + nPsiReal + twoG, twoG) / self->flatHolonomyScale)
            : self->flatHolonomyB;

        Vector<double> gradCA, gradCB;
        const auto tDir0 = std::chrono::high_resolution_clock::now();
        const double E_dir = self->poincareBundle.dirichletEnergyAndGradientRaw(
            zPtr, cA, cB, gZPtr, gradCA, gradCB, nThreads);
        const auto tDir1 = std::chrono::high_resolution_clock::now();
        self->lastDirichletMs += std::chrono::duration<double, std::milli>(tDir1 - tDir0).count();

        const Vector<double>& mA = self->poincareBundle.lumpedMassA();
        const Vector<double>& mB = self->poincareBundle.lumpedMassB();
        const double eps = self->EPSILON;
        const bool uniformPinning = self->landmarks.empty();
        const double* vPtr = self->singularityPinningPotential.data();

        const size_t nChunks = computeParallelChunkCount(0, static_cast<size_t>(nB), nThreads, 16);
        std::vector<double> localDW(nChunks, 0.0);

        parallelForRange(
            0,
            static_cast<size_t>(nB),
            nThreads,
            [&](size_t tid, size_t bBegin, size_t bEnd) {
                double dwLocal = 0.0;
                for (size_t iB = bBegin; iB < bEnd; ++iB)
                {
                    const Eigen::Index colB = static_cast<Eigen::Index>(iB);
                    const double massB_i = mB(colB);
                    const size_t base = iB * static_cast<size_t>(nA);
                    const std::complex<double>* zCol = zPtr + base;
                    std::complex<double>* gCol = gZPtr + base;
                    const double* vCol = vPtr + base;

                    for (Eigen::Index iA = 0; iA < nA; ++iA)
                    {
                        const std::complex<double> zVal = zCol[iA];
                        const double u = std::norm(zVal) - (uniformPinning ? 1.0 : vCol[iA]);
                        const double mAB = mA(iA) * massB_i;
                        dwLocal += mAB * u * u;
                        gCol[iA] += (eps * mAB * u) * zVal;
                    }
                }
                localDW[tid] = dwLocal;
            },
            16);

        double dwSum = 0.0;
        for (size_t tid = 0; tid < nChunks; ++tid) dwSum += localDW[tid];
        const double E_dw = 0.25 * dwSum;

        if (jointFlat)
        {
            Eigen::Map<Vector<double>>(gData + nPsiReal, twoG) = gradCA / self->flatHolonomyScale;
            Eigen::Map<Vector<double>>(gData + nPsiReal + twoG, twoG) = gradCB / self->flatHolonomyScale;
        }

        const auto tCost1 = std::chrono::high_resolution_clock::now();
        self->lastCostFnMs += std::chrono::duration<double, std::milli>(tCost1 - tCost0).count();
        return E_dir + eps * E_dw;
    }

    double MinimalMatchingSolver::costFunction(void* instance, const geometrycentral::Vector<double>& x, geometrycentral::Vector<double>& g)
    {
        MinimalMatchingSolver *self = (MinimalMatchingSolver*)instance;

        if (self->surfaceGenus >= 1)
        {
            if (g.size() != x.size()) g.resize(x.size());
            return costFunctionRaw(instance, x.data(), g.data(), static_cast<int>(x.size()));
        }

        if (self->options.vectorized)
        {
            geometrycentral::Vector<std::complex<double>> psi = geometrycentral::realToComplex(x);
            Vector<std::complex<double>> gM = self->ginzburgLandauGradient(self->EPSILON, psi);
            g = geometrycentral::complexToReal(gM);
            return self->ginzburgLandauEnergy(self->EPSILON, psi);
        } else
        {
            geometrycentral::Vector<std::complex<double>> psi_v = geometrycentral::realToComplex(x);
            DenseMatrix<std::complex<double>> psi = psi_v.reshaped(self->mesh_A.nVertices(), self->mesh_B.nVertices());
            Vector<std::complex<double>> gM = self->ginzburgLandauGradient(self->EPSILON, psi).reshaped();
            g = geometrycentral::complexToReal(gM);
            return self->ginzburgLandauEnergy(self->EPSILON, psi);
        }
    }


    // Optimize the section with epsilon scheduling
    void MinimalMatchingSolver::optimize(int eps_steps)
    {
        double epsilon = EPSILON0;

        for (int step = 0; step < eps_steps; ++step)
        {
            optimize(epsilon);
            epsilon *= 2;
        }
    }

    // Set Landmarks
    void MinimalMatchingSolver::setLandmarks(const std::vector<Landmark>& landmarks_)
    {
        landmarks = landmarks_;
        computeSingularityPinningPotential();
    }

    void MinimalMatchingSolver::computeSingularityPinningPotential()
    {
        auto &V = singularityPinningPotential;

        V = DenseMatrix<double>(mesh_A.nVertices(), mesh_B.nVertices());
        V.setConstant(std::numeric_limits<double>::infinity());

        if (landmarks.empty())
        {
            V.setConstant(1);
            return;
        }

        HeatMethodDistanceSolver distance_solver_A(geometry_A);
        HeatMethodDistanceSolver distance_solver_B(geometry_B);

        geometry_A.requireVertexIndices();
        geometry_B.requireVertexIndices();

        const size_t nA = mesh_A.nVertices();
        const size_t nB = mesh_B.nVertices();
        std::vector<double> distA_vec(nA);
        std::vector<double> distB_vec(nB);

        for (Landmark &l : landmarks)
        {
            VertexData<double> dist_a = distance_solver_A.computeDistance(l.pt_A);
            VertexData<double> dist_b = distance_solver_B.computeDistance(l.pt_B);

            for (Vertex v_A : mesh_A.vertices())
            {
                distA_vec[geometry_A.vertexIndices[v_A]] = dist_a[v_A];
            }
            for (Vertex v_B : mesh_B.vertices())
            {
                distB_vec[geometry_B.vertexIndices[v_B]] = dist_b[v_B];
            }

            const double coeff = options.doubleWellCoeff;
            const double wLm = std::clamp(l.weight, 0.0, 1.0);
            parallelForRange(
                0,
                nB,
                options.numThreads,
                [&](size_t /*tid*/, size_t bBegin, size_t bEnd) {
                    for (size_t iV_B = bBegin; iV_B < bEnd; ++iV_B)
                    {
                        const double db2 = distB_vec[iV_B] * distB_vec[iV_B];
                        for (size_t iV_A = 0; iV_A < nA; ++iV_A)
                        {
                            const double dist2 = coeff * (distA_vec[iV_A] * distA_vec[iV_A] + db2);
                            const double V0 = 1.0 - wLm * std::exp(-dist2);
                            double& cell = V(static_cast<Eigen::Index>(iV_A), static_cast<Eigen::Index>(iV_B));
                            cell = std::fmin(cell, V0);
                        }
                    }
                },
                16);
        }

        V /= V.maxCoeff();
    }
}
