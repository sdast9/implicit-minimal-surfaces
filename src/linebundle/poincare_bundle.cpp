#include "linebundle/poincare_bundle.h"
#include "utilities/parallel_for.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace minimalmatching
{
    using namespace geometrycentral;
    using namespace geometrycentral::surface;

    void validateTotalCurvature2Pi(const Vector<double>& F, const char* label, double tol)
    {
        const char* tag = (label != nullptr && label[0] != '\0') ? label : "?";
        if (!F.allFinite())
        {
            std::ostringstream oss;
            oss << "PoincareBundleConnection: non-finite face curvature entry on mesh " << tag;
            throw std::runtime_error(oss.str());
        }
        const double total = F.sum();
        const double err = std::abs(total - 2.0 * M_PI);
        if (!std::isfinite(total) || err > tol)
        {
            std::ostringstream oss;
            oss << "PoincareBundleConnection: total curvature on mesh " << tag
                << " deviates from 2*pi (sum=" << std::setprecision(12) << total
                << ", |sum - 2*pi|=" << err << " > tol=" << tol << ")";
            throw std::runtime_error(oss.str());
        }
        assert(std::isfinite(total) && err <= tol);
    }

    namespace
    {
        // Compute the Bergman canonical 2-form density omega_Bergman[f] > 0 (summing to 1)
        // from the Whitney 1-form L2 inner product of the 2g harmonic 1-forms {eta_k}.
        // Includes sliver/degeneracy guards so near-degenerate triangles never cause NaNs or spikes.
        Vector<double> computeBergmanForm(ManifoldSurfaceMesh& mesh,
                                          IntrinsicGeometryInterface& geom,
                                          const CohomologyBasis& cohom)
        {
            const int twoG = 2 * cohom.genus;
            const size_t nF = mesh.nFaces();
            geom.requireFaceAreas();
            geom.requireEdgeLengths();
            geom.requireEdgeIndices();
            geom.requireFaceIndices();

            // Store (wx, wy) on each face for each harmonic 1-form
            std::vector<Eigen::MatrixXd> faceForms(nF, Eigen::MatrixXd::Zero(2, twoG));
            std::vector<char> validFace(nF, 0);
            Eigen::MatrixXd H = Eigen::MatrixXd::Zero(twoG, twoG);

            for (Face f : mesh.faces())
            {
                const size_t iF = geom.faceIndices[f];
                const double A = geom.faceAreas[f];
                if (!std::isfinite(A) || A <= 1e-16) continue;

                Halfedge h0 = f.halfedge();
                Halfedge h1 = h0.next();
                Halfedge h2 = h1.next();

                const double l01 = geom.edgeLengths[h0.edge()];
                const double l12 = geom.edgeLengths[h1.edge()];
                const double l20 = geom.edgeLengths[h2.edge()];
                if (!std::isfinite(l01) || !std::isfinite(l12) || !std::isfinite(l20) || l01 <= 1e-12)
                {
                    continue;
                }

                const double y2 = 2.0 * A / l01;
                if (!std::isfinite(y2) || y2 <= 1e-12) continue;

                const double x2 = (l01 * l01 + l20 * l20 - l12 * l12) / (2.0 * l01);
                if (!std::isfinite(x2)) continue;

                const Eigen::Index e0 = static_cast<Eigen::Index>(geom.edgeIndices[h0.edge()]);
                const Eigen::Index e2 = static_cast<Eigen::Index>(geom.edgeIndices[h2.edge()]);
                const double s0 = (h0 == h0.edge().halfedge()) ? 1.0 : -1.0;
                const double s2 = (h2 == h2.edge().halfedge()) ? 1.0 : -1.0;

                Eigen::MatrixXd& W = faceForms[iF];
                bool finiteW = true;
                for (int k = 0; k < twoG; ++k)
                {
                    const double a01 = s0 * cohom.harmonicForms(e0, k);
                    const double a20 = s2 * cohom.harmonicForms(e2, k);
                    const double wx = a01 / l01;
                    const double wy = (-a20 - x2 * wx) / y2;
                    if (!std::isfinite(wx) || !std::isfinite(wy))
                    {
                        finiteW = false;
                        break;
                    }
                    W(0, k) = wx;
                    W(1, k) = wy;
                }
                if (!finiteW)
                {
                    W.setZero();
                    continue;
                }

                validFace[iF] = 1;
                H += A * (W.transpose() * W);
            }

            const Eigen::MatrixXd Hinv = H.ldlt().solve(Eigen::MatrixXd::Identity(twoG, twoG));
            Vector<double> omega = Vector<double>::Zero(static_cast<Eigen::Index>(nF));
            if (Hinv.allFinite())
            {
                for (Face f : mesh.faces())
                {
                    const size_t iF = geom.faceIndices[f];
                    if (!validFace[iF]) continue;
                    const double A = geom.faceAreas[f];
                    const Eigen::MatrixXd& W = faceForms[iF];
                    // tr(Hinv * W^T * W) = sum_r (W * Hinv * W^T)_{rr}
                    const double val = std::max(0.0, (W * Hinv * W.transpose()).trace());
                    if (std::isfinite(val))
                    {
                        omega(static_cast<Eigen::Index>(iF)) = (A * val) / static_cast<double>(twoG);
                    }
                }
            }

            const double omegaSum = omega.sum();
            if (!std::isfinite(omegaSum) || omegaSum <= 1e-15)
            {
                // Fallback to area-proportional density if all faces were degenerate
                omega = geom.faceAreas.raw();
                const double areaSum = omega.sum();
                if (std::isfinite(areaSum) && areaSum > 1e-15)
                {
                    omega /= areaSum;
                }
                else
                {
                    omega.setConstant(1.0 / static_cast<double>(std::max<size_t>(1, nF)));
                }
                return omega;
            }

            // Exact normalization to 1.0
            omega /= omegaSum;
            return omega;
        }

        // Smooth and/or clamp ARAKELOV curvature spikes while preserving exact total sum 2*pi.
        void applyArakelovCurvatureGuard(ManifoldSurfaceMesh& mesh,
                                         IntrinsicGeometryInterface& geom,
                                         Vector<double>& F,
                                         const Vector<double>& F_area,
                                         int arakelovSmoothingSteps,
                                         double maxSafeFaceCurvature,
                                         CurvatureGuardStats& stats,
                                         const char* meshLabel)
        {
            const Eigen::Index nF = F.size();
            stats = CurvatureGuardStats{};
            if (nF == 0) return;

            // Validate total curvature is within tolerance of 2*pi before removing rounding drift
            validateTotalCurvature2Pi(F, meshLabel);
            F.array() += (2.0 * M_PI - F.sum()) / static_cast<double>(nF);
            stats.rawMaxAbs = F.cwiseAbs().maxCoeff();

            const bool needExplicitSmoothing = (arakelovSmoothingSteps > 0);
            const bool needSpikeGuard = (maxSafeFaceCurvature > 0.0 && stats.rawMaxAbs > maxSafeFaceCurvature);

            if (needExplicitSmoothing || needSpikeGuard)
            {
                geom.requireFaceIndices();
                std::vector<std::pair<Eigen::Index, Eigen::Index>> dualEdges;
                dualEdges.reserve(mesh.nEdges());
                for (Edge e : mesh.edges())
                {
                    Halfedge he = e.halfedge();
                    if (!he.isInterior() || !he.twin().isInterior()) continue;
                    const Eigen::Index f0 = static_cast<Eigen::Index>(geom.faceIndices[he.face()]);
                    const Eigen::Index f1 = static_cast<Eigen::Index>(geom.faceIndices[he.twin().face()]);
                    if (f0 != f1)
                    {
                        dualEdges.emplace_back(f0, f1);
                    }
                }

                // Curvature excess e = F - F_area has exact sum 0; symmetric dual-graph diffusion
                // transfers equal-and-opposite flux across each dual edge, preserving sum(e) == 0.
                Vector<double> excess = F - F_area;
                excess.array() -= excess.sum() / static_cast<double>(nF);
                Vector<double> delta(nF);

                constexpr double kDiffLambda = 0.2; // < 1/3 => convex, monotone, strictly contractive on closed meshes
                auto diffuseOnce = [&]() {
                    delta.setZero();
                    for (const auto& de : dualEdges)
                    {
                        const double flux = kDiffLambda * (excess(de.second) - excess(de.first));
                        delta(de.first) += flux;
                        delta(de.second) -= flux;
                    }
                    excess += delta;
                };

                for (int s = 0; s < arakelovSmoothingSteps; ++s)
                {
                    diffuseOnce();
                    stats.diffusionSteps++;
                }

                if (maxSafeFaceCurvature > 0.0 && (F_area + excess).cwiseAbs().maxCoeff() > maxSafeFaceCurvature)
                {
                    stats.triggered = true;
                    constexpr int kMaxAutoDiffusionSteps = 200;
                    for (int s = 0; s < kMaxAutoDiffusionSteps; ++s)
                    {
                        if ((F_area + excess).cwiseAbs().maxCoeff() <= maxSafeFaceCurvature)
                        {
                            break;
                        }
                        diffuseOnce();
                        stats.diffusionSteps++;
                    }

                    // If broad curvature clusters still exceed maxSafeFaceCurvature, smoothly blend
                    // excess toward F_area while keeping sum(F) == 2*pi exact.
                    if ((F_area + excess).cwiseAbs().maxCoeff() > maxSafeFaceCurvature)
                    {
                        double alpha = 1.0;
                        for (Eigen::Index i = 0; i < nF; ++i)
                        {
                            const double val = F_area(i) + excess(i);
                            if (val > maxSafeFaceCurvature && excess(i) > 1e-15)
                            {
                                alpha = std::min(alpha, std::max(0.0, (maxSafeFaceCurvature - F_area(i)) / excess(i)));
                            }
                            else if (val < -maxSafeFaceCurvature && excess(i) < -1e-15)
                            {
                                alpha = std::min(alpha, std::max(0.0, (maxSafeFaceCurvature + F_area(i)) / (-excess(i))));
                            }
                        }
                        excess *= alpha;
                        stats.blendFactor = alpha;
                    }
                }

                F = F_area + excess;
                validateTotalCurvature2Pi(F, meshLabel);
                F.array() += (2.0 * M_PI - F.sum()) / static_cast<double>(nF);
            }

            stats.finalMaxAbs = F.cwiseAbs().maxCoeff();
            stats.totalSum = F.sum();

            if (stats.triggered)
            {
                std::cerr << "[PoincareBundle] ARAKELOV curvature spike on mesh " << meshLabel
                          << " (max|F|=" << std::fixed << std::setprecision(4) << stats.rawMaxAbs
                          << " > " << maxSafeFaceCurvature << " rad): applied " << stats.diffusionSteps
                          << " dual diffusion steps (blend=" << std::setprecision(3) << stats.blendFactor
                          << ") -> max|F|=" << std::setprecision(4) << stats.finalMaxAbs
                          << " rad, sum=" << std::setprecision(6) << stats.totalSum << std::endl;
            }
        }
    }

    void PoincareBundleConnection::build(ManifoldSurfaceMesh& meshA,
                                         IntrinsicGeometryInterface& geomA,
                                         const CohomologyBasis& cohomA,
                                         const PinnedCoexactSolver& coexactA,
                                         ManifoldSurfaceMesh& meshB,
                                         IntrinsicGeometryInterface& geomB,
                                         const CohomologyBasis& cohomB,
                                         const PinnedCoexactSolver& coexactB,
                                         const Eigen::MatrixXi& Phi,
                                         double minLaplacianWeight,
                                         BaseCurvatureMode curvatureMode,
                                         int arakelovSmoothingSteps,
                                         double maxSafeFaceCurvature,
                                         bool verbose)
    {
        (void)verbose;
        if (cohomA.genus != cohomB.genus)
        {
            throw std::runtime_error("PoincareBundleConnection: genus(A) != genus(B)");
        }
        if (cohomA.genus < 1)
        {
            throw std::runtime_error("PoincareBundleConnection: requires genus >= 1");
        }
        if (!CohomologyBasis::isSymplectic(Phi, cohomA.J, cohomB.J))
        {
            throw std::runtime_error("PoincareBundleConnection: Phi is not symplectic (Phi^T * J_B * Phi != J_A)");
        }

        g = cohomA.genus;
        twoG = 2 * g;
        nVA = meshA.nVertices();
        nEA = meshA.nEdges();
        nFA = meshA.nFaces();
        nVB = meshB.nVertices();
        nEB = meshB.nEdges();
        nFB = meshB.nFaces();
        activeCurvatureMode = curvatureMode;

        PhiMat = Phi;
        MMat = -Phi.transpose() * cohomB.J;

        geomA.requireFaceAreas();
        geomA.requireVertexDualAreas();
        geomA.requireEdgeCotanWeights();
        geomA.requireVertexIndices();
        geomA.requireEdgeIndices();

        geomB.requireFaceAreas();
        geomB.requireVertexDualAreas();
        geomB.requireEdgeCotanWeights();
        geomB.requireVertexIndices();
        geomB.requireEdgeIndices();

        // Area-proportional degree-1 base curvatures (each summing to exact 2*pi)
        Vector<double> F_areaA = geomA.faceAreas.raw();
        F_areaA *= (2.0 * M_PI) / F_areaA.sum();
        Vector<double> F_areaB = geomB.faceAreas.raw();
        F_areaB *= (2.0 * M_PI) / F_areaB.sum();

        // 1. Base degree-1 curvature bundles on A and B (total curvature == 2*pi)
        if (curvatureMode == BaseCurvatureMode::ARAKELOV)
        {
            geomA.requireFaceGaussianCurvatures();
            geomB.requireFaceGaussianCurvatures();
            Vector<double> bergA = computeBergmanForm(meshA, geomA, cohomA);
            Vector<double> bergB = computeBergmanForm(meshB, geomB, cohomB);
            areaCurvatureA = (2.0 * M_PI * static_cast<double>(g)) * bergA + 0.5 * geomA.faceGaussianCurvatures.raw();
            areaCurvatureB = (2.0 * M_PI * static_cast<double>(g)) * bergB + 0.5 * geomB.faceGaussianCurvatures.raw();

            applyArakelovCurvatureGuard(meshA, geomA, areaCurvatureA, F_areaA,
                                        arakelovSmoothingSteps, maxSafeFaceCurvature, curvStatsA, "A");
            applyArakelovCurvatureGuard(meshB, geomB, areaCurvatureB, F_areaB,
                                        arakelovSmoothingSteps, maxSafeFaceCurvature, curvStatsB, "B");
        }
        else
        {
            areaCurvatureA = F_areaA;
            areaCurvatureB = F_areaB;
            curvStatsA = CurvatureGuardStats{false, 0, 1.0, areaCurvatureA.cwiseAbs().maxCoeff(),
                                             areaCurvatureA.cwiseAbs().maxCoeff(), areaCurvatureA.sum()};
            curvStatsB = CurvatureGuardStats{false, 0, 1.0, areaCurvatureB.cwiseAbs().maxCoeff(),
                                             areaCurvatureB.cwiseAbs().maxCoeff(), areaCurvatureB.sum()};
        }
        Vector<double> rhsA = areaCurvatureA;
        rhsA(0) -= 2.0 * M_PI;
        phiBaseA = coexactA.solve1Form(rhsA);

        Vector<double> rhsB = areaCurvatureB;
        rhsB(0) -= 2.0 * M_PI;
        phiBaseB = coexactB.solve1Form(rhsB);

        // 2. Copy harmonic 1-forms and vertex potentials and precompute cross coefficients
        etaA = cohomA.harmonicForms;
        thetaA = cohomA.vertexPotentials;
        thetaA_T = thetaA.transpose();
        etaB = cohomB.harmonicForms;
        thetaB = cohomB.vertexPotentials;
        thetaB_T = thetaB.transpose();

        MMatDouble = MMat.cast<double>();
        const DenseMatrix<double> etaPlusN_A = cohomA.harmonicForms + cohomA.integerCocycles.cast<double>();
        const DenseMatrix<double> etaPlusN_B = cohomB.harmonicForms + cohomB.integerCocycles.cast<double>();

        // crossCoeffA(eA, k) = -pi * sum_j (eta_j(eA) + n_j(eA)) * M_{jk}
        crossCoeffA = -M_PI * (etaPlusN_A * MMatDouble);
        crossCoeffA_T = crossCoeffA.transpose();
        // crossCoeffB(eB, j) = +pi * sum_k (eta'_k(eB) + n'_k(eB)) * M_{jk} = +pi * (etaPlusN_B * M^T)
        crossCoeffB = +M_PI * (etaPlusN_B * MMatDouble.transpose());
        crossCoeffB_T = crossCoeffB.transpose();

        // 3. Cache edge topologies, DEC Laplacian weights, and lumped vertex masses
        edgesA.resize(nEA);
        for (Edge e : meshA.edges())
        {
            const size_t iE = geomA.edgeIndices[e];
            Halfedge he = e.halfedge();
            double w = geomA.edgeCotanWeights[e];
            if (!std::isfinite(w) || w < minLaplacianWeight) w = minLaplacianWeight;
            edgesA[iE] = IndexedEdge{
                geomA.vertexIndices[he.tailVertex()],
                geomA.vertexIndices[he.tipVertex()],
                w
            };
        }

        edgesB.resize(nEB);
        for (Edge e : meshB.edges())
        {
            const size_t iE = geomB.edgeIndices[e];
            Halfedge he = e.halfedge();
            double w = geomB.edgeCotanWeights[e];
            if (!std::isfinite(w) || w < minLaplacianWeight) w = minLaplacianWeight;
            edgesB[iE] = IndexedEdge{
                geomB.vertexIndices[he.tailVertex()],
                geomB.vertexIndices[he.tipVertex()],
                w
            };
        }

        massA.resize(static_cast<Eigen::Index>(nVA));
        for (Vertex v : meshA.vertices())
        {
            massA(static_cast<Eigen::Index>(geomA.vertexIndices[v])) = geomA.vertexDualAreas[v];
        }

        massB.resize(static_cast<Eigen::Index>(nVB));
        for (Vertex v : meshB.vertices())
        {
            massB(static_cast<Eigen::Index>(geomB.vertexIndices[v])) = geomB.vertexDualAreas[v];
        }

        built = true;
    }

    double PoincareBundleConnection::edgeAngleA(size_t iEdgeA, size_t iVertB, const Vector<double>& cA_val) const
    {
        const Eigen::Index eIdx = static_cast<Eigen::Index>(iEdgeA);
        const Eigen::Index wIdx = static_cast<Eigen::Index>(iVertB);
        return phiBaseA(eIdx)
             + crossCoeffA_T.col(eIdx).dot(thetaB_T.col(wIdx))
             + etaA.row(eIdx).dot(cA_val);
    }

    double PoincareBundleConnection::edgeAngleB(size_t iVertA, size_t iEdgeB, const Vector<double>& cB_val) const
    {
        const Eigen::Index vIdx = static_cast<Eigen::Index>(iVertA);
        const Eigen::Index eIdx = static_cast<Eigen::Index>(iEdgeB);
        return phiBaseB(eIdx)
             + crossCoeffB_T.col(eIdx).dot(thetaA_T.col(vIdx))
             + etaB.row(eIdx).dot(cB_val);
    }

    double PoincareBundleConnection::halfedgeAngleA(Halfedge heA,
                                                    size_t iVertB,
                                                    const EdgeData<size_t>& eIndA,
                                                    const Vector<double>& cA_val) const
    {
        const double s = (heA == heA.edge().halfedge()) ? 1.0 : -1.0;
        return s * edgeAngleA(eIndA[heA.edge()], iVertB, cA_val);
    }

    double PoincareBundleConnection::halfedgeAngleB(size_t iVertA,
                                                    Halfedge heB,
                                                    const EdgeData<size_t>& eIndB,
                                                    const Vector<double>& cB_val) const
    {
        const double s = (heB == heB.edge().halfedge()) ? 1.0 : -1.0;
        return s * edgeAngleB(iVertA, eIndB[heB.edge()], cB_val);
    }

    Vector2 PoincareBundleConnection::transportA(Halfedge heA,
                                                 size_t iVertB,
                                                 const EdgeData<size_t>& eIndA,
                                                 const Vector<double>& cA_val) const
    {
        return Vector2::fromAngle(halfedgeAngleA(heA, iVertB, eIndA, cA_val));
    }

    Vector2 PoincareBundleConnection::transportB(size_t iVertA,
                                                 Halfedge heB,
                                                 const EdgeData<size_t>& eIndB,
                                                 const Vector<double>& cB_val) const
    {
        return Vector2::fromAngle(halfedgeAngleB(iVertA, heB, eIndB, cB_val));
    }

    double PoincareBundleConnection::mixedQuadCurvature(size_t iEdgeA, size_t iEdgeB) const
    {
        const Eigen::Index eA = static_cast<Eigen::Index>(iEdgeA);
        const Eigen::Index eB = static_cast<Eigen::Index>(iEdgeB);
        return 2.0 * M_PI * (etaA.row(eA) * MMatDouble * etaB.row(eB).transpose())(0, 0);
    }

    double PoincareBundleConnection::dirichletEnergyAndGradient(
        const DenseMatrix<std::complex<double>>& Z,
        const Vector<double>& cA_val,
        const Vector<double>& cB_val,
        DenseMatrix<std::complex<double>>& gradZ,
        Vector<double>& gradCA,
        Vector<double>& gradCB,
        int numThreads) const
    {
        const Eigen::Index nVA_idx = static_cast<Eigen::Index>(nVA);
        const Eigen::Index nVB_idx = static_cast<Eigen::Index>(nVB);
        if (gradZ.rows() != nVA_idx || gradZ.cols() != nVB_idx)
        {
            gradZ.resize(nVA_idx, nVB_idx);
        }
        return dirichletEnergyAndGradientRaw(Z.data(), cA_val, cB_val, gradZ.data(), gradCA, gradCB, numThreads);
    }

    double PoincareBundleConnection::dirichletEnergyAndGradientRaw(
        const std::complex<double>* zData,
        const Vector<double>& cA_val,
        const Vector<double>& cB_val,
        std::complex<double>* gradZData,
        Vector<double>& gradCA,
        Vector<double>& gradCB,
        int numThreads) const
    {
        const Eigen::Index nVA_idx = static_cast<Eigen::Index>(nVA);
        const Eigen::Index nEA_idx = static_cast<Eigen::Index>(nEA);
        const Eigen::Index nEB_idx = static_cast<Eigen::Index>(nEB);

        gradCA.setZero(twoG);
        gradCB.setZero(twoG);

        // Precompute flat-shifted base 1-forms (O(g |E|))
        const Vector<double> basePlusFlatA = phiBaseA + etaA * cA_val;
        const Vector<double> basePlusFlatB = phiBaseB + etaB * cB_val;

        double energy = 0.0;
        constexpr Eigen::Index kColBlockB = 16;
        constexpr Eigen::Index kRowBlockA = 256;
        constexpr Eigen::Index kEdgeBlockB = 16;

        // 1. Slicewise A-edges pass: parallel across disjoint columns iB (zero contention on gradZ)
        // Uses blocked Eigen GEMM crossCoeffA * thetaB_T.middleCols(...) for high-genus efficiency.
        {
            const size_t nChunks = computeParallelChunkCount(0, nVB, numThreads, 8);
            std::vector<double> localEnergy(nChunks, 0.0);
            std::vector<Vector<double>> localDEdPhiA(nChunks);

            parallelForRange(
                0,
                nVB,
                numThreads,
                [&](size_t tid, size_t bBegin, size_t bEnd) {
                    // First-touch zeroing of this thread's disjoint columns in gradZ
                    std::fill(gradZData + static_cast<Eigen::Index>(bBegin) * nVA_idx,
                              gradZData + static_cast<Eigen::Index>(bEnd) * nVA_idx,
                              std::complex<double>(0.0, 0.0));

                    double eLocal = 0.0;
                    Vector<double> dEdPhiLocal = Vector<double>::Zero(nEA_idx);
                    DenseMatrix<double> phiBlock(nEA_idx, kColBlockB);

                    for (size_t iB0 = bBegin; iB0 < bEnd; iB0 += static_cast<size_t>(kColBlockB))
                    {
                        const Eigen::Index colB0 = static_cast<Eigen::Index>(iB0);
                        const Eigen::Index blk = std::min(kColBlockB, static_cast<Eigen::Index>(bEnd - iB0));

                        phiBlock.leftCols(blk).noalias() = crossCoeffA * thetaB_T.middleCols(colB0, blk);
                        phiBlock.leftCols(blk).colwise() += basePlusFlatA;

                        for (Eigen::Index c = 0; c < blk; ++c)
                        {
                            const Eigen::Index colB = colB0 + c;
                            const double mB = massB(colB);
                            const std::complex<double>* zCol = zData + colB * nVA_idx;
                            std::complex<double>* gCol = gradZData + colB * nVA_idx;
                            const double* phiCol = phiBlock.col(c).data();

                            for (size_t iE = 0; iE < nEA; ++iE)
                            {
                                const Eigen::Index eIdx = static_cast<Eigen::Index>(iE);
                                const double phi = phiCol[eIdx];
                                const std::complex<double> r(std::cos(phi), std::sin(phi));

                                const IndexedEdge& edge = edgesA[iE];
                                const std::complex<double> zi = zCol[edge.iTail];
                                const std::complex<double> zj = zCol[edge.iTip];
                                const std::complex<double> t = r * zi;
                                const std::complex<double> diff = zj - t;

                                const double W = mB * edge.weight;
                                eLocal += 0.5 * W * std::norm(diff);

                                gCol[edge.iTip] += W * diff;
                                gCol[edge.iTail] -= W * std::conj(r) * diff;

                                dEdPhiLocal(eIdx) += W * (zj.real() * t.imag() - zj.imag() * t.real());
                            }
                        }
                    }

                    localEnergy[tid] = eLocal;
                    localDEdPhiA[tid] = std::move(dEdPhiLocal);
                },
                8);

            Vector<double> dEdPhiA = Vector<double>::Zero(nEA_idx);
            for (size_t tid = 0; tid < nChunks; ++tid)
            {
                energy += localEnergy[tid];
                if (localDEdPhiA[tid].size() == nEA_idx)
                {
                    dEdPhiA += localDEdPhiA[tid];
                }
            }
            gradCA = etaA.transpose() * dEdPhiA;
        }

        // 2. Slicewise B-edges pass: parallel across disjoint cache-aligned row blocks [aBegin, aEnd)
        // Uses cache-tiled blocked Eigen GEMM thetaA_blk * crossCoeffB_T_blk.
        {
            const size_t nChunks = computeParallelChunkCount(0, nVA, numThreads, 8);
            std::vector<double> localEnergy(nChunks, 0.0);
            std::vector<Vector<double>> localDEdPhiB(nChunks);

            parallelForRange(
                0,
                nVA,
                numThreads,
                [&](size_t tid, size_t aBegin, size_t aEnd) {
                    double eLocal = 0.0;
                    Vector<double> dEdPhiLocal = Vector<double>::Zero(nEB_idx);
                    DenseMatrix<double> phiBlock(kRowBlockA, kEdgeBlockB);

                    for (size_t aSub0 = aBegin; aSub0 < aEnd; aSub0 += static_cast<size_t>(kRowBlockA))
                    {
                        const Eigen::Index rStart = static_cast<Eigen::Index>(aSub0);
                        const Eigen::Index rLen = std::min(kRowBlockA, static_cast<Eigen::Index>(aEnd - aSub0));
                        const auto thetaASub = thetaA.middleRows(rStart, rLen);

                        for (size_t iE0 = 0; iE0 < nEB; iE0 += static_cast<size_t>(kEdgeBlockB))
                        {
                            const Eigen::Index eStart = static_cast<Eigen::Index>(iE0);
                            const Eigen::Index eBlk = std::min(kEdgeBlockB, static_cast<Eigen::Index>(nEB - iE0));

                            phiBlock.topLeftCorner(rLen, eBlk).noalias() =
                                thetaASub * crossCoeffB_T.middleCols(eStart, eBlk);
                            phiBlock.topLeftCorner(rLen, eBlk).rowwise() +=
                                basePlusFlatB.segment(eStart, eBlk).transpose();

                            for (Eigen::Index c = 0; c < eBlk; ++c)
                            {
                                const Eigen::Index eIdx = eStart + c;
                                const IndexedEdge& edge = edgesB[static_cast<size_t>(eIdx)];
                                const double wB = edge.weight;
                                const double* phiCol = phiBlock.col(c).data();

                                const std::complex<double>* zColX = zData + static_cast<Eigen::Index>(edge.iTail) * nVA_idx;
                                const std::complex<double>* zColY = zData + static_cast<Eigen::Index>(edge.iTip) * nVA_idx;
                                std::complex<double>* gColX = gradZData + static_cast<Eigen::Index>(edge.iTail) * nVA_idx;
                                std::complex<double>* gColY = gradZData + static_cast<Eigen::Index>(edge.iTip) * nVA_idx;

                                double edgeGradAcc = 0.0;
                                for (Eigen::Index idx = 0; idx < rLen; ++idx)
                                {
                                    const Eigen::Index rowA = rStart + idx;
                                    const double phi = phiCol[idx];
                                    const std::complex<double> r(std::cos(phi), std::sin(phi));

                                    const std::complex<double> zx = zColX[rowA];
                                    const std::complex<double> zy = zColY[rowA];
                                    const std::complex<double> t = r * zx;
                                    const std::complex<double> diff = zy - t;

                                    const double W = massA(rowA) * wB;
                                    eLocal += 0.5 * W * std::norm(diff);

                                    gColY[rowA] += W * diff;
                                    gColX[rowA] -= W * std::conj(r) * diff;

                                    edgeGradAcc += W * (zy.real() * t.imag() - zy.imag() * t.real());
                                }
                                dEdPhiLocal(eIdx) += edgeGradAcc;
                            }
                        }
                    }

                    localEnergy[tid] = eLocal;
                    localDEdPhiB[tid] = std::move(dEdPhiLocal);
                },
                8,
                8);

            Vector<double> dEdPhiB = Vector<double>::Zero(nEB_idx);
            for (size_t tid = 0; tid < nChunks; ++tid)
            {
                energy += localEnergy[tid];
                if (localDEdPhiB[tid].size() == nEB_idx)
                {
                    dEdPhiB += localDEdPhiB[tid];
                }
            }
            gradCB = etaB.transpose() * dEdPhiB;
        }

        return energy;
    }

    double PoincareBundleConnection::dirichletEnergy(
        const DenseMatrix<std::complex<double>>& Z,
        const Vector<double>& cA_val,
        const Vector<double>& cB_val,
        int numThreads) const
    {
        const Eigen::Index nVA_idx = static_cast<Eigen::Index>(nVA);
        const Eigen::Index nEA_idx = static_cast<Eigen::Index>(nEA);
        const Vector<double> basePlusFlatA = phiBaseA + etaA * cA_val;
        const Vector<double> basePlusFlatB = phiBaseB + etaB * cB_val;

        double energy = 0.0;
        constexpr Eigen::Index kColBlockB = 16;
        constexpr Eigen::Index kRowBlockA = 256;
        constexpr Eigen::Index kEdgeBlockB = 16;

        // 1. Slicewise A-edges pass (blocked Eigen GEMM)
        {
            const size_t nChunks = computeParallelChunkCount(0, nVB, numThreads, 8);
            std::vector<double> localEnergy(nChunks, 0.0);

            parallelForRange(
                0,
                nVB,
                numThreads,
                [&](size_t tid, size_t bBegin, size_t bEnd) {
                    double eLocal = 0.0;
                    DenseMatrix<double> phiBlock(nEA_idx, kColBlockB);

                    for (size_t iB0 = bBegin; iB0 < bEnd; iB0 += static_cast<size_t>(kColBlockB))
                    {
                        const Eigen::Index colB0 = static_cast<Eigen::Index>(iB0);
                        const Eigen::Index blk = std::min(kColBlockB, static_cast<Eigen::Index>(bEnd - iB0));

                        phiBlock.leftCols(blk).noalias() = crossCoeffA * thetaB_T.middleCols(colB0, blk);
                        phiBlock.leftCols(blk).colwise() += basePlusFlatA;

                        for (Eigen::Index c = 0; c < blk; ++c)
                        {
                            const Eigen::Index colB = colB0 + c;
                            const double mB = massB(colB);
                            const std::complex<double>* zCol = Z.data() + colB * nVA_idx;
                            const double* phiCol = phiBlock.col(c).data();

                            for (size_t iE = 0; iE < nEA; ++iE)
                            {
                                const double phi = phiCol[iE];
                                const std::complex<double> r(std::cos(phi), std::sin(phi));
                                const IndexedEdge& edge = edgesA[iE];
                                const std::complex<double> diff = zCol[edge.iTip] - r * zCol[edge.iTail];
                                eLocal += 0.5 * mB * edge.weight * std::norm(diff);
                            }
                        }
                    }
                    localEnergy[tid] = eLocal;
                },
                8);

            for (size_t tid = 0; tid < nChunks; ++tid)
            {
                energy += localEnergy[tid];
            }
        }

        // 2. Slicewise B-edges pass (cache-tiled blocked Eigen GEMM)
        {
            const size_t nChunks = computeParallelChunkCount(0, nVA, numThreads, 8);
            std::vector<double> localEnergy(nChunks, 0.0);

            parallelForRange(
                0,
                nVA,
                numThreads,
                [&](size_t tid, size_t aBegin, size_t aEnd) {
                    double eLocal = 0.0;
                    DenseMatrix<double> phiBlock(kRowBlockA, kEdgeBlockB);

                    for (size_t aSub0 = aBegin; aSub0 < aEnd; aSub0 += static_cast<size_t>(kRowBlockA))
                    {
                        const Eigen::Index rStart = static_cast<Eigen::Index>(aSub0);
                        const Eigen::Index rLen = std::min(kRowBlockA, static_cast<Eigen::Index>(aEnd - aSub0));
                        const auto thetaASub = thetaA.middleRows(rStart, rLen);

                        for (size_t iE0 = 0; iE0 < nEB; iE0 += static_cast<size_t>(kEdgeBlockB))
                        {
                            const Eigen::Index eStart = static_cast<Eigen::Index>(iE0);
                            const Eigen::Index eBlk = std::min(kEdgeBlockB, static_cast<Eigen::Index>(nEB - iE0));

                            phiBlock.topLeftCorner(rLen, eBlk).noalias() =
                                thetaASub * crossCoeffB_T.middleCols(eStart, eBlk);
                            phiBlock.topLeftCorner(rLen, eBlk).rowwise() +=
                                basePlusFlatB.segment(eStart, eBlk).transpose();

                            for (Eigen::Index c = 0; c < eBlk; ++c)
                            {
                                const Eigen::Index eIdx = eStart + c;
                                const IndexedEdge& edge = edgesB[static_cast<size_t>(eIdx)];
                                const double wB = edge.weight;
                                const double* phiCol = phiBlock.col(c).data();

                                const std::complex<double>* zColX = Z.data() + static_cast<Eigen::Index>(edge.iTail) * nVA_idx;
                                const std::complex<double>* zColY = Z.data() + static_cast<Eigen::Index>(edge.iTip) * nVA_idx;
                                for (Eigen::Index idx = 0; idx < rLen; ++idx)
                                {
                                    const Eigen::Index rowA = rStart + idx;
                                    const double phi = phiCol[idx];
                                    const std::complex<double> r(std::cos(phi), std::sin(phi));
                                    const std::complex<double> diff = zColY[rowA] - r * zColX[rowA];
                                    eLocal += 0.5 * massA(rowA) * wB * std::norm(diff);
                                }
                            }
                        }
                    }
                    localEnergy[tid] = eLocal;
                },
                8,
                8);

            for (size_t tid = 0; tid < nChunks; ++tid)
            {
                energy += localEnergy[tid];
            }
        }

        return energy;
    }

    double PoincareBundleConnection::dirichletEnergyGaugeTransformed(
        const DenseMatrix<std::complex<double>>& Z,
        const Vector<double>& cA_val,
        const Vector<double>& cB_val,
        const DenseMatrix<double>& chi) const
    {
        Vector<double> basePlusFlatA = phiBaseA + etaA * cA_val;
        Vector<double> basePlusFlatB = phiBaseB + etaB * cB_val;
        double energy = 0.0;

        // Transformed section Z'(v, w) = exp(i * chi(v, w)) * Z(v, w)
        // Transformed connections:
        //   Phi'_A(v1->v2, w) = Phi_A + chi(v2, w) - chi(v1, w)
        //   Phi'_B(v, w1->w2) = Phi_B + chi(v, w2) - chi(v, w1)
        for (size_t iB = 0; iB < nVB; ++iB)
        {
            const Eigen::Index colB = static_cast<Eigen::Index>(iB);
            const double mB = massB(colB);
            for (size_t iE = 0; iE < nEA; ++iE)
            {
                const Eigen::Index eIdx = static_cast<Eigen::Index>(iE);
                const IndexedEdge& edge = edgesA[iE];
                const Eigen::Index i1 = static_cast<Eigen::Index>(edge.iTail);
                const Eigen::Index i2 = static_cast<Eigen::Index>(edge.iTip);

                double phi = basePlusFlatA(eIdx);
                for (int k = 0; k < twoG; ++k) phi += crossCoeffA(eIdx, k) * thetaB(colB, k);
                phi += chi(i2, colB) - chi(i1, colB);

                const std::complex<double> r(std::cos(phi), std::sin(phi));
                const std::complex<double> z1 = std::polar(1.0, chi(i1, colB)) * Z(i1, colB);
                const std::complex<double> z2 = std::polar(1.0, chi(i2, colB)) * Z(i2, colB);
                energy += 0.5 * mB * edge.weight * std::norm(z2 - r * z1);
            }
        }

        for (size_t iE = 0; iE < nEB; ++iE)
        {
            const Eigen::Index eIdx = static_cast<Eigen::Index>(iE);
            const IndexedEdge& edge = edgesB[iE];
            const Eigen::Index j1 = static_cast<Eigen::Index>(edge.iTail);
            const Eigen::Index j2 = static_cast<Eigen::Index>(edge.iTip);
            const double wB = edge.weight;
            const double basePhi = basePlusFlatB(eIdx);

            for (size_t iA = 0; iA < nVA; ++iA)
            {
                const Eigen::Index rowA = static_cast<Eigen::Index>(iA);
                double phi = basePhi;
                for (int j = 0; j < twoG; ++j) phi += thetaA(rowA, j) * crossCoeffB(eIdx, j);
                phi += chi(rowA, j2) - chi(rowA, j1);

                const std::complex<double> r(std::cos(phi), std::sin(phi));
                const std::complex<double> z1 = std::polar(1.0, chi(rowA, j1)) * Z(rowA, j1);
                const std::complex<double> z2 = std::polar(1.0, chi(rowA, j2)) * Z(rowA, j2);
                energy += 0.5 * massA(rowA) * wB * std::norm(z2 - r * z1);
            }
        }

        return energy;
    }

    SparseMatrix<std::complex<double>> PoincareBundleConnection::buildSliceLaplacianA(
        size_t iVertB, const Vector<double>& cA_val) const
    {
        std::vector<Eigen::Triplet<std::complex<double>>> triplets;
        triplets.reserve(4 * nEA);
        for (size_t iE = 0; iE < nEA; ++iE)
        {
            const IndexedEdge& edge = edgesA[iE];
            const double phi = edgeAngleA(iE, iVertB, cA_val);
            const std::complex<double> r(std::cos(phi), std::sin(phi));
            const double w = edge.weight;
            triplets.emplace_back(edge.iTail, edge.iTail, std::complex<double>(w, 0.0));
            triplets.emplace_back(edge.iTip, edge.iTip, std::complex<double>(w, 0.0));
            triplets.emplace_back(edge.iTail, edge.iTip, -w * std::conj(r));
            triplets.emplace_back(edge.iTip, edge.iTail, -w * r);
        }
        SparseMatrix<std::complex<double>> L(static_cast<Eigen::Index>(nVA), static_cast<Eigen::Index>(nVA));
        L.setFromTriplets(triplets.begin(), triplets.end());
        return L;
    }

    SparseMatrix<std::complex<double>> PoincareBundleConnection::buildSliceLaplacianB(
        size_t iVertA, const Vector<double>& cB_val) const
    {
        std::vector<Eigen::Triplet<std::complex<double>>> triplets;
        triplets.reserve(4 * nEB);
        for (size_t iE = 0; iE < nEB; ++iE)
        {
            const IndexedEdge& edge = edgesB[iE];
            const double phi = edgeAngleB(iVertA, iE, cB_val);
            const std::complex<double> r(std::cos(phi), std::sin(phi));
            const double w = edge.weight;
            triplets.emplace_back(edge.iTail, edge.iTail, std::complex<double>(w, 0.0));
            triplets.emplace_back(edge.iTip, edge.iTip, std::complex<double>(w, 0.0));
            triplets.emplace_back(edge.iTail, edge.iTip, -w * std::conj(r));
            triplets.emplace_back(edge.iTip, edge.iTail, -w * r);
        }
        SparseMatrix<std::complex<double>> L(static_cast<Eigen::Index>(nVB), static_cast<Eigen::Index>(nVB));
        L.setFromTriplets(triplets.begin(), triplets.end());
        return L;
    }
} // namespace minimalmatching
