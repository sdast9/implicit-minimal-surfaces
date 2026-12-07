#include "matching/spectral_initializer.h"

#include "utilities/parallel_for.h"

#include "geometrycentral/surface/heat_method_distance.h"

#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace minimalmatching
{
    using namespace geometrycentral;
    using namespace geometrycentral::surface;

    namespace
    {
        // M-orthonormalize columns of W against constant mode e0 = 1 and all columns of Qprev,
        // then M-orthonormalize W internally using two-pass Classical/Modified Gram-Schmidt.
        int orthonormalizeBlockM(Eigen::MatrixXd& W,
                                 const Eigen::MatrixXd& Qprev,
                                 Eigen::Index prevCols,
                                 const Eigen::VectorXd& massDiag,
                                 std::mt19937& rng)
        {
            const Eigen::Index n = W.rows();
            const Eigen::Index p = W.cols();
            std::normal_distribution<double> ndist(0.0, 1.0);

            // Project out constant mode and Qprev (two passes for machine-precision M-orthogonality)
            auto projectAgainstExisting = [&](Eigen::MatrixXd& X) {
                for (int pass = 0; pass < 2; ++pass)
                {
                    Eigen::RowVectorXd c0 = massDiag.transpose() * X;
                    X.rowwise() -= c0;
                    if (prevCols > 0)
                    {
                        Eigen::MatrixXd MX = massDiag.asDiagonal() * X;
                        Eigen::MatrixXd coeff = Qprev.leftCols(prevCols).transpose() * MX;
                        X.noalias() -= Qprev.leftCols(prevCols) * coeff;
                    }
                }
            };

            projectAgainstExisting(W);

            // Column-by-column M-Gram-Schmidt within W
            int validCols = 0;
            for (Eigen::Index j = 0; j < p; ++j)
            {
                Eigen::VectorXd v = W.col(j);
                bool accepted = false;
                for (int attempt = 0; attempt < 3; ++attempt)
                {
                    if (attempt > 0)
                    {
                        for (Eigen::Index i = 0; i < n; ++i) v(i) = ndist(rng);
                    }
                    for (int pass = 0; pass < 2; ++pass)
                    {
                        v.array() -= massDiag.dot(v);
                        if (prevCols > 0)
                        {
                            Eigen::VectorXd mv = massDiag.cwiseProduct(v);
                            v.noalias() -= Qprev.leftCols(prevCols) * (Qprev.leftCols(prevCols).transpose() * mv);
                        }
                        for (int c = 0; c < validCols; ++c)
                        {
                            const double dotM = W.col(c).dot(massDiag.cwiseProduct(v));
                            v.noalias() -= dotM * W.col(c);
                        }
                    }
                    const double nrmSq = v.dot(massDiag.cwiseProduct(v));
                    if (std::isfinite(nrmSq) && nrmSq > 1e-22)
                    {
                        W.col(validCols) = v / std::sqrt(nrmSq);
                        ++validCols;
                        accepted = true;
                        break;
                    }
                }
                if (!accepted) break;
            }
            return validCols;
        }

        // Compute intrinsic orientation-sensitive 2-form descriptor Omega(f, g) = (df ^ dg) / dA
        // averaged from faces to vertices and softly bounded via tanh(val / rms) (odd function).
        Eigen::VectorXd computeIntrinsicOrientationDescriptor(
            ManifoldSurfaceMesh& mesh,
            IntrinsicGeometryInterface& geom,
            const Eigen::VectorXd& f,
            const Eigen::VectorXd& g,
            double surfaceArea)
        {
            geom.requireVertexIndices();
            geom.requireFaceAreas();
            const Eigen::Index nV = static_cast<Eigen::Index>(mesh.nVertices());
            Eigen::VectorXd acc = Eigen::VectorXd::Zero(nV);
            Eigen::VectorXd wSum = Eigen::VectorXd::Zero(nV);

            const double invArea = 1.0 / std::max(surfaceArea, 1e-15);

            for (Face face : mesh.faces())
            {
                const double aNorm = geom.faceAreas[face] * invArea;
                if (!std::isfinite(aNorm) || aNorm <= 1e-16) continue;

                Halfedge h0 = face.halfedge();
                const Eigen::Index i0 = static_cast<Eigen::Index>(geom.vertexIndices[h0.tailVertex()]);
                const Eigen::Index i1 = static_cast<Eigen::Index>(geom.vertexIndices[h0.next().tailVertex()]);
                const Eigen::Index i2 = static_cast<Eigen::Index>(geom.vertexIndices[h0.next().next().tailVertex()]);

                const double df1 = f(i1) - f(i0);
                const double df2 = f(i2) - f(i0);
                const double dg1 = g(i1) - g(i0);
                const double dg2 = g(i2) - g(i0);

                // (df ^ dg) integrated over triangle is 0.5 * (df1*dg2 - df2*dg1);
                // dividing by face area gives signed wedge density, then area-weight to vertices cancels aNorm!
                const double wedgeIntegral = 0.5 * (df1 * dg2 - df2 * dg1);
                acc(i0) += wedgeIntegral;
                acc(i1) += wedgeIntegral;
                acc(i2) += wedgeIntegral;
                wSum(i0) += aNorm;
                wSum(i1) += aNorm;
                wSum(i2) += aNorm;
            }

            Eigen::VectorXd out(nV);
            for (Eigen::Index i = 0; i < nV; ++i)
            {
                out(i) = (wSum(i) > 1e-16) ? (acc(i) / wSum(i)) : 0.0;
            }
            const double rms = std::sqrt(out.squaredNorm() / static_cast<double>(std::max<Eigen::Index>(1, nV)));
            if (rms > 1e-14)
            {
                out = (out / rms).array().tanh();
            }
            else
            {
                out.setZero();
            }
            return out;
        }

        // Exact blocked GEMM nearest-neighbor search in R^d:
        // For each row q of Q (nQ x d), find argmin_r ||Q(q, :) - R(r, :)||_2^2 over R (nR x d).
        std::vector<size_t> nearestNeighborBlockedGEMM(const Eigen::MatrixXd& Q,
                                                       const Eigen::MatrixXd& R,
                                                       int numThreads)
        {
            const Eigen::Index nQ = Q.rows();
            const Eigen::Index nR = R.rows();
            std::vector<size_t> nn(static_cast<size_t>(nQ), 0);

            const Eigen::VectorXd halfRNormSq = 0.5 * R.rowwise().squaredNorm();
            const Eigen::MatrixXd R_T = R.transpose(); // (d x nR)

            constexpr size_t kQBlock = 128;
            parallelForRange(
                0,
                static_cast<size_t>(nQ),
                numThreads,
                [&](size_t /*tid*/, size_t qBegin, size_t qEnd) {
                    Eigen::MatrixXd scores;
                    for (size_t q0 = qBegin; q0 < qEnd; q0 += kQBlock)
                    {
                        const Eigen::Index qStart = static_cast<Eigen::Index>(q0);
                        const Eigen::Index qLen = static_cast<Eigen::Index>(std::min(kQBlock, qEnd - q0));
                        scores.resize(qLen, nR);
                        // Maximize Q_blk * R^T - 0.5 * ||R||^2 (equivalent to minimizing ||Q - R||^2)
                        scores.noalias() = Q.middleRows(qStart, qLen) * R_T;
                        scores.rowwise() -= halfRNormSq.transpose();

                        for (Eigen::Index i = 0; i < qLen; ++i)
                        {
                            Eigen::Index bestCol = 0;
                            scores.row(i).maxCoeff(&bestCol);
                            nn[q0 + static_cast<size_t>(i)] = static_cast<size_t>(bestCol);
                        }
                    }
                },
                32);

            return nn;
        }

        // Matrix-free Conjugate Gradient solver for initial k0 x k0 functional map C:
        //   min_C 0.5 ||C A - B||_F^2 + 0.5 * aLap ||C L_A - L_B C||_F^2
        //       + 0.5 * aComm * sum_r ||C D_A^(r) - D_B^(r) C||_F^2 + 0.5 * reg ||C||_F^2
        Eigen::MatrixXd solveInitialFunctionalMapCG(
            const Eigen::MatrixXd& A_desc,
            const Eigen::MatrixXd& B_desc,
            const Eigen::VectorXd& evalsA,
            const Eigen::VectorXd& evalsB,
            const std::vector<Eigen::MatrixXd>& commOpsA,
            const std::vector<Eigen::MatrixXd>& commOpsB,
            double alphaLap,
            double alphaComm)
        {
            const Eigen::Index k = A_desc.rows();
            const Eigen::MatrixXd AAT = A_desc * A_desc.transpose();
            const Eigen::MatrixXd BAT = B_desc * A_desc.transpose(); // RHS

            const double lScale = std::max(1.0, 0.5 * (evalsA(k - 1) + evalsB(k - 1)));
            const Eigen::VectorXd lA = evalsA / lScale;
            const Eigen::VectorXd lB = evalsB / lScale;

            const double reg = 1e-6;
            const size_t nComm = std::min(commOpsA.size(), commOpsB.size());

            auto applyH = [&](const Eigen::MatrixXd& X) -> Eigen::MatrixXd {
                Eigen::MatrixXd Y = X * AAT + reg * X;

                if (alphaLap > 0.0)
                {
                    // E_lap = 0.5 * aLap * sum_{i,j} (lA(j) - lB(i))^2 X(i,j)^2
                    for (Eigen::Index j = 0; j < k; ++j)
                    {
                        for (Eigen::Index i = 0; i < k; ++i)
                        {
                            const double d = lA(j) - lB(i);
                            Y(i, j) += alphaLap * (d * d) * X(i, j);
                        }
                    }
                }

                if (alphaComm > 0.0 && nComm > 0)
                {
                    const double w = alphaComm / static_cast<double>(nComm);
                    for (size_t r = 0; r < nComm; ++r)
                    {
                        const Eigen::MatrixXd diff = X * commOpsA[r] - commOpsB[r] * X;
                        Y.noalias() += w * (diff * commOpsA[r] - commOpsB[r] * diff);
                    }
                }
                return Y;
            };

            // Initialize C with closed-form diagonal-Laplacian solution (fast exact warm start!)
            Eigen::MatrixXd C = Eigen::MatrixXd::Zero(k, k);
            for (Eigen::Index i = 0; i < k; ++i)
            {
                Eigen::MatrixXd Hi = AAT;
                for (Eigen::Index j = 0; j < k; ++j)
                {
                    const double d = lA(j) - lB(i);
                    Hi(j, j) += alphaLap * d * d + reg;
                }
                C.row(i) = Hi.ldlt().solve(BAT.row(i).transpose()).transpose();
            }

            if (alphaComm <= 0.0 || nComm == 0)
            {
                return C;
            }

            // CG refinement with descriptor commutativity
            Eigen::MatrixXd R = BAT - applyH(C);
            Eigen::MatrixXd P = R;
            double rsOld = R.squaredNorm();
            const double tolSq = 1e-18 * std::max(1.0, BAT.squaredNorm());

            const int maxIters = static_cast<int>(std::min<Eigen::Index>(200, k * k + 20));
            for (int it = 0; it < maxIters && rsOld > tolSq; ++it)
            {
                const Eigen::MatrixXd AP = applyH(P);
                const double pAp = (P.array() * AP.array()).sum();
                if (pAp <= 1e-30) break;
                const double alpha = rsOld / pAp;
                C.noalias() += alpha * P;
                R.noalias() -= alpha * AP;
                const double rsNew = R.squaredNorm();
                if (rsNew <= tolSq) break;
                P = R + (rsNew / rsOld) * P;
                rsOld = rsNew;
            }

            return C;
        }

        // Convert vertex map T : V_src -> V_dst to target face map by picking the incident face of
        // T(v) that best agrees with T(neighbors(v)) in spectral embedding space.
        VertexData<Face> vertexMapToBestTargetFaces(
            ManifoldSurfaceMesh& meshSrc,
            ManifoldSurfaceMesh& meshDst,
            const VertexData<Vertex>& vMapSrcToDst,
            const Eigen::MatrixXd& mappedEmbSrc,
            const Eigen::MatrixXd& embDst,
            const VertexData<size_t>& vIndSrc,
            const VertexData<size_t>& vIndDst)
        {
            VertexData<Face> fMap(meshSrc);
            for (Vertex v : meshSrc.vertices())
            {
                Vertex w = vMapSrcToDst[v];
                Face bestFace = w.halfedge().face();
                if (bestFace == Face())
                {
                    for (Face f : w.adjacentFaces())
                    {
                        bestFace = f;
                        break;
                    }
                }
                const Eigen::RowVectorXd q = mappedEmbSrc.row(static_cast<Eigen::Index>(vIndSrc[v]));
                double bestScore = std::numeric_limits<double>::infinity();
                for (Face f : w.adjacentFaces())
                {
                    Eigen::RowVectorXd centroid = Eigen::RowVectorXd::Zero(embDst.cols());
                    for (Vertex fv : f.adjacentVertices())
                    {
                        centroid += embDst.row(static_cast<Eigen::Index>(vIndDst[fv]));
                    }
                    centroid /= 3.0;
                    const double d2 = (q - centroid).squaredNorm();
                    if (d2 < bestScore)
                    {
                        bestScore = d2;
                        bestFace = f;
                    }
                }
                fMap[v] = bestFace;
            }
            return fMap;
        }

        // Exact Umeyama proper Similarity-Procrustes: find s > 0, R in SO(3) (det(R) = +1), t in R^3
        // minimizing sum_i w_i ||s R X_i + t - Y_i||^2.
        void solveUmeyamaSimilarity(const std::vector<Eigen::Vector3d>& X,
                                    const std::vector<Eigen::Vector3d>& Y,
                                    const std::vector<double>& weights,
                                    double& outScale,
                                    Eigen::Matrix3d& outR,
                                    Eigen::Vector3d& outT)
        {
            const size_t n = X.size();
            if (n == 0)
            {
                outScale = 1.0;
                outR = Eigen::Matrix3d::Identity();
                outT = Eigen::Vector3d::Zero();
                return;
            }

            double wSum = 0.0;
            Eigen::Vector3d muX = Eigen::Vector3d::Zero();
            Eigen::Vector3d muY = Eigen::Vector3d::Zero();
            for (size_t i = 0; i < n; ++i)
            {
                const double w = weights.empty() ? 1.0 : weights[i];
                wSum += w;
                muX += w * X[i];
                muY += w * Y[i];
            }
            muX /= std::max(wSum, 1e-15);
            muY /= std::max(wSum, 1e-15);

            double varX = 0.0;
            Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
            for (size_t i = 0; i < n; ++i)
            {
                const double w = (weights.empty() ? 1.0 : weights[i]) / std::max(wSum, 1e-15);
                const Eigen::Vector3d dx = X[i] - muX;
                const Eigen::Vector3d dy = Y[i] - muY;
                varX += w * dx.squaredNorm();
                cov.noalias() += w * (dy * dx.transpose());
            }

            Eigen::JacobiSVD<Eigen::Matrix3d> svd(cov, Eigen::ComputeFullU | Eigen::ComputeFullV);
            Eigen::Matrix3d U = svd.matrixU();
            Eigen::Matrix3d V = svd.matrixV();
            Eigen::Vector3d S = svd.singularValues();

            Eigen::Matrix3d D = Eigen::Matrix3d::Identity();
            if ((U * V.transpose()).determinant() < 0.0)
            {
                D(2, 2) = -1.0;
            }
            outR = U * D * V.transpose();
            const double traceDS = S(0) + S(1) + D(2, 2) * S(2);
            outScale = (varX > 1e-15 && traceDS > 1e-15) ? (traceDS / varX) : 1.0;
            outT = muY - outScale * (outR * muX);
        }
    } // namespace

    double computeCotanLaplaceEigenbasis(
        ManifoldSurfaceMesh& mesh,
        IntrinsicGeometryInterface& geom,
        int kMax,
        Eigen::VectorXd& outEvals,
        Eigen::MatrixXd& outEvecs,
        Eigen::VectorXd& outUnitMassDiag,
        double& outSurfaceArea)
    {
        geom.requireDECOperators();
        geom.requireEdgeCotanWeights();
        geom.requireVertexDualAreas();
        geom.requireVertexIndices();
        geom.requireEdgeIndices();

        const Eigen::Index nV = static_cast<Eigen::Index>(mesh.nVertices());
        const Eigen::Index nE = static_cast<Eigen::Index>(mesh.nEdges());
        if (nV < 4)
        {
            throw std::runtime_error("computeCotanLaplaceEigenbasis: mesh has fewer than 4 vertices");
        }
        kMax = std::max(1, std::min(kMax, static_cast<int>(nV) - 2));

        // 1. Unit-area normalized lumped mass matrix M_norm and positive-clamped cotan stiffness L
        outUnitMassDiag.resize(nV);
        double totalArea = 0.0;
        for (Vertex v : mesh.vertices())
        {
            double a = geom.vertexDualAreas[v];
            if (!std::isfinite(a) || a < 0.0) a = 0.0;
            outUnitMassDiag(static_cast<Eigen::Index>(geom.vertexIndices[v])) = a;
            totalArea += a;
        }
        if (totalArea <= 1e-15)
        {
            totalArea = static_cast<double>(nV);
            outUnitMassDiag.setOnes();
        }
        outSurfaceArea = totalArea;
        outUnitMassDiag /= totalArea;
        const double minMass = 1e-10 / static_cast<double>(nV);
        for (Eigen::Index i = 0; i < nV; ++i)
        {
            if (outUnitMassDiag(i) < minMass) outUnitMassDiag(i) = minMass;
        }
        outUnitMassDiag /= outUnitMassDiag.sum();

        Vector<double> edgeWeights(nE);
        for (Edge e : mesh.edges())
        {
            double w = geom.edgeCotanWeights[e];
            if (!std::isfinite(w) || w < 1e-8) w = 1e-8;
            edgeWeights(static_cast<Eigen::Index>(geom.edgeIndices[e])) = w;
        }
        SparseMatrix<double> L = geom.d0.transpose() * edgeWeights.asDiagonal() * geom.d0;
        L.makeCompressed();

        // 2. Small-mesh exact dense path
        if (nV <= 180)
        {
            Eigen::VectorXd invSqrtM = outUnitMassDiag.cwiseSqrt().cwiseInverse();
            Eigen::MatrixXd Ldense = Eigen::MatrixXd(L);
            Eigen::MatrixXd H = invSqrtM.asDiagonal() * Ldense * invSqrtM.asDiagonal();
            H = 0.5 * (H + H.transpose());

            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(H);
            outEvals.resize(kMax + 1);
            outEvecs.resize(nV, kMax + 1);
            outEvals(0) = 0.0;
            outEvecs.col(0).setOnes();
            for (int k = 1; k <= kMax; ++k)
            {
                outEvals(k) = std::max(0.0, es.eigenvalues()(k));
                outEvecs.col(k) = invSqrtM.cwiseProduct(es.eigenvectors().col(k));
            }
            return 0.0;
        }

        // 3. Shift-and-Invert Block Lanczos (block size p=4) with thick-restart verification
        double sigma = 1e-2;
        Eigen::SimplicialLDLT<SparseMatrix<double>> ldlt;
        for (int attempt = 0; attempt < 3; ++attempt)
        {
            SparseMatrix<double> MdiagSp(nV, nV);
            std::vector<Eigen::Triplet<double>> mTrip;
            mTrip.reserve(static_cast<size_t>(nV));
            for (Eigen::Index i = 0; i < nV; ++i) mTrip.emplace_back(i, i, outUnitMassDiag(i));
            MdiagSp.setFromTriplets(mTrip.begin(), mTrip.end());

            SparseMatrix<double> A = L + sigma * MdiagSp;
            A.makeCompressed();
            ldlt.compute(A);
            if (ldlt.info() == Eigen::Success) break;
            sigma *= 10.0;
        }
        if (ldlt.info() != Eigen::Success)
        {
            throw std::runtime_error("computeCotanLaplaceEigenbasis: SimplicialLDLT factorization failed");
        }

        constexpr int p = 4;
        const int targetDim = std::min<int>(static_cast<int>(nV) - 1, std::max(2 * kMax + 48, 144));
        Eigen::MatrixXd Q = Eigen::MatrixXd::Zero(nV, targetDim);
        std::mt19937 rng(20260405);
        std::normal_distribution<double> ndist(0.0, 1.0);

        Eigen::MatrixXd W(nV, p);
        for (Eigen::Index c = 0; c < p; ++c)
            for (Eigen::Index r = 0; r < nV; ++r)
                W(r, c) = ndist(rng);

        int curCols = orthonormalizeBlockM(W, Q, 0, outUnitMassDiag, rng);
        Q.leftCols(curCols) = W.leftCols(curCols);

        auto expandKrylov = [&](int startCol, int seedBlockSize) {
            int col = startCol;
            int prevStart = std::max(0, startCol - seedBlockSize);
            int prevWidth = startCol - prevStart;
            while (col < targetDim && prevWidth > 0)
            {
                const int blk = std::min(prevWidth, targetDim - col);
                Eigen::MatrixXd rhs = outUnitMassDiag.asDiagonal() * Q.middleCols(prevStart, blk);
                Eigen::MatrixXd nextW = ldlt.solve(rhs);
                const int added = orthonormalizeBlockM(nextW, Q, col, outUnitMassDiag, rng);
                if (added <= 0) break;
                const int take = std::min(added, targetDim - col);
                Q.middleCols(col, take) = nextW.leftCols(take);
                prevStart = col;
                prevWidth = take;
                col += take;
            }
            return col;
        };

        auto rayleighRitz = [&](int mCols, Eigen::VectorXd& ritzVals, Eigen::MatrixXd& ritzVecs) {
            Eigen::MatrixXd Qact = Q.leftCols(mCols);
            Eigen::MatrixXd LQ = L * Qact;
            Eigen::MatrixXd Kproj = Qact.transpose() * LQ;
            Kproj = 0.5 * (Kproj + Kproj.transpose());

            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Kproj);
            ritzVals = es.eigenvalues();
            ritzVecs.noalias() = Qact * es.eigenvectors();
        };

        auto computeMaxResidual = [&](const Eigen::VectorXd& evals, const Eigen::MatrixXd& evecs) -> double {
            double maxRes = 0.0;
            for (int k = 0; k < kMax; ++k)
            {
                Eigen::VectorXd r = L * evecs.col(k) - evals(k) * outUnitMassDiag.cwiseProduct(evecs.col(k));
                const double denom = std::max(1e-12, outUnitMassDiag.cwiseProduct(evecs.col(k)).norm() *
                                                         std::max(1.0, std::abs(evals(k))));
                maxRes = std::max(maxRes, r.norm() / denom);
            }
            return maxRes;
        };

        int mCols = expandKrylov(curCols, curCols);
        Eigen::VectorXd ritzVals;
        Eigen::MatrixXd ritzVecs;
        rayleighRitz(mCols, ritzVals, ritzVecs);
        double maxRes = computeMaxResidual(ritzVals, ritzVecs);

        // Up to 2 thick-restarts if any high mode in [1..kMax] hasn't reached 1e-6 residual
        for (int restart = 0; restart < 2 && maxRes > 1e-6; ++restart)
        {
            const int kKeep = std::min(mCols - p, kMax + 12);
            if (kKeep <= kMax) break;
            Q.leftCols(kKeep) = ritzVecs.leftCols(kKeep);

            // Seed next Krylov block from the highest-residual modes among [0..kMax)
            std::vector<std::pair<double, int>> resPairs;
            resPairs.reserve(static_cast<size_t>(kMax));
            for (int k = 0; k < kMax; ++k)
            {
                Eigen::VectorXd r = L * ritzVecs.col(k) - ritzVals(k) * outUnitMassDiag.cwiseProduct(ritzVecs.col(k));
                const double denom = std::max(1e-12, outUnitMassDiag.cwiseProduct(ritzVecs.col(k)).norm() *
                                                         std::max(1.0, std::abs(ritzVals(k))));
                resPairs.emplace_back(r.norm() / denom, k);
            }
            std::sort(resPairs.begin(), resPairs.end(), std::greater<>());

            Eigen::MatrixXd seedW(nV, p);
            for (int c = 0; c < p; ++c)
            {
                const int idx = resPairs[static_cast<size_t>(std::min<int>(c, kMax - 1))].second;
                seedW.col(c) = ldlt.solve(outUnitMassDiag.cwiseProduct(ritzVecs.col(idx)));
            }
            const int added = orthonormalizeBlockM(seedW, Q, kKeep, outUnitMassDiag, rng);
            if (added <= 0) break;
            Q.middleCols(kKeep, added) = seedW.leftCols(added);

            mCols = expandKrylov(kKeep + added, added);
            rayleighRitz(mCols, ritzVals, ritzVecs);
            maxRes = computeMaxResidual(ritzVals, ritzVecs);
        }

        // Pack final output with constant mode at column 0
        outEvals.resize(kMax + 1);
        outEvecs.resize(nV, kMax + 1);
        outEvals(0) = 0.0;
        outEvecs.col(0).setOnes();
        for (int k = 0; k < kMax; ++k)
        {
            outEvals(k + 1) = std::max(0.0, ritzVals(k));
            outEvecs.col(k + 1) = ritzVecs.col(k);
        }
        return maxRes;
    }

    namespace
    {
        // Compute dimensionless, pose- & isotropic-scale-invariant extrinsic signed mean curvature
        // H_tilde(v) = clamp(volSign * H(v) * sqrt(Area), -30, +30) directly from cotanLaplacian * P.
        Eigen::VectorXd computeNormalizedExtrinsicMeanCurvature(VertexPositionGeometry& extGeom)
        {
            SurfaceMesh& mesh = extGeom.mesh;
            const size_t nV = mesh.nVertices();
            Eigen::VectorXd H = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(nV));
            if (nV == 0) return H;

            extGeom.requireVertexPositions();
            extGeom.requireVertexNormals();
            extGeom.requireFaceAreas();
            extGeom.requireVertexDualAreas();
            extGeom.requireCotanLaplacian();

            const double totalArea = std::max(1e-15, extGeom.faceAreas.raw().sum());
            const double sqrtArea = std::sqrt(totalArea);

            // Consistent outward orientation sign via centroid-centered signed volume (translation-invariant)
            Vector3 mu{0.0, 0.0, 0.0};
            for (Vertex v : mesh.vertices()) mu += extGeom.vertexPositions[v];
            mu /= static_cast<double>(nV);

            double signedVol6 = 0.0;
            for (Face f : mesh.faces())
            {
                Halfedge h0 = f.halfedge();
                const Vector3 p0 = extGeom.vertexPositions[h0.tailVertex()] - mu;
                const Vector3 p1 = extGeom.vertexPositions[h0.next().tailVertex()] - mu;
                const Vector3 p2 = extGeom.vertexPositions[h0.next().next().tailVertex()] - mu;
                signedVol6 += dot(p0, cross(p1, p2));
            }
            const double volSign = (signedVol6 < -1e-12) ? -1.0 : 1.0;

            Eigen::MatrixXd P(static_cast<Eigen::Index>(nV), 3);
            for (Vertex v : mesh.vertices())
            {
                const Vector3 p = extGeom.vertexPositions[v];
                const Eigen::Index i = static_cast<Eigen::Index>(v.getIndex());
                P(i, 0) = p.x;
                P(i, 1) = p.y;
                P(i, 2) = p.z;
            }
            // geometry-central cotanLaplacian is positive semi-definite (L P)_v = sum w_ij (p_v - p_j) = 2 * A_v * H_v * n_v
            Eigen::MatrixXd LP = extGeom.cotanLaplacian * P;
            for (Vertex v : mesh.vertices())
            {
                const Eigen::Index i = static_cast<Eigen::Index>(v.getIndex());
                Vector3 n = extGeom.vertexNormals[v];
                const double nLen = n.norm();
                if (nLen <= 1e-12) continue;
                n /= nLen;
                const double dualA = std::max(1e-15 * totalArea / static_cast<double>(nV),
                                              extGeom.vertexDualAreas[v]);
                const double hn = (LP(i, 0) * n.x + LP(i, 1) * n.y + LP(i, 2) * n.z) / (2.0 * dualA);
                H(i) = std::clamp(volSign * hn * sqrtArea, -30.0, 30.0);
            }
            return H;
        }
    } // namespace

    SpectralInitResult computeSpectralInitialization(
        ManifoldSurfaceMesh& meshA,
        IntrinsicGeometryInterface& geomA,
        ManifoldSurfaceMesh& meshB,
        IntrinsicGeometryInterface& geomB,
        const std::vector<Landmark>& landmarks,
        const SpectralInitOptions& opts,
        VertexPositionGeometry* extGeomA,
        VertexPositionGeometry* extGeomB)
    {
        SpectralInitResult result;

        geomA.requireVertexIndices();
        geomB.requireVertexIndices();

        const Eigen::Index nVA = static_cast<Eigen::Index>(meshA.nVertices());
        const Eigen::Index nVB = static_cast<Eigen::Index>(meshB.nVertices());
        const int kMax = std::max(8, std::min({opts.numEigenfunctions,
                                               static_cast<int>(nVA) - 2,
                                               static_cast<int>(nVB) - 2}));
        const int totalCols = kMax + 1; // includes constant mode at index 0

        // 1. Compute unit-area cotan Laplace-Beltrami eigenbases on A and B
        const auto tSpec0 = std::chrono::high_resolution_clock::now();
        Eigen::VectorXd massA, massB;
        double areaA = 1.0, areaB = 1.0;
        result.maxEigResidualA = computeCotanLaplaceEigenbasis(
            meshA, geomA, kMax, result.evalsA, result.evecsA, massA, areaA);
        result.maxEigResidualB = computeCotanLaplaceEigenbasis(
            meshB, geomB, kMax, result.evalsB, result.evecsB, massB, areaB);
        const auto tSpec1 = std::chrono::high_resolution_clock::now();
        result.spectralSolveMs = std::chrono::duration<double, std::milli>(tSpec1 - tSpec0).count();

        // 2. Build scale-invariant intrinsic descriptors (HKS + WKS + landmark geodesics + orientation)
        const auto tFmap0 = std::chrono::high_resolution_clock::now();
        std::vector<Eigen::VectorXd> descA, descB;
        std::vector<double> descWeights;

        auto addDescriptor = [&](Eigen::VectorXd fA, Eigen::VectorXd fB, double w, bool normalizeIndividually) {
            const double normA = std::sqrt(std::max(0.0, fA.dot(massA.cwiseProduct(fA))));
            const double normB = std::sqrt(std::max(0.0, fB.dot(massB.cwiseProduct(fB))));
            if (normA < 1e-14 || normB < 1e-14) return;
            if (normalizeIndividually)
            {
                fA /= normA;
                fB /= normB;
            }
            else
            {
                const double sharedNorm = 0.5 * (normA + normB);
                fA /= sharedNorm;
                fB /= sharedNorm;
            }
            descA.push_back(std::move(fA));
            descB.push_back(std::move(fB));
            descWeights.push_back(w);
        };

        // Constant function descriptor (anchors C(0,0) = 1)
        addDescriptor(Eigen::VectorXd::Ones(nVA), Eigen::VectorXd::Ones(nVB), 8.0, false);

        // Common log-spectrum bounds for HKS and WKS
        const double lMin = std::max(1e-6, 0.5 * (result.evalsA(1) + result.evalsB(1)));
        const double lMax = std::max(lMin * 2.0, 0.5 * (result.evalsA(kMax) + result.evalsB(kMax)));

        const Eigen::MatrixXd phiSqA = result.evecsA.rightCols(kMax).array().square().matrix();
        const Eigen::MatrixXd phiSqB = result.evecsB.rightCols(kMax).array().square().matrix();
        const Eigen::VectorXd lamA = result.evalsA.tail(kMax);
        const Eigen::VectorXd lamB = result.evalsB.tail(kMax);

        std::vector<Eigen::VectorXd> hksA, hksB;
        if (opts.numHKS > 0)
        {
            const double tMin = 4.0 * std::log(10.0) / lMax;
            const double tMax = 4.0 * std::log(10.0) / lMin;
            const double logTMin = std::log(tMin);
            const double logTMax = std::log(tMax);
            for (int r = 0; r < opts.numHKS; ++r)
            {
                const double frac = (opts.numHKS > 1)
                                        ? (static_cast<double>(r) / static_cast<double>(opts.numHKS - 1))
                                        : 0.5;
                const double t = std::exp(logTMin + frac * (logTMax - logTMin));
                Eigen::VectorXd wA = (-t * lamA).array().exp().matrix();
                Eigen::VectorXd wB = (-t * lamB).array().exp().matrix();
                const double trA = std::max(1e-30, wA.sum());
                const double trB = std::max(1e-30, wB.sum());
                Eigen::VectorXd fA = (phiSqA * wA) / trA;
                Eigen::VectorXd fB = (phiSqB * wB) / trB;
                hksA.push_back(fA);
                hksB.push_back(fB);
                addDescriptor(fA, fB, 1.0 / std::sqrt(static_cast<double>(opts.numHKS)), true);
            }
        }

        std::vector<Eigen::VectorXd> wksA, wksB;
        if (opts.numWKS > 0)
        {
            const double logLMin = std::log(lMin);
            const double logLMax = std::log(lMax);
            const double sigmaW = 7.0 * (logLMax - logLMin) / static_cast<double>(opts.numWKS + 14);
            const double eMin = logLMin + 2.0 * sigmaW;
            const double eMax = logLMax - 2.0 * sigmaW;
            const Eigen::VectorXd logLamA = lamA.array().max(1e-12).log().matrix();
            const Eigen::VectorXd logLamB = lamB.array().max(1e-12).log().matrix();

            for (int r = 0; r < opts.numWKS; ++r)
            {
                const double frac = (opts.numWKS > 1)
                                        ? (static_cast<double>(r) / static_cast<double>(opts.numWKS - 1))
                                        : 0.5;
                const double e = eMin + frac * (eMax - eMin);
                Eigen::VectorXd wA = (-(logLamA.array() - e).square() / (2.0 * sigmaW * sigmaW)).exp().matrix();
                Eigen::VectorXd wB = (-(logLamB.array() - e).square() / (2.0 * sigmaW * sigmaW)).exp().matrix();
                const double trA = std::max(1e-30, wA.sum());
                const double trB = std::max(1e-30, wB.sum());
                Eigen::VectorXd fA = (phiSqA * wA) / trA;
                Eigen::VectorXd fB = (phiSqB * wB) / trB;
                wksA.push_back(fA);
                wksB.push_back(fB);
                addDescriptor(fA, fB, 1.0 / std::sqrt(static_cast<double>(opts.numWKS)), true);
            }
        }

        // Multiscale heat-diffused extrinsic signed mean curvature H_tilde descriptors
        // (100% pose-, isotropic-scale-, and triangulation-invariant; disambiguates convex ridges
        //  like iliac crests from concave fossae where purely intrinsic HKS/WKS are blind!)
        std::vector<Eigen::VectorXd> hCurvA, hCurvB;
        if (extGeomA != nullptr && extGeomB != nullptr &&
            static_cast<Eigen::Index>(extGeomA->mesh.nVertices()) == nVA &&
            static_cast<Eigen::Index>(extGeomB->mesh.nVertices()) == nVB)
        {
            Eigen::VectorXd rawHA = computeNormalizedExtrinsicMeanCurvature(*extGeomA);
            Eigen::VectorXd rawHB = computeNormalizedExtrinsicMeanCurvature(*extGeomB);
            Eigen::VectorXd hA_intr(nVA), hB_intr(nVB);
            for (Vertex v : meshA.vertices())
                hA_intr(static_cast<Eigen::Index>(geomA.vertexIndices[v])) = rawHA(static_cast<Eigen::Index>(v.getIndex()));
            for (Vertex v : meshB.vertices())
                hB_intr(static_cast<Eigen::Index>(geomB.vertexIndices[v])) = rawHB(static_cast<Eigen::Index>(v.getIndex()));

            const Eigen::VectorXd coeffHA = result.evecsA.transpose() * (massA.cwiseProduct(hA_intr));
            const Eigen::VectorXd coeffHB = result.evecsB.transpose() * (massB.cwiseProduct(hB_intr));
            const Eigen::VectorXd absHA = hA_intr.cwiseAbs();
            const Eigen::VectorXd absHB = hB_intr.cwiseAbs();
            const Eigen::VectorXd coeffAbsHA = result.evecsA.transpose() * (massA.cwiseProduct(absHA));
            const Eigen::VectorXd coeffAbsHB = result.evecsB.transpose() * (massB.cwiseProduct(absHB));

            const double taus[6] = {0.002, 0.005, 0.012, 0.030, 0.070, 0.15};
            const double wSigned = 0.95 / std::sqrt(6.0);
            for (double tau : taus)
            {
                Eigen::VectorXd eA = (-tau * result.evalsA.array()).exp().matrix();
                Eigen::VectorXd eB = (-tau * result.evalsB.array()).exp().matrix();
                Eigen::VectorXd fA = result.evecsA * coeffHA.cwiseProduct(eA);
                Eigen::VectorXd fB = result.evecsB * coeffHB.cwiseProduct(eB);
                hCurvA.push_back(fA);
                hCurvB.push_back(fB);
                addDescriptor(fA, fB, wSigned, false);
            }

            const double absTaus[3] = {0.003, 0.015, 0.06};
            const double wAbs = 0.45 / std::sqrt(3.0);
            for (double tau : absTaus)
            {
                Eigen::VectorXd eA = (-tau * result.evalsA.array()).exp().matrix();
                Eigen::VectorXd eB = (-tau * result.evalsB.array()).exp().matrix();
                Eigen::VectorXd fA = result.evecsA * coeffAbsHA.cwiseProduct(eA);
                Eigen::VectorXd fB = result.evecsB * coeffAbsHB.cwiseProduct(eB);
                addDescriptor(fA, fB, wAbs, false);
            }
        }

        // Landmark geodesic distance descriptors (scale-invariant on unit-area meshes)
        std::vector<Eigen::VectorXd> lmDistA, lmDistB;
        if (!landmarks.empty())
        {
            HeatMethodDistanceSolver heatA(geomA);
            HeatMethodDistanceSolver heatB(geomB);
            const double invSqrtAreaA = 1.0 / std::sqrt(std::max(areaA, 1e-15));
            const double invSqrtAreaB = 1.0 / std::sqrt(std::max(areaB, 1e-15));

            const double lmScale = opts.landmarkWeight / std::sqrt(static_cast<double>(landmarks.size()));
            const double sigmas[4] = {0.06, 0.14, 0.28, 0.55};

            for (const Landmark& lm : landmarks)
            {
                if (lm.pt_A.empty() || lm.pt_B.empty()) continue;
                VertexData<double> dA_raw = heatA.computeDistance(lm.pt_A);
                VertexData<double> dB_raw = heatB.computeDistance(lm.pt_B);

                Eigen::VectorXd dA(nVA), dB(nVB);
                for (Vertex v : meshA.vertices())
                {
                    dA(static_cast<Eigen::Index>(geomA.vertexIndices[v])) = dA_raw[v] * invSqrtAreaA;
                }
                for (Vertex v : meshB.vertices())
                {
                    dB(static_cast<Eigen::Index>(geomB.vertexIndices[v])) = dB_raw[v] * invSqrtAreaB;
                }
                lmDistA.push_back(dA);
                lmDistB.push_back(dB);

                // Raw normalized geodesic distance + multi-scale Gaussian bumps
                addDescriptor(dA, dB, lmScale * 1.2, false);
                for (double s : sigmas)
                {
                    Eigen::VectorXd gA = (-dA.array().square() / (2.0 * s * s)).exp().matrix();
                    Eigen::VectorXd gB = (-dB.array().square() / (2.0 * s * s)).exp().matrix();
                    addDescriptor(gA, gB, lmScale, false);
                }
            }
        }

        // Intrinsic orientation-sensitive 2-form descriptors Omega(f, g) = (df ^ dg) / dA
        // Preserved by orientation-preserving homeomorphisms; negated by mirror reflections!
        std::vector<Eigen::VectorXd> orientA, orientB;
        if (opts.orientationDescWeight > 0.0)
        {
            const size_t nLm = std::min<size_t>(lmDistA.size(), 6);
            if (nLm >= 2)
            {
                std::vector<std::pair<size_t, size_t>> pairs;
                for (size_t i = 0; i < nLm; ++i)
                    for (size_t j = i + 1; j < nLm; ++j)
                        pairs.emplace_back(i, j);
                const double wO = opts.orientationDescWeight / std::sqrt(static_cast<double>(pairs.size()));
                for (auto [i, j] : pairs)
                {
                    Eigen::VectorXd oA = computeIntrinsicOrientationDescriptor(meshA, geomA, lmDistA[i], lmDistA[j], areaA);
                    Eigen::VectorXd oB = computeIntrinsicOrientationDescriptor(meshB, geomB, lmDistB[i], lmDistB[j], areaB);
                    orientA.push_back(oA);
                    orientB.push_back(oB);
                    addDescriptor(oA, oB, wO, false);
                }
            }
            else if (nLm == 1 && !hksA.empty())
            {
                const size_t idxMid = hksA.size() / 2;
                const size_t idxHi = hksA.size() - 1;
                for (size_t hIdx : {idxMid, idxHi})
                {
                    Eigen::VectorXd oA = computeIntrinsicOrientationDescriptor(meshA, geomA, lmDistA[0], hksA[hIdx], areaA);
                    Eigen::VectorXd oB = computeIntrinsicOrientationDescriptor(meshB, geomB, lmDistB[0], hksB[hIdx], areaB);
                    orientA.push_back(oA);
                    orientB.push_back(oB);
                    addDescriptor(oA, oB, opts.orientationDescWeight * 0.7, false);
                }
            }
            else if (hksA.size() >= 4 && wksA.size() >= 4)
            {
                const size_t hIdxs[2] = {hksA.size() / 3, (2 * hksA.size()) / 3};
                const size_t wIdxs[2] = {wksA.size() / 3, (2 * wksA.size()) / 3};
                for (int p = 0; p < 2; ++p)
                {
                    Eigen::VectorXd oA = computeIntrinsicOrientationDescriptor(meshA, geomA, hksA[hIdxs[p]], wksA[wIdxs[p]], areaA);
                    Eigen::VectorXd oB = computeIntrinsicOrientationDescriptor(meshB, geomB, hksB[hIdxs[p]], wksB[wIdxs[p]], areaB);
                    orientA.push_back(oA);
                    orientB.push_back(oB);
                    addDescriptor(oA, oB, opts.orientationDescWeight * 0.5, false);
                }
                if (hCurvA.size() >= 5)
                {
                    Eigen::VectorXd oHA = computeIntrinsicOrientationDescriptor(meshA, geomA, hCurvA[1], hCurvA[4], areaA);
                    Eigen::VectorXd oHB = computeIntrinsicOrientationDescriptor(meshB, geomB, hCurvB[1], hCurvB[4], areaB);
                    orientA.push_back(oHA);
                    orientB.push_back(oHB);
                    addDescriptor(oHA, oHB, opts.orientationDescWeight * 0.6, false);
                }
            }
        }

        // 3. Solve initial small k0 x k0 functional map C_AtoB (and C_BtoA) with descriptor commutativity
        const int k0 = std::max(6, std::min(opts.initialMapDim, totalCols));
        const Eigen::Index nDesc = static_cast<Eigen::Index>(descA.size());

        Eigen::MatrixXd FA(nVA, nDesc), FB(nVB, nDesc);
        for (Eigen::Index d = 0; d < nDesc; ++d)
        {
            const double sw = std::sqrt(descWeights[static_cast<size_t>(d)]);
            FA.col(d) = sw * descA[static_cast<size_t>(d)];
            FB.col(d) = sw * descB[static_cast<size_t>(d)];
        }

        const Eigen::MatrixXd PhiA_k0 = result.evecsA.leftCols(k0);
        const Eigen::MatrixXd PhiB_k0 = result.evecsB.leftCols(k0);
        const Eigen::MatrixXd A_desc = PhiA_k0.transpose() * (massA.asDiagonal() * FA);
        const Eigen::MatrixXd B_desc = PhiB_k0.transpose() * (massB.asDiagonal() * FB);

        // Select up to 10 informative descriptors for multiplicative commutativity operators
        std::vector<Eigen::MatrixXd> commOpsA, commOpsB;
        auto addCommOp = [&](const Eigen::VectorXd& fA, const Eigen::VectorXd& fB) {
            const double nA = std::sqrt(std::max(1e-30, fA.dot(massA.cwiseProduct(fA))));
            const double nB = std::sqrt(std::max(1e-30, fB.dot(massB.cwiseProduct(fB))));
            const Eigen::VectorXd fnA = fA / nA;
            const Eigen::VectorXd fnB = fB / nB;
            Eigen::MatrixXd DA = PhiA_k0.transpose() * (massA.cwiseProduct(fnA).asDiagonal() * PhiA_k0);
            Eigen::MatrixXd DB = PhiB_k0.transpose() * (massB.cwiseProduct(fnB).asDiagonal() * PhiB_k0);
            commOpsA.push_back(0.5 * (DA + DA.transpose()));
            commOpsB.push_back(0.5 * (DB + DB.transpose()));
        };
        for (size_t i = 0; i < std::min<size_t>(lmDistA.size(), 6); ++i)
        {
            addCommOp(lmDistA[i], lmDistB[i]);
        }
        if (hksA.size() >= 4)
        {
            addCommOp(hksA[hksA.size() / 4], hksB[hksB.size() / 4]);
            addCommOp(hksA[(3 * hksA.size()) / 4], hksB[(3 * hksB.size()) / 4]);
        }
        if (wksA.size() >= 4)
        {
            addCommOp(wksA[wksA.size() / 3], wksB[wksB.size() / 3]);
            addCommOp(wksA[(2 * wksA.size()) / 3], wksB[(2 * wksB.size()) / 3]);
        }
        if (hCurvA.size() >= 5)
        {
            addCommOp(hCurvA[1], hCurvB[1]);
            addCommOp(hCurvA[3], hCurvB[3]);
        }

        Eigen::MatrixXd C_AB = solveInitialFunctionalMapCG(
            A_desc, B_desc, result.evalsA.head(k0), result.evalsB.head(k0),
            commOpsA, commOpsB, opts.laplacianCommWeight, opts.descCommWeight);
        Eigen::MatrixXd C_BA = solveInitialFunctionalMapCG(
            B_desc, A_desc, result.evalsB.head(k0), result.evalsA.head(k0),
            commOpsB, commOpsA, opts.laplacianCommWeight, opts.descCommWeight);

        // Prepare optional normalized landmark / extrinsic mean-curvature anchor block for early ZoomOut
        Eigen::MatrixXd lmEmbA, lmEmbB;
        double anchorPeakW = 0.35;
        if (!lmDistA.empty())
        {
            const Eigen::Index nLm = static_cast<Eigen::Index>(lmDistA.size());
            lmEmbA.resize(nVA, nLm);
            lmEmbB.resize(nVB, nLm);
            for (Eigen::Index l = 0; l < nLm; ++l)
            {
                const double s = 0.5 * (std::sqrt(std::max(1e-12, lmDistA[static_cast<size_t>(l)].dot(
                                                                      massA.cwiseProduct(lmDistA[static_cast<size_t>(l)])))) +
                                        std::sqrt(std::max(1e-12, lmDistB[static_cast<size_t>(l)].dot(
                                                                      massB.cwiseProduct(lmDistB[static_cast<size_t>(l)])))));
                lmEmbA.col(l) = lmDistA[static_cast<size_t>(l)] / s;
                lmEmbB.col(l) = lmDistB[static_cast<size_t>(l)] / s;
            }
        }
        else if (hCurvA.size() >= 5)
        {
            const size_t hPick[3] = {1, 2, 4};
            lmEmbA.resize(nVA, 3);
            lmEmbB.resize(nVB, 3);
            for (Eigen::Index c = 0; c < 3; ++c)
            {
                const size_t idx = hPick[c];
                const double s = 0.5 * (std::sqrt(std::max(1e-12, hCurvA[idx].dot(massA.cwiseProduct(hCurvA[idx])))) +
                                        std::sqrt(std::max(1e-12, hCurvB[idx].dot(massB.cwiseProduct(hCurvB[idx])))));
                lmEmbA.col(c) = hCurvA[idx] / s;
                lmEmbB.col(c) = hCurvB[idx] / s;
            }
            anchorPeakW = 0.15;
        }

        // 4. Bidirectional ZoomOut spectral upsampling (k0 -> totalCols)
        const int step = std::max(1, opts.zoomOutStep);
        std::vector<int> kSchedule;
        for (int k = k0; k < totalCols; k += step)
        {
            kSchedule.push_back(k);
        }
        kSchedule.push_back(totalCols);
        // Add 2 refinement iterations at full resolution totalCols for sharp convergence
        kSchedule.push_back(totalCols);

        std::vector<size_t> mapBtoA(static_cast<size_t>(nVB), 0);
        std::vector<size_t> mapAtoB(static_cast<size_t>(nVA), 0);

        for (size_t sIdx = 0; sIdx < kSchedule.size(); ++sIdx)
        {
            const int kCur = static_cast<int>(C_AB.rows());
            const int kNext = kSchedule[sIdx];

            const Eigen::MatrixXd PhiA_k = result.evecsA.leftCols(kCur);
            const Eigen::MatrixXd PhiB_k = result.evecsB.leftCols(kCur);

            // Mild decaying landmark distance anchor during early ZoomOut iterations (decays to 0 at end)
            const double progress = (kSchedule.size() > 1)
                                        ? (static_cast<double>(sIdx) / static_cast<double>(kSchedule.size() - 1))
                                        : 1.0;
            const double lmAnchorW = (lmEmbA.cols() > 0 && progress < 0.75)
                                         ? (anchorPeakW * (1.0 - progress / 0.75))
                                         : 0.0;

            if (lmAnchorW > 1e-6)
            {
                const Eigen::Index nLm = lmEmbA.cols();
                Eigen::MatrixXd Q_B(nVB, kCur + nLm), R_A(nVA, kCur + nLm);
                Q_B.leftCols(kCur).noalias() = PhiB_k * C_AB;
                Q_B.rightCols(nLm) = lmAnchorW * lmEmbB;
                R_A.leftCols(kCur) = PhiA_k;
                R_A.rightCols(nLm) = lmAnchorW * lmEmbA;
                mapBtoA = nearestNeighborBlockedGEMM(Q_B, R_A, opts.numThreads);

                Eigen::MatrixXd Q_A(nVA, kCur + nLm), R_B(nVB, kCur + nLm);
                Q_A.leftCols(kCur).noalias() = PhiA_k * C_BA;
                Q_A.rightCols(nLm) = lmAnchorW * lmEmbA;
                R_B.leftCols(kCur) = PhiB_k;
                R_B.rightCols(nLm) = lmAnchorW * lmEmbB;
                mapAtoB = nearestNeighborBlockedGEMM(Q_A, R_B, opts.numThreads);
            }
            else
            {
                Eigen::MatrixXd Q_B = PhiB_k * C_AB;
                mapBtoA = nearestNeighborBlockedGEMM(Q_B, PhiA_k, opts.numThreads);

                Eigen::MatrixXd Q_A = PhiA_k * C_BA;
                mapAtoB = nearestNeighborBlockedGEMM(Q_A, PhiB_k, opts.numThreads);
            }

            // Project bidirectional pointwise maps onto dimension kNext
            const Eigen::MatrixXd PhiA_next = result.evecsA.leftCols(kNext);
            const Eigen::MatrixXd PhiB_next = result.evecsB.leftCols(kNext);

            Eigen::MatrixXd pulledAonB(nVB, kNext);
            for (Eigen::Index y = 0; y < nVB; ++y)
            {
                pulledAonB.row(y) = PhiA_next.row(static_cast<Eigen::Index>(mapBtoA[static_cast<size_t>(y)]));
            }
            Eigen::MatrixXd pulledBonA(nVA, kNext);
            for (Eigen::Index x = 0; x < nVA; ++x)
            {
                pulledBonA.row(x) = PhiB_next.row(static_cast<Eigen::Index>(mapAtoB[static_cast<size_t>(x)]));
            }

            const Eigen::MatrixXd C_AB_fwd = PhiB_next.transpose() * (massB.asDiagonal() * pulledAonB);
            const Eigen::MatrixXd C_BA_fwd = PhiA_next.transpose() * (massA.asDiagonal() * pulledBonA);

            // Symmetric averaging encourages bijectivity & orthogonality (C_BA ≈ C_AB^T)
            C_AB = 0.5 * (C_AB_fwd + C_BA_fwd.transpose());
            C_BA = 0.5 * (C_BA_fwd + C_AB_fwd.transpose());
        }

        // Final nearest-neighbor conversion at full resolution totalCols
        const Eigen::MatrixXd embB_in_A = result.evecsB * C_AB;
        const Eigen::MatrixXd embA_in_B = result.evecsA * C_BA;
        mapBtoA = nearestNeighborBlockedGEMM(embB_in_A, result.evecsA, opts.numThreads);
        mapAtoB = nearestNeighborBlockedGEMM(embA_in_B, result.evecsB, opts.numThreads);

        // Compute orientation preservation diagnostic score using orientation descriptors
        if (!orientA.empty())
        {
            double corrSum = 0.0;
            for (size_t o = 0; o < orientA.size(); ++o)
            {
                double num = 0.0, dA2 = 0.0, dB2 = 0.0;
                for (Eigen::Index x = 0; x < nVA; ++x)
                {
                    const double a = orientA[o](x);
                    const double b = orientB[o](static_cast<Eigen::Index>(mapAtoB[static_cast<size_t>(x)]));
                    num += massA(x) * a * b;
                    dA2 += massA(x) * a * a;
                    dB2 += massA(x) * b * b;
                }
                if (dA2 > 1e-14 && dB2 > 1e-14)
                {
                    corrSum += num / std::sqrt(dA2 * dB2);
                }
            }
            result.orientationScore = corrSum / static_cast<double>(orientA.size());
        }

        // Build geometry-central VertexData maps and target faces
        std::vector<Vertex> idxToVertA(static_cast<size_t>(nVA)), idxToVertB(static_cast<size_t>(nVB));
        for (Vertex v : meshA.vertices()) idxToVertA[geomA.vertexIndices[v]] = v;
        for (Vertex v : meshB.vertices()) idxToVertB[geomB.vertexIndices[v]] = v;

        result.vertexMapAtoB = VertexData<Vertex>(meshA);
        for (size_t iA = 0; iA < static_cast<size_t>(nVA); ++iA)
        {
            result.vertexMapAtoB[idxToVertA[iA]] = idxToVertB[mapAtoB[iA]];
        }
        result.vertexMapBtoA = VertexData<Vertex>(meshB);
        for (size_t iB = 0; iB < static_cast<size_t>(nVB); ++iB)
        {
            result.vertexMapBtoA[idxToVertB[iB]] = idxToVertA[mapBtoA[iB]];
        }

        result.targetFaceAtoB = vertexMapToBestTargetFaces(
            meshA, meshB, result.vertexMapAtoB, embA_in_B, result.evecsB, geomA.vertexIndices, geomB.vertexIndices);
        result.targetFaceBtoA = vertexMapToBestTargetFaces(
            meshB, meshA, result.vertexMapBtoA, embB_in_A, result.evecsA, geomB.vertexIndices, geomA.vertexIndices);

        result.embA_in_B = embA_in_B;
        result.embB_in_A = embB_in_A;
        result.C_AtoB = std::move(C_AB);
        result.C_BtoA = std::move(C_BA);

        const auto tFmap1 = std::chrono::high_resolution_clock::now();
        result.fmapZoomOutMs = std::chrono::duration<double, std::milli>(tFmap1 - tFmap0).count();

        if (opts.verbose)
        {
            std::cout << "[SpectralInit] kMax=" << kMax
                      << " | eigMs=" << result.spectralSolveMs
                      << " (res=" << result.maxEigResidualA << "," << result.maxEigResidualB << ")"
                      << " | fmapZoomOutMs=" << result.fmapZoomOutMs
                      << " | orientScore=" << result.orientationScore << std::endl;
        }

        return result;
    }

    namespace
    {
        // Compute unit area-weighted vertex normals directly from mesh connectivity & vertex positions.
        Eigen::MatrixXd computeVertexNormalsFromPos(ManifoldSurfaceMesh& mesh,
                                                    const VertexData<Vector3>& pos,
                                                    const VertexData<size_t>& vInd,
                                                    double& outMeanEdge)
        {
            const size_t nV = mesh.nVertices();
            Eigen::MatrixXd normals = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(nV), 3);
            for (Face f : mesh.faces())
            {
                Halfedge h0 = f.halfedge();
                Vertex v0 = h0.tailVertex();
                Vertex v1 = h0.next().tailVertex();
                Vertex v2 = h0.next().next().tailVertex();
                Vector3 p0 = pos[v0], p1 = pos[v1], p2 = pos[v2];
                Vector3 fn = cross(p1 - p0, p2 - p0); // magnitude = 2 * area
                const Eigen::RowVector3d fnRow(fn.x, fn.y, fn.z);
                normals.row(static_cast<Eigen::Index>(vInd[v0])) += fnRow;
                normals.row(static_cast<Eigen::Index>(vInd[v1])) += fnRow;
                normals.row(static_cast<Eigen::Index>(vInd[v2])) += fnRow;
            }
            for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(nV); ++i)
            {
                const double nrm = normals.row(i).norm();
                if (nrm > 1e-14) normals.row(i) /= nrm;
                else normals.row(i) = Eigen::RowVector3d(0.0, 0.0, 1.0);
            }

            double eSum = 0.0;
            size_t eCnt = 0;
            for (Edge e : mesh.edges())
            {
                eSum += (pos[e.firstVertex()] - pos[e.secondVertex()]).norm();
                ++eCnt;
            }
            outMeanEdge = (eCnt > 0) ? (eSum / static_cast<double>(eCnt)) : 1.0;
            return normals;
        }

        // Normal-aware nearest neighbor search: argmin_r ||Q(q) - R(r)||^2 + normalPen * max(0, 0.25 - dot(NQ(q), NR(r)))
        std::vector<size_t> nearestNeighborNormalAware(const Eigen::MatrixXd& Q,
                                                       const Eigen::MatrixXd& NQ,
                                                       const Eigen::MatrixXd& R,
                                                       const Eigen::MatrixXd& NR,
                                                       double normalPenScale,
                                                       int numThreads)
        {
            const Eigen::Index nQ = Q.rows();
            const Eigen::Index nR = R.rows();
            std::vector<size_t> nn(static_cast<size_t>(nQ), 0);
            if (nQ == 0 || nR == 0) return nn;

            const Eigen::VectorXd qNorm2 = Q.rowwise().squaredNorm();
            const Eigen::VectorXd rNorm2 = R.rowwise().squaredNorm();
            const Eigen::MatrixXd R_T = R.transpose();
            const Eigen::MatrixXd NR_T = NR.transpose();

            constexpr size_t kQBlock = 128;
            parallelForRange(
                0,
                static_cast<size_t>(nQ),
                numThreads,
                [&](size_t /*tid*/, size_t qBegin, size_t qEnd) {
                    Eigen::MatrixXd dist2Blk;
                    Eigen::MatrixXd ndotBlk;
                    for (size_t q0 = qBegin; q0 < qEnd; q0 += kQBlock)
                    {
                        const Eigen::Index qStart = static_cast<Eigen::Index>(q0);
                        const Eigen::Index qLen = static_cast<Eigen::Index>(std::min(kQBlock, qEnd - q0));
                        dist2Blk.resize(qLen, nR);
                        dist2Blk.noalias() = (-2.0) * (Q.middleRows(qStart, qLen) * R_T);
                        dist2Blk.colwise() += qNorm2.segment(qStart, qLen);
                        dist2Blk.rowwise() += rNorm2.transpose();

                        if (normalPenScale > 0.0)
                        {
                            ndotBlk.resize(qLen, nR);
                            ndotBlk.noalias() = NQ.middleRows(qStart, qLen) * NR_T;
                            dist2Blk.array() += normalPenScale * (0.25 - ndotBlk.array()).max(0.0);
                        }

                        for (Eigen::Index i = 0; i < qLen; ++i)
                        {
                            Eigen::Index bestCol = 0;
                            dist2Blk.row(i).minCoeff(&bestCol);
                            nn[q0 + static_cast<size_t>(i)] = static_cast<size_t>(bestCol);
                        }
                    }
                },
                32);
            return nn;
        }

        // Rotation angle in degrees, in [0, 180], of a rotation matrix. The atan2 form stays
        // finite and accurate at R ~ I and at 180 degrees, where acos((trace - 1) / 2) is
        // ill-conditioned and can receive an argument just outside [-1, 1].
        double rotationAngleDeg(const Eigen::Matrix3d& R)
        {
            const Eigen::Vector3d twoSinAxis(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));
            const double sinAngle = 0.5 * twoSinAxis.norm();
            const double cosAngle = 0.5 * (R.trace() - 1.0);
            return std::atan2(sinAngle, cosAngle) * (180.0 / 3.14159265358979323846);
        }
    } // namespace

    ProcrustesInitResult computeProcrustesInitialization(
        ManifoldSurfaceMesh& meshA,
        const VertexData<Vector3>& posA,
        ManifoldSurfaceMesh& meshB,
        const VertexData<Vector3>& posB,
        const std::vector<Landmark>& landmarks,
        int icpIterations,
        int numThreads,
        VertexPositionGeometry* extGeomA,
        VertexPositionGeometry* extGeomB,
        const ProcrustesInitOptions& opts)
    {
        ProcrustesInitResult res;
        VertexData<size_t> vIndA = meshA.getVertexIndices();
        VertexData<size_t> vIndB = meshB.getVertexIndices();

        const size_t nVA = meshA.nVertices();
        const size_t nVB = meshB.nVertices();

        std::vector<Vertex> vertsA(nVA), vertsB(nVB);
        Eigen::MatrixXd PA(static_cast<Eigen::Index>(nVA), 3);
        Eigen::MatrixXd PB(static_cast<Eigen::Index>(nVB), 3);

        for (Vertex v : meshA.vertices())
        {
            const size_t i = vIndA[v];
            vertsA[i] = v;
            const Vector3 p = posA[v];
            PA(static_cast<Eigen::Index>(i), 0) = p.x;
            PA(static_cast<Eigen::Index>(i), 1) = p.y;
            PA(static_cast<Eigen::Index>(i), 2) = p.z;
        }
        for (Vertex v : meshB.vertices())
        {
            const size_t i = vIndB[v];
            vertsB[i] = v;
            const Vector3 p = posB[v];
            PB(static_cast<Eigen::Index>(i), 0) = p.x;
            PB(static_cast<Eigen::Index>(i), 1) = p.y;
            PB(static_cast<Eigen::Index>(i), 2) = p.z;
        }

        double meanEdgeA = 1.0, meanEdgeB = 1.0;
        Eigen::MatrixXd NA, NB;
        if (extGeomA != nullptr && extGeomA->mesh.nVertices() == nVA)
        {
            extGeomA->requireVertexNormals();
            extGeomA->requireMeshLengthScale();
            meanEdgeA = extGeomA->meshLengthScale;
            NA.resize(static_cast<Eigen::Index>(nVA), 3);
            for (Vertex v : extGeomA->mesh.vertices())
            {
                Vector3 n = extGeomA->vertexNormals[v];
                const double nl = n.norm();
                if (nl > 1e-12) n /= nl;
                else n = Vector3{0.0, 0.0, 1.0};
                NA.row(static_cast<Eigen::Index>(v.getIndex())) = Eigen::RowVector3d(n.x, n.y, n.z);
            }
        }
        else
        {
            NA = computeVertexNormalsFromPos(meshA, posA, vIndA, meanEdgeA);
        }

        if (extGeomB != nullptr && extGeomB->mesh.nVertices() == nVB)
        {
            extGeomB->requireVertexNormals();
            extGeomB->requireMeshLengthScale();
            meanEdgeB = extGeomB->meshLengthScale;
            NB.resize(static_cast<Eigen::Index>(nVB), 3);
            for (Vertex v : extGeomB->mesh.vertices())
            {
                Vector3 n = extGeomB->vertexNormals[v];
                const double nl = n.norm();
                if (nl > 1e-12) n /= nl;
                else n = Vector3{0.0, 0.0, 1.0};
                NB.row(static_cast<Eigen::Index>(v.getIndex())) = Eigen::RowVector3d(n.x, n.y, n.z);
            }
        }
        else
        {
            NB = computeVertexNormalsFromPos(meshB, posB, vIndB, meanEdgeB);
        }

        // Extract landmark centroids (works for both point landmarks and curve landmarks)
        std::vector<Eigen::Vector3d> lmA, lmB;
        auto interpSafe = [](const SurfacePoint& sp, ManifoldSurfaceMesh& mesh, const VertexData<Vector3>& pos) -> Vector3 {
            if (sp.type == SurfacePointType::Vertex)
            {
                return pos[mesh.vertex(sp.vertex.getIndex())];
            }
            return sp.interpolate(pos);
        };
        for (const Landmark& lm : landmarks)
        {
            if (lm.pt_A.empty() || lm.pt_B.empty()) continue;
            Vector3 cA{0.0, 0.0, 0.0}, cB{0.0, 0.0, 0.0};
            for (const SurfacePoint& sp : lm.pt_A) cA += interpSafe(sp, meshA, posA);
            for (const SurfacePoint& sp : lm.pt_B) cB += interpSafe(sp, meshB, posB);
            cA /= static_cast<double>(lm.pt_A.size());
            cB /= static_cast<double>(lm.pt_B.size());
            lmA.emplace_back(cA.x, cA.y, cA.z);
            lmB.emplace_back(cB.x, cB.y, cB.z);
        }

        const Eigen::Vector3d muB = PB.colwise().mean().transpose();
        const double varB = std::max(1e-12, (PB.rowwise() - muB.transpose()).squaredNorm() / static_cast<double>(std::max<size_t>(1, nVB)));
        const double candNormalW = 0.05 * varB;

        // Pose costs below this are numerical zero (an RMS residual of about 3e-5 of B's RMS radius).
        // The tie and mirror tests use it so that two rounding-level costs, as on an exact copy of a
        // symmetric shape, compare as equal instead of by their rounding noise.
        const double poseCostFloor = 1e-9 * varB;

        // Helper: symmetric bidirectional Chamfer + normal-consistency cost for a candidate (s, R, t)
        auto evaluatePoseCost = [&](double sCand, const Eigen::Matrix3d& RCand, const Eigen::Vector3d& tCand) -> double {
            Eigen::MatrixXd PA_t = (sCand * (PA * RCand.transpose())).rowwise() + tCand.transpose();
            Eigen::MatrixXd NA_t = NA * RCand.transpose();
            auto nnAB = nearestNeighborBlockedGEMM(PA_t, PB, numThreads);
            auto nnBA = nearestNeighborBlockedGEMM(PB, PA_t, numThreads);

            double costAB = 0.0;
            for (size_t i = 0; i < nVA; ++i)
            {
                const Eigen::Index ii = static_cast<Eigen::Index>(i);
                const Eigen::Index jj = static_cast<Eigen::Index>(nnAB[i]);
                costAB += (PA_t.row(ii) - PB.row(jj)).squaredNorm();
                const double nd = NA_t.row(ii).dot(NB.row(jj));
                costAB += candNormalW * std::max(0.0, 0.5 - nd);
            }
            costAB /= static_cast<double>(std::max<size_t>(1, nVA));

            double costBA = 0.0;
            for (size_t j = 0; j < nVB; ++j)
            {
                const Eigen::Index jj = static_cast<Eigen::Index>(j);
                const Eigen::Index ii = static_cast<Eigen::Index>(nnBA[j]);
                costBA += (PB.row(jj) - PA_t.row(ii)).squaredNorm();
                const double nd = NB.row(jj).dot(NA_t.row(ii));
                costBA += candNormalW * std::max(0.0, 0.5 - nd);
            }
            costBA /= static_cast<double>(std::max<size_t>(1, nVB));

            double cost = 0.5 * (costAB + costBA);
            for (size_t l = 0; l < lmA.size(); ++l)
            {
                cost += 10.0 * (sCand * (RCand * lmA[l]) + tCand - lmB[l]).squaredNorm();
            }
            return cost;
        };

        // Helper: run k iterations of bidirectional normal-aware trimmed Similarity-ICP
        auto runICP = [&](double& sIO, Eigen::Matrix3d& RIO, Eigen::Vector3d& tIO, int maxIters) {
            Eigen::MatrixXd PA_cur(static_cast<Eigen::Index>(nVA), 3);
            Eigen::MatrixXd NA_cur(static_cast<Eigen::Index>(nVA), 3);
            for (int it = 0; it < maxIters; ++it)
            {
                PA_cur = (sIO * (PA * RIO.transpose())).rowwise() + tIO.transpose();
                NA_cur = NA * RIO.transpose();
                auto nnAB = nearestNeighborBlockedGEMM(PA_cur, PB, numThreads);
                auto nnBA = nearestNeighborBlockedGEMM(PB, PA_cur, numThreads);

                std::vector<double> d2AB(nVA), d2BA(nVB);
                for (size_t i = 0; i < nVA; ++i)
                {
                    d2AB[i] = (PA_cur.row(static_cast<Eigen::Index>(i)) -
                               PB.row(static_cast<Eigen::Index>(nnAB[i]))).squaredNorm();
                }
                for (size_t j = 0; j < nVB; ++j)
                {
                    d2BA[j] = (PB.row(static_cast<Eigen::Index>(j)) -
                               PA_cur.row(static_cast<Eigen::Index>(nnBA[j]))).squaredNorm();
                }

                std::vector<double> d2Sorted = d2AB;
                std::nth_element(d2Sorted.begin(), d2Sorted.begin() + static_cast<std::ptrdiff_t>(nVA / 2), d2Sorted.end());
                const double cutoffAB = std::max(4.0 * d2Sorted[nVA / 2], 1e-12);

                std::vector<double> d2SortedB = d2BA;
                std::nth_element(d2SortedB.begin(), d2SortedB.begin() + static_cast<std::ptrdiff_t>(nVB / 2), d2SortedB.end());
                const double cutoffBA = std::max(4.0 * d2SortedB[nVB / 2], 1e-12);

                std::vector<Eigen::Vector3d> srcPts, dstPts;
                std::vector<double> wts;
                srcPts.reserve(nVA + nVB + lmA.size());
                dstPts.reserve(nVA + nVB + lmA.size());
                wts.reserve(nVA + nVB + lmA.size());

                // First pass with normal consistency filter; fall back without normal filter if too few pairs
                auto gatherPairs = [&](bool filterNormals) {
                    srcPts.clear();
                    dstPts.clear();
                    wts.clear();
                    for (size_t i = 0; i < nVA; ++i)
                    {
                        if (d2AB[i] > cutoffAB) continue;
                        const Eigen::Index ii = static_cast<Eigen::Index>(i);
                        const Eigen::Index jj = static_cast<Eigen::Index>(nnAB[i]);
                        if (filterNormals && NA_cur.row(ii).dot(NB.row(jj)) < 0.1) continue;
                        srcPts.push_back(PA.row(ii).transpose());
                        dstPts.push_back(PB.row(jj).transpose());
                        wts.push_back(1.0);
                    }
                    for (size_t j = 0; j < nVB; ++j)
                    {
                        if (d2BA[j] > cutoffBA) continue;
                        const Eigen::Index jj = static_cast<Eigen::Index>(j);
                        const Eigen::Index ii = static_cast<Eigen::Index>(nnBA[j]);
                        if (filterNormals && NB.row(jj).dot(NA_cur.row(ii)) < 0.1) continue;
                        srcPts.push_back(PA.row(ii).transpose());
                        dstPts.push_back(PB.row(jj).transpose());
                        wts.push_back(1.0);
                    }
                };
                gatherPairs(true);
                if (srcPts.size() < std::max<size_t>(16, (nVA + nVB) / 5))
                {
                    gatherPairs(false);
                }

                const double lmW = std::max(5.0, 0.05 * static_cast<double>(srcPts.size()));
                for (size_t l = 0; l < lmA.size(); ++l)
                {
                    srcPts.push_back(lmA[l]);
                    dstPts.push_back(lmB[l]);
                    wts.push_back(lmW);
                }

                double newScale = sIO;
                Eigen::Matrix3d newR = RIO;
                Eigen::Vector3d newT = tIO;
                solveUmeyamaSimilarity(srcPts, dstPts, wts, newScale, newR, newT);

                const double delta = (newR - RIO).norm() + std::abs(newScale - sIO) / std::max(1e-12, sIO);
                sIO = newScale;
                RIO = newR;
                tIO = newT;
                if (delta < 1e-6) break;
            }
        };

        double scale = 1.0;
        Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
        Eigen::Vector3d t = Eigen::Vector3d::Zero();

        if (lmA.size() >= 3)
        {
            // Direct Umeyama Similarity-Procrustes from landmarks
            solveUmeyamaSimilarity(lmA, lmB, {}, scale, R, t);
        }
        else
        {
            // PCA principal-axes alignment across proper SO(3) sign flips (plus 90-degree / octahedral
            // rotations when principal moments are close within 25%) + quick ICP disambiguation.
            const Eigen::Vector3d muA = PA.colwise().mean().transpose();
            Eigen::MatrixXd cA = PA.rowwise() - muA.transpose();
            Eigen::MatrixXd cB = PB.rowwise() - muB.transpose();

            const double rmsA = std::sqrt(cA.squaredNorm() / static_cast<double>(std::max<size_t>(1, nVA)));
            const double rmsB = std::sqrt(cB.squaredNorm() / static_cast<double>(std::max<size_t>(1, nVB)));
            const double s0 = (rmsA > 1e-12) ? (rmsB / rmsA) : 1.0;

            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> esA((cA.transpose() * cA) / static_cast<double>(nVA));
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> esB((cB.transpose() * cB) / static_cast<double>(nVB));
            Eigen::Vector3d evA = esA.eigenvalues();
            Eigen::Vector3d evB = esB.eigenvalues();
            Eigen::Matrix3d VA = esA.eigenvectors();
            Eigen::Matrix3d VB = esB.eigenvectors();
            if (VA.determinant() < 0.0) VA.col(0) *= -1.0;
            if (VB.determinant() < 0.0) VB.col(0) *= -1.0;

            const bool nearDegA = (evA(1) > 0.75 * std::max(1e-12, evA(2))) ||
                                  (evA(0) > 0.75 * std::max(1e-12, evA(1)));
            const bool nearDegB = (evB(1) > 0.75 * std::max(1e-12, evB(2))) ||
                                  (evB(0) > 0.75 * std::max(1e-12, evB(1)));

            std::vector<Eigen::Matrix3d> candRs;
            if (!nearDegA && !nearDegB)
            {
                const double signs[4][3] = {
                    {1.0, 1.0, 1.0}, {1.0, -1.0, -1.0}, {-1.0, 1.0, -1.0}, {-1.0, -1.0, 1.0}
                };
                candRs.reserve(4);
                for (int f = 0; f < 4; ++f)
                {
                    Eigen::Matrix3d D = Eigen::Vector3d(signs[f][0], signs[f][1], signs[f][2]).asDiagonal();
                    candRs.push_back(VB * D * VA.transpose());
                }
            }
            else
            {
                // All 24 proper octahedral signed permutation matrices in SO(3)
                candRs.reserve(24);
                const int perms[6][3] = {{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
                for (int p = 0; p < 6; ++p)
                {
                    for (int s0i : {-1, 1})
                    {
                        for (int s1i : {-1, 1})
                        {
                            for (int s2i : {-1, 1})
                            {
                                Eigen::Matrix3d P = Eigen::Matrix3d::Zero();
                                P(perms[p][0], 0) = static_cast<double>(s0i);
                                P(perms[p][1], 1) = static_cast<double>(s1i);
                                P(perms[p][2], 2) = static_cast<double>(s2i);
                                if (P.determinant() > 0.5)
                                {
                                    candRs.push_back(VB * P * VA.transpose());
                                }
                            }
                        }
                    }
                }
            }

            struct PoseCand
            {
                double cost;
                double s;
                Eigen::Matrix3d R;
                Eigen::Vector3d t;
            };
            std::vector<PoseCand> scored;
            scored.reserve(candRs.size());
            for (const Eigen::Matrix3d& candR : candRs)
            {
                const Eigen::Vector3d candT = muB - s0 * (candR * muA);
                const double c = evaluatePoseCost(s0, candR, candT);
                scored.push_back(PoseCand{c, s0, candR, candT});
            }
            std::sort(scored.begin(), scored.end(), [](const PoseCand& a, const PoseCand& b) {
                return a.cost < b.cost;
            });

            // Pose ambiguity: count the proper candidates whose cost, as scored above (before any
            // ICP), is within poseTieRelTol of the best. The list is sorted, so they form a prefix.
            auto withinTieTol = [&](double cost, double best) {
                return cost <= best + opts.poseTieRelTol * std::max(best, poseCostFloor);
            };
            size_t nTied = 1;
            if (opts.poseTieRelTol > 0.0 && !scored.empty() && std::isfinite(scored[0].cost))
            {
                while (nTied < scored.size() && withinTieTol(scored[nTied].cost, scored[0].cost)) ++nTied;
            }
            const bool poseTied = (nTied > 1);
            if (poseTied)
            {
                // Least motion first among the tied candidates, so the smallest rotations are the ones
                // refined below. With a single clear winner the order from std::sort is left as it is.
                std::stable_sort(scored.begin(), scored.begin() + static_cast<std::ptrdiff_t>(nTied),
                                 [](const PoseCand& a, const PoseCand& b) {
                                     return rotationAngleDeg(a.R) < rotationAngleDeg(b.R);
                                 });
            }

            // Quick 6-iter ICP on top 4 candidates to resolve any PCA axis tilt between anatomical subjects
            const size_t nRefine = std::min<size_t>(4, scored.size());
            double bestPostCost = std::numeric_limits<double>::infinity();
            std::vector<PoseCand> refined; // refined poses; only consulted when poseTied
            refined.reserve(nRefine);
            for (size_t k = 0; k < nRefine; ++k)
            {
                double sc = scored[k].s;
                Eigen::Matrix3d Rc = scored[k].R;
                Eigen::Vector3d tc = scored[k].t;
                runICP(sc, Rc, tc, 6);
                const double postCost = evaluatePoseCost(sc, Rc, tc);
                refined.push_back(PoseCand{postCost, sc, Rc, tc});
                if (postCost < bestPostCost)
                {
                    bestPostCost = postCost;
                    scale = sc;
                    R = Rc;
                    t = tc;
                }
            }

            if (poseTied && std::isfinite(bestPostCost))
            {
                // Among the refined candidates that are still within tolerance of the best refined
                // cost, take the smallest rotation. One that refinement separated from the best by
                // more than the tolerance loses on cost, as it did before.
                double leastAngle = std::numeric_limits<double>::infinity();
                for (const PoseCand& cand : refined)
                {
                    if (!withinTieTol(cand.cost, bestPostCost)) continue;
                    const double angle = rotationAngleDeg(cand.R);
                    if (angle < leastAngle)
                    {
                        leastAngle = angle;
                        scale = cand.s;
                        R = cand.R;
                        t = cand.t;
                    }
                }
            }

            if (std::isfinite(bestPostCost)) res.bestProperPoseCost = bestPostCost;
            res.nearTiedProperPoses = static_cast<int>(nTied);
            res.poseAmbiguous = poseTied;

            if (opts.detectMirror)
            {
                // Mirror detector. The reflected candidates are M = VB * P * VA^T with det(P) = -1.
                // The cost and ICP helpers above only produce proper rotations, so the source is
                // reflected instead (x -> -x, written F) and the proper rotations M * F are searched
                // on it: M * p == (M * F) * (F * p). The helpers run unchanged and the reflected
                // candidates get the same pipeline as the proper ones (score all, keep the best
                // four, 6 ICP iterations each). Nothing computed here is written to scale / R / t.
                Eigen::Matrix3d reflectX = Eigen::Matrix3d::Identity();
                reflectX(0, 0) = -1.0;

                std::vector<Eigen::Matrix3d> mirrorRs;
                if (!nearDegA && !nearDegB)
                {
                    const double mirrorSigns[4][3] = {
                        {-1.0, 1.0, 1.0}, {1.0, -1.0, 1.0}, {1.0, 1.0, -1.0}, {-1.0, -1.0, -1.0}
                    };
                    mirrorRs.reserve(4);
                    for (int f = 0; f < 4; ++f)
                    {
                        Eigen::Matrix3d D =
                            Eigen::Vector3d(mirrorSigns[f][0], mirrorSigns[f][1], mirrorSigns[f][2]).asDiagonal();
                        mirrorRs.push_back(VB * D * VA.transpose() * reflectX);
                    }
                }
                else
                {
                    // The 24 improper signed permutation matrices (the other coset of the octahedral group)
                    mirrorRs.reserve(24);
                    const int perms[6][3] = {{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
                    for (int p = 0; p < 6; ++p)
                    {
                        for (int s0i : {-1, 1})
                        {
                            for (int s1i : {-1, 1})
                            {
                                for (int s2i : {-1, 1})
                                {
                                    Eigen::Matrix3d P = Eigen::Matrix3d::Zero();
                                    P(perms[p][0], 0) = static_cast<double>(s0i);
                                    P(perms[p][1], 1) = static_cast<double>(s1i);
                                    P(perms[p][2], 2) = static_cast<double>(s2i);
                                    if (P.determinant() < -0.5)
                                    {
                                        mirrorRs.push_back(VB * P * VA.transpose() * reflectX);
                                    }
                                }
                            }
                        }
                    }
                }

                const Eigen::Vector3d muAReflected(-muA(0), muA(1), muA(2));
                double bestMirrorPostCost = std::numeric_limits<double>::infinity();
                {
                    // Reflects PA / NA / lmA in place for this scope only. Multiplying by -1 is exact,
                    // so leaving the scope restores them bit for bit before the final ICP reads them.
                    struct ScopedReflectX
                    {
                        Eigen::MatrixXd& P;
                        Eigen::MatrixXd& N;
                        std::vector<Eigen::Vector3d>& lm;
                        ScopedReflectX(Eigen::MatrixXd& P_, Eigen::MatrixXd& N_, std::vector<Eigen::Vector3d>& lm_)
                            : P(P_), N(N_), lm(lm_)
                        {
                            flip();
                        }
                        ~ScopedReflectX() { flip(); }
                        ScopedReflectX(const ScopedReflectX&) = delete;
                        ScopedReflectX& operator=(const ScopedReflectX&) = delete;
                        void flip()
                        {
                            P.col(0) *= -1.0;
                            N.col(0) *= -1.0;
                            for (Eigen::Vector3d& q : lm) q(0) *= -1.0;
                        }
                    };
                    ScopedReflectX reflectedSource(PA, NA, lmA);

                    std::vector<PoseCand> mirrorScored;
                    mirrorScored.reserve(mirrorRs.size());
                    for (const Eigen::Matrix3d& candR : mirrorRs)
                    {
                        const Eigen::Vector3d candT = muB - s0 * (candR * muAReflected);
                        const double c = evaluatePoseCost(s0, candR, candT);
                        mirrorScored.push_back(PoseCand{c, s0, candR, candT});
                    }
                    std::sort(mirrorScored.begin(), mirrorScored.end(), [](const PoseCand& a, const PoseCand& b) {
                        return a.cost < b.cost;
                    });

                    const size_t nMirrorRefine = std::min<size_t>(4, mirrorScored.size());
                    for (size_t k = 0; k < nMirrorRefine; ++k)
                    {
                        double sc = mirrorScored[k].s;
                        Eigen::Matrix3d Rc = mirrorScored[k].R;
                        Eigen::Vector3d tc = mirrorScored[k].t;
                        runICP(sc, Rc, tc, 6);
                        const double postCost = evaluatePoseCost(sc, Rc, tc);
                        if (postCost < bestMirrorPostCost) bestMirrorPostCost = postCost;
                    }
                }

                if (std::isfinite(bestMirrorPostCost)) res.bestImproperPoseCost = bestMirrorPostCost;
                // The floor keeps two rounding-level costs (an exact copy of a shape that has a
                // mirror plane) from being compared by their rounding noise.
                res.mirrorSuspected = std::isfinite(bestPostCost) && std::isfinite(bestMirrorPostCost) &&
                                      bestPostCost > poseCostFloor &&
                                      bestMirrorPostCost < opts.mirrorDetectRatio * bestPostCost;
            }
        }

        // Full Similarity-ICP refinement
        runICP(scale, R, t, icpIterations);

        Eigen::MatrixXd PA_cur = (scale * (PA * R.transpose())).rowwise() + t.transpose();
        Eigen::MatrixXd NA_cur = NA * R.transpose();

        // Normal-aware final nearest-neighbor extraction (prevents thin-wall jumping on cortical bone sheets!)
        const double normPenAB = 2.5 * meanEdgeB * meanEdgeB;
        const double normPenBA = 2.5 * (scale * meanEdgeA) * (scale * meanEdgeA);
        auto nnAB = nearestNeighborNormalAware(PA_cur, NA_cur, PB, NB, normPenAB, numThreads);
        auto nnBA = nearestNeighborNormalAware(PB, NB, PA_cur, NA_cur, normPenBA, numThreads);

        double sumD2 = 0.0;
        res.alignedPosA = VertexData<Vector3>(meshA);
        res.vertexMapAtoB = VertexData<Vertex>(meshA);
        for (size_t i = 0; i < nVA; ++i)
        {
            const Eigen::RowVector3d p = PA_cur.row(static_cast<Eigen::Index>(i));
            res.alignedPosA[vertsA[i]] = Vector3{p(0), p(1), p(2)};
            res.vertexMapAtoB[vertsA[i]] = vertsB[nnAB[i]];
            sumD2 += (p - PB.row(static_cast<Eigen::Index>(nnAB[i]))).squaredNorm();
        }
        res.rmsSurfaceErr = std::sqrt(sumD2 / static_cast<double>(std::max<size_t>(1, nVA)));

        res.vertexMapBtoA = VertexData<Vertex>(meshB);
        for (size_t j = 0; j < nVB; ++j)
        {
            res.vertexMapBtoA[vertsB[j]] = vertsA[nnBA[j]];
        }

        res.targetFaceAtoB = vertexMapToBestTargetFaces(
            meshA, meshB, res.vertexMapAtoB, PA_cur, PB, vIndA, vIndB);
        res.targetFaceBtoA = vertexMapToBestTargetFaces(
            meshB, meshA, res.vertexMapBtoA, PB, PA_cur, vIndB, vIndA);

        res.scale = scale;
        res.rotation = R;
        res.translation = t;
        res.chosenRotationAngleDeg = rotationAngleDeg(R);
        return res;
    }

    void refineVertexMapLocalSimilarity(
        ManifoldSurfaceMesh& intrMeshA,
        IntrinsicGeometryInterface& intrGeomA,
        ManifoldSurfaceMesh& intrMeshB,
        IntrinsicGeometryInterface& intrGeomB,
        VertexPositionGeometry& extGeomA,
        VertexPositionGeometry& extGeomB,
        VertexData<Vertex>& inOutVMapAtoB,
        VertexData<Vertex>& inOutVMapBtoA,
        VertexData<Face>& outTargetFaceAtoB,
        VertexData<Face>& outTargetFaceBtoA,
        int kRings,
        int numThreads)
    {
        SurfaceMesh& extMeshA = extGeomA.mesh;
        SurfaceMesh& extMeshB = extGeomB.mesh;
        const size_t nVA = intrMeshA.nVertices();
        const size_t nVB = intrMeshB.nVertices();
        if (nVA == 0 || nVB == 0 ||
            extMeshA.nVertices() != nVA || extMeshB.nVertices() != nVB)
        {
            return;
        }

        intrGeomA.requireVertexIndices();
        intrGeomB.requireVertexIndices();
        extGeomA.requireVertexNormals();
        extGeomB.requireVertexNormals();
        extGeomA.requireMeshLengthScale();
        extGeomB.requireMeshLengthScale();

        // Build contiguous vertex arrays and adjacency lists on the extrinsic meshes
        auto buildExtArrays = [](SurfaceMesh& extMesh,
                                 VertexPositionGeometry& extGeom,
                                 std::vector<Eigen::Vector3d>& pos,
                                 std::vector<Eigen::Vector3d>& norm,
                                 Eigen::MatrixXd& posMat,
                                 std::vector<std::vector<size_t>>& adj) {
            const size_t nV = extMesh.nVertices();
            pos.resize(nV);
            norm.resize(nV);
            posMat.resize(static_cast<Eigen::Index>(nV), 3);
            adj.assign(nV, {});
            for (Vertex v : extMesh.vertices())
            {
                const size_t idx = v.getIndex();
                const Vector3 p = extGeom.vertexPositions[v];
                Vector3 n = extGeom.vertexNormals[v];
                const double nLen = n.norm();
                if (nLen > 1e-12) n /= nLen;
                else n = Vector3{0.0, 0.0, 1.0};

                pos[idx] = Eigen::Vector3d(p.x, p.y, p.z);
                norm[idx] = Eigen::Vector3d(n.x, n.y, n.z);
                posMat.row(static_cast<Eigen::Index>(idx)) = pos[idx].transpose();

                for (Vertex nb : v.adjacentVertices())
                {
                    adj[idx].push_back(nb.getIndex());
                }
            }
        };

        std::vector<Eigen::Vector3d> posA, normA, posB, normB;
        Eigen::MatrixXd posMatA, posMatB;
        std::vector<std::vector<size_t>> adjA, adjB;
        buildExtArrays(extMeshA, extGeomA, posA, normA, posMatA, adjA);
        buildExtArrays(extMeshB, extGeomB, posB, normB, posMatB, adjB);

        std::vector<Vertex> intrVertsA(nVA), intrVertsB(nVB);
        for (Vertex v : intrMeshA.vertices()) intrVertsA[intrGeomA.vertexIndices[v]] = v;
        for (Vertex v : intrMeshB.vertices()) intrVertsB[intrGeomB.vertexIndices[v]] = v;

        // Extract initial index-based maps
        std::vector<size_t> initAB(nVA), initBA(nVB);
        for (size_t i = 0; i < nVA; ++i) initAB[i] = intrGeomB.vertexIndices[inOutVMapAtoB[intrVertsA[i]]];
        for (size_t j = 0; j < nVB; ++j) initBA[j] = intrGeomA.vertexIndices[inOutVMapBtoA[intrVertsB[j]]];

        auto refineOneDirection = [&](const std::vector<Eigen::Vector3d>& srcPos,
                                      const std::vector<Eigen::Vector3d>& srcNorm,
                                      const std::vector<std::vector<size_t>>& srcAdj,
                                      const std::vector<Eigen::Vector3d>& dstPos,
                                      const std::vector<Eigen::Vector3d>& dstNorm,
                                      double dstMeanEdgeLen,
                                      int passRings,
                                      const std::vector<size_t>& initMap,
                                      std::vector<size_t>& outMap,
                                      Eigen::MatrixXd& outMappedPos) {
            const size_t nS = srcPos.size();
            const size_t nD = dstPos.size();
            outMap.resize(nS);
            outMappedPos.resize(static_cast<Eigen::Index>(nS), 3);

            const double normalPenScale = 2.5 * dstMeanEdgeLen * dstMeanEdgeLen;
            const int rings = std::max(2, passRings);

            parallelForRange(
                0, nS, numThreads,
                [&](size_t /*tid*/, size_t iBegin, size_t iEnd) {
                    std::vector<int> vis(nS, 0);
                    int stamp = 0;
                    std::vector<size_t> queue;
                    queue.reserve(128);
                    std::vector<Eigen::Vector3d> P, Q, P2, Q2;
                    std::vector<double> W, W2;
                    std::vector<std::pair<double, size_t>> errs;

                    for (size_t i = iBegin; i < iEnd; ++i)
                    {
                        ++stamp;
                        queue.clear();
                        queue.push_back(i);
                        vis[i] = stamp;
                        size_t head = 0;
                        for (int r = 0; r < rings; ++r)
                        {
                            const size_t levelEnd = queue.size();
                            while (head < levelEnd)
                            {
                                const size_t u = queue[head++];
                                for (size_t nb : srcAdj[u])
                                {
                                    if (vis[nb] != stamp)
                                    {
                                        vis[nb] = stamp;
                                        queue.push_back(nb);
                                    }
                                }
                            }
                        }

                        const size_t m = queue.size();
                        if (m < 6)
                        {
                            outMap[i] = initMap[i];
                            outMappedPos.row(static_cast<Eigen::Index>(i)) = dstPos[initMap[i]].transpose();
                            continue;
                        }

                        P.resize(m);
                        Q.resize(m);
                        W.assign(m, 1.0);
                        for (size_t k = 0; k < m; ++k)
                        {
                            P[k] = srcPos[queue[k]];
                            const size_t dj = initMap[queue[k]];
                            Q[k] = dstPos[dj];
                        }

                        double sLoc = 1.0;
                        Eigen::Matrix3d RLoc = Eigen::Matrix3d::Identity();
                        Eigen::Vector3d tLoc = Eigen::Vector3d::Zero();
                        solveUmeyamaSimilarity(P, Q, W, sLoc, RLoc, tLoc);

                        // Trim worst 25% outliers and refit local similarity
                        errs.resize(m);
                        for (size_t k = 0; k < m; ++k)
                        {
                            const Eigen::Vector3d qHat = sLoc * (RLoc * P[k]) + tLoc;
                            errs[k] = {(qHat - Q[k]).squaredNorm(), k};
                        }
                        const size_t keep = std::max<size_t>(6, (m * 3) / 4);
                        std::nth_element(errs.begin(), errs.begin() + static_cast<std::ptrdiff_t>(keep), errs.end());

                        P2.resize(keep);
                        Q2.resize(keep);
                        W2.assign(keep, 1.0);
                        for (size_t k = 0; k < keep; ++k)
                        {
                            P2[k] = P[errs[k].second];
                            Q2[k] = Q[errs[k].second];
                        }
                        solveUmeyamaSimilarity(P2, Q2, W2, sLoc, RLoc, tLoc);

                        const Eigen::Vector3d pMap = sLoc * (RLoc * srcPos[i]) + tLoc;
                        const Eigen::Vector3d nMap = (RLoc * srcNorm[i]).normalized();

                        const bool validFit = std::isfinite(sLoc) && (sLoc > 1e-6) &&
                                              pMap.allFinite() && nMap.allFinite();
                        if (!validFit)
                        {
                            outMap[i] = initMap[i];
                            outMappedPos.row(static_cast<Eigen::Index>(i)) = dstPos[initMap[i]].transpose();
                            continue;
                        }

                        size_t bestJ = initMap[i];
                        double bestScore = std::numeric_limits<double>::infinity();
                        for (size_t j = 0; j < nD; ++j)
                        {
                            const double d2 = (dstPos[j] - pMap).squaredNorm();
                            const double ndot = nMap.dot(dstNorm[j]);
                            const double nPen = (ndot < 0.2) ? (normalPenScale * (0.2 - ndot)) : 0.0;
                            const double sc = d2 + nPen;
                            if (sc < bestScore)
                            {
                                bestScore = sc;
                                bestJ = j;
                            }
                        }
                        outMap[i] = bestJ;
                        outMappedPos.row(static_cast<Eigen::Index>(i)) = pMap.transpose();
                    }
                },
                32);
        };

        std::vector<size_t> refAB, refBA;
        Eigen::MatrixXd mappedPosA, mappedPosB;
        const int rPass = std::max(2, kRings);
        refineOneDirection(posA, normA, adjA, posB, normB,
                           extGeomB.meshLengthScale, rPass, initAB, refAB, mappedPosA);
        refineOneDirection(posB, normB, adjB, posA, normA,
                           extGeomA.meshLengthScale, rPass, initBA, refBA, mappedPosB);

        for (size_t i = 0; i < nVA; ++i)
        {
            inOutVMapAtoB[intrVertsA[i]] = intrVertsB[refAB[i]];
        }
        for (size_t j = 0; j < nVB; ++j)
        {
            inOutVMapBtoA[intrVertsB[j]] = intrVertsA[refBA[j]];
        }

        outTargetFaceAtoB = vertexMapToBestTargetFaces(
            intrMeshA, intrMeshB, inOutVMapAtoB, mappedPosA, posMatB,
            intrGeomA.vertexIndices, intrGeomB.vertexIndices);
        outTargetFaceBtoA = vertexMapToBestTargetFaces(
            intrMeshB, intrMeshA, inOutVMapBtoA, mappedPosB, posMatA,
            intrGeomB.vertexIndices, intrGeomA.vertexIndices);
    }

    InitCandidateMetrics evaluateInitCandidateGeometry(
        ManifoldSurfaceMesh& intrMeshA,
        IntrinsicGeometryInterface& intrGeomA,
        ManifoldSurfaceMesh& intrMeshB,
        IntrinsicGeometryInterface& intrGeomB,
        VertexPositionGeometry& extGeomA,
        VertexPositionGeometry& extGeomB,
        const VertexData<Vertex>& vMapAtoB,
        const VertexData<Vertex>& vMapBtoA)
    {
        InitCandidateMetrics m;
        SurfaceMesh& extMeshA = extGeomA.mesh;
        SurfaceMesh& extMeshB = extGeomB.mesh;
        const size_t nVA = intrMeshA.nVertices();
        const size_t nVB = intrMeshB.nVertices();
        if (nVA == 0 || nVB == 0 || extMeshA.nVertices() != nVA || extMeshB.nVertices() != nVB)
        {
            return m;
        }

        intrGeomA.requireVertexIndices();
        intrGeomB.requireVertexIndices();
        extGeomA.requireVertexNormals();
        extGeomB.requireVertexNormals();
        extGeomA.requireFaceAreas();
        extGeomB.requireFaceAreas();

        const double areaA = std::max(1e-15, extGeomA.faceAreas.raw().sum());
        const double areaB = std::max(1e-15, extGeomB.faceAreas.raw().sum());
        const double invSqrtAreaA = 1.0 / std::sqrt(areaA);
        const double invSqrtAreaB = 1.0 / std::sqrt(areaB);

        std::vector<Eigen::Vector3d> pA(nVA), pB(nVB), nB(nVB);
        Eigen::Vector3d muA = Eigen::Vector3d::Zero(), muB = Eigen::Vector3d::Zero();
        for (Vertex v : extMeshA.vertices())
        {
            const Vector3 p = extGeomA.vertexPositions[v];
            pA[v.getIndex()] = Eigen::Vector3d(p.x, p.y, p.z);
            muA += pA[v.getIndex()];
        }
        muA /= static_cast<double>(nVA);
        for (Vertex v : extMeshB.vertices())
        {
            const Vector3 p = extGeomB.vertexPositions[v];
            Vector3 n = extGeomB.vertexNormals[v];
            const double nl = n.norm();
            if (nl > 1e-12) n /= nl;
            pB[v.getIndex()] = Eigen::Vector3d(p.x, p.y, p.z);
            nB[v.getIndex()] = Eigen::Vector3d(n.x, n.y, n.z);
            muB += pB[v.getIndex()];
        }
        muB /= static_cast<double>(nVB);

        double rmsRadA = 0.0, rmsRadB = 0.0;
        for (size_t i = 0; i < nVA; ++i) rmsRadA += (pA[i] - muA).squaredNorm();
        for (size_t j = 0; j < nVB; ++j) rmsRadB += (pB[j] - muB).squaredNorm();
        rmsRadA = std::sqrt(std::max(1e-15, rmsRadA / static_cast<double>(nVA)));
        rmsRadB = std::sqrt(std::max(1e-15, rmsRadB / static_cast<double>(nVB)));

        std::vector<size_t> mapAB(nVA, 0), mapBA(nVB, 0);
        for (Vertex v : intrMeshA.vertices())
        {
            mapAB[intrGeomA.vertexIndices[v]] = intrGeomB.vertexIndices[vMapAtoB[v]];
        }
        for (Vertex v : intrMeshB.vertices())
        {
            mapBA[intrGeomB.vertexIndices[v]] = intrGeomA.vertexIndices[vMapBtoA[v]];
        }

        // 1. Triangle orientation flip fraction relative to target normals
        //    (Count genuine orientation reversals over non-degenerate mapped triangles;
        //     discrete vertex-to-vertex snapping between non-isomorphic triangulations naturally
        //     produces collapsed triangles j0==j1, which are quantization rather than flips.)
        size_t flippedFaces = 0, nonDegenFaces = 0, totalFaces = 0;
        for (Face f : extMeshA.faces())
        {
            Halfedge h0 = f.halfedge();
            const size_t i0 = h0.tailVertex().getIndex();
            const size_t i1 = h0.next().tailVertex().getIndex();
            const size_t i2 = h0.next().next().tailVertex().getIndex();
            const size_t j0 = mapAB[i0], j1 = mapAB[i1], j2 = mapAB[i2];
            ++totalFaces;
            if (j0 == j1 || j1 == j2 || j2 == j0)
            {
                continue;
            }
            const Eigen::Vector3d cr = (pB[j1] - pB[j0]).cross(pB[j2] - pB[j0]);
            if (cr.squaredNorm() <= 1e-24) continue;
            ++nonDegenFaces;
            const Eigen::Vector3d refN = nB[j0] + nB[j1] + nB[j2];
            if (cr.dot(refN) <= 0.0) ++flippedFaces;
        }
        if (totalFaces == 0 || nonDegenFaces * 10 < totalFaces)
        {
            m.flipFraction = 1.0;
        }
        else
        {
            m.flipFraction = static_cast<double>(flippedFaces) / static_cast<double>(nonDegenFaces);
        }

        // 2. Symmetric scale-normalized round-trip error
        double rtA = 0.0, rtB = 0.0;
        for (size_t i = 0; i < nVA; ++i)
        {
            rtA += (pA[mapBA[mapAB[i]]] - pA[i]).norm() / rmsRadA;
        }
        for (size_t j = 0; j < nVB; ++j)
        {
            rtB += (pB[mapAB[mapBA[j]]] - pB[j]).norm() / rmsRadB;
        }
        m.roundTripErr = 0.5 * (rtA / static_cast<double>(nVA) + rtB / static_cast<double>(nVB));

        // 3. Scale-normalized 2-ring local chord distortion (bending-tolerant isometry proxy)
        double distErrSum = 0.0;
        size_t distPairs = 0;
        const size_t stride = std::max<size_t>(1, nVA / 400);
        for (size_t i = 0; i < nVA; i += stride)
        {
            Vertex v = extMeshA.vertex(i);
            for (Vertex nb1 : v.adjacentVertices())
            {
                for (Vertex nb2 : nb1.adjacentVertices())
                {
                    const size_t k = nb2.getIndex();
                    if (k <= i) continue;
                    const double dA = (pA[k] - pA[i]).norm() * invSqrtAreaA;
                    if (dA < 1e-6) continue;
                    const double dB = (pB[mapAB[k]] - pB[mapAB[i]]).norm() * invSqrtAreaB;
                    distErrSum += std::min(2.0, std::abs(dB - dA) / dA);
                    ++distPairs;
                }
            }
        }
        m.localEdgeDist = (distPairs > 0) ? (distErrSum / static_cast<double>(distPairs)) : 1.0;

        // 4. Global Umeyama similarity alignment RMS (disambiguates chiral 180-deg symmetry flips!)
        std::vector<Eigen::Vector3d> mappedB(nVA);
        for (size_t i = 0; i < nVA; ++i) mappedB[i] = pB[mapAB[i]];
        double sFit = 1.0;
        Eigen::Matrix3d RFit = Eigen::Matrix3d::Identity();
        Eigen::Vector3d tFit = Eigen::Vector3d::Zero();
        solveUmeyamaSimilarity(pA, mappedB, {}, sFit, RFit, tFit);
        double sqSum = 0.0;
        for (size_t i = 0; i < nVA; ++i)
        {
            sqSum += (sFit * (RFit * pA[i]) + tFit - mappedB[i]).squaredNorm();
        }
        m.globalRmsAlign = std::sqrt(sqSum / static_cast<double>(nVA)) / rmsRadB;
        return m;
    }

    void refineSpectralCorrespondenceLocalSimilarity(
        ManifoldSurfaceMesh& intrMeshA,
        IntrinsicGeometryInterface& intrGeomA,
        ManifoldSurfaceMesh& intrMeshB,
        IntrinsicGeometryInterface& intrGeomB,
        VertexPositionGeometry& extGeomA,
        VertexPositionGeometry& extGeomB,
        SpectralInitResult& inOutSpecRes,
        int kRings,
        int numThreads)
    {
        const auto t0 = std::chrono::high_resolution_clock::now();
        refineVertexMapLocalSimilarity(
            intrMeshA, intrGeomA, intrMeshB, intrGeomB, extGeomA, extGeomB,
            inOutSpecRes.vertexMapAtoB, inOutSpecRes.vertexMapBtoA,
            inOutSpecRes.targetFaceAtoB, inOutSpecRes.targetFaceBtoA,
            kRings, numThreads);
        const auto t1 = std::chrono::high_resolution_clock::now();
        inOutSpecRes.fmapZoomOutMs += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
} // namespace minimalmatching
