#include "atlas/shape_model.h"
#include "atlas/model_reader.h"

#include "utilities/parallel_for.h"
#include "utilities/vtk_io.h"

#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include "atlas/atlas_report.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace minimalmatching
{
    using namespace geometrycentral;
    using namespace geometrycentral::surface;

    namespace
    {
        double computeCentroidSize(const Eigen::MatrixXd& X)
        {
            if (X.rows() == 0) return 1.0;
            const Eigen::RowVector3d mu = X.colwise().mean();
            const double sq = (X.rowwise() - mu).squaredNorm();
            return std::sqrt(std::max(1e-24, sq / static_cast<double>(X.rows())));
        }

        // Flatten (V x 3) row-major interleaved into 3V vector: [x0, y0, z0, x1, y1, z1, ...]
        Eigen::VectorXd flattenV3(const Eigen::MatrixXd& X)
        {
            const Eigen::Index nV = X.rows();
            Eigen::VectorXd v(3 * nV);
            for (Eigen::Index i = 0; i < nV; ++i)
            {
                v(3 * i + 0) = X(i, 0);
                v(3 * i + 1) = X(i, 1);
                v(3 * i + 2) = X(i, 2);
            }
            return v;
        }

        Eigen::MatrixXd unflattenV3(const Eigen::VectorXd& v, Eigen::Index nV)
        {
            Eigen::MatrixXd X(nV, 3);
            for (Eigen::Index i = 0; i < nV; ++i)
            {
                X(i, 0) = v(3 * i + 0);
                X(i, 1) = v(3 * i + 1);
                X(i, 2) = v(3 * i + 2);
            }
            return X;
        }

        std::string escapeJson(const std::string& s)
        {
            std::string out;
            out.reserve(s.size() + 4);
            for (char c : s)
            {
                if (c == '\\') out += "\\\\";
                else if (c == '"') out += "\\\"";
                else if (c == '\n') out += "\\n";
                else out += c;
            }
            return out;
        }
    } // namespace

    Eigen::MatrixXd positionsToMatrix(ManifoldSurfaceMesh& mesh,
                                      const VertexData<Vector3>& pos)
    {
        const size_t nV = mesh.nVertices();
        Eigen::MatrixXd M(static_cast<Eigen::Index>(nV), 3);
        for (Vertex v : mesh.vertices())
        {
            const Eigen::Index i = static_cast<Eigen::Index>(v.getIndex());
            const Vector3 p = pos[v];
            M(i, 0) = p.x;
            M(i, 1) = p.y;
            M(i, 2) = p.z;
        }
        return M;
    }

    VertexData<Vector3> matrixToPositions(ManifoldSurfaceMesh& mesh,
                                          const Eigen::MatrixXd& matV3)
    {
        if (static_cast<size_t>(matV3.rows()) != mesh.nVertices() || matV3.cols() != 3)
        {
            throw std::runtime_error("matrixToPositions: matrix dimension mismatch with mesh");
        }
        VertexData<Vector3> pos(mesh);
        for (Vertex v : mesh.vertices())
        {
            const Eigen::Index i = static_cast<Eigen::Index>(v.getIndex());
            pos[v] = Vector3{matV3(i, 0), matV3(i, 1), matV3(i, 2)};
        }
        return pos;
    }

    ProcrustesTransform alignProcrustesToReference(const Eigen::MatrixXd& srcV3,
                                                   const Eigen::MatrixXd& refV3,
                                                   bool normalizeScale,
                                                   Eigen::MatrixXd* outAlignedV3)
    {
        if (srcV3.rows() != refV3.rows() || srcV3.cols() != 3 || refV3.cols() != 3)
        {
            throw std::runtime_error("alignProcrustesToReference: incompatible (V x 3) matrix sizes");
        }
        ProcrustesTransform xf;
        const Eigen::Index nV = srcV3.rows();
        if (nV == 0)
        {
            if (outAlignedV3 != nullptr) *outAlignedV3 = srcV3;
            return xf;
        }

        const Eigen::RowVector3d muX = srcV3.colwise().mean();
        const Eigen::RowVector3d muY = refV3.colwise().mean();
        const Eigen::MatrixXd Xc = srcV3.rowwise() - muX;
        const Eigen::MatrixXd Yc = refV3.rowwise() - muY;

        const double invN = 1.0 / static_cast<double>(nV);
        const double varX = Xc.squaredNorm() * invN;
        const Eigen::Matrix3d cov = (Yc.transpose() * Xc) * invN;

        Eigen::JacobiSVD<Eigen::Matrix3d> svd(cov, Eigen::ComputeFullU | Eigen::ComputeFullV);
        const Eigen::Matrix3d U = svd.matrixU();
        const Eigen::Matrix3d V = svd.matrixV();
        const Eigen::Vector3d S = svd.singularValues();

        Eigen::Matrix3d D = Eigen::Matrix3d::Identity();
        if ((U * V.transpose()).determinant() < 0.0)
        {
            D(2, 2) = -1.0;
        }
        xf.rotation = U * D * V.transpose();
        if (normalizeScale)
        {
            const double traceDS = S(0) + S(1) + D(2, 2) * S(2);
            xf.scale = (varX > 1e-18 && traceDS > 1e-18) ? (traceDS / varX) : 1.0;
        }
        else
        {
            xf.scale = 1.0;
        }
        xf.translation = muY.transpose() - xf.scale * (xf.rotation * muX.transpose());

        Eigen::MatrixXd aligned = (xf.scale * (srcV3 * xf.rotation.transpose())).rowwise() + xf.translation.transpose();
        xf.rmsError = std::sqrt((aligned - refV3).squaredNorm() * invN);
        if (outAlignedV3 != nullptr) *outAlignedV3 = std::move(aligned);
        return xf;
    }

    GPAResult runGeneralizedProcrustes(const std::vector<Eigen::MatrixXd>& rawShapes,
                                       bool normalizeScale,
                                       int maxIterations,
                                       double tol)
    {
        GPAResult res;
        const size_t N = rawShapes.size();
        if (N == 0) return res;

        const Eigen::Index nV = rawShapes[0].rows();
        for (size_t i = 0; i < N; ++i)
        {
            if (rawShapes[i].rows() != nV || rawShapes[i].cols() != 3)
            {
                throw std::runtime_error("runGeneralizedProcrustes: shape vertex count mismatch");
            }
        }

        // Preserve average cohort centroid size so Shape Space stays in physical mm scale
        double sumSize = 0.0;
        for (size_t i = 0; i < N; ++i) sumSize += computeCentroidSize(rawShapes[i]);
        res.referenceScale = std::max(1e-12, sumSize / static_cast<double>(N));

        // Initialize mean shape to centered subject 0 (rescaled to referenceScale if shapeSpace)
        res.meanShape = rawShapes[0].rowwise() - rawShapes[0].colwise().mean();
        if (normalizeScale)
        {
            const double s0 = computeCentroidSize(res.meanShape);
            if (s0 > 1e-12) res.meanShape *= (res.referenceScale / s0);
        }

        res.alignedShapes.resize(N);
        res.transforms.resize(N);

        if (N == 1)
        {
            res.transforms[0] = alignProcrustesToReference(rawShapes[0], res.meanShape, normalizeScale, &res.alignedShapes[0]);
            res.iterations = 1;
            res.finalDelta = 0.0;
            return res;
        }

        for (int it = 0; it < maxIterations; ++it)
        {
            parallelFor(0, N, 0, [&](size_t i) {
                res.transforms[i] = alignProcrustesToReference(
                    rawShapes[i], res.meanShape, normalizeScale, &res.alignedShapes[i]);
            });
            Eigen::MatrixXd nextMean = Eigen::MatrixXd::Zero(nV, 3);
            for (size_t i = 0; i < N; ++i)
            {
                nextMean += res.alignedShapes[i];
            }
            nextMean /= static_cast<double>(N);
            nextMean.rowwise() -= nextMean.colwise().mean();
            if (normalizeScale)
            {
                const double sm = computeCentroidSize(nextMean);
                if (sm > 1e-12) nextMean *= (res.referenceScale / sm);
            }

            const double delta = (nextMean - res.meanShape).norm() / std::max(1e-12, res.meanShape.norm());
            res.meanShape = std::move(nextMean);
            res.iterations = it + 1;
            res.finalDelta = delta;
            if (delta < tol) break;
        }

        // Final exact alignment to converged mean shape
        parallelFor(0, N, 0, [&](size_t i) {
            res.transforms[i] = alignProcrustesToReference(
                rawShapes[i], res.meanShape, normalizeScale, &res.alignedShapes[i]);
        });
        return res;
    }

    ShapeModel buildShapeModel(const std::vector<Eigen::MatrixXd>& alignedShapes,
                               const std::vector<std::string>& subjectNames,
                               bool shapeSpace,
                               double referenceScale,
                               bool computeLOO,
                               int maxModes)
    {
        ShapeModel model;
        model.shapeSpace = shapeSpace;
        model.referenceScale = referenceScale;
        const size_t N = alignedShapes.size();
        model.nSubjects = N;
        if (N == 0) return model;

        const Eigen::Index nV = alignedShapes[0].rows();
        model.nVertices = static_cast<size_t>(nV);
        model.subjectNames.resize(N);
        for (size_t i = 0; i < N; ++i)
        {
            model.subjectNames[i] = (i < subjectNames.size() && !subjectNames[i].empty())
                                        ? subjectNames[i]
                                        : ("subject_" + std::to_string(i));
        }

        // Compute mean shape
        model.meanShape = Eigen::MatrixXd::Zero(nV, 3);
        for (size_t i = 0; i < N; ++i) model.meanShape += alignedShapes[i];
        model.meanShape /= static_cast<double>(N);

        // Pointwise variance and RMS displacement magnitude
        model.pointwiseVariance.assign(static_cast<size_t>(nV), 0.0);
        model.pointwiseRmsDisp.assign(static_cast<size_t>(nV), 0.0);
        for (size_t i = 0; i < N; ++i)
        {
            const Eigen::MatrixXd diff = alignedShapes[i] - model.meanShape;
            for (Eigen::Index v = 0; v < nV; ++v)
            {
                model.pointwiseRmsDisp[static_cast<size_t>(v)] += diff.row(v).squaredNorm();
            }
        }
        for (Eigen::Index v = 0; v < nV; ++v)
        {
            const double sumSq = model.pointwiseRmsDisp[static_cast<size_t>(v)];
            model.pointwiseVariance[static_cast<size_t>(v)] = (N > 1) ? (sumSq / static_cast<double>(N - 1)) : 0.0;
            model.pointwiseRmsDisp[static_cast<size_t>(v)] = std::sqrt(sumSq / static_cast<double>(N));
        }

        if (N < 2)
        {
            model.nModes = 0;
            return model;
        }

        // Centered data matrix D (3V x N)
        Eigen::MatrixXd D(3 * nV, static_cast<Eigen::Index>(N));
        for (size_t i = 0; i < N; ++i)
        {
            D.col(static_cast<Eigen::Index>(i)) = flattenV3(alignedShapes[i] - model.meanShape);
        }

        // Compact N x N Gram matrix PCA: S = D^T * D, G = (1 / (N - 1)) * S
        const Eigen::MatrixXd S = D.transpose() * D;
        const double invNm1 = 1.0 / static_cast<double>(N - 1);
        Eigen::MatrixXd G = invNm1 * S;
        G = 0.5 * (G + G.transpose());

        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(G);
        const Eigen::VectorXd evalsAsc = es.eigenvalues();
        const Eigen::MatrixXd evecsAsc = es.eigenvectors();

        const double maxLam = std::max(0.0, evalsAsc(static_cast<Eigen::Index>(N) - 1));
        const double totalVar = std::max(1e-30, evalsAsc.cwiseMax(0.0).sum());

        const int maxRank = static_cast<int>(N) - 1;
        const int capModes = (maxModes > 0) ? std::min(maxModes, maxRank) : maxRank;

        std::vector<int> keptIndices;
        keptIndices.reserve(static_cast<size_t>(capModes));
        for (int k = static_cast<int>(N) - 1; k >= 0 && static_cast<int>(keptIndices.size()) < capModes; --k)
        {
            const double lam = evalsAsc(k);
            if (lam > 1e-12 * std::max(1e-12, maxLam))
            {
                keptIndices.push_back(k);
            }
        }

        const int r = static_cast<int>(keptIndices.size());
        model.nModes = r;
        model.modes.resize(3 * nV, r);
        model.eigenvalues.resize(r);
        model.stdDevs.resize(r);
        model.explainedRatio.resize(r);
        model.cumulativeRatio.resize(r);

        double cumSum = 0.0;
        for (int m = 0; m < r; ++m)
        {
            const int idx = keptIndices[static_cast<size_t>(m)];
            const double lam = evalsAsc(idx);
            Eigen::VectorXd u = D * evecsAsc.col(idx);
            const double nrm = u.norm();
            if (nrm > 1e-15) u /= nrm;

            // Deterministic sign convention: largest-magnitude component positive
            Eigen::Index maxIdx = 0;
            u.cwiseAbs().maxCoeff(&maxIdx);
            if (u(maxIdx) < 0.0) u = -u;

            model.modes.col(m) = u;
            model.eigenvalues(m) = lam;
            model.stdDevs(m) = std::sqrt(std::max(0.0, lam));
            model.explainedRatio(m) = lam / totalVar;
            cumSum += model.explainedRatio(m);
            model.cumulativeRatio(m) = std::min(1.0, cumSum);
        }

        model.pcScores = D.transpose() * model.modes; // (N x r)
        model.pcScoresNormalized.resize(static_cast<Eigen::Index>(N), r);
        for (int m = 0; m < r; ++m)
        {
            const double invSd = (model.stdDevs(m) > 1e-12) ? (1.0 / model.stdDevs(m)) : 0.0;
            model.pcScoresNormalized.col(m) = model.pcScores.col(m) * invSd;
        }

        // Leave-One-Out (LOO) generalization QA when N >= 3
        // Uses exact O(N^2) Gram-matrix downdate from S = D^T D and parallelizes across folds.
        if (computeLOO && N >= 3)
        {
            const int maxK = static_cast<int>(N) - 2; // 0 .. N-2 modes
            std::vector<std::vector<double>> perKMeanErr(static_cast<size_t>(maxK + 1), std::vector<double>(N, 0.0));
            std::vector<std::vector<double>> perKMaxErr(static_cast<size_t>(maxK + 1), std::vector<double>(N, 0.0));

            parallelFor(0, N, 0, [&](size_t held) {
                const size_t M = N - 1;
                const double invM = 1.0 / static_cast<double>(M);
                const double invMm1 = 1.0 / static_cast<double>(M - 1);
                const Eigen::Index hIdx = static_cast<Eigen::Index>(held);

                // Exact LOO mean without summing N-1 matrices
                const Eigen::MatrixXd meanMinus =
                    model.meanShape - invM * (alignedShapes[held] - model.meanShape);

                // Exact O(N^2) LOO Gram matrix from full S = D^T D:
                // d_i^{(-h)} = d_i + (1/M) d_h => <d_i^{(-h)}, d_j^{(-h)}> = S_ij + (S_ih + S_jh)/M + S_hh/M^2
                std::vector<Eigen::Index> keepIdx;
                keepIdx.reserve(M);
                for (size_t i = 0; i < N; ++i)
                {
                    if (i != held) keepIdx.push_back(static_cast<Eigen::Index>(i));
                }
                const double shhTerm = S(hIdx, hIdx) * (invM * invM);
                Eigen::MatrixXd Gminus(static_cast<Eigen::Index>(M), static_cast<Eigen::Index>(M));
                for (size_t r = 0; r < M; ++r)
                {
                    const Eigen::Index ir = keepIdx[r];
                    const double sir = S(ir, hIdx) * invM;
                    for (size_t c = r; c < M; ++c)
                    {
                        const Eigen::Index ic = keepIdx[c];
                        const double val = (S(ir, ic) + sir + S(ic, hIdx) * invM + shhTerm) * invMm1;
                        Gminus(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) = val;
                        Gminus(static_cast<Eigen::Index>(c), static_cast<Eigen::Index>(r)) = val;
                    }
                }

                Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> esm(Gminus);

                // Form Uminus = D * W in a single BLAS gemm without allocating Dminus (3V x M)
                const double maxLm = std::max(0.0, esm.eigenvalues()(static_cast<Eigen::Index>(M) - 1));
                std::vector<int> keptEigs;
                keptEigs.reserve(static_cast<size_t>(maxK));
                for (int idx = static_cast<int>(M) - 1; idx >= 0 && static_cast<int>(keptEigs.size()) < maxK; --idx)
                {
                    if (esm.eigenvalues()(idx) <= 1e-12 * std::max(1e-12, maxLm)) break;
                    keptEigs.push_back(idx);
                }

                std::vector<Eigen::VectorXd> uMinus;
                uMinus.reserve(keptEigs.size());
                if (!keptEigs.empty())
                {
                    Eigen::MatrixXd W = Eigen::MatrixXd::Zero(
                        static_cast<Eigen::Index>(N), static_cast<Eigen::Index>(keptEigs.size()));
                    for (size_t col = 0; col < keptEigs.size(); ++col)
                    {
                        const auto ev = esm.eigenvectors().col(keptEigs[col]);
                        double sumEv = 0.0;
                        for (size_t r = 0; r < M; ++r)
                        {
                            const double v = ev(static_cast<Eigen::Index>(r));
                            W(keepIdx[r], static_cast<Eigen::Index>(col)) = v;
                            sumEv += v;
                        }
                        W(hIdx, static_cast<Eigen::Index>(col)) = sumEv * invM;
                    }

                    const Eigen::MatrixXd Umat = D * W;
                    for (Eigen::Index col = 0; col < Umat.cols(); ++col)
                    {
                        const double nrm = Umat.col(col).norm();
                        if (nrm > 1e-15)
                        {
                            uMinus.emplace_back(Umat.col(col) / nrm);
                        }
                    }
                }

                // Re-align held-out shape to meanMinus (strictly unbiased LOO)
                Eigen::MatrixXd heldAligned;
                alignProcrustesToReference(alignedShapes[held], meanMinus, shapeSpace, &heldAligned);
                Eigen::VectorXd resid = flattenV3(heldAligned - meanMinus);

                for (int k = 0; k <= maxK; ++k)
                {
                    if (k > 0 && static_cast<size_t>(k - 1) < uMinus.size())
                    {
                        const Eigen::VectorXd& uk = uMinus[static_cast<size_t>(k - 1)];
                        resid.noalias() -= uk.dot(resid) * uk;
                    }
                    double sumE = 0.0, maxE = 0.0;
                    for (Eigen::Index v = 0; v < nV; ++v)
                    {
                        const double rx = resid(3 * v + 0);
                        const double ry = resid(3 * v + 1);
                        const double rz = resid(3 * v + 2);
                        const double e = std::sqrt(rx * rx + ry * ry + rz * rz);
                        sumE += e;
                        maxE = std::max(maxE, e);
                    }
                    perKMeanErr[static_cast<size_t>(k)][held] = sumE / static_cast<double>(nV);
                    perKMaxErr[static_cast<size_t>(k)][held] = maxE;
                }
            });

            model.looGeneralization.reserve(static_cast<size_t>(maxK + 1));
            for (int k = 0; k <= maxK; ++k)
            {
                auto& means = perKMeanErr[static_cast<size_t>(k)];
                auto& maxes = perKMaxErr[static_cast<size_t>(k)];
                LOOGeneralizationEntry entry;
                entry.numModes = k;
                entry.meanError = std::accumulate(means.begin(), means.end(), 0.0) / static_cast<double>(means.size());
                std::vector<double> sorted = means;
                std::sort(sorted.begin(), sorted.end());
                entry.medianError = sorted[sorted.size() / 2];
                entry.maxError = *std::max_element(maxes.begin(), maxes.end());
                model.looGeneralization.push_back(entry);
            }
        }

        return model;
    }

    Eigen::MatrixXd reconstructShapeFromScores(const ShapeModel& model,
                                               const Eigen::VectorXd& scores,
                                               bool scoresAreInStdDevs)
    {
        if (model.nVertices == 0) return {};
        Eigen::VectorXd vec = flattenV3(model.meanShape);
        const int K = std::min<int>(model.nModes, static_cast<int>(scores.size()));
        for (int k = 0; k < K; ++k)
        {
            const double c = scoresAreInStdDevs ? (scores(k) * model.stdDevs(k)) : scores(k);
            if (std::abs(c) > 1e-18)
            {
                vec.noalias() += c * model.modes.col(k);
            }
        }
        return unflattenV3(vec, static_cast<Eigen::Index>(model.nVertices));
    }

    ShapeProjectionResult projectShapeOntoModel(const ShapeModel& model,
                                                const Eigen::MatrixXd& resampledSubjectV3,
                                                int numModes)
    {
        if (static_cast<size_t>(resampledSubjectV3.rows()) != model.nVertices || resampledSubjectV3.cols() != 3)
        {
            throw std::runtime_error("projectShapeOntoModel: vertex count mismatch with ShapeModel");
        }
        ShapeProjectionResult out;
        out.alignment = alignProcrustesToReference(
            resampledSubjectV3, model.meanShape, model.shapeSpace, &out.alignedShape);

        const int K = (numModes < 0) ? model.nModes : std::min(numModes, model.nModes);
        out.scores = Eigen::VectorXd::Zero(K);
        out.scoresInStdDevs = Eigen::VectorXd::Zero(K);

        const Eigen::VectorXd d = flattenV3(out.alignedShape - model.meanShape);
        Eigen::VectorXd reconVec = flattenV3(model.meanShape);
        double mahalSq = 0.0;
        for (int k = 0; k < K; ++k)
        {
            const double z = model.modes.col(k).dot(d);
            out.scores(k) = z;
            const double sd = model.stdDevs(k);
            const double zn = (sd > 1e-12) ? (z / sd) : 0.0;
            out.scoresInStdDevs(k) = zn;
            mahalSq += zn * zn;
            reconVec.noalias() += z * model.modes.col(k);
        }
        out.mahalanobisDist = std::sqrt(mahalSq);
        out.reconstructedShape = unflattenV3(reconVec, static_cast<Eigen::Index>(model.nVertices));

        out.residualMag.resize(model.nVertices);
        out.residualVec.resize(model.nVertices);
        std::vector<double> sorted;
        sorted.reserve(model.nVertices);
        double sumE = 0.0;
        for (size_t v = 0; v < model.nVertices; ++v)
        {
            const Eigen::Index vi = static_cast<Eigen::Index>(v);
            const Eigen::RowVector3d diff = out.alignedShape.row(vi) - out.reconstructedShape.row(vi);
            const double mag = diff.norm();
            out.residualMag[v] = mag;
            out.residualVec[v] = Vector3{diff(0), diff(1), diff(2)};
            sorted.push_back(mag);
            sumE += mag;
        }
        std::sort(sorted.begin(), sorted.end());
        out.meanResidualMM = (model.nVertices > 0) ? (sumE / static_cast<double>(model.nVertices)) : 0.0;
        out.medianResidualMM = sorted.empty() ? 0.0 : sorted[sorted.size() / 2];
        out.p95ResidualMM = sorted.empty() ? 0.0 : sorted[(sorted.size() * 95) / 100];
        out.maxResidualMM = sorted.empty() ? 0.0 : sorted.back();
        return out;
    }

    void saveShapeModel(const ShapeModel& model, const std::string& outputDir)
    {
        std::filesystem::create_directories(outputDir);

        // 1. Write ssm_model.json
        {
            const std::string jsonPath = (std::filesystem::path(outputDir) / "ssm_model.json").string();
            std::ofstream out(jsonPath);
            if (!out) throw std::runtime_error("saveShapeModel: failed to open " + jsonPath);
            out << std::setprecision(10);
            out << "{\n";
            out << "  \"shapeSpace\": " << (model.shapeSpace ? "true" : "false") << ",\n";
            out << "  \"nVertices\": " << model.nVertices << ",\n";
            out << "  \"nSubjects\": " << model.nSubjects << ",\n";
            out << "  \"nModes\": " << model.nModes << ",\n";
            out << "  \"referenceScale\": " << model.referenceScale << ",\n";
            out << "  \"subjectNames\": [";
            for (size_t i = 0; i < model.subjectNames.size(); ++i)
            {
                if (i > 0) out << ", ";
                out << "\"" << escapeJson(model.subjectNames[i]) << "\"";
            }
            out << "],\n";

            auto writeVec = [&](const std::string& key, const Eigen::VectorXd& vec, bool comma) {
                out << "  \"" << key << "\": [";
                for (Eigen::Index i = 0; i < vec.size(); ++i)
                {
                    if (i > 0) out << ", ";
                    out << vec(i);
                }
                out << "]" << (comma ? "," : "") << "\n";
            };
            writeVec("eigenvalues", model.eigenvalues, true);
            writeVec("stdDevs", model.stdDevs, true);
            writeVec("explainedVarianceRatio", model.explainedRatio, true);
            writeVec("cumulativeVarianceRatio", model.cumulativeRatio, true);

            out << "  \"looGeneralization\": [\n";
            for (size_t i = 0; i < model.looGeneralization.size(); ++i)
            {
                const auto& e = model.looGeneralization[i];
                out << "    {\"numModes\": " << e.numModes
                    << ", \"meanErrorMM\": " << e.meanError
                    << ", \"medianErrorMM\": " << e.medianError
                    << ", \"maxErrorMM\": " << e.maxError << "}"
                    << ((i + 1 < model.looGeneralization.size()) ? "," : "") << "\n";
            }
            out << "  ]\n";
            out << "}\n";
            out.close();
            if (!out) throw std::runtime_error("saveShapeModel: write error on " + jsonPath);
        }

        // 2. Write pc_scores.csv
        {
            const std::string csvPath = (std::filesystem::path(outputDir) / "pc_scores.csv").string();
            std::ofstream out(csvPath);
            if (!out) throw std::runtime_error("saveShapeModel: failed to open " + csvPath);
            out << "subject";
            for (int k = 0; k < model.nModes; ++k) out << ",PC" << (k + 1) << "_mm";
            for (int k = 0; k < model.nModes; ++k) out << ",PC" << (k + 1) << "_sd";
            out << "\n";
            out << std::setprecision(8);
            for (size_t i = 0; i < model.nSubjects; ++i)
            {
                out << model.subjectNames[i];
                for (int k = 0; k < model.nModes; ++k)
                    out << "," << model.pcScores(static_cast<Eigen::Index>(i), k);
                for (int k = 0; k < model.nModes; ++k)
                    out << "," << model.pcScoresNormalized(static_cast<Eigen::Index>(i), k);
                out << "\n";
            }
            out.close();
            if (!out) throw std::runtime_error("saveShapeModel: write error on " + csvPath);
        }

        // 3. Write compact binary ssm_modes.bin
        {
            const std::string binPath = (std::filesystem::path(outputDir) / "ssm_modes.bin").string();
            std::ofstream out(binPath, std::ios::binary | std::ios::trunc);
            if (!out) throw std::runtime_error("saveShapeModel: failed to open " + binPath);

            const char magic[4] = {'S', 'S', 'M', '1'};
            out.write(magic, 4);
            const uint32_t nV = static_cast<uint32_t>(model.nVertices);
            const uint32_t nSub = static_cast<uint32_t>(model.nSubjects);
            const uint32_t nM = static_cast<uint32_t>(model.nModes);
            const uint8_t ssFlag = model.shapeSpace ? 1 : 0;
            out.write(reinterpret_cast<const char*>(&nV), sizeof(uint32_t));
            out.write(reinterpret_cast<const char*>(&nSub), sizeof(uint32_t));
            out.write(reinterpret_cast<const char*>(&nM), sizeof(uint32_t));
            out.write(reinterpret_cast<const char*>(&ssFlag), sizeof(uint8_t));
            out.write(reinterpret_cast<const char*>(&model.referenceScale), sizeof(double));

            // Subject names length-prefixed
            for (size_t i = 0; i < model.nSubjects; ++i)
            {
                const uint32_t len = static_cast<uint32_t>(model.subjectNames[i].size());
                out.write(reinterpret_cast<const char*>(&len), sizeof(uint32_t));
                if (len > 0) out.write(model.subjectNames[i].data(), static_cast<std::streamsize>(len));
            }

            Eigen::VectorXd meanFlat = flattenV3(model.meanShape);
            if (nV > 0)
            {
                out.write(reinterpret_cast<const char*>(meanFlat.data()),
                          static_cast<std::streamsize>(3 * nV * sizeof(double)));
                out.write(reinterpret_cast<const char*>(model.pointwiseVariance.data()),
                          static_cast<std::streamsize>(nV * sizeof(double)));
                out.write(reinterpret_cast<const char*>(model.pointwiseRmsDisp.data()),
                          static_cast<std::streamsize>(nV * sizeof(double)));
            }
            if (nM > 0)
            {
                // Eigen matrices are column-major: write modes (3V x r), eigenvalues, explained, cumulative, pcScores (N x r)
                out.write(reinterpret_cast<const char*>(model.modes.data()),
                          static_cast<std::streamsize>(3 * static_cast<size_t>(nV) * nM * sizeof(double)));
                out.write(reinterpret_cast<const char*>(model.eigenvalues.data()),
                          static_cast<std::streamsize>(nM * sizeof(double)));
                out.write(reinterpret_cast<const char*>(model.explainedRatio.data()),
                          static_cast<std::streamsize>(nM * sizeof(double)));
                out.write(reinterpret_cast<const char*>(model.cumulativeRatio.data()),
                          static_cast<std::streamsize>(nM * sizeof(double)));
                out.write(reinterpret_cast<const char*>(model.pcScores.data()),
                          static_cast<std::streamsize>(static_cast<size_t>(nSub) * nM * sizeof(double)));
            }
            out.close();
            if (!out) throw std::runtime_error("saveShapeModel: write error on " + binPath);
        }
    }

    ShapeModel loadShapeModel(const std::string& atlasDir, bool allowIncomplete)
    {
        const std::string binPath = (std::filesystem::path(atlasDir) / "ssm_modes.bin").string();
        ModelReader in(binPath);

        char magic[4] = {};
        in.read(magic, 4);
        if (std::string(magic, 4) != "SSM1")
        {
            throw std::runtime_error("loadShapeModel: invalid magic header in " + binPath);
        }

        uint32_t nV = 0, nSub = 0, nM = 0;
        uint8_t ssFlag = 1;
        double refScale = 1.0;
        in.read(reinterpret_cast<char*>(&nV), sizeof(uint32_t));
        in.read(reinterpret_cast<char*>(&nSub), sizeof(uint32_t));
        in.read(reinterpret_cast<char*>(&nM), sizeof(uint32_t));
        in.read(reinterpret_cast<char*>(&ssFlag), sizeof(uint8_t));
        in.read(reinterpret_cast<char*>(&refScale), sizeof(double));

        // Bound allocations by the actual file size before trusting counts.
        // SSM1 has 25 header bytes, length-prefixed names and a dense payload.
        const auto fileSize = std::filesystem::file_size(binPath);
        const uint64_t fixedBytes = 25 + 4ULL * nSub + 40ULL * nV;
        const uint64_t modeBytes = 8 * (3ULL * nV + nSub + 3);
        if (!nV || !nSub || nM >= nSub || nM > 3ULL * nV || nM > std::numeric_limits<int>::max() ||
            fixedBytes > fileSize || nM > (fileSize - fixedBytes) / modeBytes ||
            !std::isfinite(refScale) || refScale <= 0)
            throw std::runtime_error("Invalid SSM dimensions or reference scale in " + binPath);
        auto nameBytes = fileSize - fixedBytes - nM * modeBytes;

        ShapeModel model;
        model.nVertices = nV;
        model.nSubjects = nSub;
        model.nModes = static_cast<int>(nM);
        if (ssFlag > 1) throw std::runtime_error("Unknown shape-space flag in " + binPath);
        model.shapeSpace = (ssFlag != 0);
        model.referenceScale = refScale;

        model.subjectNames.resize(nSub);
        for (uint32_t i = 0; i < nSub; ++i)
        {
            uint32_t len = 0;
            in.read(reinterpret_cast<char*>(&len), sizeof(uint32_t));
            if (!len || len > nameBytes) throw std::runtime_error("Invalid SSM subject name length");
            nameBytes -= len;
            model.subjectNames[i].resize(len);
            if (len > 0) in.read(model.subjectNames[i].data(), static_cast<std::streamsize>(len));
        }

        if (nameBytes != 0) throw std::runtime_error("Inconsistent SSM payload size");
        {
            Eigen::VectorXd meanFlat(3 * static_cast<Eigen::Index>(nV));
            in.read(reinterpret_cast<char*>(meanFlat.data()),
                    static_cast<std::streamsize>(3 * static_cast<size_t>(nV) * sizeof(double)));
            model.meanShape = unflattenV3(meanFlat, static_cast<Eigen::Index>(nV));

            model.pointwiseVariance.resize(nV);
            model.pointwiseRmsDisp.resize(nV);
            in.read(reinterpret_cast<char*>(model.pointwiseVariance.data()),
                    static_cast<std::streamsize>(nV * sizeof(double)));
            in.read(reinterpret_cast<char*>(model.pointwiseRmsDisp.data()),
                    static_cast<std::streamsize>(nV * sizeof(double)));
            auto valid = [](double v) { return std::isfinite(v) && v >= 0; };
            if (!model.meanShape.allFinite() ||
                !std::all_of(model.pointwiseVariance.begin(), model.pointwiseVariance.end(), valid) ||
                !std::all_of(model.pointwiseRmsDisp.begin(), model.pointwiseRmsDisp.end(), valid))
                throw std::runtime_error("Invalid SSM mean or pointwise dispersion");
        }

        if (nM > 0)
        {
            model.modes.resize(3 * static_cast<Eigen::Index>(nV), static_cast<Eigen::Index>(nM));
            model.eigenvalues.resize(static_cast<Eigen::Index>(nM));
            model.stdDevs.resize(static_cast<Eigen::Index>(nM));
            model.explainedRatio.resize(static_cast<Eigen::Index>(nM));
            model.cumulativeRatio.resize(static_cast<Eigen::Index>(nM));
            model.pcScores.resize(static_cast<Eigen::Index>(nSub), static_cast<Eigen::Index>(nM));
            model.pcScoresNormalized.resize(static_cast<Eigen::Index>(nSub), static_cast<Eigen::Index>(nM));

            in.read(reinterpret_cast<char*>(model.modes.data()),
                    static_cast<std::streamsize>(3 * static_cast<size_t>(nV) * nM * sizeof(double)));
            in.read(reinterpret_cast<char*>(model.eigenvalues.data()),
                    static_cast<std::streamsize>(nM * sizeof(double)));
            in.read(reinterpret_cast<char*>(model.explainedRatio.data()),
                    static_cast<std::streamsize>(nM * sizeof(double)));
            in.read(reinterpret_cast<char*>(model.cumulativeRatio.data()),
                    static_cast<std::streamsize>(nM * sizeof(double)));
            in.read(reinterpret_cast<char*>(model.pcScores.data()),
                    static_cast<std::streamsize>(static_cast<size_t>(nSub) * nM * sizeof(double)));

            auto ratios = [](const Eigen::VectorXd& v) {
                return v.allFinite() && (v.array() >= 0).all() && (v.array() <= 1.0 + 1e-10).all();
            };
            if (!model.modes.allFinite() || !model.pcScores.allFinite() || !model.eigenvalues.allFinite() ||
                (model.eigenvalues.array() <= 0).any() || !ratios(model.explainedRatio) ||
                !ratios(model.cumulativeRatio))
                throw std::runtime_error("Invalid SSM modes, eigenvalues, ratios or scores");
            for (uint32_t m = 0; m < nM; ++m)
            {
                model.stdDevs(static_cast<Eigen::Index>(m)) = std::sqrt(model.eigenvalues(m));
                const double invSd = (model.stdDevs(static_cast<Eigen::Index>(m)) > 1e-12)
                                         ? (1.0 / model.stdDevs(static_cast<Eigen::Index>(m)))
                                         : 0.0;
                model.pcScoresNormalized.col(static_cast<Eigen::Index>(m)) =
                    model.pcScores.col(static_cast<Eigen::Index>(m)) * invSd;
            }
        }

        model.ssmSha256 = in.finish();
        model.diagnosticOnly = diagnosticAtlas(atlasDir, model.subjectNames, model.nVertices,
                                               model.shapeSpace, model.ssmSha256);
        if (model.diagnosticOnly && !allowIncomplete)
            throw std::runtime_error("Diagnostic atlas failed registration QA and cannot be used for projection");
        return model;
    }

    void SurfaceMorpher::initialize(ManifoldSurfaceMesh& templateMesh,
                                    const Eigen::MatrixXd& posA,
                                    const Eigen::MatrixXd& posB,
                                    bool procrustesAlignBToA,
                                    bool alignScale)
    {
        nV = templateMesh.nVertices();
        if (static_cast<size_t>(posA.rows()) != nV || static_cast<size_t>(posB.rows()) != nV ||
            posA.cols() != 3 || posB.cols() != 3)
        {
            throw std::runtime_error("SurfaceMorpher::initialize: vertex count mismatch with templateMesh");
        }

        XA = posA;
        if (procrustesAlignBToA)
        {
            xformBtoA = alignProcrustesToReference(posB, posA, alignScale, &XB);
        }
        else
        {
            XB = posB;
            xformBtoA = ProcrustesTransform{};
        }
        muA = XA.colwise().mean();
        muB = XB.colwise().mean();

        // Precompute per-triangle polar decompositions F_f = R_f S_f and SPD clamped cotan Laplacian
        const size_t nF = templateMesh.nFaces();
        faceData.clear();
        faceData.reserve(nF);

        std::vector<Eigen::Triplet<double>> triplets;
        triplets.reserve(nF * 12 + 1);

        double diagSum = 0.0;
        for (Face f : templateMesh.faces())
        {
            Halfedge h0 = f.halfedge();
            const size_t i0 = h0.tailVertex().getIndex();
            const size_t i1 = h0.next().tailVertex().getIndex();
            const size_t i2 = h0.next().next().tailVertex().getIndex();

            FaceDeformData fd;
            fd.v = {i0, i1, i2};

            const Eigen::Vector3d a0 = XA.row(static_cast<Eigen::Index>(i0)).transpose();
            const Eigen::Vector3d a1 = XA.row(static_cast<Eigen::Index>(i1)).transpose();
            const Eigen::Vector3d a2 = XA.row(static_cast<Eigen::Index>(i2)).transpose();

            const Eigen::Vector3d b0 = XB.row(static_cast<Eigen::Index>(i0)).transpose();
            const Eigen::Vector3d b1 = XB.row(static_cast<Eigen::Index>(i1)).transpose();
            const Eigen::Vector3d b2 = XB.row(static_cast<Eigen::Index>(i2)).transpose();

            // Positive clamped half-cotan weights for each edge of face f:
            // w[0] opposite v[0] (edge v1-v2), w[1] opposite v[1] (edge v2-v0), w[2] opposite v[2] (edge v0-v1)
            auto safeHalfCot = [](const Eigen::Vector3d& corner,
                                  const Eigen::Vector3d& p,
                                  const Eigen::Vector3d& q) -> double {
                const Eigen::Vector3d u = p - corner;
                const Eigen::Vector3d v = q - corner;
                const double cr = u.cross(v).norm();
                if (cr < 1e-14) return 0.05;
                return std::max(0.05, 0.5 * u.dot(v) / cr);
            };
            fd.w[0] = safeHalfCot(a0, a1, a2);
            fd.w[1] = safeHalfCot(a1, a2, a0);
            fd.w[2] = safeHalfCot(a2, a0, a1);

            const Eigen::Vector3d e1A = a1 - a0;
            const Eigen::Vector3d e2A = a2 - a0;
            const Eigen::Vector3d crA = e1A.cross(e2A);
            const double area2A = crA.norm();

            const Eigen::Vector3d e1B = b1 - b0;
            const Eigen::Vector3d e2B = b2 - b0;
            const Eigen::Vector3d crB = e1B.cross(e2B);
            const double area2B = crB.norm();

            if (area2A > 1e-14 && area2B > 1e-14)
            {
                Eigen::Matrix3d EA, EB;
                EA.col(0) = e1A;
                EA.col(1) = e2A;
                EA.col(2) = crA / area2A;

                EB.col(0) = e1B;
                EB.col(1) = e2B;
                EB.col(2) = crB / area2B;

                const Eigen::Matrix3d F = EB * EA.inverse();
                if (F.allFinite())
                {
                    Eigen::JacobiSVD<Eigen::Matrix3d> svd(F, Eigen::ComputeFullU | Eigen::ComputeFullV);
                    const Eigen::Matrix3d U = svd.matrixU();
                    const Eigen::Matrix3d V = svd.matrixV();
                    Eigen::Matrix3d D = Eigen::Matrix3d::Identity();
                    if ((U * V.transpose()).determinant() < 0.0) D(2, 2) = -1.0;

                    const Eigen::Matrix3d R = U * D * V.transpose();
                    Eigen::Vector3d sv = svd.singularValues();
                    sv(2) *= D(2, 2);
                    fd.S = V * sv.asDiagonal() * V.transpose();
                    fd.qRot = Eigen::Quaterniond(R).normalized();
                    if (fd.qRot.w() < 0.0) fd.qRot.coeffs() = -fd.qRot.coeffs();
                    fd.valid = true;
                }
            }

            // Assemble L += w_ij * (e_i - e_j)(e_i - e_j)^T
            const size_t edges[3][2] = {{i1, i2}, {i2, i0}, {i0, i1}};
            for (int e = 0; e < 3; ++e)
            {
                const int u = static_cast<int>(edges[e][0]);
                const int v = static_cast<int>(edges[e][1]);
                const double w = fd.w[static_cast<size_t>(e)];
                triplets.emplace_back(u, u, w);
                triplets.emplace_back(v, v, w);
                triplets.emplace_back(u, v, -w);
                triplets.emplace_back(v, u, -w);
                diagSum += 2.0 * w;
            }
            faceData.push_back(fd);
        }

        anchorWeight = std::max(1.0, diagSum / static_cast<double>(std::max<size_t>(1, nV)));
        triplets.emplace_back(0, 0, anchorWeight);

        Eigen::SparseMatrix<double> L(static_cast<Eigen::Index>(nV), static_cast<Eigen::Index>(nV));
        L.setFromTriplets(triplets.begin(), triplets.end());
        L.makeCompressed();

        ldlt.compute(L);
        ldltValid = (ldlt.info() == Eigen::Success);
        initialized = true;
    }

    Eigen::MatrixXd SurfaceMorpher::evaluate(double t, MorphMode mode) const
    {
        if (!initialized)
        {
            throw std::runtime_error("SurfaceMorpher::evaluate: morpher not initialized");
        }
        t = std::clamp(t, 0.0, 1.0);
        if (mode == MorphMode::LINEAR || !ldltValid || t <= 1e-12 || t >= 1.0 - 1e-12)
        {
            return (1.0 - t) * XA + t * XB;
        }

        const Eigen::Quaterniond qId = Eigen::Quaterniond::Identity();
        const Eigen::Matrix3d I3 = Eigen::Matrix3d::Identity();

        Eigen::MatrixXd rhs = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(nV), 3);
        for (const FaceDeformData& fd : faceData)
        {
            Eigen::Matrix3d Gt = I3;
            if (fd.valid)
            {
                const Eigen::Quaterniond qt = qId.slerp(t, fd.qRot);
                const Eigen::Matrix3d Rt = qt.toRotationMatrix();
                const Eigen::Matrix3d St = (1.0 - t) * I3 + t * fd.S;
                Gt = Rt * St;
            }

            const size_t i0 = fd.v[0], i1 = fd.v[1], i2 = fd.v[2];
            const size_t edges[3][2] = {{i1, i2}, {i2, i0}, {i0, i1}};
            for (int e = 0; e < 3; ++e)
            {
                const Eigen::Index u = static_cast<Eigen::Index>(edges[e][0]);
                const Eigen::Index v = static_cast<Eigen::Index>(edges[e][1]);
                const double w = fd.w[static_cast<size_t>(e)];
                const Eigen::Vector3d dA = (XA.row(u) - XA.row(v)).transpose();
                const Eigen::RowVector3d targetEdge = (w * (Gt * dA)).transpose();
                rhs.row(u) += targetEdge;
                rhs.row(v) -= targetEdge;
            }
        }

        // Anchor vertex 0 weakly to linear interpolation, then recenter exact centroid to (1-t)*muA + t*muB
        rhs.row(0) += anchorWeight * ((1.0 - t) * XA.row(0) + t * XB.row(0));

        Eigen::MatrixXd Xt = ldlt.solve(rhs);
        if (ldlt.info() != Eigen::Success || !Xt.allFinite())
        {
            return (1.0 - t) * XA + t * XB;
        }

        const Eigen::RowVector3d targetMu = (1.0 - t) * muA + t * muB;
        const Eigen::RowVector3d curMu = Xt.colwise().mean();
        Xt.rowwise() += (targetMu - curMu);
        return Xt;
    }

    void exportMorphSequenceVTK(ManifoldSurfaceMesh& templateMesh,
                                const SurfaceMorpher& morpher,
                                const std::string& outputDir,
                                int numFrames,
                                MorphMode mode,
                                const std::string& prefix,
                                bool binaryVtk)
    {
        if (!morpher.isInitialized() || numFrames < 2)
        {
            throw std::runtime_error("exportMorphSequenceVTK: morpher must be initialized and numFrames >= 2");
        }
        std::filesystem::create_directories(outputDir);
        const Eigen::MatrixXd& X0 = morpher.startPositions();
        const size_t nV = templateMesh.nVertices();

        for (int f = 0; f < numFrames; ++f)
        {
            const double t = static_cast<double>(f) / static_cast<double>(numFrames - 1);
            const Eigen::MatrixXd Xt = morpher.evaluate(t, mode);
            VertexData<Vector3> posT = matrixToPositions(templateMesh, Xt);
            VertexPositionGeometry geomT(templateMesh, posT);

            VTKPointData pd;
            VTKScalarField dispMag;
            dispMag.name = "displacement_mm";
            dispMag.values.resize(nV);
            VTKVectorField dispVec;
            dispVec.name = "displacement_vec";
            dispVec.values.resize(nV);
            for (size_t v = 0; v < nV; ++v)
            {
                const Eigen::RowVector3d d = Xt.row(static_cast<Eigen::Index>(v)) - X0.row(static_cast<Eigen::Index>(v));
                dispMag.values[v] = d.norm();
                dispVec.values[v] = Vector3{d(0), d(1), d(2)};
            }
            pd.scalars.push_back(std::move(dispMag));
            pd.vectors.push_back(std::move(dispVec));

            std::ostringstream fname;
            fname << prefix << std::setw(3) << std::setfill('0') << f << ".vtk";
            const std::string fullPath = (std::filesystem::path(outputDir) / fname.str()).string();
            writeVTKSurfaceMesh(templateMesh, geomT, fullPath, binaryVtk, false,
                                "implicit-minimal-surfaces morph frame", &pd);
        }
    }
} // namespace minimalmatching
