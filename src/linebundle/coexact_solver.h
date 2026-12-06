#pragma once

#include "geometrycentral/numerical/linear_algebra_types.h"
#include "geometrycentral/numerical/linear_solvers.h"
#include "geometrycentral/surface/intrinsic_geometry_interface.h"
#include "geometrycentral/surface/manifold_surface_mesh.h"

#include <Eigen/SparseCholesky>
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace minimalmatching
{
    // Solves the pinned metric co-exact system on a closed connected surface:
    //   (d1 * star1^{-1} * d1^T) u = rhs,  with u(0) = 0,
    // and returns the co-exact 1-form alpha = star1^{-1} * d1^T * u satisfying
    //   d1 * alpha = rhs   (for any compatible rhs with sum(rhs) == 0).
    class PinnedCoexactSolver
    {
    public:
        PinnedCoexactSolver() = default;

        PinnedCoexactSolver(geometrycentral::surface::ManifoldSurfaceMesh& mesh,
                            geometrycentral::surface::IntrinsicGeometryInterface& geom,
                            double minCotanWeight = 1e-3)
        {
            build(mesh, geom, minCotanWeight);
        }

        void build(geometrycentral::surface::ManifoldSurfaceMesh& mesh,
                   geometrycentral::surface::IntrinsicGeometryInterface& geom,
                   double minCotanWeight = 1e-3)
        {
            if (mesh.nFaces() == 0)
            {
                throw std::runtime_error("PinnedCoexactSolver: mesh has no faces");
            }

            geom.requireDECOperators();
            geom.requireEdgeCotanWeights();
            geom.requireEdgeIndices();

            d1 = geom.d1;
            const size_t nE = mesh.nEdges();
            const size_t nF = mesh.nFaces();

            star1Diag.resize(static_cast<Eigen::Index>(nE));
            star1InvDiag.resize(static_cast<Eigen::Index>(nE));

            for (geometrycentral::surface::Edge e : mesh.edges())
            {
                const size_t iE = geom.edgeIndices[e];
                double w = geom.edgeCotanWeights[e];
                if (!std::isfinite(w) || w < minCotanWeight)
                {
                    w = minCotanWeight;
                }
                star1Diag(static_cast<Eigen::Index>(iE)) = w;
                star1InvDiag(static_cast<Eigen::Index>(iE)) = 1.0 / w;
            }

            geometrycentral::SparseMatrix<double> S =
                d1 * star1InvDiag.asDiagonal() * d1.transpose();

            // Symmetrically pin face 0 (u(0) = 0) so S_pinned is strictly SPD on closed meshes.
            std::vector<Eigen::Triplet<double>> triplets;
            triplets.reserve(static_cast<size_t>(S.nonZeros()) + 1);
            triplets.emplace_back(0, 0, 1.0);
            for (int col = 0; col < S.outerSize(); ++col)
            {
                for (geometrycentral::SparseMatrix<double>::InnerIterator it(S, col); it; ++it)
                {
                    if (it.row() == 0 || it.col() == 0) continue;
                    triplets.emplace_back(it.row(), it.col(), it.value());
                }
            }

            pinnedMatrix.resize(static_cast<Eigen::Index>(nF), static_cast<Eigen::Index>(nF));
            pinnedMatrix.setFromTriplets(triplets.begin(), triplets.end());
            pinnedMatrix.makeCompressed();

            solver = std::make_unique<geometrycentral::PositiveDefiniteSolver<double>>(pinnedMatrix);
            threadSafeLdlt.reset();

            // Precompute exact 2-face stencil per edge: alpha(e) = w0 * u(f0) + w1 * u(f1)
            edgeStencils.assign(nE, EdgeDualStencil{});
            for (int col = 0; col < d1.outerSize(); ++col)
            {
                const double invW = star1InvDiag(col);
                EdgeDualStencil st{};
                int k = 0;
                for (geometrycentral::SparseMatrix<double>::InnerIterator it(d1, col); it; ++it)
                {
                    if (k == 0)
                    {
                        st.f0 = static_cast<uint32_t>(it.row());
                        st.w0 = invW * it.value();
                    }
                    else if (k == 1)
                    {
                        st.f1 = static_cast<uint32_t>(it.row());
                        st.w1 = invW * it.value();
                    }
                    ++k;
                }
                edgeStencils[static_cast<size_t>(col)] = st;
            }
        }

        struct EdgeDualStencil
        {
            uint32_t f0 = 0;
            uint32_t f1 = 0;
            double w0 = 0.0;
            double w1 = 0.0;
        };

        // Must be called once from the main thread before calling solvePotentialBatchThreadSafe()
        // concurrently from worker threads (avoids SuiteSparse CHOLMOD non-thread-safe context).
        void prepareThreadSafeSolver() const
        {
            if (threadSafeLdlt) return;
            if (pinnedMatrix.rows() == 0)
            {
                throw std::runtime_error("PinnedCoexactSolver: not initialized");
            }
            auto factor = std::make_unique<Eigen::SimplicialLDLT<geometrycentral::SparseMatrix<double>>>();
            factor->compute(pinnedMatrix);
            if (factor->info() != Eigen::Success)
            {
                throw std::runtime_error("PinnedCoexactSolver: SimplicialLDLT factorization failed");
            }
            threadSafeLdlt = std::move(factor);
        }

        void releaseThreadSafeSolver() const
        {
            threadSafeLdlt.reset();
        }

        // Thread-safe batched solve of S_pinned * U = rhsBatch (each column must have row 0 == 0).
        // Applies 1 step of iterative refinement on any column whose residual exceeds 1e-12.
        void solvePotentialBatchThreadSafe(const Eigen::MatrixXd& rhsBatch, Eigen::MatrixXd& outU) const
        {
            if (!threadSafeLdlt)
            {
                throw std::runtime_error("PinnedCoexactSolver: call prepareThreadSafeSolver() before parallel solve");
            }
            outU = threadSafeLdlt->solve(rhsBatch);
            Eigen::MatrixXd res = rhsBatch - pinnedMatrix * outU;
            for (Eigen::Index c = 0; c < rhsBatch.cols(); ++c)
            {
                if (res.col(c).lpNorm<Eigen::Infinity>() > 1e-12)
                {
                    res(0, c) = 0.0;
                    outU.col(c) += threadSafeLdlt->solve(res.col(c));
                }
            }
        }

        double evalAlphaEdgeFromPotential(size_t iEdge, const double* uPtr) const
        {
            const EdgeDualStencil& st = edgeStencils[iEdge];
            return st.w0 * uPtr[st.f0] + st.w1 * uPtr[st.f1];
        }

        const std::vector<EdgeDualStencil>& dualEdgeStencils() const { return edgeStencils; }
        const geometrycentral::SparseMatrix<double>& pinnedSystemMatrix() const { return pinnedMatrix; }

        geometrycentral::Vector<double> solvePotential(const geometrycentral::Vector<double>& rhs) const
        {
            if (!solver)
            {
                throw std::runtime_error("PinnedCoexactSolver: not initialized");
            }
            if (rhs.size() != d1.rows())
            {
                throw std::runtime_error("PinnedCoexactSolver: rhs size mismatch");
            }

            geometrycentral::Vector<double> b = rhs;
            const double sumVal = b.sum();
            if (std::abs(sumVal) > 1e-4)
            {
                throw std::runtime_error("PinnedCoexactSolver: incompatible rhs (nonzero sum = " +
                                         std::to_string(sumVal) + ")");
            }
            b.array() -= sumVal / static_cast<double>(b.size());
            b(0) = 0.0;

            return solver->solve(b);
        }

        geometrycentral::Vector<double> solve1Form(const geometrycentral::Vector<double>& rhs) const
        {
            geometrycentral::Vector<double> u = solvePotential(rhs);
            geometrycentral::Vector<double> alpha = star1InvDiag.cwiseProduct(d1.transpose() * u);
            // One iterative refinement pass to guarantee machine-precision d1 * alpha = rhs
            geometrycentral::Vector<double> bCompat = rhs;
            bCompat.array() -= bCompat.sum() / static_cast<double>(bCompat.size());
            geometrycentral::Vector<double> res = bCompat - d1 * alpha;
            if (res.lpNorm<Eigen::Infinity>() > 1e-13)
            {
                res(0) = 0.0;
                geometrycentral::Vector<double> du = solver->solve(res);
                alpha += star1InvDiag.cwiseProduct(d1.transpose() * du);
            }
            return alpha;
        }

        const geometrycentral::Vector<double>& star1Weights() const { return star1Diag; }
        const geometrycentral::Vector<double>& star1InvWeights() const { return star1InvDiag; }
        const geometrycentral::SparseMatrix<double>& d1Matrix() const { return d1; }

    private:
        geometrycentral::SparseMatrix<double> d1;
        geometrycentral::Vector<double> star1Diag;
        geometrycentral::Vector<double> star1InvDiag;
        geometrycentral::SparseMatrix<double> pinnedMatrix;
        std::unique_ptr<geometrycentral::PositiveDefiniteSolver<double>> solver;
        mutable std::unique_ptr<Eigen::SimplicialLDLT<geometrycentral::SparseMatrix<double>>> threadSafeLdlt;
        std::vector<EdgeDualStencil> edgeStencils;
    };
} // namespace minimalmatching
