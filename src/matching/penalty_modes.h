#pragma once

#include "geometrycentral/numerical/linear_solvers.h"

#include <cmath>
#include <complex>
#include <random>
#include <stdexcept>
#include <utility>

namespace minimalmatching
{
    // The two Rayleigh quotients set the Ginzburg-Landau penalty scale.
    // Geometry Central's default inverse iteration starts from Eigen::Random,
    // which consumes process-wide rand() state. Even tiny changes in the scale
    // can send the subsequent nonconvex optimization to a different solution.
    // Keep the same 50 mass-normalized steps with a stream local to this pair.
    inline auto penaltyScaleModes(
        geometrycentral::SparseMatrix<std::complex<double>>& laplacianA,
        geometrycentral::SparseMatrix<std::complex<double>>& massA,
        geometrycentral::SparseMatrix<std::complex<double>>& laplacianB,
        geometrycentral::SparseMatrix<std::complex<double>>& massB)
    {
        using Complex = std::complex<double>;
        std::minstd_rand0 rng{1};
        auto draw = [&]() { return -1.0 + 2.0 * double(rng()) / double(rng.max()); };
        auto mode = [&](auto& laplacian, const auto& mass) {
            geometrycentral::PositiveDefiniteSolver<Complex> solver(laplacian);
            geometrycentral::Vector<Complex> u(laplacian.rows());
            for (Eigen::Index i = 0; i < u.size(); ++i)
                u[i] = Complex{draw(), draw()};
            geometrycentral::Vector<Complex> x = u;
            for (int step = 0; step < 50; ++step)
            {
                solver.solve(x, mass * u);
                const double norm = std::sqrt(std::abs(x.dot(mass * x)));
                if (!(norm > 0.0) || !std::isfinite(norm))
                    throw std::runtime_error("Invalid mass norm in penalty scale estimation");
                x /= norm;
                u = x;
            }
            return x;
        };
        // Sequence the draws explicitly, independently of argument evaluation order.
        auto a = mode(laplacianA, massA);
        auto b = mode(laplacianB, massB);
        return std::make_pair(std::move(a), std::move(b));
    }
}
