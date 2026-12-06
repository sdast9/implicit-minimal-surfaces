#include "singularity_locator.h"

#include "geometrycentral/numerical/linear_algebra_types.h"
#include "geometrycentral/utilities/vector2.h"

namespace minimalmatching
{
    using geometrycentral::DenseMatrix;
    using geometrycentral::SparseMatrix;

    Vector3
    locateSingularity(
        double omega_ij_0,
        double omega_jk_0,
        double omega_ki_0,

        double curvature_ijk_0,

        double z_i, double z_j, double z_k,

        int nSteps
    )
    {
        // Degenerate zero directly at a vertex
        const double zMax = std::max({std::abs(z_i), std::abs(z_j), std::abs(z_k)});
        if (zMax < 1e-15)
            return Vector3{1. / 3., 1. / 3., 1. / 3.};
        if (std::abs(z_i) <= 1e-14 * zMax) return Vector3{1., 0., 0.};
        if (std::abs(z_j) <= 1e-14 * zMax) return Vector3{0., 1., 0.};
        if (std::abs(z_k) <= 1e-14 * zMax) return Vector3{0., 0., 1.};

        geometrycentral::Vector<double> x(2);
        x(0) = 1. / 3.;
        x(1) = 1. / 3.;

        const int steps = std::max(2, nSteps);
        const double dt = 1. / double(steps - 1);
        const double tol = 1e-12 * zMax;

        for (int iter = 0; iter < steps; ++iter)
        {
            const double t = iter * dt;
            const double omega_ij = omega_ij_0 + (1. - t) * (curvature_ijk_0 - 2. * omega_ij_0 + omega_jk_0 + omega_ki_0) / 3.;
            const double omega_jk = omega_jk_0 + (1. - t) * (curvature_ijk_0 + omega_ij_0 - 2. * omega_jk_0 + omega_ki_0) / 3.;
            const double omega_ki = omega_ki_0 + (1. - t) * (curvature_ijk_0 + omega_ij_0 + omega_jk_0 - 2. * omega_ki_0) / 3.;
            (void)omega_jk;

            const double curvature = t * curvature_ijk_0;

            auto F = [z_i, z_j, z_k, omega_ij, omega_ki, curvature](double bj, double bk)
            {
                const double alpha = bk * curvature + omega_ij;
                const double beta = -(bj * curvature + omega_ki);

                const double cosA = std::cos(alpha);
                const double sinA = std::sin(alpha);
                const double cosB = std::cos(beta);
                const double sinB = std::sin(beta);

                const double q_real = (1. - bj - bk) * z_i + bj * z_j * cosA + bk * z_k * cosB;
                const double q_imag = bj * z_j * sinA + bk * z_k * sinB;

                geometrycentral::Vector<double> y(2);
                y(0) = q_real;
                y(1) = q_imag;

                DenseMatrix<double> dF(2, 2);
                dF(0, 0) = -z_i + z_j * cosA + bk * z_k * curvature * sinB;
                dF(0, 1) = -z_i - bj * z_j * curvature * sinA + z_k * cosB;
                dF(1, 0) = z_j * sinA - bk * z_k * curvature * cosB;
                dF(1, 1) = bj * z_j * curvature * cosA + z_k * sinB;

                return std::make_pair(y, dF);
            };

            auto [Fx, dFx] = F(x(0), x(1));
            size_t newton_steps = 0;
            while (Fx.norm() > tol)
            {
                const double det = dFx(0, 0) * dFx(1, 1) - dFx(0, 1) * dFx(1, 0);
                if (std::abs(det) < 1e-18)
                {
                    std::cerr << "Singular Jacobian while locating singularity." << std::endl;
                    break;
                }

                geometrycentral::Vector<double> dx(2);
                dx(0) = (dFx(1, 1) * Fx(0) - dFx(0, 1) * Fx(1)) / det;
                dx(1) = (-dFx(1, 0) * Fx(0) + dFx(0, 0) * Fx(1)) / det;

                // Damped Newton step to ensure monotone residual decrease
                const double curNorm = Fx.norm();
                double stepScale = 1.0;
                geometrycentral::Vector<double> xNext = x - stepScale * dx;
                auto [FxNext, dFxNext] = F(xNext(0), xNext(1));
                for (int ls = 0; ls < 8 && FxNext.norm() > curNorm; ++ls)
                {
                    stepScale *= 0.5;
                    xNext = x - stepScale * dx;
                    std::tie(FxNext, dFxNext) = F(xNext(0), xNext(1));
                }

                x = xNext;
                Fx = FxNext;
                dFx = dFxNext;

                newton_steps++;
                if (newton_steps > 30)
                {
                    std::cerr << "Failed to find the location of a singularity (residual = " << Fx.norm() << ")." << std::endl;
                    break;
                }
            }
        }

        return Vector3{1. - x(0) - x(1), x(0), x(1)};
    }

    Vector2
        locateEdgeEdgeSingularity(
            Vector2 rij,
            Vector2 rxy,

            Vector2 zix, Vector2 zjx,
            Vector2 zjy, Vector2 ziy
        )
    {

        Vector2 b{-1,0};
        b += rij.conj() * (zjx / zix);

        Vector2 c{-1,0};
        c += rxy.conj() * (ziy / zix);

        Vector2 d{1,0};

        Vector2 a{-1,0};
        a += -b - c;
        a += (rij * rxy).conj() * (zjy / zix);

        // Quadratic Equation α t^2 + β t + γ = 0
        double alpha = (a * c.conj()).y;
        double beta = (a * d.conj() - c * b.conj()).y;
        double gamma = (b * d.conj()).y;

        double disc = beta * beta - 4. * alpha * gamma;
        double t0 = (-beta + sqrt(disc)) / (2. * alpha);
        double t1 = (-beta - sqrt(disc)) / (2. * alpha);

        double t = t1;
        if (t0 >= 0 && t0 <= 1)
            t = t0;

        double s = -(c * t + d).x / (a * t + b).x;
        return Vector2{s,t};
    }


}