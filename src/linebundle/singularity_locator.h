#pragma once

#include "geometrycentral/utilities/vector3.h"
#include "geometrycentral/utilities/vector2.h"

#include <cmath>
#include <limits>

using geometrycentral::Vector3;
using geometrycentral::Vector2;

namespace minimalmatching
{
    constexpr double kWindingIntegralityTol = 1e-3;

    struct CheckedWinding
    {
        int degree = 0;
        double residual = 0.0;
        bool integral = true;
    };

    // Rounds a discrete winding number (index_twoform / (2*pi)) to the nearest integer and checks
    // that it is finite and within `tol` of an integer.
    inline CheckedWinding roundCheckedWinding(double windingVal, double tol = kWindingIntegralityTol)
    {
        if (!std::isfinite(windingVal))
        {
            return CheckedWinding{0, std::numeric_limits<double>::infinity(), false};
        }
        const double rounded = std::rint(windingVal);
        const double residual = std::abs(windingVal - rounded);
        return CheckedWinding{static_cast<int>(rounded), residual, residual <= tol};
    }

    // Extracts the barycentric coordinates of a singularity in a face by
    // a homotopy continuation method
    Vector3
    locateSingularity(
        double omega_ij_0,
        double omega_jk_0,
        double omega_ki_0,

        double curvature_ijk_0,

        double z_i, double z_j, double z_k,

        int nSteps = 10
    );

    // Extracts the barycentric coordinates of a singularity in a (flat) edge-edge face by
    // solving a quadratic equation
    Vector2
    locateEdgeEdgeSingularity(
        Vector2 rij,
        Vector2 rxy,

        Vector2 zix, Vector2 zjx,
        Vector2 zjy, Vector2 ziy
    );

}