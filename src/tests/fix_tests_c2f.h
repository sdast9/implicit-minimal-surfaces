#pragma once

// Fault-injection checks for the warm-started banded refinement (matching/coarse_to_fine.h), finding B10.
//
//   bool ok = minimalmatching::runFixTestsCoarseToFine();
//
// The warm start receives the previous iteration's correspondence. Entries of that correspondence can be
// empty (a vertex whose slice did not resolve). Such a vertex used to be sent to vertex 0 / face 0 of the
// other mesh. These tests blank a few entries of a known-good correspondence and check that the blanked
// vertices are filled from their neighbours, counted, and end up where they belong.
//
// Measured on the scenario of FIX.B10b (1,550-vertex genus-2 pair, 12 + 2 blank entries): the code before
// the fix returned a map with 28 + 73 vertices unmapped; this code returns a complete map within 0.09 mean
// edge lengths of the truth. On the 398-vertex mesh the old code recovered (error 0.11 h), so the small
// mesh does not tell the two apart.

#include "matching/coarse_to_fine.h"
#include "tests/synthetic_meshes.h"

#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/surface_point.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <algorithm>
#include <exception>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace minimalmatching
{
    namespace fixtests_c2f
    {
        struct WarmStartFaultResult
        {
            bool ran = false;
            std::string error;
            double meanEdge = 0.0;
            double maxErrBlanked = 0.0; // distance from the truth, blanked vertices only
            double maxErrAll = 0.0;
            size_t nVertices = 0;
            size_t missingA = 0, missingB = 0;
            CoarseToFineResult res;
        };

        // Two identical genus-2 meshes, the identity as previous correspondence, and the listed entries blanked.
        inline WarmStartFaultResult runWarmStartWithBlanks(const std::vector<size_t>& blankA,
                                                           const std::vector<size_t>& blankB, size_t Nu = 16,
                                                           size_t Nv = 12)
        {
            using namespace geometrycentral;
            using namespace geometrycentral::surface;

            WarmStartFaultResult out;
            testing::SyntheticMesh A = testing::makeDoubleTorus(Nu, Nv);
            testing::SyntheticMesh B = testing::makeDoubleTorus(Nu, Nv);
            out.nVertices = A.mesh->nVertices();
            A.geom->requireEdgeLengths();
            out.meanEdge = A.geom->edgeLengths.raw().mean();

            VertexData<SurfacePoint> prevA(*A.mesh), prevB(*B.mesh);
            for (size_t v = 0; v < A.mesh->nVertices(); ++v)
            {
                prevA[A.mesh->vertex(v)] = SurfacePoint(B.mesh->vertex(v));
                prevB[B.mesh->vertex(v)] = SurfacePoint(A.mesh->vertex(v));
            }
            for (size_t v : blankA) prevA[A.mesh->vertex(v)] = SurfacePoint();
            for (size_t v : blankB) prevB[B.mesh->vertex(v)] = SurfacePoint();

            WarmStartHint hint;
            hint.prevExtPosA = &prevA;
            hint.prevExtPosB = &prevB;
            CoarseToFineOptions opts;
            opts.verbose = false;

            try
            {
                out.res = runWarmStartedBandedRefinement(*A.mesh, *A.geom, *B.mesh, *B.geom, hint, {}, opts);
                out.ran = true;
            }
            catch (const std::exception& e)
            {
                out.error = e.what();
                return out;
            }

            out.missingA = out.res.stats.extractionStats.missingA;
            out.missingB = out.res.stats.extractionStats.missingB;
            if (out.res.extPosA.size() != A.mesh->nVertices()) return out; // no map was produced
            for (size_t v = 0; v < A.mesh->nVertices(); ++v)
            {
                const SurfacePoint sp = out.res.extPosA[A.mesh->vertex(v)];
                if (sp == SurfacePoint()) continue;
                const Vector3 image = sp.interpolate(B.geom->vertexPositions);
                const double err = (image - B.geom->vertexPositions[B.mesh->vertex(v)]).norm();
                out.maxErrAll = std::max(out.maxErrAll, err);
                if (std::find(blankA.begin(), blankA.end(), v) != blankA.end())
                {
                    out.maxErrBlanked = std::max(out.maxErrBlanked, err);
                }
            }
            return out;
        }
    } // namespace fixtests_c2f

    inline bool runFixTestsCoarseToFine()
    {
        using namespace fixtests_c2f;
        bool allPass = true;
        auto report = [&](const char* id, const char* what, bool ok, const std::string& detail) {
            allPass = allPass && ok;
            std::cout << "[" << id << "] " << what << ": " << (ok ? "PASS" : "FAIL") << " | " << detail << std::endl;
        };

        // 12 blank entries spread over A and 2 over B, on a 1,550-vertex mesh. Vertex 0 stays mapped: the old
        // code sent every blank entry there.
        const size_t Nu = 32, Nv = 24;
        const size_t n = testing::makeDoubleTorus(Nu, Nv).mesh->nVertices();
        std::vector<size_t> blankA;
        for (size_t k = 1; k <= 12; ++k) blankA.push_back((k * n) / 13);
        const std::vector<size_t> blankB = {n / 3, (2 * n) / 3};
        {
            const WarmStartFaultResult r = runWarmStartWithBlanks(blankA, blankB, Nu, Nv);
            std::ostringstream os;
            if (!r.ran)
            {
                os << "threw: " << r.error;
            }
            else
            {
                os << std::fixed << std::setprecision(3) << "inpainted=(" << r.res.stats.warmStartInpaintedA << ","
                   << r.res.stats.warmStartInpaintedB << "), missing=(" << r.missingA << "," << r.missingB
                   << "), stokesAborted=" << (r.res.stats.stokesAborted ? "yes" : "no") << ", maxErrBlanked="
                   << r.maxErrBlanked / r.meanEdge << "h, maxErrAll=" << r.maxErrAll / r.meanEdge << "h";
            }
            report("FIX.B10a", "Blank warm-start entries are counted",
                   r.ran && r.res.stats.warmStartInpaintedA == blankA.size() &&
                       r.res.stats.warmStartInpaintedB == blankB.size(),
                   os.str());
            report("FIX.B10b", "Blank warm-start entries end up next to their true position",
                   r.ran && !r.res.stats.stokesAborted && r.missingA == 0 && r.missingB == 0 &&
                       r.maxErrBlanked <= 0.5 * r.meanEdge,
                   os.str());
        }
        {
            // A previous correspondence with nothing in it must be refused, not treated as "all at vertex 0".
            std::vector<size_t> all;
            const size_t nSmall = testing::makeDoubleTorus().mesh->nVertices();
            for (size_t v = 0; v < nSmall; ++v) all.push_back(v);
            const WarmStartFaultResult r = runWarmStartWithBlanks(all, {});
            report("FIX.B10c", "An empty previous correspondence is refused",
                   !r.ran && r.error.find("empty") != std::string::npos,
                   r.ran ? std::string("ran to completion") : ("threw: " + r.error));
        }
        return allPass;
    }
} // namespace minimalmatching
