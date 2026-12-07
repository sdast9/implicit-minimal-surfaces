#pragma once

// Checks for the mirror detector and the pose-ambiguity / least-motion tie-break of
// computeProcrustesInitialization (matching/spectral_initializer.h).
//
//   bool ok = minimalmatching::runFixTestsSpectral();
//
// Prints one line per check, "[FIX.Sxx] <what>: PASS|FAIL | key=value ...", and returns false if
// any check fails. Every pose cost and cost ratio is printed so the thresholds can be judged.

#include "matching/spectral_initializer.h"
#include "tests/synthetic_meshes.h"

#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/surface_mesh_factories.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace minimalmatching
{
    namespace fixtests_spectral
    {
        // A genus-1 shape with no mirror plane and no rotational symmetry.
        //   centre curve  (1.6 R cos u, R sin u, zSin sin u + zCos2 cos 2u)
        //   tube radius   r (1 + lobe cos u + helix cos(v - 2u))
        // The lobe removes every symmetry that moves u = 0, the cos 2u term removes the half-turn
        // about x, and the helical ridge has a handedness that no rotation can reverse, so the
        // shape cannot be laid on its mirror image. The three principal moments are well separated
        // (ratios about 0.16 and 0.41), so the four-candidate PCA branch is the one exercised.
        inline testing::SyntheticMesh makeChiralTorus(double lobe, double helix, double zSin, double zCos2)
        {
            const double R = 2.0;
            const double r = 0.8;
            return testing::makeTorus(
                32, 16, R, r,
                [=](double u, double v, const geometrycentral::Vector3&) {
                    const double rho = r * (1.0 + lobe * std::cos(u) + helix * std::cos(v - 2.0 * u));
                    const double ring = R + rho * std::cos(v);
                    return geometrycentral::Vector3{
                        1.6 * ring * std::cos(u),
                        ring * std::sin(u),
                        rho * std::sin(v) + zSin * std::sin(u) + zCos2 * std::cos(2.0 * u)};
                });
        }

        // Copy of src with p -> s * Q * (mirrorX ? (-x, y, z) : p) + t. A mirrored copy gets its
        // face winding reversed, so its normals point the same way (out or in) as those of src.
        inline testing::SyntheticMesh makeCopy(const testing::SyntheticMesh& src,
                                               bool mirrorX,
                                               const Eigen::Matrix3d& Q,
                                               double s,
                                               const Eigen::Vector3d& t)
        {
            using geometrycentral::Vector3;
            using namespace geometrycentral::surface;

            std::vector<Vector3> verts(src.mesh->nVertices());
            for (Vertex v : src.mesh->vertices())
            {
                const Vector3 p = src.geom->vertexPositions[v];
                const Eigen::Vector3d q = s * (Q * Eigen::Vector3d(mirrorX ? -p.x : p.x, p.y, p.z)) + t;
                verts[v.getIndex()] = Vector3{q(0), q(1), q(2)};
            }

            std::vector<std::vector<size_t>> faces;
            faces.reserve(src.mesh->nFaces());
            for (Face f : src.mesh->faces())
            {
                std::vector<size_t> idx;
                for (Vertex v : f.adjacentVertices()) idx.push_back(v.getIndex());
                if (mirrorX) std::reverse(idx.begin(), idx.end());
                faces.push_back(std::move(idx));
            }

            testing::SyntheticMesh out;
            std::tie(out.mesh, out.geom) = makeManifoldSurfaceMeshAndGeometry(faces, verts);
            return out;
        }

        inline ProcrustesInitResult runProcrustes(testing::SyntheticMesh& a,
                                                  testing::SyntheticMesh& b,
                                                  const ProcrustesInitOptions& opts = {})
        {
            // Single-threaded: the meshes are small and the result does not depend on the thread count.
            return computeProcrustesInitialization(
                *a.mesh, a.geom->vertexPositions, *b.mesh, b.geom->vertexPositions,
                {}, 25, 1, a.geom.get(), b.geom.get(), opts);
        }

        // Exact (bitwise) equality of everything the function returned before this change.
        inline bool samePoseAndMaps(testing::SyntheticMesh& a,
                                    testing::SyntheticMesh& b,
                                    const ProcrustesInitResult& x,
                                    const ProcrustesInitResult& y)
        {
            using geometrycentral::Vector3;
            using namespace geometrycentral::surface;

            if (x.scale != y.scale || x.rmsSurfaceErr != y.rmsSurfaceErr) return false;
            if (!(x.rotation.array() == y.rotation.array()).all()) return false;
            if (!(x.translation.array() == y.translation.array()).all()) return false;
            for (Vertex v : a.mesh->vertices())
            {
                if (x.vertexMapAtoB[v] != y.vertexMapAtoB[v]) return false;
                if (x.targetFaceAtoB[v] != y.targetFaceAtoB[v]) return false;
                const Vector3 p = x.alignedPosA[v];
                const Vector3 q = y.alignedPosA[v];
                if (p.x != q.x || p.y != q.y || p.z != q.z) return false;
            }
            for (Vertex v : b.mesh->vertices())
            {
                if (x.vertexMapBtoA[v] != y.vertexMapBtoA[v]) return false;
                if (x.targetFaceBtoA[v] != y.targetFaceBtoA[v]) return false;
            }
            return true;
        }

        inline std::string fmtSci(double x)
        {
            std::ostringstream oss;
            oss << std::scientific << std::setprecision(3) << x;
            return oss.str();
        }

        inline std::string fmtFixed(double x, int precision)
        {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(precision) << x;
            return oss.str();
        }

        // "properCost=... improperCost=... improper/proper=... mirrorSuspected=... nearTied=... angleDeg=..."
        inline std::string describe(const ProcrustesInitResult& res)
        {
            const double ratio = (res.bestProperPoseCost > 0.0)
                                     ? (res.bestImproperPoseCost / res.bestProperPoseCost)
                                     : std::numeric_limits<double>::infinity();
            std::ostringstream oss;
            oss << "properCost=" << fmtSci(res.bestProperPoseCost)
                << " improperCost=" << fmtSci(res.bestImproperPoseCost)
                << " improper/proper=" << fmtSci(ratio)
                << " mirrorSuspected=" << (res.mirrorSuspected ? "yes" : "no")
                << " nearTied=" << res.nearTiedProperPoses
                << " poseAmbiguous=" << (res.poseAmbiguous ? "yes" : "no")
                << " angleDeg=" << fmtFixed(res.chosenRotationAngleDeg, 4)
                << " scale=" << fmtFixed(res.scale, 5)
                << " rmsSurfaceErr=" << fmtSci(res.rmsSurfaceErr);
            return oss.str();
        }

        inline double elapsedMs(const std::chrono::high_resolution_clock::time_point& t0)
        {
            return std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
        }
    } // namespace fixtests_spectral

    inline bool runFixTestsSpectral()
    {
        using namespace fixtests_spectral;

        bool allPass = true;

        // Runs one check; `body` returns pass/fail and fills the "key=value" detail text.
        auto check = [&allPass](const std::string& tag,
                                const std::string& what,
                                const std::function<bool(std::string&)>& body) {
            bool pass = false;
            std::string detail;
            try
            {
                pass = body(detail);
            }
            catch (const std::exception& e)
            {
                pass = false;
                detail = std::string("exception: ") + e.what();
            }
            std::cout << tag << " " << what << ": " << (pass ? "PASS" : "FAIL") << " | " << detail << std::endl;
            allPass = allPass && pass;
        };

        // Subject 1 and a second "subject" of the same handedness whose shape parameters differ by
        // about 7-10%, so that neither the proper nor the improper pose of a pair fits exactly.
        testing::SyntheticMesh shape = makeChiralTorus(0.30, 0.25, 0.45, 0.30);
        testing::SyntheticMesh shape2 = makeChiralTorus(0.28, 0.23, 0.42, 0.32);

        const Eigen::Matrix3d identity = Eigen::Matrix3d::Identity();
        const Eigen::Vector3d zero = Eigen::Vector3d::Zero();
        const Eigen::Matrix3d Q = (Eigen::AngleAxisd(0.70, Eigen::Vector3d::UnitZ()) *
                                   Eigen::AngleAxisd(-0.40, Eigen::Vector3d::UnitY()) *
                                   Eigen::AngleAxisd(0.55, Eigen::Vector3d::UnitX()))
                                      .toRotationMatrix();
        const double qAngleDeg = Eigen::AngleAxisd(Q).angle() * (180.0 / 3.14159265358979323846);
        const double s = 1.37;
        const Eigen::Vector3d t(0.8, -1.9, 2.6);

        // ---- 1. Mirror images must be flagged -------------------------------------------------
        check("[FIX.S1a]", "Mirror detector, exact mirror image (x -> -x, faces re-oriented)",
              [&](std::string& detail) {
                  testing::SyntheticMesh mirrored = makeCopy(shape, true, identity, 1.0, zero);
                  const ProcrustesInitResult res = runProcrustes(shape, mirrored);
                  detail = describe(res);
                  return res.mirrorSuspected;
              });

        check("[FIX.S1b]", "Mirror detector, mirror image then rotated + scaled + translated",
              [&](std::string& detail) {
                  testing::SyntheticMesh mirrored = makeCopy(shape, true, Q, s, t);
                  const ProcrustesInitResult res = runProcrustes(shape, mirrored);
                  detail = describe(res);
                  return res.mirrorSuspected;
              });

        check("[FIX.S1c]", "Mirror detector, mirror image of a second subject (inexact fit), rotated",
              [&](std::string& detail) {
                  testing::SyntheticMesh mirrored2 = makeCopy(shape2, true, Q, s, t);
                  const ProcrustesInitResult res = runProcrustes(shape, mirrored2);
                  detail = describe(res);
                  return res.mirrorSuspected;
              });

        // ---- 2. Same-handed pairs must not be flagged -----------------------------------------
        check("[FIX.S2a]", "No mirror / no ambiguity, rotated + scaled + translated copy",
              [&](std::string& detail) {
                  testing::SyntheticMesh moved = makeCopy(shape, false, Q, s, t);
                  const ProcrustesInitResult res = runProcrustes(shape, moved);
                  const double angleErr = std::abs(res.chosenRotationAngleDeg - qAngleDeg);
                  const double scaleErr = std::abs(res.scale - s) / s;
                  detail = describe(res) + " expectedAngleDeg=" + fmtFixed(qAngleDeg, 4) +
                           " angleErrDeg=" + fmtSci(angleErr) + " scaleRelErr=" + fmtSci(scaleErr);
                  return !res.mirrorSuspected && !res.poseAmbiguous && res.nearTiedProperPoses == 1 &&
                         angleErr < 0.5 && scaleErr < 1e-3;
              });

        check("[FIX.S2b]", "No mirror, second subject of the same handedness (inexact fit), rotated",
              [&](std::string& detail) {
                  testing::SyntheticMesh moved2 = makeCopy(shape2, false, Q, s, t);
                  const ProcrustesInitResult res = runProcrustes(shape, moved2);
                  detail = describe(res);
                  return !res.mirrorSuspected;
              });

        check("[FIX.S2c]", "Detector and tie options leave a single-winner pose bitwise unchanged",
              [&](std::string& detail) {
                  testing::SyntheticMesh moved2 = makeCopy(shape2, false, Q, s, t);

                  const auto tOn0 = std::chrono::high_resolution_clock::now();
                  const ProcrustesInitResult withDetector = runProcrustes(shape, moved2);
                  const double msOn = elapsedMs(tOn0);

                  ProcrustesInitOptions noDetector;
                  noDetector.detectMirror = false;
                  const auto tOff0 = std::chrono::high_resolution_clock::now();
                  const ProcrustesInitResult withoutDetector = runProcrustes(shape, moved2, noDetector);
                  const double msOff = elapsedMs(tOff0);

                  ProcrustesInitOptions legacy;
                  legacy.detectMirror = false;
                  legacy.poseTieRelTol = 0.0;
                  const ProcrustesInitResult legacyRes = runProcrustes(shape, moved2, legacy);

                  const bool sameWithoutDetector = samePoseAndMaps(shape, moved2, withDetector, withoutDetector);
                  // Only comparable when the default run found a single clear winner.
                  const bool singleWinner = (withDetector.nearTiedProperPoses == 1);
                  const bool sameAsLegacy = !singleWinner || samePoseAndMaps(shape, moved2, withDetector, legacyRes);
                  const bool detectorOffIsSilent = !withoutDetector.mirrorSuspected &&
                                                   withoutDetector.bestImproperPoseCost == 0.0 &&
                                                   withoutDetector.bestProperPoseCost == withDetector.bestProperPoseCost;

                  detail = std::string("detectorOnVsOffIdentical=") + (sameWithoutDetector ? "yes" : "no") +
                           " tieLogicOffIdentical=" + (singleWinner ? (sameAsLegacy ? "yes" : "no") : "n/a(tied)") +
                           " detectorOffIsSilent=" + (detectorOffIsSilent ? "yes" : "no") +
                           " nearTied=" + std::to_string(withDetector.nearTiedProperPoses) +
                           " msDetectorOn=" + fmtFixed(msOn, 2) + " msDetectorOff=" + fmtFixed(msOff, 2);
                  return sameWithoutDetector && sameAsLegacy && detectorOffIsSilent;
              });

        // ---- 3. Symmetric shape against an identical, identically posed copy ------------------
        // A 16 x 12 torus of revolution: its vertex set is carried onto itself by quarter turns
        // about z (16 is divisible by 4), so several proper poses fit exactly, and it has mirror
        // planes, so the reflected candidates fit exactly too.
        check("[FIX.S3a]", "Symmetric torus vs identical copy: ambiguous, least motion, no mirror flag",
              [&](std::string& detail) {
                  testing::SyntheticMesh torusA = testing::makeTorus(16, 12);
                  testing::SyntheticMesh torusB = testing::makeTorus(16, 12);
                  const ProcrustesInitResult res = runProcrustes(torusA, torusB);
                  detail = describe(res);
                  return !res.mirrorSuspected && res.poseAmbiguous && res.nearTiedProperPoses > 1 &&
                         res.chosenRotationAngleDeg < 0.5;
              });

        check("[FIX.S3b]", "Symmetric torus, poseTieRelTol = 0 switches the tie logic off",
              [&](std::string& detail) {
                  testing::SyntheticMesh torusA = testing::makeTorus(16, 12);
                  testing::SyntheticMesh torusB = testing::makeTorus(16, 12);
                  ProcrustesInitOptions noTies;
                  noTies.poseTieRelTol = 0.0;
                  const ProcrustesInitResult res = runProcrustes(torusA, torusB, noTies);
                  // angleDeg here is whatever the cost order alone picks (0, 90 or 180 degrees).
                  detail = describe(res);
                  return !res.poseAmbiguous && res.nearTiedProperPoses == 1 && !res.mirrorSuspected;
              });

        std::cout << "FIX TESTS SPECTRAL OVERALL: " << (allPass ? "PASS" : "FAIL") << std::endl;
        return allPass;
    }
} // namespace minimalmatching
