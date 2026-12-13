#include <cstdlib>
#include "tests/synthetic_meshes.h"
#include "tests/validation_metrics.h"

#include "atlas/cohort_atlas.h"
#include "atlas/shape_model.h"
#include "linebundle/coexact_solver.h"
#include "linebundle/cohomology.h"
#include "linebundle/connection_laplacian.h"
#include "linebundle/poincare_bundle.h"
#include "linebundle/singularity_locator.h"
#include "matching/banded_poincare_solver.h"
#include "matching/coarse_to_fine.h"
#include "matching/minimal_matching.h"
#include "matching/spectral_initializer.h"
#include "topology/hole_capper.h"
#include "topology/topology_preflight.h"
#include "topology/topology_preserving_decimator.h"
#include "utilities/landmark_io.h"
#include "utilities/parallel_for.h"
#include "utilities/vtk_io.h"

#include "geometrycentral/surface/integer_coordinates_intrinsic_triangulation.h"
#include "geometrycentral/surface/meshio.h"
#include "tests/fix_tests.h"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#if defined(__APPLE__)
#include <mach/mach.h>
#include <sys/resource.h>
#endif

using namespace geometrycentral;
using namespace geometrycentral::surface;
using namespace minimalmatching;
using namespace minimalmatching::testing;

static double wrapAnglePi(double a)
{
    a = std::fmod(a + M_PI, 2.0 * M_PI);
    if (a <= 0.0) a += 2.0 * M_PI;
    return a - M_PI;
}

static Vector3 rotateXYZ(const Vector3& p, double rx, double ry, double rz)
{
    double cx = std::cos(rx), sx = std::sin(rx);
    double cy = std::cos(ry), sy = std::sin(ry);
    double cz = std::cos(rz), sz = std::sin(rz);
    Vector3 q{p.x, cx * p.y - sx * p.z, sx * p.y + cx * p.z};
    Vector3 r{cy * q.x + sy * q.z, q.y, -sy * q.x + cy * q.z};
    return Vector3{cz * r.x - sz * r.y, sz * r.x + cz * r.y, r.z};
}

static void printMetricsLine(const std::string& tag,
                             bool pass,
                             const CorrespondenceMetrics& m,
                             double energyGL,
                             double elapsedMs,
                             bool showGT = false)
{
    std::cout << tag << ": " << (pass ? "PASS" : "FAIL")
              << " | slicesA=" << m.stats.uniquePlusOneA << "/" << m.stats.nSlicesA
              << " (miss=" << m.stats.missingA << ",extra=" << m.stats.extraVortexSlicesA << ")"
              << " slicesB=" << m.stats.uniquePlusOneB << "/" << m.stats.nSlicesB
              << " (miss=" << m.stats.missingB << ",extra=" << m.stats.extraVortexSlicesB << ")"
              << " | E_GL=" << std::fixed << std::setprecision(4) << energyGL
              << " | symDir=" << std::setprecision(4) << m.symDirichletAvg
              << " (excess=" << (m.symDirichletAvg - 2.0) << ")"
              << " | invF=" << m.invertedFacesA << "/" << m.totalFacesA
              << "," << m.invertedFacesB << "/" << m.totalFacesB
              << " | RT_mean=" << std::setprecision(4) << m.roundTripMeanA / m.meanEdgeA << "h"
              << ",RT_max=" << m.roundTripMaxA / m.meanEdgeA << "h";
    if (showGT)
    {
        std::cout << " | GT_mean=" << m.gtErrMean / m.meanEdgeB << "h"
                  << ",GT_max=" << m.gtErrMax / m.meanEdgeB << "h";
    }
    std::cout << " | Phi_ok=" << (m.homologyExact ? "YES" : "NO")
              << " | t=" << std::setprecision(0) << elapsedMs << "ms" << std::endl;
}

// ============================================================================
// STAGE 0
// ============================================================================
static bool runStage0()
{
    std::cout << "\n============================================================" << std::endl;
    std::cout << "STAGE 0: Codebase Hygiene Fixes Verification" << std::endl;
    std::cout << "============================================================" << std::endl;

    bool allPass = true;

    // 0.1 locateSingularity accuracy on curved triangles
    {
        std::mt19937 rng(42);
        std::uniform_real_distribution<double> baryDist(0.08, 0.78);
        std::uniform_real_distribution<double> curvDist(-1.2, 1.2);
        std::uniform_real_distribution<double> ampDist(0.3, 2.5);
        std::uniform_real_distribution<double> phaseDist(-M_PI, M_PI);

        double maxResidual = 0.0;
        double maxBaryErr = 0.0;
        int nTested = 0;
        int nFailedInside = 0;

        for (int t = 0; t < 250; ++t)
        {
            double bi_true = baryDist(rng);
            double bj_true = baryDist(rng) * (1.0 - bi_true - 0.05) + 0.025;
            double bk_true = 1.0 - bi_true - bj_true;
            if (bi_true < 0.05 || bj_true < 0.05 || bk_true < 0.05)
            {
                bi_true = 0.25; bj_true = 0.35; bk_true = 0.40;
            }
            double K = curvDist(rng);
            double z_j = ampDist(rng), z_k = ampDist(rng);
            double theta_j = phaseDist(rng), theta_k = phaseDist(rng);
            std::complex<double> v = -(bj_true * z_j * std::polar(1.0, theta_j) +
                                       bk_true * z_k * std::polar(1.0, theta_k));
            if (std::abs(v) < 0.1) continue;
            double shift = std::arg(v);
            theta_j -= shift;
            theta_k -= shift;
            double z_i = std::abs(v) / bi_true;

            double omega_ij = wrapAnglePi(theta_j - bk_true * K);
            double omega_ki = wrapAnglePi(-theta_k - bj_true * K);
            double omega_jk = wrapAnglePi(2.0 * M_PI - K - omega_ij - omega_ki);
            int deg = static_cast<int>(std::rint((omega_ij + omega_jk + omega_ki + K) / (2.0 * M_PI)));
            if (deg != 1) continue;

            nTested++;
            Vector3 bary = locateSingularity(omega_ij, omega_jk, omega_ki, K, z_i, z_j, z_k, 10);
            double bj = bary.y, bk = bary.z;
            double alpha = bk * K + omega_ij;
            double beta = -(bj * K + omega_ki);
            double qr = (1.0 - bj - bk) * z_i + bj * z_j * std::cos(alpha) + bk * z_k * std::cos(beta);
            double qi = bj * z_j * std::sin(alpha) + bk * z_k * std::sin(beta);
            double res = std::hypot(qr, qi) / std::max({z_i, z_j, z_k});
            double bErr = (bary - Vector3{bi_true, bj_true, bk_true}).norm();
            maxResidual = std::max(maxResidual, res);
            maxBaryErr = std::max(maxBaryErr, bErr);
            if (bary.x < -1e-6 || bary.y < -1e-6 || bary.z < -1e-6) nFailedInside++;
        }

        bool pass = (maxResidual < 1e-10) && (maxBaryErr < 1e-10) && (nFailedInside == 0);
        allPass = allPass && pass;
        std::cout << "[0.1] locateSingularity (" << nTested << " curved triangles): " << (pass ? "PASS" : "FAIL")
                  << " | max_rel_res=" << std::scientific << std::setprecision(3) << maxResidual
                  << ", max_bary_err=" << maxBaryErr
                  << ", outside=" << nFailedInside << std::endl;
    }

    // 0.2 PinnedCoexactSolver across g=0, g=1, g=2
    {
        auto checkCoexact = [&](const std::string& label, SyntheticMesh& sm, int expG) -> bool {
            PinnedCoexactSolver solver(*sm.mesh, *sm.geom);
            sm.geom->requireFaceAreas();
            sm.geom->requireDECOperators();
            Vector<double> rhs = sm.geom->faceAreas.raw() * (2.0 * M_PI / sm.geom->faceAreas.raw().sum());
            rhs(0) -= 2.0 * M_PI;
            Vector<double> alpha = solver.solve1Form(rhs);
            double divErr = (sm.geom->d1 * alpha - rhs).lpNorm<Eigen::Infinity>();
            double orthErr = (sm.geom->d0.transpose() * solver.star1Weights().asDiagonal() * alpha).lpNorm<Eigen::Infinity>();
            bool ok = (sm.mesh->genus() == expG) && (divErr < 1e-12) && (orthErr < 1e-12);
            std::cout << "[0.2] PinnedCoexactSolver (" << label << ", V=" << sm.mesh->nVertices()
                      << ", F=" << sm.mesh->nFaces() << ", g=" << sm.mesh->genus() << "): "
                      << (ok ? "PASS" : "FAIL")
                      << " | ||d1*a - rhs||_inf=" << std::scientific << std::setprecision(3) << divErr
                      << ", ||d0^T*star1*a||_inf=" << orthErr << std::endl;
            return ok;
        };
        auto s0 = makeIcosphere(2);
        auto t1 = makeTorus(16, 12);
        auto t2 = makeDoubleTorus(16, 12);
        allPass = allPass && checkCoexact("g=0 icosphere", s0, 0);
        allPass = allPass && checkCoexact("g=1 torus", t1, 1);
        allPass = allPass && checkCoexact("g=2 double_torus", t2, 2);
    }

    // 0.3 Genus-0 regression test
    {
        auto sA = makeIcosphere(1);
        auto sB = makeIcosphere(1);
        MinimalMatchingSolver solver(*sA.mesh, *sB.mesh, *sA.geom, *sB.geom, *sA.geom, *sB.geom);
        solver.options.verbose = false;
        solver.options.maxIterations = 100;
        solver.closestPointInitialization(sA.geom->vertexPositions, sB.geom->vertexPositions);
        solver.optimize(50.0);
        ExtractionStats st;
        auto [posA, posB] = solver.extractCorrespondence(&st);
        double maxErr = 0.0;
        for (Vertex vA : sA.mesh->vertices())
        {
            if (posA[vA] != SurfacePoint())
                maxErr = std::max(maxErr, (posA[vA].interpolate(sB.geom->vertexPositions) - sA.geom->vertexPositions[vA]).norm());
        }
        bool pass = (st.uniquePlusOneA == st.nSlicesA) && (st.uniquePlusOneB == st.nSlicesB) && (maxErr < 0.15);
        allPass = allPass && pass;
        std::cout << "[0.3] Genus-0 regression (V=42 icosphere): " << (pass ? "PASS" : "FAIL")
                  << " | slicesA=" << st.uniquePlusOneA << "/" << st.nSlicesA
                  << ", slicesB=" << st.uniquePlusOneB << "/" << st.nSlicesB
                  << ", max_pos_err=" << std::fixed << std::setprecision(4) << maxErr << std::endl;
    }

    std::cout << "STAGE 0 OVERALL: " << (allPass ? "PASS" : "FAIL") << std::endl;
    return allPass;
}

// ============================================================================
// STAGE 1: Exact L_Phi Construction & g = 1 Identity / Isometry Sanity Check
// ============================================================================
static bool runStage1()
{
    std::cout << "\n============================================================" << std::endl;
    std::cout << "STAGE 1: Exact L_Phi Construction & g=1 Torus Sanity Check" << std::endl;
    std::cout << "============================================================" << std::endl;

    bool allPass = true;

    // --- 1.1 CohomologyBasis verification on g=1 torus and g=2 double torus ---
    auto verifyCohomology = [&](const std::string& label, SyntheticMesh& sm, int expG) -> bool {
        CohomologyBasis cohom;
        cohom.build(*sm.mesh, *sm.geom);
        sm.geom->requireDECOperators();
        sm.geom->requireEdgeIndices();

        const int twoG = 2 * expG;
        double d1nErr = (sm.geom->d1 * cohom.integerCocycles.cast<double>()).lpNorm<Eigen::Infinity>();
        double d1etaErr = (sm.geom->d1 * cohom.harmonicForms).lpNorm<Eigen::Infinity>();
        double coclosedErr = (sm.geom->d0.transpose() * cohom.star1Weights.asDiagonal() * cohom.harmonicForms).lpNorm<Eigen::Infinity>();
        Eigen::MatrixXd periodMat = cohom.harmonicForms.transpose() * cohom.loopChains.cast<double>();
        double periodErr = (periodMat - Eigen::MatrixXd::Identity(twoG, twoG)).lpNorm<Eigen::Infinity>();
        bool skewOK = (cohom.J == -cohom.J.transpose());
        double detJ = cohom.J.cast<double>().determinant();

        // Also check Whitney wedge integral int_M W(eta_j) ^ W(eta_k) == cupMatrix(j, k)
        Eigen::MatrixXd wedgeEta = Eigen::MatrixXd::Zero(twoG, twoG);
        for (Face f : sm.mesh->faces())
        {
            Halfedge h0 = f.halfedge();
            Halfedge h2 = h0.next().next();
            Eigen::Index e0 = static_cast<Eigen::Index>(sm.geom->edgeIndices[h0.edge()]);
            Eigen::Index e2 = static_cast<Eigen::Index>(sm.geom->edgeIndices[h2.edge()]);
            double s0 = (h0 == h0.edge().halfedge()) ? 1.0 : -1.0;
            double s2 = (h2 == h2.edge().halfedge()) ? 1.0 : -1.0;
            for (int j = 0; j < twoG; ++j)
            {
                double aj0 = s0 * cohom.harmonicForms(e0, j);
                double aj2 = s2 * cohom.harmonicForms(e2, j);
                for (int k = 0; k < twoG; ++k)
                {
                    double bk0 = s0 * cohom.harmonicForms(e0, k);
                    double bk2 = s2 * cohom.harmonicForms(e2, k);
                    wedgeEta(j, k) += 0.5 * (aj2 * bk0 - aj0 * bk2);
                }
            }
        }
        double wedgeErr = (wedgeEta - cohom.cupMatrix.cast<double>()).lpNorm<Eigen::Infinity>();

        bool ok = (cohom.genus == expG) && (d1nErr < 1e-14) && (d1etaErr < 1e-12) &&
                  (coclosedErr < 1e-12) && (periodErr < 1e-10) && skewOK &&
                  (std::abs(std::abs(detJ) - 1.0) < 1e-9) && (wedgeErr < 1e-10);
        std::cout << "[1.1] CohomologyBasis (" << label << ", g=" << cohom.genus << "): " << (ok ? "PASS" : "FAIL")
                  << " | d1*n=" << std::scientific << std::setprecision(2) << d1nErr
                  << ", d1*eta=" << d1etaErr
                  << ", d0^T*s1*eta=" << coclosedErr
                  << ", |<eta,c>-I|=" << periodErr
                  << ", wedgeErr=" << wedgeErr
                  << ", det(J)=" << std::fixed << std::setprecision(0) << detJ << std::endl;
        return ok;
    };

    {
        auto t1 = makeTorus(16, 14);
        auto t2 = makeDoubleTorus(16, 12);
        allPass = allPass && verifyCohomology("g=1 torus V=224", t1, 1);
        allPass = allPass && verifyCohomology("g=2 double_torus V=398", t2, 2);
    }

    // --- 1.2 PoincareBundleConnection: Holonomies, FD Gradient Check, 4D Gauge Invariance ---
    auto verifyPoincareBundle = [&](const std::string& label, SyntheticMesh& smA, SyntheticMesh& smB,
                                    const Eigen::MatrixXi& Phi) -> bool {
        CohomologyBasis cohomA, cohomB;
        cohomA.build(*smA.mesh, *smA.geom);
        cohomB.build(*smB.mesh, *smB.geom);
        PinnedCoexactSolver ceA(*smA.mesh, *smA.geom);
        PinnedCoexactSolver ceB(*smB.mesh, *smB.geom);

        PoincareBundleConnection pb;
        pb.build(*smA.mesh, *smA.geom, cohomA, ceA, *smB.mesh, *smB.geom, cohomB, ceB, Phi);

        const int twoG = 2 * cohomA.genus;
        std::mt19937 rng(1234);
        std::uniform_real_distribution<double> randU(-1.5, 1.5);
        Vector<double> cA(twoG), cB(twoG);
        for (int k = 0; k < twoG; ++k) { cA(k) = randU(rng); cB(k) = randU(rng); }

        smA.geom->requireVertexIndices();
        smA.geom->requireEdgeIndices();
        smA.geom->requireFaceIndices();
        smB.geom->requireVertexIndices();
        smB.geom->requireEdgeIndices();
        smB.geom->requireFaceIndices();

        // 1.2a Holonomy checks on ALL 3 types of 2-cells
        double maxHolA = 0.0;
        for (Vertex w : smB.mesh->vertices())
        {
            size_t iW = smB.geom->vertexIndices[w];
            for (Face fA : smA.mesh->faces())
            {
                double hol = 0.0;
                for (Halfedge he : fA.adjacentHalfedges())
                    hol += pb.halfedgeAngleA(he, iW, smA.geom->edgeIndices, cA);
                double target = pb.baseCurvatureA()(static_cast<Eigen::Index>(smA.geom->faceIndices[fA]));
                maxHolA = std::max(maxHolA, std::abs(wrapAnglePi(hol - target)));
            }
        }

        double maxHolB = 0.0;
        for (Vertex v : smA.mesh->vertices())
        {
            size_t iV = smA.geom->vertexIndices[v];
            for (Face fB : smB.mesh->faces())
            {
                double hol = 0.0;
                for (Halfedge he : fB.adjacentHalfedges())
                    hol += pb.halfedgeAngleB(iV, he, smB.geom->edgeIndices, cB);
                double target = pb.baseCurvatureB()(static_cast<Eigen::Index>(smB.geom->faceIndices[fB]));
                maxHolB = std::max(maxHolB, std::abs(wrapAnglePi(hol - target)));
            }
        }

        double maxHolMixed = 0.0;
        for (Edge eA : smA.mesh->edges())
        {
            size_t iEA = smA.geom->edgeIndices[eA];
            size_t v1 = smA.geom->vertexIndices[eA.halfedge().tailVertex()];
            size_t v2 = smA.geom->vertexIndices[eA.halfedge().tipVertex()];
            for (Edge eB : smB.mesh->edges())
            {
                size_t iEB = smB.geom->edgeIndices[eB];
                size_t w1 = smB.geom->vertexIndices[eB.halfedge().tailVertex()];
                size_t w2 = smB.geom->vertexIndices[eB.halfedge().tipVertex()];
                double hol = pb.edgeAngleA(iEA, w1, cA) + pb.edgeAngleB(v2, iEB, cB)
                           - pb.edgeAngleA(iEA, w2, cA) - pb.edgeAngleB(v1, iEB, cB);
                double target = pb.mixedQuadCurvature(iEA, iEB);
                maxHolMixed = std::max(maxHolMixed, std::abs(wrapAnglePi(hol - target)));
            }
        }

        // 1.2b Finite-difference gradient verification (psi and cA, cB)
        // Use a smooth+perturbed complex section so E0 and dE/dc are well-scaled (no white-noise cancellation)
        const Eigen::Index nVA = static_cast<Eigen::Index>(smA.mesh->nVertices());
        const Eigen::Index nVB = static_cast<Eigen::Index>(smB.mesh->nVertices());
        DenseMatrix<std::complex<double>> Z(nVA, nVB);
        for (Eigen::Index i = 0; i < nVA; ++i)
        {
            const Vector3& pA = smA.geom->vertexPositions[smA.mesh->vertex(static_cast<size_t>(i))];
            for (Eigen::Index j = 0; j < nVB; ++j)
            {
                const Vector3& pB = smB.geom->vertexPositions[smB.mesh->vertex(static_cast<size_t>(j))];
                double re = std::cos(2.0 * pA.x - 1.5 * pB.y) + 0.15 * randU(rng);
                double im = std::sin(1.7 * pA.y + 2.3 * pB.x) + 0.15 * randU(rng);
                Z(i, j) = std::complex<double>(re, im);
            }
        }

        DenseMatrix<std::complex<double>> gradZ;
        Vector<double> gradCA, gradCB;
        double E0 = pb.dirichletEnergyAndGradient(Z, cA, cB, gradZ, gradCA, gradCB);

        const double epsFD = 1e-4;
        // Directional derivative along a random complex perturbation dZ (O(1) entries)
        DenseMatrix<std::complex<double>> dZ(nVA, nVB);
        for (Eigen::Index i = 0; i < nVA; ++i)
            for (Eigen::Index j = 0; j < nVB; ++j)
                dZ(i, j) = std::complex<double>(randU(rng), randU(rng));
        double EpZ = pb.dirichletEnergy(Z + epsFD * dZ, cA, cB);
        double EmZ = pb.dirichletEnergy(Z - epsFD * dZ, cA, cB);
        double Ep2Z = pb.dirichletEnergy(Z + 2.0 * epsFD * dZ, cA, cB);
        double Em2Z = pb.dirichletEnergy(Z - 2.0 * epsFD * dZ, cA, cB);
        double fdDirZ = (-Ep2Z + 8.0 * EpZ - 8.0 * EmZ + Em2Z) / (12.0 * epsFD);
        double anDirZ = (gradZ.array().real() * dZ.array().real() + gradZ.array().imag() * dZ.array().imag()).sum();
        double relGradZ = std::abs(fdDirZ - anDirZ) / std::max(1e-8, std::abs(anDirZ));

        // Individual coordinate checks for every cA and cB entry using 4th-order central FD
        double maxRelGradC = 0.0;
        for (int k = 0; k < twoG; ++k)
        {
            Vector<double> cAp = cA, cAm = cA, cAp2 = cA, cAm2 = cA;
            cAp(k) += epsFD; cAm(k) -= epsFD;
            cAp2(k) += 2.0 * epsFD; cAm2(k) -= 2.0 * epsFD;
            double fd = (-pb.dirichletEnergy(Z, cAp2, cB) + 8.0 * pb.dirichletEnergy(Z, cAp, cB)
                         - 8.0 * pb.dirichletEnergy(Z, cAm, cB) + pb.dirichletEnergy(Z, cAm2, cB)) / (12.0 * epsFD);
            double rel = std::abs(fd - gradCA(k)) / std::max(1e-6, std::abs(gradCA(k)));
            maxRelGradC = std::max(maxRelGradC, rel);

            Vector<double> cBp = cB, cBm = cB, cBp2 = cB, cBm2 = cB;
            cBp(k) += epsFD; cBm(k) -= epsFD;
            cBp2(k) += 2.0 * epsFD; cBm2(k) -= 2.0 * epsFD;
            fd = (-pb.dirichletEnergy(Z, cA, cBp2) + 8.0 * pb.dirichletEnergy(Z, cA, cBp)
                  - 8.0 * pb.dirichletEnergy(Z, cA, cBm) + pb.dirichletEnergy(Z, cA, cBm2)) / (12.0 * epsFD);
            rel = std::abs(fd - gradCB(k)) / std::max(1e-6, std::abs(gradCB(k)));
            maxRelGradC = std::max(maxRelGradC, rel);
        }

        // 1.2c Exact 4D gauge invariance test
        DenseMatrix<double> chi(nVA, nVB);
        for (Eigen::Index i = 0; i < nVA; ++i)
            for (Eigen::Index j = 0; j < nVB; ++j)
                chi(i, j) = M_PI * randU(rng);

        double E_gauge = pb.dirichletEnergyGaugeTransformed(Z, cA, cB, chi);
        double gaugeDirDiff = std::abs(E_gauge - E0) / std::max(1.0, std::abs(E0));

        // Double-well gauge invariance check
        DenseMatrix<double> Vpot = DenseMatrix<double>::Ones(nVA, nVB);
        auto evalDW = [&](const DenseMatrix<std::complex<double>>& sec) {
            DenseMatrix<double> U = sec.cwiseAbs2() - Vpot;
            DenseMatrix<double> WU = (pb.lumpedMassA().asDiagonal() * U) * pb.lumpedMassB().asDiagonal();
            return 0.25 * (U.array() * WU.array()).sum();
        };
        DenseMatrix<std::complex<double>> Zgauge = Z;
        for (Eigen::Index i = 0; i < nVA; ++i)
            for (Eigen::Index j = 0; j < nVB; ++j)
                Zgauge(i, j) *= std::polar(1.0, chi(i, j));
        double gaugeDWDiff = std::abs(evalDW(Zgauge) - evalDW(Z)) / std::max(1.0, std::abs(evalDW(Z)));

        bool ok = (maxHolA < 1e-10) && (maxHolB < 1e-10) && (maxHolMixed < 1e-10) &&
                  (relGradZ < 1e-7) && (maxRelGradC < 1e-7) &&
                  (gaugeDirDiff < 1e-12) && (gaugeDWDiff < 1e-12);
        std::cout << "[1.2] PoincareBundle (" << label << "): " << (ok ? "PASS" : "FAIL")
                  << " | hol(fA,fB,eAeB)=(" << std::scientific << std::setprecision(2)
                  << maxHolA << "," << maxHolB << "," << maxHolMixed << ")"
                  << " | FD_err(psi,c)=(" << relGradZ << "," << maxRelGradC << ")"
                  << " | gauge(Dir,DW)=(" << gaugeDirDiff << "," << gaugeDWDiff << ")" << std::endl;
        return ok;
    };

    {
        auto tA = makeTorus(10, 8);
        auto tB = makeTorus(10, 8);
        Eigen::Matrix2i I2 = Eigen::Matrix2i::Identity();
        Eigen::Matrix2i Dehn; Dehn << 1, 1, 0, 1;
        allPass = allPass && verifyPoincareBundle("g=1 Phi=I_2", tA, tB, I2);
        allPass = allPass && verifyPoincareBundle("g=1 Phi=Dehn", tA, tB, Dehn);

        // Also verify AREA base curvature mode passes all PoincareBundle invariants
        {
            CohomologyBasis cA, cB;
            cA.build(*tA.mesh, *tA.geom);
            cB.build(*tB.mesh, *tB.geom);
            PinnedCoexactSolver ceA(*tA.mesh, *tA.geom), ceB(*tB.mesh, *tB.geom);
            PoincareBundleConnection pbArea;
            pbArea.build(*tA.mesh, *tA.geom, cA, ceA, *tB.mesh, *tB.geom, cB, ceB, I2, 1e-2, BaseCurvatureMode::AREA);
            Vector<double> zc = Vector<double>::Zero(2);
            double maxHolA = 0.0;
            tA.geom->requireEdgeIndices(); tA.geom->requireFaceIndices();
            for (Face fA : tA.mesh->faces())
            {
                double hol = 0.0;
                for (Halfedge he : fA.adjacentHalfedges())
                    hol += pbArea.halfedgeAngleA(he, 0, tA.geom->edgeIndices, zc);
                maxHolA = std::max(maxHolA, std::abs(wrapAnglePi(hol - pbArea.baseCurvatureA()(static_cast<Eigen::Index>(tA.geom->faceIndices[fA])))));
            }
            bool okArea = (maxHolA < 1e-10);
            allPass = allPass && okArea;
            std::cout << "[1.2] PoincareBundle (g=1 AREA mode holonomy): " << (okArea ? "PASS" : "FAIL")
                      << " | max_hol_fA=" << std::scientific << std::setprecision(2) << maxHolA << std::endl;
        }

        auto dA = makeDoubleTorus(10, 8);
        auto dB = makeDoubleTorus(10, 8);
        Eigen::Matrix4i I4 = Eigen::Matrix4i::Identity();
        allPass = allPass && verifyPoincareBundle("g=2 Phi=I_4", dA, dB, I4);
    }

    // --- 1.3a Identical g=1 tori (V=280 each), Phi = I_2, 1 landmark pair ---
    {
        auto tA = makeTorus(20, 14, 2.0, 1.0);
        auto tB = makeTorus(20, 14, 2.0, 1.0);

        auto t0 = std::chrono::high_resolution_clock::now();
        MinimalMatchingSolver solver(*tA.mesh, *tB.mesh, *tA.geom, *tB.geom, *tA.geom, *tB.geom);
        solver.options.verbose = false;
        solver.options.maxIterations = 400;
        solver.options.doubleWellCoeff = 15.0;
        Eigen::MatrixXi I2 = Eigen::MatrixXi::Identity(2, 2);
        solver.setHomologyMap(I2);
        solver.setLandmarks({{{SurfacePoint(tA.mesh->vertex(0))}, {SurfacePoint(tB.mesh->vertex(0))}, 1.0}});
        solver.closestPointInitialization(tA.geom->vertexPositions, tB.geom->vertexPositions);
        solver.optimize(50.0);
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        VertexData<Vector3> gtPos(*tA.mesh);
        for (size_t i = 0; i < tA.mesh->nVertices(); ++i)
            gtPos[tA.mesh->vertex(i)] = tB.geom->vertexPositions[tB.mesh->vertex(i)];

        auto m = evaluateCorrespondence(solver, *tA.mesh, *tA.geom, *tB.mesh, *tB.geom, &I2, &gtPos);
        bool pass = (m.stats.uniquePlusOneA == m.stats.nSlicesA) &&
                    (m.stats.uniquePlusOneB == m.stats.nSlicesB) &&
                    (m.invertedFacesA == 0) && (m.invertedFacesB == 0) &&
                    (m.symDirichletAvg < 2.25) &&
                    (m.gtErrMean < 0.75 * m.meanEdgeB) &&
                    m.homologyExact;
        allPass = allPass && pass;
        printMetricsLine("[1.3a] g=1 Identical Tori (V=280, eps=50, 1 lm)", pass, m, solver.lastFinalEnergy, ms, true);
    }

    // --- 1.3b Rigidly rotated + gently deformed g=1 torus (V=280 each), Phi = I_2, 1 landmark pair ---
    {
        auto tA = makeTorus(20, 14, 2.0, 1.0);
        auto tB_aligned = makeTorus(20, 14, 2.0, 1.0,
            [](double u, double v, const Vector3& p) {
                double s = 1.0 + 0.08 * std::sin(u) * std::cos(v);
                return Vector3{p.x * s, p.y * s, p.z * (1.0 + 0.06 * std::cos(2.0 * u))};
            });
        auto tB = makeTorus(20, 14, 2.0, 1.0,
            [](double u, double v, const Vector3& p) {
                double s = 1.0 + 0.08 * std::sin(u) * std::cos(v);
                Vector3 q{p.x * s, p.y * s, p.z * (1.0 + 0.06 * std::cos(2.0 * u))};
                return rotateXYZ(q, 0.55, -0.40, 0.70);
            });

        auto t0 = std::chrono::high_resolution_clock::now();
        MinimalMatchingSolver solver(*tA.mesh, *tB.mesh, *tA.geom, *tB.geom, *tA.geom, *tB.geom);
        solver.options.verbose = false;
        solver.options.maxIterations = 400;
        solver.options.doubleWellCoeff = 15.0;
        Eigen::MatrixXi I2 = Eigen::MatrixXi::Identity(2, 2);
        solver.setHomologyMap(I2);
        solver.setLandmarks({{{SurfacePoint(tA.mesh->vertex(0))}, {SurfacePoint(tB.mesh->vertex(0))}, 1.0}});
        solver.closestPointInitialization(tA.geom->vertexPositions, tB_aligned.geom->vertexPositions);
        solver.optimize(50.0);
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        VertexData<Vector3> gtPos(*tA.mesh);
        for (size_t i = 0; i < tA.mesh->nVertices(); ++i)
            gtPos[tA.mesh->vertex(i)] = tB.geom->vertexPositions[tB.mesh->vertex(i)];

        auto m = evaluateCorrespondence(solver, *tA.mesh, *tA.geom, *tB.mesh, *tB.geom, &I2, &gtPos);
        bool pass = (m.stats.uniquePlusOneA == m.stats.nSlicesA) &&
                    (m.stats.uniquePlusOneB == m.stats.nSlicesB) &&
                    (m.invertedFacesA == 0) && (m.invertedFacesB == 0) &&
                    (m.symDirichletAvg < 2.35) &&
                    (m.gtErrMean < 0.75 * m.meanEdgeB) &&
                    m.homologyExact;
        allPass = allPass && pass;
        printMetricsLine("[1.3b] g=1 Rotated+Deformed Tori (V=280, eps=50, 1 lm)", pass, m, solver.lastFinalEnergy, ms, true);
    }

    std::cout << "STAGE 1 OVERALL: " << (allPass ? "PASS" : "FAIL") << std::endl;
    return allPass;
}

// ============================================================================
// STAGE 2: Conformal-Modulus Mismatch & Picard Torus Stress Test (g = 1)
// ============================================================================
static double computeMeanUVDrift(
    ManifoldSurfaceMesh& meshA,
    const std::vector<Vector2>& uvA,
    ManifoldSurfaceMesh& meshB,
    const std::vector<Vector2>& uvB,
    const VertexData<SurfacePoint>& posA,
    const Vector2& uvShiftB)
{
    auto vIndA = meshA.getVertexIndices();
    auto vIndB = meshB.getVertexIndices();
    auto wrapDiff = [](double d) {
        d = std::fmod(d + 0.5, 1.0);
        if (d <= 0.0) d += 1.0;
        return d - 0.5;
    };

    double sumDrift = 0.0;
    size_t count = 0;
    for (Vertex vA : meshA.vertices())
    {
        if (posA[vA] == SurfacePoint()) continue;
        SurfacePoint sp = posA[vA];
        if (sp.type != SurfacePointType::Face) continue;
        Halfedge h0 = sp.face.halfedge();
        size_t i0 = vIndB[h0.tailVertex()];
        size_t i1 = vIndB[h0.next().tailVertex()];
        size_t i2 = vIndB[h0.next().next().tailVertex()];
        Vector2 p0 = uvB[i0];
        Vector2 p1 = p0 + Vector2{wrapDiff(uvB[i1].x - p0.x), wrapDiff(uvB[i1].y - p0.y)};
        Vector2 p2 = p0 + Vector2{wrapDiff(uvB[i2].x - p0.x), wrapDiff(uvB[i2].y - p0.y)};
        Vector2 mappedUV = sp.faceCoords.x * p0 + sp.faceCoords.y * p1 + sp.faceCoords.z * p2;
        // True geometric UV on B is (uvB_grid + uvShiftB) mod 1, so compare mappedUV + uvShiftB vs uvA
        Vector2 targetUV = uvA[vIndA[vA]];
        double du = wrapDiff((mappedUV.x + uvShiftB.x) - targetUV.x);
        double dv = wrapDiff((mappedUV.y + uvShiftB.y) - targetUV.y);
        sumDrift += std::hypot(du, dv);
        count++;
    }
    return count > 0 ? sumDrift / static_cast<double>(count) : 1.0;
}

static bool runStage2()
{
    std::cout << "\n============================================================" << std::endl;
    std::cout << "STAGE 2: Conformal-Modulus Mismatch & Picard Torus Stress Test" << std::endl;
    std::cout << "============================================================" << std::endl;

    bool allPass = true;
    Eigen::MatrixXi I2 = Eigen::MatrixXi::Identity(2, 2);

    auto runStage2Case = [&](const std::string& label,
                             SyntheticMesh& tA,
                             SyntheticMesh& tB,
                             const Vector2& uvShiftB,
                             const std::vector<Vector2>& landmarkUVs,
                             double maxAllowedSD) -> bool {
        bool casePass = true;

        // Build exact geometric landmark pairs (accounting for tB's parametric phase shift)
        auto wrap01 = [](double x) { x = std::fmod(x, 1.0); return x < 0.0 ? x + 1.0 : x; };
        std::vector<Landmark> lms;
        for (const Vector2& luv : landmarkUVs)
        {
            Vertex vA = findClosestVertexUV(*tA.mesh, tA.uv, luv);
            Vector2 queryB{wrap01(luv.x - uvShiftB.x), wrap01(luv.y - uvShiftB.y)};
            Vertex vB = findClosestVertexUV(*tB.mesh, tB.uv, queryB);
            lms.push_back({{SurfacePoint(vA)}, {SurfacePoint(vB)}, 1.0});
        }

        // Build UV-aligned initial target faces (simulating rough initialization in identity homotopy class)
        Eigen::Matrix2i I2_uv = Eigen::Matrix2i::Identity();
        auto [fAtoB, fBtoA] = buildTorusUVTargetFaces(
            *tA.mesh, tA.uv, *tB.mesh, tB.uv, I2_uv, Vector2{-uvShiftB.x, -uvShiftB.y});

        // Compute homology map Phi corresponding to the UV identity map (in case meshes have shifted roots/bases)
        VertexData<Vertex> vMapInit(*tA.mesh);
        for (Vertex vA : tA.mesh->vertices())
        {
            Vector2 p = tA.uv[tA.mesh->getVertexIndices()[vA]];
            Vector2 q{wrap01(p.x - uvShiftB.x), wrap01(p.y - uvShiftB.y)};
            vMapInit[vA] = findClosestVertexUV(*tB.mesh, tB.uv, q);
        }

        // --- Controlled Ablation at EPSCOEF = 50: Frozen (c^A, c^B) = 0 vs Joint Optimization ---
        // Both start from the exact same initial section psi_0 generated at (c^A, c^B) = 0!
        MinimalMatchingSolver solverFrozen(*tA.mesh, *tB.mesh, *tA.geom, *tB.geom, *tA.geom, *tB.geom);
        solverFrozen.options.verbose = false;
        solverFrozen.options.maxIterations = 500;
        solverFrozen.options.doubleWellCoeff = 15.0;
        solverFrozen.options.initializeFlatHolonomyFromMap = false;
        solverFrozen.options.optimizeFlatHolonomy = false;
        Eigen::MatrixXi Phi = solverFrozen.inferAndSetHomologyMap(vMapInit);
        solverFrozen.setLandmarks(lms);
        solverFrozen.initializeFromTargetFaces(fAtoB, fBtoA);

        // Save exact initial section for apples-to-apples joint optimization run
        Vector<std::complex<double>> sharedInitSection = solverFrozen.currentSection;

        auto t0f = std::chrono::high_resolution_clock::now();
        solverFrozen.optimize(50.0);
        auto t1f = std::chrono::high_resolution_clock::now();
        double msFrozen = std::chrono::duration<double, std::milli>(t1f - t0f).count();
        auto mFrozen = evaluateCorrespondence(solverFrozen, *tA.mesh, *tA.geom, *tB.mesh, *tB.geom, &Phi);
        auto [posAFrozen, posBFrozen] = solverFrozen.extractCorrespondence();
        double driftFrozen = computeMeanUVDrift(*tA.mesh, tA.uv, *tB.mesh, tB.uv, posAFrozen, uvShiftB);
        double energyFrozen = solverFrozen.lastFinalEnergy;

        MinimalMatchingSolver solverJoint(*tA.mesh, *tB.mesh, *tA.geom, *tB.geom, *tA.geom, *tB.geom);
        solverJoint.options.verbose = false;
        solverJoint.options.maxIterations = 500;
        solverJoint.options.doubleWellCoeff = 15.0;
        solverJoint.options.optimizeFlatHolonomy = true;
        solverJoint.setHomologyMap(Phi);
        solverJoint.setLandmarks(lms);
        solverJoint.currentSection = sharedInitSection;
        solverJoint.initializationSection = sharedInitSection;

        auto t0j = std::chrono::high_resolution_clock::now();
        solverJoint.optimize(50.0);
        auto t1j = std::chrono::high_resolution_clock::now();
        double msJoint = std::chrono::duration<double, std::milli>(t1j - t0j).count();
        auto mJoint = evaluateCorrespondence(solverJoint, *tA.mesh, *tA.geom, *tB.mesh, *tB.geom, &Phi);
        auto [posAJoint, posBJoint] = solverJoint.extractCorrespondence();
        double driftJoint = computeMeanUVDrift(*tA.mesh, tA.uv, *tB.mesh, tB.uv, posAJoint, uvShiftB);
        double energyJoint = solverJoint.lastFinalEnergy;

        bool ablationPass = (energyJoint < energyFrozen - 1e-3) &&
                            (driftJoint < driftFrozen) &&
                            (mJoint.stats.uniquePlusOneA == mJoint.stats.nSlicesA) &&
                            (mJoint.stats.uniquePlusOneB == mJoint.stats.nSlicesB) &&
                            (mJoint.invertedFacesA == 0) && (mJoint.invertedFacesB == 0) &&
                            mJoint.homologyExact;
        casePass = casePass && ablationPass;

        std::cout << "[" << label << " ABLATION @ eps=50]: " << (ablationPass ? "PASS" : "FAIL") << std::endl;
        std::cout << "  Frozen c=0 : E_GL=" << std::fixed << std::setprecision(4) << energyFrozen
                  << " | uv_drift=" << driftFrozen
                  << " | symDir=" << mFrozen.symDirichletAvg
                  << " | slices=" << mFrozen.stats.uniquePlusOneA << "/" << mFrozen.stats.nSlicesA
                  << "," << mFrozen.stats.uniquePlusOneB << "/" << mFrozen.stats.nSlicesB
                  << " | invF=" << mFrozen.invertedFacesA << "," << mFrozen.invertedFacesB
                  << " | t=" << std::setprecision(0) << msFrozen << "ms" << std::endl;
        std::cout << "  Joint (c)  : E_GL=" << std::fixed << std::setprecision(4) << energyJoint
                  << " (dE=" << (energyJoint - energyFrozen) << ")"
                  << " | uv_drift=" << driftJoint
                  << " | symDir=" << mJoint.symDirichletAvg
                  << " | slices=" << mJoint.stats.uniquePlusOneA << "/" << mJoint.stats.nSlicesA
                  << "," << mJoint.stats.uniquePlusOneB << "/" << mJoint.stats.nSlicesB
                  << " | invF=" << mJoint.invertedFacesA << "," << mJoint.invertedFacesB
                  << " | cA=(" << std::setprecision(2) << solverJoint.getFlatHolonomyA()(0) << "," << solverJoint.getFlatHolonomyA()(1) << ")"
                  << " cB=(" << solverJoint.getFlatHolonomyB()(0) << "," << solverJoint.getFlatHolonomyB()(1) << ")"
                  << " | t=" << std::setprecision(0) << msJoint << "ms" << std::endl;

        // --- EPSCOEF sweep {20, 50, 100, 200} with joint (c^A, c^B) optimization ---
        const std::vector<double> epsValues = {20.0, 50.0, 100.0, 200.0};
        MinimalMatchingSolver solverSweep(*tA.mesh, *tB.mesh, *tA.geom, *tB.geom, *tA.geom, *tB.geom);
        solverSweep.options.verbose = false;
        solverSweep.options.maxIterations = 400;
        solverSweep.options.doubleWellCoeff = 15.0;
        solverSweep.options.optimizeFlatHolonomy = true;
        solverSweep.options.initializeFlatHolonomyFromMap = true;
        solverSweep.setHomologyMap(Phi);
        solverSweep.setLandmarks(lms);
        solverSweep.initializeFromTargetFaces(fAtoB, fBtoA);

        for (double eps : epsValues)
        {
            // Continuation across EPSCOEF (matches paper's epsilon schedule)
            auto ts0 = std::chrono::high_resolution_clock::now();
            solverSweep.optimize(eps);
            auto ts1 = std::chrono::high_resolution_clock::now();
            double ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();

            auto m = evaluateCorrespondence(solverSweep, *tA.mesh, *tA.geom, *tB.mesh, *tB.geom, &Phi);
            bool okEps = (m.stats.uniquePlusOneA == m.stats.nSlicesA) &&
                         (m.stats.uniquePlusOneB == m.stats.nSlicesB) &&
                         (m.invertedFacesA == 0) && (m.invertedFacesB == 0) &&
                         (m.symDirichletAvg < maxAllowedSD) &&
                         m.homologyExact;
            casePass = casePass && okEps;
            printMetricsLine("  [" + label + " eps=" + std::to_string(static_cast<int>(eps)) + "]",
                             okEps, m, solverSweep.lastFinalEnergy, ms, false);
        }

        return casePass;
    };

    // --- 2a: Thin vs Fat torus (conformal aspect ratio 1:1 vs 2:0.5, area = 1), 1 landmark ---
    {
        // tau_A = sqrt((sqrt(2))^2 - 1) = 1.0 (1:1); tau_B = sqrt((sqrt(17))^2 - 1) = 4.0 (2:0.5)
        Vector2 shiftB{0.35, 0.40};
        auto tFat = makeTorus(20, 14, std::sqrt(2.0), 1.0);
        auto tThin = makeTorus(20, 14, std::sqrt(17.0), 1.0, nullptr,
                               2.0 * M_PI * shiftB.x, 2.0 * M_PI * shiftB.y);
        // Analytical affine symDir for 4:1 modulus mismatch is >= 4.25 (plus revolution-torus metric contrast)
        bool ok2a = runStage2Case("2a Thin-vs-Fat 1:1 vs 2:0.5", tFat, tThin, shiftB, {{0.0, 0.0}}, 12.0);
        allPass = allPass && ok2a;
    }

    // --- 2b: Bent / Twisted / Asymmetric Non-Isometric torus pair, 3 landmarks ---
    {
        Vector2 shiftB{0.33, 0.29};
        auto tA = makeTorus(20, 14, 2.0, 1.0);
        auto tB = makeTorus(20, 14, 2.4, 0.85,
            [](double u, double v, const Vector3&) {
                double R = 2.4;
                double r = 0.85 * (1.0 + 0.22 * std::cos(u) - 0.14 * std::sin(2.0 * u));
                double vt = v + 0.45 * std::sin(u);
                double x = 1.18 * (R + r * std::cos(vt)) * std::cos(u);
                double y = 0.86 * (R + r * std::cos(vt)) * std::sin(u);
                double z = r * std::sin(vt) + 0.35 * (x * x - y * y) / (R * R);
                return Vector3{x, y, z};
            },
            2.0 * M_PI * shiftB.x, 2.0 * M_PI * shiftB.y);
        bool ok2b = runStage2Case("2b Bent+Twisted+Asym (3 lm)", tA, tB, shiftB,
                                  {{0.0, 0.0}, {0.33, 0.50}, {0.67, 0.25}}, 8.0);
        allPass = allPass && ok2b;
    }

    std::cout << "STAGE 2 OVERALL: " << (allPass ? "PASS" : "FAIL") << std::endl;
    return allPass;
}

// ============================================================================
// STAGE 3: Non-Trivial Mapping Class (Phi != I), Genus-2, Untangling, Auto Phi
// ============================================================================
static VertexData<Face> buildNoisyFoldedTargetFaces(
    ManifoldSurfaceMesh& meshSrc,
    VertexPositionGeometry& geomSrc,
    ManifoldSurfaceMesh& meshDst,
    VertexPositionGeometry& geomDst,
    const VertexData<Vector3>& noisySrcPos,
    size_t& outInitInvertedFaces)
{
    VertexData<Face> targetFaces(meshSrc);
    VertexData<SurfacePoint> initSP(meshSrc);

    for (Vertex v : meshSrc.vertices())
    {
        auto [f, proj] = closestPoint(noisySrcPos[v], meshDst, geomDst.vertexPositions);
        targetFaces[v] = f;
        Halfedge h0 = f.halfedge();
        Vector3 bc = computeBarycentricCoords(
            geomDst.vertexPositions[h0.tailVertex()],
            geomDst.vertexPositions[h0.next().tailVertex()],
            geomDst.vertexPositions[h0.next().next().tailVertex()],
            proj);
        if (bc.x < -0.5 || !std::isfinite(bc.x)) bc = Vector3{1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0};
        initSP[v] = SurfacePoint(f, bc);
    }

    computeSymmetricDirichletAndInversions(meshSrc, geomSrc, meshDst, geomDst, initSP, outInitInvertedFaces);
    return targetFaces;
}

static VertexData<Vertex> nearestVertexMap3D(
    ManifoldSurfaceMesh& meshSrc,
    const VertexData<Vector3>& posSrc,
    ManifoldSurfaceMesh& meshDst,
    const VertexData<Vector3>& posDst)
{
    VertexData<Vertex> vMap(meshSrc);
    for (Vertex vA : meshSrc.vertices())
    {
        Vertex bestV = meshDst.vertex(0);
        double bestD2 = std::numeric_limits<double>::max();
        const Vector3& pA = posSrc[vA];
        for (Vertex vB : meshDst.vertices())
        {
            double d2 = (pA - posDst[vB]).norm2();
            if (d2 < bestD2)
            {
                bestD2 = d2;
                bestV = vB;
            }
        }
        vMap[vA] = bestV;
    }
    return vMap;
}

static VertexData<Face> vertexMapToTargetFaces(
    ManifoldSurfaceMesh& meshSrc,
    const VertexData<Vertex>& vMap)
{
    VertexData<Face> fMap(meshSrc);
    for (Vertex v : meshSrc.vertices())
    {
        fMap[v] = vMap[v].halfedge().face();
    }
    return fMap;
}

static VertexData<Vertex> identityVertexMap(ManifoldSurfaceMesh& meshA, ManifoldSurfaceMesh& meshB)
{
    VertexData<Vertex> vMap(meshA);
    for (size_t i = 0; i < meshA.nVertices(); ++i)
    {
        vMap[meshA.vertex(i)] = meshB.vertex(i);
    }
    return vMap;
}

static bool runStage3()
{
    std::cout << "\n============================================================" << std::endl;
    std::cout << "STAGE 3: Non-Trivial Mapping Class, g=2, Untangling, Auto Phi" << std::endl;
    std::cout << "============================================================" << std::endl;

    bool allPass = true;

    // --- 3.1: Dehn Twist Phi = [[1,1],[0,1]] and Modular Swap Phi = [[0,-1],[1,0]] on T^2 ---
    {
        auto runTwist = [&](const std::string& label, const Eigen::MatrixXi& PhiTarget, double maxSD) -> bool {
            // Square-modulus torus R/r = sqrt(2) (tau = 1) so modular swap is near-isometric
            auto tA = makeTorus(20, 16, std::sqrt(2.0), 1.0);
            auto tB = makeTorus(20, 16, std::sqrt(2.0), 1.0);

            auto t0 = std::chrono::high_resolution_clock::now();
            MinimalMatchingSolver solver(*tA.mesh, *tB.mesh, *tA.geom, *tB.geom, *tA.geom, *tB.geom);
            solver.options.verbose = false;
            solver.options.maxIterations = 500;
            solver.options.doubleWellCoeff = 15.0;
            solver.setHomologyMap(PhiTarget);
            solver.setLandmarks({{{SurfacePoint(tA.mesh->vertex(0))}, {SurfacePoint(tB.mesh->vertex(0))}, 1.0}});

            // Convert PhiTarget (in tree-cotree homology basis) to exact UV action A_uv = B * Phi * B^{-1}
            Eigen::Matrix2i B = torusBasisToUVMatrix(*tA.mesh, solver.cohomologyA(), tA.uv);
            int detB = B(0, 0) * B(1, 1) - B(0, 1) * B(1, 0);
            Eigen::Matrix2i Binv;
            Binv << B(1, 1) / detB, -B(0, 1) / detB,
                   -B(1, 0) / detB,  B(0, 0) / detB;
            Eigen::Matrix2i Phi2 = PhiTarget;
            Eigen::Matrix2i A_uv = B * Phi2 * Binv;

            auto [fAtoB, fBtoA] = buildTorusUVTargetFaces(*tA.mesh, tA.uv, *tB.mesh, tB.uv, A_uv);
            solver.initializeFromTargetFaces(fAtoB, fBtoA);
            solver.optimize(20.0);
            solver.optimize(50.0);
            auto t1 = std::chrono::high_resolution_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            auto m = evaluateCorrespondence(solver, *tA.mesh, *tA.geom, *tB.mesh, *tB.geom, &PhiTarget);
            bool ok = (m.stats.uniquePlusOneA == m.stats.nSlicesA) &&
                      (m.stats.uniquePlusOneB == m.stats.nSlicesB) &&
                      (m.invertedFacesA == 0) && (m.invertedFacesB == 0) &&
                      (m.symDirichletAvg < maxSD) &&
                      m.homologyExact;
            printMetricsLine(label, ok, m, solver.lastFinalEnergy, ms, false);
            return ok;
        };

        Eigen::MatrixXi PhiDehn(2, 2);
        PhiDehn << 1, 1, 0, 1;
        Eigen::MatrixXi PhiSwap(2, 2);
        PhiSwap << 0, -1, 1, 0;

        allPass = allPass && runTwist("[3.1a] g=1 Dehn Twist Phi=[[1,1],[0,1]] (V=320)", PhiDehn, 6.0);
        // Analytical symDir of exact conformal 90-deg modular swap on R/r=sqrt(2) torus is 9.75
        allPass = allPass && runTwist("[3.1b] g=1 Modular Swap Phi=[[0,-1],[1,0]] (V=320)", PhiSwap, 9.75);
    }

    // --- 3.1c: Edge correspondence extraction with nonzero mixed-quad curvature F(e_A x e_B) ---
    {
        auto tA = makeTorus(16, 12, std::sqrt(2.0), 1.0);
        auto tB = makeTorus(16, 12, std::sqrt(2.0), 1.0);
        MinimalMatchingSolver solver(*tA.mesh, *tB.mesh, *tA.geom, *tB.geom, *tA.geom, *tB.geom);
        solver.options.verbose = false;
        solver.options.maxIterations = 300;
        solver.options.doubleWellCoeff = 15.0;
        Eigen::MatrixXi PhiDehn(2, 2);
        PhiDehn << 1, 1, 0, 1;
        solver.setHomologyMap(PhiDehn);
        solver.setLandmarks({{{SurfacePoint(tA.mesh->vertex(0))}, {SurfacePoint(tB.mesh->vertex(0))}, 1.0}});

        Eigen::Matrix2i B = torusBasisToUVMatrix(*tA.mesh, solver.cohomologyA(), tA.uv);
        int detB = B(0, 0) * B(1, 1) - B(0, 1) * B(1, 0);
        Eigen::Matrix2i Binv;
        Binv << B(1, 1) / detB, -B(0, 1) / detB,
               -B(1, 0) / detB,  B(0, 0) / detB;
        Eigen::Matrix2i A_uv = B * Eigen::Matrix2i(PhiDehn) * Binv;
        auto [fAtoB, fBtoA] = buildTorusUVTargetFaces(*tA.mesh, tA.uv, *tB.mesh, tB.uv, A_uv);
        solver.initializeFromTargetFaces(fAtoB, fBtoA);
        solver.optimize(20.0);
        solver.optimize(50.0);

        auto [edgePathA, edgePathB] = solver.extractEdgeCorrespondence();
        (void)edgePathB;
        size_t validPaths = 0;
        for (Edge e : tA.mesh->edges())
        {
            if (edgePathA[e].size() >= 2) validPaths++;
        }
        bool okEdge = (validPaths == tA.mesh->nEdges());
        allPass = allPass && okEdge;
        std::cout << "[3.1c] Mixed-Quad Edge Extraction (Dehn Twist, V=192): " << (okEdge ? "PASS" : "FAIL")
                  << " | valid_edge_paths=" << validPaths << "/" << tA.mesh->nEdges() << std::endl;
    }

    // --- 3.2: Genus-2 Double Torus (g=2, Sp(4, Z), 4g=8 flat holonomies) ---
    {
        // 3.2a: Identical double torus pair (V=398, F=800), ZERO landmarks (Hurwitz rigidity!)
        auto dA = makeDoubleTorus(16, 12);
        auto dB = makeDoubleTorus(16, 12);

        auto t0 = std::chrono::high_resolution_clock::now();
        MinimalMatchingSolver solver(*dA.mesh, *dB.mesh, *dA.geom, *dB.geom, *dA.geom, *dB.geom);
        solver.options.verbose = false;
        solver.options.maxIterations = 400;
        solver.options.doubleWellCoeff = 15.0;
        Eigen::MatrixXi I4 = Eigen::MatrixXi::Identity(4, 4);
        solver.setHomologyMap(I4);
        solver.closestPointInitialization(dA.geom->vertexPositions, dB.geom->vertexPositions);
        solver.optimize(25.0);
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        VertexData<Vector3> gtPos(*dA.mesh);
        for (size_t i = 0; i < dA.mesh->nVertices(); ++i)
            gtPos[dA.mesh->vertex(i)] = dB.geom->vertexPositions[dB.mesh->vertex(i)];

        auto m = evaluateCorrespondence(solver, *dA.mesh, *dA.geom, *dB.mesh, *dB.geom, &I4, &gtPos);
        bool ok32a = (m.stats.uniquePlusOneA == m.stats.nSlicesA) &&
                     (m.stats.uniquePlusOneB == m.stats.nSlicesB) &&
                     (m.invertedFacesA == 0) && (m.invertedFacesB == 0) &&
                     (m.symDirichletAvg < 2.25) &&
                     (m.gtErrMean < 0.75 * m.meanEdgeB) &&
                     m.homologyExact;
        allPass = allPass && ok32a;
        printMetricsLine("[3.2a] g=2 Identical Double Torus (V=398, 0 lm)", ok32a, m, solver.lastFinalEnergy, ms, true);
    }

    {
        // 3.2b: Non-isometrically deformed double torus pair (V=574, F=1152, g=2)
        auto deformG2 = [](const Vector3& p) {
            // Left handle (x < 0) inflated, right handle (x > 0) compressed/stretched + smooth bend & twist
            double wL = 1.0 / (1.0 + std::exp(3.0 * p.x));
            double scaleY = 1.0 + 0.16 * wL - 0.12 * (1.0 - wL);
            double scaleZ = 1.0 + 0.14 * wL - 0.15 * (1.0 - wL);
            double x = p.x * (1.0 + 0.08 * wL);
            double y = p.y * scaleY + 0.14 * std::sin(0.8 * p.x);
            double z = p.z * scaleZ + 0.16 * p.x * p.y * 0.25;
            return Vector3{x, y, z};
        };

        auto dA = makeDoubleTorus(20, 14);
        auto dB = makeDoubleTorus(20, 14, 1.0, 0.42, 1.68, 2, 4, deformG2);

        auto t0 = std::chrono::high_resolution_clock::now();
        MinimalMatchingSolver solver(*dA.mesh, *dB.mesh, *dA.geom, *dB.geom, *dA.geom, *dB.geom);
        solver.options.verbose = false;
        solver.options.maxIterations = 400;
        solver.options.doubleWellCoeff = 15.0;
        Eigen::MatrixXi PhiId = solver.inferAndSetHomologyMap(identityVertexMap(*dA.mesh, *dB.mesh));
        // 2 landmarks: one on left handle, one on right handle
        size_t lmLeft = 10;
        size_t lmRight = dA.mesh->nVertices() / 2 + 10;
        solver.setLandmarks({
            {{SurfacePoint(dA.mesh->vertex(lmLeft))}, {SurfacePoint(dB.mesh->vertex(lmLeft))}, 1.0},
            {{SurfacePoint(dA.mesh->vertex(lmRight))}, {SurfacePoint(dB.mesh->vertex(lmRight))}, 1.0}
        });
        solver.closestPointInitialization(dA.geom->vertexPositions, dB.geom->vertexPositions);
        solver.optimize(50.0);
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        VertexData<Vector3> gtPos(*dA.mesh);
        for (size_t i = 0; i < dA.mesh->nVertices(); ++i)
            gtPos[dA.mesh->vertex(i)] = dB.geom->vertexPositions[dB.mesh->vertex(i)];

        auto m = evaluateCorrespondence(solver, *dA.mesh, *dA.geom, *dB.mesh, *dB.geom, &PhiId, &gtPos);
        bool ok32b = (m.stats.uniquePlusOneA == m.stats.nSlicesA) &&
                     (m.stats.uniquePlusOneB == m.stats.nSlicesB) &&
                     (m.invertedFacesA == 0) && (m.invertedFacesB == 0) &&
                     (m.symDirichletAvg < 3.0) &&
                     m.homologyExact;
        allPass = allPass && ok32b;
        printMetricsLine("[3.2b] g=2 Deformed Double Torus (V=574, 2 lm)", ok32b, m, solver.lastFinalEnergy, ms, true);
    }

    // --- 3.3: Noisy / Non-Bijective Folded Initialization Untangling (g=1 and g=2) ---
    {
        // 3.3a: g=1 Torus untangling from heavily folded + noisy initial map
        auto tA = makeTorus(20, 14, 2.0, 1.0);
        auto tB = makeTorus(20, 14, 2.0, 1.0,
            [](double u, double v, const Vector3& p) {
                double s = 1.0 + 0.08 * std::sin(u) * std::cos(v);
                return Vector3{p.x * s, p.y * s, p.z * (1.0 + 0.06 * std::cos(2.0 * u))};
            });

        std::mt19937 rng(3301);
        std::normal_distribution<double> noise(0.0, 0.065);
        tA.geom->requireMeshLengthScale();

        VertexData<Vector3> foldedA(*tA.mesh);
        for (Vertex v : tA.mesh->vertices())
        {
            Vector3 p = tA.geom->vertexPositions[v];
            // Add high-frequency folding wave + random 3D noise (~1.0h-2.0h) to create severe inversions
            Vector3 fold{
                0.10 * std::sin(8.0 * p.y) + noise(rng),
                0.10 * std::cos(8.0 * p.x) + noise(rng),
                0.08 * std::sin(9.0 * p.x + 7.0 * p.y) + noise(rng)
            };
            foldedA[v] = p + fold;
        }
        VertexData<Vector3> foldedB(*tB.mesh);
        for (Vertex v : tB.mesh->vertices())
        {
            Vector3 p = tB.geom->vertexPositions[v];
            Vector3 fold{
                -0.09 * std::sin(8.0 * p.y) + noise(rng),
                -0.09 * std::cos(8.0 * p.x) + noise(rng),
                -0.07 * std::sin(9.0 * p.x + 7.0 * p.y) + noise(rng)
            };
            foldedB[v] = p + fold;
        }

        size_t initInvA = 0, initInvB = 0;
        VertexData<Face> fAtoB = buildNoisyFoldedTargetFaces(*tA.mesh, *tA.geom, *tB.mesh, *tB.geom, foldedA, initInvA);
        VertexData<Face> fBtoA = buildNoisyFoldedTargetFaces(*tB.mesh, *tB.geom, *tA.mesh, *tA.geom, foldedB, initInvB);

        auto t0 = std::chrono::high_resolution_clock::now();
        MinimalMatchingSolver solver(*tA.mesh, *tB.mesh, *tA.geom, *tB.geom, *tA.geom, *tB.geom);
        solver.options.verbose = false;
        solver.options.maxIterations = 400;
        solver.options.doubleWellCoeff = 15.0;
        Eigen::MatrixXi PhiId = solver.inferAndSetHomologyMap(identityVertexMap(*tA.mesh, *tB.mesh));
        solver.setLandmarks({{{SurfacePoint(tA.mesh->vertex(0))}, {SurfacePoint(tB.mesh->vertex(0))}, 1.0}});
        solver.initializeFromTargetFaces(fAtoB, fBtoA);
        solver.optimize(20.0);
        solver.optimize(50.0);
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        auto m = evaluateCorrespondence(solver, *tA.mesh, *tA.geom, *tB.mesh, *tB.geom, &PhiId);
        bool ok33a = (initInvA >= 30) && (initInvB >= 30) &&
                     (m.stats.uniquePlusOneA == m.stats.nSlicesA) &&
                     (m.stats.uniquePlusOneB == m.stats.nSlicesB) &&
                     (m.invertedFacesA == 0) && (m.invertedFacesB == 0) &&
                     (m.symDirichletAvg < 2.5) &&
                     m.homologyExact;
        allPass = allPass && ok33a;
        std::cout << "  [3.3a init folded triangles: A=" << initInvA << "/" << tA.mesh->nFaces()
                  << ", B=" << initInvB << "/" << tB.mesh->nFaces() << "]" << std::endl;
        printMetricsLine("[3.3a] g=1 Untangling Folded/Noisy Map (V=280)", ok33a, m, solver.lastFinalEnergy, ms, false);
    }

    {
        // 3.3b: g=2 Double Torus untangling from heavily folded + noisy initial map (V=398)
        auto dA = makeDoubleTorus(16, 12);
        auto dB = makeDoubleTorus(16, 12, 1.0, 0.42, 1.68, 2, 4,
            [](const Vector3& p) {
                return Vector3{p.x * 1.06, p.y * 0.94 + 0.08 * std::sin(p.x), p.z * 1.05 + 0.08 * p.x * p.y * 0.2};
            });

        std::mt19937 rng(3302);
        std::normal_distribution<double> noise(0.0, 0.045);

        VertexData<Vector3> foldedA(*dA.mesh);
        for (Vertex v : dA.mesh->vertices())
        {
            Vector3 p = dA.geom->vertexPositions[v];
            Vector3 fold{
                0.065 * std::sin(10.0 * p.y) + noise(rng),
                0.065 * std::cos(10.0 * p.x) + noise(rng),
                0.055 * std::sin(11.0 * p.x - 8.0 * p.y) + noise(rng)
            };
            foldedA[v] = p + fold;
        }
        VertexData<Vector3> foldedB(*dB.mesh);
        for (Vertex v : dB.mesh->vertices())
        {
            Vector3 p = dB.geom->vertexPositions[v];
            Vector3 fold{
                -0.060 * std::sin(10.0 * p.y) + noise(rng),
                -0.060 * std::cos(10.0 * p.x) + noise(rng),
                -0.050 * std::sin(11.0 * p.x - 8.0 * p.y) + noise(rng)
            };
            foldedB[v] = p + fold;
        }

        size_t initInvA = 0, initInvB = 0;
        VertexData<Face> fAtoB = buildNoisyFoldedTargetFaces(*dA.mesh, *dA.geom, *dB.mesh, *dB.geom, foldedA, initInvA);
        VertexData<Face> fBtoA = buildNoisyFoldedTargetFaces(*dB.mesh, *dB.geom, *dA.mesh, *dA.geom, foldedB, initInvB);

        auto t0 = std::chrono::high_resolution_clock::now();
        MinimalMatchingSolver solver(*dA.mesh, *dB.mesh, *dA.geom, *dB.geom, *dA.geom, *dB.geom);
        solver.options.verbose = false;
        solver.options.maxIterations = 400;
        solver.options.doubleWellCoeff = 15.0;
        Eigen::MatrixXi PhiId = solver.inferAndSetHomologyMap(identityVertexMap(*dA.mesh, *dB.mesh));
        solver.initializeFromTargetFaces(fAtoB, fBtoA);
        solver.optimize(20.0);
        solver.optimize(50.0);
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        auto m = evaluateCorrespondence(solver, *dA.mesh, *dA.geom, *dB.mesh, *dB.geom, &PhiId);
        bool ok33b = (initInvA >= 50) && (initInvB >= 50) &&
                     (m.stats.uniquePlusOneA == m.stats.nSlicesA) &&
                     (m.stats.uniquePlusOneB == m.stats.nSlicesB) &&
                     (m.invertedFacesA == 0) && (m.invertedFacesB == 0) &&
                     (m.symDirichletAvg < 2.8) &&
                     m.homologyExact;
        allPass = allPass && ok33b;
        std::cout << "  [3.3b init folded triangles: A=" << initInvA << "/" << dA.mesh->nFaces()
                  << ", B=" << initInvB << "/" << dB.mesh->nFaces() << "]" << std::endl;
        printMetricsLine("[3.3b] g=2 Untangling Folded/Noisy Map (V=398)", ok33b, m, solver.lastFinalEnergy, ms, false);
    }

    // --- 3.4: Automated Phi Extraction Prototype (End-to-End without specifying Phi) ---
    {
        // 3.4a: Non-isomorphic triangulations (V_A=252 vs V_B=260), shifted origins, noisy coarse map -> Auto Phi
        Vector2 shiftB{0.37, 0.41};
        auto tA = makeTorus(18, 14, 2.0, 1.0);
        auto deformB = [](double u, double v, const Vector3& p) {
            double s = 1.0 + 0.10 * std::cos(u) - 0.08 * std::sin(v);
            return Vector3{p.x * s * 1.08, p.y * s * 0.93, p.z * (1.0 + 0.10 * std::sin(2.0 * u))};
        };
        auto tB_aligned = makeTorus(20, 13, 2.0, 1.0, deformB, 2.0 * M_PI * shiftB.x, 2.0 * M_PI * shiftB.y);
        auto tB = makeTorus(20, 13, 2.0, 1.0,
            [&](double u, double v, const Vector3& p) { return rotateXYZ(deformB(u, v, p), 0.45, -0.35, 0.60); },
            2.0 * M_PI * shiftB.x, 2.0 * M_PI * shiftB.y);

        // Coarse noisy 3D vertex map f_0 : V_A -> V_B (without knowing Phi!)
        std::mt19937 rng(3401);
        std::normal_distribution<double> noise(0.0, 0.045);
        VertexData<Vector3> noisyPosA(*tA.mesh);
        for (Vertex v : tA.mesh->vertices())
            noisyPosA[v] = tA.geom->vertexPositions[v] + Vector3{noise(rng), noise(rng), noise(rng)};
        VertexData<Vector3> noisyPosB(*tB.mesh);
        for (Vertex v : tB.mesh->vertices())
            noisyPosB[v] = tB_aligned.geom->vertexPositions[v] + Vector3{noise(rng), noise(rng), noise(rng)};

        VertexData<Vertex> coarseAtoB = nearestVertexMap3D(*tA.mesh, noisyPosA, *tB.mesh, tB_aligned.geom->vertexPositions);
        VertexData<Vertex> coarseBtoA = nearestVertexMap3D(*tB.mesh, noisyPosB, *tA.mesh, tA.geom->vertexPositions);

        auto t0 = std::chrono::high_resolution_clock::now();
        MinimalMatchingSolver solver(*tA.mesh, *tB.mesh, *tA.geom, *tB.geom, *tA.geom, *tB.geom);
        solver.options.verbose = false;
        solver.options.maxIterations = 400;
        solver.options.doubleWellCoeff = 15.0;

        // Automated Phi extraction & symplectic validation
        Eigen::MatrixXi inferredPhi = solver.inferAndSetHomologyMap(coarseAtoB);
        bool sympOK = CohomologyBasis::isSymplectic(inferredPhi, solver.cohomologyA().J, solver.cohomologyB().J);

        // Landmark at corresponding geometric point (u=0, v=0)
        Vertex lmA = findClosestVertexUV(*tA.mesh, tA.uv, {0.0, 0.0});
        Vertex lmB = findClosestVertexUV(*tB.mesh, tB.uv, {1.0 - shiftB.x, 1.0 - shiftB.y});
        solver.setLandmarks({{{SurfacePoint(lmA)}, {SurfacePoint(lmB)}, 1.0}});

        solver.initializeFromTargetFaces(vertexMapToTargetFaces(*tA.mesh, coarseAtoB),
                                         vertexMapToTargetFaces(*tB.mesh, coarseBtoA));
        solver.optimize(20.0);
        solver.optimize(50.0);
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        auto m = evaluateCorrespondence(solver, *tA.mesh, *tA.geom, *tB.mesh, *tB.geom, &inferredPhi);
        bool ok34a = sympOK &&
                     (m.stats.uniquePlusOneA == m.stats.nSlicesA) &&
                     (m.stats.uniquePlusOneB == m.stats.nSlicesB) &&
                     (m.invertedFacesA == 0) && (m.invertedFacesB == 0) &&
                     (m.symDirichletAvg < 2.8) &&
                     m.homologyExact;
        allPass = allPass && ok34a;
        std::cout << "  [3.4a Auto-inferred Phi (V_A=252, V_B=260, symplectic=" << (sympOK ? "YES" : "NO")
                  << "): [[" << inferredPhi(0, 0) << "," << inferredPhi(0, 1) << "],["
                  << inferredPhi(1, 0) << "," << inferredPhi(1, 1) << "]]]" << std::endl;
        printMetricsLine("[3.4a] Auto-Phi Non-Isomorphic Tori (252 vs 260)", ok34a, m, solver.lastFinalEnergy, ms, false);
    }

    {
        // 3.4b: Automated Phi extraction on Dehn-twisted noisy map (g=1, V=280)
        auto tA = makeTorus(20, 14, std::sqrt(2.0), 1.0);
        auto tB = makeTorus(20, 14, std::sqrt(2.0), 1.0);

        std::mt19937 rng(3402);
        std::normal_distribution<double> uvNoise(0.0, 0.035);
        auto wrap01 = [](double x) { x = std::fmod(x, 1.0); return x < 0.0 ? x + 1.0 : x; };

        Eigen::Matrix2i DehnUV;
        DehnUV << 1, 1, 0, 1;
        VertexData<Vertex> noisyTwistedAtoB(*tA.mesh);
        auto vIndA = tA.mesh->getVertexIndices();
        for (Vertex vA : tA.mesh->vertices())
        {
            Vector2 p = tA.uv[vIndA[vA]];
            Vector2 q{wrap01(p.x + p.y + uvNoise(rng)), wrap01(p.y + uvNoise(rng))};
            noisyTwistedAtoB[vA] = findClosestVertexUV(*tB.mesh, tB.uv, q);
        }
        VertexData<Vertex> noisyTwistedBtoA(*tB.mesh);
        auto vIndB = tB.mesh->getVertexIndices();
        for (Vertex vB : tB.mesh->vertices())
        {
            Vector2 q = tB.uv[vIndB[vB]];
            Vector2 p{wrap01(q.x - q.y + uvNoise(rng)), wrap01(q.y + uvNoise(rng))};
            noisyTwistedBtoA[vB] = findClosestVertexUV(*tA.mesh, tA.uv, p);
        }

        auto t0 = std::chrono::high_resolution_clock::now();
        MinimalMatchingSolver solver(*tA.mesh, *tB.mesh, *tA.geom, *tB.geom, *tA.geom, *tB.geom);
        solver.options.verbose = false;
        solver.options.maxIterations = 400;
        solver.options.doubleWellCoeff = 15.0;

        Eigen::MatrixXi inferredPhi = solver.inferAndSetHomologyMap(noisyTwistedAtoB);
        bool sympOK = CohomologyBasis::isSymplectic(inferredPhi, solver.cohomologyA().J, solver.cohomologyB().J);
        bool nonIdentity = (inferredPhi != Eigen::MatrixXi::Identity(2, 2));

        solver.setLandmarks({{{SurfacePoint(tA.mesh->vertex(0))}, {SurfacePoint(tB.mesh->vertex(0))}, 1.0}});
        solver.initializeFromTargetFaces(vertexMapToTargetFaces(*tA.mesh, noisyTwistedAtoB),
                                         vertexMapToTargetFaces(*tB.mesh, noisyTwistedBtoA));
        solver.optimize(20.0);
        solver.optimize(50.0);
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        auto m = evaluateCorrespondence(solver, *tA.mesh, *tA.geom, *tB.mesh, *tB.geom, &inferredPhi);
        bool ok34b = sympOK && nonIdentity &&
                     (m.stats.uniquePlusOneA == m.stats.nSlicesA) &&
                     (m.stats.uniquePlusOneB == m.stats.nSlicesB) &&
                     (m.invertedFacesA == 0) && (m.invertedFacesB == 0) &&
                     (m.symDirichletAvg < 6.0) &&
                     m.homologyExact;
        allPass = allPass && ok34b;
        std::cout << "  [3.4b Auto-inferred Dehn Phi (symplectic=" << (sympOK ? "YES" : "NO")
                  << ", Phi!=I=" << (nonIdentity ? "YES" : "NO") << "): [["
                  << inferredPhi(0, 0) << "," << inferredPhi(0, 1) << "],["
                  << inferredPhi(1, 0) << "," << inferredPhi(1, 1) << "]]]" << std::endl;
        printMetricsLine("[3.4b] Auto-Phi Noisy Dehn Twist (V=280)", ok34b, m, solver.lastFinalEnergy, ms, false);
    }

    {
        // 3.4c: Automated Phi extraction on deformed g=2 double torus from noisy coarse map (V=398)
        auto dA = makeDoubleTorus(16, 12);
        auto deformG2 = [](const Vector3& p) {
            double wL = 1.0 / (1.0 + std::exp(3.0 * p.x));
            return Vector3{p.x * (1.0 + 0.08 * wL),
                           p.y * (1.0 + 0.14 * wL - 0.10 * (1.0 - wL)) + 0.10 * std::sin(p.x),
                           p.z * (1.0 + 0.12 * wL - 0.12 * (1.0 - wL)) + 0.12 * p.x * p.y * 0.25};
        };
        auto dB = makeDoubleTorus(16, 12, 1.0, 0.42, 1.68, 2, 4, deformG2);

        std::mt19937 rng(3403);
        std::normal_distribution<double> noise(0.0, 0.04);
        VertexData<Vector3> noisyPosA(*dA.mesh);
        for (Vertex v : dA.mesh->vertices())
            noisyPosA[v] = dA.geom->vertexPositions[v] + Vector3{noise(rng), noise(rng), noise(rng)};
        VertexData<Vector3> noisyPosB(*dB.mesh);
        for (Vertex v : dB.mesh->vertices())
            noisyPosB[v] = dB.geom->vertexPositions[v] + Vector3{noise(rng), noise(rng), noise(rng)};

        VertexData<Vertex> coarseAtoB = nearestVertexMap3D(*dA.mesh, noisyPosA, *dB.mesh, dB.geom->vertexPositions);
        VertexData<Vertex> coarseBtoA = nearestVertexMap3D(*dB.mesh, noisyPosB, *dA.mesh, dA.geom->vertexPositions);

        auto t0 = std::chrono::high_resolution_clock::now();
        MinimalMatchingSolver solver(*dA.mesh, *dB.mesh, *dA.geom, *dB.geom, *dA.geom, *dB.geom);
        solver.options.verbose = false;
        solver.options.maxIterations = 400;
        solver.options.doubleWellCoeff = 15.0;

        Eigen::MatrixXi inferredPhi = solver.inferAndSetHomologyMap(coarseAtoB);
        bool sympOK = CohomologyBasis::isSymplectic(inferredPhi, solver.cohomologyA().J, solver.cohomologyB().J);

        solver.initializeFromTargetFaces(vertexMapToTargetFaces(*dA.mesh, coarseAtoB),
                                         vertexMapToTargetFaces(*dB.mesh, coarseBtoA));
        solver.optimize(20.0);
        solver.optimize(50.0);
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        auto m = evaluateCorrespondence(solver, *dA.mesh, *dA.geom, *dB.mesh, *dB.geom, &inferredPhi);
        bool ok34c = sympOK &&
                     (m.stats.uniquePlusOneA == m.stats.nSlicesA) &&
                     (m.stats.uniquePlusOneB == m.stats.nSlicesB) &&
                     (m.invertedFacesA == 0) && (m.invertedFacesB == 0) &&
                     (m.symDirichletAvg < 3.0) &&
                     m.homologyExact;
        allPass = allPass && ok34c;
        std::cout << "  [3.4c Auto-inferred g=2 Phi in Sp(4,Z) (symplectic=" << (sympOK ? "YES" : "NO")
                  << ", ==I4: " << ((inferredPhi == Eigen::MatrixXi::Identity(4, 4)) ? "YES" : "NO") << ")]" << std::endl;
        printMetricsLine("[3.4c] Auto-Phi Deformed g=2 Double Torus (V=398)", ok34c, m, solver.lastFinalEnergy, ms, false);
    }

    std::cout << "STAGE 3 OVERALL: " << (allPass ? "PASS" : "FAIL") << std::endl;
    return allPass;
}

// ============================================================================
// PHASE 1 VALIDATION: Auto-Phi, Intrinsic Delaunay, Noisy Curvature, Threading, Matrix-Free Init
// ============================================================================
static double getCurrentRssMB()
{
#if defined(__APPLE__)
    mach_task_basic_info info;
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS)
    {
        return static_cast<double>(info.resident_size) / (1024.0 * 1024.0);
    }
#endif
    return 0.0;
}

static double getPeakRssMB()
{
#if defined(__APPLE__)
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0)
    {
        // On macOS ru_maxrss is in bytes
        return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
    }
#endif
    return 0.0;
}

// Build a non-isomorphic torus with transposed (j, i) vertex numbering to guarantee distinct
// spanning trees and intersection matrices J_A != J_B.
static SyntheticMesh makeTransposedTorus(
    size_t Nu,
    size_t Nv,
    double R,
    double r,
    const std::function<Vector3(double, double, const Vector3&)>& deform = nullptr,
    double uPhaseShift = 0.0,
    double vPhaseShift = 0.0)
{
    std::vector<Vector3> verts(Nu * Nv);
    std::vector<Vector2> uvs(Nu * Nv);
    auto idx = [Nu](size_t i, size_t j) { return j * Nu + i; };

    for (size_t i = 0; i < Nu; ++i)
    {
        double uFrac = static_cast<double>(i) / static_cast<double>(Nu);
        double u = 2.0 * M_PI * uFrac + uPhaseShift;
        for (size_t j = 0; j < Nv; ++j)
        {
            double vFrac = static_cast<double>(j) / static_cast<double>(Nv);
            double v = 2.0 * M_PI * vFrac + vPhaseShift;
            Vector3 p{
                (R + r * std::cos(v)) * std::cos(u),
                (R + r * std::cos(v)) * std::sin(u),
                r * std::sin(v)
            };
            if (deform) p = deform(u, v, p);
            verts[idx(i, j)] = p;
            uvs[idx(i, j)] = Vector2{uFrac, vFrac};
        }
    }

    std::vector<std::vector<size_t>> faces;
    faces.reserve(2 * Nu * Nv);
    // Traverse (j, i) in reverse order so edge/face indices produce a distinct tree-cotree
    // generator ordering and opposite intersection form J_B = -J_A (both raw and after Delaunay).
    for (size_t j = Nv; j-- > 0;)
    {
        size_t jn = (j + 1) % Nv;
        for (size_t i = Nu; i-- > 0;)
        {
            size_t in = (i + 1) % Nu;
            size_t a = idx(i, j);
            size_t b = idx(in, j);
            size_t c = idx(in, jn);
            size_t d = idx(i, jn);
            if (((i + j) % 2) == 0)
            {
                faces.push_back({a, b, c});
                faces.push_back({a, c, d});
            }
            else
            {
                faces.push_back({a, b, d});
                faces.push_back({b, c, d});
            }
        }
    }

    SyntheticMesh out;
    std::tie(out.mesh, out.geom) = makeManifoldSurfaceMeshAndGeometry(faces, verts);
    normalizeUnitArea(*out.mesh, *out.geom);
    out.uv = std::move(uvs);
    return out;
}

static Vector<std::complex<double>> legacySparseInitMatvec(
    ManifoldSurfaceMesh& meshA,
    IntrinsicGeometryInterface& geomA,
    const CohomologyBasis& cohomA,
    const PinnedCoexactSolver& coexactA,
    ManifoldSurfaceMesh& meshB,
    IntrinsicGeometryInterface& geomB,
    const CohomologyBasis& cohomB,
    const PinnedCoexactSolver& coexactB,
    const PoincareBundleConnection& pb,
    const VertexData<Face>& targetFaceAtoB,
    const VertexData<Face>& targetFaceBtoA,
    double blendWeight,
    bool initFlatFromMap,
    bool removeResHol,
    const Vector<std::complex<double>>& x,
    Vector<double>& outFlatA,
    Vector<double>& outFlatB)
{
    const size_t nA = meshA.nVertices();
    const size_t nB = meshB.nVertices();
    const int twoG = 2 * cohomA.genus;
    const Vector<double>& F_A_base = pb.baseCurvatureA();
    const Vector<double>& F_B_base = pb.baseCurvatureB();
    const Vector<double> zeroC = Vector<double>::Zero(twoG);

    auto vIndA = meshA.getVertexIndices();
    auto vIndB = meshB.getVertexIndices();
    auto eIndA = meshA.getEdgeIndices();
    auto eIndB = meshB.getEdgeIndices();
    auto fIndA = meshA.getFaceIndices();
    auto fIndB = meshB.getFaceIndices();

    geomA.requireVertexDualAreas();
    geomB.requireVertexDualAreas();

    Vector<double> massA(nA), massB(nB);
    std::vector<Vector<double>> alphaB_perA(nA), alphaA_perB(nB);
    std::vector<std::complex<double>> meanExpB(static_cast<size_t>(twoG), {0.0, 0.0});
    std::vector<std::complex<double>> meanExpA(static_cast<size_t>(twoG), {0.0, 0.0});

    for (Vertex vA : meshA.vertices())
    {
        const size_t iA = vIndA[vA];
        const double mA = geomA.vertexDualAreas[vA];
        massA(static_cast<Eigen::Index>(iA)) = mA;
        Vector<double> curvChange = -blendWeight * F_B_base;
        curvChange(static_cast<Eigen::Index>(fIndB[targetFaceAtoB[vA]])) += blendWeight * (2.0 * M_PI);
        alphaB_perA[iA] = coexactB.solve1Form(curvChange);
        if (initFlatFromMap)
        {
            for (int k = 0; k < twoG; ++k)
            {
                double hol = 0.0;
                for (Halfedge he : cohomB.loops[static_cast<size_t>(k)])
                {
                    const size_t iE = eIndB[he.edge()];
                    const double s = (he == he.edge().halfedge()) ? 1.0 : -1.0;
                    hol += s * (pb.edgeAngleB(iA, iE, zeroC) + alphaB_perA[iA](static_cast<Eigen::Index>(iE)));
                }
                meanExpB[static_cast<size_t>(k)] += mA * std::polar(1.0, hol);
            }
        }
    }
    outFlatB = Vector<double>::Zero(twoG);
    if (initFlatFromMap)
    {
        for (int k = 0; k < twoG; ++k)
            if (std::abs(meanExpB[static_cast<size_t>(k)]) > 1e-12)
                outFlatB(k) = -std::arg(meanExpB[static_cast<size_t>(k)]);
    }

    for (Vertex vB : meshB.vertices())
    {
        const size_t iB = vIndB[vB];
        const double mB = geomB.vertexDualAreas[vB];
        massB(static_cast<Eigen::Index>(iB)) = mB;
        Vector<double> curvChange = -blendWeight * F_A_base;
        curvChange(static_cast<Eigen::Index>(fIndA[targetFaceBtoA[vB]])) += blendWeight * (2.0 * M_PI);
        alphaA_perB[iB] = coexactA.solve1Form(curvChange);
        if (initFlatFromMap)
        {
            for (int j = 0; j < twoG; ++j)
            {
                double hol = 0.0;
                for (Halfedge he : cohomA.loops[static_cast<size_t>(j)])
                {
                    const size_t iE = eIndA[he.edge()];
                    const double s = (he == he.edge().halfedge()) ? 1.0 : -1.0;
                    hol += s * (pb.edgeAngleA(iE, iB, zeroC) + alphaA_perB[iB](static_cast<Eigen::Index>(iE)));
                }
                meanExpA[static_cast<size_t>(j)] += mB * std::polar(1.0, hol);
            }
        }
    }
    outFlatA = Vector<double>::Zero(twoG);
    if (initFlatFromMap)
    {
        for (int j = 0; j < twoG; ++j)
            if (std::abs(meanExpA[static_cast<size_t>(j)]) > 1e-12)
                outFlatA(j) = -std::arg(meanExpA[static_cast<size_t>(j)]);
    }

    std::vector<SparseMatrix<std::complex<double>>> slicesA(nA), slicesB(nB);
    FaceData<double> dummyB(meshB, 0.0), dummyA(meshA, 0.0);

    for (Vertex vA : meshA.vertices())
    {
        const size_t iA = vIndA[vA];
        Vector<double> phiEdge(static_cast<Eigen::Index>(meshB.nEdges()));
        for (size_t iE = 0; iE < meshB.nEdges(); ++iE)
            phiEdge(static_cast<Eigen::Index>(iE)) = pb.edgeAngleB(iA, iE, outFlatB) + alphaB_perA[iA](static_cast<Eigen::Index>(iE));
        if (removeResHol)
        {
            Vector<double> resHol(twoG);
            for (int k = 0; k < twoG; ++k)
            {
                double hol = 0.0;
                for (Halfedge he : cohomB.loops[static_cast<size_t>(k)])
                {
                    const size_t iE = eIndB[he.edge()];
                    const double s = (he == he.edge().halfedge()) ? 1.0 : -1.0;
                    hol += s * phiEdge(static_cast<Eigen::Index>(iE));
                }
                resHol(k) = wrapAnglePi(hol);
            }
            phiEdge -= cohomB.harmonicForms * resHol;
        }
        HalfedgeData<Vector2> conn(meshB);
        for (Halfedge ij : meshB.halfedges())
        {
            const size_t iE = eIndB[ij.edge()];
            const double s = (ij == ij.edge().halfedge()) ? 1.0 : -1.0;
            conn[ij] = Vector2::fromAngle(s * phiEdge(static_cast<Eigen::Index>(iE)));
        }
        slicesA[iA] = complexBundleLaplacianDEC(meshB, geomB, conn, dummyB);
    }

    for (Vertex vB : meshB.vertices())
    {
        const size_t iB = vIndB[vB];
        Vector<double> phiEdge(static_cast<Eigen::Index>(meshA.nEdges()));
        for (size_t iE = 0; iE < meshA.nEdges(); ++iE)
            phiEdge(static_cast<Eigen::Index>(iE)) = pb.edgeAngleA(iE, iB, outFlatA) + alphaA_perB[iB](static_cast<Eigen::Index>(iE));
        if (removeResHol)
        {
            Vector<double> resHol(twoG);
            for (int j = 0; j < twoG; ++j)
            {
                double hol = 0.0;
                for (Halfedge he : cohomA.loops[static_cast<size_t>(j)])
                {
                    const size_t iE = eIndA[he.edge()];
                    const double s = (he == he.edge().halfedge()) ? 1.0 : -1.0;
                    hol += s * phiEdge(static_cast<Eigen::Index>(iE));
                }
                resHol(j) = wrapAnglePi(hol);
            }
            phiEdge -= cohomA.harmonicForms * resHol;
        }
        HalfedgeData<Vector2> conn(meshA);
        for (Halfedge ij : meshA.halfedges())
        {
            const size_t iE = eIndA[ij.edge()];
            const double s = (ij == ij.edge().halfedge()) ? 1.0 : -1.0;
            conn[ij] = Vector2::fromAngle(s * phiEdge(static_cast<Eigen::Index>(iE)));
        }
        slicesB[iB] = complexBundleLaplacianDEC(meshA, geomA, conn, dummyA);
    }

    Vector<std::complex<double>> y = Vector<std::complex<double>>::Zero(static_cast<Eigen::Index>(nA * nB));
    Vector<std::complex<double>> xB(static_cast<Eigen::Index>(nB));
    for (size_t iA = 0; iA < nA; ++iA)
    {
        for (size_t iB = 0; iB < nB; ++iB)
            xB(static_cast<Eigen::Index>(iB)) = x(static_cast<Eigen::Index>(iA + iB * nA));
        Vector<std::complex<double>> yB = slicesA[iA] * xB;
        for (size_t iB = 0; iB < nB; ++iB)
            y(static_cast<Eigen::Index>(iA + iB * nA)) += massA(static_cast<Eigen::Index>(iA)) * yB(static_cast<Eigen::Index>(iB));
    }
    for (size_t iB = 0; iB < nB; ++iB)
    {
        Eigen::Index offset = static_cast<Eigen::Index>(iB * nA);
        Vector<std::complex<double>> xA = x.segment(offset, static_cast<Eigen::Index>(nA));
        Vector<std::complex<double>> yA = slicesB[iB] * xA;
        y.segment(offset, static_cast<Eigen::Index>(nA)) += massB(static_cast<Eigen::Index>(iB)) * yA;
    }
    return y;
}

static bool runPhase1()
{
    std::cout << "\n============================================================" << std::endl;
    std::cout << "PHASE 1: Robustness, Intrinsic Delaunay, Threading & Matrix-Free Init" << std::endl;
    std::cout << "============================================================" << std::endl;

    bool allPass = true;

    // --- P1.1: Thread-safety & numerical equivalence (numThreads=1 vs numThreads=N) ---
    {
        auto checkThreadEquiv = [&](const std::string& label, SyntheticMesh& smA, SyntheticMesh& smB,
                                    const Eigen::MatrixXi& Phi) -> bool {
            CohomologyBasis cA, cB;
            cA.build(*smA.mesh, *smA.geom);
            cB.build(*smB.mesh, *smB.geom);
            PinnedCoexactSolver ceA(*smA.mesh, *smA.geom), ceB(*smB.mesh, *smB.geom);
            PoincareBundleConnection pb;
            pb.build(*smA.mesh, *smA.geom, cA, ceA, *smB.mesh, *smB.geom, cB, ceB, Phi);

            const int twoG = 2 * cA.genus;
            const Eigen::Index nVA = static_cast<Eigen::Index>(smA.mesh->nVertices());
            const Eigen::Index nVB = static_cast<Eigen::Index>(smB.mesh->nVertices());
            std::mt19937 rng(9101);
            std::uniform_real_distribution<double> udist(-1.2, 1.2);
            DenseMatrix<std::complex<double>> Z(nVA, nVB);
            for (Eigen::Index i = 0; i < nVA; ++i)
                for (Eigen::Index j = 0; j < nVB; ++j)
                    Z(i, j) = std::complex<double>(udist(rng), udist(rng));
            Vector<double> vCA(twoG), vCB(twoG);
            for (int k = 0; k < twoG; ++k) { vCA(k) = udist(rng); vCB(k) = udist(rng); }

            DenseMatrix<std::complex<double>> gZ1, gZN;
            Vector<double> gCA1, gCB1, gCAN, gCBN;
            double E1 = pb.dirichletEnergyAndGradient(Z, vCA, vCB, gZ1, gCA1, gCB1, 1);
            double EN = pb.dirichletEnergyAndGradient(Z, vCA, vCB, gZN, gCAN, gCBN, 0);
            double Eonly1 = pb.dirichletEnergy(Z, vCA, vCB, 1);
            double EonlyN = pb.dirichletEnergy(Z, vCA, vCB, 0);

            double relE = std::abs(E1 - EN) / std::max(1.0, std::abs(E1));
            double relEonly = std::abs(Eonly1 - EonlyN) / std::max(1.0, std::abs(Eonly1));
            double relGZ = (gZ1 - gZN).norm() / std::max(1e-12, gZ1.norm());
            double relGCA = (gCA1 - gCAN).norm() / std::max(1e-12, gCA1.norm());
            double relGCB = (gCB1 - gCBN).norm() / std::max(1e-12, gCB1.norm());

            bool ok = (relE < 1e-12) && (relEonly < 1e-12) && (relGZ < 1e-12) &&
                      (relGCA < 1e-12) && (relGCB < 1e-12);
            std::cout << "[P1.1] Thread Equivalence (" << label << ", 1 vs " << resolveNumThreads(0)
                      << " threads): " << (ok ? "PASS" : "FAIL")
                      << " | relErr(E,Eonly,gZ,gCA,gCB)=(" << std::scientific << std::setprecision(2)
                      << relE << "," << relEonly << "," << relGZ << "," << relGCA << "," << relGCB << ")"
                      << std::endl;
            return ok;
        };

        auto tA = makeTorus(16, 14);
        auto tB = makeTorus(16, 14);
        Eigen::Matrix2i Dehn; Dehn << 1, 1, 0, 1;
        bool ok1a = checkThreadEquiv("g=1 Dehn V=224", tA, tB, Dehn);
        allPass = ok1a && allPass;

        auto dA = makeDoubleTorus(14, 10);
        auto dB = makeDoubleTorus(14, 10);
        Eigen::Matrix4i I4 = Eigen::Matrix4i::Identity();
        bool ok1b = checkThreadEquiv("g=2 V=294", dA, dB, I4);
        allPass = ok1b && allPass;
    }

    // --- P1.2: Matrix-free BLOPEX init matvec vs legacy sparse-slice matvec (< 1e-12) ---
    {
        auto checkMatrixFreeEquiv = [&](const std::string& label, SyntheticMesh& smA, SyntheticMesh& smB,
                                        const Eigen::MatrixXi& Phi) -> bool {
            MinimalMatchingSolver solver(*smA.mesh, *smB.mesh, *smA.geom, *smB.geom, *smA.geom, *smB.geom);
            solver.options.verbose = false;
            solver.setHomologyMap(Phi);

            VertexData<Face> fAtoB(*smA.mesh), fBtoA(*smB.mesh);
            for (Vertex vA : smA.mesh->vertices())
                fAtoB[vA] = std::get<0>(closestPoint(smA.geom->vertexPositions[vA], *smB.mesh, smB.geom->vertexPositions));
            for (Vertex vB : smB.mesh->vertices())
                fBtoA[vB] = std::get<0>(closestPoint(smB.geom->vertexPositions[vB], *smA.mesh, smA.geom->vertexPositions));

            const Eigen::Index nProd = static_cast<Eigen::Index>(smA.mesh->nVertices() * smB.mesh->nVertices());
            std::mt19937 rng(9201);
            std::uniform_real_distribution<double> udist(-1.0, 1.0);
            Vector<std::complex<double>> x(nProd);
            for (Eigen::Index i = 0; i < nProd; ++i) x(i) = std::complex<double>(udist(rng), udist(rng));

            PinnedCoexactSolver ceA(*smA.mesh, *smA.geom), ceB(*smB.mesh, *smB.geom);
            Vector<double> refFlatA, refFlatB;
            Vector<std::complex<double>> yLegacy = legacySparseInitMatvec(
                *smA.mesh, *smA.geom, solver.cohomologyA(), ceA,
                *smB.mesh, *smB.geom, solver.cohomologyB(), ceB,
                solver.poincare(), fAtoB, fBtoA,
                solver.options.trivialConnectionBlendingWeight,
                solver.options.initializeFlatHolonomyFromMap,
                solver.options.removeResidualSliceHolonomyOnInit,
                x, refFlatA, refFlatB);

            solver.options.numThreads = 1;
            Vector<double> mfFlatA1, mfFlatB1;
            Vector<std::complex<double>> yMF1 = solver.applyMatrixFreeInitMatvec(fAtoB, fBtoA, x, &mfFlatA1, &mfFlatB1);

            solver.options.numThreads = 0;
            Vector<double> mfFlatAN, mfFlatBN;
            Vector<std::complex<double>> yMFN = solver.applyMatrixFreeInitMatvec(fAtoB, fBtoA, x, &mfFlatAN, &mfFlatBN);

            double relErr1 = (yMF1 - yLegacy).norm() / std::max(1e-12, yLegacy.norm());
            double relErrN = (yMFN - yLegacy).norm() / std::max(1e-12, yLegacy.norm());
            double flatErr = (mfFlatA1 - refFlatA).norm() + (mfFlatB1 - refFlatB).norm();

            bool ok = (relErr1 < 1e-12) && (relErrN < 1e-12) && (flatErr < 1e-12);
            std::cout << "[P1.2] Matrix-Free BLOPEX Matvec (" << label << "): " << (ok ? "PASS" : "FAIL")
                      << " | relErr(1T,NT)=(" << std::scientific << std::setprecision(2)
                      << relErr1 << "," << relErrN << "), flatErr=" << flatErr << std::endl;
            return ok;
        };

        auto tA = makeTorus(14, 12);
        auto tB = makeTorus(14, 12, std::sqrt(2.0), 1.0, [](double u, double v, const Vector3& p) {
            return Vector3{p.x * (1.0 + 0.05 * std::sin(u)), p.y, p.z * (1.0 + 0.05 * std::cos(v))};
        });
        Eigen::Matrix2i Dehn; Dehn << 1, 1, 0, 1;
        bool ok2a = checkMatrixFreeEquiv("g=1 Dehn V=168", tA, tB, Dehn);
        allPass = ok2a && allPass;

        auto dA = makeDoubleTorus(12, 8);
        auto dB = makeDoubleTorus(12, 8);
        Eigen::Matrix4i I4 = Eigen::Matrix4i::Identity();
        bool ok2b = checkMatrixFreeEquiv("g=2 V=206", dA, dB, I4);
        allPass = ok2b && allPass;
    }

    // --- P1.3: Auto-Phi on non-isomorphic g=1 (J_A != J_B) + Intrinsic Delaunay vs Raw Meshes ---
    {
        auto deformB = [](double u, double v, const Vector3& p) {
            double s = 1.0 + 0.08 * std::cos(u) - 0.06 * std::sin(v);
            return Vector3{p.x * s * 1.05, p.y * s * 0.96, p.z * (1.0 + 0.07 * std::sin(2.0 * u))};
        };
        // Use distinct aspect ratios (inner-longitude < meridian on A, meridian < inner-longitude on B)
        // so Erickson-Whittlesey swaps generator order and guarantees J_A != J_B (exercising deferred auto-Phi).
        auto tA = makeTorus(18, 14, 1.75, 1.0);
        auto tB = makeTransposedTorus(20, 13, 2.25, 1.0, deformB, 0.25, -0.20);

        // 1) Raw meshes (verify J_A != J_B -> !poincareBundle.isBuilt() -> auto-Phi in closestPointInitialization)
        MinimalMatchingSolver solverRaw(*tA.mesh, *tB.mesh, *tA.geom, *tB.geom, *tA.geom, *tB.geom);
        solverRaw.options.verbose = false;
        solverRaw.options.maxIterations = 400;
        const bool jDifferRaw = (solverRaw.cohomologyA().J != solverRaw.cohomologyB().J);
        const bool unbuiltBefore = !solverRaw.poincare().isBuilt();

        auto t0 = std::chrono::high_resolution_clock::now();
        solverRaw.closestPointInitialization(tA.geom->vertexPositions, tB.geom->vertexPositions);
        const bool builtAfter = solverRaw.poincare().isBuilt();
        const auto epsSchedRaw = solverRaw.recommendedEpsilonSchedule();
        for (double e : epsSchedRaw) solverRaw.optimize(e);
        auto t1 = std::chrono::high_resolution_clock::now();
        double msRaw = std::chrono::duration<double, std::milli>(t1 - t0).count();

        Eigen::MatrixXi phiRaw = solverRaw.poincare().homologyMap();
        auto mRaw = evaluateCorrespondence(solverRaw, *tA.mesh, *tA.geom, *tB.mesh, *tB.geom, &phiRaw);
        bool okRaw = jDifferRaw && unbuiltBefore && builtAfter &&
                     (mRaw.stats.uniquePlusOneA == mRaw.stats.nSlicesA) &&
                     (mRaw.stats.uniquePlusOneB == mRaw.stats.nSlicesB) &&
                     (mRaw.invertedFacesA == 0) && (mRaw.invertedFacesB == 0) &&
                     (mRaw.symDirichletAvg < 2.8) && mRaw.homologyExact;
        allPass = allPass && okRaw;
        std::cout << "  [P1.3a J_A!=J_B=" << (jDifferRaw ? "YES" : "NO")
                  << ", unbuiltBefore=" << (unbuiltBefore ? "YES" : "NO")
                  << ", autoBuilt=" << (builtAfter ? "YES" : "NO")
                  << ", recEps=(" << std::fixed << std::setprecision(1) << epsSchedRaw.front()
                  << "," << epsSchedRaw.back() << ")]" << std::endl;
        printMetricsLine("[P1.3a] Raw Non-Isomorphic g=1 Auto-Phi (V=252 vs 260)", okRaw, mRaw, solverRaw.lastFinalEnergy, msRaw);

        // 2) Intrinsic Delaunay triangulations on the exact same meshes
        IntegerCoordinatesIntrinsicTriangulation intrA(*tA.mesh, *tA.geom, 1e-3);
        IntegerCoordinatesIntrinsicTriangulation intrB(*tB.mesh, *tB.geom, 1e-3);
        intrA.requireFaceAreas(); intrB.requireFaceAreas();
        intrA.inputEdgeLengths *= std::sqrt(1.0 / intrA.faceAreas.raw().sum());
        intrB.inputEdgeLengths *= std::sqrt(1.0 / intrB.faceAreas.raw().sum());
        intrA.flipToDelaunay(); intrB.flipToDelaunay();
        intrA.refreshQuantities(); intrB.refreshQuantities();

        auto ti0 = std::chrono::high_resolution_clock::now();
        MinimalMatchingSolver solverIDT(*intrA.intrinsicMesh, *intrB.intrinsicMesh, intrA, intrB, *tA.geom, *tB.geom);
        solverIDT.options.verbose = false;
        solverIDT.options.maxIterations = 400;
        solverIDT.closestPointInitialization(tA.geom->vertexPositions, tB.geom->vertexPositions);
        for (double e : solverIDT.recommendedEpsilonSchedule()) solverIDT.optimize(e);
        auto ti1 = std::chrono::high_resolution_clock::now();
        double msIDT = std::chrono::duration<double, std::milli>(ti1 - ti0).count();

        ExtractionStats stIDT;
        auto [iPosA, iPosB] = solverIDT.extractCorrespondence(&stIDT);
        VertexData<SurfacePoint> extPosA(*tA.mesh), extPosB(*tB.mesh);
        for (Vertex vA : tA.mesh->vertices())
        {
            SurfacePoint p = iPosA[intrA.intrinsicMesh->vertex(vA.getIndex())];
            if (p != SurfacePoint()) extPosA[vA] = intrB.equivalentPointOnInput(p);
        }
        for (Vertex vB : tB.mesh->vertices())
        {
            SurfacePoint p = iPosB[intrB.intrinsicMesh->vertex(vB.getIndex())];
            if (p != SurfacePoint()) extPosB[vB] = intrA.equivalentPointOnInput(p);
        }
        size_t invA = 0, invB = 0;
        double sdA = computeSymmetricDirichletAndInversions(*tA.mesh, *tA.geom, *tB.mesh, *tB.geom, extPosA, invA);
        double sdB = computeSymmetricDirichletAndInversions(*tB.mesh, *tB.geom, *tA.mesh, *tA.geom, extPosB, invB);
        double sdAvg = 0.5 * (sdA + sdB);
        VertexData<Vertex> vMapIDT = surfacePointMapToNearestVertexMap(*intrA.intrinsicMesh, iPosA);
        Eigen::MatrixXi inducedIDT = CohomologyBasis::inferHomologyMapFromVertexMap(
            *intrA.intrinsicMesh, solverIDT.cohomologyA(), *intrB.intrinsicMesh, intrB, solverIDT.cohomologyB(), vMapIDT);
        bool phiOkIDT = (inducedIDT == solverIDT.poincare().homologyMap());
        bool okIDT = (stIDT.uniquePlusOneA == stIDT.nSlicesA) &&
                     (stIDT.uniquePlusOneB == stIDT.nSlicesB) &&
                     (invA == 0) && (invB == 0) && (sdAvg < 2.8) && phiOkIDT;
        allPass = allPass && okIDT;
        std::cout << "[P1.3b] Intrinsic Delaunay Non-Isomorphic g=1 Auto-Phi: " << (okIDT ? "PASS" : "FAIL")
                  << " | slices=" << stIDT.uniquePlusOneA << "/" << stIDT.nSlicesA
                  << "," << stIDT.uniquePlusOneB << "/" << stIDT.nSlicesB
                  << " | symDir=" << std::fixed << std::setprecision(4) << sdAvg
                  << " (raw=" << mRaw.symDirichletAvg << ")"
                  << " | invF=" << invA << "," << invB
                  << " | Phi_ok=" << (phiOkIDT ? "YES" : "NO")
                  << " | t=" << std::setprecision(0) << msIDT << "ms" << std::endl;

        // 3) Verify diagnostic exception when auto-Phi is non-symplectic (collapsed positions)
        bool threwDiag = false;
        try
        {
            MinimalMatchingSolver solverBad(*tA.mesh, *tB.mesh, *tA.geom, *tB.geom, *tA.geom, *tB.geom);
            VertexData<Vector3> collapsedA(*tA.mesh, Vector3{0.0, 0.0, 0.0});
            solverBad.closestPointInitialization(collapsedA, tB.geom->vertexPositions);
        }
        catch (const std::runtime_error& e)
        {
            std::string msg = e.what();
            threwDiag = (msg.find("NOT symplectic") != std::string::npos) &&
                        (msg.find("Residual") != std::string::npos);
        }
        allPass = allPass && threwDiag;
        std::cout << "[P1.3c] Non-symplectic Auto-Phi Diagnostic Error: " << (threwDiag ? "PASS" : "FAIL") << std::endl;
    }

    // --- P1.4: Intrinsic Delaunay on deformed g=2 double torus ---
    {
        auto deformG2 = [](const Vector3& p) {
            double wL = 1.0 / (1.0 + std::exp(3.0 * p.x));
            return Vector3{p.x * (1.0 + 0.08 * wL),
                           p.y * (1.0 + 0.14 * wL - 0.10 * (1.0 - wL)) + 0.09 * std::sin(p.x),
                           p.z * (1.0 + 0.12 * wL - 0.12 * (1.0 - wL)) + 0.10 * p.x * p.y * 0.25};
        };
        auto dA = makeDoubleTorus(16, 12);
        auto dB = makeDoubleTorus(16, 12, 1.0, 0.42, 1.68, 2, 4, deformG2);

        IntegerCoordinatesIntrinsicTriangulation intrA(*dA.mesh, *dA.geom, 1e-3);
        IntegerCoordinatesIntrinsicTriangulation intrB(*dB.mesh, *dB.geom, 1e-3);
        intrA.requireFaceAreas(); intrB.requireFaceAreas();
        intrA.inputEdgeLengths *= std::sqrt(1.0 / intrA.faceAreas.raw().sum());
        intrB.inputEdgeLengths *= std::sqrt(1.0 / intrB.faceAreas.raw().sum());
        intrA.flipToDelaunay(); intrB.flipToDelaunay();
        intrA.refreshQuantities(); intrB.refreshQuantities();

        auto t0 = std::chrono::high_resolution_clock::now();
        MinimalMatchingSolver solver(*intrA.intrinsicMesh, *intrB.intrinsicMesh, intrA, intrB, *dA.geom, *dB.geom);
        solver.options.verbose = false;
        solver.options.maxIterations = 400;
        solver.closestPointInitialization(dA.geom->vertexPositions, dB.geom->vertexPositions);
        for (double e : solver.recommendedEpsilonSchedule()) solver.optimize(e);
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        ExtractionStats st;
        auto [iPosA, iPosB] = solver.extractCorrespondence(&st);
        VertexData<SurfacePoint> extPosA(*dA.mesh), extPosB(*dB.mesh);
        for (Vertex vA : dA.mesh->vertices())
        {
            SurfacePoint p = iPosA[intrA.intrinsicMesh->vertex(vA.getIndex())];
            if (p != SurfacePoint()) extPosA[vA] = intrB.equivalentPointOnInput(p);
        }
        for (Vertex vB : dB.mesh->vertices())
        {
            SurfacePoint p = iPosB[intrB.intrinsicMesh->vertex(vB.getIndex())];
            if (p != SurfacePoint()) extPosB[vB] = intrA.equivalentPointOnInput(p);
        }
        size_t invA = 0, invB = 0;
        double sdA = computeSymmetricDirichletAndInversions(*dA.mesh, *dA.geom, *dB.mesh, *dB.geom, extPosA, invA);
        double sdB = computeSymmetricDirichletAndInversions(*dB.mesh, *dB.geom, *dA.mesh, *dA.geom, extPosB, invB);
        double sdAvg = 0.5 * (sdA + sdB);
        VertexData<Vertex> vMap = surfacePointMapToNearestVertexMap(*intrA.intrinsicMesh, iPosA);
        Eigen::MatrixXi induced = CohomologyBasis::inferHomologyMapFromVertexMap(
            *intrA.intrinsicMesh, solver.cohomologyA(), *intrB.intrinsicMesh, intrB, solver.cohomologyB(), vMap);
        bool phiOk = (induced == solver.poincare().homologyMap());
        bool okG2IDT = (st.uniquePlusOneA == st.nSlicesA) &&
                       (st.uniquePlusOneB == st.nSlicesB) &&
                       (invA == 0) && (invB == 0) && (sdAvg < 3.0) && phiOk;
        allPass = allPass && okG2IDT;
        std::cout << "[P1.4] Intrinsic Delaunay Deformed g=2 Auto-Phi (V=398): " << (okG2IDT ? "PASS" : "FAIL")
                  << " | slices=" << st.uniquePlusOneA << "/" << st.nSlicesA
                  << "," << st.uniquePlusOneB << "/" << st.nSlicesB
                  << " | symDir=" << std::fixed << std::setprecision(4) << sdAvg
                  << " | invF=" << invA << "," << invB
                  << " | Phi_ok=" << (phiOk ? "YES" : "NO")
                  << " | t=" << std::setprecision(0) << ms << "ms" << std::endl;
    }

    // --- P1.5: Noisy spiky-curvature stress test (|K_f| > pi/2 & |F_ARAKELOV| > pi/2) + sliver guard ---
    {
        // Apply localized outward curvature spikes + realistic local-edge-scaled Gaussian normal noise
        // (producing spiky |K_f| > pi/2 and raw ARAKELOV |F_f| > maxSafeFaceCurvature without input
        // self-intersections or bridge pinching).
        auto applyNoisySpikyPerturbation = [](SyntheticMesh& sm, double sigmaLocal, unsigned int seed,
                                              const std::vector<size_t>& spikeFaceIndices,
                                              double capScale = 1.38, double capH = 0.88, double ringScale = 0.41) {
            sm.geom->requireFaceNormals();
            sm.geom->requireEdgeLengths();
            for (size_t fIdx : spikeFaceIndices)
            {
                if (fIdx >= sm.mesh->nFaces()) continue;
                Face f = sm.mesh->face(fIdx);
                Halfedge he = f.halfedge();
                Vertex v0 = he.tailVertex(), v1 = he.tipVertex(), v2 = he.next().tipVertex();
                double localH = (sm.geom->edgeLengths[he.edge()] +
                                 sm.geom->edgeLengths[he.next().edge()] +
                                 sm.geom->edgeLengths[he.next().next().edge()]) / 3.0;
                Vector3 c = (sm.geom->vertexPositions[v0] + sm.geom->vertexPositions[v1] +
                             sm.geom->vertexPositions[v2]) / 3.0;
                Vector3 nf = sm.geom->faceNormals[f];
                std::vector<Vertex> ring;
                for (Vertex vc : {v0, v1, v2})
                {
                    for (Halfedge out : vc.outgoingHalfedges())
                    {
                        Vertex nb = out.tipVertex();
                        if (nb == v0 || nb == v1 || nb == v2) continue;
                        if (std::find(ring.begin(), ring.end(), nb) == ring.end()) ring.push_back(nb);
                    }
                }
                // Embedded dome-knob bump (tall steep cap, minimal overhang): concentrates positive
                // Gaussian curvature (|K_f| > pi/2) on the cap face without self-intersection or folding.
                for (Vertex vc : {v0, v1, v2})
                    sm.geom->vertexPositions[vc] = c + capScale * (sm.geom->vertexPositions[vc] - c) + capH * localH * nf;
                for (Vertex nb : ring)
                    sm.geom->vertexPositions[nb] = c + ringScale * (sm.geom->vertexPositions[nb] - c) + 0.10 * localH * nf;
            }
            sm.geom->refreshQuantities();
            sm.geom->requireVertexNormals();
            sm.geom->requireEdgeLengths();

            std::mt19937 rng(seed);
            std::normal_distribution<double> normalNoise(0.0, 1.0);
            for (Vertex v : sm.mesh->vertices())
            {
                double localH = 0.0;
                size_t deg = 0;
                for (Halfedge out : v.outgoingHalfedges())
                {
                    localH += sm.geom->edgeLengths[out.edge()];
                    ++deg;
                }
                localH /= static_cast<double>(std::max<size_t>(1, deg));
                double d = std::clamp(normalNoise(rng), -0.85, 1.5) * sigmaLocal * localH;
                sm.geom->vertexPositions[v] += d * sm.geom->vertexNormals[v];
            }
            sm.geom->refreshQuantities();
            normalizeUnitArea(*sm.mesh, *sm.geom);
        };

        // Run noisy-curvature stress test using the production intrinsic Delaunay pipeline
        // (eliminating negative cotan weights while testing ARAKELOV curvature spike guard).
        auto runSpikyCase = [&](const std::string& label, SyntheticMesh& smA, SyntheticMesh& smB,
                                double maxSD, bool addOneLandmark) -> bool {
            IntegerCoordinatesIntrinsicTriangulation intrA(*smA.mesh, *smA.geom, 1e-3);
            IntegerCoordinatesIntrinsicTriangulation intrB(*smB.mesh, *smB.geom, 1e-3);
            intrA.requireFaceAreas(); intrB.requireFaceAreas();
            intrA.inputEdgeLengths *= std::sqrt(1.0 / intrA.faceAreas.raw().sum());
            intrB.inputEdgeLengths *= std::sqrt(1.0 / intrB.faceAreas.raw().sum());
            intrA.flipToDelaunay(); intrB.flipToDelaunay();
            intrA.refreshQuantities(); intrB.refreshQuantities();

            intrA.requireFaceGaussianCurvatures();
            intrB.requireFaceGaussianCurvatures();
            smA.geom->requireFaceGaussianCurvatures();
            smB.geom->requireFaceGaussianCurvatures();
            const double maxRawK_ext = std::max(smA.geom->faceGaussianCurvatures.raw().cwiseAbs().maxCoeff(),
                                                smB.geom->faceGaussianCurvatures.raw().cwiseAbs().maxCoeff());
            const double maxRawK_intr = std::max(intrA.faceGaussianCurvatures.raw().cwiseAbs().maxCoeff(),
                                                 intrB.faceGaussianCurvatures.raw().cwiseAbs().maxCoeff());

            auto t0 = std::chrono::high_resolution_clock::now();
            MinimalMatchingSolver solver(*intrA.intrinsicMesh, *intrB.intrinsicMesh,
                                         intrA, intrB, *smA.geom, *smB.geom);
            solver.options.verbose = false;
            solver.options.maxIterations = 400;
            solver.options.doubleWellCoeff = 15.0;
            solver.options.poincareBaseCurvature = BaseCurvatureMode::ARAKELOV;
            if (addOneLandmark)
            {
                solver.setLandmarks({{{SurfacePoint(intrA.intrinsicMesh->vertex(0))},
                                      {SurfacePoint(intrB.intrinsicMesh->vertex(0))}, 1.0}});
            }

            solver.closestPointInitialization(smA.geom->vertexPositions, smB.geom->vertexPositions);
            const auto& gStatsA = solver.poincare().curvatureGuardStatsA();
            const auto& gStatsB = solver.poincare().curvatureGuardStatsB();
            const double sumErrA = std::abs(solver.poincare().baseCurvatureA().sum() - 2.0 * M_PI);
            const double sumErrB = std::abs(solver.poincare().baseCurvatureB().sum() - 2.0 * M_PI);

            const auto sched = solver.recommendedEpsilonSchedule();
            for (double e : sched) solver.optimize(e);
            auto t1 = std::chrono::high_resolution_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            ExtractionStats st;
            auto [iPosA, iPosB] = solver.extractCorrespondence(&st);
            VertexData<SurfacePoint> extPosA(*smA.mesh), extPosB(*smB.mesh);
            for (Vertex vA : smA.mesh->vertices())
            {
                SurfacePoint p = iPosA[intrA.intrinsicMesh->vertex(vA.getIndex())];
                if (p != SurfacePoint()) extPosA[vA] = intrB.equivalentPointOnInput(p);
            }
            for (Vertex vB : smB.mesh->vertices())
            {
                SurfacePoint p = iPosB[intrB.intrinsicMesh->vertex(vB.getIndex())];
                if (p != SurfacePoint()) extPosB[vB] = intrA.equivalentPointOnInput(p);
            }
            size_t invA = 0, invB = 0;
            double sdA = computeSymmetricDirichletAndInversions(*smA.mesh, *smA.geom, *smB.mesh, *smB.geom, extPosA, invA);
            double sdB = computeSymmetricDirichletAndInversions(*smB.mesh, *smB.geom, *smA.mesh, *smA.geom, extPosB, invB);
            double sdAvg = 0.5 * (sdA + sdB);
            VertexData<Vertex> vMap = surfacePointMapToNearestVertexMap(*intrA.intrinsicMesh, iPosA);
            Eigen::MatrixXi induced = CohomologyBasis::inferHomologyMapFromVertexMap(
                *intrA.intrinsicMesh, solver.cohomologyA(), *intrB.intrinsicMesh, intrB, solver.cohomologyB(), vMap);
            bool phiOk = (induced == solver.poincare().homologyMap());

            bool guardEngaged = gStatsA.triggered || gStatsB.triggered;
            bool ok = (std::max(maxRawK_ext, maxRawK_intr) > 0.5 * M_PI) &&
                      guardEngaged &&
                      (gStatsA.finalMaxAbs <= solver.options.maxSafeFaceCurvature + 1e-12) &&
                      (gStatsB.finalMaxAbs <= solver.options.maxSafeFaceCurvature + 1e-12) &&
                      (sumErrA < 1e-12) && (sumErrB < 1e-12) &&
                      (st.uniquePlusOneA == st.nSlicesA) &&
                      (st.uniquePlusOneB == st.nSlicesB) &&
                      (invA == 0) && (invB == 0) &&
                      (sdAvg < maxSD) && phiOk;

            std::cout << "  [" << label << " guard: max|K_f|(ext,intr)=(" << std::fixed << std::setprecision(3)
                      << maxRawK_ext << "," << maxRawK_intr << ")"
                      << ", rawMax|F|=(" << gStatsA.rawMaxAbs << "," << gStatsB.rawMaxAbs << ")"
                      << " -> finalMax|F|=(" << gStatsA.finalMaxAbs << "," << gStatsB.finalMaxAbs << ")"
                      << " (diffSteps=" << gStatsA.diffusionSteps << "," << gStatsB.diffusionSteps
                      << "), |sum-2pi|=" << std::scientific << std::setprecision(2) << std::max(sumErrA, sumErrB)
                      << "]" << std::endl;
            std::cout << label << ": " << (ok ? "PASS" : "FAIL")
                      << " | slices=" << st.uniquePlusOneA << "/" << st.nSlicesA
                      << "," << st.uniquePlusOneB << "/" << st.nSlicesB
                      << " | symDir=" << std::fixed << std::setprecision(4) << sdAvg
                      << " | invF=" << invA << "/" << smA.mesh->nFaces()
                      << "," << invB << "/" << smB.mesh->nFaces()
                      << " | Phi_ok=" << (phiOk ? "YES" : "NO")
                      << " | t=" << std::setprecision(0) << ms << "ms" << std::endl;
            return ok;
        };

        auto pickOuterSpikeFaces = [](SyntheticMesh& sm, size_t count) {
            sm.geom->requireFaceNormals();
            std::vector<size_t> picked;
            std::vector<bool> blocked(sm.mesh->nVertices(), false);
            blocked[0] = true; // keep vertex 0 unperturbed for landmark if used
            const size_t stride = std::max<size_t>(1, sm.mesh->nFaces() / (count + 2));
            for (size_t offset = stride / 2; offset < sm.mesh->nFaces() && picked.size() < count; ++offset)
            {
                Face f = sm.mesh->face(offset);
                // Only pick well-spaced outer faces whose normal points outward radially
                Vector3 c{0.0, 0.0, 0.0};
                bool okVerts = true;
                for (Vertex v : f.adjacentVertices())
                {
                    c += sm.geom->vertexPositions[v];
                    if (blocked[v.getIndex()]) okVerts = false;
                    for (Vertex nb : v.adjacentVertices())
                        if (blocked[nb.getIndex()]) okVerts = false;
                }
                if (!okVerts) continue;
                c /= 3.0;
                if (dot(sm.geom->faceNormals[f], c) > 0.5 * c.norm())
                {
                    picked.push_back(f.getIndex());
                    for (Vertex v : f.adjacentVertices())
                    {
                        blocked[v.getIndex()] = true;
                        for (Vertex nb : v.adjacentVertices())
                        {
                            blocked[nb.getIndex()] = true;
                            for (Vertex nb2 : nb.adjacentVertices()) blocked[nb2.getIndex()] = true;
                        }
                    }
                    offset += stride;
                }
            }
            return picked;
        };

        auto tA = makeTorus(20, 14, 2.0, 1.0);
        auto tB = makeTorus(20, 14, 2.0, 1.0, [](double u, double v, const Vector3& p) {
            double s = 1.0 + 0.06 * std::sin(u) * std::cos(v);
            return Vector3{p.x * s, p.y * s, p.z * (1.0 + 0.05 * std::cos(2.0 * u))};
        });
        auto spikesG1 = pickOuterSpikeFaces(tA, 2);
        applyNoisySpikyPerturbation(tA, 0.35, 5101, spikesG1);
        applyNoisySpikyPerturbation(tB, 0.35, 5111, spikesG1);
        bool ok5a = runSpikyCase("[P1.5a] Noisy Spiky g=1 Torus (V=280)", tA, tB, 6.0, true);
        allPass = ok5a && allPass;

        auto dA = makeDoubleTorus(16, 12);
        auto dB = makeDoubleTorus(16, 12, 1.0, 0.42, 1.68, 2, 4, [](const Vector3& p) {
            return Vector3{p.x * 1.05, p.y * 0.96 + 0.06 * std::sin(p.x), p.z * 1.04};
        });
        auto spikesG2 = pickOuterSpikeFaces(dA, 2);
        applyNoisySpikyPerturbation(dA, 0.25, 5102, spikesG2, 1.44, 1.15, 0.39);
        applyNoisySpikyPerturbation(dB, 0.25, 5112, spikesG2, 1.44, 1.15, 0.39);
        bool ok5b = runSpikyCase("[P1.5b] Noisy Spiky g=2 Double Torus (V=398)", dA, dB, 6.0, false);
        allPass = ok5b && allPass;

        // P1.5c: Near-degenerate sliver triangle guard in computeBergmanForm / PoincareBundleConnection
        Eigen::MatrixXi I2 = Eigen::MatrixXi::Identity(2, 2);
        auto sA = makeTorus(12, 10, 2.0, 1.0);
        auto sB = makeTorus(12, 10, 2.0, 1.0);
        {
            Face sf = sB.mesh->face(5);
            Halfedge sh = sf.halfedge();
            Vertex v0 = sh.tailVertex();
            Vertex v1 = sh.tipVertex();
            Vertex v2 = sh.next().tipVertex();
            // Collapse v2 almost onto segment (v0, v1) so altitude y2 < 1e-13 (sliver triangle)
            sB.geom->vertexPositions[v2] = 0.5 * (sB.geom->vertexPositions[v0] + sB.geom->vertexPositions[v1]) +
                                           Vector3{1e-14, 0.0, 0.0};
            sB.geom->refreshQuantities();
        }
        CohomologyBasis cA, cB;
        cA.build(*sA.mesh, *sA.geom);
        cB.build(*sB.mesh, *sB.geom);
        PinnedCoexactSolver ceA(*sA.mesh, *sA.geom), ceB(*sB.mesh, *sB.geom);
        PoincareBundleConnection pbSliver;
        pbSliver.build(*sA.mesh, *sA.geom, cA, ceA, *sB.mesh, *sB.geom, cB, ceB, I2, 1e-2, BaseCurvatureMode::ARAKELOV);
        bool finiteCurv = pbSliver.baseCurvatureA().allFinite() && pbSliver.baseCurvatureB().allFinite();
        double sumErrSliver = std::abs(pbSliver.baseCurvatureB().sum() - 2.0 * M_PI);
        bool ok5c = finiteCurv && (sumErrSliver < 1e-12) &&
                    (pbSliver.baseCurvatureB().cwiseAbs().maxCoeff() <= 0.25 * M_PI + 1e-12);
        allPass = ok5c && allPass;
        std::cout << "[P1.5c] Bergman Sliver Triangle Guard: " << (ok5c ? "PASS" : "FAIL")
                  << " | finite=" << (finiteCurv ? "YES" : "NO")
                  << ", |sum-2pi|=" << std::scientific << std::setprecision(2) << sumErrSliver
                  << ", max|F_B|=" << std::fixed << std::setprecision(4)
                  << pbSliver.baseCurvatureB().cwiseAbs().maxCoeff() << std::endl;

        // P1.5d: Extreme curvature spike (> 0.5*pi) guard check with maxSafeFaceCurvature = 0.5*pi
        auto eA = makeTorus(14, 12, 2.0, 1.0);
        auto eB = makeTorus(14, 12, 2.0, 1.0);
        {
            eB.geom->requireFaceNormals();
            eB.geom->requireMeshLengthScale();
            const double h = eB.geom->meshLengthScale;
            Face ef = eB.mesh->face(20);
            Halfedge eh = ef.halfedge();
            Vertex v0 = eh.tailVertex(), v1 = eh.tipVertex(), v2 = eh.next().tipVertex();
            Vector3 c = (eB.geom->vertexPositions[v0] + eB.geom->vertexPositions[v1] + eB.geom->vertexPositions[v2]) / 3.0;
            Vector3 nf = eB.geom->faceNormals[ef];
            std::vector<Vertex> ring;
            for (Vertex vc : {v0, v1, v2})
            {
                for (Halfedge out : vc.outgoingHalfedges())
                {
                    Vertex nb = out.tipVertex();
                    if (nb == v0 || nb == v1 || nb == v2) continue;
                    if (std::find(ring.begin(), ring.end(), nb) == ring.end()) ring.push_back(nb);
                }
            }
            // Pinched blister where all 3 corners of face ef approach spherical-triangle bound -> K_f > 4 rad
            for (Vertex vc : {v0, v1, v2})
            {
                eB.geom->vertexPositions[vc] = c + 2.0 * (eB.geom->vertexPositions[vc] - c) + (0.25 * h) * nf;
            }
            for (Vertex nb : ring)
            {
                eB.geom->vertexPositions[nb] = c + 0.02 * (eB.geom->vertexPositions[nb] - c) - (0.05 * h) * nf;
            }
            eB.geom->refreshQuantities();
        }
        CohomologyBasis ceCohA, ceCohB;
        ceCohA.build(*eA.mesh, *eA.geom);
        ceCohB.build(*eB.mesh, *eB.geom);
        PinnedCoexactSolver ceSolA(*eA.mesh, *eA.geom), ceSolB(*eB.mesh, *eB.geom);
        PoincareBundleConnection pbExtreme;
        pbExtreme.build(*eA.mesh, *eA.geom, ceCohA, ceSolA, *eB.mesh, *eB.geom, ceCohB, ceSolB,
                        I2, 1e-2, BaseCurvatureMode::ARAKELOV, 0, 0.5 * M_PI);
        const auto& exSt = pbExtreme.curvatureGuardStatsB();
        const double exSumErr = std::abs(pbExtreme.baseCurvatureB().sum() - 2.0 * M_PI);
        bool ok5d = exSt.triggered && (exSt.rawMaxAbs > 0.5 * M_PI) &&
                    (exSt.finalMaxAbs <= 0.5 * M_PI + 1e-12) && (exSumErr < 1e-12);
        allPass = ok5d && allPass;
        std::cout << "[P1.5d] Extreme >pi/2 Curvature Spike Guard: " << (ok5d ? "PASS" : "FAIL")
                  << " | rawMax|F|=" << std::fixed << std::setprecision(3) << exSt.rawMaxAbs
                  << " -> finalMax|F|=" << exSt.finalMaxAbs
                  << " (diffSteps=" << exSt.diffusionSteps << ", blend=" << exSt.blendFactor
                  << "), |sum-2pi|=" << std::scientific << std::setprecision(2) << exSumErr << std::endl;
    }

    std::cout << "PHASE 1 OVERALL: " << (allPass ? "PASS" : "FAIL") << std::endl;
    return allPass;
}

// ============================================================================
// PERFORMANCE & SCALING BENCHMARKS (Task 1.4.5)
// ============================================================================
struct BenchResult
{
    std::string name;
    int genus = 0;
    size_t nV = 0;
    double init1T_ms = 0.0;
    double solve1T_ms = 0.0;
    double total1T_ms = 0.0;
    int iters1T = 0;
    double initNT_ms = 0.0;
    double solveNT_ms = 0.0;
    double totalNT_ms = 0.0;
    int itersNT = 0;
    double rssMB = 0.0;
    double peakRssMB = 0.0;
    double symDir = 0.0;
    bool ok = false;
};

static BenchResult runSingleBenchmarkCase(const std::string& name,
                                          SyntheticMesh& smA,
                                          SyntheticMesh& smB,
                                          const Eigen::MatrixXi& Phi,
                                          double epsCoef,
                                          int maxIters,
                                          bool addLandmarks)
{
    BenchResult res;
    res.name = name;
    res.genus = smA.mesh->genus();
    res.nV = smA.mesh->nVertices();

    auto runWithThreads = [&](int nThreads, double& initMs, double& solveMs, double& totalMs,
                              int& iters, double& symDir, bool& pass) {
        auto tAll0 = std::chrono::high_resolution_clock::now();
        MinimalMatchingSolver solver(*smA.mesh, *smB.mesh, *smA.geom, *smB.geom, *smA.geom, *smB.geom);
        solver.options.verbose = false;
        solver.options.maxIterations = maxIters;
        solver.options.doubleWellCoeff = 15.0;
        solver.options.numThreads = nThreads;
        Eigen::MatrixXi activePhi = Phi;
        if (Phi.rows() == 0)
        {
            activePhi = solver.inferAndSetHomologyMap(identityVertexMap(*smA.mesh, *smB.mesh));
        }
        else
        {
            solver.setHomologyMap(activePhi);
        }
        if (addLandmarks)
        {
            if (res.genus == 1)
            {
                solver.setLandmarks({{{SurfacePoint(smA.mesh->vertex(0))}, {SurfacePoint(smB.mesh->vertex(0))}, 1.0}});
            }
            else
            {
                size_t lmL = 10;
                size_t lmR = smA.mesh->nVertices() / 2 + 10;
                solver.setLandmarks({
                    {{SurfacePoint(smA.mesh->vertex(lmL))}, {SurfacePoint(smB.mesh->vertex(lmL))}, 1.0},
                    {{SurfacePoint(smA.mesh->vertex(lmR))}, {SurfacePoint(smB.mesh->vertex(lmR))}, 1.0}
                });
            }
        }

        auto tInit0 = std::chrono::high_resolution_clock::now();
        solver.closestPointInitialization(smA.geom->vertexPositions, smB.geom->vertexPositions);
        auto tInit1 = std::chrono::high_resolution_clock::now();

        auto tSolve0 = std::chrono::high_resolution_clock::now();
        solver.optimize(epsCoef);
        auto tSolve1 = std::chrono::high_resolution_clock::now();
        auto tAll1 = std::chrono::high_resolution_clock::now();

        initMs = std::chrono::duration<double, std::milli>(tInit1 - tInit0).count();
        solveMs = std::chrono::duration<double, std::milli>(tSolve1 - tSolve0).count();
        totalMs = std::chrono::duration<double, std::milli>(tAll1 - tAll0).count();
        iters = std::max(1, solver.lastLbfgsIters);

        auto m = evaluateCorrespondence(solver, *smA.mesh, *smA.geom, *smB.mesh, *smB.geom, &activePhi);
        symDir = m.symDirichletAvg;
        pass = (m.stats.uniquePlusOneA == m.stats.nSlicesA) &&
               (m.stats.uniquePlusOneB == m.stats.nSlicesB) &&
               (m.invertedFacesA == 0) && (m.invertedFacesB == 0) &&
               m.homologyExact;
        std::cout << "    [" << (nThreads == 1 ? 1 : resolveNumThreads(nThreads)) << "T breakdown] "
                  << "init(build=" << std::fixed << std::setprecision(1) << solver.lastInitBuildMs
                  << "ms, matvec=" << solver.lastInitMatvecMs << "ms/" << solver.lastInitMatvecCalls
                  << "calls, blopexOther=" << (solver.lastInitBlopexMs - solver.lastInitMatvecMs)
                  << "ms) | solve(dir=" << solver.lastDirichletMs
                  << "ms, costFn=" << solver.lastCostFnMs << "ms/" << solver.lastCostFnCalls
                  << "calls, lbfgsOther=" << (solveMs - solver.lastCostFnMs) << "ms)" << std::endl;
    };

    bool ok1 = false, okN = false;
    double sd1 = 0.0, sdN = 0.0;
    runWithThreads(1, res.init1T_ms, res.solve1T_ms, res.total1T_ms, res.iters1T, sd1, ok1);
    runWithThreads(0, res.initNT_ms, res.solveNT_ms, res.totalNT_ms, res.itersNT, sdN, okN);
    res.rssMB = getCurrentRssMB();
    res.peakRssMB = getPeakRssMB();
    res.symDir = sdN;
    res.ok = ok1 && okN;

    const double msPerIter1T = res.solve1T_ms / static_cast<double>(res.iters1T);
    const double msPerIterNT = res.solveNT_ms / static_cast<double>(res.itersNT);
    const double initSpeedup = res.init1T_ms / std::max(1e-6, res.initNT_ms);
    const double solveSpeedup = res.solve1T_ms / std::max(1e-6, res.solveNT_ms);
    const double iterSpeedup = msPerIter1T / std::max(1e-6, msPerIterNT);
    const double totalSpeedup = res.total1T_ms / std::max(1e-6, res.totalNT_ms);

    std::cout << "[BENCH] " << res.name << " (g=" << res.genus << ", V=" << res.nV << "): "
              << (res.ok ? "PASS" : "FAIL")
              << " | symDir=" << std::fixed << std::setprecision(4) << res.symDir << std::endl;
    std::cout << "  1T (" << res.iters1T << " iters): init=" << std::setprecision(1) << res.init1T_ms
              << "ms, solve=" << res.solve1T_ms << "ms (" << std::setprecision(2) << msPerIter1T
              << " ms/iter), total=" << std::setprecision(1) << res.total1T_ms << "ms" << std::endl;
    std::cout << "  " << resolveNumThreads(0) << "T (" << res.itersNT << " iters): init=" << std::setprecision(1)
              << res.initNT_ms << "ms (" << std::setprecision(2) << initSpeedup << "x), solve="
              << std::setprecision(1) << res.solveNT_ms << "ms (" << std::setprecision(2) << msPerIterNT
              << " ms/iter, " << iterSpeedup << "x/iter, " << solveSpeedup << "x solve), total="
              << std::setprecision(1) << res.totalNT_ms << "ms (" << std::setprecision(2) << totalSpeedup
              << "x) | RSS=" << std::setprecision(1) << res.rssMB << "MB, PeakRSS=" << res.peakRssMB << "MB"
              << std::endl;

    return res;
}

static bool runBenchmarks(const std::string& onlyCase = "")
{
    std::cout << "\n============================================================" << std::endl;
    std::cout << "PHASE 1 PERFORMANCE & SCALING BENCHMARKS (hw threads=" << resolveNumThreads(0) << ")" << std::endl;
    std::cout << "============================================================" << std::endl;

    auto deformG1 = [](double u, double v, const Vector3& p) {
        double s = 1.0 + 0.08 * std::sin(u) * std::cos(v);
        return Vector3{p.x * s, p.y * s, p.z * (1.0 + 0.06 * std::cos(2.0 * u))};
    };
    auto deformG2 = [](const Vector3& p) {
        double wL = 1.0 / (1.0 + std::exp(3.0 * p.x));
        double scaleY = 1.0 + 0.16 * wL - 0.12 * (1.0 - wL);
        double scaleZ = 1.0 + 0.14 * wL - 0.15 * (1.0 - wL);
        double x = p.x * (1.0 + 0.08 * wL);
        double y = p.y * scaleY + 0.14 * std::sin(0.8 * p.x);
        double z = p.z * scaleZ + 0.16 * p.x * p.y * 0.25;
        return Vector3{x, y, z};
    };

    bool allPass = true;
    Eigen::MatrixXi autoPhi;

    if (onlyCase.empty() || onlyCase == "g1_500")
    {
        auto a = makeTorus(25, 20, 2.0, 1.0);
        auto b = makeTorus(25, 20, 2.0, 1.0, deformG1);
        allPass = runSingleBenchmarkCase("g1_V500", a, b, autoPhi, 50.0, 400, true).ok && allPass;
    }
    if (onlyCase.empty() || onlyCase == "g1_1000")
    {
        auto a = makeTorus(40, 25, 2.0, 1.0);
        auto b = makeTorus(40, 25, 2.0, 1.0, deformG1);
        allPass = runSingleBenchmarkCase("g1_V1000", a, b, autoPhi, 50.0, 400, true).ok && allPass;
    }
    if (onlyCase.empty() || onlyCase == "g1_1500")
    {
        auto a = makeTorus(50, 30, 2.0, 1.0);
        auto b = makeTorus(50, 30, 2.0, 1.0, deformG1);
        allPass = runSingleBenchmarkCase("g1_V1500", a, b, autoPhi, 50.0, 400, true).ok && allPass;
    }
    if (onlyCase.empty() || onlyCase == "g2_574")
    {
        auto a = makeDoubleTorus(20, 14);
        auto b = makeDoubleTorus(20, 14, 1.0, 0.42, 1.68, 2, 4, deformG2);
        allPass = runSingleBenchmarkCase("g2_V574", a, b, autoPhi, 50.0, 400, true).ok && allPass;
    }
    if (onlyCase.empty() || onlyCase == "g2_1200")
    {
        auto a = makeDoubleTorus(30, 20);
        auto b = makeDoubleTorus(30, 20, 1.0, 0.42, 1.68, 2, 4, deformG2);
        allPass = runSingleBenchmarkCase("g2_V1214", a, b, autoPhi, 50.0, 400, true).ok && allPass;
    }

    std::cout << "BENCHMARKS OVERALL: " << (allPass ? "PASS" : "FAIL") << std::endl;
    return allPass;
}

static bool exportCliTestMeshes(const std::string& outDir)
{
    std::filesystem::create_directories(outDir + "/g1_noniso");
    std::filesystem::create_directories(outDir + "/g2_deformed");

    // 1. Non-isomorphic g=1 tori (V_A=252 vs V_B=260, verified cohom_A.J != cohom_B.J even after Delaunay!)
    auto deformG1 = [](double u, double v, const Vector3& p) {
        double s = 1.0 + 0.08 * std::cos(u) - 0.06 * std::sin(v);
        return Vector3{p.x * s * 1.05, p.y * s * 0.96, p.z * (1.0 + 0.07 * std::sin(2.0 * u))};
    };
    auto tA = makeTorus(18, 14, 2.0, 1.0);
    auto tB = makeTransposedTorus(20, 13, 2.0, 1.0, deformG1, 0.25, -0.20);

    // Check J_A != J_B after intrinsic Delaunay flip
    IntegerCoordinatesIntrinsicTriangulation intrA(*tA.mesh, *tA.geom, 1e-3);
    IntegerCoordinatesIntrinsicTriangulation intrB(*tB.mesh, *tB.geom, 1e-3);
    intrA.requireFaceAreas(); intrB.requireFaceAreas();
    intrA.inputEdgeLengths *= std::sqrt(1.0 / intrA.faceAreas.raw().sum());
    intrB.inputEdgeLengths *= std::sqrt(1.0 / intrB.faceAreas.raw().sum());
    intrA.flipToDelaunay(); intrB.flipToDelaunay();
    intrA.refreshQuantities(); intrB.refreshQuantities();
    CohomologyBasis cA, cB;
    cA.build(*intrA.intrinsicMesh, intrA);
    cB.build(*intrB.intrinsicMesh, intrB);
    std::cout << "[ExportCLI] g1_noniso: V_A=" << tA.mesh->nVertices() << ", V_B=" << tB.mesh->nVertices()
              << ", intrDelaunay(J_A != J_B)=" << ((cA.J != cB.J) ? "YES" : "NO") << std::endl;

    writeSurfaceMesh(*tA.mesh, *tA.geom, outDir + "/g1_noniso/torusA.obj");
    writeSurfaceMesh(*tB.mesh, *tB.geom, outDir + "/g1_noniso/torusB.obj");

    // 2. Deformed g=2 double tori (V=398)
    auto deformG2 = [](const Vector3& p) {
        double wL = 1.0 / (1.0 + std::exp(3.0 * p.x));
        return Vector3{p.x * (1.0 + 0.08 * wL),
                       p.y * (1.0 + 0.14 * wL - 0.10 * (1.0 - wL)) + 0.09 * std::sin(p.x),
                       p.z * (1.0 + 0.12 * wL - 0.12 * (1.0 - wL)) + 0.10 * p.x * p.y * 0.25};
    };
    auto dA = makeDoubleTorus(16, 12);
    auto dB = makeDoubleTorus(16, 12, 1.0, 0.42, 1.68, 2, 4, deformG2);
    std::cout << "[ExportCLI] g2_deformed: V_A=" << dA.mesh->nVertices() << ", V_B=" << dB.mesh->nVertices() << std::endl;

    writeSurfaceMesh(*dA.mesh, *dA.geom, outDir + "/g2_deformed/doubleA.obj");
    writeSurfaceMesh(*dB.mesh, *dB.geom, outDir + "/g2_deformed/doubleB.obj");
    return true;
}

// ============================================================================
// PHASE 2A VALIDATION: Real g=22 Bones, VTK I/O, EW Cohomology, Spectral Init,
// Consensus Phi, Open-Surface Hole Capping, Topology-Preserving Decimation
// ============================================================================
static std::pair<std::unique_ptr<ManifoldSurfaceMesh>, std::unique_ptr<VertexPositionGeometry>>
punctureMeshDisks(ManifoldSurfaceMesh& srcMesh,
                  VertexPositionGeometry& srcGeom,
                  const std::vector<std::pair<size_t, int>>& centerAndRings)
{
    srcGeom.requireVertexPositions();
    auto vInd = srcMesh.getVertexIndices();
    auto fInd = srcMesh.getFaceIndices();
    const size_t nV = srcMesh.nVertices();
    const size_t nF = srcMesh.nFaces();

    std::vector<char> removeFace(nF, 0);
    for (auto [centerIdx, rings] : centerAndRings)
    {
        if (centerIdx >= nV) continue;
        std::vector<int> vDist(nV, -1);
        std::queue<Vertex> q;
        Vertex root = srcMesh.vertex(centerIdx);
        vDist[vInd[root]] = 0;
        q.push(root);
        while (!q.empty())
        {
            Vertex u = q.front();
            q.pop();
            int d = vDist[vInd[u]];
            if (d >= rings) continue;
            for (Face f : u.adjacentFaces())
            {
                removeFace[fInd[f]] = 1;
            }
            for (Vertex nb : u.adjacentVertices())
            {
                size_t nbIdx = vInd[nb];
                if (vDist[nbIdx] < 0)
                {
                    vDist[nbIdx] = d + 1;
                    q.push(nb);
                }
            }
        }
    }

    // Collect surviving faces and compact surviving vertices
    std::vector<int> oldToNewV(nV, -1);
    std::vector<Vector3> newVerts;
    std::vector<std::vector<size_t>> newFaces;
    for (Face f : srcMesh.faces())
    {
        if (removeFace[fInd[f]]) continue;
        std::vector<size_t> tri;
        for (Vertex v : f.adjacentVertices())
        {
            size_t oi = vInd[v];
            if (oldToNewV[oi] < 0)
            {
                oldToNewV[oi] = static_cast<int>(newVerts.size());
                newVerts.push_back(srcGeom.vertexPositions[v]);
            }
            tri.push_back(static_cast<size_t>(oldToNewV[oi]));
        }
        newFaces.push_back(std::move(tri));
    }

    return makeManifoldSurfaceMeshAndGeometry(newFaces, newVerts);
}

static bool runPhase2A()
{
    std::cout << "\n============================================================" << std::endl;
    std::cout << "PHASE 2A: Real g=22 Bones, VTK I/O, Spectral Init, Hole Capping" << std::endl;
    std::cout << "============================================================" << std::endl;

    bool allPass = true;

    const char* external = std::getenv("IMS_BONES_DIR");
    if (!external || !*external)
    {
        std::cerr << "This stage needs the optional fitted-mesh fixtures. Set IMS_BONES_DIR." << std::endl;
        return false;
    }
    const std::string bonesDir = external;
    const std::string bonePathA = bonesDir + "/BONE model (fitted).vtk";
    const std::string bonePathB = bonesDir + "/BONE model (fitted) 2.vtk";

    // --- [P2.1] Full V=11,086, g=22 bones/ VTK I/O & Erickson-Whittlesey Cohomology ---
    std::unique_ptr<ManifoldSurfaceMesh> fullBoneMeshA, fullBoneMeshB;
    std::unique_ptr<VertexPositionGeometry> fullBoneGeomA, fullBoneGeomB;
    {
        auto t0 = std::chrono::high_resolution_clock::now();
        std::tie(fullBoneMeshA, fullBoneGeomA) = readVTKManifoldSurfaceMesh(bonePathA);
        std::tie(fullBoneMeshB, fullBoneGeomB) = readVTKManifoldSurfaceMesh(bonePathB);
        auto tLoad = std::chrono::high_resolution_clock::now();

        const bool topoOK = (fullBoneMeshA->nVertices() == 11086) && (fullBoneMeshA->nFaces() == 22256) &&
                            (fullBoneMeshA->nEdges() == 33384) && (fullBoneMeshA->genus() == 22) &&
                            (fullBoneMeshA->nBoundaryLoops() == 0) && (fullBoneMeshA->nConnectedComponents() == 1) &&
                            (fullBoneMeshB->nVertices() == 11086) && (fullBoneMeshB->nFaces() == 22256) &&
                            (fullBoneMeshB->genus() == 22) && (fullBoneMeshB->nBoundaryLoops() == 0);

        // VTK binary float32 bit-exact round-trip + ASCII round-trip
        const std::string tmpDir = "/tmp/ims_phase2a_vtk_test";
        std::filesystem::create_directories(tmpDir);
        const std::string tmpBin = tmpDir + "/bone_rt_bin.vtk";
        const std::string tmpAsc = tmpDir + "/bone_rt_asc.vtk";
        writeVTKSurfaceMesh(*fullBoneMeshA, *fullBoneGeomA, tmpBin, true, false);
        writeVTKSurfaceMesh(*fullBoneMeshA, *fullBoneGeomA, tmpAsc, false, true);

        auto [rtBinMesh, rtBinGeom] = readVTKManifoldSurfaceMesh(tmpBin);
        auto [rtAscMesh, rtAscGeom] = readVTKManifoldSurfaceMesh(tmpAsc);

        bool binBitExact = (rtBinMesh->nVertices() == fullBoneMeshA->nVertices()) &&
                           (rtBinMesh->nFaces() == fullBoneMeshA->nFaces());
        if (binBitExact)
        {
            for (size_t i = 0; i < fullBoneMeshA->nVertices(); ++i)
            {
                Vector3 p0 = fullBoneGeomA->vertexPositions[fullBoneMeshA->vertex(i)];
                Vector3 p1 = rtBinGeom->vertexPositions[rtBinMesh->vertex(i)];
                if (static_cast<float>(p0.x) != static_cast<float>(p1.x) ||
                    static_cast<float>(p0.y) != static_cast<float>(p1.y) ||
                    static_cast<float>(p0.z) != static_cast<float>(p1.z))
                {
                    binBitExact = false;
                    break;
                }
            }
            auto fA = fullBoneMeshA->getFaceVertexList();
            auto fB = rtBinMesh->getFaceVertexList();
            if (fA != fB) binBitExact = false;
        }
        double maxAscErr = 0.0;
        bool ascOK = (rtAscMesh->nVertices() == fullBoneMeshA->nVertices()) &&
                     (rtAscMesh->nFaces() == fullBoneMeshA->nFaces());
        if (ascOK)
        {
            for (size_t i = 0; i < fullBoneMeshA->nVertices(); ++i)
            {
                Vector3 p0 = fullBoneGeomA->vertexPositions[fullBoneMeshA->vertex(i)];
                Vector3 p1 = rtAscGeom->vertexPositions[rtAscMesh->vertex(i)];
                maxAscErr = std::max(maxAscErr, (p0 - p1).norm());
            }
            ascOK = (maxAscErr < 1e-12);
        }

        // Erickson-Whittlesey CohomologyBasis on full V=11,086, g=22 bones
        auto tCoh0 = std::chrono::high_resolution_clock::now();
        CohomologyBasis cohA, cohB;
        cohA.build(*fullBoneMeshA, *fullBoneGeomA);
        cohB.build(*fullBoneMeshB, *fullBoneGeomB);
        auto tCoh1 = std::chrono::high_resolution_clock::now();

        fullBoneGeomA->requireDECOperators();
        fullBoneGeomB->requireDECOperators();
        const int twoG = 44;
        const double d1nA = (fullBoneGeomA->d1 * cohA.integerCocycles.cast<double>()).lpNorm<Eigen::Infinity>();
        const double d1etaA = (fullBoneGeomA->d1 * cohA.harmonicForms).lpNorm<Eigen::Infinity>();
        const double coclosedA = (fullBoneGeomA->d0.transpose() * cohA.star1Weights.asDiagonal() * cohA.harmonicForms).lpNorm<Eigen::Infinity>();
        const double perErrA = (cohA.harmonicForms.transpose() * cohA.loopChains.cast<double>() -
                                Eigen::MatrixXd::Identity(twoG, twoG)).lpNorm<Eigen::Infinity>();
        const bool cupInvA = (cohA.cupMatrix.cast<int64_t>() * (-cohA.J.cast<int64_t>()) ==
                              Eigen::Matrix<int64_t, Eigen::Dynamic, Eigen::Dynamic>::Identity(twoG, twoG));
        const bool cupInvB = (cohB.cupMatrix.cast<int64_t>() * (-cohB.J.cast<int64_t>()) ==
                              Eigen::Matrix<int64_t, Eigen::Dynamic, Eigen::Dynamic>::Identity(twoG, twoG));
        const bool skewOK = (cohA.J == -cohA.J.transpose()) && (cohB.J == -cohB.J.transpose());

        double minLoopA = *std::min_element(cohA.loopLengths.begin(), cohA.loopLengths.end());
        double maxLoopA = *std::max_element(cohA.loopLengths.begin(), cohA.loopLengths.end());
        size_t minEdgesA = cohA.loops[0].size(), maxEdgesA = cohA.loops[0].size();
        for (const auto& lp : cohA.loops)
        {
            minEdgesA = std::min(minEdgesA, lp.size());
            maxEdgesA = std::max(maxEdgesA, lp.size());
        }

        const bool ok21 = topoOK && binBitExact && ascOK &&
                          (d1nA < 1e-12) && (d1etaA < 1e-12) && (coclosedA < 1e-10) &&
                          (perErrA < 1e-10) && cupInvA && cupInvB && skewOK;
        allPass = allPass && ok21;

        std::cout << "[P2.1] Full V=11,086 g=22 Bones VTK I/O & EW Cohomology: " << (ok21 ? "PASS" : "FAIL")
                  << " | load=" << std::fixed << std::setprecision(0)
                  << std::chrono::duration<double, std::milli>(tLoad - t0).count() << "ms"
                  << ", coh(A+B)=" << std::chrono::duration<double, std::milli>(tCoh1 - tCoh0).count() << "ms"
                  << " | binBitExact=" << (binBitExact ? "YES" : "NO")
                  << ", ascErr=" << std::scientific << std::setprecision(2) << maxAscErr
                  << " | d1*n=" << d1nA << ", d1*eta=" << d1etaA
                  << ", |<eta,c>-I|=" << perErrA
                  << ", cup*(-J)==I(44x44)=" << ((cupInvA && cupInvB) ? "YES" : "NO")
                  << " | EW loops=" << std::fixed << std::setprecision(2) << minLoopA << ".." << maxLoopA
                  << "mm (" << minEdgesA << ".." << maxEdgesA << " edges)" << std::endl;
    }

    // --- [P2.2] Pose-Invariant Spectral Init + Consensus Phi on Unaligned g=1 & g=2 ---
    {
        // P2.2a: Unaligned/scaled/rotated/bent non-isomorphic g=1 tori (V=252 vs V=260, 2 landmarks)
        Vector2 shiftB{0.31, 0.27};
        auto tA = makeTorus(18, 14, 2.0, 1.0);
        auto deformTorus = [](double u, double v, const Vector3& p) {
            double s = 1.0 + 0.08 * std::cos(u) - 0.06 * std::sin(v);
            Vector3 q{p.x * s * 1.06, p.y * s * 0.94, p.z * (1.0 + 0.08 * std::sin(2.0 * u)) + 0.12 * std::sin(u)};
            // Large > 90 deg rotation + 1.3x scale + large translation
            return 1.30 * rotateXYZ(q, 1.85, -1.25, 2.10) + Vector3{4.5, -3.2, 2.8};
        };
        auto tB = makeTransposedTorus(20, 13, 2.0, 1.0, deformTorus, 2.0 * M_PI * shiftB.x, 2.0 * M_PI * shiftB.y);
        // Undo normalizeUnitArea on tB to preserve the 1.3x scale difference + large translation!
        for (Vertex v : tB.mesh->vertices())
        {
            tB.geom->vertexPositions[v] = 1.30 * tB.geom->vertexPositions[v] + Vector3{4.5, -3.2, 2.8};
        }
        tB.geom->refreshQuantities();

        auto wrap01 = [](double x) { x = std::fmod(x, 1.0); return x < 0.0 ? x + 1.0 : x; };
        Vertex lmA0 = findClosestVertexUV(*tA.mesh, tA.uv, {0.0, 0.0});
        Vertex lmB0 = findClosestVertexUV(*tB.mesh, tB.uv, {wrap01(-shiftB.x), wrap01(-shiftB.y)});
        Vertex lmA1 = findClosestVertexUV(*tA.mesh, tA.uv, {0.35, 0.50});
        Vertex lmB1 = findClosestVertexUV(*tB.mesh, tB.uv, {wrap01(0.35 - shiftB.x), wrap01(0.50 - shiftB.y)});
        Vertex lmA2 = findClosestVertexUV(*tA.mesh, tA.uv, {0.72, 0.25});
        Vertex lmB2 = findClosestVertexUV(*tB.mesh, tB.uv, {wrap01(0.72 - shiftB.x), wrap01(0.25 - shiftB.y)});

        auto t0 = std::chrono::high_resolution_clock::now();
        IntegerCoordinatesIntrinsicTriangulation intrA(*tA.mesh, *tA.geom, 1e-3);
        IntegerCoordinatesIntrinsicTriangulation intrB(*tB.mesh, *tB.geom, 1e-3);
        intrA.requireFaceAreas(); intrB.requireFaceAreas();
        intrA.inputEdgeLengths *= std::sqrt(1.0 / intrA.faceAreas.raw().sum());
        intrB.inputEdgeLengths *= std::sqrt(1.0 / intrB.faceAreas.raw().sum());
        intrA.flipToDelaunay(); intrB.flipToDelaunay();
        intrA.refreshQuantities(); intrB.refreshQuantities();

        MinimalMatchingSolver solver(*intrA.intrinsicMesh, *intrB.intrinsicMesh, intrA, intrB, *tA.geom, *tB.geom);
        solver.options.verbose = false;
        solver.options.maxIterations = 400;
        solver.options.doubleWellCoeff = 15.0;
        solver.setLandmarks({
            {{SurfacePoint(intrA.intrinsicMesh->vertex(lmA0.getIndex()))},
             {SurfacePoint(intrB.intrinsicMesh->vertex(lmB0.getIndex()))}, 1.0},
            {{SurfacePoint(intrA.intrinsicMesh->vertex(lmA1.getIndex()))},
             {SurfacePoint(intrB.intrinsicMesh->vertex(lmB1.getIndex()))}, 1.0},
            {{SurfacePoint(intrA.intrinsicMesh->vertex(lmA2.getIndex()))},
             {SurfacePoint(intrB.intrinsicMesh->vertex(lmB2.getIndex()))}, 1.0}
        });

        PhiInferenceResult phiRes;
        SpectralInitOptions sOpts;
        sOpts.numEigenfunctions = 50;
        auto specRes = solver.spectralInitialization(sOpts, true, &phiRes);
        for (double e : solver.recommendedEpsilonSchedule()) solver.optimize(e);
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        ExtractionStats st;
        auto [iPosA, iPosB] = solver.extractCorrespondence(&st);
        VertexData<SurfacePoint> extPosA(*tA.mesh), extPosB(*tB.mesh);
        for (Vertex vA : tA.mesh->vertices())
        {
            SurfacePoint p = iPosA[intrA.intrinsicMesh->vertex(vA.getIndex())];
            if (p != SurfacePoint()) extPosA[vA] = intrB.equivalentPointOnInput(p);
        }
        for (Vertex vB : tB.mesh->vertices())
        {
            SurfacePoint p = iPosB[intrB.intrinsicMesh->vertex(vB.getIndex())];
            if (p != SurfacePoint()) extPosB[vB] = intrA.equivalentPointOnInput(p);
        }
        // Evaluate scale-normalized symmetric Dirichlet (rescale tB to unit area for fair SD comparison)
        VertexPositionGeometry unitGeomB(*tB.mesh, tB.geom->vertexPositions);
        normalizeUnitArea(*tB.mesh, unitGeomB);
        size_t invA = 0, invB = 0;
        double sdA = computeSymmetricDirichletAndInversions(*tA.mesh, *tA.geom, *tB.mesh, unitGeomB, extPosA, invA);
        double sdB = computeSymmetricDirichletAndInversions(*tB.mesh, unitGeomB, *tA.mesh, *tA.geom, extPosB, invB);
        double sdAvg = 0.5 * (sdA + sdB);
        VertexData<Vertex> vMap = surfacePointMapToNearestVertexMap(*intrA.intrinsicMesh, iPosA);
        Eigen::MatrixXi induced = CohomologyBasis::inferHomologyMapFromVertexMap(
            *intrA.intrinsicMesh, solver.cohomologyA(), *intrB.intrinsicMesh, intrB, solver.cohomologyB(), vMap);
        bool phiOk = (induced == solver.poincare().homologyMap());

        bool ok22a = phiRes.symplecticAtoB && phiRes.reverseConsistent &&
                     (st.uniquePlusOneA == st.nSlicesA) && (st.uniquePlusOneB == st.nSlicesB) &&
                     (invA == 0) && (invB == 0) && (sdAvg < 2.5) && phiOk;
        allPass = allPass && ok22a;
        std::cout << "[P2.2a] Spectral Init Unaligned+Scaled+Bent g=1 (252 vs 260): " << (ok22a ? "PASS" : "FAIL")
                  << " | symp=" << (phiRes.symplecticAtoB ? "YES" : "NO")
                  << ", revCons=" << (phiRes.reverseConsistent ? "YES" : "NO")
                  << " | slices=" << st.uniquePlusOneA << "/" << st.nSlicesA
                  << "," << st.uniquePlusOneB << "/" << st.nSlicesB
                  << " | symDir=" << std::fixed << std::setprecision(4) << sdAvg
                  << " | invF=" << invA << "," << invB
                  << " | Phi_ok=" << (phiOk ? "YES" : "NO")
                  << " | spec=" << std::setprecision(0) << (specRes.spectralSolveMs + specRes.fmapZoomOutMs)
                  << "ms, total=" << ms << "ms" << std::endl;

        // P2.2b: Unaligned/scaled/rotated/bent g=2 double torus (V=398, 3 landmarks)
        auto deformG2Unaligned = [](const Vector3& p) {
            double wL = 1.0 / (1.0 + std::exp(3.0 * p.x));
            Vector3 q{
                p.x * (1.0 + 0.08 * wL),
                p.y * (1.0 + 0.14 * wL - 0.10 * (1.0 - wL)) + 0.12 * std::sin(0.8 * p.x),
                p.z * (1.0 + 0.12 * wL - 0.12 * (1.0 - wL)) + 0.14 * p.x * p.y * 0.25
            };
            return 1.32 * rotateXYZ(q, -1.70, 2.05, -1.15) + Vector3{-6.0, 4.2, -3.5};
        };
        auto dA = makeDoubleTorus(16, 12);
        auto dB = makeDoubleTorus(16, 12, 1.0, 0.42, 1.68, 2, 4, deformG2Unaligned);
        for (Vertex v : dB.mesh->vertices())
        {
            dB.geom->vertexPositions[v] = 1.32 * dB.geom->vertexPositions[v] + Vector3{-6.0, 4.2, -3.5};
        }
        dB.geom->refreshQuantities();

        auto t2_0 = std::chrono::high_resolution_clock::now();
        IntegerCoordinatesIntrinsicTriangulation intrDA(*dA.mesh, *dA.geom, 1e-3);
        IntegerCoordinatesIntrinsicTriangulation intrDB(*dB.mesh, *dB.geom, 1e-3);
        intrDA.requireFaceAreas(); intrDB.requireFaceAreas();
        intrDA.inputEdgeLengths *= std::sqrt(1.0 / intrDA.faceAreas.raw().sum());
        intrDB.inputEdgeLengths *= std::sqrt(1.0 / intrDB.faceAreas.raw().sum());
        intrDA.flipToDelaunay(); intrDB.flipToDelaunay();
        intrDA.refreshQuantities(); intrDB.refreshQuantities();

        MinimalMatchingSolver solverG2(*intrDA.intrinsicMesh, *intrDB.intrinsicMesh, intrDA, intrDB, *dA.geom, *dB.geom);
        solverG2.options.verbose = false;
        solverG2.options.maxIterations = 400;
        solverG2.options.doubleWellCoeff = 15.0;
        const size_t lmIdx[3] = {10, dA.mesh->nVertices() / 2 + 10, dA.mesh->nVertices() / 4};
        solverG2.setLandmarks({
            {{SurfacePoint(intrDA.intrinsicMesh->vertex(lmIdx[0]))}, {SurfacePoint(intrDB.intrinsicMesh->vertex(lmIdx[0]))}, 1.0},
            {{SurfacePoint(intrDA.intrinsicMesh->vertex(lmIdx[1]))}, {SurfacePoint(intrDB.intrinsicMesh->vertex(lmIdx[1]))}, 1.0},
            {{SurfacePoint(intrDA.intrinsicMesh->vertex(lmIdx[2]))}, {SurfacePoint(intrDB.intrinsicMesh->vertex(lmIdx[2]))}, 1.0}
        });

        PhiInferenceResult phiResG2;
        auto specResG2 = solverG2.spectralInitialization(sOpts, true, &phiResG2);
        for (double e : solverG2.recommendedEpsilonSchedule()) solverG2.optimize(e);
        auto t2_1 = std::chrono::high_resolution_clock::now();
        double msG2 = std::chrono::duration<double, std::milli>(t2_1 - t2_0).count();

        ExtractionStats stG2;
        auto [iPosDA, iPosDB] = solverG2.extractCorrespondence(&stG2);
        VertexData<SurfacePoint> extPosDA(*dA.mesh), extPosDB(*dB.mesh);
        for (Vertex vA : dA.mesh->vertices())
        {
            SurfacePoint p = iPosDA[intrDA.intrinsicMesh->vertex(vA.getIndex())];
            if (p != SurfacePoint()) extPosDA[vA] = intrDB.equivalentPointOnInput(p);
        }
        for (Vertex vB : dB.mesh->vertices())
        {
            SurfacePoint p = iPosDB[intrDB.intrinsicMesh->vertex(vB.getIndex())];
            if (p != SurfacePoint()) extPosDB[vB] = intrDA.equivalentPointOnInput(p);
        }
        VertexPositionGeometry unitGeomDB(*dB.mesh, dB.geom->vertexPositions);
        normalizeUnitArea(*dB.mesh, unitGeomDB);
        size_t invDA = 0, invDB = 0;
        double sdDA = computeSymmetricDirichletAndInversions(*dA.mesh, *dA.geom, *dB.mesh, unitGeomDB, extPosDA, invDA);
        double sdDB = computeSymmetricDirichletAndInversions(*dB.mesh, unitGeomDB, *dA.mesh, *dA.geom, extPosDB, invDB);
        double sdAvgG2 = 0.5 * (sdDA + sdDB);
        VertexData<Vertex> vMapG2 = surfacePointMapToNearestVertexMap(*intrDA.intrinsicMesh, iPosDA);
        Eigen::MatrixXi inducedG2 = CohomologyBasis::inferHomologyMapFromVertexMap(
            *intrDA.intrinsicMesh, solverG2.cohomologyA(), *intrDB.intrinsicMesh, intrDB, solverG2.cohomologyB(), vMapG2);
        bool phiOkG2 = (inducedG2 == solverG2.poincare().homologyMap());

        // Check against true identity-connectivity Phi
        Eigen::MatrixXi gtPhiG2 = CohomologyBasis::inferHomologyMapFromVertexMap(
            *intrDA.intrinsicMesh, solverG2.cohomologyA(), *intrDB.intrinsicMesh, intrDB, solverG2.cohomologyB(),
            identityVertexMap(*intrDA.intrinsicMesh, *intrDB.intrinsicMesh));
        bool matchesGTPhi = (solverG2.poincare().homologyMap() == gtPhiG2);

        bool ok22b = phiResG2.symplecticAtoB && phiResG2.reverseConsistent && matchesGTPhi &&
                     (stG2.uniquePlusOneA == stG2.nSlicesA) && (stG2.uniquePlusOneB == stG2.nSlicesB) &&
                     (invDA == 0) && (invDB == 0) && (sdAvgG2 < 2.5) && phiOkG2;
        allPass = allPass && ok22b;
        std::cout << "[P2.2b] Spectral Init Unaligned+Scaled+Bent g=2 (V=398): " << (ok22b ? "PASS" : "FAIL")
                  << " | symp=" << (phiResG2.symplecticAtoB ? "YES" : "NO")
                  << ", revCons=" << (phiResG2.reverseConsistent ? "YES" : "NO")
                  << ", gtPhi=" << (matchesGTPhi ? "YES" : "NO")
                  << " | slices=" << stG2.uniquePlusOneA << "/" << stG2.nSlicesA
                  << "," << stG2.uniquePlusOneB << "/" << stG2.nSlicesB
                  << " | symDir=" << std::fixed << std::setprecision(4) << sdAvgG2
                  << " | invF=" << invDA << "," << invDB
                  << " | Phi_ok=" << (phiOkG2 ? "YES" : "NO")
                  << " | spec=" << std::setprecision(0) << (specResG2.spectralSolveMs + specResG2.fmapZoomOutMs)
                  << "ms, total=" << msG2 << "ms" << std::endl;

        // P2.2c: Quick Procrustes+ICP mode check on the same unaligned g=2 double tori
        MinimalMatchingSolver solverProc(*intrDA.intrinsicMesh, *intrDB.intrinsicMesh, intrDA, intrDB, *dA.geom, *dB.geom);
        solverProc.options.verbose = false;
        solverProc.setLandmarks({
            {{SurfacePoint(intrDA.intrinsicMesh->vertex(lmIdx[0]))}, {SurfacePoint(intrDB.intrinsicMesh->vertex(lmIdx[0]))}, 1.0},
            {{SurfacePoint(intrDA.intrinsicMesh->vertex(lmIdx[1]))}, {SurfacePoint(intrDB.intrinsicMesh->vertex(lmIdx[1]))}, 1.0},
            {{SurfacePoint(intrDA.intrinsicMesh->vertex(lmIdx[2]))}, {SurfacePoint(intrDB.intrinsicMesh->vertex(lmIdx[2]))}, 1.0}
        });
        PhiInferenceResult phiResProc;
        auto procRes = solverProc.procrustesInitialization(dA.geom->vertexPositions, dB.geom->vertexPositions, true, &phiResProc);
        bool ok22c = phiResProc.symplecticAtoB && phiResProc.reverseConsistent &&
                     (solverProc.poincare().homologyMap() == gtPhiG2);
        allPass = allPass && ok22c;
        std::cout << "[P2.2c] Procrustes+ICP Mode Unaligned+Scaled g=2: " << (ok22c ? "PASS" : "FAIL")
                  << " | estScale=" << std::fixed << std::setprecision(3) << procRes.scale
                  << ", symp=" << (phiResProc.symplecticAtoB ? "YES" : "NO")
                  << ", revCons=" << (phiResProc.reverseConsistent ? "YES" : "NO")
                  << ", gtPhi=" << ((solverProc.poincare().homologyMap() == gtPhiG2) ? "YES" : "NO") << std::endl;
    }

    // --- [P2.3] Real bones/ Ground-Truth End-to-End Benchmark (g=22, Unaligned, Independently Remeshed) ---
    DecimateResult decBoneA, decBoneB;
    {
        auto tDec0 = std::chrono::high_resolution_clock::now();
        DecimateOptions decOptsA;
        decOptsA.targetVertices = 1600;
        decOptsA.protectShortHomologyLoops = true;
        decOptsA.minLoopVertices = 6;
        decBoneA = decimateTopologyPreserving(*fullBoneMeshA, *fullBoneGeomA, decOptsA);

        DecimateOptions decOptsB;
        decOptsB.targetVertices = 1750;
        decOptsB.protectShortHomologyLoops = true;
        decOptsB.minLoopVertices = 6;
        decBoneB = decimateTopologyPreserving(*fullBoneMeshB, *fullBoneGeomB, decOptsB);
        auto tDec1 = std::chrono::high_resolution_clock::now();

        const bool decTopoOK = (decBoneA.finalGenus == 22) && (decBoneB.finalGenus == 22) &&
                               (decBoneA.finalBoundaryLoops == 0) && (decBoneB.finalBoundaryLoops == 0) &&
                               (decBoneA.mesh->nVertices() != decBoneB.mesh->nVertices());

        // Check decimated bone quality & shortest foramen loop edge counts
        CohomologyBasis decCohA, decCohB;
        decCohA.build(*decBoneA.mesh, *decBoneA.geom);
        decCohB.build(*decBoneB.mesh, *decBoneB.geom);
        size_t minForamenA = decCohA.loops[0].size(), minForamenB = decCohB.loops[0].size();
        for (const auto& lp : decCohA.loops) minForamenA = std::min(minForamenA, lp.size());
        for (const auto& lp : decCohB.loops) minForamenB = std::min(minForamenB, lp.size());

        // Compute raw bone bounding box size (mm) & decimated mean edge lengths (mm)
        Vector3 bmin{1e30, 1e30, 1e30}, bmax{-1e30, -1e30, -1e30};
        for (Vertex v : fullBoneMeshB->vertices())
        {
            Vector3 p = fullBoneGeomB->vertexPositions[v];
            bmin.x = std::min(bmin.x, p.x); bmin.y = std::min(bmin.y, p.y); bmin.z = std::min(bmin.z, p.z);
            bmax.x = std::max(bmax.x, p.x); bmax.y = std::max(bmax.y, p.y); bmax.z = std::max(bmax.z, p.z);
        }
        const double boneDiagMM = (bmax - bmin).norm();
        const Vector3 boneExtMM = bmax - bmin;
        decBoneA.geom->requireMeshLengthScale();
        decBoneB.geom->requireMeshLengthScale();
        const double hA_mm = decBoneA.geom->meshLengthScale;
        const double hB_mm = decBoneB.geom->meshLengthScale;

        std::cout << "  [P2.3 Decimation] A: V=" << decBoneA.mesh->nVertices() << ", F=" << decBoneA.mesh->nFaces()
                  << ", g=" << decBoneA.finalGenus << ", h=" << std::fixed << std::setprecision(2) << hA_mm
                  << "mm, minForamen=" << minForamenA << " edges, surfDrift=" << decBoneA.maxSurfaceDrift << "mm"
                  << " | B: V=" << decBoneB.mesh->nVertices() << ", F=" << decBoneB.mesh->nFaces()
                  << ", g=" << decBoneB.finalGenus << ", h=" << hB_mm
                  << "mm, minForamen=" << minForamenB << " edges, surfDrift=" << decBoneB.maxSurfaceDrift << "mm"
                  << " | tDec=" << std::setprecision(0)
                  << std::chrono::duration<double, std::milli>(tDec1 - tDec0).count() << "ms" << std::endl;

        // Exact millimeter ground-truth positions of every decBoneA vertex on native fullBoneB
        VertexData<Vector3> gtPosOnNativeB(*decBoneA.mesh);
        for (size_t i = 0; i < decBoneA.mesh->nVertices(); ++i)
        {
            Face origF = fullBoneMeshB->face(decBoneA.origFaceOfDecimatedVertex[i]);
            Halfedge h0 = origF.halfedge();
            Vector3 p0 = fullBoneGeomB->vertexPositions[h0.tailVertex()];
            Vector3 p1 = fullBoneGeomB->vertexPositions[h0.next().tailVertex()];
            Vector3 p2 = fullBoneGeomB->vertexPositions[h0.next().next().tailVertex()];
            Vector3 bc = decBoneA.origBaryOfDecimatedVertex[i];
            gtPosOnNativeB[decBoneA.mesh->vertex(i)] = bc.x * p0 + bc.y * p1 + bc.z * p2;
        }

        // Apply arbitrary large rigid + scale transform to decBoneB (destroying extrinsic alignment!)
        // 75-degree compound rotation + (120, -85, 65) mm translation + 1.15x scale
        VertexData<Vector3> nativePosB = decBoneB.geom->vertexPositions;
        VertexPositionGeometry decBoneB_transGeom(*decBoneB.mesh, decBoneB.geom->vertexPositions);
        for (Vertex v : decBoneB.mesh->vertices())
        {
            Vector3 p = nativePosB[v];
            decBoneB_transGeom.vertexPositions[v] =
                1.15 * rotateXYZ(p, 0.85, -0.72, 0.68) + Vector3{120.0, -85.0, 65.0};
        }
        decBoneB_transGeom.refreshQuantities();

        // Pick 6 well-spaced anatomical landmarks via deterministic farthest-point sampling on fullBoneA
        // (breaks bilateral left/right symmetry across iliac crests, ischia, pubis, sacrum)
        std::vector<size_t> lmOrigVerts;
        {
            const size_t nOrig = fullBoneMeshA->nVertices();
            // Start from vertex with max x+y+z (deterministic asymmetric anatomical corner)
            size_t firstV = 0;
            double bestProj = -1e30;
            for (size_t i = 0; i < nOrig; ++i)
            {
                Vector3 p = fullBoneGeomA->vertexPositions[fullBoneMeshA->vertex(i)];
                double proj = p.x + 0.7 * p.y + 0.5 * p.z;
                if (proj > bestProj) { bestProj = proj; firstV = i; }
            }
            lmOrigVerts.push_back(firstV);
            std::vector<double> minD2(nOrig, std::numeric_limits<double>::infinity());
            for (int k = 1; k < 6; ++k)
            {
                Vector3 lastP = fullBoneGeomA->vertexPositions[fullBoneMeshA->vertex(lmOrigVerts.back())];
                size_t farV = 0;
                double farD2 = -1.0;
                for (size_t i = 0; i < nOrig; ++i)
                {
                    double d2 = (fullBoneGeomA->vertexPositions[fullBoneMeshA->vertex(i)] - lastP).norm2();
                    if (d2 < minD2[i]) minD2[i] = d2;
                    if (minD2[i] > farD2) { farD2 = minD2[i]; farV = i; }
                }
                lmOrigVerts.push_back(farV);
            }
        }

        // Map the 6 anatomical landmarks to closest vertices on decBoneA and decBoneB
        auto findNearestVert = [](ManifoldSurfaceMesh& m, const VertexData<Vector3>& pos, const Vector3& q) -> size_t {
            size_t bestIdx = 0;
            double bestD2 = std::numeric_limits<double>::infinity();
            for (Vertex v : m.vertices())
            {
                double d2 = (pos[v] - q).norm2();
                if (d2 < bestD2) { bestD2 = d2; bestIdx = v.getIndex(); }
            }
            return bestIdx;
        };

        auto tPipe0 = std::chrono::high_resolution_clock::now();
        IntegerCoordinatesIntrinsicTriangulation intrBoneA(*decBoneA.mesh, *decBoneA.geom, 1e-3);
        IntegerCoordinatesIntrinsicTriangulation intrBoneB(*decBoneB.mesh, decBoneB_transGeom, 1e-3);
        intrBoneA.requireFaceAreas(); intrBoneB.requireFaceAreas();
        intrBoneA.inputEdgeLengths *= std::sqrt(1.0 / intrBoneA.faceAreas.raw().sum());
        intrBoneB.inputEdgeLengths *= std::sqrt(1.0 / intrBoneB.faceAreas.raw().sum());
        intrBoneA.flipToDelaunay(); intrBoneB.flipToDelaunay();
        intrBoneA.refreshQuantities(); intrBoneB.refreshQuantities();

        MinimalMatchingSolver boneSolver(*intrBoneA.intrinsicMesh, *intrBoneB.intrinsicMesh,
                                         intrBoneA, intrBoneB, *decBoneA.geom, decBoneB_transGeom);
        boneSolver.options.verbose = false;
        boneSolver.options.maxIterations = 350;
        boneSolver.options.doubleWellCoeff = 20.0;
        boneSolver.options.poincareBaseCurvature = BaseCurvatureMode::ARAKELOV;

        std::vector<Landmark> boneLms;
        for (size_t ov : lmOrigVerts)
        {
            const Vector3 pOrigA = fullBoneGeomA->vertexPositions[fullBoneMeshA->vertex(ov)];
            const Vector3 pOrigB = fullBoneGeomB->vertexPositions[fullBoneMeshB->vertex(ov)];
            const size_t idxA = findNearestVert(*decBoneA.mesh, decBoneA.geom->vertexPositions, pOrigA);
            const size_t idxB = findNearestVert(*decBoneB.mesh, nativePosB, pOrigB);
            boneLms.push_back({
                {SurfacePoint(intrBoneA.intrinsicMesh->vertex(idxA))},
                {SurfacePoint(intrBoneB.intrinsicMesh->vertex(idxB))},
                1.0
            });
        }
        boneSolver.setLandmarks(boneLms);

        // 1T vs NT numerical equivalence test on g=22 PoincareBundleConnection (using consensus Phi!)
        auto tInit0 = std::chrono::high_resolution_clock::now();
        PhiInferenceResult bonePhiRes;
        SpectralInitOptions boneSpecOpts;
        boneSpecOpts.numEigenfunctions = 60;
        boneSpecOpts.initialMapDim = 20;
        boneSpecOpts.zoomOutStep = 4;
        boneSpecOpts.landmarkWeight = 8.0;
        auto boneSpecRes = boneSolver.spectralInitialization(boneSpecOpts, true, &bonePhiRes);
        auto tInit1 = std::chrono::high_resolution_clock::now();

        // Verify consensus Phi against ground-truth 44x44 homology map from the original 11k correspondence
        bool gtPhiExact = false;
        {
            VertexData<Vertex> gtVMapAtoB(*intrBoneA.intrinsicMesh);
            for (Vertex vA : decBoneA.mesh->vertices())
            {
                const size_t idxB = findNearestVert(*decBoneB.mesh, nativePosB, gtPosOnNativeB[vA]);
                gtVMapAtoB[intrBoneA.intrinsicMesh->vertex(vA.getIndex())] = intrBoneB.intrinsicMesh->vertex(idxB);
            }
            VertexData<Vertex> gtVMapBtoA(*intrBoneB.intrinsicMesh);
            for (size_t iB = 0; iB < decBoneB.mesh->nVertices(); ++iB)
            {
                Face origF = fullBoneMeshA->face(decBoneB.origFaceOfDecimatedVertex[iB]);
                Halfedge h0 = origF.halfedge();
                Vector3 bc = decBoneB.origBaryOfDecimatedVertex[iB];
                Vector3 gtOnA = bc.x * fullBoneGeomA->vertexPositions[h0.tailVertex()] +
                                bc.y * fullBoneGeomA->vertexPositions[h0.next().tailVertex()] +
                                bc.z * fullBoneGeomA->vertexPositions[h0.next().next().tailVertex()];
                const size_t idxA = findNearestVert(*decBoneA.mesh, decBoneA.geom->vertexPositions, gtOnA);
                gtVMapBtoA[intrBoneB.intrinsicMesh->vertex(iB)] = intrBoneA.intrinsicMesh->vertex(idxA);
            }
            auto gtPhiRes = CohomologyBasis::inferHomologyMapConsensus(
                *intrBoneA.intrinsicMesh, intrBoneA, boneSolver.cohomologyA(),
                *intrBoneB.intrinsicMesh, intrBoneB, boneSolver.cohomologyB(),
                gtVMapAtoB, gtVMapBtoA);
            gtPhiExact = gtPhiRes.symplecticAtoB && (bonePhiRes.PhiAtoB == gtPhiRes.PhiAtoB);
        }

        // Quick 1T vs NT equivalence check on the g=22 (44-mode) GEMM PoincareBundleConnection
        double g22ThreadRelErr = 0.0;
        {
            const Eigen::Index nA = static_cast<Eigen::Index>(intrBoneA.intrinsicMesh->nVertices());
            const Eigen::Index nB = static_cast<Eigen::Index>(intrBoneB.intrinsicMesh->nVertices());
            DenseMatrix<std::complex<double>> Ztest = boneSolver.currentSection.reshaped(nA, nB);
            DenseMatrix<std::complex<double>> gZ1, gZN;
            Vector<double> gCA1, gCB1, gCAN, gCBN;
            double E1 = boneSolver.poincare().dirichletEnergyAndGradient(
                Ztest, boneSolver.getFlatHolonomyA(), boneSolver.getFlatHolonomyB(), gZ1, gCA1, gCB1, 1);
            double EN = boneSolver.poincare().dirichletEnergyAndGradient(
                Ztest, boneSolver.getFlatHolonomyA(), boneSolver.getFlatHolonomyB(), gZN, gCAN, gCBN, 0);
            g22ThreadRelErr = std::max({
                std::abs(E1 - EN) / std::max(1.0, std::abs(E1)),
                (gZ1 - gZN).norm() / std::max(1e-12, gZ1.norm()),
                (gCA1 - gCAN).norm() / std::max(1e-12, gCA1.norm()),
                (gCB1 - gCBN).norm() / std::max(1e-12, gCB1.norm())
            });
        }

        // Compute spectral-only pre-GL GT error for comparison
        std::vector<double> specGtErrsMM;
        specGtErrsMM.reserve(decBoneA.mesh->nVertices());
        for (Vertex vA : decBoneA.mesh->vertices())
        {
            Vertex vIntrA = intrBoneA.intrinsicMesh->vertex(vA.getIndex());
            Vertex vIntrB = boneSpecRes.vertexMapAtoB[vIntrA];
            Vector3 pMappedNativeB = nativePosB[decBoneB.mesh->vertex(vIntrB.getIndex())];
            specGtErrsMM.push_back((pMappedNativeB - gtPosOnNativeB[vA]).norm());
        }
        std::sort(specGtErrsMM.begin(), specGtErrsMM.end());
        const double specGtMeanMM = std::accumulate(specGtErrsMM.begin(), specGtErrsMM.end(), 0.0) /
                                    static_cast<double>(specGtErrsMM.size());
        const double specGtMedMM = specGtErrsMM[specGtErrsMM.size() / 2];

        // Run Ginzburg-Landau solve with resolution-aware epsilon schedule
        const auto epsSched = boneSolver.recommendedEpsilonSchedule();
        auto tSolve0 = std::chrono::high_resolution_clock::now();
        for (double e : epsSched)
        {
            boneSolver.optimize(e);
        }
        auto tSolve1 = std::chrono::high_resolution_clock::now();

        auto tExt0 = std::chrono::high_resolution_clock::now();
        ExtractionStats boneStats;
        auto [iPosBA, iPosBB] = boneSolver.extractCorrespondence(&boneStats);
        auto tExt1 = std::chrono::high_resolution_clock::now();
        auto tPipe1 = std::chrono::high_resolution_clock::now();

        VertexData<SurfacePoint> extPosBA(*decBoneA.mesh), extPosBB(*decBoneB.mesh);
        for (Vertex vA : decBoneA.mesh->vertices())
        {
            SurfacePoint p = iPosBA[intrBoneA.intrinsicMesh->vertex(vA.getIndex())];
            if (p != SurfacePoint()) extPosBA[vA] = intrBoneB.equivalentPointOnInput(p);
        }
        for (Vertex vB : decBoneB.mesh->vertices())
        {
            SurfacePoint p = iPosBB[intrBoneB.intrinsicMesh->vertex(vB.getIndex())];
            if (p != SurfacePoint()) extPosBB[vB] = intrBoneA.equivalentPointOnInput(p);
        }

        // Exact millimeter ground-truth error in native Bone 2 space
        std::vector<double> gtErrsMM;
        gtErrsMM.reserve(decBoneA.mesh->nVertices());
        for (Vertex vA : decBoneA.mesh->vertices())
        {
            if (extPosBA[vA] == SurfacePoint()) continue;
            Vector3 pMappedNativeB = extPosBA[vA].interpolate(nativePosB);
            gtErrsMM.push_back((pMappedNativeB - gtPosOnNativeB[vA]).norm());
        }
        std::sort(gtErrsMM.begin(), gtErrsMM.end());
        const double gtMeanMM = gtErrsMM.empty() ? 1e9 :
            (std::accumulate(gtErrsMM.begin(), gtErrsMM.end(), 0.0) / static_cast<double>(gtErrsMM.size()));
        const double gtMedMM = gtErrsMM.empty() ? 1e9 : gtErrsMM[gtErrsMM.size() / 2];
        const double gtP95MM = gtErrsMM.empty() ? 1e9 : gtErrsMM[(gtErrsMM.size() * 95) / 100];
        const double gtMaxMM = gtErrsMM.empty() ? 1e9 : gtErrsMM.back();

        // Scale-normalized distortion & inversions (using native unit-area geometries)
        VertexPositionGeometry unitBoneA(*decBoneA.mesh, decBoneA.geom->vertexPositions);
        VertexPositionGeometry unitBoneB(*decBoneB.mesh, nativePosB);
        normalizeUnitArea(*decBoneA.mesh, unitBoneA);
        normalizeUnitArea(*decBoneB.mesh, unitBoneB);
        size_t invBA = 0, invBB = 0;
        double sdBA = computeSymmetricDirichletAndInversions(*decBoneA.mesh, unitBoneA, *decBoneB.mesh, unitBoneB, extPosBA, invBA);
        double sdBB = computeSymmetricDirichletAndInversions(*decBoneB.mesh, unitBoneB, *decBoneA.mesh, unitBoneA, extPosBB, invBB);
        double sdBoneAvg = 0.5 * (sdBA + sdBB);

        bool bonePhiOk = false;
        if (boneStats.missingA == 0)
        {
            VertexData<Vertex> vMapBone = surfacePointMapToNearestVertexMap(*intrBoneA.intrinsicMesh, iPosBA);
            Eigen::MatrixXi inducedBone = CohomologyBasis::inferHomologyMapFromVertexMap(
                *intrBoneA.intrinsicMesh, boneSolver.cohomologyA(),
                *intrBoneB.intrinsicMesh, intrBoneB, boneSolver.cohomologyB(), vMapBone);
            bonePhiOk = (inducedBone == boneSolver.poincare().homologyMap());
        }

        const auto& cGuardA = boneSolver.poincare().curvatureGuardStatsA();
        const auto& cGuardB = boneSolver.poincare().curvatureGuardStatsB();
        const double peakRssMB = getPeakRssMB();

        const double initMs = std::chrono::duration<double, std::milli>(tInit1 - tInit0).count();
        const double solveMs = std::chrono::duration<double, std::milli>(tSolve1 - tSolve0).count();
        const double extMs = std::chrono::duration<double, std::milli>(tExt1 - tExt0).count();
        const double pipeMs = std::chrono::duration<double, std::milli>(tPipe1 - tPipe0).count();

        const bool ok23 = decTopoOK && (g22ThreadRelErr < 1e-12) &&
                          bonePhiRes.symplecticAtoB && bonePhiRes.reverseConsistent && gtPhiExact &&
                          (boneStats.missingA == 0) && (boneStats.missingB == 0) &&
                          (boneStats.uniquePlusOneA * 100 >= boneStats.nSlicesA * 99) &&
                          (boneStats.uniquePlusOneB * 100 >= boneStats.nSlicesB * 99) &&
                          (invBA * 100 <= decBoneA.mesh->nFaces()) && (invBB * 100 <= decBoneB.mesh->nFaces()) &&
                          bonePhiOk && (gtMeanMM < 0.5 * hB_mm);
        allPass = allPass && ok23;

        std::cout << "  [P2.3 Consensus Phi (44x44)] symp=" << (bonePhiRes.symplecticAtoB ? "YES" : "NO")
                  << ", revCons=" << (bonePhiRes.reverseConsistent ? "YES" : "NO")
                  << ", gtPhi=" << (gtPhiExact ? "EXACT" : "DIFF")
                  << ", unanimous=" << bonePhiRes.unanimousColsAtoB << "/44"
                  << ", repaired=" << bonePhiRes.repairedColsAtoB
                  << " | 1T-vs-NT relErr=" << std::scientific << std::setprecision(2) << g22ThreadRelErr
                  << " | ARAKELOV guard diff=(" << cGuardA.diffusionSteps << "," << cGuardB.diffusionSteps << ")"
                  << " | BLOPEX=" << boneSolver.lastInitMatvecCalls << " mv"
                  << " | epsSched=(" << std::fixed << std::setprecision(1) << epsSched.front()
                  << ".." << epsSched.back() << ")" << std::endl;
        std::cout << "  [P2.3 Ground-Truth Error (bone size=" << std::setprecision(1)
                  << boneExtMM.x << "x" << boneExtMM.y << "x" << boneExtMM.z << "mm, diag=" << boneDiagMM
                  << "mm, h_B=" << std::setprecision(2) << hB_mm << "mm)]:" << std::endl;
        std::cout << "    Spectral-only pre-GL: mean=" << specGtMeanMM << "mm (" << (specGtMeanMM / hB_mm)
                  << "h), median=" << specGtMedMM << "mm" << std::endl;
        std::cout << "    Full GL Poincare    : mean=" << gtMeanMM << "mm (" << (gtMeanMM / hB_mm)
                  << "h, " << (100.0 * gtMeanMM / boneDiagMM) << "% diag)"
                  << ", median=" << gtMedMM << "mm (" << (gtMedMM / hB_mm) << "h)"
                  << ", p95=" << gtP95MM << "mm (" << (gtP95MM / hB_mm) << "h)"
                  << ", max=" << gtMaxMM << "mm (" << (gtMaxMM / hB_mm) << "h)" << std::endl;
        std::cout << "[P2.3] Real g=22 Bones Unaligned+Remeshed (V=" << decBoneA.mesh->nVertices()
                  << " vs " << decBoneB.mesh->nVertices() << "): " << (ok23 ? "PASS" : "FAIL")
                  << " | slicesA=" << boneStats.uniquePlusOneA << "/" << boneStats.nSlicesA
                  << " (miss=" << boneStats.missingA << ",extra=" << boneStats.extraVortexSlicesA << ")"
                  << " slicesB=" << boneStats.uniquePlusOneB << "/" << boneStats.nSlicesB
                  << " (miss=" << boneStats.missingB << ",extra=" << boneStats.extraVortexSlicesB << ")"
                  << " | symDir=" << std::setprecision(4) << sdBoneAvg
                  << " | invF=" << invBA << "/" << decBoneA.mesh->nFaces()
                  << "," << invBB << "/" << decBoneB.mesh->nFaces()
                  << " | Phi_ok=" << (bonePhiOk ? "YES" : "NO")
                  << " | t=(spec=" << std::setprecision(0) << (boneSpecRes.spectralSolveMs + boneSpecRes.fmapZoomOutMs)
                  << "ms, init=" << initMs << "ms, solve=" << solveMs << "ms, ext=" << extMs
                  << "ms, total=" << pipeMs << "ms) | PeakRSS=" << std::setprecision(1) << peakRssMB << "MB"
                  << std::endl;
    }

    // --- [P2.4] Open-Surface Hole-Capping Tests (b = 1, 2 on g=1 torus + b = 1 cut decimated bone) ---
    {
        auto runOpenTest = [&](const std::string& label,
                               ManifoldSurfaceMesh& openA,
                               VertexPositionGeometry& geomA,
                               ManifoldSurfaceMesh& openB,
                               VertexPositionGeometry& geomB,
                               size_t expectedB,
                               int expectedClosedGenus,
                               bool useSpectral,
                               const std::vector<Landmark>& extraUserLms,
                               size_t maxAllowedInv) -> bool {
            auto t0 = std::chrono::high_resolution_clock::now();
            CappedMeshData capA = capOpenSurfaceMesh(openA, geomA);
            CappedMeshData capB = capOpenSurfaceMesh(openB, geomB);
            if (capA.numBoundaryLoops != expectedB || capB.numBoundaryLoops != expectedB)
            {
                std::cout << label << ": FAIL (unexpected boundary loops " << capA.numBoundaryLoops
                          << "," << capB.numBoundaryLoops << ")" << std::endl;
                return false;
            }
            if (capA.mesh->genus() != expectedClosedGenus || capB.mesh->genus() != expectedClosedGenus)
            {
                std::cout << label << ": FAIL (unexpected closed genus " << capA.mesh->genus()
                          << "," << capB.mesh->genus() << ")" << std::endl;
                return false;
            }

            auto loopPerm = matchBoundaryLoops(capA, capB, extraUserLms, !useSpectral);
            auto bndLms = buildBoundaryCurveLandmarks(capA, capB, loopPerm, true, 1.0);
            std::vector<Landmark> allLms = extraUserLms;
            allLms.insert(allLms.end(), bndLms.begin(), bndLms.end());

            IntegerCoordinatesIntrinsicTriangulation intrA(*capA.mesh, *capA.geom, 1e-3);
            IntegerCoordinatesIntrinsicTriangulation intrB(*capB.mesh, *capB.geom, 1e-3);
            intrA.requireFaceAreas(); intrB.requireFaceAreas();
            intrA.inputEdgeLengths *= std::sqrt(1.0 / intrA.faceAreas.raw().sum());
            intrB.inputEdgeLengths *= std::sqrt(1.0 / intrB.faceAreas.raw().sum());
            intrA.flipToDelaunay(); intrB.flipToDelaunay();
            intrA.refreshQuantities(); intrB.refreshQuantities();

            MinimalMatchingSolver solver(*intrA.intrinsicMesh, *intrB.intrinsicMesh,
                                         intrA, intrB, *capA.geom, *capB.geom);
            solver.options.verbose = false;
            solver.options.maxIterations = 350;
            solver.options.doubleWellCoeff = 20.0;

            std::vector<Landmark> intrLms;
            for (const auto& lm : allLms)
            {
                Landmark il;
                il.weight = lm.weight;
                for (const auto& sp : lm.pt_A) il.pt_A.emplace_back(intrA.intrinsicMesh->vertex(sp.vertex.getIndex()));
                for (const auto& sp : lm.pt_B) il.pt_B.emplace_back(intrB.intrinsicMesh->vertex(sp.vertex.getIndex()));
                intrLms.push_back(std::move(il));
            }
            solver.setLandmarks(intrLms);

            try
            {
                if (useSpectral)
                {
                    solver.spectralInitialization(true);
                }
                else
                {
                    solver.closestPointInitialization(capA.geom->vertexPositions, capB.geom->vertexPositions);
                }
            }
            catch (const std::exception& e)
            {
                std::cout << label << ": FAIL (init exception: " << e.what() << ")" << std::endl;
                return false;
            }
            for (double e : solver.recommendedEpsilonSchedule()) solver.optimize(e);

            ExtractionStats st;
            auto [iPosA, iPosB] = solver.extractCorrespondence(&st);
            VertexData<SurfacePoint> capExtA(*capA.mesh), capExtB(*capB.mesh);
            for (Vertex vA : capA.mesh->vertices())
            {
                SurfacePoint p = iPosA[intrA.intrinsicMesh->vertex(vA.getIndex())];
                if (p != SurfacePoint()) capExtA[vA] = intrB.equivalentPointOnInput(p);
            }
            for (Vertex vB : capB.mesh->vertices())
            {
                SurfacePoint p = iPosB[intrB.intrinsicMesh->vertex(vB.getIndex())];
                if (p != SurfacePoint()) capExtB[vB] = intrA.equivalentPointOnInput(p);
            }

            UncapStats uA, uB;
            auto openMapA = uncapCorrespondence(openA, openB, geomB, capA, capB, capExtA, &uA);
            auto openMapB = uncapCorrespondence(openB, openA, geomA, capB, capA, capExtB, &uB);
            auto t1 = std::chrono::high_resolution_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            // Check boundary-to-boundary alignment error (distance from mapped boundary vertices of A to boundary loop of B)
            geomB.requireMeshLengthScale();
            double bndAlignMax = 0.0, bndAlignSum = 0.0;
            size_t bndCount = 0;
            for (size_t r = 0; r < capA.numBoundaryLoops; ++r)
            {
                const size_t s = loopPerm[r];
                for (size_t vIdx : capA.boundaryLoopVertices[r])
                {
                    Vector3 mappedP = openMapA[openA.vertex(vIdx)].interpolate(geomB.vertexPositions);
                    double minD = std::numeric_limits<double>::infinity();
                    const auto& loopB = capB.boundaryLoopVertices[s];
                    for (size_t i = 0; i < loopB.size(); ++i)
                    {
                        Vector3 p0 = geomB.vertexPositions[openB.vertex(loopB[i])];
                        Vector3 p1 = geomB.vertexPositions[openB.vertex(loopB[(i + 1) % loopB.size()])];
                        Vector3 seg = p1 - p0;
                        double t = (seg.norm2() > 1e-20) ? std::clamp(dot(mappedP - p0, seg) / seg.norm2(), 0.0, 1.0) : 0.0;
                        minD = std::min(minD, (mappedP - (p0 + t * seg)).norm());
                    }
                    bndAlignSum += minD;
                    bndAlignMax = std::max(bndAlignMax, minD);
                    ++bndCount;
                }
            }
            const double bndAlignMeanH = (bndAlignSum / std::max<size_t>(1, bndCount)) / std::max(1e-12, geomB.meshLengthScale);

            VertexPositionGeometry uGeomA(openA, geomA.vertexPositions);
            VertexPositionGeometry uGeomB(openB, geomB.vertexPositions);
            normalizeUnitArea(openA, uGeomA);
            normalizeUnitArea(openB, uGeomB);
            size_t invA = 0, invB = 0;
            double sdA = computeSymmetricDirichletAndInversions(openA, uGeomA, openB, uGeomB, openMapA, invA);
            double sdB = computeSymmetricDirichletAndInversions(openB, uGeomB, openA, uGeomA, openMapB, invB);
            double sdAvg = 0.5 * (sdA + sdB);

            const bool ok = (uA.missing == 0) && (uB.missing == 0) &&
                            (invA <= maxAllowedInv) && (invB <= maxAllowedInv) &&
                            (bndAlignMeanH < 1.5);
            std::cout << label << ": " << (ok ? "PASS" : "FAIL")
                      << " | b=" << expectedB << ", g_closed=" << expectedClosedGenus
                      << " | openV=(" << openA.nVertices() << "," << openB.nVertices() << ")"
                      << " | uncap(dir=" << uA.mappedDirectly << ",clamp=" << uA.clampedFromCap
                      << ",miss=" << uA.missing << ")"
                      << " | bndAlign=" << std::fixed << std::setprecision(3) << bndAlignMeanH << "h"
                      << " | symDir=" << std::setprecision(4) << sdAvg
                      << " | invF=" << invA << "/" << openA.nFaces()
                      << "," << invB << "/" << openB.nFaces()
                      << " | t=" << std::setprecision(0) << ms << "ms" << std::endl;
            return ok;
        };

        // P2.4a: Punctured genus-1 torus (g=1, b=1)
        auto tA1 = makeTorus(20, 14, 2.0, 1.0);
        auto tB1 = makeTorus(20, 14, 2.0, 1.0, [](double u, double v, const Vector3& p) {
            double s = 1.0 + 0.08 * std::sin(u) * std::cos(v);
            return Vector3{p.x * s, p.y * s, p.z * (1.0 + 0.06 * std::cos(2.0 * u))};
        });
        auto [openTA1, openGA1] = punctureMeshDisks(*tA1.mesh, *tA1.geom, {{0, 1}});
        auto [openTB1, openGB1] = punctureMeshDisks(*tB1.mesh, *tB1.geom, {{0, 1}});
        bool ok24a = runOpenTest("[P2.4a] Open Punctured Torus (g=1, b=1)",
                                 *openTA1, *openGA1, *openTB1, *openGB1, 1, 1, false, {}, 0);
        allPass = allPass && ok24a;

        // P2.4b: Twice-punctured genus-1 torus (g=1, b=2, distinct hole sizes -> test auto loop matching!)
        auto tA2 = makeTorus(20, 14, 2.0, 1.0);
        auto tB2 = makeTorus(20, 14, 2.0, 1.0, [](double u, double v, const Vector3& p) {
            double s = 1.0 + 0.07 * std::cos(u) * std::sin(v);
            return Vector3{p.x * s, p.y * s, p.z * (1.0 + 0.05 * std::sin(2.0 * u))};
        });
        const size_t oppVert = (10 * 14) + 7; // opposite side of torus from vertex 0
        auto [openTA2, openGA2] = punctureMeshDisks(*tA2.mesh, *tA2.geom, {{0, 1}, {oppVert, 2}});
        auto [openTB2, openGB2] = punctureMeshDisks(*tB2.mesh, *tB2.geom, {{0, 1}, {oppVert, 2}});
        bool ok24b = runOpenTest("[P2.4b] Twice-Punctured Torus (g=1, b=2)",
                                 *openTA2, *openGA2, *openTB2, *openGB2, 2, 1, false, {}, 0);
        allPass = allPass && ok24b;

        // P2.4c: Artificially cut open decimated real bone (b=1)
        // Decimate Bone A & B to ~1,200 vs ~1,300 vertices preserving exact g=22 and clean foramen loops,
        // puncture a clean 1-ring disk on a smooth low-curvature region of the iliac wing (creating b=1, closed g=22)
        DecimateOptions cutOpts;
        cutOpts.targetVertices = 1200;
        cutOpts.protectShortHomologyLoops = true;
        cutOpts.minLoopVertices = 6;
        auto cutBaseA = decimateTopologyPreserving(*fullBoneMeshA, *fullBoneGeomA, cutOpts);
        cutOpts.targetVertices = 1300;
        auto cutBaseB = decimateTopologyPreserving(*fullBoneMeshB, *fullBoneGeomB, cutOpts);

        // Pick a smooth, low-curvature vertex far from any short foramen to make a clean surgical cut
        CohomologyBasis cCutA;
        cCutA.build(*cutBaseA.mesh, *cutBaseA.geom);
        std::vector<char> nearShortLoop(cutBaseA.mesh->nVertices(), 0);
        for (const auto& lp : cCutA.loops)
        {
            if (lp.size() <= 16)
            {
                for (Halfedge he : lp)
                {
                    Vertex v = he.tailVertex();
                    nearShortLoop[v.getIndex()] = 1;
                    for (Vertex nb : v.adjacentVertices()) nearShortLoop[nb.getIndex()] = 1;
                }
            }
        }
        cutBaseA.geom->requireVertexGaussianCurvatures();
        size_t cutVertA = 0;
        double bestCurvA = std::numeric_limits<double>::infinity();
        for (Vertex v : cutBaseA.mesh->vertices())
        {
            if (!nearShortLoop[v.getIndex()] && v.degree() >= 5 && v.degree() <= 7)
            {
                const double absK = std::abs(cutBaseA.geom->vertexGaussianCurvatures[v]);
                if (absK < bestCurvA)
                {
                    bestCurvA = absK;
                    cutVertA = v.getIndex();
                }
            }
        }
        // Find corresponding cut location on cutBaseB using exact original correspondence
        Face origCutF = fullBoneMeshB->face(cutBaseA.origFaceOfDecimatedVertex[cutVertA]);
        Halfedge och0 = origCutF.halfedge();
        Vector3 obc = cutBaseA.origBaryOfDecimatedVertex[cutVertA];
        Vector3 targetCutB = obc.x * fullBoneGeomB->vertexPositions[och0.tailVertex()] +
                             obc.y * fullBoneGeomB->vertexPositions[och0.next().tailVertex()] +
                             obc.z * fullBoneGeomB->vertexPositions[och0.next().next().tailVertex()];
        size_t cutVertB = 0;
        double bestCutD2 = std::numeric_limits<double>::infinity();
        for (Vertex v : cutBaseB.mesh->vertices())
        {
            double d2 = (cutBaseB.geom->vertexPositions[v] - targetCutB).norm2();
            if (d2 < bestCutD2) { bestCutD2 = d2; cutVertB = v.getIndex(); }
        }

        auto [openBoneA, openBoneGA] = punctureMeshDisks(*cutBaseA.mesh, *cutBaseA.geom, {{cutVertA, 1}});
        auto [openBoneB, openBoneGB] = punctureMeshDisks(*cutBaseB.mesh, *cutBaseB.geom, {{cutVertB, 1}});

        // 6 well-spaced deterministic anatomical landmarks + spectral init (tests open-surface + spectral init together!)
        std::vector<Landmark> openBoneLms;
        {
            const size_t nOrig = fullBoneMeshA->nVertices();
            size_t firstV = 0;
            double bestProj = -1e30;
            for (size_t i = 0; i < nOrig; ++i)
            {
                Vector3 p = fullBoneGeomA->vertexPositions[fullBoneMeshA->vertex(i)];
                double proj = p.x + 0.7 * p.y + 0.5 * p.z;
                if (proj > bestProj) { bestProj = proj; firstV = i; }
            }
            std::vector<size_t> origLms = {firstV};
            std::vector<double> md2(nOrig, std::numeric_limits<double>::infinity());
            for (int k = 1; k < 6; ++k)
            {
                Vector3 lp = fullBoneGeomA->vertexPositions[fullBoneMeshA->vertex(origLms.back())];
                size_t fv = 0; double fd = -1.0;
                for (size_t i = 0; i < nOrig; ++i)
                {
                    double d2 = (fullBoneGeomA->vertexPositions[fullBoneMeshA->vertex(i)] - lp).norm2();
                    if (d2 < md2[i]) md2[i] = d2;
                    if (md2[i] > fd) { fd = md2[i]; fv = i; }
                }
                origLms.push_back(fv);
            }
            auto nearestOpen = [](ManifoldSurfaceMesh& m, const VertexData<Vector3>& pos, const Vector3& q) {
                Vertex bestV = m.vertex(0);
                double bestD2 = std::numeric_limits<double>::infinity();
                for (Vertex v : m.vertices())
                {
                    if (v.isBoundary()) continue;
                    double d2 = (pos[v] - q).norm2();
                    if (d2 < bestD2) { bestD2 = d2; bestV = v; }
                }
                return bestV;
            };
            for (size_t ov : origLms)
            {
                Vertex va = nearestOpen(*openBoneA, openBoneGA->vertexPositions,
                                        fullBoneGeomA->vertexPositions[fullBoneMeshA->vertex(ov)]);
                Vertex vb = nearestOpen(*openBoneB, openBoneGB->vertexPositions,
                                        fullBoneGeomB->vertexPositions[fullBoneMeshB->vertex(ov)]);
                openBoneLms.push_back({{SurfacePoint(va)}, {SurfacePoint(vb)}, 1.0});
            }
        }
        const size_t maxOpenBoneInv = std::max<size_t>(4, (openBoneA->nFaces() * 15) / 1000);
        bool ok24c = runOpenTest("[P2.4c] Open-Cut Decimated Bone (g=22, b=1)",
                                 *openBoneA, *openBoneGA, *openBoneB, *openBoneGB,
                                 1, 22, true, openBoneLms, maxOpenBoneInv);
        allPass = allPass && ok24c;
    }

    std::cout << "PHASE 2A OVERALL: " << (allPass ? "PASS" : "FAIL") << std::endl;
    return allPass;
}

// ============================================================================
// PHASE 2B: Full-Resolution (V=11,086, g=22) Coarse-to-Fine + Banded Solver
// ============================================================================
static bool runPhase2B()
{
    std::cout << "\n============================================================" << std::endl;
    std::cout << "PHASE 2B: Full-Res V=11,086 g=22 Coarse-to-Fine + Banded Solver" << std::endl;
    std::cout << "============================================================" << std::endl;

    bool allPass = true;

    const char* external = std::getenv("IMS_BONES_DIR");
    if (!external || !*external)
    {
        std::cerr << "This stage needs the optional fitted-mesh fixtures. Set IMS_BONES_DIR." << std::endl;
        return false;
    }
    const std::string bonesDir = external;
    const std::string bonePathA = bonesDir + "/BONE model (fitted).vtk";
    const std::string bonePathB = bonesDir + "/BONE model (fitted) 2.vtk";

    // --- [P2B.1] Banded Solver Correctness (FD Gradient, 1T-vs-NT Equivalence, Stokes Collar Winding) ---
    // --- [P2B.2a] Dense vs Banded Equivalence & BFS Warm-Start Speedup on g=2, V=398 ---
    {
        auto deformG2 = [](const Vector3& p) {
            double wL = 1.0 / (1.0 + std::exp(3.0 * p.x));
            return Vector3{
                p.x * (1.0 + 0.06 * wL),
                p.y * (1.0 + 0.10 * wL - 0.08 * (1.0 - wL)) + 0.08 * std::sin(0.8 * p.x),
                p.z * (1.0 + 0.08 * wL - 0.08 * (1.0 - wL)) + 0.06 * p.x * p.y * 0.25
            };
        };
        auto dA = makeDoubleTorus(16, 12);
        auto dB = makeDoubleTorus(16, 12, 1.0, 0.42, 1.68, 2, 4, deformG2);

        IntegerCoordinatesIntrinsicTriangulation intrA(*dA.mesh, *dA.geom, 1e-3);
        IntegerCoordinatesIntrinsicTriangulation intrB(*dB.mesh, *dB.geom, 1e-3);
        intrA.requireFaceAreas(); intrB.requireFaceAreas();
        intrA.inputEdgeLengths *= std::sqrt(1.0 / intrA.faceAreas.raw().sum());
        intrB.inputEdgeLengths *= std::sqrt(1.0 / intrB.faceAreas.raw().sum());
        intrA.flipToDelaunay(); intrB.flipToDelaunay();
        intrA.refreshQuantities(); intrB.refreshQuantities();

        ManifoldSurfaceMesh& imA = *intrA.intrinsicMesh;
        ManifoldSurfaceMesh& imB = *intrB.intrinsicMesh;
        CohomologyBasis cohA, cohB;
        cohA.build(imA, intrA);
        cohB.build(imB, intrB);
        PinnedCoexactSolver coexA(imA, intrA), coexB(imB, intrB);

        Eigen::MatrixXi gtPhi = CohomologyBasis::inferHomologyMapFromVertexMap(
            imA, cohA, imB, intrB, cohB, identityVertexMap(imA, imB));
        PoincareBundleConnection pb;
        pb.build(imA, intrA, cohA, coexA, imB, intrB, cohB, coexB, gtPhi, 1e-2, BaseCurvatureMode::ARAKELOV, 0, 0.25 * M_PI, false);

        // Build closest-point target faces on intrinsic meshes
        VertexData<Face> tfAtoB(imA), tfBtoA(imB);
        for (Vertex vA : imA.vertices())
        {
            Vertex vB = imB.vertex(vA.getIndex());
            tfAtoB[vA] = vB.halfedge().face();
        }
        for (Vertex vB : imB.vertices())
        {
            Vertex vA = imA.vertex(vB.getIndex());
            tfBtoA[vB] = vA.halfedge().face();
        }

        const size_t lmIdx[3] = {10, dA.mesh->nVertices() / 2 + 10, dA.mesh->nVertices() / 4};
        std::vector<Landmark> g2Lms = {
            {{SurfacePoint(imA.vertex(lmIdx[0]))}, {SurfacePoint(imB.vertex(lmIdx[0]))}, 1.0},
            {{SurfacePoint(imA.vertex(lmIdx[1]))}, {SurfacePoint(imB.vertex(lmIdx[1]))}, 1.0},
            {{SurfacePoint(imA.vertex(lmIdx[2]))}, {SurfacePoint(imB.vertex(lmIdx[2]))}, 1.0}
        };

        BandedPoincareSolver banded(imA, imB, intrA, intrB, *dA.geom, *dB.geom,
                                    cohA, cohB, coexA, coexB, pb);
        banded.options.bandRings = 6;
        banded.options.doubleWellCoeff = 15.0;
        banded.options.blopexTol = 1e-5;
        banded.options.maxIterations = 350;
        banded.options.verbose = false;

        banded.buildBand(tfAtoB, tfBtoA, 6);
        banded.setLandmarks(g2Lms);
        banded.initializeFromTargetFaces(tfAtoB, tfBtoA);

        const auto stInit = banded.stats();
        const bool stokesOK = (stInit.collarDegOkA == imA.nVertices()) && (stInit.collarDegOkB == imB.nVertices());

        // FD gradient check on 24 coordinates + 1 random full direction
        Vector<double> xTest = banded.packInteriorReal();
        std::mt19937 rng(12345);
        std::normal_distribution<double> nd(0.0, 0.15);
        for (Eigen::Index i = 0; i < xTest.size(); ++i) xTest(i) += nd(rng);

        const double testEps = 1.0;
        Vector<double> g1, gN;
        const double E1 = banded.evaluateEnergyAndGradient(xTest, g1, testEps, 1);
        const double EN = banded.evaluateEnergyAndGradient(xTest, gN, testEps, 0);
        const double threadRelErr = std::max(
            std::abs(E1 - EN) / std::max(1.0, std::abs(E1)),
            (g1 - gN).norm() / std::max(1e-12, g1.norm()));

        // Exact 4-point central difference along 16 full-space random directions (eliminates O(h^2) quartic
        // truncation error so larger step h=1e-3 avoids O(1/N) float64 cancellation) plus 2-point coord checks
        const double hDir = 1e-3;
        std::uniform_real_distribution<double> uDir(-1.0, 1.0);
        double maxDirFdRelErr = 0.0;
        Vector<double> gTmp;
        for (int k = 0; k < 16; ++k)
        {
            Vector<double> dir(xTest.size());
            for (Eigen::Index i = 0; i < dir.size(); ++i) dir(i) = uDir(rng);
            dir.normalize();
            const double ep1 = banded.evaluateEnergyAndGradient(xTest + hDir * dir, gTmp, testEps, 0);
            const double em1 = banded.evaluateEnergyAndGradient(xTest - hDir * dir, gTmp, testEps, 0);
            const double ep2 = banded.evaluateEnergyAndGradient(xTest + (2.0 * hDir) * dir, gTmp, testEps, 0);
            const double em2 = banded.evaluateEnergyAndGradient(xTest - (2.0 * hDir) * dir, gTmp, testEps, 0);
            const double dirFd = (8.0 * (ep1 - em1) - (ep2 - em2)) / (12.0 * hDir);
            const double dirAnalytic = gN.dot(dir);
            const double dirErr = std::abs(dirFd - dirAnalytic) / std::max(1.0, std::abs(dirAnalytic));
            maxDirFdRelErr = std::max(maxDirFdRelErr, dirErr);
        }
        double maxCoordFdRelErr = 0.0;
        std::uniform_int_distribution<Eigen::Index> idxDist(0, xTest.size() - 1);
        const double hCoord = 1e-3;
        for (int k = 0; k < 16; ++k)
        {
            const Eigen::Index idx = idxDist(rng);
            Vector<double> xp1 = xTest, xm1 = xTest, xp2 = xTest, xm2 = xTest;
            xp1(idx) += hCoord; xm1(idx) -= hCoord;
            xp2(idx) += 2.0 * hCoord; xm2(idx) -= 2.0 * hCoord;
            const double ep1 = banded.evaluateEnergyAndGradient(xp1, gTmp, testEps, 0);
            const double em1 = banded.evaluateEnergyAndGradient(xm1, gTmp, testEps, 0);
            const double ep2 = banded.evaluateEnergyAndGradient(xp2, gTmp, testEps, 0);
            const double em2 = banded.evaluateEnergyAndGradient(xm2, gTmp, testEps, 0);
            const double fd = (8.0 * (ep1 - em1) - (ep2 - em2)) / (12.0 * hCoord);
            const double err = std::abs(fd - gN(idx)) / std::max(1.0, std::abs(gN(idx)));
            maxCoordFdRelErr = std::max(maxCoordFdRelErr, err);
        }

        const bool ok2b1 = stokesOK && (maxDirFdRelErr < 1e-10) && (maxCoordFdRelErr < 1e-10) && (threadRelErr < 1e-12);
        allPass = allPass && ok2b1;
        std::cout << "[P2B.1] Banded Correctness (g=2, V=398, k=6): " << (ok2b1 ? "PASS" : "FAIL")
                  << " | N_int=" << stInit.nInterior << ", N_tot=" << stInit.nTotal
                  << " | Stokes=(" << stInit.collarDegOkA << "/" << imA.nVertices()
                  << "," << stInit.collarDegOkB << "/" << imB.nVertices() << ")"
                  << " | FD_dir=" << std::scientific << std::setprecision(2) << maxDirFdRelErr
                  << ", FD_coord=" << maxCoordFdRelErr
                  << " | 1T-vs-NT=" << threadRelErr << std::endl;

        // [P2B.2a] Dense vs Banded Equivalence + BFS Warm-Start Speedup on g=2, V=398
        MinimalMatchingSolver denseRand(imA, imB, intrA, intrB, *dA.geom, *dB.geom);
        denseRand.options.verbose = false;
        denseRand.options.doubleWellCoeff = 15.0;
        denseRand.options.maxIterations = 350;
        denseRand.options.useBfsWarmStart = false;
        denseRand.setHomologyMap(gtPhi);
        denseRand.setLandmarks(g2Lms);
        denseRand.initializeFromTargetFaces(tfAtoB, tfBtoA);
        const int mvRandG2 = denseRand.lastInitMatvecCalls;
        const double tRandG2 = denseRand.lastInitBlopexMs;

        MinimalMatchingSolver denseBfs(imA, imB, intrA, intrB, *dA.geom, *dB.geom);
        denseBfs.options.verbose = false;
        denseBfs.options.doubleWellCoeff = 15.0;
        denseBfs.options.maxIterations = 350;
        denseBfs.options.useBfsWarmStart = true;
        denseBfs.setHomologyMap(gtPhi);
        denseBfs.setLandmarks(g2Lms);
        denseBfs.initializeFromTargetFaces(tfAtoB, tfBtoA);
        const int mvBfsG2 = denseBfs.lastInitMatvecCalls;
        const double tBfsG2 = denseBfs.lastInitBlopexMs;

        // Verify Rayleigh quotient match between random-start and BFS-warm-start ground states
        auto evalInitRayleigh = [&](const MinimalMatchingSolver& s) -> double {
            Vector<std::complex<double>> Lx = s.applyMatrixFreeInitMatvec(tfAtoB, tfBtoA, s.initializationSection);
            const Vector<double>& mA = s.poincare().lumpedMassA();
            const Vector<double>& mB = s.poincare().lumpedMassB();
            double num = 0.0, den = 0.0;
            const Eigen::Index nA = static_cast<Eigen::Index>(imA.nVertices());
            const Eigen::Index nB = static_cast<Eigen::Index>(imB.nVertices());
            for (Eigen::Index j = 0; j < nB; ++j)
            {
                for (Eigen::Index i = 0; i < nA; ++i)
                {
                    const Eigen::Index idx = i + j * nA;
                    num += (std::conj(s.initializationSection(idx)) * Lx(idx)).real();
                    den += mA(i) * mB(j) * std::norm(s.initializationSection(idx));
                }
            }
            return num / std::max(den, 1e-30);
        };
        const double rqRandG2 = evalInitRayleigh(denseRand);
        const double rqBfsG2 = evalInitRayleigh(denseBfs);
        const double rqRelDiffG2 = std::abs(rqRandG2 - rqBfsG2) / std::max(1.0, std::abs(rqRandG2));

        const auto schedG2 = denseBfs.recommendedEpsilonSchedule();
        for (double e : schedG2) denseBfs.optimize(e);
        ExtractionStats stDenseG2;
        auto [dIntrA, dIntrB] = denseBfs.extractCorrespondence(&stDenseG2);

        for (double e : schedG2) banded.optimize(e);
        ExtractionStats stBandG2;
        auto [bIntrA, bIntrB] = banded.extractCorrespondence(&stBandG2);

        VertexData<SurfacePoint> dExtA(*dA.mesh), bExtA(*dA.mesh), bExtB(*dB.mesh);
        for (Vertex vA : dA.mesh->vertices())
        {
            dExtA[vA] = intrB.equivalentPointOnInput(dIntrA[imA.vertex(vA.getIndex())]);
            bExtA[vA] = intrB.equivalentPointOnInput(bIntrA[imA.vertex(vA.getIndex())]);
        }
        for (Vertex vB : dB.mesh->vertices())
        {
            bExtB[vB] = intrA.equivalentPointOnInput(bIntrB[imB.vertex(vB.getIndex())]);
        }

        dB.geom->requireMeshLengthScale();
        const double hG2 = dB.geom->meshLengthScale;
        double discSum = 0.0, discMax = 0.0;
        for (Vertex vA : dA.mesh->vertices())
        {
            const double d = (dExtA[vA].interpolate(dB.geom->vertexPositions) -
                              bExtA[vA].interpolate(dB.geom->vertexPositions)).norm();
            discSum += d;
            discMax = std::max(discMax, d);
        }
        const double discMeanH = (discSum / static_cast<double>(dA.mesh->nVertices())) / hG2;
        const double discMaxH = discMax / hG2;

        size_t invBandA = 0, invBandB = 0;
        double sdBandA = computeSymmetricDirichletAndInversions(*dA.mesh, *dA.geom, *dB.mesh, *dB.geom, bExtA, invBandA);
        double sdBandB = computeSymmetricDirichletAndInversions(*dB.mesh, *dB.geom, *dA.mesh, *dA.geom, bExtB, invBandB);
        VertexData<Vertex> bVMap = surfacePointMapToNearestVertexMap(imA, bIntrA);
        Eigen::MatrixXi bIndPhi = CohomologyBasis::inferHomologyMapConsensusOneWay(imA, intrA, cohA, imB, intrB, cohB, bVMap);
        const bool bandPhiOk = (bIndPhi == gtPhi);

        const bool ok2b2a = (rqRelDiffG2 < 1e-5) && (mvBfsG2 < mvRandG2) &&
                            (stBandG2.uniquePlusOneA == imA.nVertices()) &&
                            (stBandG2.uniquePlusOneB == imB.nVertices()) &&
                            (invBandA == 0) && (invBandB == 0) &&
                            bandPhiOk && (discMeanH < 0.10);
        allPass = allPass && ok2b2a;
        std::cout << "[P2B.2a] Dense vs Banded + Warm-Start (g=2, V=398): " << (ok2b2a ? "PASS" : "FAIL")
                  << " | BLOPEX mv=" << mvRandG2 << "->" << mvBfsG2
                  << " (t=" << std::fixed << std::setprecision(0) << tRandG2 << "->" << tBfsG2 << "ms, rqDiff="
                  << std::scientific << std::setprecision(2) << rqRelDiffG2 << ")"
                  << " | discMean=" << std::fixed << std::setprecision(4) << discMeanH << "h (max=" << discMaxH << "h)"
                  << " | bandSlices=" << stBandG2.uniquePlusOneA << "/" << stBandG2.nSlicesA
                  << " | invF=" << invBandA << "," << invBandB
                  << " | symDir=" << 0.5 * (sdBandA + sdBandB)
                  << " | Phi_ok=" << (bandPhiOk ? "YES" : "NO")
                  << " | collarTouch=(" << banded.stats().collarTouchA << "," << banded.stats().collarTouchB << ")"
                  << std::endl;
    }

    // Load full-resolution V=11,086, g=22 real bones (read-only; NEVER modified on disk!)
    std::unique_ptr<ManifoldSurfaceMesh> fullBoneMeshA, fullBoneMeshB;
    std::unique_ptr<VertexPositionGeometry> fullBoneGeomA, fullBoneGeomB;
    std::tie(fullBoneMeshA, fullBoneGeomA) = readVTKManifoldSurfaceMesh(bonePathA);
    std::tie(fullBoneMeshB, fullBoneGeomB) = readVTKManifoldSurfaceMesh(bonePathB);

    Vector3 bmin{1e30, 1e30, 1e30}, bmax{-1e30, -1e30, -1e30};
    for (Vertex v : fullBoneMeshB->vertices())
    {
        Vector3 p = fullBoneGeomB->vertexPositions[v];
        bmin.x = std::min(bmin.x, p.x); bmin.y = std::min(bmin.y, p.y); bmin.z = std::min(bmin.z, p.z);
        bmax.x = std::max(bmax.x, p.x); bmax.y = std::max(bmax.y, p.y); bmax.z = std::max(bmax.z, p.z);
    }
    const double boneDiagMM = (bmax - bmin).norm();
    fullBoneGeomA->requireMeshLengthScale();
    fullBoneGeomB->requireMeshLengthScale();
    const double fineHB_mm = fullBoneGeomB->meshLengthScale;

    // 6 deterministic anatomical landmarks via farthest-point sampling on fullBoneA
    std::vector<size_t> lmOrigVerts;
    {
        const size_t nOrig = fullBoneMeshA->nVertices();
        size_t firstV = 0;
        double bestProj = -1e30;
        for (size_t i = 0; i < nOrig; ++i)
        {
            Vector3 p = fullBoneGeomA->vertexPositions[fullBoneMeshA->vertex(i)];
            double proj = p.x + 0.7 * p.y + 0.5 * p.z;
            if (proj > bestProj) { bestProj = proj; firstV = i; }
        }
        lmOrigVerts.push_back(firstV);
        std::vector<double> minD2(nOrig, std::numeric_limits<double>::infinity());
        for (int k = 1; k < 6; ++k)
        {
            Vector3 lastP = fullBoneGeomA->vertexPositions[fullBoneMeshA->vertex(lmOrigVerts.back())];
            size_t farV = 0;
            double farD2 = -1.0;
            for (size_t i = 0; i < nOrig; ++i)
            {
                double d2 = (fullBoneGeomA->vertexPositions[fullBoneMeshA->vertex(i)] - lastP).norm2();
                if (d2 < minD2[i]) minD2[i] = d2;
                if (minD2[i] > farD2) { farD2 = minD2[i]; farV = i; }
            }
            lmOrigVerts.push_back(farV);
        }
    }

    // --- [P2B.2b] BFS Warm-Start Speedup on g=22 Real Bones (V=1,600 vs 1,750) ---
    {
        DecimateOptions dOptA, dOptB;
        dOptA.targetVertices = 1600; dOptA.protectShortHomologyLoops = true; dOptA.minLoopVertices = 6;
        dOptB.targetVertices = 1750; dOptB.protectShortHomologyLoops = true; dOptB.minLoopVertices = 6;
        auto decA = decimateTopologyPreserving(*fullBoneMeshA, *fullBoneGeomA, dOptA);
        auto decB = decimateTopologyPreserving(*fullBoneMeshB, *fullBoneGeomB, dOptB);

        IntegerCoordinatesIntrinsicTriangulation intrA(*decA.mesh, *decA.geom, 1e-3);
        IntegerCoordinatesIntrinsicTriangulation intrB(*decB.mesh, *decB.geom, 1e-3);
        intrA.requireFaceAreas(); intrB.requireFaceAreas();
        intrA.inputEdgeLengths *= std::sqrt(1.0 / intrA.faceAreas.raw().sum());
        intrB.inputEdgeLengths *= std::sqrt(1.0 / intrB.faceAreas.raw().sum());
        intrA.flipToDelaunay(); intrB.flipToDelaunay();
        intrA.refreshQuantities(); intrB.refreshQuantities();

        std::vector<Landmark> decLms;
        for (size_t ov : lmOrigVerts)
        {
            decLms.push_back({
                {SurfacePoint(intrA.intrinsicMesh->vertex(decA.origToDecimatedVertex[ov]))},
                {SurfacePoint(intrB.intrinsicMesh->vertex(decB.origToDecimatedVertex[ov]))},
                1.0
            });
        }

        SpectralInitOptions spOpts;
        spOpts.numEigenfunctions = 60;
        spOpts.initialMapDim = 20;
        spOpts.zoomOutStep = 4;
        spOpts.landmarkWeight = 8.0;

        int mvRand = 0, mvBfs = 0;
        double tRand = 0.0, tBfs = 0.0, rqRand = 0.0, rqBfs = 0.0;
        auto evalRQ = [](const MinimalMatchingSolver& s, const VertexData<Face>& fAB, const VertexData<Face>& fBA) {
            Vector<std::complex<double>> Lx = s.applyMatrixFreeInitMatvec(fAB, fBA, s.initializationSection);
            const Vector<double>& mA = s.poincare().lumpedMassA();
            const Vector<double>& mB = s.poincare().lumpedMassB();
            double num = 0.0, den = 0.0;
            const Eigen::Index nA = mA.size(), nB = mB.size();
            for (Eigen::Index j = 0; j < nB; ++j)
            {
                for (Eigen::Index i = 0; i < nA; ++i)
                {
                    const Eigen::Index idx = i + j * nA;
                    num += (std::conj(s.initializationSection(idx)) * Lx(idx)).real();
                    den += mA(i) * mB(j) * std::norm(s.initializationSection(idx));
                }
            }
            return num / std::max(den, 1e-30);
        };

        MinimalMatchingSolver sBone(*intrA.intrinsicMesh, *intrB.intrinsicMesh, intrA, intrB, *decA.geom, *decB.geom);
        sBone.options.verbose = false;
        sBone.options.doubleWellCoeff = 20.0;
        sBone.setLandmarks(decLms);
        sBone.options.useBfsWarmStart = true;
        auto specRes = sBone.spectralInitialization(spOpts, true);
        mvBfs = sBone.lastInitMatvecCalls;
        tBfs = sBone.lastInitBlopexMs;
        rqBfs = evalRQ(sBone, specRes.targetFaceAtoB, specRes.targetFaceBtoA);

        sBone.options.useBfsWarmStart = false;
        sBone.initializeFromTargetFaces(specRes.targetFaceAtoB, specRes.targetFaceBtoA);
        mvRand = sBone.lastInitMatvecCalls;
        tRand = sBone.lastInitBlopexMs;
        rqRand = evalRQ(sBone, specRes.targetFaceAtoB, specRes.targetFaceBtoA);

        const double rqDiff = std::abs(rqRand - rqBfs) / std::max(1.0, std::abs(rqRand));
        const bool ok2b2b = (rqDiff < 1e-5) && (mvBfs < mvRand);
        allPass = allPass && ok2b2b;
        std::cout << "[P2B.2b] BFS Warm-Start Speedup on g=22 Bones (1600 vs 1750): " << (ok2b2b ? "PASS" : "FAIL")
                  << " | BLOPEX mv=" << mvRand << "->" << mvBfs
                  << " (" << std::fixed << std::setprecision(2)
                  << (static_cast<double>(mvRand) / std::max(1, mvBfs)) << "x fewer)"
                  << " | blopexMs=" << std::setprecision(0) << tRand << "->" << tBfs << "ms"
                  << " | rqDiff=" << std::scientific << std::setprecision(2) << rqDiff
                  << " | PeakRSS=" << std::fixed << std::setprecision(1) << getProcessPeakRssMB() << "MB" << std::endl;
    }
    releaseUnusedHeapPages();

    // --- [P2B.3] Full-Resolution Real g=22 Bones — Unaligned + Vertex/Face-Shuffled (V=11,086 vs 11,086) ---
    {
        const size_t nOrigV = fullBoneMeshB->nVertices();
        const size_t nOrigF = fullBoneMeshB->nFaces();
        std::vector<size_t> origToShuf(nOrigV), shufToOrig(nOrigV);
        std::iota(shufToOrig.begin(), shufToOrig.end(), 0);
        std::mt19937 permRng(2026);
        std::shuffle(shufToOrig.begin(), shufToOrig.end(), permRng);
        for (size_t s = 0; s < nOrigV; ++s) origToShuf[shufToOrig[s]] = s;

        std::vector<Vector3> shufVertsTrans(nOrigV), shufVertsNative(nOrigV);
        for (size_t s = 0; s < nOrigV; ++s)
        {
            const Vector3 pNat = fullBoneGeomB->vertexPositions[fullBoneMeshB->vertex(shufToOrig[s])];
            shufVertsNative[s] = pNat;
            shufVertsTrans[s] = 1.15 * rotateXYZ(pNat, 0.85, -0.72, 0.68) + Vector3{120.0, -85.0, 60.0};
        }
        auto origFacesB = fullBoneMeshB->getFaceVertexList();
        std::vector<std::vector<size_t>> shufFacesB;
        shufFacesB.reserve(nOrigF);
        for (const auto& f : origFacesB)
        {
            shufFacesB.push_back({origToShuf[f[0]], origToShuf[f[1]], origToShuf[f[2]]});
        }
        std::shuffle(shufFacesB.begin(), shufFacesB.end(), permRng);

        auto [shufMeshB, shufGeomB] = makeManifoldSurfaceMeshAndGeometry(shufFacesB, shufVertsTrans);
        VertexData<Vector3> nativePosOnShufB(*shufMeshB);
        for (size_t s = 0; s < nOrigV; ++s) nativePosOnShufB[shufMeshB->vertex(s)] = shufVertsNative[s];

        std::vector<Landmark> fullLms;
        for (size_t ov : lmOrigVerts)
        {
            fullLms.push_back({
                {SurfacePoint(fullBoneMeshA->vertex(ov))},
                {SurfacePoint(shufMeshB->vertex(origToShuf[ov]))},
                1.0
            });
        }

        CoarseToFineOptions c2fOpts;
        c2fOpts.targetCoarseVertices = 1600;
        c2fOpts.bandRings = 0;
        c2fOpts.initMode = InitMode::SPECTRAL;
        c2fOpts.baseCurvature = BaseCurvatureMode::ARAKELOV;
        c2fOpts.doubleWellCoeff = 20.0;
        c2fOpts.verbose = false;

        CoarseToFineResult res = runCoarseToFineMatching(
            *fullBoneMeshA, *fullBoneGeomA, *shufMeshB, *shufGeomB, fullLms, c2fOpts);

        // Compute exact fine ground-truth Phi from origToShuf on fine intrinsic meshes
        bool gtPhiExact = false;
        {
            IntegerCoordinatesIntrinsicTriangulation iA(*fullBoneMeshA, *fullBoneGeomA, 1e-3);
            IntegerCoordinatesIntrinsicTriangulation iB(*shufMeshB, *shufGeomB, 1e-3);
            iA.requireFaceAreas(); iB.requireFaceAreas();
            iA.inputEdgeLengths *= std::sqrt(1.0 / iA.faceAreas.raw().sum());
            iB.inputEdgeLengths *= std::sqrt(1.0 / iB.faceAreas.raw().sum());
            iA.flipToDelaunay(); iB.flipToDelaunay();
            iA.refreshQuantities(); iB.refreshQuantities();

            CohomologyBasis cA, cB;
            cA.build(*iA.intrinsicMesh, iA);
            cB.build(*iB.intrinsicMesh, iB);

            VertexData<Vertex> gtMapAB(*iA.intrinsicMesh), gtMapBA(*iB.intrinsicMesh);
            for (size_t ov = 0; ov < nOrigV; ++ov)
            {
                gtMapAB[iA.intrinsicMesh->vertex(ov)] = iB.intrinsicMesh->vertex(origToShuf[ov]);
                gtMapBA[iB.intrinsicMesh->vertex(origToShuf[ov])] = iA.intrinsicMesh->vertex(ov);
            }
            auto gtPhiRes = CohomologyBasis::inferHomologyMapConsensus(
                *iA.intrinsicMesh, iA, cA, *iB.intrinsicMesh, iB, cB, gtMapAB, gtMapBA);
            gtPhiExact = gtPhiRes.symplecticAtoB && (res.finePhi == gtPhiRes.PhiAtoB);
        }

        // Exact mm ground-truth error in native Bone 2 space (both pre-fine-GL upsampled and post-fine-GL)
        std::vector<double> upGtErrsMM;
        upGtErrsMM.reserve(nOrigV);
        std::vector<double> gtErrsMM;
        gtErrsMM.reserve(nOrigV);
        for (size_t i = 0; i < nOrigV; ++i)
        {
            Vertex vA = fullBoneMeshA->vertex(i);
            Vector3 pGT = fullBoneGeomB->vertexPositions[fullBoneMeshB->vertex(i)];
            if (res.upsampledExtPosA[vA] != SurfacePoint())
            {
                upGtErrsMM.push_back((res.upsampledExtPosA[vA].interpolate(nativePosOnShufB) - pGT).norm());
            }
            if (res.extPosA[vA] == SurfacePoint()) continue;
            Vector3 pMapped = res.extPosA[vA].interpolate(nativePosOnShufB);
            gtErrsMM.push_back((pMapped - pGT).norm());
        }
        std::sort(upGtErrsMM.begin(), upGtErrsMM.end());
        const double upGtMeanMM = upGtErrsMM.empty() ? 1e9 :
            std::accumulate(upGtErrsMM.begin(), upGtErrsMM.end(), 0.0) / static_cast<double>(upGtErrsMM.size());
        const double upGtMedMM = upGtErrsMM.empty() ? 1e9 : upGtErrsMM[upGtErrsMM.size() / 2];
        const double upGtP95MM = upGtErrsMM.empty() ? 1e9 : upGtErrsMM[(upGtErrsMM.size() * 95) / 100];
        std::sort(gtErrsMM.begin(), gtErrsMM.end());
        const double gtMeanMM = gtErrsMM.empty() ? 1e9 :
            std::accumulate(gtErrsMM.begin(), gtErrsMM.end(), 0.0) / static_cast<double>(gtErrsMM.size());
        const double gtMedMM = gtErrsMM.empty() ? 1e9 : gtErrsMM[gtErrsMM.size() / 2];
        const double gtP95MM = gtErrsMM.empty() ? 1e9 : gtErrsMM[(gtErrsMM.size() * 95) / 100];
        const double gtMaxMM = gtErrsMM.empty() ? 1e9 : gtErrsMM.back();

        VertexPositionGeometry uGeomA(*fullBoneMeshA, fullBoneGeomA->vertexPositions);
        VertexPositionGeometry uGeomB(*shufMeshB, nativePosOnShufB);
        normalizeUnitArea(*fullBoneMeshA, uGeomA);
        normalizeUnitArea(*shufMeshB, uGeomB);
        size_t invA = 0, invB = 0;
        double sdA = computeSymmetricDirichletAndInversions(*fullBoneMeshA, uGeomA, *shufMeshB, uGeomB, res.extPosA, invA);
        double sdB = computeSymmetricDirichletAndInversions(*shufMeshB, uGeomB, *fullBoneMeshA, uGeomA, res.extPosB, invB);
        const double sdAvg = 0.5 * (sdA + sdB);

        const auto& cs = res.stats;
        const auto& es = cs.extractionStats;
        const bool ok2b3 = (gtPhiExact || (cs.finePhiSymplectic && cs.finePhiReverseConsistent && res.finePhiExact)) &&
                           (cs.collarDegOkA == cs.fineVA) && (cs.collarDegOkB == cs.fineVB) &&
                           (es.missingA == 0) && (es.missingB == 0) &&
                           (es.uniquePlusOneA * 1000 >= es.nSlicesA * 995) &&
                           (es.uniquePlusOneB * 1000 >= es.nSlicesB * 995) &&
                           (invA * 10000 < fullBoneMeshA->nFaces() * 25) &&
                           (invB * 10000 < shufMeshB->nFaces() * 25) &&
                           (gtMeanMM < 4.5) && (gtMedMM < 3.0) &&
                           (cs.peakRssMB < 1500.0) && (cs.totalMs < 90000.0);
        allPass = allPass && ok2b3;

        std::cout << "  [P2B.3 Band & Phi] coarse=(" << cs.coarseVA << "," << cs.coarseVB
                  << "), k=" << cs.bandRings << ", N_int=" << cs.bandEntriesInterior
                  << ", N_tot=" << cs.bandEntriesTotal
                  << " | Stokes=(" << cs.collarDegOkA << "/" << cs.fineVA
                  << "," << cs.collarDegOkB << "/" << cs.fineVB << ")"
                  << " | collarTouch=(" << cs.collarTouchA << "," << cs.collarTouchB << ")"
                  << " | recenter=" << cs.recenterPasses
                  << " | gtPhi=" << (gtPhiExact ? "EXACT" : "DIFF")
                  << ", Phi_ok=" << (res.finePhiExact ? "YES" : "NO")
                  << " | BLOPEX=" << cs.blopexMatvecs << "mv"
                  << " | LBFGS=(ret=" << cs.lbfgsRet << ",iters=" << cs.lbfgsIters
                  << ",eps=" << std::fixed << std::setprecision(1)
                  << (cs.fineEpsScheduleUsed.empty() ? 0.0 : cs.fineEpsScheduleUsed.front())
                  << ".." << (cs.fineEpsScheduleUsed.empty() ? 0.0 : cs.fineEpsScheduleUsed.back()) << ")" << std::endl;
        std::cout << "  [P2B.3 GT Error (h_fine=" << std::fixed << std::setprecision(2) << fineHB_mm
                  << "mm, diag=" << std::setprecision(1) << boneDiagMM << "mm)]:"
                  << "\n    Coarse->Upsampled pre-GL: mean=" << std::setprecision(2) << upGtMeanMM
                  << "mm, median=" << upGtMedMM << "mm, p95=" << upGtP95MM << "mm"
                  << "\n    Fine Banded GL Poincare: mean=" << gtMeanMM << "mm (" << (gtMeanMM / fineHB_mm)
                  << "h, " << (100.0 * gtMeanMM / boneDiagMM) << "% diag)"
                  << ", median=" << gtMedMM << "mm (" << (gtMedMM / fineHB_mm) << "h)"
                  << ", p95=" << gtP95MM << "mm (" << (gtP95MM / fineHB_mm) << "h)"
                  << ", max=" << gtMaxMM << "mm (" << (gtMaxMM / fineHB_mm) << "h)" << std::endl;
        std::cout << "[P2B.3] Full-Res g=22 Bones Unaligned+Shuffled (V=11,086 vs 11,086): "
                  << (ok2b3 ? "PASS" : "FAIL")
                  << " | slicesA=" << es.uniquePlusOneA << "/" << es.nSlicesA
                  << " (miss=" << es.missingA << ",extra=" << es.extraVortexSlicesA << ")"
                  << " slicesB=" << es.uniquePlusOneB << "/" << es.nSlicesB
                  << " (miss=" << es.missingB << ",extra=" << es.extraVortexSlicesB << ")"
                  << " | symDir=" << std::setprecision(4) << sdAvg
                  << " | invF=" << invA << "/" << fullBoneMeshA->nFaces()
                  << "," << invB << "/" << shufMeshB->nFaces()
                  << " | t=(dec=" << std::setprecision(0) << cs.coarseDecimateMs
                  << "ms, coarse=" << cs.coarseSolveMs << "ms, up=" << cs.upsampleMs
                  << "ms, fSetup=" << cs.fineSetupMs << "ms, fInit=" << cs.fineInitMs
                  << "ms, fSolve=" << cs.fineSolveMs << "ms, ext=" << cs.fineExtractMs
                  << "ms, total=" << cs.totalMs << "ms) | PeakRSS=" << std::setprecision(1)
                  << cs.peakRssMB << "MB" << std::endl;
    }
    releaseUnusedHeapPages();

    // --- [P2B.4] Full-Resolution Non-Isomorphic Remeshed Real g=22 Bones (V=11,086 vs 9,500) ---
    {
        DecimateOptions d9500;
        d9500.targetVertices = 9500;
        d9500.protectShortHomologyLoops = true;
        d9500.minLoopVertices = 6;
        auto decB9500 = decimateTopologyPreserving(*fullBoneMeshB, *fullBoneGeomB, d9500);

        VertexData<Vector3> nativePos9500 = decB9500.geom->vertexPositions;
        VertexPositionGeometry transGeom9500(*decB9500.mesh, nativePos9500);
        for (Vertex v : decB9500.mesh->vertices())
        {
            Vector3 p = nativePos9500[v];
            transGeom9500.vertexPositions[v] =
                1.12 * rotateXYZ(p, -0.65, 0.92, -0.54) + Vector3{-95.0, 75.0, -50.0};
        }
        transGeom9500.refreshQuantities();

        std::vector<Landmark> remeshLms;
        for (size_t ov : lmOrigVerts)
        {
            remeshLms.push_back({
                {SurfacePoint(fullBoneMeshA->vertex(ov))},
                {SurfacePoint(decB9500.mesh->vertex(decB9500.origToDecimatedVertex[ov]))},
                1.0
            });
        }

        CoarseToFineOptions c2fOpts;
        c2fOpts.targetCoarseVertices = 1600;
        c2fOpts.bandRings = 0;
        c2fOpts.initMode = InitMode::SPECTRAL;
        c2fOpts.baseCurvature = BaseCurvatureMode::ARAKELOV;
        c2fOpts.doubleWellCoeff = 20.0;
        c2fOpts.verbose = false;

        CoarseToFineResult res = runCoarseToFineMatching(
            *fullBoneMeshA, *fullBoneGeomA, *decB9500.mesh, transGeom9500, remeshLms, c2fOpts);

        const size_t nOrigV = fullBoneMeshA->nVertices();
        std::vector<double> gtErrsMM;
        gtErrsMM.reserve(nOrigV);
        for (size_t i = 0; i < nOrigV; ++i)
        {
            Vertex vA = fullBoneMeshA->vertex(i);
            if (res.extPosA[vA] == SurfacePoint()) continue;
            Vector3 pMapped = res.extPosA[vA].interpolate(nativePos9500);
            Vector3 pGT = fullBoneGeomB->vertexPositions[fullBoneMeshB->vertex(i)];
            gtErrsMM.push_back((pMapped - pGT).norm());
        }
        std::sort(gtErrsMM.begin(), gtErrsMM.end());
        const double gtMeanMM = gtErrsMM.empty() ? 1e9 :
            std::accumulate(gtErrsMM.begin(), gtErrsMM.end(), 0.0) / static_cast<double>(gtErrsMM.size());
        const double gtMedMM = gtErrsMM.empty() ? 1e9 : gtErrsMM[gtErrsMM.size() / 2];
        const double gtP95MM = gtErrsMM.empty() ? 1e9 : gtErrsMM[(gtErrsMM.size() * 95) / 100];
        const double gtMaxMM = gtErrsMM.empty() ? 1e9 : gtErrsMM.back();

        VertexPositionGeometry uGeomA(*fullBoneMeshA, fullBoneGeomA->vertexPositions);
        VertexPositionGeometry uGeomB(*decB9500.mesh, nativePos9500);
        normalizeUnitArea(*fullBoneMeshA, uGeomA);
        normalizeUnitArea(*decB9500.mesh, uGeomB);
        size_t invA = 0, invB = 0;
        double sdA = computeSymmetricDirichletAndInversions(*fullBoneMeshA, uGeomA, *decB9500.mesh, uGeomB, res.extPosA, invA);
        double sdB = computeSymmetricDirichletAndInversions(*decB9500.mesh, uGeomB, *fullBoneMeshA, uGeomA, res.extPosB, invB);
        const double sdAvg = 0.5 * (sdA + sdB);

        const auto& cs = res.stats;
        const auto& es = cs.extractionStats;
        const bool ok2b4 = (cs.collarDegOkA == cs.fineVA) && (cs.collarDegOkB == cs.fineVB) &&
                           (es.missingA == 0) && (es.missingB == 0) &&
                           (es.uniquePlusOneA * 1000 >= es.nSlicesA * 995) &&
                           (es.uniquePlusOneB * 1000 >= es.nSlicesB * 995) &&
                           (invA * 10000 < fullBoneMeshA->nFaces() * 35) &&
                           (invB * 10000 < decB9500.mesh->nFaces() * 35) &&
                           res.finePhiExact && (gtMeanMM < 5.0) && (gtMedMM < 3.0) &&
                           (cs.peakRssMB < 1500.0);
        allPass = allPass && ok2b4;

        std::cout << "[P2B.4] Full-Res Non-Isomorphic Bones (V=11,086 vs " << decB9500.mesh->nVertices() << "): "
                  << (ok2b4 ? "PASS" : "FAIL")
                  << " | GT mean=" << std::fixed << std::setprecision(2) << gtMeanMM << "mm, med=" << gtMedMM
                  << "mm, p95=" << gtP95MM << "mm, max=" << gtMaxMM << "mm"
                  << " | slices=(" << es.uniquePlusOneA << "/" << es.nSlicesA
                  << "," << es.uniquePlusOneB << "/" << es.nSlicesB << ")"
                  << " | invF=" << invA << "/" << fullBoneMeshA->nFaces()
                  << "," << invB << "/" << decB9500.mesh->nFaces()
                  << " | symDir=" << std::setprecision(4) << sdAvg
                  << " | Phi_ok=" << (res.finePhiExact ? "YES" : "NO")
                  << " | collarTouch=(" << cs.collarTouchA << "," << cs.collarTouchB << ")"
                  << " | t=" << std::setprecision(0) << cs.totalMs << "ms"
                  << " | PeakRSS=" << std::setprecision(1) << cs.peakRssMB << "MB" << std::endl;
    }
    releaseUnusedHeapPages();

    // --- [P2B.5] Full-Resolution Open-Cut Real g=22, b=1 Bones (V ~ 10,800) ---
    {
        auto tOpen0 = std::chrono::high_resolution_clock::now();
        // Pick a smooth low-curvature iliac vertex well clear of short foramen loops
        CohomologyBasis cFullA;
        cFullA.build(*fullBoneMeshA, *fullBoneGeomA);
        std::vector<uint8_t> nearLoop(fullBoneMeshA->nVertices(), 0);
        for (const auto& lp : cFullA.loops)
        {
            if (lp.size() <= 24)
            {
                std::vector<size_t> seed;
                for (Halfedge he : lp)
                {
                    size_t vi = he.tailVertex().getIndex();
                    if (!nearLoop[vi]) { nearLoop[vi] = 1; seed.push_back(vi); }
                }
                // Expand 8 rings around short loops so the 5-ring disk cut cannot touch any foramen
                std::vector<size_t> q = seed;
                std::vector<int> qd(q.size(), 0);
                for (size_t qh = 0; qh < q.size(); ++qh)
                {
                    if (qd[qh] >= 8) continue;
                    for (Vertex nb : fullBoneMeshA->vertex(q[qh]).adjacentVertices())
                    {
                        size_t ni = nb.getIndex();
                        if (!nearLoop[ni]) { nearLoop[ni] = 1; q.push_back(ni); qd.push_back(qd[qh] + 1); }
                    }
                }
            }
        }
        fullBoneGeomA->requireVertexGaussianCurvatures();
        size_t cutVert = 0;
        double bestK = std::numeric_limits<double>::infinity();
        for (Vertex v : fullBoneMeshA->vertices())
        {
            if (!nearLoop[v.getIndex()] && v.degree() >= 5 && v.degree() <= 7)
            {
                const double absK = std::abs(fullBoneGeomA->vertexGaussianCurvatures[v]);
                if (absK < bestK) { bestK = absK; cutVert = v.getIndex(); }
            }
        }

        // Puncture clean 5-ring patch on both full bones (~200-300 vertices removed -> V ~ 10,800, g=22, b=1)
        auto [openA, openGA] = punctureMeshDisks(*fullBoneMeshA, *fullBoneGeomA, {{cutVert, 5}});
        auto [openB, openGB] = punctureMeshDisks(*fullBoneMeshB, *fullBoneGeomB, {{cutVert, 5}});

        CappedMeshData capA = capOpenSurfaceMesh(*openA, *openGA);
        CappedMeshData capB = capOpenSurfaceMesh(*openB, *openGB);

        // Map the 6 anatomical landmarks to nearest non-boundary vertices on openA & openB
        auto nearestOpenVert = [](ManifoldSurfaceMesh& m, const VertexData<Vector3>& pos, const Vector3& q) {
            Vertex bestV = m.vertex(0);
            double bestD2 = std::numeric_limits<double>::infinity();
            for (Vertex v : m.vertices())
            {
                if (v.isBoundary()) continue;
                const double d2 = (pos[v] - q).norm2();
                if (d2 < bestD2) { bestD2 = d2; bestV = v; }
            }
            return bestV;
        };
        std::vector<Landmark> openUserLms;
        for (size_t ov : lmOrigVerts)
        {
            Vertex va = nearestOpenVert(*openA, openGA->vertexPositions,
                                        fullBoneGeomA->vertexPositions[fullBoneMeshA->vertex(ov)]);
            Vertex vb = nearestOpenVert(*openB, openGB->vertexPositions,
                                        fullBoneGeomB->vertexPositions[fullBoneMeshB->vertex(ov)]);
            openUserLms.push_back({
                {SurfacePoint(capA.mesh->vertex(va.getIndex()))},
                {SurfacePoint(capB.mesh->vertex(vb.getIndex()))},
                1.0
            });
        }

        auto loopPerm = matchBoundaryLoops(capA, capB, openUserLms, false);
        auto bndLms = buildBoundaryCurveLandmarks(capA, capB, loopPerm, true, 1.0);
        std::vector<Landmark> allOpenLms = openUserLms;
        allOpenLms.insert(allOpenLms.end(), bndLms.begin(), bndLms.end());

        CoarseToFineOptions c2fOpts;
        c2fOpts.targetCoarseVertices = 1600;
        c2fOpts.bandRings = 0;
        c2fOpts.initMode = InitMode::SPECTRAL;
        c2fOpts.baseCurvature = BaseCurvatureMode::ARAKELOV;
        c2fOpts.doubleWellCoeff = 20.0;
        c2fOpts.verbose = false;

        CoarseToFineResult res = runCoarseToFineMatching(
            *capA.mesh, *capA.geom, *capB.mesh, *capB.geom, allOpenLms, c2fOpts);

        UncapStats uA, uB;
        auto openMapA = uncapCorrespondence(*openA, *openB, *openGB, capA, capB, res.extPosA, &uA);
        auto openMapB = uncapCorrespondence(*openB, *openA, *openGA, capB, capA, res.extPosB, &uB);
        auto tOpen1 = std::chrono::high_resolution_clock::now();
        const double openMs = std::chrono::duration<double, std::milli>(tOpen1 - tOpen0).count();

        openGB->requireMeshLengthScale();
        double bndSum = 0.0;
        size_t bndCnt = 0;
        for (size_t r = 0; r < capA.numBoundaryLoops; ++r)
        {
            const size_t s = loopPerm[r];
            const auto& loopB = capB.boundaryLoopVertices[s];
            for (size_t vIdx : capA.boundaryLoopVertices[r])
            {
                Vector3 mp = openMapA[openA->vertex(vIdx)].interpolate(openGB->vertexPositions);
                double minD = std::numeric_limits<double>::infinity();
                for (size_t i = 0; i < loopB.size(); ++i)
                {
                    Vector3 p0 = openGB->vertexPositions[openB->vertex(loopB[i])];
                    Vector3 p1 = openGB->vertexPositions[openB->vertex(loopB[(i + 1) % loopB.size()])];
                    Vector3 seg = p1 - p0;
                    double t = (seg.norm2() > 1e-20) ? std::clamp(dot(mp - p0, seg) / seg.norm2(), 0.0, 1.0) : 0.0;
                    minD = std::min(minD, (mp - (p0 + t * seg)).norm());
                }
                bndSum += minD;
                ++bndCnt;
            }
        }
        const double bndAlignMeanH = (bndSum / std::max<size_t>(1, bndCnt)) / std::max(1e-12, openGB->meshLengthScale);

        VertexPositionGeometry uOA(*openA, openGA->vertexPositions);
        VertexPositionGeometry uOB(*openB, openGB->vertexPositions);
        normalizeUnitArea(*openA, uOA);
        normalizeUnitArea(*openB, uOB);
        size_t invOA = 0, invOB = 0;
        double sdOA = computeSymmetricDirichletAndInversions(*openA, uOA, *openB, uOB, openMapA, invOA);
        double sdOB = computeSymmetricDirichletAndInversions(*openB, uOB, *openA, uOA, openMapB, invOB);

        const bool ok2b5 = (capA.numBoundaryLoops == 1) && (capB.numBoundaryLoops == 1) &&
                           (capA.mesh->genus() == 22) && (capB.mesh->genus() == 22) &&
                           (uA.missing == 0) && (uB.missing == 0) &&
                           (bndAlignMeanH < 0.75) &&
                           (invOA * 1000 < openA->nFaces() * 5) &&
                           (invOB * 1000 < openB->nFaces() * 5) &&
                           (res.stats.peakRssMB < 1500.0);
        allPass = allPass && ok2b5;

        std::cout << "[P2B.5] Full-Res Open-Cut Bone (g=22, b=1, V=" << openA->nVertices()
                  << " vs " << openB->nVertices() << "): " << (ok2b5 ? "PASS" : "FAIL")
                  << " | uncap(dir=" << uA.mappedDirectly << ",clamp=" << uA.clampedFromCap
                  << ",miss=" << uA.missing << ")"
                  << " | bndAlign=" << std::fixed << std::setprecision(3) << bndAlignMeanH << "h"
                  << " | symDir=" << std::setprecision(4) << 0.5 * (sdOA + sdOB)
                  << " | invF=" << invOA << "/" << openA->nFaces()
                  << "," << invOB << "/" << openB->nFaces()
                  << " | Phi_ok=" << (res.finePhiExact ? "YES" : "NO")
                  << " | t=" << std::setprecision(0) << openMs << "ms"
                  << " | PeakRSS=" << std::setprecision(1) << res.stats.peakRssMB << "MB" << std::endl;
    }

    std::cout << "PHASE 2B OVERALL: " << (allPass ? "PASS" : "FAIL") << std::endl;
    return allPass;
}

// ============================================================================
// PHASE 3: End-to-End Deformetrica Alternative v1 (Full-Auto, Open Fix,
//          Curve/Slicer I/O, Pre-Flight, Cohort Atlas, SSM/PCA, Morph & CLI)
// ============================================================================
static bool runPhase3(const std::string& argv0)
{
    std::cout << "\n============================================================" << std::endl;
    std::cout << "PHASE 3: End-to-End Atlas, SSM/PCA, Morphing & Full-Auto v1" << std::endl;
    std::cout << "============================================================" << std::endl;

    bool allPass = true;
    const char* external = std::getenv("IMS_BONES_DIR");
    if (!external || !*external)
    {
        std::cerr << "This stage needs the optional fitted-mesh fixtures. Set IMS_BONES_DIR." << std::endl;
        return false;
    }
    const std::string bonesDir = external;
    const std::string bonePathA = bonesDir + "/BONE model (fitted).vtk";
    const std::string bonePathB = bonesDir + "/BONE model (fitted) 2.vtk";

    auto [fullBoneMeshA, fullBoneGeomA] = readManifoldSurfaceMeshAuto(bonePathA);
    auto [fullBoneMeshB, fullBoneGeomB] = readManifoldSurfaceMeshAuto(bonePathB);
    fullBoneGeomA->requireMeshLengthScale();
    fullBoneGeomB->requireMeshLengthScale();
    const double fineHB_mm = fullBoneGeomB->meshLengthScale;

    Vector3 bmin{1e30, 1e30, 1e30}, bmax{-1e30, -1e30, -1e30};
    for (Vertex v : fullBoneMeshB->vertices())
    {
        Vector3 p = fullBoneGeomB->vertexPositions[v];
        bmin.x = std::min(bmin.x, p.x); bmin.y = std::min(bmin.y, p.y); bmin.z = std::min(bmin.z, p.z);
        bmax.x = std::max(bmax.x, p.x); bmax.y = std::max(bmax.y, p.y); bmax.z = std::max(bmax.z, p.z);
    }
    const double boneDiagMM = (bmax - bmin).norm();

    // 6 deterministic anatomical landmarks (for [P3.1a] open-cut consistency with [P2B.5])
    std::vector<size_t> lmOrigVerts;
    {
        const size_t nOrig = fullBoneMeshA->nVertices();
        size_t firstV = 0;
        double bestProj = -1e30;
        for (size_t i = 0; i < nOrig; ++i)
        {
            Vector3 p = fullBoneGeomA->vertexPositions[fullBoneMeshA->vertex(i)];
            double proj = p.x + 0.7 * p.y + 0.5 * p.z;
            if (proj > bestProj) { bestProj = proj; firstV = i; }
        }
        lmOrigVerts.push_back(firstV);
        std::vector<double> minD2(nOrig, std::numeric_limits<double>::infinity());
        for (int k = 1; k < 6; ++k)
        {
            Vector3 lastP = fullBoneGeomA->vertexPositions[fullBoneMeshA->vertex(lmOrigVerts.back())];
            size_t farV = 0;
            double farD2 = -1.0;
            for (size_t i = 0; i < nOrig; ++i)
            {
                double d2 = (fullBoneGeomA->vertexPositions[fullBoneMeshA->vertex(i)] - lastP).norm2();
                if (d2 < minD2[i]) minD2[i] = d2;
                if (minD2[i] > farD2) { farD2 = minD2[i]; farV = i; }
            }
            lmOrigVerts.push_back(farV);
        }
    }

    // --- [P3.1a] Open-Surface Boundary Clamping Fix Verification ---
    {
        auto t0 = std::chrono::high_resolution_clock::now();
        CohomologyBasis cFullA;
        cFullA.build(*fullBoneMeshA, *fullBoneGeomA);
        std::vector<uint8_t> nearLoop(fullBoneMeshA->nVertices(), 0);
        for (const auto& lp : cFullA.loops)
        {
            if (lp.size() <= 24)
            {
                std::vector<size_t> q;
                for (Halfedge he : lp)
                {
                    size_t vi = he.tailVertex().getIndex();
                    if (!nearLoop[vi]) { nearLoop[vi] = 1; q.push_back(vi); }
                }
                std::vector<int> qd(q.size(), 0);
                for (size_t qh = 0; qh < q.size(); ++qh)
                {
                    if (qd[qh] >= 8) continue;
                    for (Vertex nb : fullBoneMeshA->vertex(q[qh]).adjacentVertices())
                    {
                        size_t ni = nb.getIndex();
                        if (!nearLoop[ni]) { nearLoop[ni] = 1; q.push_back(ni); qd.push_back(qd[qh] + 1); }
                    }
                }
            }
        }
        fullBoneGeomA->requireVertexGaussianCurvatures();
        size_t cutVert = 0;
        double bestK = std::numeric_limits<double>::infinity();
        for (Vertex v : fullBoneMeshA->vertices())
        {
            if (!nearLoop[v.getIndex()] && v.degree() >= 5 && v.degree() <= 7)
            {
                const double absK = std::abs(fullBoneGeomA->vertexGaussianCurvatures[v]);
                if (absK < bestK) { bestK = absK; cutVert = v.getIndex(); }
            }
        }

        auto [openA, openGA] = punctureMeshDisks(*fullBoneMeshA, *fullBoneGeomA, {{cutVert, 5}});
        auto [openB, openGB] = punctureMeshDisks(*fullBoneMeshB, *fullBoneGeomB, {{cutVert, 5}});

        CappedMeshData capA = capOpenSurfaceMesh(*openA, *openGA);
        CappedMeshData capB = capOpenSurfaceMesh(*openB, *openGB);

        auto nearestOpenVert = [](ManifoldSurfaceMesh& m, const VertexData<Vector3>& pos, const Vector3& q) {
            Vertex bestV = m.vertex(0);
            double bestD2 = std::numeric_limits<double>::infinity();
            for (Vertex v : m.vertices())
            {
                if (v.isBoundary()) continue;
                const double d2 = (pos[v] - q).norm2();
                if (d2 < bestD2) { bestD2 = d2; bestV = v; }
            }
            return bestV;
        };
        std::vector<Landmark> openUserLms;
        for (size_t ov : lmOrigVerts)
        {
            Vertex va = nearestOpenVert(*openA, openGA->vertexPositions,
                                        fullBoneGeomA->vertexPositions[fullBoneMeshA->vertex(ov)]);
            Vertex vb = nearestOpenVert(*openB, openGB->vertexPositions,
                                        fullBoneGeomB->vertexPositions[fullBoneMeshB->vertex(ov)]);
            openUserLms.push_back({{SurfacePoint(capA.mesh->vertex(va.getIndex()))},
                                   {SurfacePoint(capB.mesh->vertex(vb.getIndex()))}, 1.0});
        }
        auto loopPerm = matchBoundaryLoops(capA, capB, openUserLms, false);
        auto bndLms = buildBoundaryCurveLandmarks(capA, capB, loopPerm, true, 1.0);
        std::vector<Landmark> allOpenLms = openUserLms;
        allOpenLms.insert(allOpenLms.end(), bndLms.begin(), bndLms.end());

        CoarseToFineOptions c2fOpts;
        c2fOpts.targetCoarseVertices = 1600;
        c2fOpts.bandRings = 0;
        c2fOpts.initMode = InitMode::AUTO;
        c2fOpts.baseCurvature = BaseCurvatureMode::ARAKELOV;
        c2fOpts.doubleWellCoeff = 20.0;
        c2fOpts.verbose = false;

        CoarseToFineResult res = runCoarseToFineMatching(
            *capA.mesh, *capA.geom, *capB.mesh, *capB.geom, allOpenLms, c2fOpts);

        UncapStats uA, uB;
        auto openMapA = uncapCorrespondence(*openA, *openB, *openGB, capA, capB, res.extPosA, &uA);
        auto openMapB = uncapCorrespondence(*openB, *openA, *openGA, capB, capA, res.extPosB, &uB);
        auto t1 = std::chrono::high_resolution_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        openGB->requireMeshLengthScale();
        double bndSum = 0.0;
        size_t bndCnt = 0;
        for (size_t r = 0; r < capA.numBoundaryLoops; ++r)
        {
            const auto& loopB = capB.boundaryLoopVertices[loopPerm[r]];
            for (size_t vIdx : capA.boundaryLoopVertices[r])
            {
                Vector3 mp = openMapA[openA->vertex(vIdx)].interpolate(openGB->vertexPositions);
                double minD = std::numeric_limits<double>::infinity();
                for (size_t i = 0; i < loopB.size(); ++i)
                {
                    Vector3 p0 = openGB->vertexPositions[openB->vertex(loopB[i])];
                    Vector3 p1 = openGB->vertexPositions[openB->vertex(loopB[(i + 1) % loopB.size()])];
                    Vector3 seg = p1 - p0;
                    double t = (seg.norm2() > 1e-20) ? std::clamp(dot(mp - p0, seg) / seg.norm2(), 0.0, 1.0) : 0.0;
                    minD = std::min(minD, (mp - (p0 + t * seg)).norm());
                }
                bndSum += minD;
                ++bndCnt;
            }
        }
        const double bndAlignMeanH = (bndSum / std::max<size_t>(1, bndCnt)) / std::max(1e-12, openGB->meshLengthScale);

        VertexPositionGeometry uOA(*openA, openGA->vertexPositions);
        VertexPositionGeometry uOB(*openB, openGB->vertexPositions);
        normalizeUnitArea(*openA, uOA);
        normalizeUnitArea(*openB, uOB);
        size_t invOA = 0, invOB = 0;
        double sdOA = computeSymmetricDirichletAndInversions(*openA, uOA, *openB, uOB, openMapA, invOA);
        double sdOB = computeSymmetricDirichletAndInversions(*openB, uOB, *openA, uOA, openMapB, invOB);
        const double sdAvg = 0.5 * (sdOA + sdOB);

        const bool ok31a = (uA.missing == 0) && (uB.missing == 0) &&
                           (bndAlignMeanH < 0.5) &&
                           (invOA * 10000 < openA->nFaces() * 25) &&
                           (invOB * 10000 < openB->nFaces() * 25) &&
                           (sdAvg < 4.5);
        allPass = allPass && ok31a;

        std::cout << "[P3.1a] Open-Boundary Clamping Fix (g=22, b=1, V=" << openA->nVertices()
                  << "): " << (ok31a ? "PASS" : "FAIL")
                  << " | uncap(dir=" << uA.mappedDirectly << ",clamp=" << uA.clampedFromCap
                  << ",miss=" << uA.missing << ")"
                  << " | bndAlign=" << std::fixed << std::setprecision(3) << bndAlignMeanH << "h"
                  << " | symDir=" << std::setprecision(4) << sdAvg
                  << " | invF=" << invOA << "/" << openA->nFaces()
                  << "," << invOB << "/" << openB->nFaces()
                  << " | t=" << std::setprecision(0) << ms << "ms" << std::endl;
    }
    releaseUnusedHeapPages();

    // --- [P3.1b] Full-Auto (0-Landmark) Real Full-Res g=22 Bones (V=11,086 vs 11,086) ---
    {
        const size_t nOrigV = fullBoneMeshB->nVertices();
        const size_t nOrigF = fullBoneMeshB->nFaces();
        std::vector<size_t> origToShuf(nOrigV), shufToOrig(nOrigV);
        std::iota(shufToOrig.begin(), shufToOrig.end(), 0);
        std::mt19937 permRng(3031);
        std::shuffle(shufToOrig.begin(), shufToOrig.end(), permRng);
        for (size_t s = 0; s < nOrigV; ++s) origToShuf[shufToOrig[s]] = s;

        std::vector<Vector3> shufVertsTrans(nOrigV), shufVertsNative(nOrigV);
        for (size_t s = 0; s < nOrigV; ++s)
        {
            const Vector3 pNat = fullBoneGeomB->vertexPositions[fullBoneMeshB->vertex(shufToOrig[s])];
            shufVertsNative[s] = pNat;
            shufVertsTrans[s] = 1.15 * rotateXYZ(pNat, 0.85, -0.72, 0.68) + Vector3{120.0, -85.0, 60.0};
        }
        auto origFacesB = fullBoneMeshB->getFaceVertexList();
        std::vector<std::vector<size_t>> shufFacesB;
        shufFacesB.reserve(nOrigF);
        for (const auto& f : origFacesB)
            shufFacesB.push_back({origToShuf[f[0]], origToShuf[f[1]], origToShuf[f[2]]});
        std::shuffle(shufFacesB.begin(), shufFacesB.end(), permRng);

        auto [shufMeshB, shufGeomB] = makeManifoldSurfaceMeshAndGeometry(shufFacesB, shufVertsTrans);
        VertexData<Vector3> nativePosOnShufB(*shufMeshB);
        for (size_t s = 0; s < nOrigV; ++s) nativePosOnShufB[shufMeshB->vertex(s)] = shufVertsNative[s];

        CoarseToFineOptions c2fOpts;
        c2fOpts.targetCoarseVertices = 1600;
        c2fOpts.bandRings = 0;
        c2fOpts.initMode = InitMode::AUTO;
        c2fOpts.baseCurvature = BaseCurvatureMode::ARAKELOV;
        c2fOpts.doubleWellCoeff = 20.0;
        c2fOpts.verbose = false;

        // ZERO landmarks!
        CoarseToFineResult res = runCoarseToFineMatching(
            *fullBoneMeshA, *fullBoneGeomA, *shufMeshB, *shufGeomB, {}, c2fOpts);

        // Also compute upsampled pre-GL GT error for diagnostics
        double upGtMeanMM = 0.0;
        {
            double sUp = 0.0;
            size_t cUp = 0;
            for (size_t i = 0; i < nOrigV; ++i)
            {
                Vertex vA = fullBoneMeshA->vertex(i);
                if (res.upsampledExtPosA[vA] == SurfacePoint()) continue;
                Vector3 pUp = res.upsampledExtPosA[vA].interpolate(nativePosOnShufB);
                Vector3 pGT = fullBoneGeomB->vertexPositions[fullBoneMeshB->vertex(i)];
                sUp += (pUp - pGT).norm();
                ++cUp;
            }
            upGtMeanMM = (cUp > 0) ? (sUp / static_cast<double>(cUp)) : 1e9;
        }

        bool gtPhiExact = false;
        {
            IntegerCoordinatesIntrinsicTriangulation iA(*fullBoneMeshA, *fullBoneGeomA, 1e-3);
            IntegerCoordinatesIntrinsicTriangulation iB(*shufMeshB, *shufGeomB, 1e-3);
            iA.requireFaceAreas(); iB.requireFaceAreas();
            iA.inputEdgeLengths *= std::sqrt(1.0 / iA.faceAreas.raw().sum());
            iB.inputEdgeLengths *= std::sqrt(1.0 / iB.faceAreas.raw().sum());
            iA.flipToDelaunay(); iB.flipToDelaunay();
            iA.refreshQuantities(); iB.refreshQuantities();

            CohomologyBasis cA, cB;
            cA.build(*iA.intrinsicMesh, iA);
            cB.build(*iB.intrinsicMesh, iB);

            VertexData<Vertex> gtMapAB(*iA.intrinsicMesh), gtMapBA(*iB.intrinsicMesh);
            for (size_t ov = 0; ov < nOrigV; ++ov)
            {
                gtMapAB[iA.intrinsicMesh->vertex(ov)] = iB.intrinsicMesh->vertex(origToShuf[ov]);
                gtMapBA[iB.intrinsicMesh->vertex(origToShuf[ov])] = iA.intrinsicMesh->vertex(ov);
            }
            auto gtPhiRes = CohomologyBasis::inferHomologyMapConsensus(
                *iA.intrinsicMesh, iA, cA, *iB.intrinsicMesh, iB, cB, gtMapAB, gtMapBA);
            gtPhiExact = gtPhiRes.symplecticAtoB && (res.finePhi == gtPhiRes.PhiAtoB);
        }

        std::vector<double> gtErrsMM;
        gtErrsMM.reserve(nOrigV);
        for (size_t i = 0; i < nOrigV; ++i)
        {
            Vertex vA = fullBoneMeshA->vertex(i);
            if (res.extPosA[vA] == SurfacePoint()) continue;
            Vector3 pMapped = res.extPosA[vA].interpolate(nativePosOnShufB);
            Vector3 pGT = fullBoneGeomB->vertexPositions[fullBoneMeshB->vertex(i)];
            gtErrsMM.push_back((pMapped - pGT).norm());
        }
        std::sort(gtErrsMM.begin(), gtErrsMM.end());
        const double gtMeanMM = gtErrsMM.empty() ? 1e9 :
            std::accumulate(gtErrsMM.begin(), gtErrsMM.end(), 0.0) / static_cast<double>(gtErrsMM.size());
        const double gtMedMM = gtErrsMM.empty() ? 1e9 : gtErrsMM[gtErrsMM.size() / 2];
        const double gtP95MM = gtErrsMM.empty() ? 1e9 : gtErrsMM[(gtErrsMM.size() * 95) / 100];
        const double gtMaxMM = gtErrsMM.empty() ? 1e9 : gtErrsMM.back();

        VertexPositionGeometry uGeomA(*fullBoneMeshA, fullBoneGeomA->vertexPositions);
        VertexPositionGeometry uGeomB(*shufMeshB, nativePosOnShufB);
        normalizeUnitArea(*fullBoneMeshA, uGeomA);
        normalizeUnitArea(*shufMeshB, uGeomB);
        size_t invA = 0, invB = 0;
        double sdA = computeSymmetricDirichletAndInversions(*fullBoneMeshA, uGeomA, *shufMeshB, uGeomB, res.extPosA, invA);
        double sdB = computeSymmetricDirichletAndInversions(*shufMeshB, uGeomB, *fullBoneMeshA, uGeomA, res.extPosB, invB);
        const double sdAvg = 0.5 * (sdA + sdB);

        const auto& cs = res.stats;
        const auto& es = cs.extractionStats;
        const bool ok31b = gtPhiExact && res.finePhiExact &&
                           (es.uniquePlusOneA == es.nSlicesA) && (es.uniquePlusOneB == es.nSlicesB) &&
                           (es.missingA == 0) && (es.missingB == 0) &&
                           (invA * 10000 < fullBoneMeshA->nFaces() * 25) &&
                           (invB * 10000 < shufMeshB->nFaces() * 25) &&
                           (gtMeanMM < 4.5) && (gtMedMM < 3.0) && (sdAvg < 2.5) &&
                           (cs.peakRssMB < 1500.0);
        allPass = allPass && ok31b;

        std::cout << "[P3.1b] Full-Auto 0-Landmark Real Bones (V=11,086, chosen="
                  << (cs.chosenInitMode == InitMode::PROCRUSTES ? "PROCRUSTES" : "SPECTRAL")
                  << "): " << (ok31b ? "PASS" : "FAIL")
                  << " | gtPhi=" << (gtPhiExact ? "EXACT" : "DIFF")
                  << " | slices=(" << es.uniquePlusOneA << "/" << es.nSlicesA
                  << "," << es.uniquePlusOneB << "/" << es.nSlicesB << ")"
                  << " | GT mean=" << std::fixed << std::setprecision(2) << gtMeanMM
                  << "mm (preGL=" << upGtMeanMM << "mm, " << (100.0 * gtMeanMM / boneDiagMM)
                  << "% diag, " << (gtMeanMM / fineHB_mm) << "h)"
                  << ", med=" << gtMedMM << "mm, p95=" << gtP95MM << "mm, max=" << gtMaxMM << "mm"
                  << " | symDir=" << std::setprecision(4) << sdAvg
                  << " | invF=" << invA << "/" << fullBoneMeshA->nFaces()
                  << "," << invB << "/" << shufMeshB->nFaces()
                  << " | t=" << std::setprecision(0) << cs.totalMs << "ms"
                  << " | PeakRSS=" << std::setprecision(1) << cs.peakRssMB << "MB" << std::endl;
    }
    releaseUnusedHeapPages();

    // --- [P3.2] Curve Landmarks, Slicer Fiducials (.mrk.json, .fcsv), & VTK POINT_DATA Round-Trip ---
    {
        auto deformG2 = [](const Vector3& p) {
            double wL = 1.0 / (1.0 + std::exp(3.0 * p.x));
            return Vector3{
                p.x * (1.0 + 0.08 * wL),
                p.y * (1.0 + 0.12 * wL - 0.06 * (1.0 - wL)) + 0.08 * std::sin(0.8 * p.x),
                p.z * (1.0 + 0.08 * wL - 0.06 * (1.0 - wL))
            };
        };
        auto dA = makeDoubleTorus(16, 12);
        auto dB = makeDoubleTorus(16, 12, 1.0, 0.42, 1.68, 2, 4, deformG2);

        // Select 4 ordered waypoints along a ridge on dA and corresponding vertices on dB
        std::vector<size_t> wpA = {0, 18, 42, 68};
        std::vector<size_t> wpB;
        for (size_t wa : wpA)
        {
            Vector3 q = deformG2(dA.geom->vertexPositions[dA.mesh->vertex(wa)]);
            wpB.push_back(nearestVertexOnMesh(*dB.mesh, *dB.geom, q));
        }

        Landmark curveLm;
        curveLm.pt_A = traceVertexCurveOnMesh(*dA.mesh, *dA.geom, wpA, false);
        curveLm.pt_B = traceVertexCurveOnMesh(*dB.mesh, *dB.geom, wpB, false);
        curveLm.weight = 1.0;

        IntegerCoordinatesIntrinsicTriangulation intrA(*dA.mesh, *dA.geom, 1e-3);
        IntegerCoordinatesIntrinsicTriangulation intrB(*dB.mesh, *dB.geom, 1e-3);
        intrA.requireFaceAreas(); intrB.requireFaceAreas();
        intrA.inputEdgeLengths *= std::sqrt(1.0 / intrA.faceAreas.raw().sum());
        intrB.inputEdgeLengths *= std::sqrt(1.0 / intrB.faceAreas.raw().sum());
        intrA.flipToDelaunay(); intrB.flipToDelaunay();
        intrA.refreshQuantities(); intrB.refreshQuantities();

        MinimalMatchingSolver solver(*intrA.intrinsicMesh, *intrB.intrinsicMesh, intrA, intrB, *dA.geom, *dB.geom);
        solver.options.verbose = false;
        solver.options.doubleWellCoeff = 20.0;
        Landmark intrCurveLm;
        intrCurveLm.weight = 1.0;
        for (const auto& sp : curveLm.pt_A) intrCurveLm.pt_A.emplace_back(intrA.intrinsicMesh->vertex(sp.vertex.getIndex()));
        for (const auto& sp : curveLm.pt_B) intrCurveLm.pt_B.emplace_back(intrB.intrinsicMesh->vertex(sp.vertex.getIndex()));
        solver.setLandmarks({intrCurveLm});
        solver.autoInitialization(dA.geom->vertexPositions, dB.geom->vertexPositions, true);
        for (double e : solver.recommendedEpsilonSchedule()) solver.optimize(e);

        auto [iPosA, iPosB] = solver.extractCorrespondence();
        VertexData<SurfacePoint> extPosA(*dA.mesh);
        for (Vertex v : dA.mesh->vertices())
        {
            SurfacePoint p = iPosA[intrA.intrinsicMesh->vertex(v.getIndex())];
            if (p != SurfacePoint()) extPosA[v] = intrB.equivalentPointOnInput(p);
        }

        // Measure curve-to-curve distance in units of h_B
        dB.geom->requireMeshLengthScale();
        double curveErrSum = 0.0;
        for (const auto& spA : curveLm.pt_A)
        {
            Vector3 mapped = extPosA[spA.vertex].interpolate(dB.geom->vertexPositions);
            double minD = std::numeric_limits<double>::infinity();
            for (const auto& spB : curveLm.pt_B)
            {
                minD = std::min(minD, (mapped - dB.geom->vertexPositions[spB.vertex]).norm());
            }
            curveErrSum += minD;
        }
        const double curveErrH = (curveErrSum / static_cast<double>(curveLm.pt_A.size())) / dB.geom->meshLengthScale;
        size_t invCurve = 0;
        computeSymmetricDirichletAndInversions(*dA.mesh, *dA.geom, *dB.mesh, *dB.geom, extPosA, invCurve);

        // Round-trip tests for .mrk.json (label matching in shuffled order), .fcsv, and VTK POINT_DATA (bin + ascii)
        namespace fs = std::filesystem;
        const fs::path tmpDir = fs::path("/tmp/phase3_io_roundtrip_test");
        fs::create_directories(tmpDir);

        std::vector<NamedFiducial> fidsA, fidsBShuf;
        for (size_t k = 0; k < wpA.size(); ++k)
        {
            const std::string lbl = "AnatPt_" + std::to_string(k);
            fidsA.push_back({lbl, dA.geom->vertexPositions[dA.mesh->vertex(wpA[k])]});
            fidsBShuf.push_back({lbl, dB.geom->vertexPositions[dB.mesh->vertex(wpB[k])]});
        }
        std::reverse(fidsBShuf.begin(), fidsBShuf.end()); // reverse order to verify label-based matching!

        const std::string mrkA = (tmpDir / "a.mrk.json").string();
        const std::string mrkB = (tmpDir / "b.mrk.json").string();
        writeSlicerMrkJson(mrkA, fidsA, "Fiducial");
        writeSlicerMrkJson(mrkB, fidsBShuf, "Fiducial");
        auto lmsMrk = loadLandmarksPairAuto(mrkA, mrkB, *dA.mesh, *dA.geom, *dB.mesh, *dB.geom);
        bool mrkOk = (lmsMrk.size() == wpA.size());
        for (size_t k = 0; k < wpA.size() && mrkOk; ++k)
        {
            mrkOk = mrkOk && (lmsMrk[k].pt_A.front().vertex.getIndex() == wpA[k]) &&
                             (lmsMrk[k].pt_B.front().vertex.getIndex() == wpB[k]);
        }

        const std::string fcsvA = (tmpDir / "a.fcsv").string();
        const std::string fcsvB = (tmpDir / "b.fcsv").string();
        writeSlicerFcsv(fcsvA, fidsA);
        writeSlicerFcsv(fcsvB, fidsBShuf);
        auto lmsFcsv = loadLandmarksPairAuto(fcsvA, fcsvB, *dA.mesh, *dA.geom, *dB.mesh, *dB.geom);
        bool fcsvOk = (lmsFcsv.size() == wpA.size());
        for (size_t k = 0; k < wpA.size() && fcsvOk; ++k)
        {
            fcsvOk = fcsvOk && (lmsFcsv[k].pt_A.front().vertex.getIndex() == wpA[k]) &&
                               (lmsFcsv[k].pt_B.front().vertex.getIndex() == wpB[k]);
        }

        // VTK POINT_DATA binary & ASCII round-trip
        VTKPointData pdOut;
        VTKScalarField s1{"variance_mm2", std::vector<double>(dA.mesh->nVertices())};
        VTKScalarField s2{"rms_disp_mm", std::vector<double>(dA.mesh->nVertices())};
        VTKVectorField v1{"displacement_vec", std::vector<Vector3>(dA.mesh->nVertices())};
        for (size_t i = 0; i < dA.mesh->nVertices(); ++i)
        {
            s1.values[i] = 0.25 * std::sin(0.1 * static_cast<double>(i)) + 1.5;
            s2.values[i] = 0.01 * static_cast<double>(i);
            v1.values[i] = Vector3{0.1 * std::cos(0.05 * i), -0.2 * std::sin(0.07 * i), 0.3};
        }
        pdOut.scalars.push_back(s1);
        pdOut.scalars.push_back(s2);
        pdOut.vectors.push_back(v1);

        double maxVtkDiffBin = 0.0, maxVtkDiffAsc = 0.0;
        for (bool isBin : {true, false})
        {
            const std::string p = (tmpDir / (isBin ? "pd_bin.vtk" : "pd_asc.vtk")).string();
            writeVTKSurfaceMesh(*dA.mesh, *dA.geom, p, isBin, false, "roundtrip test", &pdOut);
            auto [rm, rg] = readVTKManifoldSurfaceMesh(p);
            VTKPointData pdIn = readVTKPointData(p);
            double maxErr = (rm->nVertices() == dA.mesh->nVertices() &&
                             pdIn.scalars.size() == 2 && pdIn.vectors.size() == 1) ? 0.0 : 1e9;
            if (maxErr == 0.0)
            {
                for (size_t i = 0; i < dA.mesh->nVertices(); ++i)
                {
                    maxErr = std::max(maxErr, std::abs(pdIn.scalars[0].values[i] - s1.values[i]));
                    maxErr = std::max(maxErr, std::abs(pdIn.scalars[1].values[i] - s2.values[i]));
                    maxErr = std::max(maxErr, (pdIn.vectors[0].values[i] - v1.values[i]).norm());
                }
            }
            if (isBin) maxVtkDiffBin = maxErr;
            else maxVtkDiffAsc = maxErr;
        }
        fs::remove_all(tmpDir);

        const bool ok32 = (curveLm.pt_A.size() >= 4) && (curveErrH < 0.5) && (invCurve == 0) &&
                          mrkOk && fcsvOk && (maxVtkDiffBin < 1e-5) && (maxVtkDiffAsc < 1e-5);
        allPass = allPass && ok32;

        std::cout << "[P3.2] Curve Landmarks + Slicer (.mrk.json/.fcsv) + VTK POINT_DATA: "
                  << (ok32 ? "PASS" : "FAIL")
                  << " | curveLen=" << curveLm.pt_A.size() << "->" << curveLm.pt_B.size()
                  << ", curveErr=" << std::fixed << std::setprecision(3) << curveErrH << "h, invF=" << invCurve
                  << " | mrk=" << (mrkOk ? "OK" : "FAIL") << ", fcsv=" << (fcsvOk ? "OK" : "FAIL")
                  << " | vtkErr(bin=" << std::scientific << std::setprecision(2) << maxVtkDiffBin
                  << ", asc=" << maxVtkDiffAsc << ")" << std::endl;
    }

    // --- [P3.3] Topology Pre-Flight Diagnostic & Mismatch Detection ---
    {
        // Attach a detached 4-vertex tetrahedron island to a copy of fullBoneA
        std::vector<Vector3> vertsWithIsland(fullBoneMeshA->nVertices());
        for (Vertex v : fullBoneMeshA->vertices()) vertsWithIsland[v.getIndex()] = fullBoneGeomA->vertexPositions[v];
        auto facesWithIsland = fullBoneMeshA->getFaceVertexList();
        const size_t baseV = vertsWithIsland.size();
        vertsWithIsland.push_back(Vector3{500.0, 500.0, 500.0});
        vertsWithIsland.push_back(Vector3{505.0, 500.0, 500.0});
        vertsWithIsland.push_back(Vector3{500.0, 505.0, 500.0});
        vertsWithIsland.push_back(Vector3{500.0, 500.0, 505.0});
        facesWithIsland.push_back({baseV + 0, baseV + 2, baseV + 1});
        facesWithIsland.push_back({baseV + 0, baseV + 1, baseV + 3});
        facesWithIsland.push_back({baseV + 1, baseV + 2, baseV + 3});
        facesWithIsland.push_back({baseV + 2, baseV + 0, baseV + 3});

        auto [islMesh, islGeom] = makeManifoldSurfaceMeshAndGeometry(facesWithIsland, vertsWithIsland);
        auto repBefore = inspectMeshTopology(*islMesh, *islGeom, "bone_with_island", true);
        auto cleanRes = keepLargestConnectedComponent(islMesh, islGeom);
        auto repAfter = inspectMeshTopology(*islMesh, *islGeom, "bone_cleaned", true);

        // Genus mismatch test (g=22 vs g=1 torus)
        auto torus1 = makeTorus(16, 12);
        auto repTorus = inspectMeshTopology(*torus1.mesh, *torus1.geom, "torus_g1", true);
        auto chkGenus = validateCohortTopology({repAfter, repTorus});

        // Boundary mismatch test (b=0 closed vs b=1 open-cut)
        auto [openBone1, openBoneG1] = punctureMeshDisks(*fullBoneMeshA, *fullBoneGeomA, {{0, 2}});
        auto repOpen = inspectMeshTopology(*openBone1, *openBoneG1, "bone_open_b1", false);
        auto chkBnd = validateCohortTopology({repAfter, repOpen});

        const bool ok33 = (repBefore.nComponents == 2) && cleanRes.modified &&
                          (cleanRes.removedVertices == 4) && (cleanRes.removedFaces == 4) &&
                          (repAfter.nComponents == 1) && (repAfter.genus == 22) &&
                          (repAfter.nVertices == fullBoneMeshA->nVertices()) &&
                          !repAfter.shortestLoops.empty() &&
                          !chkGenus.compatible && !chkGenus.mismatchedIndices.empty() &&
                          !chkBnd.compatible && !chkBnd.mismatchedIndices.empty();
        allPass = allPass && ok33;

        std::cout << "[P3.3] Topology Pre-Flight & Island Cleanup: " << (ok33 ? "PASS" : "FAIL")
                  << " | C=" << repBefore.nComponents << "->" << repAfter.nComponents
                  << " (removed V=" << cleanRes.removedVertices << ",F=" << cleanRes.removedFaces << ")"
                  << ", g=" << repAfter.genus << ", minLoop=" << std::fixed << std::setprecision(1)
                  << (repAfter.shortestLoops.empty() ? 0.0 : repAfter.shortestLoops.front().length) << "mm"
                  << " | genusMismatch=" << (!chkGenus.compatible ? "DETECTED" : "MISSED")
                  << " | bndMismatch=" << (!chkBnd.compatible ? "DETECTED" : "MISSED") << std::endl;
    }

    // --- [P3.4a] 6-Subject Synthetic g=22 Pelvis Cohort Atlas + PCA + LOO + Out-of-Sample Projection ---
    {
        auto t34a0 = std::chrono::high_resolution_clock::now();
        // Build centered normalized coordinate helper on fullBoneMeshA
        const size_t nFullV = fullBoneMeshA->nVertices();
        Vector3 muBase{0.0, 0.0, 0.0};
        for (Vertex v : fullBoneMeshA->vertices()) muBase += fullBoneGeomA->vertexPositions[v];
        muBase /= static_cast<double>(nFullV);
        double radSq = 0.0;
        for (Vertex v : fullBoneMeshA->vertices()) radSq += (fullBoneGeomA->vertexPositions[v] - muBase).norm2();
        const double rmsRad = std::sqrt(radSq / static_cast<double>(nFullV));

        auto rawPsi1 = [&](const Vector3& p) -> Vector3 {
            const Vector3 q = (p - muBase) / rmsRad;
            return Vector3{
                q.x * (0.7 + 0.3 * std::sin(1.2 * q.y)),
                0.30 * std::cos(1.1 * q.x) * q.y,
                0.40 * q.x * q.z
            };
        };
        auto rawPsi2 = [&](const Vector3& p) -> Vector3 {
            const Vector3 q = (p - muBase) / rmsRad;
            return Vector3{
                0.30 * std::sin(1.4 * q.z),
                q.y * (0.6 + 0.35 * std::cos(1.1 * q.z)),
                0.55 * std::sin(1.4 * q.x) * q.y
            };
        };

        // Calibrate amplitudes so Mode 1 carries 75% variance (RMS 7.5 mm) and Mode 2 carries 25% (RMS 4.33 mm)
        double rms1 = 0.0, rms2 = 0.0;
        for (Vertex v : fullBoneMeshA->vertices())
        {
            const Vector3 p = fullBoneGeomA->vertexPositions[v];
            rms1 += rawPsi1(p).norm2();
            rms2 += rawPsi2(p).norm2();
        }
        const double amp1 = 7.5 / std::sqrt(rms1 / static_cast<double>(nFullV));
        const double amp2 = (7.5 / std::sqrt(3.0)) / std::sqrt(rms2 / static_cast<double>(nFullV));

        auto deformPoint = [&](const Vector3& p, double c1, double c2) -> Vector3 {
            return p + (c1 * amp1) * rawPsi1(p) + (c2 * amp2) * rawPsi2(p);
        };

        // 6 zero-mean mutually orthogonal (c1, c2) coordinates + independent pose/scale/remeshing
        const double c1Arr[6] = {+1.5, -1.5, +1.0, -1.0, +0.5, -0.5};
        const double c2Arr[6] = {+0.5, +0.5, -1.5, -1.5, +1.0, +1.0};
        const double scales[6] = {0.93, 1.08, 0.97, 1.14, 1.04, 0.91};
        const double rots[6][3] = {
            {0.45, -0.60, 0.35}, {-0.75, 0.50, -0.40}, {0.90, 0.30, -0.80},
            {-0.35, -0.95, 0.65}, {0.60, -0.25, 1.10}, {-0.55, 0.85, 0.25}
        };
        const Vector3 shifts[6] = {
            {45.0, -30.0, 20.0}, {-60.0, 55.0, -35.0}, {80.0, 25.0, -50.0},
            {-40.0, -70.0, 65.0}, {20.0, 90.0, 40.0}, {-85.0, -20.0, -60.0}
        };
        const size_t targetVs[6] = {1580, 1620, 1560, 1640, 1600, 1590};

        auto makeSyntheticSubject = [&](double c1, double c2, double sc,
                                        double rx, double ry, double rz,
                                        const Vector3& sh, size_t tgtV) {
            VertexData<Vector3> defPos(*fullBoneMeshA);
            for (Vertex v : fullBoneMeshA->vertices())
            {
                const Vector3 pd = deformPoint(fullBoneGeomA->vertexPositions[v], c1, c2);
                defPos[v] = sc * rotateXYZ(pd, rx, ry, rz) + sh;
            }
            VertexPositionGeometry defGeom(*fullBoneMeshA, defPos);
            DecimateOptions dOpt;
            dOpt.targetVertices = tgtV;
            dOpt.protectShortHomologyLoops = true;
            dOpt.minLoopVertices = 6;
            dOpt.verbose = false;
            return decimateTopologyPreserving(*fullBoneMeshA, defGeom, dOpt);
        };

        std::vector<std::string> cohortNames;
        std::vector<std::unique_ptr<ManifoldSurfaceMesh>> cohortMeshes;
        std::vector<std::unique_ptr<VertexPositionGeometry>> cohortGeoms;
        std::vector<DecimateResult> decRefs;
        for (int i = 0; i < 6; ++i)
        {
            auto dec = makeSyntheticSubject(c1Arr[i], c2Arr[i], scales[i],
                                            rots[i][0], rots[i][1], rots[i][2], shifts[i], targetVs[i]);
            cohortNames.push_back("pelvis_" + std::to_string(i + 1));
            cohortMeshes.push_back(std::move(dec.mesh));
            cohortGeoms.push_back(std::move(dec.geom));
            decRefs.push_back(std::move(dec));
        }

        // Held-out 7th test pelvis
        auto heldDec = makeSyntheticSubject(+0.85, -0.75, 1.11, 0.72, -0.48, -0.62, Vector3{55.0, -45.0, 30.0}, 1570);

        CohortAtlasOptions aOpts;
        aOpts.outerIterations = 2;
        aOpts.shapeSpace = true;
        aOpts.initMode = InitMode::AUTO;
        aOpts.denseThresholdVertices = 2500;
        aOpts.warmStartBandRings = 5;
        aOpts.computeLOO = true;
        aOpts.verbose = false;

        CohortAtlasResult atlas = runCohortAtlasInMemory(cohortNames, cohortMeshes, cohortGeoms, {}, aOpts);

        // Compute ground-truth undeformed base positions for every vertex of templateMesh using
        // decRefs[initialTemplateIndex]'s exact barycentric provenance on fullBoneMeshA!
        double meanVertErrMM = 1e9;
        double meanSurfaceErrMM = 1e9;
        double meanSurfaceErrH = 1e9;
        double subspaceAlign = 0.0;
        double top2VarRatio = 0.0;
        double loo0 = 0.0, loo2 = 0.0;
        double heldMeanResMM = 1e9;
        bool warmFaster = false;

        if (atlas.success && atlas.templateMesh)
        {
            const int t0 = atlas.initialTemplateIndex;
            const auto& decT = decRefs[static_cast<size_t>(t0)];
            const size_t nVT = atlas.templateMesh->nVertices();

            Eigen::MatrixXd gtBaseV3(static_cast<Eigen::Index>(nVT), 3);
            std::vector<Eigen::MatrixXd> gtShapesV3(6, Eigen::MatrixXd(static_cast<Eigen::Index>(nVT), 3));
            for (size_t v = 0; v < nVT; ++v)
            {
                Face fOrig = fullBoneMeshA->face(decT.origFaceOfDecimatedVertex[v]);
                Halfedge h0 = fOrig.halfedge();
                const Vector3 a = fullBoneGeomA->vertexPositions[h0.tailVertex()];
                const Vector3 b = fullBoneGeomA->vertexPositions[h0.next().tailVertex()];
                const Vector3 c = fullBoneGeomA->vertexPositions[h0.next().next().tailVertex()];
                const Vector3& bc = decT.origBaryOfDecimatedVertex[v];
                const Vector3 pBase = bc.x * a + bc.y * b + bc.z * c;
                gtBaseV3.row(static_cast<Eigen::Index>(v)) = Eigen::RowVector3d(pBase.x, pBase.y, pBase.z);
                for (int i = 0; i < 6; ++i)
                {
                    const Vector3 pi = deformPoint(pBase, c1Arr[i], c2Arr[i]);
                    gtShapesV3[static_cast<size_t>(i)].row(static_cast<Eigen::Index>(v)) = Eigen::RowVector3d(pi.x, pi.y, pi.z);
                }
            }

            // Fréchet mean RMS error vs true undeformed base surface (Procrustes-aligned in Shape Space)
            Eigen::MatrixXd meanAlignedToBase;
            auto xfMean = alignProcrustesToReference(atlas.shapeModel.meanShape, gtBaseV3, true, &meanAlignedToBase);
            meanVertErrMM = xfMean.rmsError;

            // Surface-to-surface RMS distance from aligned Fréchet mean vertices to true undeformed base pelvis
            double surfSq = 0.0;
            for (size_t v = 0; v < nVT; ++v)
            {
                const Vector3 q{meanAlignedToBase(static_cast<Eigen::Index>(v), 0),
                                meanAlignedToBase(static_cast<Eigen::Index>(v), 1),
                                meanAlignedToBase(static_cast<Eigen::Index>(v), 2)};
                double minD2 = std::numeric_limits<double>::infinity();
                for (Vertex fv : fullBoneMeshA->vertices())
                {
                    const double d2 = (fullBoneGeomA->vertexPositions[fv] - q).norm2();
                    if (d2 < minD2) minD2 = d2;
                }
                surfSq += minD2;
            }
            meanSurfaceErrMM = std::sqrt(surfSq / static_cast<double>(nVT));
            atlas.templateGeom->requireMeshLengthScale();
            meanSurfaceErrH = meanSurfaceErrMM / std::max(1e-12, atlas.templateGeom->meshLengthScale);

            // Exact GT 2D PCA subspace aligned into atlas.shapeModel's exact rotation frame
            GPAResult gtGPA = runGeneralizedProcrustes(gtShapesV3, true);
            // Align gtGPA's aligned shapes into atlas.shapeModel.meanShape's exact coordinate frame
            auto xfGtToAtlas = alignProcrustesToReference(gtGPA.meanShape, atlas.shapeModel.meanShape, true);
            for (auto& Xg : gtGPA.alignedShapes)
            {
                Xg = (xfGtToAtlas.scale * (Xg * xfGtToAtlas.rotation.transpose())).rowwise() +
                     xfGtToAtlas.translation.transpose();
            }
            ShapeModel gtModel = buildShapeModel(gtGPA.alignedShapes, cohortNames, true, gtGPA.referenceScale, false);

            if (atlas.shapeModel.nModes >= 2 && gtModel.nModes >= 2)
            {
                top2VarRatio = atlas.shapeModel.cumulativeRatio(1);
                Eigen::Matrix2d M = gtModel.modes.leftCols(2).transpose() * atlas.shapeModel.modes.leftCols(2);
                Eigen::JacobiSVD<Eigen::Matrix2d> svd(M);
                subspaceAlign = 0.5 * (svd.singularValues()(0) + svd.singularValues()(1));
            }

            if (atlas.shapeModel.looGeneralization.size() >= 3)
            {
                loo0 = atlas.shapeModel.looGeneralization[0].meanError;
                loo2 = atlas.shapeModel.looGeneralization[2].meanError;
            }

            warmFaster = (atlas.iterWallMs.size() >= 2 && atlas.iterWallMs[1] < atlas.iterWallMs[0]);

            // Out-of-sample projection of held-out 7th pelvis
            auto projRes = projectSubjectOntoAtlasInMemory(
                *atlas.templateMesh, *atlas.templateGeom, atlas.shapeModel,
                *heldDec.mesh, *heldDec.geom, "held_out_7", {}, aOpts);
            if (projRes.success)
            {
                heldMeanResMM = projRes.projection.meanResidualMM;
            }
        }

        auto t34a1 = std::chrono::high_resolution_clock::now();
        const double wall34a = std::chrono::duration<double, std::milli>(t34a1 - t34a0).count();
        const double rss34a = getProcessPeakRssMB();

        const bool ok34a = atlas.success && warmFaster &&
                           (meanSurfaceErrMM < 3.5) && (meanSurfaceErrH < 0.35) &&
                           (top2VarRatio > 0.90) && (subspaceAlign > 0.90) &&
                           (heldMeanResMM < 3.5) && (rss34a < 1500.0);
        allPass = allPass && ok34a;

        std::cout << "[P3.4a] 6-Subject g=22 Cohort Atlas + PCA + LOO + Projection: "
                  << (ok34a ? "PASS" : "FAIL")
                  << " | iters=" << atlas.completedOuterIterations
                  << " (t1=" << std::fixed << std::setprecision(0)
                  << (atlas.iterWallMs.size() > 0 ? atlas.iterWallMs[0] : 0.0)
                  << "ms, t2=" << (atlas.iterWallMs.size() > 1 ? atlas.iterWallMs[1] : 0.0) << "ms)"
                  << " | meanSurfRMS=" << std::setprecision(2) << meanSurfaceErrMM << "mm (" << meanSurfaceErrH << "h, v2v=" << meanVertErrMM << "mm)"
                  << " | top2Var=" << std::setprecision(1) << (100.0 * top2VarRatio) << "%"
                  << " | subAlign=" << std::setprecision(3) << subspaceAlign
                  << " | LOO(0->2)=" << std::setprecision(2) << loo0 << "->" << loo2 << "mm"
                  << " | heldOutRes=" << heldMeanResMM << "mm"
                  << " | total=" << std::setprecision(0) << wall34a << "ms"
                  << " | PeakRSS=" << std::setprecision(1) << rss34a << "MB" << std::endl;
    }
    releaseUnusedHeapPages();

    // --- [P3.4b] Full-Resolution Real V=11,086, g=22 2-Subject bones/ Atlas + Linear/ARAP Morph + Slicer Export ---
    {
        const size_t nOrigV = fullBoneMeshB->nVertices();
        const size_t nOrigF = fullBoneMeshB->nFaces();
        std::vector<size_t> origToShuf(nOrigV), shufToOrig(nOrigV);
        std::iota(shufToOrig.begin(), shufToOrig.end(), 0);
        std::mt19937 permRng(3402);
        std::shuffle(shufToOrig.begin(), shufToOrig.end(), permRng);
        for (size_t s = 0; s < nOrigV; ++s) origToShuf[shufToOrig[s]] = s;

        std::vector<Vector3> shufVertsTrans(nOrigV), shufVertsNative(nOrigV);
        for (size_t s = 0; s < nOrigV; ++s)
        {
            const Vector3 pNat = fullBoneGeomB->vertexPositions[fullBoneMeshB->vertex(shufToOrig[s])];
            shufVertsNative[s] = pNat;
            shufVertsTrans[s] = 1.12 * rotateXYZ(pNat, -0.62, 0.78, -0.45) + Vector3{-90.0, 65.0, -40.0};
        }
        auto origFacesB = fullBoneMeshB->getFaceVertexList();
        std::vector<std::vector<size_t>> shufFacesB;
        shufFacesB.reserve(nOrigF);
        for (const auto& f : origFacesB)
            shufFacesB.push_back({origToShuf[f[0]], origToShuf[f[1]], origToShuf[f[2]]});
        std::shuffle(shufFacesB.begin(), shufFacesB.end(), permRng);

        auto [bone1CopyM, bone1CopyG] = makeManifoldSurfaceMeshAndGeometry(
            fullBoneMeshA->getFaceVertexList(),
            [&]() {
                std::vector<Vector3> v(fullBoneMeshA->nVertices());
                for (Vertex vert : fullBoneMeshA->vertices()) v[vert.getIndex()] = fullBoneGeomA->vertexPositions[vert];
                return v;
            }());
        auto [bone2ShufM, bone2ShufG] = makeManifoldSurfaceMeshAndGeometry(shufFacesB, shufVertsTrans);

        std::vector<std::string> bNames = {"bone_1", "bone_2"};
        std::vector<std::unique_ptr<ManifoldSurfaceMesh>> bMeshes;
        std::vector<std::unique_ptr<VertexPositionGeometry>> bGeoms;
        bMeshes.push_back(std::move(bone1CopyM));
        bMeshes.push_back(std::move(bone2ShufM));
        bGeoms.push_back(std::move(bone1CopyG));
        bGeoms.push_back(std::move(bone2ShufG));

        CohortAtlasOptions fullOpts;
        fullOpts.outerIterations = 2;
        fullOpts.shapeSpace = true;
        fullOpts.initMode = InitMode::AUTO;
        fullOpts.targetCoarseVertices = 1600;
        fullOpts.warmStartBandRings = 5;
        fullOpts.exportPcaModes = 1;
        fullOpts.verbose = false;

        CohortAtlasResult fullAtlas = runCohortAtlasInMemory(bNames, bMeshes, bGeoms, {}, fullOpts);

        // Compute exact GT correspondence accuracy of bone_2 resampled on bone_1 template connectivity
        double gtMeanMM = 1e9;
        size_t maxMorphInvLin = 0, maxMorphInvArap = 0;
        double arapEndErr = 1e9;
        bool exportOk = false;

        namespace fs = std::filesystem;
        const fs::path tmpAtlasDir = fs::path("/tmp/phase3_full_atlas_test");

        if (fullAtlas.success && fullAtlas.templateMesh && fullAtlas.resampledRawShapes.size() == 2)
        {
            // Undo Bone 2's known rigid/scale transform on resampledRawShapes[1] to compare in native Bone 2 space
            Eigen::MatrixXd gtBone2V3 = positionsToMatrix(*fullBoneMeshB, fullBoneGeomB->vertexPositions);
            Eigen::MatrixXd resamp2Aligned;
            alignProcrustesToReference(fullAtlas.resampledRawShapes[1], gtBone2V3, true, &resamp2Aligned);
            double sumGT = 0.0;
            for (size_t i = 0; i < nOrigV; ++i)
            {
                sumGT += (resamp2Aligned.row(static_cast<Eigen::Index>(i)) -
                          gtBone2V3.row(static_cast<Eigen::Index>(i))).norm();
            }
            gtMeanMM = sumGT / static_cast<double>(nOrigV);

            // Export full Slicer bundle and verify atlas_template.vtk + POINT_DATA
            exportOk = exportCohortAtlasBundle(fullAtlas, tmpAtlasDir.string(), fullOpts);
            if (exportOk)
            {
                auto [tm, tg] = readVTKManifoldSurfaceMesh((tmpAtlasDir / "atlas_template.vtk").string());
                auto tpd = readVTKPointData((tmpAtlasDir / "atlas_template.vtk").string());
                exportOk = (tm->nVertices() == 11086) && (tm->genus() == 22) && (tpd.scalars.size() >= 2);
            }

            // Linear & ARAP 5-frame morph verification (compare each triangle's normal against the
            // interpolated reference normal (1-t)*n0 + t*n1 so natural anatomical curvature change
            // between Bone 1 and Bone 2 is not miscounted as a triangle fold!)
            SurfaceMorpher morpher;
            morpher.initialize(*fullAtlas.templateMesh,
                               fullAtlas.resampledAlignedShapes[0],
                               fullAtlas.resampledAlignedShapes[1], false, false);

            VertexData<Vector3> pos0 = matrixToPositions(*fullAtlas.templateMesh, morpher.startPositions());
            VertexPositionGeometry geom0(*fullAtlas.templateMesh, pos0);
            geom0.requireFaceNormals();

            VertexData<Vector3> pos1 = matrixToPositions(*fullAtlas.templateMesh, morpher.endPositions());
            VertexPositionGeometry geom1(*fullAtlas.templateMesh, pos1);
            geom1.requireFaceNormals();

            auto countMorphInversions = [&](const Eigen::MatrixXd& Xt, double t) -> size_t {
                size_t inv = 0;
                for (Face f : fullAtlas.templateMesh->faces())
                {
                    Halfedge h0 = f.halfedge();
                    const Eigen::Vector3d a = Xt.row(static_cast<Eigen::Index>(h0.tailVertex().getIndex())).transpose();
                    const Eigen::Vector3d b = Xt.row(static_cast<Eigen::Index>(h0.next().tailVertex().getIndex())).transpose();
                    const Eigen::Vector3d c = Xt.row(static_cast<Eigen::Index>(h0.next().next().tailVertex().getIndex())).transpose();
                    const Eigen::Vector3d cr = (b - a).cross(c - a);
                    const Vector3 n0 = geom0.faceNormals[f];
                    const Vector3 n1 = geom1.faceNormals[f];
                    const Eigen::Vector3d refN = (1.0 - t) * Eigen::Vector3d(n0.x, n0.y, n0.z) +
                                                 t * Eigen::Vector3d(n1.x, n1.y, n1.z);
                    if (cr.norm() < 1e-14 || (refN.norm() > 1e-6 && cr.dot(refN) <= 0.0)) ++inv;
                }
                return inv;
            };

            for (int f = 0; f < 5; ++f)
            {
                const double t = 0.25 * static_cast<double>(f);
                maxMorphInvLin = std::max(maxMorphInvLin, countMorphInversions(morpher.evaluate(t, MorphMode::LINEAR), t));
                maxMorphInvArap = std::max(maxMorphInvArap, countMorphInversions(morpher.evaluate(t, MorphMode::ARAP), t));
            }
            arapEndErr = std::max(
                (morpher.evaluate(0.0, MorphMode::ARAP) - morpher.startPositions()).lpNorm<Eigen::Infinity>(),
                (morpher.evaluate(1.0, MorphMode::ARAP) - morpher.endPositions()).lpNorm<Eigen::Infinity>());
        }
        fs::remove_all(tmpAtlasDir);

        const size_t nFacesT = fullAtlas.templateMesh ? fullAtlas.templateMesh->nFaces() : 1;
        const bool ok34b = fullAtlas.success && exportOk && (gtMeanMM < 4.5) &&
                           (maxMorphInvLin * 1000 < nFacesT) &&
                           (maxMorphInvArap * 1000 < nFacesT) &&
                           (arapEndErr < 1e-9) && (fullAtlas.peakRssMB < 1500.0);
        allPass = allPass && ok34b;

        std::cout << "[P3.4b] Full-Res V=11,086 Real 2-Subject Atlas + Linear/ARAP Morph: "
                  << (ok34b ? "PASS" : "FAIL")
                  << " | GT mean=" << std::fixed << std::setprecision(2) << gtMeanMM << "mm"
                  << " | morphInv(lin=" << maxMorphInvLin << ", arap=" << maxMorphInvArap
                  << ")/" << nFacesT
                  << " | iterMs=(" << std::setprecision(0)
                  << (fullAtlas.iterWallMs.size() > 0 ? fullAtlas.iterWallMs[0] : 0.0)
                  << "," << (fullAtlas.iterWallMs.size() > 1 ? fullAtlas.iterWallMs[1] : 0.0) << ")"
                  << " | export=" << (exportOk ? "OK" : "FAIL")
                  << " | PeakRSS=" << std::setprecision(1) << fullAtlas.peakRssMB << "MB" << std::endl;
    }
    releaseUnusedHeapPages();

    // --- [P3.5] Headless CLI End-to-End Smoke Tests (--atlas, --project-subject, --export-morph) ---
    {
        namespace fs = std::filesystem;
        const fs::path binDir = fs::path(argv0).parent_path();
        const fs::path cliBin = binDir / "implicit-minimal-matcher";
        const fs::path tmpCli = fs::path("/tmp/phase3_cli_smoke");
        fs::remove_all(tmpCli);
        const fs::path cohortDir = tmpCli / "cohort";
        const fs::path atlasOut = tmpCli / "atlas_out";
        const fs::path projOut = tmpCli / "proj_out";
        const fs::path morphOut = tmpCli / "morph_out";
        fs::create_directories(cohortDir);

        // Decimate real bones to V=800 copies under /tmp so CLI smoke runs fast while testing real g=22 .vtk I/O
        DecimateOptions dCli;
        dCli.targetVertices = 800;
        dCli.protectShortHomologyLoops = true;
        dCli.minLoopVertices = 6;
        dCli.verbose = false;
        auto dec1 = decimateTopologyPreserving(*fullBoneMeshA, *fullBoneGeomA, dCli);
        auto dec2 = decimateTopologyPreserving(*fullBoneMeshB, *fullBoneGeomB, dCli);

        // Rotate Bone 2 copy slightly for unaligned CLI test
        VertexData<Vector3> rotPos2(*dec2.mesh);
        for (Vertex v : dec2.mesh->vertices())
        {
            rotPos2[v] = 1.08 * rotateXYZ(dec2.geom->vertexPositions[v], 0.4, -0.5, 0.3) + Vector3{30.0, -20.0, 15.0};
        }
        VertexPositionGeometry rotGeom2(*dec2.mesh, rotPos2);

        const std::string b1Path = (cohortDir / "bone1.vtk").string();
        const std::string b2Path = (cohortDir / "bone2.vtk").string();
        writeVTKSurfaceMesh(*dec1.mesh, *dec1.geom, b1Path, true, false);
        writeVTKSurfaceMesh(*dec2.mesh, rotGeom2, b2Path, true, false);

        bool cliOk = fs::exists(cliBin);
        int rcAtlas = -1, rcProj = -1, rcMorph = -1;
        bool filesOk = false;

        if (cliOk)
        {
            // 1. --atlas --headless
            std::string cmdAtlas = "\"" + cliBin.string() + "\" --atlas \"" + cohortDir.string() +
                                   "\" --output \"" + atlasOut.string() + "\" --atlas-iters 2 --headless > /dev/null 2>&1";
            rcAtlas = std::system(cmdAtlas.c_str());

            // 2. --project-subject --atlas-model --headless
            std::string cmdProj = "\"" + cliBin.string() + "\" --project-subject \"" + b2Path +
                                  "\" --atlas-model \"" + atlasOut.string() + "\" --output \"" +
                                  projOut.string() + "\" --headless > /dev/null 2>&1";
            rcProj = std::system(cmdProj.c_str());

            // 3. Pairwise --export-morph 5 --morph-mode arap --headless
            std::string cmdMorph = "\"" + cliBin.string() + "\" \"" + cohortDir.string() +
                                   "\" bone1.vtk bone2.vtk --output \"" + morphOut.string() +
                                   "\" --export-morph 5 --morph-mode arap --headless > /dev/null 2>&1";
            rcMorph = std::system(cmdMorph.c_str());

            filesOk = fs::exists(atlasOut / "atlas_template.vtk") &&
                      fs::exists(atlasOut / "subjects" / "bone1_resampled.vtk") &&
                      fs::exists(atlasOut / "subjects" / "bone2_resampled.vtk") &&
                      fs::exists(atlasOut / "pca_modes" / "mode_01_plus2sd.vtk") &&
                      fs::exists(atlasOut / "ssm_model.json") &&
                      fs::exists(atlasOut / "ssm_modes.bin") &&
                      fs::exists(atlasOut / "pc_scores.csv") &&
                      fs::exists(atlasOut / "atlas_report.json") &&
                      fs::exists(projOut / "bone2_projected.vtk") &&
                      fs::exists(projOut / "bone2_projection.json") &&
                      fs::exists(morphOut / "morph" / "morph_000.vtk") &&
                      fs::exists(morphOut / "morph" / "morph_004.vtk");

            if (filesOk)
            {
                auto pdTpl = readVTKPointData((atlasOut / "atlas_template.vtk").string());
                auto pdProj = readVTKPointData((projOut / "bone2_projected.vtk").string());
                auto pdMorph = readVTKPointData((morphOut / "morph" / "morph_002.vtk").string());
                filesOk = (pdTpl.scalars.size() >= 2) && (pdProj.scalars.size() >= 1) && (pdMorph.scalars.size() >= 1);
            }
        }
        fs::remove_all(tmpCli);

        const bool ok35 = cliOk && (rcAtlas == 0) && (rcProj == 0) && (rcMorph == 0) && filesOk;
        allPass = allPass && ok35;

        std::cout << "[P3.5] Headless CLI Smoke (--atlas, --project-subject, --export-morph): "
                  << (ok35 ? "PASS" : "FAIL")
                  << " | rc(atlas=" << rcAtlas << ", proj=" << rcProj << ", morph=" << rcMorph
                  << ") | artifacts=" << (filesOk ? "ALL_VERIFIED" : "MISSING") << std::endl;
    }

    std::cout << "PHASE 3 OVERALL: " << (allPass ? "PASS" : "FAIL") << std::endl;
    return allPass;
}

int main(int argc, char** argv)
{
    std::string stage = "all";
    std::string benchCase = "";
    std::string exportCliDir = "";
    for (int i = 1; i < argc; ++i)
    {
        if (std::string(argv[i]) == "--stage" && i + 1 < argc)
        {
            stage = argv[++i];
        }
        else if (std::string(argv[i]) == "--bench-case" && i + 1 < argc)
        {
            benchCase = argv[++i];
        }
        else if (std::string(argv[i]) == "--export-cli-meshes" && i + 1 < argc)
        {
            exportCliDir = argv[++i];
        }
    }

    if (!exportCliDir.empty())
    {
        return exportCliTestMeshes(exportCliDir) ? 0 : 1;
    }

    bool ok = true;
    if (stage == "0" || stage == "all") ok = runStage0() && ok;
    if (stage == "1" || stage == "all") ok = runStage1() && ok;
    if (stage == "2" || stage == "all") ok = runStage2() && ok;
    if (stage == "3" || stage == "all") ok = runStage3() && ok;
    if (stage == "phase1" || stage == "all") ok = runPhase1() && ok;
    if (stage == "phase2a") ok = runPhase2A() && ok;
    if (stage == "phase2b") ok = runPhase2B() && ok;
    if (stage == "phase3") ok = runPhase3(argc > 0 ? argv[0] : "") && ok;
    if (stage == "bench") ok = runBenchmarks(benchCase) && ok;
    if (stage == "fixes") ok = minimalmatching::runFixTests() && ok;
    return ok ? 0 : 1;
}
