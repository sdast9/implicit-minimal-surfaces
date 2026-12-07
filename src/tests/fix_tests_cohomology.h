#pragma once

// Checks for the reporting fixes in linebundle/cohomology.{h,cpp}:
//   L1  PhiInferenceResult raw (pre-repair) evidence and CohomologyBasis::isAntiSymplectic
//   L2  CohomologyBasis::basisFingerprint
//
// Every inference check uses genus-1 tori built twice by the same generator call, so mesh A and
// mesh B are identical and vertex i of A corresponds to vertex i of B.

#include "linebundle/cohomology.h"
#include "tests/synthetic_meshes.h"

#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/surface_mesh_factories.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <functional>
#include <iostream>
#include <queue>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace minimalmatching
{
    namespace fix_tests_cohomology_detail
    {
        using geometrycentral::Vector3;
        using geometrycentral::surface::Edge;
        using geometrycentral::surface::Halfedge;
        using geometrycentral::surface::ManifoldSurfaceMesh;
        using geometrycentral::surface::Vertex;
        using geometrycentral::surface::VertexData;
        using minimalmatching::testing::SyntheticMesh;

        inline std::string matrixToString(const Eigen::MatrixXi& m)
        {
            std::ostringstream oss;
            oss << "[";
            for (Eigen::Index r = 0; r < m.rows(); ++r)
            {
                if (r > 0) oss << "; ";
                for (Eigen::Index c = 0; c < m.cols(); ++c)
                {
                    if (c > 0) oss << " ";
                    oss << m(r, c);
                }
            }
            oss << "]";
            return oss.str();
        }

        // Vertex map from -> to sending the vertex with index i to the vertex with index f(i).
        inline VertexData<Vertex> indexVertexMap(ManifoldSurfaceMesh& from,
                                                 ManifoldSurfaceMesh& to,
                                                 const std::function<size_t(size_t)>& f)
        {
            VertexData<Vertex> out(from);
            for (Vertex v : from.vertices())
            {
                out[v] = to.vertex(f(v.getIndex()));
            }
            return out;
        }

        // inBall[i] != 0 iff vertex i is within `radius` edges of a vertex of `loop`.
        inline std::vector<char> ballAroundLoop(ManifoldSurfaceMesh& mesh,
                                                const std::vector<Halfedge>& loop,
                                                int radius)
        {
            std::vector<int> dist(mesh.nVertices(), -1);
            std::queue<Vertex> q;
            for (Halfedge he : loop)
            {
                Vertex v = he.tailVertex();
                if (dist[v.getIndex()] < 0)
                {
                    dist[v.getIndex()] = 0;
                    q.push(v);
                }
            }
            while (!q.empty())
            {
                Vertex v = q.front();
                q.pop();
                const int d = dist[v.getIndex()];
                if (d >= radius) continue;
                for (Vertex nb : v.adjacentVertices())
                {
                    if (dist[nb.getIndex()] < 0)
                    {
                        dist[nb.getIndex()] = d + 1;
                        q.push(nb);
                    }
                }
            }
            std::vector<char> inBall(mesh.nVertices(), 0);
            for (size_t i = 0; i < inBall.size(); ++i)
            {
                inBall[i] = (dist[i] >= 0) ? 1 : 0;
            }
            return inBall;
        }

        // Same surface, same face order, vertex i renumbered to nV - 1 - i.
        inline SyntheticMesh reverseVertexNumbering(SyntheticMesh& sm)
        {
            const size_t n = sm.mesh->nVertices();
            std::vector<Vector3> verts(n);
            for (Vertex v : sm.mesh->vertices())
            {
                verts[n - 1 - v.getIndex()] = sm.geom->vertexPositions[v];
            }
            std::vector<std::vector<size_t>> faces = sm.mesh->getFaceVertexList();
            for (auto& f : faces)
            {
                for (size_t& i : f)
                {
                    i = n - 1 - i;
                }
            }
            SyntheticMesh out;
            std::tie(out.mesh, out.geom) =
                geometrycentral::surface::makeManifoldSurfaceMeshAndGeometry(faces, verts);
            return out;
        }

        inline bool isLowerHex16(const std::string& s)
        {
            if (s.size() != 16) return false;
            for (char c : s)
            {
                const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
                if (!ok) return false;
            }
            return true;
        }

        // Runs one check; an exception counts as a failure and is printed in the same one-line style.
        inline bool runCheck(const std::string& header, const std::function<bool()>& body)
        {
            try
            {
                return body();
            }
            catch (const std::exception& e)
            {
                std::cout << header << ": FAIL | exception=" << e.what() << std::endl;
            }
            catch (...)
            {
                std::cout << header << ": FAIL | exception=unknown" << std::endl;
            }
            return false;
        }
    } // namespace fix_tests_cohomology_detail

    inline bool runFixTestsCohomology()
    {
        using namespace fix_tests_cohomology_detail;
        using minimalmatching::testing::makeTorus;

        bool allPass = true;
        const auto identityIndex = [](size_t i) { return i; };

        // ------------------------------------------------------------------------------------
        // L1a  Clean case: identity vertex map between two identical tori.
        // ------------------------------------------------------------------------------------
        {
            const std::string header = "[FIX.L1a] Raw Phi evidence, identity map (torus 20x12)";
            allPass = runCheck(header, [&]() {
                SyntheticMesh A = makeTorus(20, 12);
                SyntheticMesh B = makeTorus(20, 12);
                CohomologyBasis cA, cB;
                cA.build(*A.mesh, *A.geom);
                cB.build(*B.mesh, *B.geom);

                VertexData<Vertex> mapAB = indexVertexMap(*A.mesh, *B.mesh, identityIndex);
                VertexData<Vertex> mapBA = indexVertexMap(*B.mesh, *A.mesh, identityIndex);
                PhiInferenceResult res = CohomologyBasis::inferHomologyMapConsensus(
                    *A.mesh, *A.geom, cA, *B.mesh, *B.geom, cB, mapAB, mapBA);

                const bool sameBasis = (cA.J == cB.J) && (cA.basisFingerprint() == cB.basisFingerprint());
                const bool ok = sameBasis &&
                                res.rawSymplecticAtoB && res.rawSymplecticBtoA &&
                                res.rawReverseConsistent && !res.antiSymplecticAtoB &&
                                res.symplecticAtoB && res.symplecticBtoA && res.reverseConsistent &&
                                res.repairedColsAtoB == 0 && res.repairedColsBtoA == 0;
                std::cout << header << ": " << (ok ? "PASS" : "FAIL")
                          << " | rawSympAB=" << res.rawSymplecticAtoB
                          << ", rawSympBA=" << res.rawSymplecticBtoA
                          << ", rawRev=" << res.rawReverseConsistent
                          << ", antiSympAB=" << res.antiSymplecticAtoB
                          << ", symp=" << res.symplecticAtoB
                          << ", rev=" << res.reverseConsistent
                          << ", repairedAB=" << res.repairedColsAtoB
                          << ", sameBasis=" << sameBasis
                          << ", PhiAB=" << matrixToString(res.PhiAtoB) << std::endl;
                return ok;
            }) && allPass;
        }

        // ------------------------------------------------------------------------------------
        // L1b  Forced repair. B->A is the clean identity map. A->B is the identity except that a
        // 3-ring neighbourhood of basis loop c_0 is collapsed onto one vertex of B: that
        // neighbourhood contains every homologous representative the consensus builds for c_0
        // (they stay within 2 rings), so every vote for column 0 is the zero class and the raw
        // A->B matrix is singular. The existing code then repairs A->B from the inverse of B->A.
        // ------------------------------------------------------------------------------------
        {
            const std::string header = "[FIX.L1b] Raw Phi evidence, forced A->B repair (torus 20x12)";
            allPass = runCheck(header, [&]() {
                SyntheticMesh A = makeTorus(20, 12);
                SyntheticMesh B = makeTorus(20, 12);
                CohomologyBasis cA, cB;
                cA.build(*A.mesh, *A.geom);
                cB.build(*B.mesh, *B.geom);

                const std::vector<char> inBall = ballAroundLoop(*A.mesh, cA.loops.at(0), 3);
                const size_t collapseIdx = cA.loops.at(0).front().tailVertex().getIndex();
                size_t ballSize = 0;
                for (char c : inBall) ballSize += (c != 0) ? 1 : 0;

                VertexData<Vertex> mapAB = indexVertexMap(*A.mesh, *B.mesh, [&](size_t i) {
                    return inBall[i] ? collapseIdx : i;
                });
                VertexData<Vertex> mapBA = indexVertexMap(*B.mesh, *A.mesh, identityIndex);

                // Diagnostic only: plain single-loop pushforward of the corrupted map (no voting, no repair).
                const Eigen::MatrixXi plainPhi = CohomologyBasis::inferHomologyMapFromVertexMap(
                    *A.mesh, cA, *B.mesh, *B.geom, cB, mapAB);

                PhiInferenceResult res = CohomologyBasis::inferHomologyMapConsensus(
                    *A.mesh, *A.geom, cA, *B.mesh, *B.geom, cB, mapAB, mapBA);

                // Existing behaviour: the returned A->B was repaired and "reverse consistent" holds.
                const bool existingOk = (res.repairedColsAtoB > 0) && res.reverseConsistent && res.symplecticAtoB;
                // New evidence: before the repair the two directions did NOT agree.
                const bool rawOk = !res.rawReverseConsistent && !res.rawSymplecticAtoB && res.rawSymplecticBtoA;
                const bool ok = existingOk && rawOk;
                std::cout << header << ": " << (ok ? "PASS" : "FAIL")
                          << " | repairedAB=" << res.repairedColsAtoB
                          << ", rev=" << res.reverseConsistent
                          << ", symp=" << res.symplecticAtoB
                          << ", rawRev=" << res.rawReverseConsistent
                          << ", rawSympAB=" << res.rawSymplecticAtoB
                          << ", rawSympBA=" << res.rawSymplecticBtoA
                          << ", antiSympAB=" << res.antiSymplecticAtoB
                          << ", collapsedVerts=" << ballSize << "/" << A.mesh->nVertices()
                          << ", plainPhi=" << matrixToString(plainPhi)
                          << ", PhiAB=" << matrixToString(res.PhiAtoB) << std::endl;
                return ok;
            }) && allPass;
        }

        // ------------------------------------------------------------------------------------
        // L1c  Orientation-reversing map: the torus of revolution is symmetric under z -> -z,
        // which is the vertex map (i, j) -> (i, -j mod Nv). For even Nv this is an automorphism
        // of the alternating-diagonal triangulation, so it acts on H_1 with determinant -1.
        // ------------------------------------------------------------------------------------
        {
            const std::string header = "[FIX.L1c] Raw Phi evidence, mirror reflection (torus 16x12)";
            allPass = runCheck(header, [&]() {
                const size_t Nu = 16, Nv = 12;
                SyntheticMesh A = makeTorus(Nu, Nv);
                SyntheticMesh B = makeTorus(Nu, Nv);
                CohomologyBasis cA, cB;
                cA.build(*A.mesh, *A.geom);
                cB.build(*B.mesh, *B.geom);

                const auto mirrorIndex = [&](size_t idx) {
                    const size_t i = idx / Nv;
                    const size_t j = idx % Nv;
                    return i * Nv + ((Nv - j) % Nv);
                };
                VertexData<Vertex> mapAB = indexVertexMap(*A.mesh, *B.mesh, mirrorIndex);
                VertexData<Vertex> mapBA = indexVertexMap(*B.mesh, *A.mesh, mirrorIndex);

                // Diagnostic: number of edges whose mirror image is not an edge (0 for an automorphism).
                std::set<std::pair<size_t, size_t>> edgeSet;
                for (Edge e : B.mesh->edges())
                {
                    const size_t a = e.halfedge().tailVertex().getIndex();
                    const size_t b = e.halfedge().tipVertex().getIndex();
                    edgeSet.insert({std::min(a, b), std::max(a, b)});
                }
                size_t nonEdgeImages = 0;
                for (Edge e : A.mesh->edges())
                {
                    const size_t a = mirrorIndex(e.halfedge().tailVertex().getIndex());
                    const size_t b = mirrorIndex(e.halfedge().tipVertex().getIndex());
                    if (edgeSet.count({std::min(a, b), std::max(a, b)}) == 0) ++nonEdgeImages;
                }

                const Eigen::MatrixXi plainPhi = CohomologyBasis::inferHomologyMapFromVertexMap(
                    *A.mesh, cA, *B.mesh, *B.geom, cB, mapAB);

                PhiInferenceResult res = CohomologyBasis::inferHomologyMapConsensus(
                    *A.mesh, *A.geom, cA, *B.mesh, *B.geom, cB, mapAB, mapBA);

                const bool ok = res.antiSymplecticAtoB && !res.rawSymplecticAtoB;
                std::cout << header << ": " << (ok ? "PASS" : "FAIL")
                          << " | antiSympAB=" << res.antiSymplecticAtoB
                          << ", rawSympAB=" << res.rawSymplecticAtoB
                          << ", rawSympBA=" << res.rawSymplecticBtoA
                          << ", rawRev=" << res.rawReverseConsistent
                          << ", returnedSymp=" << res.symplecticAtoB
                          << ", repairedAB=" << res.repairedColsAtoB
                          << ", nonEdgeImages=" << nonEdgeImages
                          << ", plainPhi=" << matrixToString(plainPhi)
                          << ", plainAnti=" << CohomologyBasis::isAntiSymplectic(plainPhi, cA.J, cB.J)
                          << ", returnedPhiAB=" << matrixToString(res.PhiAtoB) << std::endl;
                return ok;
            }) && allPass;
        }

        // ------------------------------------------------------------------------------------
        // L1d  isAntiSymplectic / isSymplectic on explicit integer matrices.
        // ------------------------------------------------------------------------------------
        {
            const std::string header = "[FIX.L1d] isAntiSymplectic on explicit matrices";
            allPass = runCheck(header, [&]() {
                Eigen::MatrixXi J2(2, 2);
                J2 << 0, 1,
                     -1, 0;
                Eigen::MatrixXi J4 = Eigen::MatrixXi::Zero(4, 4);
                J4.block(0, 0, 2, 2) = J2;
                J4.block(2, 2, 2, 2) = J2;

                const Eigen::MatrixXi I2 = Eigen::MatrixXi::Identity(2, 2);
                Eigen::MatrixXi R2 = I2;
                R2(1, 1) = -1; // reflection, det = -1
                Eigen::MatrixXi T2 = I2;
                T2(1, 0) = 3; // Dehn twist, det = +1
                Eigen::MatrixXi R4 = Eigen::MatrixXi::Identity(4, 4);
                R4(1, 1) = -1;
                R4(3, 3) = -1; // reflects both handles
                Eigen::MatrixXi H4 = Eigen::MatrixXi::Identity(4, 4);
                H4(1, 1) = -1; // reflects one handle only: neither symplectic nor anti-symplectic
                const Eigen::MatrixXi I3 = Eigen::MatrixXi::Identity(3, 3);

                const bool reflection2 = CohomologyBasis::isAntiSymplectic(R2, J2, J2) &&
                                         !CohomologyBasis::isSymplectic(R2, J2, J2);
                const bool identity2 = !CohomologyBasis::isAntiSymplectic(I2, J2, J2) &&
                                       CohomologyBasis::isSymplectic(I2, J2, J2);
                const bool twist2 = !CohomologyBasis::isAntiSymplectic(T2, J2, J2) &&
                                    CohomologyBasis::isSymplectic(T2, J2, J2);
                // Opposite sign conventions on the two sides: the identity is then anti-symplectic.
                const bool flippedJ = CohomologyBasis::isAntiSymplectic(I2, J2, Eigen::MatrixXi(-J2));
                const bool reflection4 = CohomologyBasis::isAntiSymplectic(R4, J4, J4) &&
                                         !CohomologyBasis::isSymplectic(R4, J4, J4);
                const bool halfReflection4 = !CohomologyBasis::isAntiSymplectic(H4, J4, J4) &&
                                             !CohomologyBasis::isSymplectic(H4, J4, J4);
                const bool shapeMismatch = !CohomologyBasis::isAntiSymplectic(I3, J2, J2);

                const bool ok = reflection2 && identity2 && twist2 && flippedJ &&
                                reflection4 && halfReflection4 && shapeMismatch;
                std::cout << header << ": " << (ok ? "PASS" : "FAIL")
                          << " | reflection2=" << reflection2
                          << ", identity2=" << identity2
                          << ", twist2=" << twist2
                          << ", flippedJ=" << flippedJ
                          << ", reflection4=" << reflection4
                          << ", halfReflection4=" << halfReflection4
                          << ", shapeMismatch=" << shapeMismatch << std::endl;
                return ok;
            }) && allPass;
        }

        // Asymmetric torus for the fingerprint checks (no exact ties in the shortest-loop basis).
        const auto bump = [](double u, double v, const Vector3& p) {
            const double s = 1.0 + 0.12 * std::sin(2.0 * u + 0.4) + 0.08 * std::cos(3.0 * v + 1.1);
            return Vector3{p.x * s,
                           p.y * (1.0 + 0.10 * std::cos(u + 0.9)),
                           p.z * (1.0 + 0.15 * std::sin(u - 0.3))};
        };

        // ------------------------------------------------------------------------------------
        // L2a  Fingerprint is deterministic: two builds of the same mesh, and a rebuild in place.
        // ------------------------------------------------------------------------------------
        {
            const std::string header = "[FIX.L2a] basisFingerprint equal for two builds (bumpy torus 18x11)";
            allPass = runCheck(header, [&]() {
                SyntheticMesh M1 = makeTorus(18, 11, 2.0, 1.0, bump);
                SyntheticMesh M2 = makeTorus(18, 11, 2.0, 1.0, bump);
                CohomologyBasis c1, c2;
                c1.build(*M1.mesh, *M1.geom);
                c2.build(*M2.mesh, *M2.geom);
                const std::string fp1 = c1.basisFingerprint();
                const std::string fp2 = c2.basisFingerprint();
                c1.build(*M1.mesh, *M1.geom);
                const std::string fp1Rebuilt = c1.basisFingerprint();

                const bool ok = isLowerHex16(fp1) && (fp1 == fp2) && (fp1 == fp1Rebuilt) &&
                                (c1.generatorEdgeEndpoints.size() == static_cast<size_t>(2 * c1.genus)) &&
                                (c1.genus == 1);
                std::cout << header << ": " << (ok ? "PASS" : "FAIL")
                          << " | fp1=" << fp1 << ", fp2=" << fp2 << ", fpRebuilt=" << fp1Rebuilt
                          << ", hex16=" << isLowerHex16(fp1)
                          << ", generators=" << c1.generatorEdgeEndpoints.size() << std::endl;
                return ok;
            }) && allPass;
        }

        // ------------------------------------------------------------------------------------
        // L2b  Fingerprint changes when the vertex numbering is reversed (same surface, same faces).
        // ------------------------------------------------------------------------------------
        {
            const std::string header = "[FIX.L2b] basisFingerprint differs after reversing vertex numbering";
            allPass = runCheck(header, [&]() {
                SyntheticMesh M = makeTorus(18, 11, 2.0, 1.0, bump);
                SyntheticMesh Mrev = reverseVertexNumbering(M);
                CohomologyBasis c, cRev;
                c.build(*M.mesh, *M.geom);
                cRev.build(*Mrev.mesh, *Mrev.geom);
                const std::string fp = c.basisFingerprint();
                const std::string fpRev = cRev.basisFingerprint();

                const bool sameCounts = (c.nV == cRev.nV) && (c.nE == cRev.nE) && (c.nF == cRev.nF) &&
                                        (c.genus == cRev.genus);
                const bool ok = sameCounts && isLowerHex16(fpRev) && (fp != fpRev);
                std::cout << header << ": " << (ok ? "PASS" : "FAIL")
                          << " | fp=" << fp << ", fpReversed=" << fpRev
                          << ", sameCounts=" << sameCounts
                          << ", endpointsDiffer=" << (c.generatorEdgeEndpoints != cRev.generatorEdgeEndpoints)
                          << std::endl;
                return ok;
            }) && allPass;
        }

        // ------------------------------------------------------------------------------------
        // L2c  Fingerprint depends on generator order, generator orientation and vertex indices
        // (edited copies of one built basis, so this does not depend on any rebuild).
        // ------------------------------------------------------------------------------------
        {
            const std::string header = "[FIX.L2c] basisFingerprint sensitive to generator order/orientation/index";
            allPass = runCheck(header, [&]() {
                SyntheticMesh M = makeTorus(18, 11, 2.0, 1.0, bump);
                CohomologyBasis c;
                c.build(*M.mesh, *M.geom);
                const std::string fp = c.basisFingerprint();
                if (c.generatorEdgeEndpoints.size() < 2)
                {
                    std::cout << header << ": FAIL | generators=" << c.generatorEdgeEndpoints.size() << std::endl;
                    return false;
                }

                CohomologyBasis swapped = c;
                std::swap(swapped.generatorEdgeEndpoints[0], swapped.generatorEdgeEndpoints[1]);
                CohomologyBasis flipped = c;
                std::swap(flipped.generatorEdgeEndpoints[0].first, flipped.generatorEdgeEndpoints[0].second);
                CohomologyBasis shifted = c;
                shifted.generatorEdgeEndpoints[1].second += 1;
                CohomologyBasis unchanged = c;

                const bool orderOk = (swapped.basisFingerprint() != fp);
                const bool orientationOk = (flipped.basisFingerprint() != fp);
                const bool indexOk = (shifted.basisFingerprint() != fp);
                const bool copyOk = (unchanged.basisFingerprint() == fp);
                const bool ok = orderOk && orientationOk && indexOk && copyOk;
                std::cout << header << ": " << (ok ? "PASS" : "FAIL")
                          << " | order=" << orderOk
                          << ", orientation=" << orientationOk
                          << ", index=" << indexOk
                          << ", copyEqual=" << copyOk << std::endl;
                return ok;
            }) && allPass;
        }

        return allPass;
    }
} // namespace minimalmatching
