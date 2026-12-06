#pragma once

#include "linebundle/cohomology.h"
#include "matching/minimal_matching.h"

#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/surface_point.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace minimalmatching::testing
{
    struct CorrespondenceMetrics
    {
        ExtractionStats stats;
        double symDirichletA = 0.0;
        double symDirichletB = 0.0;
        double symDirichletAvg = 0.0;
        size_t invertedFacesA = 0;
        size_t invertedFacesB = 0;
        size_t totalFacesA = 0;
        size_t totalFacesB = 0;
        double roundTripMeanA = 0.0;
        double roundTripMaxA = 0.0;
        double roundTripMeanB = 0.0;
        double roundTripMaxB = 0.0;
        double meanEdgeA = 0.0;
        double meanEdgeB = 0.0;
        double gtErrMean = 0.0;
        double gtErrMax = 0.0;
        Eigen::MatrixXi inducedPhi;
        bool homologyExact = false;
    };

    inline double computeSymmetricDirichletAndInversions(
        geometrycentral::surface::ManifoldSurfaceMesh& meshSrc,
        geometrycentral::surface::VertexPositionGeometry& geomSrc,
        geometrycentral::surface::ManifoldSurfaceMesh& meshDst,
        geometrycentral::surface::VertexPositionGeometry& geomDst,
        const geometrycentral::surface::VertexData<geometrycentral::surface::SurfacePoint>& mapSrcToDst,
        size_t& invertedCount)
    {
        using namespace geometrycentral;
        using namespace geometrycentral::surface;

        geomSrc.requireFaceAreas();
        geomDst.requireVertexNormals();

        VertexData<Vector3> mappedPos(meshSrc, Vector3{0, 0, 0});
        for (Vertex v : meshSrc.vertices())
        {
            if (mapSrcToDst[v] != SurfacePoint())
            {
                mappedPos[v] = mapSrcToDst[v].interpolate(geomDst.vertexPositions);
            }
        }

        invertedCount = 0;
        double weightedSD = 0.0;
        double totalArea = 0.0;

        for (Face f : meshSrc.faces())
        {
            Halfedge ij = f.halfedge();
            Halfedge jk = ij.next();
            Halfedge ki = jk.next();
            Vertex i = ij.tailVertex();
            Vertex j = jk.tailVertex();
            Vertex k = ki.tailVertex();

            Vector3 u1 = geomSrc.vertexPositions[j] - geomSrc.vertexPositions[i];
            Vector3 u2 = geomSrc.vertexPositions[k] - geomSrc.vertexPositions[i];
            double A = 0.5 * cross(u1, u2).norm();
            if (A < 1e-14) continue;
            totalArea += A;

            Vector3 v1 = mappedPos[j] - mappedPos[i];
            Vector3 v2 = mappedPos[k] - mappedPos[i];

            // Orientation check against smooth target surface normal interpolated at mapped points
            Vector3 refNormal{0, 0, 0};
            auto addNormal = [&](const SurfacePoint& sp) {
                if (sp != SurfacePoint())
                {
                    refNormal += sp.interpolate(geomDst.vertexNormals);
                }
            };
            addNormal(mapSrcToDst[i]);
            addNormal(mapSrcToDst[j]);
            addNormal(mapSrcToDst[k]);

            Vector3 mappedCross = cross(v1, v2);
            double mappedArea = 0.5 * mappedCross.norm();
            if (mappedArea < 1e-14 || dot(mappedCross, refNormal) <= 0.0)
            {
                invertedCount++;
            }

            if (mappedArea < 1e-14 || v1.norm() < 1e-14)
            {
                weightedSD += 1e6 * A;
                continue;
            }

            Vector3 e1 = unit(u1);
            Vector3 e2 = unit(u2 - dot(u2, e1) * e1);
            Vector3 f1 = unit(v1);
            Vector3 f2 = unit(v2 - dot(v2, f1) * f1);

            Vector3 p0{0, 0, 0};
            Vector3 p1{dot(u1, e1), dot(u1, e2), 0};
            Vector3 p2{dot(u2, e1), dot(u2, e2), 0};
            Vector3 q0{0, 0, 0};
            Vector3 q1{dot(v1, f1), dot(v1, f2), 0};
            Vector3 q2{dot(v2, f1), dot(v2, f2), 0};

            Vector3 Ss = (q0 * (p1.y - p2.y) + q1 * (p2.y - p0.y) + q2 * (p0.y - p1.y)) / (2.0 * A);
            Vector3 St = (q0 * (p2.x - p1.x) + q1 * (p0.x - p2.x) + q2 * (p1.x - p0.x)) / (2.0 * A);

            double a = dot(Ss, Ss);
            double b = dot(Ss, St);
            double c = dot(St, St);
            double disc = std::sqrt(std::max(0.0, (a - c) * (a - c) + 4.0 * b * b));
            double s1Sq = std::max(1e-12, 0.5 * (a + c + disc));
            double s2Sq = std::max(1e-12, 0.5 * (a + c - disc));

            // Symmetric Dirichlet energy density: 0.5 * (sigma1^2 + sigma2^2 + 1/sigma1^2 + 1/sigma2^2) >= 2.0
            double sd = 0.5 * (s1Sq + s2Sq + 1.0 / s1Sq + 1.0 / s2Sq);
            weightedSD += sd * A;
        }

        return weightedSD / std::max(totalArea, 1e-15);
    }

    inline geometrycentral::surface::VertexData<geometrycentral::surface::Vertex>
    surfacePointMapToNearestVertexMap(
        geometrycentral::surface::ManifoldSurfaceMesh& meshSrc,
        const geometrycentral::surface::VertexData<geometrycentral::surface::SurfacePoint>& mapSrcToDst)
    {
        using namespace geometrycentral::surface;
        VertexData<Vertex> vMap(meshSrc);
        for (Vertex v : meshSrc.vertices())
        {
            SurfacePoint sp = mapSrcToDst[v];
            if (sp.type == SurfacePointType::Vertex)
            {
                vMap[v] = sp.vertex;
            }
            else if (sp.type == SurfacePointType::Face)
            {
                Halfedge h0 = sp.face.halfedge();
                Vertex verts[3] = {h0.tailVertex(), h0.next().tailVertex(), h0.next().next().tailVertex()};
                double b[3] = {sp.faceCoords.x, sp.faceCoords.y, sp.faceCoords.z};
                int best = 0;
                if (b[1] > b[best]) best = 1;
                if (b[2] > b[best]) best = 2;
                vMap[v] = verts[best];
            }
            else if (sp.type == SurfacePointType::Edge)
            {
                vMap[v] = (sp.tEdge < 0.5) ? sp.edge.firstVertex() : sp.edge.secondVertex();
            }
        }
        return vMap;
    }

    inline CorrespondenceMetrics evaluateCorrespondence(
        MinimalMatchingSolver& solver,
        geometrycentral::surface::ManifoldSurfaceMesh& meshA,
        geometrycentral::surface::VertexPositionGeometry& geomA,
        geometrycentral::surface::ManifoldSurfaceMesh& meshB,
        geometrycentral::surface::VertexPositionGeometry& geomB,
        const Eigen::MatrixXi* expectedPhi = nullptr,
        const geometrycentral::surface::VertexData<geometrycentral::Vector3>* gtPosAtoB = nullptr)
    {
        using namespace geometrycentral;
        using namespace geometrycentral::surface;

        CorrespondenceMetrics m;
        auto [posA, posB] = solver.extractCorrespondence(&m.stats);

        geomA.requireMeshLengthScale();
        geomB.requireMeshLengthScale();
        m.meanEdgeA = geomA.meshLengthScale;
        m.meanEdgeB = geomB.meshLengthScale;
        m.totalFacesA = meshA.nFaces();
        m.totalFacesB = meshB.nFaces();

        m.symDirichletA = computeSymmetricDirichletAndInversions(meshA, geomA, meshB, geomB, posA, m.invertedFacesA);
        m.symDirichletB = computeSymmetricDirichletAndInversions(meshB, geomB, meshA, geomA, posB, m.invertedFacesB);
        m.symDirichletAvg = 0.5 * (m.symDirichletA + m.symDirichletB);

        // Round-trip bijectivity error: ||phi_{B->A}(phi_{A->B}(v_A)) - x_A(v_A)||
        VertexData<Vector3> mappedBtoA(meshB, Vector3{0, 0, 0});
        for (Vertex vB : meshB.vertices())
        {
            if (posB[vB] != SurfacePoint()) mappedBtoA[vB] = posB[vB].interpolate(geomA.vertexPositions);
        }
        VertexData<Vector3> mappedAtoB(meshA, Vector3{0, 0, 0});
        for (Vertex vA : meshA.vertices())
        {
            if (posA[vA] != SurfacePoint()) mappedAtoB[vA] = posA[vA].interpolate(geomB.vertexPositions);
        }

        double sumRTA = 0.0, maxRTA = 0.0;
        for (Vertex vA : meshA.vertices())
        {
            if (posA[vA] == SurfacePoint()) continue;
            Vector3 backA = posA[vA].interpolate(mappedBtoA);
            double err = (backA - geomA.vertexPositions[vA]).norm();
            sumRTA += err;
            maxRTA = std::max(maxRTA, err);
        }
        m.roundTripMeanA = sumRTA / static_cast<double>(meshA.nVertices());
        m.roundTripMaxA = maxRTA;

        double sumRTB = 0.0, maxRTB = 0.0;
        for (Vertex vB : meshB.vertices())
        {
            if (posB[vB] == SurfacePoint()) continue;
            Vector3 backB = posB[vB].interpolate(mappedAtoB);
            double err = (backB - geomB.vertexPositions[vB]).norm();
            sumRTB += err;
            maxRTB = std::max(maxRTB, err);
        }
        m.roundTripMeanB = sumRTB / static_cast<double>(meshB.nVertices());
        m.roundTripMaxB = maxRTB;

        // Optional ground-truth position error
        if (gtPosAtoB != nullptr)
        {
            double sumGT = 0.0, maxGT = 0.0;
            for (Vertex vA : meshA.vertices())
            {
                if (posA[vA] == SurfacePoint()) continue;
                double err = (mappedAtoB[vA] - (*gtPosAtoB)[vA]).norm();
                sumGT += err;
                maxGT = std::max(maxGT, err);
            }
            m.gtErrMean = sumGT / static_cast<double>(meshA.nVertices());
            m.gtErrMax = maxGT;
        }

        // Verify induced homology map of extracted correspondence
        if (solver.genus() >= 1 && m.stats.missingA == 0)
        {
            VertexData<Vertex> vMapAtoB = surfacePointMapToNearestVertexMap(meshA, posA);
            m.inducedPhi = CohomologyBasis::inferHomologyMapFromVertexMap(
                meshA, solver.cohomologyA(), meshB, geomB, solver.cohomologyB(), vMapAtoB);
            if (expectedPhi != nullptr)
            {
                m.homologyExact = (m.inducedPhi == *expectedPhi);
            }
        }

        return m;
    }

    // Compute the 2x2 integer matrix B whose column k is the (u, v) winding vector of cohom.loops[k]
    inline Eigen::Matrix2i torusBasisToUVMatrix(
        geometrycentral::surface::ManifoldSurfaceMesh& mesh,
        const CohomologyBasis& cohom,
        const std::vector<geometrycentral::Vector2>& uv)
    {
        using namespace geometrycentral;
        using namespace geometrycentral::surface;
        Eigen::Matrix2i B = Eigen::Matrix2i::Zero();
        auto vInd = mesh.getVertexIndices();

        auto wrapDiff = [](double d) {
            d = std::fmod(d + 0.5, 1.0);
            if (d <= 0.0) d += 1.0;
            return d - 0.5;
        };

        for (int k = 0; k < 2; ++k)
        {
            double duSum = 0.0, dvSum = 0.0;
            for (Halfedge he : cohom.loops[static_cast<size_t>(k)])
            {
                size_t a = vInd[he.tailVertex()];
                size_t b = vInd[he.tipVertex()];
                duSum += wrapDiff(uv[b].x - uv[a].x);
                dvSum += wrapDiff(uv[b].y - uv[a].y);
            }
            B(0, k) = static_cast<int>(std::llround(duSum));
            B(1, k) = static_cast<int>(std::llround(dvSum));
        }
        return B;
    }

    inline double torusUVDist(geometrycentral::Vector2 a, geometrycentral::Vector2 b)
    {
        auto wrapDiff = [](double d) {
            d = std::fmod(d + 0.5, 1.0);
            if (d <= 0.0) d += 1.0;
            return d - 0.5;
        };
        double du = wrapDiff(a.x - b.x);
        double dv = wrapDiff(a.y - b.y);
        return std::hypot(du, dv);
    }

    // Build target face maps A->B and B->A given an affine UV map (uB, vB) = A_uv * (uA, vA) + shift (mod 1)
    inline std::pair<geometrycentral::surface::VertexData<geometrycentral::surface::Face>,
                     geometrycentral::surface::VertexData<geometrycentral::surface::Face>>
    buildTorusUVTargetFaces(
        geometrycentral::surface::ManifoldSurfaceMesh& meshA,
        const std::vector<geometrycentral::Vector2>& uvA,
        geometrycentral::surface::ManifoldSurfaceMesh& meshB,
        const std::vector<geometrycentral::Vector2>& uvB,
        const Eigen::Matrix2i& A_uv,
        geometrycentral::Vector2 shift = {0.0, 0.0})
    {
        using namespace geometrycentral;
        using namespace geometrycentral::surface;

        auto vIndA = meshA.getVertexIndices();
        auto vIndB = meshB.getVertexIndices();
        auto wrap01 = [](double x) {
            x = std::fmod(x, 1.0);
            return x < 0.0 ? x + 1.0 : x;
        };

        auto findClosestFaceUV = [](ManifoldSurfaceMesh& mesh,
                                    const VertexData<size_t>& vInd,
                                    const std::vector<Vector2>& uvs,
                                    Vector2 query) -> Face {
            Face bestFace = mesh.face(0);
            double bestDist = std::numeric_limits<double>::max();
            for (Face f : mesh.faces())
            {
                Halfedge h0 = f.halfedge();
                size_t i0 = vInd[h0.tailVertex()];
                size_t i1 = vInd[h0.next().tailVertex()];
                size_t i2 = vInd[h0.next().next().tailVertex()];
                auto wd = [](double d) {
                    d = std::fmod(d + 0.5, 1.0);
                    if (d <= 0.0) d += 1.0;
                    return d - 0.5;
                };
                Vector2 p0 = uvs[i0];
                Vector2 p1 = p0 + Vector2{wd(uvs[i1].x - p0.x), wd(uvs[i1].y - p0.y)};
                Vector2 p2 = p0 + Vector2{wd(uvs[i2].x - p0.x), wd(uvs[i2].y - p0.y)};
                Vector2 cent = (p0 + p1 + p2) / 3.0;
                double d = torusUVDist(cent, query);
                if (d < bestDist)
                {
                    bestDist = d;
                    bestFace = f;
                }
            }
            return bestFace;
        };

        VertexData<Face> fAtoB(meshA);
        for (Vertex vA : meshA.vertices())
        {
            Vector2 p = uvA[vIndA[vA]];
            Vector2 q{
                wrap01(A_uv(0, 0) * p.x + A_uv(0, 1) * p.y + shift.x),
                wrap01(A_uv(1, 0) * p.x + A_uv(1, 1) * p.y + shift.y)
            };
            fAtoB[vA] = findClosestFaceUV(meshB, vIndB, uvB, q);
        }

        // Exact integer inverse of SL(2, Z) matrix A_uv
        int det = A_uv(0, 0) * A_uv(1, 1) - A_uv(0, 1) * A_uv(1, 0);
        Eigen::Matrix2i A_inv;
        A_inv << A_uv(1, 1) / det, -A_uv(0, 1) / det,
                -A_uv(1, 0) / det,  A_uv(0, 0) / det;

        VertexData<Face> fBtoA(meshB);
        for (Vertex vB : meshB.vertices())
        {
            Vector2 q = uvB[vIndB[vB]];
            Vector2 qm{q.x - shift.x, q.y - shift.y};
            Vector2 p{
                wrap01(A_inv(0, 0) * qm.x + A_inv(0, 1) * qm.y),
                wrap01(A_inv(1, 0) * qm.x + A_inv(1, 1) * qm.y)
            };
            fBtoA[vB] = findClosestFaceUV(meshA, vIndA, uvA, p);
        }

        return {fAtoB, fBtoA};
    }

    inline geometrycentral::surface::Vertex findClosestVertexUV(
        geometrycentral::surface::ManifoldSurfaceMesh& mesh,
        const std::vector<geometrycentral::Vector2>& uvs,
        geometrycentral::Vector2 query)
    {
        auto vInd = mesh.getVertexIndices();
        geometrycentral::surface::Vertex bestV = mesh.vertex(0);
        double bestD = std::numeric_limits<double>::max();
        for (auto v : mesh.vertices())
        {
            double d = torusUVDist(uvs[vInd[v]], query);
            if (d < bestD)
            {
                bestD = d;
                bestV = v;
            }
        }
        return bestV;
    }
} // namespace minimalmatching::testing
