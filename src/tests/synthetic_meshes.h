#pragma once

#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/surface_mesh_factories.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace minimalmatching::testing
{
    struct SyntheticMesh
    {
        std::unique_ptr<geometrycentral::surface::ManifoldSurfaceMesh> mesh;
        std::unique_ptr<geometrycentral::surface::VertexPositionGeometry> geom;
        // Optional parametric (u, v) in [0, 1)^2 for genus-1 tori
        std::vector<geometrycentral::Vector2> uv;
    };

    inline void normalizeUnitArea(geometrycentral::surface::ManifoldSurfaceMesh& mesh,
                                  geometrycentral::surface::VertexPositionGeometry& geom)
    {
        geom.requireFaceAreas();
        double totalArea = geom.faceAreas.raw().sum();
        double scale = 1.0 / std::sqrt(totalArea);
        for (geometrycentral::surface::Vertex v : mesh.vertices())
        {
            geom.vertexPositions[v] *= scale;
        }
        geom.refreshQuantities();
    }

    inline SyntheticMesh makeIcosphere(int subdivisions = 2)
    {
        using geometrycentral::Vector3;
        const double t = (1.0 + std::sqrt(5.0)) / 2.0;

        std::vector<Vector3> verts = {
            {-1, t, 0}, {1, t, 0}, {-1, -t, 0}, {1, -t, 0},
            {0, -1, t}, {0, 1, t}, {0, -1, -t}, {0, 1, -t},
            {t, 0, -1}, {t, 0, 1}, {-t, 0, -1}, {-t, 0, 1}
        };
        for (auto& v : verts) v = v.normalize();

        std::vector<std::vector<size_t>> faces = {
            {0, 11, 5}, {0, 5, 1}, {0, 1, 7}, {0, 7, 10}, {0, 10, 11},
            {1, 5, 9}, {5, 11, 4}, {11, 10, 2}, {10, 7, 6}, {7, 1, 8},
            {3, 9, 4}, {3, 4, 2}, {3, 2, 6}, {3, 6, 8}, {3, 8, 9},
            {4, 9, 5}, {2, 4, 11}, {6, 2, 10}, {8, 6, 7}, {9, 8, 1}
        };

        for (int s = 0; s < subdivisions; ++s)
        {
            std::map<std::pair<size_t, size_t>, size_t> midCache;
            auto getMid = [&](size_t a, size_t b) -> size_t {
                auto key = (a < b) ? std::make_pair(a, b) : std::make_pair(b, a);
                auto it = midCache.find(key);
                if (it != midCache.end()) return it->second;
                Vector3 m = (verts[a] + verts[b]).normalize();
                size_t idx = verts.size();
                verts.push_back(m);
                midCache[key] = idx;
                return idx;
            };

            std::vector<std::vector<size_t>> nextFaces;
            nextFaces.reserve(faces.size() * 4);
            for (const auto& f : faces)
            {
                size_t a = f[0], b = f[1], c = f[2];
                size_t ab = getMid(a, b);
                size_t bc = getMid(b, c);
                size_t ca = getMid(c, a);
                nextFaces.push_back({a, ab, ca});
                nextFaces.push_back({b, bc, ab});
                nextFaces.push_back({c, ca, bc});
                nextFaces.push_back({ab, bc, ca});
            }
            faces = std::move(nextFaces);
        }

        SyntheticMesh out;
        std::tie(out.mesh, out.geom) =
            geometrycentral::surface::makeManifoldSurfaceMeshAndGeometry(faces, verts);
        normalizeUnitArea(*out.mesh, *out.geom);
        return out;
    }

    // Generates a closed genus-1 torus with Nu x Nv grid vertices.
    // Parametric angles u = 2*pi*i/Nu, v = 2*pi*j/Nv.
    // Conformal aspect ratio for revolution torus: tau = sqrt((R/r)^2 - 1).
    inline SyntheticMesh makeTorus(
        size_t Nu,
        size_t Nv,
        double R = std::sqrt(2.0),
        double r = 1.0,
        const std::function<geometrycentral::Vector3(double, double, const geometrycentral::Vector3&)>& deform = nullptr,
        double uPhaseShift = 0.0,
        double vPhaseShift = 0.0)
    {
        using geometrycentral::Vector2;
        using geometrycentral::Vector3;

        std::vector<Vector3> verts(Nu * Nv);
        std::vector<Vector2> uvs(Nu * Nv);

        auto idx = [Nv](size_t i, size_t j) { return i * Nv + j; };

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
                if (deform)
                {
                    p = deform(u, v, p);
                }
                verts[idx(i, j)] = p;
                uvs[idx(i, j)] = Vector2{uFrac, vFrac};
            }
        }

        std::vector<std::vector<size_t>> faces;
        faces.reserve(2 * Nu * Nv);
        for (size_t i = 0; i < Nu; ++i)
        {
            size_t in = (i + 1) % Nu;
            for (size_t j = 0; j < Nv; ++j)
            {
                size_t jn = (j + 1) % Nv;
                size_t a = idx(i, j);
                size_t b = idx(in, j);
                size_t c = idx(in, jn);
                size_t d = idx(i, jn);
                // Alternating diagonal avoids directional bias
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
        std::tie(out.mesh, out.geom) =
            geometrycentral::surface::makeManifoldSurfaceMeshAndGeometry(faces, verts);
        normalizeUnitArea(*out.mesh, *out.geom);
        out.uv = std::move(uvs);
        return out;
    }

    // Generates a clean, smooth, closed genus-2 double torus by bridging two tori
    // along an 8-vertex boundary loop (removing a 2x2 quad patch on each torus).
    // With Nu=16, Nv=12, nBridgeRings=2: 398 vertices, 800 faces, exact genus 2.
    inline SyntheticMesh makeDoubleTorus(
        size_t Nu = 16,
        size_t Nv = 12,
        double R = 1.0,
        double r = 0.42,
        double centerOffset = 1.68,
        size_t nBridgeRings = 2,
        int taubinIters = 4,
        const std::function<geometrycentral::Vector3(const geometrycentral::Vector3&)>& deform = nullptr)
    {
        using geometrycentral::Vector3;
        if (Nu < 8 || (Nu % 2) != 0 || Nv < 6 || (Nv % 2) != 0)
        {
            throw std::runtime_error("makeDoubleTorus requires even Nu >= 8 and even Nv >= 6");
        }

        // Build left torus centered at (-centerOffset, 0, 0) with hole centered at (i=0, j=0) (+x equator)
        // Build right torus centered at (+centerOffset, 0, 0) with hole centered at (i=Nu/2, j=0) (-x equator)
        const size_t iL_hole = 0;
        const size_t jL_hole = 0;
        const size_t iR_hole = Nu / 2;
        const size_t jR_hole = 0;

        auto mod = [](int a, size_t n) -> size_t {
            int m = a % static_cast<int>(n);
            return static_cast<size_t>(m < 0 ? m + static_cast<int>(n) : m);
        };

        std::vector<Vector3> verts;
        std::vector<int> leftIdx(Nu * Nv, -1);
        std::vector<int> rightIdx(Nu * Nv, -1);

        auto gridId = [Nv](size_t i, size_t j) { return i * Nv + j; };

        for (size_t i = 0; i < Nu; ++i)
        {
            double u = 2.0 * M_PI * static_cast<double>(i) / static_cast<double>(Nu);
            for (size_t j = 0; j < Nv; ++j)
            {
                if (i == iL_hole && j == jL_hole) continue;
                double v = 2.0 * M_PI * static_cast<double>(j) / static_cast<double>(Nv);
                Vector3 p{
                    -centerOffset + (R + r * std::cos(v)) * std::cos(u),
                    (R + r * std::cos(v)) * std::sin(u),
                    r * std::sin(v)
                };
                leftIdx[gridId(i, j)] = static_cast<int>(verts.size());
                verts.push_back(p);
            }
        }

        for (size_t i = 0; i < Nu; ++i)
        {
            double u = 2.0 * M_PI * static_cast<double>(i) / static_cast<double>(Nu);
            for (size_t j = 0; j < Nv; ++j)
            {
                if (i == iR_hole && j == jR_hole) continue;
                double v = 2.0 * M_PI * static_cast<double>(j) / static_cast<double>(Nv);
                Vector3 p{
                    +centerOffset + (R + r * std::cos(v)) * std::cos(u),
                    (R + r * std::cos(v)) * std::sin(u),
                    r * std::sin(v)
                };
                rightIdx[gridId(i, j)] = static_cast<int>(verts.size());
                verts.push_back(p);
            }
        }

        std::vector<std::vector<size_t>> faces;
        auto addTorusFaces = [&](const std::vector<int>& vmap, size_t ih, size_t jh) {
            auto isRemovedQuad = [&](size_t i, size_t j) {
                size_t im1 = mod(static_cast<int>(ih) - 1, Nu);
                size_t jm1 = mod(static_cast<int>(jh) - 1, Nv);
                return (i == ih || i == im1) && (j == jh || j == jm1);
            };
            for (size_t i = 0; i < Nu; ++i)
            {
                size_t in = (i + 1) % Nu;
                for (size_t j = 0; j < Nv; ++j)
                {
                    if (isRemovedQuad(i, j)) continue;
                    size_t jn = (j + 1) % Nv;
                    size_t a = static_cast<size_t>(vmap[gridId(i, j)]);
                    size_t b = static_cast<size_t>(vmap[gridId(in, j)]);
                    size_t c = static_cast<size_t>(vmap[gridId(in, jn)]);
                    size_t d = static_cast<size_t>(vmap[gridId(i, jn)]);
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
        };

        addTorusFaces(leftIdx, iL_hole, jL_hole);
        addTorusFaces(rightIdx, iR_hole, jR_hole);

        // 8-vertex boundary rings ordered consistently in the (y, z) plane!
        // On left torus at u=0, +u points in +y, +v points in +z.
        // Walking CCW around the removed 2x2 patch from outside (+x view):
        //   (du, dv) = (-1,-1), (0,-1), (+1,-1), (+1,0), (+1,+1), (0,+1), (-1,+1), (-1,0)
        // Looking along +x, (y, z) goes: (-,-) -> (0,-) -> (+,-) -> (+,0) -> (+,+) -> (0,+) -> (-,+) -> (-,0) (CCW in yz!)
        // On right torus at u=pi, +u points in -y, +v points in +z!
        // So the matching (y, z) coordinates on the right torus have du_R = -du_L, dv_R = +dv_L!
        const int ringOffsetsL[8][2] = {
            {-1, -1}, {0, -1}, {1, -1}, {1, 0},
            {1, 1},   {0, 1},  {-1, 1}, {-1, 0}
        };

        std::vector<size_t> ringL(8), ringR(8);
        for (int k = 0; k < 8; ++k)
        {
            int duL = ringOffsetsL[k][0];
            int dvL = ringOffsetsL[k][1];
            size_t iL = mod(static_cast<int>(iL_hole) + duL, Nu);
            size_t jL = mod(static_cast<int>(jL_hole) + dvL, Nv);
            ringL[k] = static_cast<size_t>(leftIdx[gridId(iL, jL)]);

            // Opposite du so y matches on right torus (where cos(pi)=-1, d/du(sin u) = -1)
            size_t iR = mod(static_cast<int>(iR_hole) - duL, Nu);
            size_t jR = mod(static_cast<int>(jR_hole) + dvL, Nv);
            ringR[k] = static_cast<size_t>(rightIdx[gridId(iR, jR)]);
        }

        // Build intermediate bridge rings
        std::vector<std::vector<size_t>> rings;
        rings.push_back(ringL);
        for (size_t s = 1; s <= nBridgeRings; ++s)
        {
            double t = static_cast<double>(s) / static_cast<double>(nBridgeRings + 1);
            std::vector<size_t> ring(8);
            for (int k = 0; k < 8; ++k)
            {
                Vector3 pL = verts[ringL[k]];
                Vector3 pR = verts[ringR[k]];
                Vector3 p = (1.0 - t) * pL + t * pR;
                // Slight smooth waist pinch
                double pinch = 1.0 - 0.12 * std::sin(M_PI * t);
                p.y *= pinch;
                p.z *= pinch;
                ring[k] = verts.size();
                verts.push_back(p);
            }
            rings.push_back(std::move(ring));
        }
        rings.push_back(ringR);

        // Connect consecutive rings with outward-facing triangles.
        // Check orientation: along left torus boundary, the removed patch had interior edges
        // going CCW around the patch (in +x view), so the remaining torus faces traverse ringL[k+1] -> ringL[k].
        // Therefore, the bridge quad MUST traverse ring[s][k] -> ring[s][k+1] -> ring[s+1][k+1] -> ring[s+1][k]!
        // Let's double check normal of (p(s,k), p(s,k+1), p(s+1,k+1)):
        //   e1 = p(s, k+1) - p(s, k) (CCW in yz plane, e.g. +y at z < 0)
        //   e2 = p(s+1, k+1) - p(s, k+1) (+x direction)
        //   e1 x e2 = (+y) x (+x) = -z (points OUTWARD at bottom z < 0!) -> EXACT!
        for (size_t s = 0; s + 1 < rings.size(); ++s)
        {
            for (size_t k = 0; k < 8; ++k)
            {
                size_t kn = (k + 1) % 8;
                size_t a = rings[s][k];
                size_t b = rings[s][kn];
                size_t c = rings[s + 1][kn];
                size_t d = rings[s + 1][k];
                faces.push_back({a, b, c});
                faces.push_back({a, c, d});
            }
        }

        // Gentle Taubin smoothing to make bridge transitions smooth & isotropic
        if (taubinIters > 0)
        {
            std::vector<std::vector<size_t>> adj(verts.size());
            for (const auto& f : faces)
            {
                for (int e = 0; e < 3; ++e)
                {
                    size_t u = f[e];
                    size_t v = f[(e + 1) % 3];
                    adj[u].push_back(v);
                    adj[v].push_back(u);
                }
            }
            for (auto& nbrs : adj)
            {
                std::sort(nbrs.begin(), nbrs.end());
                nbrs.erase(std::unique(nbrs.begin(), nbrs.end()), nbrs.end());
            }

            auto lapStep = [&](double lambda) {
                std::vector<Vector3> next = verts;
                for (size_t i = 0; i < verts.size(); ++i)
                {
                    Vector3 avg{0, 0, 0};
                    for (size_t nb : adj[i]) avg += verts[nb];
                    avg /= static_cast<double>(adj[i].size());
                    next[i] = verts[i] + lambda * (avg - verts[i]);
                }
                verts = std::move(next);
            };
            for (int it = 0; it < taubinIters; ++it)
            {
                lapStep(0.35);
                lapStep(-0.36);
            }
        }

        if (deform)
        {
            for (auto& p : verts) p = deform(p);
        }

        SyntheticMesh out;
        std::tie(out.mesh, out.geom) =
            geometrycentral::surface::makeManifoldSurfaceMeshAndGeometry(faces, verts);
        normalizeUnitArea(*out.mesh, *out.geom);
        return out;
    }
} // namespace minimalmatching::testing
