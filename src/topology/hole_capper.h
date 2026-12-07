#pragma once

#include "matching/minimal_matching.h"

#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/surface_point.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <memory>
#include <vector>

namespace minimalmatching
{
    struct CappedMeshData
    {
        bool wasOpen = false;
        size_t origNV = 0;
        size_t origNF = 0;
        size_t numBoundaryLoops = 0;

        // For each boundary loop r in [0, numBoundaryLoops): ordered original vertex indices
        std::vector<std::vector<size_t>> boundaryLoopVertices;

        // Vertex index of the virtual cap center in `mesh` for each boundary loop r
        std::vector<size_t> capCenterVertices;

        // Maps capped vertex/face index -> boundary loop index r, or -1 if original element
        std::vector<int> vertexToCapLoop;
        std::vector<int> faceToCapLoop;

        std::unique_ptr<geometrycentral::surface::ManifoldSurfaceMesh> mesh;
        std::unique_ptr<geometrycentral::surface::VertexPositionGeometry> geom;
    };

    struct UncapStats
    {
        size_t totalOrigVertices = 0;
        size_t mappedDirectly = 0;
        size_t clampedFromCap = 0;
        size_t missing = 0;
        double meanClampDist = 0.0;
        double maxClampDist = 0.0;
        // Pairs of consecutive source boundary vertices, both clamped onto a target boundary loop,
        // that ended up closer than 1e-3 of the minimum-separation target along that loop
        // (effectively the same point). Recorded, never thrown; 0 for a sound result.
        size_t boundarySeparationViolations = 0;
    };

    // Close all b >= 1 boundary loops of an open manifold triangle mesh by inserting smooth
    // multi-ring virtual cap disks (preserving original vertex indices [0, origNV) and original
    // face indices [0, origNF) identically). If the input is already closed (b == 0), creates a
    // clean closed copy with wasOpen = false.
    CappedMeshData capOpenSurfaceMesh(
        geometrycentral::surface::ManifoldSurfaceMesh& openMesh,
        geometrycentral::surface::VertexPositionGeometry& openGeom,
        int laplacianSmoothIters = 15);

    // Match boundary loops {0..b-1} of A to {0..b-1} of B using normalized perimeters, intrinsic
    // spectral HKS signatures, optional user landmark geodesic distances, and optional 3D centroid proximity.
    // Returns perm where loop r of A matches loop perm[r] of B.
    std::vector<size_t> matchBoundaryLoops(
        const CappedMeshData& capA,
        const CappedMeshData& capB,
        const std::vector<Landmark>& userLandmarks = {},
        bool useExtrinsicProximity = false,
        int numThreads = 0);

    // Build curve Landmark pairs for all matched boundary loops (and optionally cap center pairs)
    // suitable for MinimalMatchingSolver::setLandmarks() on the capped closed meshes.
    std::vector<Landmark> buildBoundaryCurveLandmarks(
        const CappedMeshData& capA,
        const CappedMeshData& capB,
        const std::vector<size_t>& loopMatchAtoB,
        bool includeCapCenterLandmarks = true,
        double weight = 1.0);

    // Transfer a correspondence solved on capped closed meshes back onto the original open mesh,
    // clamping any original vertex that drifted slightly into a virtual cap face back onto the
    // corresponding boundary loop edge of the original open target mesh.
    geometrycentral::surface::VertexData<geometrycentral::surface::SurfacePoint> uncapCorrespondence(
        geometrycentral::surface::ManifoldSurfaceMesh& origOpenMeshSrc,
        geometrycentral::surface::ManifoldSurfaceMesh& origOpenMeshDst,
        geometrycentral::surface::VertexPositionGeometry& origOpenGeomDst,
        const CappedMeshData& capSrc,
        const CappedMeshData& capDst,
        const geometrycentral::surface::VertexData<geometrycentral::surface::SurfacePoint>& cappedMapSrcToDst,
        UncapStats* outStats = nullptr);
} // namespace minimalmatching
