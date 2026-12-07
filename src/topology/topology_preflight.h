#pragma once

#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <memory>
#include <string>
#include <vector>

namespace minimalmatching
{
    struct ShortLoopInfo
    {
        int index = 0;
        double length = 0.0;          // physical arc length along mesh edges (mm)
        std::vector<size_t> vertices; // ordered closed-loop vertex indices
    };

    struct MeshTopologyReport
    {
        std::string label;
        size_t nVertices = 0;
        size_t nFaces = 0;
        size_t nEdges = 0;
        size_t nComponents = 0;
        size_t nBoundaryLoops = 0;
        int genus = 0; // valid for single-component orientable surfaces (chi = 2 - 2g - b)
        bool isTriangular = true;
        double surfaceArea = 0.0;
        double bboxDiagonal = 0.0;
        double meanEdgeLength = 0.0;
        std::vector<ShortLoopInfo> shortestLoops;          // sorted ascending by physical length
        std::vector<std::vector<size_t>> boundaryLoopVerts; // ordered vertex indices per boundary loop
    };

    struct ComponentCleanupResult
    {
        // Marks a removed element in oldToNewVertex / oldToNewFace.
        static constexpr size_t kRemoved = static_cast<size_t>(-1);

        bool modified = false;
        size_t originalComponents = 0;
        size_t removedVertices = 0;
        size_t removedFaces = 0;

        // Filled only when `modified` is true (empty otherwise). Sized to the vertex / face count
        // of the mesh before cleanup: entry i is the index of old element i in the cleaned mesh,
        // or kRemoved. Kept elements keep their relative order (increasing old index).
        std::vector<size_t> oldToNewVertex;
        std::vector<size_t> oldToNewFace;
    };

    struct CohortTopologyCheck
    {
        bool compatible = true;
        int expectedGenus = 0;
        size_t expectedBoundaryLoops = 0;
        std::vector<size_t> mismatchedIndices;
        std::vector<MeshTopologyReport> reports;
        std::string diagnosticSummary;
    };

    // Inspect a surface mesh for vertex/face/component/boundary counts, genus, scale, and
    // (for single-component closed g >= 1 meshes) fast Erickson-Whittlesey shortest homology loops.
    MeshTopologyReport inspectMeshTopology(
        geometrycentral::surface::ManifoldSurfaceMesh& mesh,
        geometrycentral::surface::VertexPositionGeometry& geom,
        const std::string& label = "",
        bool computeShortLoops = true,
        size_t maxReportedLoops = 8);

    // If a mesh has multiple connected components (e.g. detached CT marching-cubes islands),
    // cleanly extract and replace (mesh, geom) with its largest face-connected manifold component.
    // Kept vertices and faces are renumbered in increasing old-index order, and the old -> new
    // index maps are returned so index-based data (e.g. .pinned landmarks) can be remapped.
    ComponentCleanupResult keepLargestConnectedComponent(
        std::unique_ptr<geometrycentral::surface::ManifoldSurfaceMesh>& mesh,
        std::unique_ptr<geometrycentral::surface::VertexPositionGeometry>& geom);

    // Validate uniform topology (single connected component, triangular, identical genus and
    // boundary loop count) across a pair or cohort of meshes, emitting a human-readable diagnostic.
    CohortTopologyCheck validateCohortTopology(const std::vector<MeshTopologyReport>& reports);
} // namespace minimalmatching
