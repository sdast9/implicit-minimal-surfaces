#pragma once

#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <memory>
#include <vector>

namespace minimalmatching
{
    struct DecimateOptions
    {
        size_t targetVertices = 1600;
        double maxNormalFlipCos = 0.25;      // reject collapse if dot(n_old, n_new) < this
        double maxAspectRatio = 12.0;        // reject collapse creating worse sliver triangles
        double isotropicLengthWeight = 1e-4; // soft edge-length regularizer for isotropic triangles
        bool protectShortHomologyLoops = true;
        size_t shortLoopMaxEdges = 28;       // protect EW homology loops with <= this many edges
        size_t minLoopVertices = 6;          // hard minimum distinct vertices per protected short loop
        double shortLoopCostMultiplier = 25.0;
        bool preserveBoundaries = false;
        bool verbose = false;
    };

    struct DecimateResult
    {
        std::unique_ptr<geometrycentral::surface::ManifoldSurfaceMesh> mesh;
        std::unique_ptr<geometrycentral::surface::VertexPositionGeometry> geom;

        // Maps each original input vertex index -> surviving decimated vertex index in [0, decNV)
        std::vector<size_t> origToDecimatedVertex;

        // For each decimated vertex in [0, decNV): list of original input vertex indices collapsed into it
        std::vector<std::vector<size_t>> clusterOrigVertices;

        // Exact closest point on the original input mesh for each decimated vertex
        // (enables exact ground-truth position transfer between meshes sharing original connectivity)
        std::vector<size_t> origFaceOfDecimatedVertex;
        std::vector<geometrycentral::Vector3> origBaryOfDecimatedVertex;
        double maxSurfaceDrift = 0.0;

        int origGenus = 0;
        int finalGenus = 0;
        size_t origBoundaryLoops = 0;
        size_t finalBoundaryLoops = 0;
        size_t collapsesPerformed = 0;
        size_t rejectedByLinkCondition = 0;
        size_t rejectedByLoopProtection = 0;
        size_t rejectedByGeometry = 0;
    };

    // Garland-Heckbert Quadric Error Metric (QEM) edge-collapse decimator with strict
    // link-condition check (lk(u) \cap lk(v) == lk(uv)), normal-flip & aspect-ratio guards,
    // and Erickson-Whittlesey short homology-loop protection (preserving exact genus g and
    // preventing narrow foramina from pinching into degenerate triangles).
    DecimateResult decimateTopologyPreserving(
        geometrycentral::surface::ManifoldSurfaceMesh& inputMesh,
        geometrycentral::surface::VertexPositionGeometry& inputGeom,
        const DecimateOptions& opts = {});
} // namespace minimalmatching
