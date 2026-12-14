#include <filesystem>

#include "geometrycentral/surface/meshio.h"
#include "geometrycentral/surface/surface_mesh_factories.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include "polyscope/polyscope.h"
#include "polyscope/surface_mesh.h"
#include "polyscope/curve_network.h"
#include "polyscope/point_cloud.h"

#include "atlas/cohort_atlas.h"
#include "atlas/shape_model.h"
#include "matching/coarse_to_fine.h"
#include "matching/minimal_matching.h"
#include "matching/spectral_initializer.h"
#include "topology/hole_capper.h"
#include "topology/topology_preflight.h"

#include <iterator>

#include "geometrycentral/surface/integer_coordinates_intrinsic_triangulation.h"
#include "geometrycentral/utilities/timing.h"

#include "utilities/hsl2rgb.h"
#include "utilities/IO.h"
#include "utilities/file_dialog.h"
#include "utilities/landmark_io.h"
#include "utilities/registration_qa.h"

#include <map>
#include "utilities/vtk_io.h"

template <typename T>
std::istream& operator>>(std::istream& is, std::vector<T>& v)
{
    std::copy(std::istream_iterator<T>(is), std::istream_iterator<T>(), std::back_inserter(v));
    return is;
}

#include "args/args.hxx"
#include "imgui.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
using std::chrono::duration;
using std::chrono::duration_cast;
using std::chrono::high_resolution_clock;
using std::chrono::milliseconds;
std::chrono::time_point<high_resolution_clock> t1, t2;
std::chrono::duration<double, std::milli> ms_fp;

using namespace geometrycentral;
using namespace geometrycentral::surface;

using namespace minimalmatching;

// == geometry-central data
std::unique_ptr<ManifoldSurfaceMesh> mesh_A, mesh_B;
std::unique_ptr<VertexPositionGeometry> extrinsic_geometry_A, extrinsic_geometry_B;
CappedMeshData capped_A, capped_B;
bool OPEN_SURFACE_CAPPED = false;
ManifoldSurfaceMesh *solve_mesh_A = nullptr, *solve_mesh_B = nullptr;
VertexPositionGeometry *solve_geometry_A = nullptr, *solve_geometry_B = nullptr;
std::unique_ptr<IntegerCoordinatesIntrinsicTriangulation> intrinsic_geometry_A, intrinsic_geometry_B;
UncapStats LAST_UNCAP_STATS_A, LAST_UNCAP_STATS_B;

VertexData<Vector3> embedding_A, embedding_B;
VertexData<Vector2> uvA, uvB;

VertexData<SurfacePoint> intrinsic_pos_A, intrinsic_pos_B;

// Polyscope data
polyscope::SurfaceMesh *psMesh_A, *psMesh_A_embedding;
polyscope::SurfaceMesh *psMesh_B, *psMesh_B_embedding;

bool ensureTargetMeshDisjoint = true;
Vector3 targetMeshTranslation{0, 0, 0};

// Solvers & parameters
float EPSCOEF = 100.0;
float DOUBLE_WELL_COEF = 1.0;
int BUNDLE_MODE = BundleType::SPIN;
int LAPLACIAN_DISCRETIZATION_MODE = DiscretizationType::FEM;
int MASS_DISCRETIZATION_MODE = DiscretizationType::FEM;
int DOUBLE_WELL_MODE = DoubleWellDiscretizationType::EDGE;
int CURVATURE_FORM_A = CurvatureType::GAUSSIAN;
int CURVATURE_FORM_B = CurvatureType::GAUSSIAN;

// Genus >= 1 solver & CLI state
int POINCARE_BASE_CURVATURE_MODE = static_cast<int>(BaseCurvatureMode::ARAKELOV);
int INIT_MODE = static_cast<int>(InitMode::AUTO);
bool INIT_MODE_EXPLICIT = false;
bool OPTIMIZE_FLAT_HOLONOMY = true;
bool SUPPLEMENT_AUTO_ANCHORS = false;
bool INIT_FLAT_HOLONOMY_FROM_MAP = true;
std::vector<double> EPS_SCHEDULE;
bool EPS_OVERRIDDEN = false;
std::string PHI_INPUT_PATH = "";
std::string PHI_OUTPUT_PATH = "";
std::string METRICS_JSON_PATH = "";
std::string PHI_STATUS_MSG = "";
ExtractionStats LAST_EXTRACTION_STATS;

// Phase 3 Pairwise Pre-Flight, Curve Landmarks, Morphing & Unified GUI state
bool HAVE_PAIRWISE_MESHES = false;
bool KEEP_LARGEST_COMPONENT = false;
bool ALLOW_INCOMPLETE = false; // --allow-incomplete: exit 0 even when the quality check fails
MeshTopologyReport TOPO_REPORT_A, TOPO_REPORT_B;
CohortTopologyCheck PAIRWISE_TOPO_CHECK;
bool HAVE_PAIRWISE_CORR = false;
int EXPORT_MORPH_FRAMES = 0;
int MORPH_MODE = static_cast<int>(MorphMode::LINEAR);
bool MORPH_PROCRUSTES_ALIGN = true;
float MORPH_T = 0.0f;
int GUI_MORPH_EXPORT_FRAMES = 11;
SurfaceMorpher PAIRWISE_MORPHER;
polyscope::SurfaceMesh* psMesh_Morph = nullptr;
std::vector<size_t> pendingCurveWaypointsA, pendingCurveWaypointsB;
char PAIR_MESH_A_PATH_BUF[512] = "";
char PAIR_MESH_B_PATH_BUF[512] = "";
std::string PAIR_LOAD_STATUS_MSG = "";
char LM_PATH_BUF_A[512] = "";
char LM_PATH_BUF_B[512] = "";
std::string LANDMARK_STATUS_MSG = "";
std::string MORPH_STATUS_MSG = "";

// Phase 3 Cohort Atlas & SSM GUI state
bool LAUNCH_ATLAS_TAB = false;
char ATLAS_COHORT_PATH_BUF[512] = "";
char ATLAS_OUTPUT_DIR_BUF[512] = "atlas_export";
char ATLAS_LOAD_DIR_BUF[512] = "";
char PROJ_SUBJECT_PATH_BUF[512] = "";
int ATLAS_OUTER_ITERS = 2;
int ATLAS_SPACE_MODE = 0; // 0 = Shape Space, 1 = Form Space
int ATLAS_INIT_MODE = static_cast<int>(InitMode::AUTO);
int ATLAS_PCA_EXPORT_MODES = 5;
bool ATLAS_KEEP_LARGEST = false;
std::vector<SubjectEntry> atlasEntries;
std::vector<std::unique_ptr<ManifoldSurfaceMesh>> atlasLoadedMeshes;
std::vector<std::unique_ptr<VertexPositionGeometry>> atlasLoadedGeoms;
CohortTopologyCheck atlasPreflight;
bool HAVE_ATLAS_PREFLIGHT = false;
CohortAtlasResult ATLAS_RESULT;
std::unique_ptr<ManifoldSurfaceMesh> loadedAtlasTemplateMesh;
std::unique_ptr<VertexPositionGeometry> loadedAtlasTemplateGeom;
ManifoldSurfaceMesh* activeAtlasTemplateMesh = nullptr;
VertexPositionGeometry* activeAtlasTemplateGeom = nullptr;
ShapeModel activeShapeModel;
bool HAVE_ATLAS_MODEL = false;
std::vector<float> pcaSliderSigmas;
int activeAtlasColorMode = 0; // 0 = Pointwise Variance, 1 = RMS Displacement
int selectedAtlasSubject = 0;
bool overlaySelectedSubject = false;
float subjectMorphT = 0.0f;
SurfaceMorpher atlasSubjectMorpher;
int atlasSubjectMorpherIdx = -1;
polyscope::SurfaceMesh* psAtlasTemplate = nullptr;
polyscope::SurfaceMesh* psAtlasSubjectOverlay = nullptr;
polyscope::SurfaceMesh* psAtlasProjected = nullptr;
std::string ATLAS_STATUS_MSG = "";
std::string PROJECTION_STATUS_MSG = "";

// Phase 2B Coarse-to-Fine & Banded Solver state
bool USE_COARSE_TO_FINE = false;
bool COARSE_TO_FINE_AUTO = false;
size_t COARSE_TARGET_VERTS = 1600;
int BAND_RINGS = 0; // 0 = auto clamp(ceil(2.5 * h_c / h_f), 5, 8)
int CLI_MAX_ITERS = -1;
int CLI_NUM_THREADS = 0;
bool HAVE_C2F_RESULT = false;
CoarseToFineResult LAST_C2F_RESULT;
std::vector<OptimizerStage> DENSE_OPTIMIZER_STAGES;
VertexData<SurfacePoint> C2F_EXT_POS_A, C2F_EXT_POS_B;
bool HAS_EXPLICIT_FINE_PHI = false;
Eigen::MatrixXi EXPLICIT_FINE_PHI;

std::unique_ptr<MinimalMatchingSolver> minimalMatcher;

// Directory load variables
std::string INPUT_DIR = "";
std::string OUTPUT_DIR = "export";

std::string MESHNAME_A = "Source Mesh (A)";
std::string MESHNAME_B = "Target Mesh (B)";

std::string OUTPUT_FILENAME_A;
std::string OUTPUT_FILENAME_B;

std::string LANDMARKS_EXTENSION = ".pinned";

// Text field for a filesystem path with a "Browse..." button in front of it that opens
// a native chooser (macOS). The button is hidden where no chooser is available. Picking
// a path overwrites the buffer; cancelling leaves it untouched; a path too long for the
// buffer is rejected with a message under the field rather than silently truncated.
static std::string BROWSE_ERROR_ID;
static std::string BROWSE_ERROR_MSG;
static bool pathInputWithBrowse(const char* label, char* buf, size_t bufSize, file_dialog::PickMode mode,
                                const char* dialogTitle)
{
    bool picked = false;
    ImGui::PushID(label);
    if (file_dialog::fileDialogAvailable())
    {
        const ImGuiStyle& style = ImGui::GetStyle();
        const float btnW = ImGui::CalcTextSize("Browse...").x + 2.0f * style.FramePadding.x;
        const float fieldW = std::max(60.0f, ImGui::CalcItemWidth() - btnW - style.ItemInnerSpacing.x);
        if (ImGui::Button("Browse..."))
        {
            std::string chosen;
            if (file_dialog::pickPath(mode, dialogTitle, buf, chosen))
            {
                if (chosen.size() + 1 > bufSize)
                {
                    BROWSE_ERROR_ID = label;
                    BROWSE_ERROR_MSG = "Path too long (" + std::to_string(chosen.size()) + " chars, max " +
                                       std::to_string(bufSize - 1) + "): " + chosen;
                }
                else
                {
                    std::memcpy(buf, chosen.c_str(), chosen.size() + 1);
                    if (BROWSE_ERROR_ID == label) BROWSE_ERROR_MSG.clear();
                    picked = true;
                }
            }
        }
        ImGui::SameLine(0.0f, style.ItemInnerSpacing.x);
        ImGui::SetNextItemWidth(fieldW);
    }
    ImGui::InputText(label, buf, bufSize);
    if (!BROWSE_ERROR_MSG.empty() && BROWSE_ERROR_ID == label)
    {
        ImGui::TextColored(ImVec4(1.0f, 0.4f, 0.4f, 1.0f), "%s", BROWSE_ERROR_MSG.c_str());
    }
    ImGui::PopID();
    return picked;
}

// Defined next to main(); gives two inputs that share a file stem distinct display and output names.
static void disambiguateMeshNames(const std::string& pathA, const std::string& pathB,
                                  std::string& nameA, std::string& nameB);
// Defined next to main(); loads a mesh or throws one message naming the file and the likely cause.
static void readInputMeshOrThrow(const std::string& path,
                                 std::unique_ptr<ManifoldSurfaceMesh>& outMesh,
                                 std::unique_ptr<VertexPositionGeometry>& outGeom,
                                 MeshFileInfo* outInfo = nullptr);

// What each input file said about itself (coordinate system) and how component cleanup renumbered its
// vertices. Landmark loading needs both: fiducials are converted to the mesh's coordinate system, and
// index-based (.pinned) landmarks are remapped through the cleanup map.
MeshFileInfo MESH_INFO_A, MESH_INFO_B;
std::vector<size_t> CLEANUP_OLD_TO_NEW_A, CLEANUP_OLD_TO_NEW_B; // empty = vertex numbering unchanged

// Which solver produced the correspondence currently held. Recorded when the map is produced; it must not
// be re-derived from the solver-mode toggle, which the user can change afterwards.
enum class CorrSource { None, CoarseToFine, Dense };
CorrSource CORR_SOURCE = CorrSource::None;
std::string LANDMARKS_FILENAME_A;
std::string LANDMARKS_FILENAME_B;

bool VERBOSE = true;
bool HEADLESS;
bool MULTIRESOLUTION = false;

// Manage a list of landmarks
std::vector<Landmark> landmarks;
std::vector<Landmark> boundaryLandmarks;
bool useSingularityPinning = true;

std::vector<Landmark> reindexLandmarksForIntrinsic(const std::vector<Landmark>& srcLms)
{
    std::vector<Landmark> out;
    out.reserve(srcLms.size());
    if (!intrinsic_geometry_A || !intrinsic_geometry_B) return out;
    for (const Landmark& lm : srcLms)
    {
        Landmark conv;
        conv.weight = lm.weight;
        auto nearestVertIdxOf = [](const SurfacePoint& sp) -> size_t {
            if (sp.type == SurfacePointType::Vertex) return sp.vertex.getIndex();
            if (sp.type == SurfacePointType::Edge)
                return (sp.tEdge < 0.5) ? sp.edge.firstVertex().getIndex() : sp.edge.secondVertex().getIndex();
            if (sp.type == SurfacePointType::Face)
            {
                Halfedge h0 = sp.face.halfedge();
                Vertex verts[3] = {h0.tailVertex(), h0.next().tailVertex(), h0.next().next().tailVertex()};
                double b[3] = {sp.faceCoords.x, sp.faceCoords.y, sp.faceCoords.z};
                int best = 0;
                if (b[1] > b[best]) best = 1;
                if (b[2] > b[best]) best = 2;
                return verts[best].getIndex();
            }
            return 0;
        };
        for (const SurfacePoint& sp : lm.pt_A)
        {
            if (sp != SurfacePoint())
            {
                conv.pt_A.emplace_back(intrinsic_geometry_A->intrinsicMesh->vertex(nearestVertIdxOf(sp)));
            }
        }
        for (const SurfacePoint& sp : lm.pt_B)
        {
            if (sp != SurfacePoint())
            {
                conv.pt_B.emplace_back(intrinsic_geometry_B->intrinsicMesh->vertex(nearestVertIdxOf(sp)));
            }
        }
        if (!conv.pt_A.empty() && !conv.pt_B.empty())
        {
            out.push_back(std::move(conv));
        }
    }
    return out;
}

void applyLandmarksToDenseSolver(bool includeUserLandmarks)
{
    if (!minimalMatcher) return;
    std::vector<Landmark> combined;
    if (includeUserLandmarks)
    {
        combined.insert(combined.end(), landmarks.begin(), landmarks.end());
    }
    if (OPEN_SURFACE_CAPPED)
    {
        combined.insert(combined.end(), boundaryLandmarks.begin(), boundaryLandmarks.end());
    }
    minimalMatcher->setLandmarks(reindexLandmarksForIntrinsic(combined));
}

VertexData<Vector3> domainColoring(VertexData<Vector3>& z)
{
    auto l = [&](double r)
    {
        return (2. / M_PI) * atan(r);
        return (r * r) / (r * r + 1);
    };

    VertexData<Vector3> c(*z.getMesh(), Vector3{0, 0, 0});
    for (Vertex v : z.getMesh()->vertices())
    {
        Vector2 zv{z[v].x, z[v].y};
        double arg = zv.arg() + 2. * M_PI / 3.;
        double len = z[v].norm();

        arg = fmod(arg + 2. * M_PI, 2. * M_PI);
        arg /= 2. * M_PI;

        auto cv = hsl2rgb(arg, 1., l(len));
        c[v] = Vector3{cv.r, cv.g, cv.b};
    }
    return c;
}

void visualizeSlice(Vertex v_A, Vertex v_B)
{
    auto& m_A = *mesh_A;
    auto& m_B = *mesh_B;

    VertexData<Vector3> z_vA(m_B, Vector3{0, 0, 0});
    VertexData<Vector3> z_vB(m_A, Vector3{0, 0, 0});

    VertexData<double> norm_vA(m_B, 0);
    VertexData<double> norm_vB(m_A, 0);

    for (Vertex v : m_A.vertices())
    {
        z_vB[v] = Vector3{
            minimalMatcher->currentSection(minimalMatcher->vertexIndex(v, v_B)).real(),
            minimalMatcher->currentSection(minimalMatcher->vertexIndex(v, v_B)).imag(),
            1
        };
        norm_vB[v] = z_vB[v].norm();
    }

    for (Vertex v : m_B.vertices())
    {
        z_vA[v] = Vector3{
            minimalMatcher->currentSection(minimalMatcher->vertexIndex(v_A, v)).real(),
            minimalMatcher->currentSection(minimalMatcher->vertexIndex(v_A, v)).imag(),
            1
        };
        norm_vA[v] = z_vA[v].norm();
    }

    auto c_A = domainColoring(z_vB);
    auto c_B = domainColoring(z_vA);

    psMesh_A->addVertexScalarQuantity("Section norm slice", norm_vB);
    psMesh_B->addVertexScalarQuantity("Section norm slice", norm_vA);
}

void runInitialization()
{
    minimalMatcher->options.supplementAutoAnchors = SUPPLEMENT_AUTO_ANCHORS;
    const auto mode = static_cast<InitMode>(INIT_MODE);
    if (mode == InitMode::AUTO)
    {
        PhiInferenceResult phiRes;
        InitMode chosen = minimalMatcher->autoInitialization(
            solve_geometry_A->vertexPositions, solve_geometry_B->vertexPositions, true, &phiRes);
        std::cout << "[AutoInit] Selected "
                  << (chosen == InitMode::PROCRUSTES ? "PROCRUSTES" : "SPECTRAL");
        if (minimalMatcher->genus() >= 1)
        {
            std::cout << " | Consensus Phi: symplectic=" << (phiRes.symplecticAtoB ? "YES" : "NO")
                      << ", reverseConsistent=" << (phiRes.reverseConsistent ? "YES" : "NO")
                      << ", unanimous=" << phiRes.unanimousColsAtoB << "/" << (2 * minimalMatcher->genus())
                      << ", repaired=" << phiRes.repairedColsAtoB;
        }
        std::cout << std::endl;
    }
    else if (mode == InitMode::SPECTRAL)
    {
        PhiInferenceResult phiRes;
        minimalMatcher->spectralInitialization(true, &phiRes);
        if (minimalMatcher->genus() >= 1)
        {
            std::cout << "[SpectralInit] Consensus Phi: symplectic=" << (phiRes.symplecticAtoB ? "YES" : "NO")
                      << ", reverseConsistent=" << (phiRes.reverseConsistent ? "YES" : "NO")
                      << ", unanimous=" << phiRes.unanimousColsAtoB << "/" << (2 * minimalMatcher->genus())
                      << ", repaired=" << phiRes.repairedColsAtoB << std::endl;
        }
    }
    else if (mode == InitMode::PROCRUSTES)
    {
        PhiInferenceResult phiRes;
        auto proc = minimalMatcher->procrustesInitialization(
            solve_geometry_A->vertexPositions, solve_geometry_B->vertexPositions, true, &phiRes);
        std::cout << "[ProcrustesInit] scale=" << proc.scale << ", rmsSurfaceErr=" << proc.rmsSurfaceErr;
        if (minimalMatcher->genus() >= 1)
        {
            std::cout << ", symplectic=" << (phiRes.symplecticAtoB ? "YES" : "NO")
                      << ", reverseConsistent=" << (phiRes.reverseConsistent ? "YES" : "NO");
        }
        std::cout << std::endl;
    }
    else
    {
        minimalMatcher->closestPointInitialization(solve_geometry_A->vertexPositions,
                                                   solve_geometry_B->vertexPositions);
    }
}

void solve()
{
    auto& options = minimalMatcher->options;
    if (minimalMatcher->genus() >= 1)
    {
        options.poincareBaseCurvature = static_cast<BaseCurvatureMode>(POINCARE_BASE_CURVATURE_MODE);
        options.optimizeFlatHolonomy = OPTIMIZE_FLAT_HOLONOMY;
        options.initializeFlatHolonomyFromMap = INIT_FLAT_HOLONOMY_FROM_MAP;
    }
    else
    {
        options.bundleType = static_cast<BundleType>(BUNDLE_MODE);
        options.laplacianType = static_cast<DiscretizationType>(LAPLACIAN_DISCRETIZATION_MODE);
        options.massMatrixType = static_cast<DiscretizationType>(MASS_DISCRETIZATION_MODE);
        options.doubleWellType = static_cast<DoubleWellDiscretizationType>(DOUBLE_WELL_MODE);
    }
    DENSE_OPTIMIZER_STAGES.clear();
    auto runStage = [](double eps) {
        minimalMatcher->optimize(eps);
        DENSE_OPTIMIZER_STAGES.push_back({"dense", eps, minimalMatcher->lastLbfgsRet, minimalMatcher->lastLbfgsIters});
    };
    if (EPS_SCHEDULE.empty()) runStage(EPSCOEF);
    else for (double eps : EPS_SCHEDULE) runStage(eps);
}

const std::vector<OptimizerStage>& pairwiseOptimizerStages()
{
    return (USE_COARSE_TO_FINE && HAVE_C2F_RESULT) ? LAST_C2F_RESULT.stats.optimizerStages : DENSE_OPTIMIZER_STAGES;
}

void refreshSolver()
{
    if (minimalMatcher->genus() >= 1)
    {
        const BaseCurvatureMode desiredMode = static_cast<BaseCurvatureMode>(POINCARE_BASE_CURVATURE_MODE);
        const bool curvChanged = (minimalMatcher->options.poincareBaseCurvature != desiredMode);
        minimalMatcher->options.poincareBaseCurvature = desiredMode;
        minimalMatcher->options.optimizeFlatHolonomy = OPTIMIZE_FLAT_HOLONOMY;
        minimalMatcher->options.supplementAutoAnchors = SUPPLEMENT_AUTO_ANCHORS;
        minimalMatcher->options.initializeFlatHolonomyFromMap = INIT_FLAT_HOLONOMY_FROM_MAP;
        minimalMatcher->options.laplacianType = DiscretizationType::DEC;
        minimalMatcher->options.massMatrixType = DiscretizationType::DEC;
        minimalMatcher->options.doubleWellType = DoubleWellDiscretizationType::VERTEX;

        if (curvChanged && minimalMatcher->poincare().isBuilt())
        {
            minimalMatcher->rebuildPoincareBundle();
        }
        return;
    }

    bool anyChanged = false;
    if (minimalMatcher->options.bundleType != BUNDLE_MODE)
        anyChanged = true;

    if (minimalMatcher->options.laplacianType != LAPLACIAN_DISCRETIZATION_MODE)
        anyChanged = true;

    if (minimalMatcher->options.massMatrixType != MASS_DISCRETIZATION_MODE)
        anyChanged = true;

    if (minimalMatcher->options.curvatureAType != CURVATURE_FORM_A)
        anyChanged = true;

    if (minimalMatcher->options.curvatureBType != CURVATURE_FORM_B)
        anyChanged = true;

    minimalMatcher->options.bundleType = static_cast<BundleType>(BUNDLE_MODE);
    minimalMatcher->options.laplacianType = static_cast<DiscretizationType>(LAPLACIAN_DISCRETIZATION_MODE);
    minimalMatcher->options.massMatrixType = static_cast<DiscretizationType>(MASS_DISCRETIZATION_MODE);
    minimalMatcher->options.curvatureAType = static_cast<CurvatureType>(CURVATURE_FORM_A);
    minimalMatcher->options.curvatureBType = static_cast<CurvatureType>(CURVATURE_FORM_B);

    if (anyChanged)
    {
        if (BUNDLE_MODE == SPIN)
            minimalMatcher->buildSpinConnections();
        else if (BUNDLE_MODE == SKYSCRAPER)
            minimalMatcher->buildSkyscraperConnections();
    }
}

bool ensureDirectoryExists(const std::filesystem::path& dirPath)
{
    if (dirPath.empty()) return true;
    std::error_code error;
    if (std::filesystem::exists(dirPath, error))
    {
        return std::filesystem::is_directory(dirPath, error);
    }
    return std::filesystem::create_directories(dirPath, error);
}

// Fingerprints of the two homology bases a .phi file was written for. They are stored as comment lines
//   # basis-A <16 hex digits>
//   # basis-B <16 hex digits>
// so files without them (and readers that do not know them) keep working.
std::string PHI_FILE_BASIS_A, PHI_FILE_BASIS_B; // from the last .phi file read ("" if the file had none)

bool loadRawPhiMatrix(const std::string& path, int g, Eigen::MatrixXi& outPhi, std::string& errMsg)
{
    PHI_FILE_BASIS_A.clear();
    PHI_FILE_BASIS_B.clear();
    const int twoG = 2 * g;
    if (g < 1)
    {
        errMsg = "Phi files are only applicable for genus >= 1 meshes.";
        return false;
    }

    std::ifstream in(path);
    if (!in)
    {
        errMsg = "Could not open Phi file: " + path;
        return false;
    }

    std::vector<int> vals;
    std::string line;
    while (std::getline(in, line))
    {
        const size_t hashPos = line.find('#');
        if (hashPos != std::string::npos)
        {
            std::istringstream comment(line.substr(hashPos + 1));
            std::string key, value;
            if (comment >> key >> value)
            {
                if (key == "basis-A") PHI_FILE_BASIS_A = value;
                else if (key == "basis-B") PHI_FILE_BASIS_B = value;
            }
            line = line.substr(0, hashPos);
        }
        std::istringstream iss(line);
        int v = 0;
        while (iss >> v)
        {
            vals.push_back(v);
        }
    }

    const size_t expected = static_cast<size_t>(twoG * twoG);
    if (vals.size() != expected)
    {
        errMsg = "Phi file " + path + " contains " + std::to_string(vals.size()) +
                 " integers, expected " + std::to_string(expected) + " (" +
                 std::to_string(twoG) + "x" + std::to_string(twoG) + ").";
        return false;
    }

    outPhi.resize(twoG, twoG);
    for (int r = 0; r < twoG; ++r)
    {
        for (int c = 0; c < twoG; ++c)
        {
            outPhi(r, c) = vals[static_cast<size_t>(r * twoG + c)];
        }
    }
    return true;
}

bool loadPhiFile(const std::string& path, Eigen::MatrixXi& outPhi, std::string& errMsg)
{
    const int g = minimalMatcher->genus();
    if (!loadRawPhiMatrix(path, g, outPhi, errMsg))
    {
        return false;
    }

    // A Phi matrix only means something in the bases it was written for.
    const std::string basisA = minimalMatcher->cohomologyA().basisFingerprint();
    const std::string basisB = minimalMatcher->cohomologyB().basisFingerprint();
    if ((!PHI_FILE_BASIS_A.empty() && PHI_FILE_BASIS_A != basisA) || (!PHI_FILE_BASIS_B.empty() && PHI_FILE_BASIS_B != basisB))
    {
        errMsg = "Phi file " + path + " was written for a different homology basis (file: " + PHI_FILE_BASIS_A + " / " +
                 PHI_FILE_BASIS_B + ", these meshes: " + basisA + " / " + basisB +
                 "). The meshes were re-exported, remeshed or re-ordered since it was saved; delete the file to infer Phi again.";
        return false;
    }
    if (PHI_FILE_BASIS_A.empty() || PHI_FILE_BASIS_B.empty())
    {
        std::cerr << "[Phi] Warning: " << path << " carries no basis fingerprint, so it cannot be checked against these "
                  << "meshes. Files written by this version carry one." << std::endl;
    }

    const auto& J_A = minimalMatcher->cohomologyA().J;
    const auto& J_B = minimalMatcher->cohomologyB().J;
    if (!CohomologyBasis::isSymplectic(outPhi, J_A, J_B))
    {
        Eigen::MatrixXi res = outPhi.transpose() * J_B * outPhi - J_A;
        std::ostringstream oss;
        oss << "Phi loaded from " << path << " is NOT symplectic (Phi^T * J_B * Phi != J_A).\n"
            << "Phi:\n" << outPhi << "\nResidual:\n" << res;
        errMsg = oss.str();
        return false;
    }
    return true;
}

bool savePhiFile(const std::string& path, const Eigen::MatrixXi& Phi, std::string& errMsg,
                 const std::string& basisA = "", const std::string& basisB = "")
{
    const std::filesystem::path p(path);
    if (p.has_parent_path() && !ensureDirectoryExists(p.parent_path()))
    {
        errMsg = "Failed to create directory for Phi file: " + p.parent_path().string();
        return false;
    }

    std::ofstream out(path);
    if (!out)
    {
        errMsg = "Could not open Phi file for writing: " + path;
        return false;
    }

    if (!basisA.empty() && !basisB.empty())
    {
        out << "# Homology map Phi (rows: basis of B, columns: basis of A). Valid only for the bases named below.\n";
        out << "# basis-A " << basisA << "\n";
        out << "# basis-B " << basisB << "\n";
    }
    for (Eigen::Index r = 0; r < Phi.rows(); ++r)
    {
        for (Eigen::Index c = 0; c < Phi.cols(); ++c)
        {
            if (c > 0) out << ' ';
            out << Phi(r, c);
        }
        out << '\n';
    }
    return static_cast<bool>(out);
}

void extractOpenSafeSurfacePoints(VertexData<SurfacePoint>& outExtPosA,
                                  VertexData<SurfacePoint>& outExtPosB);

// Lists the vertices that have no correspondence next to a mapped mesh (also removes a stale list).
static void writeUnmappedVertexList(const std::string& mappedMeshPath, const std::vector<size_t>& unmapped)
{
    const std::string listPath = mappedMeshPath + ".unmapped_vertices.txt";
    std::error_code ec;
    if (unmapped.empty())
    {
        std::filesystem::remove(listPath, ec);
        return;
    }
    std::ofstream out(listPath);
    out << "# 0-based indices of vertices with no correspondence in " << mappedMeshPath << "\n";
    for (size_t i : unmapped) out << i << "\n";
}

// Writes the two mapped meshes. Returns false if nothing could be written.
// A vertex with no correspondence keeps its own position and is flagged: 0 in the mapped_valid point array
// (VTK output) and listed in <file>.unmapped_vertices.txt. It used to be written at the origin with zero
// displacement, which reads as a perfect match.
bool saveOBJ()
{
    if (!mesh_A || !mesh_B) return false;
    if (!ensureDirectoryExists(OUTPUT_DIR))
    {
        std::cerr << "Failed to create the directory: " << OUTPUT_DIR << "!" << std::endl;
        return false;
    }

    // Export in unshifted physical coordinates with VTK POINT_DATA displacement fields for 3D Slicer
    VertexData<SurfacePoint> extPosA, extPosB;
    extractOpenSafeSurfacePoints(extPosA, extPosB);

    VertexData<Vector3> rawEmbA(*mesh_A, Vector3{0, 0, 0});
    VTKPointData pdA;
    VTKScalarField dispMagA{"displacement_mm", std::vector<double>(mesh_A->nVertices(), 0.0)};
    VTKVectorField dispVecA{"displacement_vec", std::vector<Vector3>(mesh_A->nVertices(), Vector3{0, 0, 0})};
    VTKScalarField validA{"mapped_valid", std::vector<double>(mesh_A->nVertices(), 1.0)};
    std::vector<size_t> unmappedA;
    for (Vertex v_A : mesh_A->vertices())
    {
        if (extPosA[v_A] == SurfacePoint())
        {
            rawEmbA[v_A] = extrinsic_geometry_A->vertexPositions[v_A];
            validA.values[v_A.getIndex()] = 0.0;
            unmappedA.push_back(v_A.getIndex());
            continue;
        }
        const Vector3 pMapped = extPosA[v_A].interpolate(extrinsic_geometry_B->vertexPositions);
        rawEmbA[v_A] = pMapped;
        const Vector3 d = pMapped - extrinsic_geometry_A->vertexPositions[v_A];
        dispMagA.values[v_A.getIndex()] = d.norm();
        dispVecA.values[v_A.getIndex()] = d;
    }
    pdA.scalars.push_back(std::move(dispMagA));
    pdA.scalars.push_back(std::move(validA));
    pdA.vectors.push_back(std::move(dispVecA));

    VertexPositionGeometry embedding_A_geom(*mesh_A, rawEmbA);
    writeSurfaceMeshAuto(*mesh_A, embedding_A_geom, OUTPUT_FILENAME_A, true, false, &pdA);
    writeUnmappedVertexList(OUTPUT_FILENAME_A, unmappedA);

    VertexData<Vector3> rawEmbB(*mesh_B, Vector3{0, 0, 0});
    VTKPointData pdB;
    VTKScalarField dispMagB{"displacement_mm", std::vector<double>(mesh_B->nVertices(), 0.0)};
    VTKVectorField dispVecB{"displacement_vec", std::vector<Vector3>(mesh_B->nVertices(), Vector3{0, 0, 0})};
    VTKScalarField validB{"mapped_valid", std::vector<double>(mesh_B->nVertices(), 1.0)};
    std::vector<size_t> unmappedB;
    for (Vertex v_B : mesh_B->vertices())
    {
        if (extPosB[v_B] == SurfacePoint())
        {
            rawEmbB[v_B] = extrinsic_geometry_B->vertexPositions[v_B];
            validB.values[v_B.getIndex()] = 0.0;
            unmappedB.push_back(v_B.getIndex());
            continue;
        }
        const Vector3 pMapped = extPosB[v_B].interpolate(extrinsic_geometry_A->vertexPositions);
        rawEmbB[v_B] = pMapped;
        const Vector3 d = pMapped - extrinsic_geometry_B->vertexPositions[v_B];
        dispMagB.values[v_B.getIndex()] = d.norm();
        dispVecB.values[v_B.getIndex()] = d;
    }
    pdB.scalars.push_back(std::move(dispMagB));
    pdB.scalars.push_back(std::move(validB));
    pdB.vectors.push_back(std::move(dispVecB));

    VertexPositionGeometry embedding_B_geom(*mesh_B, rawEmbB);
    writeSurfaceMeshAuto(*mesh_B, embedding_B_geom, OUTPUT_FILENAME_B, true, false, &pdB);
    writeUnmappedVertexList(OUTPUT_FILENAME_B, unmappedB);
    return true;
}

bool vizFirstRun = true;

struct BoundingBox
{
    Vector3 min;
    Vector3 max;
};

BoundingBox computeBoundingBox(const VertexData<Vector3>& positions)
{
    double inf = std::numeric_limits<double>::infinity();
    BoundingBox box{{inf, inf, inf}, {-inf, -inf, -inf}};

    for (Vertex v : positions.getMesh()->vertices())
    {
        const Vector3& p = positions[v];
        box.min.x = std::min(box.min.x, p.x);
        box.min.y = std::min(box.min.y, p.y);
        box.min.z = std::min(box.min.z, p.z);
        box.max.x = std::max(box.max.x, p.x);
        box.max.y = std::max(box.max.y, p.y);
        box.max.z = std::max(box.max.z, p.z);
    }

    return box;
}

Vector3 boundingBoxSize(const BoundingBox& box)
{
    return box.max - box.min;
}

void computeTargetMeshBBoxShift()
{
    BoundingBox boxA = computeBoundingBox(extrinsic_geometry_A->vertexPositions);
    BoundingBox boxB = computeBoundingBox(extrinsic_geometry_B->vertexPositions);

    double scale = std::max(boundingBoxSize(boxA).norm(), boundingBoxSize(boxB).norm());
    double gap = 0.05 * scale;
    targetMeshTranslation = Vector3{boxA.max.x - boxB.min.x + gap, 0, 0};
}

Vector3 targetMeshBBoxShift()
{
    return ensureTargetMeshDisjoint ? targetMeshTranslation : Vector3{0, 0, 0};
}

VertexData<Vector3> targetMeshVertexPositions()
{
    Vector3 shift = targetMeshBBoxShift();
    VertexData<Vector3> positions(*mesh_B);
    for (Vertex v : mesh_B->vertices())
        positions[v] = extrinsic_geometry_B->vertexPositions[v] + shift;
    return positions;
}

Vector3 targetMeshInterpolatedPositions(const SurfacePoint& point)
{
    return point.interpolate(extrinsic_geometry_B->vertexPositions) + targetMeshBBoxShift();
}

void extractOpenSafeSurfacePoints(VertexData<SurfacePoint>& outExtPosA,
                                  VertexData<SurfacePoint>& outExtPosB);

void updateTargetMeshVisualization()
{
    if (psMesh_B != nullptr)
        psMesh_B->updateVertexPositions(targetMeshVertexPositions());
    if (psMesh_A_embedding != nullptr)
    {
        VertexData<SurfacePoint> extPosA, extPosB;
        extractOpenSafeSurfacePoints(extPosA, extPosB);
        embedding_A = VertexData<Vector3>(*mesh_A, Vector3{0, 0, 0});
        for (Vertex v_A : mesh_A->vertices())
        {
            if (extPosA[v_A] == SurfacePoint()) continue;
            embedding_A[v_A] = extPosA[v_A].interpolate(extrinsic_geometry_B->vertexPositions) + targetMeshBBoxShift();
        }
        psMesh_A_embedding->updateVertexPositions(embedding_A);
    }
}

bool loadLandmarks(bool applyToSolver = true)
{
    if (!mesh_A || !mesh_B || LANDMARKS_FILENAME_A.empty() || LANDMARKS_FILENAME_B.empty()) return false;
    std::error_code ec;
    if (!std::filesystem::exists(LANDMARKS_FILENAME_A, ec) ||
        !std::filesystem::exists(LANDMARKS_FILENAME_B, ec))
    {
        LANDMARK_STATUS_MSG = "Landmark file not found: " +
                              (!std::filesystem::exists(LANDMARKS_FILENAME_A, ec) ? LANDMARKS_FILENAME_A : LANDMARKS_FILENAME_B);
        return false;
    }
    try
    {
        LandmarkLoadOptions lmOpts;
        lmOpts.meshCoordinateSystemA = MESH_INFO_A.coordinateSystem;
        lmOpts.meshCoordinateSystemB = MESH_INFO_B.coordinateSystem;
        lmOpts.oldToNewVertexA = CLEANUP_OLD_TO_NEW_A.empty() ? nullptr : &CLEANUP_OLD_TO_NEW_A;
        lmOpts.oldToNewVertexB = CLEANUP_OLD_TO_NEW_B.empty() ? nullptr : &CLEANUP_OLD_TO_NEW_B;
        LandmarkLoadReport lmReport;
        landmarks = loadLandmarksPairAuto(
            LANDMARKS_FILENAME_A, LANDMARKS_FILENAME_B,
            *mesh_A, *extrinsic_geometry_A,
            *mesh_B, *extrinsic_geometry_B, 1.0, lmOpts, &lmReport);
        if (applyToSolver)
        {
            applyLandmarksToDenseSolver(true);
        }
        if (landmarks.empty())
        {
            LANDMARK_STATUS_MSG = "The landmark files were read but produced no landmark pairs.";
        }
        else
        {
            std::ostringstream os;
            os << "Loaded " << landmarks.size() << " landmark(s) (" << lmReport.format << ", paired by "
               << lmReport.pairing << ")";
            if (lmReport.convertedA || lmReport.convertedB)
            {
                os << "; converted " << (lmReport.convertedA ? "A" : "") << (lmReport.convertedA && lmReport.convertedB ? " and " : "")
                   << (lmReport.convertedB ? "B" : "") << " to the mesh coordinate system";
            }
            if (lmReport.skippedUndefinedA + lmReport.skippedUndefinedB > 0)
            {
                os << "; skipped " << (lmReport.skippedUndefinedA + lmReport.skippedUndefinedB) << " unplaced point(s)";
            }
            os << ".";
            LANDMARK_STATUS_MSG = os.str();
        }
        for (const std::string& w : lmReport.warnings)
        {
            std::cerr << "[Landmarks] Warning: " << w << std::endl;
        }
        return !landmarks.empty();
    }
    catch (const std::exception& e)
    {
        LANDMARK_STATUS_MSG = std::string("Load error: ") + e.what();
        return false;
    }
}

void updateLandmarkViz()
{
    polyscope::removePointCloud("Landmark Points (A)", false);
    polyscope::removePointCloud("Landmark Points (B)", false);
    polyscope::removeCurveNetwork("Landmark Point Pairs", false);
    polyscope::removeCurveNetwork("Landmark Curves (A)", false);
    polyscope::removeCurveNetwork("Landmark Curves (B)", false);

    std::vector<Vector3> sourcePointPositions;
    std::vector<Vector3> targetPointPositions;
    std::vector<glm::vec3> pairEdgePositions;
    std::vector<std::array<size_t, 2>> pairEdgeIndices;
    std::vector<glm::vec3> sourceCurvePositions;
    std::vector<std::array<size_t, 2>> sourceCurveEdges;
    std::vector<glm::vec3> targetCurvePositions;
    std::vector<std::array<size_t, 2>> targetCurveEdges;

    auto appendCurve = [](const std::vector<SurfacePoint>& points,
                          const VertexData<Vector3>& vertexPositions,
                          std::vector<glm::vec3>& curvePositions,
                          std::vector<std::array<size_t, 2>>& curveEdges)
    {
        if (points.size() < 2) return;

        size_t offset = curvePositions.size();
        for (const SurfacePoint& p : points)
        {
            Vector3 pos = p.interpolate(vertexPositions);
            curvePositions.emplace_back(pos.x, pos.y, pos.z);
        }

        for (size_t i = 0; i + 1 < points.size(); ++i)
        {
            curveEdges.push_back({offset + i, offset + i + 1});
        }
    };

    for (Landmark& l : landmarks)
    {
        bool isPointConstraint = l.pt_A.size() == 1 && l.pt_B.size() == 1;
        if (isPointConstraint)
        {
            Vector3 pos_A = l.pt_A.front().interpolate(extrinsic_geometry_A->vertexPositions);
            Vector3 pos_B = targetMeshInterpolatedPositions(l.pt_B.front());

            sourcePointPositions.push_back(pos_A);
            targetPointPositions.push_back(pos_B);

            size_t edgeOffset = pairEdgePositions.size();
            pairEdgePositions.emplace_back(pos_A.x, pos_A.y, pos_A.z);
            pairEdgePositions.emplace_back(pos_B.x, pos_B.y, pos_B.z);
            pairEdgeIndices.push_back({edgeOffset, edgeOffset + 1});
        }
        else
        {
            appendCurve(l.pt_A, extrinsic_geometry_A->vertexPositions, sourceCurvePositions, sourceCurveEdges);
            appendCurve(l.pt_B, targetMeshVertexPositions(), targetCurvePositions, targetCurveEdges);
        }
    }

    if (!sourcePointPositions.empty())
    {
        polyscope::registerPointCloud("Landmark Points (A)", sourcePointPositions);
    }
    if (!targetPointPositions.empty())
    {
        polyscope::registerPointCloud("Landmark Points (B)", targetPointPositions);
    }
    if (!pairEdgeIndices.empty())
    {
        auto network = polyscope::registerCurveNetwork("Landmark Point Pairs", pairEdgePositions, pairEdgeIndices);
        network->setRadius(0.005, false);
    }
    if (!sourceCurveEdges.empty())
    {
        auto network = polyscope::registerCurveNetwork("Landmark Curves (A)", sourceCurvePositions, sourceCurveEdges);
        network->setRadius(0.005, false);
    }
    if (!targetCurveEdges.empty())
    {
        auto network = polyscope::registerCurveNetwork("Landmark Curves (B)", targetCurvePositions, targetCurveEdges);
        network->setRadius(0.005, false);
    }
}

void addLandmark(size_t ind_A, size_t ind_B)
{
    Vertex v_A = mesh_A->vertex(ind_A);
    Vertex v_B = mesh_B->vertex(ind_B);

    SurfacePoint pt_A(v_A);
    SurfacePoint pt_B(v_B);

    Landmark l = {{pt_A}, {pt_B}, 1.0};
    landmarks.push_back(l);
    updateLandmarkViz();
}


void updatePendingCurveViz()
{
    polyscope::removeCurveNetwork("Pending Curve (A)", false);
    polyscope::removeCurveNetwork("Pending Curve (B)", false);
    if (mesh_A && !pendingCurveWaypointsA.empty())
    {
        auto pts = traceVertexCurveOnMesh(*mesh_A, *extrinsic_geometry_A, pendingCurveWaypointsA, false);
        if (pts.size() >= 2)
        {
            std::vector<glm::vec3> nodes;
            std::vector<std::array<size_t, 2>> edges;
            for (const auto& sp : pts)
            {
                Vector3 p = sp.interpolate(extrinsic_geometry_A->vertexPositions);
                nodes.emplace_back(p.x, p.y, p.z);
            }
            for (size_t i = 0; i + 1 < nodes.size(); ++i) edges.push_back({i, i + 1});
            auto cn = polyscope::registerCurveNetwork("Pending Curve (A)", nodes, edges);
            cn->setRadius(0.006, false);
        }
    }
    if (mesh_B && !pendingCurveWaypointsB.empty())
    {
        auto pts = traceVertexCurveOnMesh(*mesh_B, *extrinsic_geometry_B, pendingCurveWaypointsB, false);
        if (pts.size() >= 2)
        {
            std::vector<glm::vec3> nodes;
            std::vector<std::array<size_t, 2>> edges;
            const Vector3 shift = targetMeshBBoxShift();
            for (const auto& sp : pts)
            {
                Vector3 p = sp.interpolate(extrinsic_geometry_B->vertexPositions) + shift;
                nodes.emplace_back(p.x, p.y, p.z);
            }
            for (size_t i = 0; i + 1 < nodes.size(); ++i) edges.push_back({i, i + 1});
            auto cn = polyscope::registerCurveNetwork("Pending Curve (B)", nodes, edges);
            cn->setRadius(0.006, false);
        }
    }
}

void landmarksMenu()
{
    bool anyChanged = false;

    ImGui::PushItemWidth(200);
    int id = -1;
    int eraseInd = -1;
    for (Landmark& l : landmarks)
    {
        ++id;
        const bool isCurve = (l.pt_A.size() > 1 || l.pt_B.size() > 1);
        std::ostringstream ss;
        ss << "  #" << id << (isCurve ? " [Curve " : " [Point ");
        if (isCurve)
            ss << l.pt_A.size() << "->" << l.pt_B.size() << " pts]";
        else
            ss << "v" << l.pt_A.front().vertex.getIndex() << "->v" << l.pt_B.front().vertex.getIndex() << "]";
        std::string vStr = ss.str();
        ImGui::PushID(id);
        ImGui::TextUnformatted(vStr.c_str());
        ImGui::SameLine();
        if (ImGui::SmallButton("delete"))
        {
            eraseInd = id;
            anyChanged = true;
        }
        ImGui::PopID();
    }
    ImGui::PopItemWidth();

    if (eraseInd != -1)
    {
        landmarks.erase(landmarks.begin() + eraseInd);
    }

    if (ImGui::Button("Add Point Landmark") && psMesh_A && psMesh_B)
    {
        long long int pickVert_A = psMesh_A->selectVertex();
        if (pickVert_A >= 0)
        {
            long long int pickVert_B = psMesh_B->selectVertex();
            if (pickVert_B >= 0)
            {
                addLandmark(static_cast<size_t>(pickVert_A), static_cast<size_t>(pickVert_B));
                anyChanged = true;
            }
        }
    }

    // Interactive Geodesic / Shortest-Path Curve Landmark Builder
    ImGui::Separator();
    ImGui::Text("Curve Landmark Builder (A: %zu wps, B: %zu wps)",
                pendingCurveWaypointsA.size(), pendingCurveWaypointsB.size());
    if (ImGui::Button("Pick Curve Pt A") && psMesh_A)
    {
        long long int v = psMesh_A->selectVertex();
        if (v >= 0)
        {
            pendingCurveWaypointsA.push_back(static_cast<size_t>(v));
            updatePendingCurveViz();
        }
    }
    ImGui::SameLine();
    if (ImGui::Button("Pick Curve Pt B") && psMesh_B)
    {
        long long int v = psMesh_B->selectVertex();
        if (v >= 0)
        {
            pendingCurveWaypointsB.push_back(static_cast<size_t>(v));
            updatePendingCurveViz();
        }
    }
    if (ImGui::Button("Finish Curve") && pendingCurveWaypointsA.size() >= 2 && pendingCurveWaypointsB.size() >= 2)
    {
        Landmark clm;
        clm.pt_A = traceVertexCurveOnMesh(*mesh_A, *extrinsic_geometry_A, pendingCurveWaypointsA, false);
        clm.pt_B = traceVertexCurveOnMesh(*mesh_B, *extrinsic_geometry_B, pendingCurveWaypointsB, false);
        clm.weight = 1.0;
        landmarks.push_back(std::move(clm));
        pendingCurveWaypointsA.clear();
        pendingCurveWaypointsB.clear();
        updatePendingCurveViz();
        anyChanged = true;
        LANDMARK_STATUS_MSG = "Added shortest-path curve landmark.";
    }
    ImGui::SameLine();
    if (ImGui::Button("Clear Curve Draft"))
    {
        pendingCurveWaypointsA.clear();
        pendingCurveWaypointsB.clear();
        updatePendingCurveViz();
    }

    ImGui::Separator();
    ImGui::Text("Slicer / Pinned Landmark I/O (.mrk.json, .fcsv, .pinned)");
    pathInputWithBrowse("Path A##lmA", LM_PATH_BUF_A, sizeof(LM_PATH_BUF_A), file_dialog::PickMode::File, "Choose landmark file for mesh A");
    pathInputWithBrowse("Path B##lmB", LM_PATH_BUF_B, sizeof(LM_PATH_BUF_B), file_dialog::PickMode::File, "Choose landmark file for mesh B");
    if (ImGui::Button("Load Landmarks"))
    {
        LANDMARKS_FILENAME_A = LM_PATH_BUF_A;
        LANDMARKS_FILENAME_B = LM_PATH_BUF_B;
        if (loadLandmarks(!USE_COARSE_TO_FINE))
        {
            updateLandmarkViz();
        }
    }
    ImGui::SameLine();
    if (ImGui::Button("Save Landmarks"))
    {
        try
        {
            std::string pA = LM_PATH_BUF_A;
            std::string pB = LM_PATH_BUF_B;
            if (pA.empty()) pA = OUTPUT_DIR + "/" + MESHNAME_A + ".mrk.json";
            if (pB.empty()) pB = OUTPUT_DIR + "/" + MESHNAME_B + ".mrk.json";
            ensureDirectoryExists(std::filesystem::path(pA).parent_path());
            ensureDirectoryExists(std::filesystem::path(pB).parent_path());
            saveLandmarksPairAuto(pA, pB, landmarks, *mesh_A, *extrinsic_geometry_A, *mesh_B, *extrinsic_geometry_B);
            LANDMARK_STATUS_MSG = "Saved " + std::to_string(landmarks.size()) + " landmark(s) to " + pA;
        }
        catch (const std::exception& e)
        {
            LANDMARK_STATUS_MSG = std::string("Save error: ") + e.what();
        }
    }
    if (!LANDMARK_STATUS_MSG.empty())
    {
        ImGui::TextWrapped("%s", LANDMARK_STATUS_MSG.c_str());
    }

    if (anyChanged)
    {
        updateLandmarkViz();
    }
}

FaceData<double> symmetricDirichletEnergyDensity(ManifoldSurfaceMesh& mesh, VertexData<Vector3>& pos_orig,
                                                 VertexData<Vector3>& pos_final)
{
    intrinsic_geometry_A->requireFaceAreas();
    FaceData<double> distortion(mesh, 0);
    double e = 0, area = 0;
    for (Face f : mesh.faces())
    {
        Halfedge ij = f.halfedge();
        Halfedge jk = ij.next();
        Halfedge ki = jk.next();

        Vertex i = ij.tailVertex();
        Vertex j = jk.tailVertex();
        Vertex k = ki.tailVertex();

        // compute edge vectors
        Vector3 u1 = pos_orig[j] - pos_orig[i];
        Vector3 u2 = pos_orig[k] - pos_orig[i];

        Vector3 v1 = pos_final[j] - pos_final[i];
        Vector3 v2 = pos_final[k] - pos_final[i];

        // compute orthonormal bases
        Vector3 e1 = u1;
        e1 = unit(e1);
        Vector3 e2 = (u2 - dot(u2, e1) * e1);
        e2 = unit(e2);

        Vector3 f1 = v1;
        f1 = unit(f1);
        Vector3 f2 = (v2 - dot(v2, f1) * f1);
        f2 = unit(f2);

        // project onto bases
        Vector3 p0 = Vector3(0, 0, 0);
        Vector3 p1 = Vector3(dot(u1, e1), dot(u1, e2), 0);
        Vector3 p2 = Vector3(dot(u2, e1), dot(u2, e2), 0);

        Vector3 q0 = Vector3(0, 0, 0);
        Vector3 q1 = Vector3(dot(v1, f1), dot(v1, f2), 0);
        Vector3 q2 = Vector3(dot(v2, f1), dot(v2, f2), 0);

        double A = 0.5 * cross(u1, u2).norm();
        area += A;

        Vector3 Ss = (q0 * (p1.y - p2.y) + q1 * (p2.y - p0.y) + q2 * (p0.y - p1.y)) / (2. * A);
        Vector3 St = (q0 * (p2.x - p1.x) + q1 * (p0.x - p2.x) + q2 * (p1.x - p0.x)) / (2. * A);
        double a = dot(Ss, Ss);
        double b = dot(Ss, St);
        double c = dot(St, St);
        double det = std::sqrt(std::pow(a - c, 2) + 4.0 * b * b);

        double Gamma = std::sqrt(0.5 * (a + c + det));
        double gamma = std::sqrt(0.5 * (a + c - det));
        distortion[f] = 0.5 * (Gamma * Gamma + gamma * gamma + (1. / Gamma * 1. / Gamma) + (1. / gamma * 1. / gamma));

        e += distortion[f] * A;
    }

    e /= area;

    return distortion;
}

double symmetricDirichletEnergy(VertexData<Vector3>& embA, VertexData<Vector3>& embB)
{
    FaceData<double> dist_A = symmetricDirichletEnergyDensity(*mesh_A, extrinsic_geometry_A->vertexPositions, embA);
    FaceData<double> dist_B = symmetricDirichletEnergyDensity(*mesh_B, extrinsic_geometry_B->vertexPositions, embB);

    extrinsic_geometry_A->requireFaceAreas();
    extrinsic_geometry_B->requireFaceAreas();

    double E_A = (dist_A.raw().array() * extrinsic_geometry_A->faceAreas.raw().array()).sum();
    double E_B = (dist_B.raw().array() * extrinsic_geometry_B->faceAreas.raw().array()).sum();

    psMesh_A->addFaceScalarQuantity("Distortion", dist_A);
    psMesh_B->addFaceScalarQuantity("Distortion", dist_B);

    return 0.5 * (E_A + E_B);
}

void visualizeVertexCorrespondence()
{
    psMesh_A_embedding = polyscope::registerSurfaceMesh(MESHNAME_A + " inside " + MESHNAME_B, embedding_A,
                                                    mesh_A->getFaceVertexList());
    psMesh_B_embedding = polyscope::registerSurfaceMesh(MESHNAME_B + " inside " + MESHNAME_A, embedding_B,
                                                        mesh_B->getFaceVertexList());

    auto uvA_viz = psMesh_A_embedding->addVertexParameterizationQuantity("Texture Transfer", uvA);
    auto uvB_viz = psMesh_B_embedding->addVertexParameterizationQuantity("Texture Transfer", uvB);

    uvA_viz->setEnabled(true);
    uvA_viz->setStyle(polyscope::ParamVizStyle::LOCAL_RAD);
    uvA_viz->setCheckerSize(0.1);

    uvB_viz->setEnabled(true);
    uvB_viz->setStyle(polyscope::ParamVizStyle::LOCAL_CHECK);
    uvB_viz->setCheckerSize(0.1);

}

void extractOpenSafeSurfacePoints(VertexData<SurfacePoint>& outExtPosA,
                                  VertexData<SurfacePoint>& outExtPosB)
{
    if (CORR_SOURCE == CorrSource::CoarseToFine && HAVE_C2F_RESULT)
    {
        outExtPosA = C2F_EXT_POS_A;
        outExtPosB = C2F_EXT_POS_B;
        return;
    }
    if (CORR_SOURCE != CorrSource::Dense || !intrinsic_geometry_A || !intrinsic_geometry_B)
    {
        // Nothing has been computed yet (or the dense solver was never built): every vertex is unmapped.
        outExtPosA = VertexData<SurfacePoint>(*mesh_A);
        outExtPosB = VertexData<SurfacePoint>(*mesh_B);
        return;
    }
    if (OPEN_SURFACE_CAPPED)
    {
        VertexData<SurfacePoint> cappedExtA(*solve_mesh_A);
        for (Vertex v_A : solve_mesh_A->vertices())
        {
            Vertex v_A_intr = intrinsic_geometry_A->intrinsicMesh->vertex(v_A.getIndex());
            SurfacePoint pos = intrinsic_pos_A[v_A_intr];
            if (pos != SurfacePoint()) cappedExtA[v_A] = intrinsic_geometry_B->equivalentPointOnInput(pos);
        }
        VertexData<SurfacePoint> cappedExtB(*solve_mesh_B);
        for (Vertex v_B : solve_mesh_B->vertices())
        {
            Vertex v_B_intr = intrinsic_geometry_B->intrinsicMesh->vertex(v_B.getIndex());
            SurfacePoint pos = intrinsic_pos_B[v_B_intr];
            if (pos != SurfacePoint()) cappedExtB[v_B] = intrinsic_geometry_A->equivalentPointOnInput(pos);
        }
        outExtPosA = uncapCorrespondence(*mesh_A, *mesh_B, *extrinsic_geometry_B, capped_A, capped_B, cappedExtA, &LAST_UNCAP_STATS_A);
        outExtPosB = uncapCorrespondence(*mesh_B, *mesh_A, *extrinsic_geometry_A, capped_B, capped_A, cappedExtB, &LAST_UNCAP_STATS_B);
    }
    else
    {
        outExtPosA = VertexData<SurfacePoint>(*mesh_A);
        for (Vertex v_A : mesh_A->vertices())
        {
            Vertex v_A_intr = intrinsic_geometry_A->intrinsicMesh->vertex(v_A.getIndex());
            SurfacePoint pos = intrinsic_pos_A[v_A_intr];
            if (pos != SurfacePoint()) outExtPosA[v_A] = intrinsic_geometry_B->equivalentPointOnInput(pos);
        }
        outExtPosB = VertexData<SurfacePoint>(*mesh_B);
        for (Vertex v_B : mesh_B->vertices())
        {
            Vertex v_B_intr = intrinsic_geometry_B->intrinsicMesh->vertex(v_B.getIndex());
            SurfacePoint pos = intrinsic_pos_B[v_B_intr];
            if (pos != SurfacePoint()) outExtPosB[v_B] = intrinsic_geometry_A->equivalentPointOnInput(pos);
        }
    }
}

void refreshPairwiseMorpherAndHeatmaps()
{
    if (!mesh_A || !mesh_B) return;
    VertexData<SurfacePoint> extPosA, extPosB;
    extractOpenSafeSurfacePoints(extPosA, extPosB);

    const size_t nVA = mesh_A->nVertices();
    const size_t nVB = mesh_B->nVertices();
    Eigen::MatrixXd posA = positionsToMatrix(*mesh_A, extrinsic_geometry_A->vertexPositions);
    Eigen::MatrixXd mappedA(static_cast<Eigen::Index>(nVA), 3);
    for (Vertex vA : mesh_A->vertices())
    {
        Vector3 p = (extPosA[vA] != SurfacePoint())
                        ? extPosA[vA].interpolate(extrinsic_geometry_B->vertexPositions)
                        : extrinsic_geometry_A->vertexPositions[vA];
        mappedA.row(static_cast<Eigen::Index>(vA.getIndex())) = Eigen::RowVector3d(p.x, p.y, p.z);
    }

    PAIRWISE_MORPHER.initialize(*mesh_A, posA, mappedA, MORPH_PROCRUSTES_ALIGN, false);
    HAVE_PAIRWISE_CORR = true;

    if (!HEADLESS)
    {
        // Attach Procrustes-aligned shape displacement heatmap (mm) on A and B
        std::vector<double> dispA(nVA, 0.0);
        const Eigen::MatrixXd& alignedB_on_A = PAIRWISE_MORPHER.endPositions();
        for (size_t i = 0; i < nVA; ++i)
        {
            dispA[i] = (alignedB_on_A.row(static_cast<Eigen::Index>(i)) -
                        posA.row(static_cast<Eigen::Index>(i))).norm();
        }
        if (psMesh_A) psMesh_A->addVertexScalarQuantity("Displacement (mm)", dispA);

        Eigen::MatrixXd posB = positionsToMatrix(*mesh_B, extrinsic_geometry_B->vertexPositions);
        Eigen::MatrixXd mappedB(static_cast<Eigen::Index>(nVB), 3);
        for (Vertex vB : mesh_B->vertices())
        {
            Vector3 p = (extPosB[vB] != SurfacePoint())
                            ? extPosB[vB].interpolate(extrinsic_geometry_A->vertexPositions)
                            : extrinsic_geometry_B->vertexPositions[vB];
            mappedB.row(static_cast<Eigen::Index>(vB.getIndex())) = Eigen::RowVector3d(p.x, p.y, p.z);
        }
        Eigen::MatrixXd alignedA_on_B;
        alignProcrustesToReference(mappedB, posB, false, &alignedA_on_B);
        std::vector<double> dispB(nVB, 0.0);
        for (size_t j = 0; j < nVB; ++j)
        {
            dispB[j] = (alignedA_on_B.row(static_cast<Eigen::Index>(j)) -
                        posB.row(static_cast<Eigen::Index>(j))).norm();
        }
        if (psMesh_B) psMesh_B->addVertexScalarQuantity("Displacement (mm)", dispB);
    }
}

void updatePairwiseMorphMeshViz()
{
    if (HEADLESS || !mesh_A || !PAIRWISE_MORPHER.isInitialized()) return;
    const Eigen::MatrixXd Xt = PAIRWISE_MORPHER.evaluate(static_cast<double>(MORPH_T), static_cast<MorphMode>(MORPH_MODE));
    VertexData<Vector3> posT = matrixToPositions(*mesh_A, Xt);
    if (psMesh_Morph == nullptr)
    {
        psMesh_Morph = polyscope::registerSurfaceMesh("Morph (A -> B)", posT, mesh_A->getFaceVertexList());
        psMesh_Morph->setEnabled(true);
    }
    else
    {
        psMesh_Morph->updateVertexPositions(posT);
    }
}

void extractVertexCorrespondence()
{
    std::tie(intrinsic_pos_A, intrinsic_pos_B) = minimalMatcher->extractCorrespondence(&LAST_EXTRACTION_STATS);
    CORR_SOURCE = CorrSource::Dense;

    VertexData<SurfacePoint> extPosA, extPosB;
    extractOpenSafeSurfacePoints(extPosA, extPosB);

    embedding_A = VertexData<Vector3>(*mesh_A, Vector3{0, 0, 0});
    for (Vertex v_A : mesh_A->vertices())
    {
        if (extPosA[v_A] == SurfacePoint()) continue;
        embedding_A[v_A] = extPosA[v_A].interpolate(extrinsic_geometry_B->vertexPositions) + targetMeshBBoxShift();
    }

    embedding_B = VertexData<Vector3>(*mesh_B, Vector3{0, 0, 0});
    for (Vertex v_B : mesh_B->vertices())
    {
        if (extPosB[v_B] == SurfacePoint()) continue;
        embedding_B[v_B] = extPosB[v_B].interpolate(extrinsic_geometry_A->vertexPositions);
    }

    std::cout << "[ExtractionStats] slicesA=" << LAST_EXTRACTION_STATS.uniquePlusOneA << "/"
              << LAST_EXTRACTION_STATS.nSlicesA
              << " (missing=" << LAST_EXTRACTION_STATS.missingA
              << ", extra=" << LAST_EXTRACTION_STATS.extraVortexSlicesA << ")"
              << " | slicesB=" << LAST_EXTRACTION_STATS.uniquePlusOneB << "/"
              << LAST_EXTRACTION_STATS.nSlicesB
              << " (missing=" << LAST_EXTRACTION_STATS.missingB
              << ", extra=" << LAST_EXTRACTION_STATS.extraVortexSlicesB << ")" << std::endl;
    if (OPEN_SURFACE_CAPPED)
    {
        std::cout << "[UncapStats] A->B direct=" << LAST_UNCAP_STATS_A.mappedDirectly
                  << ", clamped=" << LAST_UNCAP_STATS_A.clampedFromCap
                  << ", missing=" << LAST_UNCAP_STATS_A.missing
                  << " | B->A direct=" << LAST_UNCAP_STATS_B.mappedDirectly
                  << ", clamped=" << LAST_UNCAP_STATS_B.clampedFromCap
                  << ", missing=" << LAST_UNCAP_STATS_B.missing << std::endl;
    }

    refreshPairwiseMorpherAndHeatmaps();
    if (!HEADLESS)
        visualizeVertexCorrespondence();
}

void runCoarseToFinePipeline()
{
    std::vector<Landmark> combined;
    if (useSingularityPinning)
    {
        combined.insert(combined.end(), landmarks.begin(), landmarks.end());
    }
    if (OPEN_SURFACE_CAPPED)
    {
        combined.insert(combined.end(), boundaryLandmarks.begin(), boundaryLandmarks.end());
    }

    CoarseToFineOptions c2fOpts;
    c2fOpts.targetCoarseVertices = COARSE_TARGET_VERTS;
    c2fOpts.bandRings = BAND_RINGS;
    c2fOpts.initMode = static_cast<InitMode>(INIT_MODE);
    c2fOpts.baseCurvature = static_cast<BaseCurvatureMode>(POINCARE_BASE_CURVATURE_MODE);
    c2fOpts.optimizeFlatHolonomy = OPTIMIZE_FLAT_HOLONOMY;
    c2fOpts.initializeFlatHolonomyFromMap = INIT_FLAT_HOLONOMY_FROM_MAP;
    c2fOpts.supplementAutoAnchors = SUPPLEMENT_AUTO_ANCHORS;
    c2fOpts.doubleWellCoeff = (DOUBLE_WELL_COEF > 1.0f) ? static_cast<double>(DOUBLE_WELL_COEF) : 20.0;
    if (CLI_MAX_ITERS > 0)
    {
        c2fOpts.coarseMaxIterations = CLI_MAX_ITERS;
        c2fOpts.fineMaxIterations = CLI_MAX_ITERS;
    }
    if (!EPS_SCHEDULE.empty())
    {
        c2fOpts.fineEpsSchedule = EPS_SCHEDULE;
    }
    else if (EPS_OVERRIDDEN)
    {
        c2fOpts.fineEpsSchedule = {static_cast<double>(EPSCOEF)};
    }
    c2fOpts.numThreads = CLI_NUM_THREADS;
    c2fOpts.verbose = VERBOSE;
    c2fOpts.explicitFinePhi = HAS_EXPLICIT_FINE_PHI ? &EXPLICIT_FINE_PHI : nullptr;
    if (HAS_EXPLICIT_FINE_PHI)
    {
        // Checked inside the pipeline once the fine homology bases exist.
        c2fOpts.explicitFinePhiBasisA = PHI_FILE_BASIS_A;
        c2fOpts.explicitFinePhiBasisB = PHI_FILE_BASIS_B;
    }

    LAST_C2F_RESULT = runCoarseToFineMatching(
        *solve_mesh_A, *solve_geometry_A, *solve_mesh_B, *solve_geometry_B, combined, c2fOpts);
    HAVE_C2F_RESULT = true;
    CORR_SOURCE = CorrSource::CoarseToFine;
    LAST_EXTRACTION_STATS = LAST_C2F_RESULT.stats.extractionStats;

    if (OPEN_SURFACE_CAPPED)
    {
        C2F_EXT_POS_A = uncapCorrespondence(
            *mesh_A, *mesh_B, *extrinsic_geometry_B, capped_A, capped_B,
            LAST_C2F_RESULT.extPosA, &LAST_UNCAP_STATS_A);
        C2F_EXT_POS_B = uncapCorrespondence(
            *mesh_B, *mesh_A, *extrinsic_geometry_A, capped_B, capped_A,
            LAST_C2F_RESULT.extPosB, &LAST_UNCAP_STATS_B);
    }
    else
    {
        C2F_EXT_POS_A = LAST_C2F_RESULT.extPosA;
        C2F_EXT_POS_B = LAST_C2F_RESULT.extPosB;
    }

    embedding_A = VertexData<Vector3>(*mesh_A, Vector3{0, 0, 0});
    for (Vertex v_A : mesh_A->vertices())
    {
        if (C2F_EXT_POS_A[v_A] == SurfacePoint()) continue;
        embedding_A[v_A] = C2F_EXT_POS_A[v_A].interpolate(extrinsic_geometry_B->vertexPositions) + targetMeshBBoxShift();
    }

    embedding_B = VertexData<Vector3>(*mesh_B, Vector3{0, 0, 0});
    for (Vertex v_B : mesh_B->vertices())
    {
        if (C2F_EXT_POS_B[v_B] == SurfacePoint()) continue;
        embedding_B[v_B] = C2F_EXT_POS_B[v_B].interpolate(extrinsic_geometry_A->vertexPositions);
    }

    const auto& cs = LAST_C2F_RESULT.stats;
    std::cout << "[CoarseToFine] Complete: coarse=(" << cs.coarseVA << "," << cs.coarseVB
              << ") -> fine=(" << cs.fineVA << "," << cs.fineVB << "), k=" << cs.bandRings
              << ", N_int=" << cs.bandEntriesInterior << ", N_tot=" << cs.bandEntriesTotal
              << " | Stokes=(" << cs.collarDegOkA << "/" << cs.fineVA
              << "," << cs.collarDegOkB << "/" << cs.fineVB << ")"
              << " | collarTouch=(" << cs.collarTouchA << "," << cs.collarTouchB << ")"
              << " | PeakRSS=" << std::fixed << std::setprecision(1) << cs.peakRssMB << "MB" << std::endl;
    std::cout << "[ExtractionStats] slicesA=" << LAST_EXTRACTION_STATS.uniquePlusOneA << "/"
              << LAST_EXTRACTION_STATS.nSlicesA
              << " (missing=" << LAST_EXTRACTION_STATS.missingA
              << ", extra=" << LAST_EXTRACTION_STATS.extraVortexSlicesA << ")"
              << " | slicesB=" << LAST_EXTRACTION_STATS.uniquePlusOneB << "/"
              << LAST_EXTRACTION_STATS.nSlicesB
              << " (missing=" << LAST_EXTRACTION_STATS.missingB
              << ", extra=" << LAST_EXTRACTION_STATS.extraVortexSlicesB << ")" << std::endl;
    if (OPEN_SURFACE_CAPPED)
    {
        std::cout << "[UncapStats] A->B direct=" << LAST_UNCAP_STATS_A.mappedDirectly
                  << ", clamped=" << LAST_UNCAP_STATS_A.clampedFromCap
                  << ", missing=" << LAST_UNCAP_STATS_A.missing
                  << " | B->A direct=" << LAST_UNCAP_STATS_B.mappedDirectly
                  << ", clamped=" << LAST_UNCAP_STATS_B.clampedFromCap
                  << ", missing=" << LAST_UNCAP_STATS_B.missing << std::endl;
    }

    refreshPairwiseMorpherAndHeatmaps();
    if (!HEADLESS)
        visualizeVertexCorrespondence();
}

struct MatcherMetricsSummary
{
    double symDirichletA = 0.0;
    double symDirichletB = 0.0;
    double symDirichletAvg = 0.0;
    size_t invertedFacesA = 0;
    size_t invertedFacesB = 0;
    double roundTripMeanA = 0.0;
    double roundTripMaxA = 0.0;
    double roundTripMeanB = 0.0;
    double roundTripMaxB = 0.0;
    double meanEdgeA = 0.0;
    double meanEdgeB = 0.0;
    Eigen::MatrixXi inducedPhi;
    bool phiExact = false;
    bool phiSymplectic = false;
    bool postOptPhiRawReverseChecked = false;
    bool postOptPhiRawReverseConsistent = true;
    PhiNearbyScreenResult phiNearbyScreen;
};

double computeDirectionalSymDirAndInversions(ManifoldSurfaceMesh& meshSrc,
                                             VertexPositionGeometry& geomSrc,
                                             VertexPositionGeometry& geomDst,
                                             const VertexData<SurfacePoint>& mapSrcToDst,
                                             size_t& invertedCount)
{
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

        double sd = 0.5 * (s1Sq + s2Sq + 1.0 / s1Sq + 1.0 / s2Sq);
        weightedSD += sd * A;
    }

    return weightedSD / std::max(totalArea, 1e-15);
}

MatcherMetricsSummary computeCorrespondenceMetrics()
{
    MatcherMetricsSummary m;
    extrinsic_geometry_A->requireMeshLengthScale();
    extrinsic_geometry_B->requireMeshLengthScale();
    m.meanEdgeA = extrinsic_geometry_A->meshLengthScale;
    m.meanEdgeB = extrinsic_geometry_B->meshLengthScale;

    VertexData<SurfacePoint> extPosA, extPosB;
    extractOpenSafeSurfacePoints(extPosA, extPosB);

    VertexData<Vector3> mappedAtoB(*mesh_A, Vector3{0, 0, 0});
    for (Vertex v_A : mesh_A->vertices())
    {
        if (extPosA[v_A] == SurfacePoint()) continue;
        mappedAtoB[v_A] = extPosA[v_A].interpolate(extrinsic_geometry_B->vertexPositions);
    }

    VertexData<Vector3> mappedBtoA(*mesh_B, Vector3{0, 0, 0});
    for (Vertex v_B : mesh_B->vertices())
    {
        if (extPosB[v_B] == SurfacePoint()) continue;
        mappedBtoA[v_B] = extPosB[v_B].interpolate(extrinsic_geometry_A->vertexPositions);
    }

    m.symDirichletA = computeDirectionalSymDirAndInversions(
        *mesh_A, *extrinsic_geometry_A, *extrinsic_geometry_B, extPosA, m.invertedFacesA);
    m.symDirichletB = computeDirectionalSymDirAndInversions(
        *mesh_B, *extrinsic_geometry_B, *extrinsic_geometry_A, extPosB, m.invertedFacesB);
    m.symDirichletAvg = 0.5 * (m.symDirichletA + m.symDirichletB);

    double sumRTA = 0.0, maxRTA = 0.0;
    for (Vertex v_A : mesh_A->vertices())
    {
        if (extPosA[v_A] == SurfacePoint()) continue;
        Vector3 backA = extPosA[v_A].interpolate(mappedBtoA);
        double err = (backA - extrinsic_geometry_A->vertexPositions[v_A]).norm();
        sumRTA += err;
        maxRTA = std::max(maxRTA, err);
    }
    m.roundTripMeanA = sumRTA / static_cast<double>(std::max<size_t>(1, mesh_A->nVertices()));
    m.roundTripMaxA = maxRTA;

    double sumRTB = 0.0, maxRTB = 0.0;
    for (Vertex v_B : mesh_B->vertices())
    {
        if (extPosB[v_B] == SurfacePoint()) continue;
        Vector3 backB = extPosB[v_B].interpolate(mappedAtoB);
        double err = (backB - extrinsic_geometry_B->vertexPositions[v_B]).norm();
        sumRTB += err;
        maxRTB = std::max(maxRTB, err);
    }
    m.roundTripMeanB = sumRTB / static_cast<double>(std::max<size_t>(1, mesh_B->nVertices()));
    m.roundTripMaxB = maxRTB;

    if (USE_COARSE_TO_FINE && HAVE_C2F_RESULT)
    {
        m.phiSymplectic = LAST_C2F_RESULT.stats.finePhiSymplectic;
        m.inducedPhi = LAST_C2F_RESULT.inducedFinePhi;
        m.phiExact = LAST_C2F_RESULT.finePhiExact;
        m.postOptPhiRawReverseChecked = LAST_C2F_RESULT.stats.postOptPhiRawReverseChecked;
        m.postOptPhiRawReverseConsistent = LAST_C2F_RESULT.stats.postOptPhiRawReverseConsistent;
        m.phiNearbyScreen = LAST_C2F_RESULT.stats.phiNearbyScreen;
    }
    else if (minimalMatcher && minimalMatcher->genus() >= 1 && minimalMatcher->poincare().isBuilt())
    {
        const Eigen::MatrixXi& activePhi = minimalMatcher->poincare().homologyMap();
        m.phiSymplectic = CohomologyBasis::isSymplectic(
            activePhi, minimalMatcher->cohomologyA().J, minimalMatcher->cohomologyB().J);
        m.phiNearbyScreen = CohomologyBasis::screenNearbySymplecticCandidates(
            minimalMatcher->cohomologyA(), minimalMatcher->cohomologyB(), activePhi);

        if (LAST_EXTRACTION_STATS.missingA == 0)
        {
            ManifoldSurfaceMesh& intrMeshA = *intrinsic_geometry_A->intrinsicMesh;
            ManifoldSurfaceMesh& intrMeshB = *intrinsic_geometry_B->intrinsicMesh;
            auto toNearestVerts = [](ManifoldSurfaceMesh& srcMesh, const VertexData<SurfacePoint>& spMap) {
                VertexData<Vertex> vMap(srcMesh);
                for (Vertex v : srcMesh.vertices())
                {
                    SurfacePoint sp = spMap[v];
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
            };

            VertexData<Vertex> vMapAtoB = toNearestVerts(intrMeshA, intrinsic_pos_A);
            if (LAST_EXTRACTION_STATS.missingB == 0)
            {
                VertexData<Vertex> vMapBtoA = toNearestVerts(intrMeshB, intrinsic_pos_B);
                PhiInferenceResult phiRes = CohomologyBasis::inferHomologyMapConsensus(
                    intrMeshA, *intrinsic_geometry_A, minimalMatcher->cohomologyA(),
                    intrMeshB, *intrinsic_geometry_B, minimalMatcher->cohomologyB(),
                    vMapAtoB, vMapBtoA);
                m.inducedPhi = phiRes.PhiAtoB;
                m.postOptPhiRawReverseChecked = true;
                m.postOptPhiRawReverseConsistent = phiRes.rawReverseConsistent;
            }
            else
            {
                m.inducedPhi = CohomologyBasis::inferHomologyMapConsensusOneWay(
                    intrMeshA, *intrinsic_geometry_A, minimalMatcher->cohomologyA(),
                    intrMeshB, *intrinsic_geometry_B, minimalMatcher->cohomologyB(),
                    vMapAtoB);
            }
            m.phiExact = (m.inducedPhi == activePhi);
        }
    }

    return m;
}

// Quality gate for the current pairwise result; the same rules as the atlas and projection use.
RegistrationQAVerdict evaluatePairwiseQA(const MatcherMetricsSummary& m)
{
    RegistrationQAInput in;
    in.genus = solve_mesh_A ? solve_mesh_A->genus() : 0; // genus of the closed (capped) surface that was solved
    in.nLandmarks = landmarks.size();
    in.nSlicesA = LAST_EXTRACTION_STATS.nSlicesA;
    in.uniqueA = LAST_EXTRACTION_STATS.uniquePlusOneA;
    in.missingA = LAST_EXTRACTION_STATS.missingA;
    in.nSlicesB = LAST_EXTRACTION_STATS.nSlicesB;
    in.uniqueB = LAST_EXTRACTION_STATS.uniquePlusOneB;
    in.missingB = LAST_EXTRACTION_STATS.missingB;
    in.negativeOnlyA = LAST_EXTRACTION_STATS.negativeOnlyA;
    in.negativeOnlyB = LAST_EXTRACTION_STATS.negativeOnlyB;
    in.nonIntegralWindingA = LAST_EXTRACTION_STATS.nonIntegralWindingA;
    in.nonIntegralWindingB = LAST_EXTRACTION_STATS.nonIntegralWindingB;
    in.facesA = mesh_A ? mesh_A->nFaces() : 0;
    in.invertedA = m.invertedFacesA;
    in.facesB = mesh_B ? mesh_B->nFaces() : 0;
    in.invertedB = m.invertedFacesB;
    const bool usedC2F = USE_COARSE_TO_FINE && HAVE_C2F_RESULT;
    if (in.genus >= 1)
    {
        // The induced homology map can only be computed when every vertex is mapped.
        in.phiChecked = usedC2F ? (LAST_C2F_RESULT.inducedFinePhi.size() > 0) : (m.inducedPhi.size() > 0);
        in.phiExact = m.phiExact;
        in.phiPostOptRawReverseChecked = m.postOptPhiRawReverseChecked;
        in.phiPostOptRawReverseConsistent = m.postOptPhiRawReverseConsistent;
        if (m.phiNearbyScreen.checked)
        {
            in.phiNearbyChecked = true;
            in.phiHodgeDistortion = m.phiNearbyScreen.activeHodgeDistortion;
            in.phiBestNearbyHodgeDistortion = m.phiNearbyScreen.bestNearbyHodgeDistortion;
            in.phiBestNearbySource = m.phiNearbyScreen.bestNearbySource;
        }
    }
    // What the initializer reported: a symmetric shape, or a homology map without independent confirmation.
    const InitDiagnostics* initDiag =
        usedC2F ? &LAST_C2F_RESULT.stats.coarseInitDiagnostics : (minimalMatcher ? &minimalMatcher->lastInitDiagnostics : nullptr);
    if (initDiag != nullptr && initDiag->available)
    {
        in.poseAmbiguous = initDiag->poseAmbiguous;
        in.phiRepaired = initDiag->phiRepaired;
        in.phiRepairedCols = initDiag->phiRepairedCols;
        in.phiRawReverseChecked = initDiag->phiRawReverseChecked;
        in.phiRawReverseConsistent = initDiag->phiRawReverseConsistent;
        in.reflectionFitsBetter = initDiag->reflectionFitsBetter;
    }
    if (usedC2F)
    {
        // The coarse-to-fine code knows where the fine homology map came from (inferred, composed, supplied).
        const auto& cs = LAST_C2F_RESULT.stats;
        in.phiRepaired = cs.finePhiUnconfirmed;
        in.phiRepairedCols = cs.finePhiUnconfirmedCols;
        if (in.genus >= 1 && cs.finePhiSource != "explicit")
        {
            in.phiRawReverseChecked = true;
            in.phiRawReverseConsistent = cs.finePhiRawReverseConsistent;
        }
        else if (cs.finePhiSource == "explicit")
        {
            in.phiRawReverseChecked = false;
            in.phiRawReverseConsistent = true;
        }
        in.stokesChecked = true;
        in.stokesFailedA = (cs.fineVA > cs.collarDegOkA) ? (cs.fineVA - cs.collarDegOkA) : 0;
        in.stokesFailedB = (cs.fineVB > cs.collarDegOkB) ? (cs.fineVB - cs.collarDegOkB) : 0;
    }
    if (OPEN_SURFACE_CAPPED)
    {
        in.uncapMissingA = LAST_UNCAP_STATS_A.missing;
        in.uncapMissingB = LAST_UNCAP_STATS_B.missing;
    }
    auto verdict = evaluateRegistrationQA(in);
    checkOptimizerStages(verdict, pairwiseOptimizerStages());
    return verdict;
}

bool writeMetricsJson(const std::string& path,
                      const MatcherMetricsSummary& m,
                      double initMs,
                      double solveMs,
                      double extractMs,
                      double totalMs,
                      const RegistrationQAVerdict* qa = nullptr)
{
    const std::filesystem::path p(path);
    if (p.has_parent_path() && !ensureDirectoryExists(p.parent_path()))
    {
        std::cerr << "Failed to create directory for metrics JSON: " << p.parent_path() << std::endl;
        return false;
    }

    std::ofstream out(path);
    if (!out)
    {
        std::cerr << "Failed to open metrics JSON file for writing: " << path << std::endl;
        return false;
    }

    auto fmtNum = [](double v) -> std::string {
        if (!std::isfinite(v)) return "null";
        std::ostringstream oss;
        oss << std::setprecision(10) << v;
        return oss.str();
    };
    auto writeIntMat = [&](const Eigen::MatrixXi& mat) {
        out << "[";
        for (Eigen::Index r = 0; r < mat.rows(); ++r)
        {
            if (r > 0) out << ", ";
            out << "[";
            for (Eigen::Index c = 0; c < mat.cols(); ++c)
            {
                if (c > 0) out << ", ";
                out << mat(r, c);
            }
            out << "]";
        }
        out << "]";
    };
    auto writeDoubleVec = [&](const Vector<double>& vec) {
        out << "[";
        for (Eigen::Index i = 0; i < vec.size(); ++i)
        {
            if (i > 0) out << ", ";
            out << fmtNum(vec(i));
        }
        out << "]";
    };

    const int g = (USE_COARSE_TO_FINE && HAVE_C2F_RESULT) ? LAST_C2F_RESULT.stats.genus
                : (minimalMatcher ? minimalMatcher->genus() : solve_mesh_A->genus());
    out << "{\n";
    out << "  \"genus\": " << g << ",\n";
    out << "  \"nVerticesA\": " << mesh_A->nVertices() << ",\n";
    out << "  \"nFacesA\": " << mesh_A->nFaces() << ",\n";
    out << "  \"nVerticesB\": " << mesh_B->nVertices() << ",\n";
    out << "  \"nFacesB\": " << mesh_B->nFaces() << ",\n";
    out << "  \"epsSchedule\": [";
    if (USE_COARSE_TO_FINE && HAVE_C2F_RESULT && !LAST_C2F_RESULT.stats.fineEpsScheduleUsed.empty())
    {
        const auto& sched = LAST_C2F_RESULT.stats.fineEpsScheduleUsed;
        for (size_t i = 0; i < sched.size(); ++i)
        {
            if (i > 0) out << ", ";
            out << fmtNum(sched[i]);
        }
    }
    else if (!EPS_SCHEDULE.empty())
    {
        for (size_t i = 0; i < EPS_SCHEDULE.size(); ++i)
        {
            if (i > 0) out << ", ";
            out << fmtNum(EPS_SCHEDULE[i]);
        }
    }
    else
    {
        out << fmtNum(EPSCOEF);
    }
    out << "],\n";
    const int effMaxIters = minimalMatcher ? minimalMatcher->options.maxIterations
                          : (CLI_MAX_ITERS > 0 ? CLI_MAX_ITERS : 300);
    const int effNumThreads = minimalMatcher ? minimalMatcher->options.numThreads : CLI_NUM_THREADS;
    out << "  \"maxIterations\": " << effMaxIters << ",\n";
    out << "  \"numThreads\": " << effNumThreads << ",\n";
    const char* initModeStr = (INIT_MODE == static_cast<int>(InitMode::AUTO)) ? "auto"
                            : (INIT_MODE == static_cast<int>(InitMode::SPECTRAL)) ? "spectral"
                            : (INIT_MODE == static_cast<int>(InitMode::PROCRUSTES)) ? "procrustes"
                            : "closest";
    out << "  \"initMode\": \"" << initModeStr << "\",\n";
    if (g >= 1)
    {
        const BaseCurvatureMode bMode = minimalMatcher ? minimalMatcher->options.poincareBaseCurvature
                                                       : static_cast<BaseCurvatureMode>(POINCARE_BASE_CURVATURE_MODE);
        const bool optFlat = minimalMatcher ? minimalMatcher->options.optimizeFlatHolonomy : OPTIMIZE_FLAT_HOLONOMY;
        out << "  \"baseCurvature\": \"" << (bMode == BaseCurvatureMode::ARAKELOV ? "arakelov" : "area") << "\",\n";
        out << "  \"optimizeFlatHolonomy\": " << (optFlat ? "true" : "false") << ",\n";
    }
    else
    {
        out << "  \"baseCurvature\": null,\n";
        out << "  \"optimizeFlatHolonomy\": null,\n";
    }
    out << "  \"sliceStats\": {\n";
    out << "    \"nSlicesA\": " << LAST_EXTRACTION_STATS.nSlicesA << ",\n";
    out << "    \"uniquePlusOneA\": " << LAST_EXTRACTION_STATS.uniquePlusOneA << ",\n";
    out << "    \"missingA\": " << LAST_EXTRACTION_STATS.missingA << ",\n";
    out << "    \"extraVortexSlicesA\": " << LAST_EXTRACTION_STATS.extraVortexSlicesA << ",\n";
    out << "    \"totalPosZerosA\": " << LAST_EXTRACTION_STATS.totalPosZerosA << ",\n";
    out << "    \"totalNegZerosA\": " << LAST_EXTRACTION_STATS.totalNegZerosA << ",\n";
    out << "    \"nSlicesB\": " << LAST_EXTRACTION_STATS.nSlicesB << ",\n";
    out << "    \"uniquePlusOneB\": " << LAST_EXTRACTION_STATS.uniquePlusOneB << ",\n";
    out << "    \"missingB\": " << LAST_EXTRACTION_STATS.missingB << ",\n";
    out << "    \"extraVortexSlicesB\": " << LAST_EXTRACTION_STATS.extraVortexSlicesB << ",\n";
    out << "    \"totalPosZerosB\": " << LAST_EXTRACTION_STATS.totalPosZerosB << ",\n";
    out << "    \"totalNegZerosB\": " << LAST_EXTRACTION_STATS.totalNegZerosB << "\n";
    out << "  },\n";
    out << "  \"symDirichletA\": " << fmtNum(m.symDirichletA) << ",\n";
    out << "  \"symDirichletB\": " << fmtNum(m.symDirichletB) << ",\n";
    out << "  \"symDirichletAvg\": " << fmtNum(m.symDirichletAvg) << ",\n";
    out << "  \"invertedFacesA\": " << m.invertedFacesA << ",\n";
    out << "  \"totalFacesA\": " << mesh_A->nFaces() << ",\n";
    out << "  \"invertedFacesB\": " << m.invertedFacesB << ",\n";
    out << "  \"totalFacesB\": " << mesh_B->nFaces() << ",\n";
    out << "  \"meanEdgeA\": " << fmtNum(m.meanEdgeA) << ",\n";
    out << "  \"meanEdgeB\": " << fmtNum(m.meanEdgeB) << ",\n";
    out << "  \"roundTripMeanA\": " << fmtNum(m.roundTripMeanA) << ",\n";
    out << "  \"roundTripMaxA\": " << fmtNum(m.roundTripMaxA) << ",\n";
    out << "  \"roundTripMeanB\": " << fmtNum(m.roundTripMeanB) << ",\n";
    out << "  \"roundTripMaxB\": " << fmtNum(m.roundTripMaxB) << ",\n";
    out << "  \"roundTripMeanA_over_h\": " << fmtNum(m.roundTripMeanA / std::max(m.meanEdgeA, 1e-15)) << ",\n";
    out << "  \"roundTripMeanB_over_h\": " << fmtNum(m.roundTripMeanB / std::max(m.meanEdgeB, 1e-15)) << ",\n";
    const double finalEnergyVal = (USE_COARSE_TO_FINE && HAVE_C2F_RESULT)
        ? LAST_C2F_RESULT.stats.finalEnergy
        : (minimalMatcher ? minimalMatcher->lastFinalEnergy : 0.0);
    const int lbfgsRetVal = (USE_COARSE_TO_FINE && HAVE_C2F_RESULT)
        ? LAST_C2F_RESULT.stats.lbfgsRet
        : (minimalMatcher ? minimalMatcher->lastLbfgsRet : 0);
    const int lbfgsItersVal = (USE_COARSE_TO_FINE && HAVE_C2F_RESULT)
        ? LAST_C2F_RESULT.stats.lbfgsIters
        : (minimalMatcher ? minimalMatcher->lastLbfgsIters : 0);
    out << "  \"finalEnergy\": " << fmtNum(finalEnergyVal) << ",\n";
    out << "  \"lbfgsRet\": " << lbfgsRetVal << ",\n";
    out << "  \"lbfgsIters\": " << lbfgsItersVal << ",\n";
    out << "  \"optimizerStages\": ";
    writeOptimizerStages(out, pairwiseOptimizerStages());
    const auto autoAnchors = (USE_COARSE_TO_FINE && HAVE_C2F_RESULT)
        ? LAST_C2F_RESULT.stats.coarseInitDiagnostics.autoAnchorCount
        : (minimalMatcher ? minimalMatcher->lastInitDiagnostics.autoAnchorCount : 0);
    out << ",\n  \"autoAnchorCount\": " << autoAnchors << ",\n";
    if (USE_COARSE_TO_FINE && HAVE_C2F_RESULT && g >= 1)
    {
        out << "  \"phi\": ";
        writeIntMat(LAST_C2F_RESULT.finePhi);
        out << ",\n";
        out << "  \"inducedPhi\": ";
        writeIntMat(m.inducedPhi);
        out << ",\n";
        out << "  \"phiSymplectic\": " << (m.phiSymplectic ? "true" : "false") << ",\n";
        out << "  \"phiExact\": " << (m.phiExact ? "true" : "false") << ",\n";
        out << "  \"flatHolonomyA\": ";
        writeDoubleVec(LAST_C2F_RESULT.flatHolonomyA);
        out << ",\n";
        out << "  \"flatHolonomyB\": ";
        writeDoubleVec(LAST_C2F_RESULT.flatHolonomyB);
        out << ",\n";
        const auto& cA = LAST_C2F_RESULT.stats.arakelovGuardA;
        const auto& cB = LAST_C2F_RESULT.stats.arakelovGuardB;
        out << "  \"arakelovGuard\": {\n";
        out << "    \"triggeredA\": " << (cA.triggered ? "true" : "false") << ",\n";
        out << "    \"diffusionStepsA\": " << cA.diffusionSteps << ",\n";
        out << "    \"rawMaxAbsA\": " << fmtNum(cA.rawMaxAbs) << ",\n";
        out << "    \"finalMaxAbsA\": " << fmtNum(cA.finalMaxAbs) << ",\n";
        out << "    \"sumA\": " << fmtNum(cA.totalSum) << ",\n";
        out << "    \"triggeredB\": " << (cB.triggered ? "true" : "false") << ",\n";
        out << "    \"diffusionStepsB\": " << cB.diffusionSteps << ",\n";
        out << "    \"rawMaxAbsB\": " << fmtNum(cB.rawMaxAbs) << ",\n";
        out << "    \"finalMaxAbsB\": " << fmtNum(cB.finalMaxAbs) << ",\n";
        out << "    \"sumB\": " << fmtNum(cB.totalSum) << "\n";
        out << "  },\n";
    }
    else if (g >= 1 && minimalMatcher && minimalMatcher->poincare().isBuilt())
    {
        out << "  \"phi\": ";
        writeIntMat(minimalMatcher->poincare().homologyMap());
        out << ",\n";
        out << "  \"inducedPhi\": ";
        writeIntMat(m.inducedPhi);
        out << ",\n";
        out << "  \"phiSymplectic\": " << (m.phiSymplectic ? "true" : "false") << ",\n";
        out << "  \"phiExact\": " << (m.phiExact ? "true" : "false") << ",\n";
        out << "  \"flatHolonomyA\": ";
        writeDoubleVec(minimalMatcher->getFlatHolonomyA());
        out << ",\n";
        out << "  \"flatHolonomyB\": ";
        writeDoubleVec(minimalMatcher->getFlatHolonomyB());
        out << ",\n";
        const auto& cA = minimalMatcher->poincare().curvatureGuardStatsA();
        const auto& cB = minimalMatcher->poincare().curvatureGuardStatsB();
        out << "  \"arakelovGuard\": {\n";
        out << "    \"triggeredA\": " << (cA.triggered ? "true" : "false") << ",\n";
        out << "    \"diffusionStepsA\": " << cA.diffusionSteps << ",\n";
        out << "    \"rawMaxAbsA\": " << fmtNum(cA.rawMaxAbs) << ",\n";
        out << "    \"finalMaxAbsA\": " << fmtNum(cA.finalMaxAbs) << ",\n";
        out << "    \"sumA\": " << fmtNum(cA.totalSum) << ",\n";
        out << "    \"triggeredB\": " << (cB.triggered ? "true" : "false") << ",\n";
        out << "    \"diffusionStepsB\": " << cB.diffusionSteps << ",\n";
        out << "    \"rawMaxAbsB\": " << fmtNum(cB.rawMaxAbs) << ",\n";
        out << "    \"finalMaxAbsB\": " << fmtNum(cB.finalMaxAbs) << ",\n";
        out << "    \"sumB\": " << fmtNum(cB.totalSum) << "\n";
        out << "  },\n";
    }
    out << "  \"coarseToFine\": {\n";
    out << "    \"enabled\": " << (USE_COARSE_TO_FINE ? "true" : "false") << ",\n";
    out << "    \"autoEnabled\": " << (COARSE_TO_FINE_AUTO ? "true" : "false") << ",\n";
    if (USE_COARSE_TO_FINE && HAVE_C2F_RESULT)
    {
        const auto& cs = LAST_C2F_RESULT.stats;
        out << "    \"coarseVA\": " << cs.coarseVA << ",\n";
        out << "    \"coarseVB\": " << cs.coarseVB << ",\n";
        out << "    \"bandRings\": " << cs.bandRings << ",\n";
        out << "    \"bandEntriesInterior\": " << cs.bandEntriesInterior << ",\n";
        out << "    \"bandEntriesTotal\": " << cs.bandEntriesTotal << ",\n";
        out << "    \"collarDegOkA\": " << cs.collarDegOkA << ",\n";
        out << "    \"collarDegOkB\": " << cs.collarDegOkB << ",\n";
        out << "    \"collarTouchA\": " << cs.collarTouchA << ",\n";
        out << "    \"collarTouchB\": " << cs.collarTouchB << ",\n";
        out << "    \"recenterPasses\": " << cs.recenterPasses << ",\n";
        out << "    \"blopexMatvecs\": " << cs.blopexMatvecs << ",\n";
        out << "    \"coarseDecimateMs\": " << fmtNum(cs.coarseDecimateMs) << ",\n";
        out << "    \"coarseMs\": " << fmtNum(cs.coarseSolveMs) << ",\n";
        out << "    \"upsampleMs\": " << fmtNum(cs.upsampleMs) << ",\n";
        out << "    \"fineSetupMs\": " << fmtNum(cs.fineSetupMs) << ",\n";
        out << "    \"fineInitMs\": " << fmtNum(cs.fineInitMs) << ",\n";
        out << "    \"fineSolveMs\": " << fmtNum(cs.fineSolveMs) << ",\n";
        out << "    \"fineExtractMs\": " << fmtNum(cs.fineExtractMs) << ",\n";
        out << "    \"peakRssMB\": " << fmtNum(cs.peakRssMB) << "\n";
    }
    else
    {
        out << "    \"peakRssMB\": " << fmtNum(getProcessPeakRssMB()) << "\n";
    }
    out << "  },\n";
    out << "  \"openSurfaceCapped\": " << (OPEN_SURFACE_CAPPED ? "true" : "false") << ",\n";
    if (OPEN_SURFACE_CAPPED)
    {
        out << "  \"uncapStats\": {\n";
        out << "    \"numBoundaryLoops\": " << capped_A.numBoundaryLoops << ",\n";
        out << "    \"mappedDirectlyA\": " << LAST_UNCAP_STATS_A.mappedDirectly << ",\n";
        out << "    \"clampedFromCapA\": " << LAST_UNCAP_STATS_A.clampedFromCap << ",\n";
        out << "    \"missingA\": " << LAST_UNCAP_STATS_A.missing << ",\n";
        out << "    \"meanClampDistA\": " << fmtNum(LAST_UNCAP_STATS_A.meanClampDist) << ",\n";
        out << "    \"maxClampDistA\": " << fmtNum(LAST_UNCAP_STATS_A.maxClampDist) << ",\n";
        out << "    \"mappedDirectlyB\": " << LAST_UNCAP_STATS_B.mappedDirectly << ",\n";
        out << "    \"clampedFromCapB\": " << LAST_UNCAP_STATS_B.clampedFromCap << ",\n";
        out << "    \"missingB\": " << LAST_UNCAP_STATS_B.missing << ",\n";
        out << "    \"meanClampDistB\": " << fmtNum(LAST_UNCAP_STATS_B.meanClampDist) << ",\n";
        out << "    \"maxClampDistB\": " << fmtNum(LAST_UNCAP_STATS_B.maxClampDist) << "\n";
        out << "  },\n";
    }
    if (qa != nullptr)
    {
        out << "  \"qa\": " << registrationQAToJson(*qa) << ",\n";
    }
    out << "  \"runtimeMs\": {\n";
    out << "    \"initMs\": " << fmtNum(initMs) << ",\n";
    out << "    \"solveMs\": " << fmtNum(solveMs) << ",\n";
    out << "    \"extractMs\": " << fmtNum(extractMs) << ",\n";
    out << "    \"totalMs\": " << fmtNum(totalMs) << "\n";
    out << "  }\n";
    out << "}\n";
    return static_cast<bool>(out);
}


void highlightMeshShortestLoops(ManifoldSurfaceMesh& mesh,
                                VertexPositionGeometry& geom,
                                const MeshTopologyReport& rep,
                                const std::string& netName,
                                const Vector3& shift)
{
    polyscope::removeCurveNetwork(netName, false);
    geom.requireVertexPositions();
    std::vector<glm::vec3> nodes;
    std::vector<std::array<size_t, 2>> edges;

    auto addClosedLoop = [&](const std::vector<size_t>& verts) {
        if (verts.size() < 2) return;
        const size_t base = nodes.size();
        for (size_t vi : verts)
        {
            if (vi >= mesh.nVertices()) continue;
            const Vector3 p = geom.vertexPositions[mesh.vertex(vi)] + shift;
            nodes.emplace_back(p.x, p.y, p.z);
        }
        const size_t m = nodes.size() - base;
        for (size_t i = 0; i < m; ++i)
        {
            edges.push_back({base + i, base + ((i + 1) % m)});
        }
    };

    for (const auto& lp : rep.shortestLoops) addClosedLoop(lp.vertices);
    for (const auto& bnd : rep.boundaryLoopVerts) addClosedLoop(bnd);

    if (!edges.empty())
    {
        auto cn = polyscope::registerCurveNetwork(netName, nodes, edges);
        cn->setRadius(0.006, false);
    }
}

void ensureDenseSolverInitialized()
{
    if (minimalMatcher || !solve_mesh_A || !solve_mesh_B || !PAIRWISE_TOPO_CHECK.compatible) return;

    intrinsic_geometry_A.reset(new IntegerCoordinatesIntrinsicTriangulation(*solve_mesh_A, *solve_geometry_A, 1e-3));
    intrinsic_geometry_B.reset(new IntegerCoordinatesIntrinsicTriangulation(*solve_mesh_B, *solve_geometry_B, 1e-3));
    intrinsic_geometry_A->requireFaceAreas();
    intrinsic_geometry_B->requireFaceAreas();
    intrinsic_geometry_A->inputEdgeLengths *= std::sqrt(1.0 / intrinsic_geometry_A->faceAreas.raw().sum());
    intrinsic_geometry_B->inputEdgeLengths *= std::sqrt(1.0 / intrinsic_geometry_B->faceAreas.raw().sum());
    intrinsic_geometry_A->flipToDelaunay();
    intrinsic_geometry_B->flipToDelaunay();
    intrinsic_geometry_A->refreshQuantities();
    intrinsic_geometry_B->refreshQuantities();
    intrinsic_geometry_A->requireMeshLengthScale();
    intrinsic_geometry_B->requireMeshLengthScale();

    minimalMatcher = std::make_unique<MinimalMatchingSolver>(
        *intrinsic_geometry_A->intrinsicMesh, *intrinsic_geometry_B->intrinsicMesh,
        *intrinsic_geometry_A, *intrinsic_geometry_B, *solve_geometry_A, *solve_geometry_B);
    if (CLI_MAX_ITERS > 0) minimalMatcher->options.maxIterations = CLI_MAX_ITERS;
    if (CLI_NUM_THREADS > 0) minimalMatcher->options.numThreads = CLI_NUM_THREADS;
    minimalMatcher->options.verbose = VERBOSE;
    refreshSolver();
    if (OPEN_SURFACE_CAPPED && minimalMatcher->options.doubleWellCoeff < 15.0)
    {
        minimalMatcher->options.doubleWellCoeff = 15.0;
        DOUBLE_WELL_COEF = 15.0f;
    }
    applyLandmarksToDenseSolver(useSingularityPinning);
}

void updateAtlasPCAMesh()
{
    if (!HAVE_ATLAS_MODEL || !activeAtlasTemplateMesh || !psAtlasTemplate) return;
    Eigen::VectorXd scores = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(pcaSliderSigmas.size()));
    for (size_t k = 0; k < pcaSliderSigmas.size(); ++k)
    {
        scores(static_cast<Eigen::Index>(k)) = static_cast<double>(pcaSliderSigmas[k]);
    }
    const Eigen::MatrixXd posMat = reconstructShapeFromScores(activeShapeModel, scores, true);
    psAtlasTemplate->updateVertexPositions(matrixToPositions(*activeAtlasTemplateMesh, posMat));
}

void registerAtlasInPolyscope()
{
    if (HEADLESS || !HAVE_ATLAS_MODEL || !activeAtlasTemplateMesh || !activeAtlasTemplateGeom) return;

    polyscope::removeSurfaceMesh("Atlas Mean Template", false);
    psAtlasTemplate = polyscope::registerSurfaceMesh(
        "Atlas Mean Template", activeAtlasTemplateGeom->vertexPositions,
        activeAtlasTemplateMesh->getFaceVertexList());
    psAtlasTemplate->setEnabled(true);

    if (activeShapeModel.pointwiseVariance.size() == activeAtlasTemplateMesh->nVertices())
    {
        auto qVar = psAtlasTemplate->addVertexScalarQuantity("Pointwise Variance", activeShapeModel.pointwiseVariance);
        auto qRms = psAtlasTemplate->addVertexScalarQuantity("RMS Displacement (mm)", activeShapeModel.pointwiseRmsDisp);
        qVar->setEnabled(activeAtlasColorMode == 0);
        qRms->setEnabled(activeAtlasColorMode == 1);
    }

    const int nSliders = std::min(6, activeShapeModel.nModes);
    pcaSliderSigmas.assign(static_cast<size_t>(nSliders), 0.0f);
    selectedAtlasSubject = 0;
    overlaySelectedSubject = false;
    subjectMorphT = 0.0f;
    atlasSubjectMorpherIdx = -1;
}

void loadCohortForGui(const std::string& pathStr)
{
    try
    {
        atlasEntries = discoverCohortSubjects(pathStr);
        atlasLoadedMeshes.clear();
        atlasLoadedGeoms.clear();
        std::vector<MeshTopologyReport> reps;
        reps.reserve(atlasEntries.size());
        for (const auto& se : atlasEntries)
        {
            auto [m, g] = readManifoldSurfaceMeshAuto(se.meshPath);
            if (ATLAS_KEEP_LARGEST && m->nConnectedComponents() > 1)
            {
                keepLargestConnectedComponent(m, g);
            }
            reps.push_back(inspectMeshTopology(*m, *g, se.name, true, 6));
            atlasLoadedMeshes.push_back(std::move(m));
            atlasLoadedGeoms.push_back(std::move(g));
        }
        atlasPreflight = validateCohortTopology(reps);
        HAVE_ATLAS_PREFLIGHT = true;
        ATLAS_STATUS_MSG = atlasPreflight.diagnosticSummary;
    }
    catch (const std::exception& e)
    {
        HAVE_ATLAS_PREFLIGHT = false;
        ATLAS_STATUS_MSG = std::string("Cohort load error: ") + e.what();
    }
}

void refreshAtlasSubjectOverlay()
{
    if (!HAVE_ATLAS_MODEL || !activeAtlasTemplateMesh || !ATLAS_RESULT.success ||
        ATLAS_RESULT.resampledAlignedShapes.empty())
    {
        return;
    }
    if (overlaySelectedSubject)
    {
        const size_t idx = static_cast<size_t>(std::clamp(
            selectedAtlasSubject, 0, static_cast<int>(ATLAS_RESULT.resampledAlignedShapes.size()) - 1));
        VertexData<Vector3> sp = matrixToPositions(
            *activeAtlasTemplateMesh,
            ATLAS_RESULT.resampledAlignedShapes[idx]);
        if (psAtlasSubjectOverlay != nullptr &&
            psAtlasSubjectOverlay->nVertices() == activeAtlasTemplateMesh->nVertices())
        {
            psAtlasSubjectOverlay->updateVertexPositions(sp);
        }
        else
        {
            psAtlasSubjectOverlay = polyscope::registerSurfaceMesh(
                "Atlas Subject Overlay", sp, activeAtlasTemplateMesh->getFaceVertexList());
        }
        psAtlasSubjectOverlay->setEnabled(true);
    }
    else if (psAtlasSubjectOverlay != nullptr)
    {
        psAtlasSubjectOverlay->setEnabled(false);
    }
}

void loadPairwiseMeshesForGui(const std::string& pathA, const std::string& pathB)
{
    try
    {
        namespace fs = std::filesystem;
        if (pathA.empty() || pathB.empty())
        {
            PAIR_LOAD_STATUS_MSG = "Please enter both Mesh A and Mesh B paths.";
            return;
        }
        std::error_code ec;
        if (!fs::exists(pathA, ec))
        {
            PAIR_LOAD_STATUS_MSG = "Mesh A not found: " + pathA;
            return;
        }
        if (!fs::exists(pathB, ec))
        {
            PAIR_LOAD_STATUS_MSG = "Mesh B not found: " + pathB;
            return;
        }

        // Read both meshes into locals first: if either fails to load, the current pair stays loaded and usable.
        std::unique_ptr<ManifoldSurfaceMesh> newMeshA, newMeshB;
        std::unique_ptr<VertexPositionGeometry> newGeomA, newGeomB;
        try
        {
            MeshFileInfo newInfoA, newInfoB;
            readInputMeshOrThrow(pathA, newMeshA, newGeomA, &newInfoA);
            readInputMeshOrThrow(pathB, newMeshB, newGeomB, &newInfoB);
            MESH_INFO_A = newInfoA;
            MESH_INFO_B = newInfoB;
        }
        catch (const std::exception& e)
        {
            PAIR_LOAD_STATUS_MSG = std::string("Load failed; the previous pair is unchanged. ") + e.what();
            return;
        }

        // Remove any previous pairwise Polyscope structures cleanly
        if (!MESHNAME_A.empty()) polyscope::removeSurfaceMesh(MESHNAME_A, false);
        if (!MESHNAME_B.empty()) polyscope::removeSurfaceMesh(MESHNAME_B, false);
        polyscope::removeSurfaceMesh("Source Mesh (A) -> Target Mesh (B)", false);
        polyscope::removeSurfaceMesh("Target Mesh (B) -> Source Mesh (A)", false);
        polyscope::removeSurfaceMesh("Morph (A -> B)", false);
        polyscope::removeCurveNetwork("Shortest/Boundary Loops (A)", false);
        polyscope::removeCurveNetwork("Shortest/Boundary Loops (B)", false);
        psMesh_A = nullptr;
        psMesh_B = nullptr;
        psMesh_A_embedding = nullptr;
        psMesh_B_embedding = nullptr;
        psMesh_Morph = nullptr;

        // Reset pairwise solver & correspondence state. Nothing below may be read by the GUI until the new
        // pair is fully set up, so the pair is marked absent and every pointer into the old meshes is cleared.
        HAVE_PAIRWISE_MESHES = false;
        solve_mesh_A = nullptr;
        solve_mesh_B = nullptr;
        solve_geometry_A = nullptr;
        solve_geometry_B = nullptr;
        CORR_SOURCE = CorrSource::None;
        minimalMatcher.reset();
        intrinsic_geometry_A.reset();
        intrinsic_geometry_B.reset();
        capped_A = CappedMeshData{};
        capped_B = CappedMeshData{};
        OPEN_SURFACE_CAPPED = false;
        HAVE_C2F_RESULT = false;
        HAVE_PAIRWISE_CORR = false;
        HAS_EXPLICIT_FINE_PHI = false;
        EXPLICIT_FINE_PHI.resize(0, 0);
        landmarks.clear();
        boundaryLandmarks.clear();
        pendingCurveWaypointsA.clear();
        pendingCurveWaypointsB.clear();
        PAIRWISE_MORPHER.reset();
        MORPH_T = 0.0f;
        PHI_STATUS_MSG.clear();
        LANDMARK_STATUS_MSG.clear();
        MORPH_STATUS_MSG.clear();

        const fs::path pA(pathA);
        const fs::path pB(pathB);
        INPUT_DIR = pA.has_parent_path() ? pA.parent_path().string() : ".";
        OUTPUT_DIR = INPUT_DIR + "/export";

        MESHNAME_A = polyscope::guessNiceNameFromPath(pathA);
        MESHNAME_B = polyscope::guessNiceNameFromPath(pathB);
        disambiguateMeshNames(pathA, pathB, MESHNAME_A, MESHNAME_B);
        const std::string extOutA = isVTKFilename(pathA) ? ".vtk" : ".obj";
        const std::string extOutB = isVTKFilename(pathB) ? ".vtk" : ".obj";
        OUTPUT_FILENAME_A = OUTPUT_DIR + "/" + MESHNAME_A + "_mapped" + extOutA;
        OUTPUT_FILENAME_B = OUTPUT_DIR + "/" + MESHNAME_B + "_mapped" + extOutB;

        auto resolveSidecarLm = [&](const fs::path& mp) -> std::string {
            const fs::path dir = mp.has_parent_path() ? mp.parent_path() : fs::path(".");
            const std::string stem = mp.stem().string();
            const char* exts[] = {".pinned", ".mrk.json", ".fcsv"};
            for (const char* ext : exts)
            {
                const fs::path cand = dir / (stem + ext);
                if (fs::exists(cand, ec)) return cand.string();
            }
            return (dir / (stem + LANDMARKS_EXTENSION)).string();
        };
        LANDMARKS_FILENAME_A = resolveSidecarLm(pA);
        LANDMARKS_FILENAME_B = resolveSidecarLm(pB);
        std::snprintf(LM_PATH_BUF_A, sizeof(LM_PATH_BUF_A), "%s", LANDMARKS_FILENAME_A.c_str());
        std::snprintf(LM_PATH_BUF_B, sizeof(LM_PATH_BUF_B), "%s", LANDMARKS_FILENAME_B.c_str());

        PHI_INPUT_PATH = INPUT_DIR + "/" + MESHNAME_A + "x" + MESHNAME_B + ".phi";
        PHI_OUTPUT_PATH = OUTPUT_DIR + "/" + MESHNAME_A + "x" + MESHNAME_B + ".phi";

        mesh_A = std::move(newMeshA);
        extrinsic_geometry_A = std::move(newGeomA);
        mesh_B = std::move(newMeshB);
        extrinsic_geometry_B = std::move(newGeomB);

        if (KEEP_LARGEST_COMPONENT)
        {
            auto cA = keepLargestConnectedComponent(mesh_A, extrinsic_geometry_A);
            auto cB = keepLargestConnectedComponent(mesh_B, extrinsic_geometry_B);
            CLEANUP_OLD_TO_NEW_A = cA.modified ? cA.oldToNewVertex : std::vector<size_t>{};
            CLEANUP_OLD_TO_NEW_B = cB.modified ? cB.oldToNewVertex : std::vector<size_t>{};
        }
        else
        {
            CLEANUP_OLD_TO_NEW_A.clear();
            CLEANUP_OLD_TO_NEW_B.clear();
        }

        TOPO_REPORT_A = inspectMeshTopology(*mesh_A, *extrinsic_geometry_A, MESHNAME_A, true, 6);
        TOPO_REPORT_B = inspectMeshTopology(*mesh_B, *extrinsic_geometry_B, MESHNAME_B, true, 6);
        PAIRWISE_TOPO_CHECK = validateCohortTopology({TOPO_REPORT_A, TOPO_REPORT_B});

        const size_t bA = mesh_A->nBoundaryLoops();
        const size_t bB = mesh_B->nBoundaryLoops();
        if (PAIRWISE_TOPO_CHECK.compatible && bA > 0 && bA == bB)
        {
            OPEN_SURFACE_CAPPED = true;
            capped_A = capOpenSurfaceMesh(*mesh_A, *extrinsic_geometry_A);
            capped_B = capOpenSurfaceMesh(*mesh_B, *extrinsic_geometry_B);
            solve_mesh_A = capped_A.mesh.get();
            solve_geometry_A = capped_A.geom.get();
            solve_mesh_B = capped_B.mesh.get();
            solve_geometry_B = capped_B.geom.get();
        }
        else
        {
            solve_mesh_A = mesh_A.get();
            solve_geometry_A = extrinsic_geometry_A.get();
            solve_mesh_B = mesh_B.get();
            solve_geometry_B = extrinsic_geometry_B.get();
        }

        const int closedGenus = PAIRWISE_TOPO_CHECK.compatible ? solve_mesh_A->genus() : TOPO_REPORT_A.genus;
        INIT_MODE = (closedGenus >= 1) ? static_cast<int>(InitMode::AUTO) : static_cast<int>(InitMode::CLOSEST);
        const size_t maxSolveVerts = std::max(solve_mesh_A->nVertices(), solve_mesh_B->nVertices());
        USE_COARSE_TO_FINE = (PAIRWISE_TOPO_CHECK.compatible && closedGenus >= 1 && maxSolveVerts > 2500);
        COARSE_TO_FINE_AUTO = USE_COARSE_TO_FINE;

        const bool haveLms = loadLandmarks(false);
        if (PAIRWISE_TOPO_CHECK.compatible && OPEN_SURFACE_CAPPED)
        {
            auto loopPerm = matchBoundaryLoops(
                capped_A, capped_B, landmarks,
                INIT_MODE == static_cast<int>(InitMode::CLOSEST),
                CLI_NUM_THREADS);
            boundaryLandmarks = buildBoundaryCurveLandmarks(capped_A, capped_B, loopPerm, true, 1.0);
            if (DOUBLE_WELL_COEF < 15.0f) DOUBLE_WELL_COEF = 15.0f;
        }

        psMesh_A = polyscope::registerSurfaceMesh(MESHNAME_A, extrinsic_geometry_A->vertexPositions,
                                                  mesh_A->getFaceVertexList());
        psMesh_B = polyscope::registerSurfaceMesh(MESHNAME_B, extrinsic_geometry_B->vertexPositions,
                                                  mesh_B->getFaceVertexList());
        computeTargetMeshBBoxShift();
        updateTargetMeshVisualization();

        uvA = VertexData<Vector2>(*mesh_A);
        uvB = VertexData<Vector2>(*mesh_B);
        for (Vertex v : mesh_A->vertices())
            uvA[v] = Vector2{
                extrinsic_geometry_A->vertexPositions[v].x + extrinsic_geometry_A->vertexPositions[v].z,
                extrinsic_geometry_A->vertexPositions[v].y};
        for (Vertex v : mesh_B->vertices())
            uvB[v] = Vector2{
                extrinsic_geometry_B->vertexPositions[v].x + extrinsic_geometry_B->vertexPositions[v].z,
                extrinsic_geometry_B->vertexPositions[v].y};

        auto uvA_viz = psMesh_A->addVertexParameterizationQuantity("Source Texture", uvA);
        auto uvB_viz = psMesh_B->addVertexParameterizationQuantity("Source Texture", uvB);
        uvA_viz->setEnabled(true);
        uvA_viz->setStyle(polyscope::ParamVizStyle::LOCAL_RAD);
        uvA_viz->setCheckerSize(0.1);
        uvB_viz->setEnabled(true);
        uvB_viz->setStyle(polyscope::ParamVizStyle::LOCAL_CHECK);
        uvB_viz->setCheckerSize(0.1);

        if (mesh_A->isTriangular()) psMesh_A->setAllPermutations(polyscopePermutations(*mesh_A));
        if (mesh_B->isTriangular()) psMesh_B->setAllPermutations(polyscopePermutations(*mesh_B));
        if (haveLms) updateLandmarkViz();

        HAVE_PAIRWISE_MESHES = true; // only now is every piece of pair state consistent
        PAIR_LOAD_STATUS_MSG = "Loaded " + MESHNAME_A + " & " + MESHNAME_B +
                               (haveLms ? (" (" + std::to_string(landmarks.size()) + " sidecar landmarks)") : "");
    }
    catch (const std::exception& e)
    {
        // Setup failed part-way (e.g. hole capping): leave the tab in its "no pair loaded" state.
        HAVE_PAIRWISE_MESHES = false;
        solve_mesh_A = nullptr;
        solve_mesh_B = nullptr;
        solve_geometry_A = nullptr;
        solve_geometry_B = nullptr;
        PAIR_LOAD_STATUS_MSG = std::string("Load pair error: ") + e.what();
    }
}

void drawPairwiseTab()
{
    const ImGuiTreeNodeFlags pairLoadFlags = HAVE_PAIRWISE_MESHES ? 0 : ImGuiTreeNodeFlags_DefaultOpen;
    if (ImGui::TreeNodeEx("Load / Switch Mesh Pair", pairLoadFlags))
    {
        pathInputWithBrowse("Mesh A Path##pl", PAIR_MESH_A_PATH_BUF, sizeof(PAIR_MESH_A_PATH_BUF), file_dialog::PickMode::File, "Choose mesh A");
        pathInputWithBrowse("Mesh B Path##pl", PAIR_MESH_B_PATH_BUF, sizeof(PAIR_MESH_B_PATH_BUF), file_dialog::PickMode::File, "Choose mesh B");
        ImGui::Checkbox("Keep Largest Component##pl", &KEEP_LARGEST_COMPONENT);
        if (KEEP_LARGEST_COMPONENT)
            ImGui::TextWrapped("Only the shell with the most faces is kept. Inspect discarded anatomy and verify matching openings before use.");
        if (ImGui::Button("Load Pair"))
        {
            loadPairwiseMeshesForGui(PAIR_MESH_A_PATH_BUF, PAIR_MESH_B_PATH_BUF);
        }
        if (!PAIR_LOAD_STATUS_MSG.empty())
        {
            ImGui::TextWrapped("%s", PAIR_LOAD_STATUS_MSG.c_str());
        }
        ImGui::TreePop();
    }

    if (!HAVE_PAIRWISE_MESHES || !mesh_A || !mesh_B)
    {
        ImGui::TextWrapped("Enter paths to Mesh A and Mesh B above and click 'Load Pair' (or use the Cohort Atlas & SSM tab).");
        return;
    }
    ImGui::Separator();

    // 1. Topology Pre-Flight Status Box
    {
        const bool ok = PAIRWISE_TOPO_CHECK.compatible;
        const ImVec4 col = ok ? ImVec4(0.2f, 0.85f, 0.3f, 1.0f) : ImVec4(0.95f, 0.28f, 0.25f, 1.0f);
        ImGui::TextColored(col, "Topology Pre-Flight: %s", ok ? "COMPATIBLE" : "MISMATCH");
        ImGui::Text("  A (%s): V=%zu, F=%zu, C=%zu, g=%d, b=%zu",
                    MESHNAME_A.c_str(), TOPO_REPORT_A.nVertices, TOPO_REPORT_A.nFaces,
                    TOPO_REPORT_A.nComponents, TOPO_REPORT_A.genus, TOPO_REPORT_A.nBoundaryLoops);
        ImGui::Text("  B (%s): V=%zu, F=%zu, C=%zu, g=%d, b=%zu",
                    MESHNAME_B.c_str(), TOPO_REPORT_B.nVertices, TOPO_REPORT_B.nFaces,
                    TOPO_REPORT_B.nComponents, TOPO_REPORT_B.genus, TOPO_REPORT_B.nBoundaryLoops);
        if (!ok)
        {
            ImGui::TextWrapped("%s", PAIRWISE_TOPO_CHECK.diagnosticSummary.c_str());
        }
        if (ImGui::Button("Highlight Shortest Loops"))
        {
            highlightMeshShortestLoops(*mesh_A, *extrinsic_geometry_A, TOPO_REPORT_A,
                                       "Shortest/Boundary Loops (A)", Vector3{0, 0, 0});
            highlightMeshShortestLoops(*mesh_B, *extrinsic_geometry_B, TOPO_REPORT_B,
                                       "Shortest/Boundary Loops (B)", targetMeshBBoxShift());
        }
    }

    if (!PAIRWISE_TOPO_CHECK.compatible)
    {
        ImGui::Separator();
        ImGui::TextWrapped("Review each segmentation for extra shells, tunnels and cuts. Each mesh needs one component and corresponding openings before solving.");
        return;
    }

    ImGui::Separator();

    // 2. Primary Compute & Export Action Row (works identically for Coarse-to-Fine AND Dense!)
    if (ImGui::Button("Compute Correspondence"))
    {
        try
        {
            START_TIMING(SOLVE)
            if (USE_COARSE_TO_FINE)
            {
                runCoarseToFinePipeline();
                saveOBJ();
                if (HAVE_C2F_RESULT && LAST_C2F_RESULT.finePhi.size() > 0)
                {
                    std::string phiErr;
                    savePhiFile(PHI_OUTPUT_PATH, LAST_C2F_RESULT.finePhi, phiErr,
                                     LAST_C2F_RESULT.finePhiBasisA, LAST_C2F_RESULT.finePhiBasisB);
                }
            }
            else
            {
                ensureDenseSolverInitialized();
                applyLandmarksToDenseSolver(useSingularityPinning);
                runInitialization();
                if (minimalMatcher->genus() >= 1 && minimalMatcher->poincare().isBuilt() && !EPS_OVERRIDDEN)
                {
                    EPSCOEF = static_cast<float>(minimalMatcher->recommendedEpsilon());
                }
                solve();
                extractVertexCorrespondence();
                saveOBJ();
                if (minimalMatcher->genus() >= 1 && minimalMatcher->poincare().isBuilt())
                {
                    std::string phiErr;
                    savePhiFile(PHI_OUTPUT_PATH, minimalMatcher->poincare().homologyMap(), phiErr,
                                     minimalMatcher->cohomologyA().basisFingerprint(),
                                     minimalMatcher->cohomologyB().basisFingerprint());
                }
            }
            FINISH_TIMING_PRINT(SOLVE)
            PHI_STATUS_MSG = "Correspondence computed & exported with VTK POINT_DATA.";
        }
        catch (const std::exception& e)
        {
            PHI_STATUS_MSG = std::string("Error: ") + e.what();
            std::cerr << PHI_STATUS_MSG << std::endl;
        }
    }
    ImGui::SameLine();
    ImGui::BeginDisabled(!HAVE_PAIRWISE_CORR); // nothing to export until a correspondence exists
    if (ImGui::Button("Export Correspondence (.vtk)"))
    {
        try
        {
            if (!HAVE_PAIRWISE_CORR)
            {
                PHI_STATUS_MSG = "Compute a correspondence first.";
            }
            else if (saveOBJ())
            {
                PHI_STATUS_MSG = "Exported to " + OUTPUT_FILENAME_A + " & " + OUTPUT_FILENAME_B;
            }
            else
            {
                PHI_STATUS_MSG = "Export failed: could not write to " + OUTPUT_DIR;
            }
        }
        catch (const std::exception& e)
        {
            PHI_STATUS_MSG = std::string("Export error: ") + e.what();
        }
    }
    ImGui::EndDisabled();

    if (!USE_COARSE_TO_FINE && minimalMatcher)
    {
        if (ImGui::Button("Initialize"))
        {
            try
            {
                START_TIMING(INITIALIZE)
                applyLandmarksToDenseSolver(useSingularityPinning);
                runInitialization();
                if (minimalMatcher->genus() >= 1 && minimalMatcher->poincare().isBuilt() && !EPS_OVERRIDDEN)
                {
                    EPSCOEF = static_cast<float>(minimalMatcher->recommendedEpsilon());
                }
                FINISH_TIMING_PRINT(INITIALIZE)
                PHI_STATUS_MSG.clear();
            }
            catch (const std::exception& e)
            {
                PHI_STATUS_MSG = std::string("Error: ") + e.what();
                std::cerr << PHI_STATUS_MSG << std::endl;
            }
        }
        ImGui::SameLine();
        // Refine, Reset and Extract read the current section; it does not exist until Initialize (or Compute) ran.
        const bool denseSectionReady = minimalMatcher->currentSection.size() > 0;
        ImGui::BeginDisabled(!denseSectionReady);
        if (ImGui::Button("Refine"))
        {
            try
            {
                START_TIMING(SOLVE)
                solve();
                FINISH_TIMING_PRINT(SOLVE)
            }
            catch (const std::exception& e)
            {
                PHI_STATUS_MSG = std::string("Refine error: ") + e.what();
            }
        }
        ImGui::SameLine();
        if (ImGui::Button("Reset"))
        {
            minimalMatcher->currentSection = minimalMatcher->initializationSection;
        }
        ImGui::SameLine();
        if (ImGui::Button("Extract"))
        {
            try
            {
                extractVertexCorrespondence();
            }
            catch (const std::exception& e)
            {
                PHI_STATUS_MSG = std::string("Extract error: ") + e.what();
            }
        }
        ImGui::EndDisabled();
    }

    if (!PHI_STATUS_MSG.empty())
    {
        ImGui::TextWrapped("%s", PHI_STATUS_MSG.c_str());
    }

    // 3. Live Interactive Morphing Panel
    if (HAVE_PAIRWISE_CORR && PAIRWISE_MORPHER.isInitialized())
    {
        ImGui::Separator();
        if (ImGui::TreeNodeEx("Continuous Morph (A -> B)", ImGuiTreeNodeFlags_DefaultOpen))
        {
            bool morphChanged = false;
            morphChanged |= ImGui::SliderFloat("Morph t", &MORPH_T, 0.0f, 1.0f, "%.3f");
            morphChanged |= ImGui::RadioButton("Linear##pm", &MORPH_MODE, static_cast<int>(MorphMode::LINEAR));
            ImGui::SameLine();
            morphChanged |= ImGui::RadioButton("ARAP##pm", &MORPH_MODE, static_cast<int>(MorphMode::ARAP));
            if (ImGui::Checkbox("Procrustes Align B -> A", &MORPH_PROCRUSTES_ALIGN))
            {
                refreshPairwiseMorpherAndHeatmaps();
                morphChanged = true;
            }
            if (morphChanged)
            {
                updatePairwiseMorphMeshViz();
            }

            ImGui::PushItemWidth(100);
            ImGui::InputInt("Frames##pm", &GUI_MORPH_EXPORT_FRAMES);
            ImGui::PopItemWidth();
            GUI_MORPH_EXPORT_FRAMES = std::clamp(GUI_MORPH_EXPORT_FRAMES, 2, 200);
            ImGui::SameLine();
            if (ImGui::Button("Export Morph Sequence (.vtk)"))
            {
                try
                {
                    const std::string morphDir = OUTPUT_DIR + "/morph";
                    exportMorphSequenceVTK(*mesh_A, PAIRWISE_MORPHER, morphDir,
                                           GUI_MORPH_EXPORT_FRAMES, static_cast<MorphMode>(MORPH_MODE));
                    MORPH_STATUS_MSG = "Exported " + std::to_string(GUI_MORPH_EXPORT_FRAMES) +
                                       " frames to " + morphDir;
                }
                catch (const std::exception& e)
                {
                    MORPH_STATUS_MSG = std::string("Morph export error: ") + e.what();
                }
            }
            if (!MORPH_STATUS_MSG.empty())
            {
                ImGui::TextWrapped("%s", MORPH_STATUS_MSG.c_str());
            }
            ImGui::TreePop();
        }
    }

    // 4. Unified Solver Settings (Coarse-to-Fine & Dense)
    ImGui::Separator();
    if (ImGui::TreeNodeEx("Solver Settings", ImGuiTreeNodeFlags_DefaultOpen))
    {
        const int gClosed = solve_mesh_A ? solve_mesh_A->genus() : 0;
        if (gClosed >= 1)
        {
            int solverMode = USE_COARSE_TO_FINE ? 0 : 1;
            if (ImGui::RadioButton("Coarse-to-Fine (Banded)", &solverMode, 0))
            {
                USE_COARSE_TO_FINE = true;
            }
            ImGui::SameLine();
            if (ImGui::RadioButton("Dense", &solverMode, 1))
            {
                USE_COARSE_TO_FINE = false;
                ensureDenseSolverInitialized();
            }
        }

        ImGui::Text("Initialization Mode:");
        ImGui::RadioButton("Auto##im", &INIT_MODE, static_cast<int>(InitMode::AUTO));
        ImGui::SameLine();
        ImGui::RadioButton("Spectral##im", &INIT_MODE, static_cast<int>(InitMode::SPECTRAL));
        ImGui::SameLine();
        ImGui::RadioButton("Procrustes##im", &INIT_MODE, static_cast<int>(InitMode::PROCRUSTES));
        ImGui::SameLine();
        ImGui::RadioButton("Closest##im", &INIT_MODE, static_cast<int>(InitMode::CLOSEST));

        if (USE_COARSE_TO_FINE)
        {
            int ct = static_cast<int>(COARSE_TARGET_VERTS);
            if (ImGui::InputInt("Coarse Target V", &ct))
            {
                COARSE_TARGET_VERTS = static_cast<size_t>(std::max(200, ct));
            }
            ImGui::InputInt("Band Rings (0=auto)", &BAND_RINGS);
            if (BAND_RINGS < 0) BAND_RINGS = 0;
            int maxIt = (CLI_MAX_ITERS > 0) ? CLI_MAX_ITERS : 300;
            if (ImGui::InputInt("Max Iterations", &maxIt))
            {
                CLI_MAX_ITERS = std::max(10, maxIt);
            }
        }
        else if (minimalMatcher)
        {
            ImGui::InputFloat("Unit Norm Penalty", &EPSCOEF);
            ImGui::InputInt("Max Iterations", &minimalMatcher->options.maxIterations);
        }

        if (gClosed >= 1)
        {
            ImGui::Text("Base Curvature:");
            if (ImGui::RadioButton("Arakelov", &POINCARE_BASE_CURVATURE_MODE, static_cast<int>(BaseCurvatureMode::ARAKELOV)))
            {
                if (minimalMatcher) refreshSolver();
            }
            ImGui::SameLine();
            if (ImGui::RadioButton("Area", &POINCARE_BASE_CURVATURE_MODE, static_cast<int>(BaseCurvatureMode::AREA)))
            {
                if (minimalMatcher) refreshSolver();
            }
            if (ImGui::Checkbox("Optimize Flat Holonomy (4g)", &OPTIMIZE_FLAT_HOLONOMY) && minimalMatcher)
            {
                minimalMatcher->options.optimizeFlatHolonomy = OPTIMIZE_FLAT_HOLONOMY;
            }
            if (ImGui::Button("Save Phi"))
            {
                std::string err;
                if (USE_COARSE_TO_FINE && HAVE_C2F_RESULT && LAST_C2F_RESULT.finePhi.size() > 0)
                {
                    PHI_STATUS_MSG = savePhiFile(PHI_OUTPUT_PATH, LAST_C2F_RESULT.finePhi, err,
                                                 LAST_C2F_RESULT.finePhiBasisA, LAST_C2F_RESULT.finePhiBasisB)
                                         ? ("Saved Phi to " + PHI_OUTPUT_PATH)
                                         : err;
                }
                else if (minimalMatcher && minimalMatcher->poincare().isBuilt())
                {
                    PHI_STATUS_MSG = savePhiFile(PHI_OUTPUT_PATH, minimalMatcher->poincare().homologyMap(), err,
                                                 minimalMatcher->cohomologyA().basisFingerprint(),
                                                 minimalMatcher->cohomologyB().basisFingerprint())
                                         ? ("Saved Phi to " + PHI_OUTPUT_PATH)
                                         : err;
                }
                else
                {
                    PHI_STATUS_MSG = "Compute correspondence first before saving Phi.";
                }
            }
        }
        else if (minimalMatcher)
        {
            ImGui::InputInt("Curvature Smoothing Iterations", &minimalMatcher->options.smoothingIterations);
            if (ImGui::RadioButton("Spin Bundle", &BUNDLE_MODE, BundleType::SPIN)) refreshSolver();
            ImGui::SameLine();
            if (ImGui::RadioButton("Skyscraper Bundle", &BUNDLE_MODE, BundleType::SKYSCRAPER)) refreshSolver();
        }
        ImGui::TreePop();
    }

    // 5. Unified Point + Curve Landmarks & Slicer I/O
    ImGui::Separator();
    if (ImGui::TreeNode("Landmarks (Point, Curve & Slicer I/O)"))
    {
        landmarksMenu();
        ImGui::Checkbox("Singularity Pinning", &useSingularityPinning);
        if (!USE_COARSE_TO_FINE && minimalMatcher)
        {
            ImGui::SameLine();
            if (ImGui::Button("Apply to Dense Solver"))
            {
                applyLandmarksToDenseSolver(useSingularityPinning);
            }
        }
        ImGui::TreePop();
    }

    // 6. Visualization options
    ImGui::Separator();
    if (ImGui::Checkbox("Make Embeddings Disjoint", &ensureTargetMeshDisjoint))
    {
        updateTargetMeshVisualization();
        updateLandmarkViz();
    }
    if (!USE_COARSE_TO_FINE && minimalMatcher && minimalMatcher->currentSection.size() > 0 && psMesh_A && psMesh_B &&
        ImGui::Button("Visualize Slice"))
    {
        long long int pickVert_A = psMesh_A->selectVertex();
        long long int pickVert_B = psMesh_B->selectVertex();
        if (pickVert_A >= 0 && pickVert_B >= 0)
        {
            visualizeSlice(mesh_A->vertex(static_cast<size_t>(pickVert_A)),
                           mesh_B->vertex(static_cast<size_t>(pickVert_B)));
        }
    }
}

void drawCohortAtlasTab()
{
    ImGui::Text("Cohort Directory or Manifest:");
    pathInputWithBrowse("##cohortDir", ATLAS_COHORT_PATH_BUF, sizeof(ATLAS_COHORT_PATH_BUF), file_dialog::PickMode::FileOrDirectory, "Choose cohort directory or manifest file");
    ImGui::Checkbox("Keep Largest Component (strip islands)", &ATLAS_KEEP_LARGEST);
    if (ATLAS_KEEP_LARGEST)
        ImGui::TextWrapped("Only the shell with the most faces is kept. Inspect discarded anatomy and verify matching openings before use.");
    if (ImGui::Button("Load Cohort & Run Pre-Flight"))
    {
        loadCohortForGui(ATLAS_COHORT_PATH_BUF);
    }

    // Topology Pre-Flight Table
    if (HAVE_ATLAS_PREFLIGHT)
    {
        const ImVec4 col = atlasPreflight.compatible ? ImVec4(0.2f, 0.85f, 0.3f, 1.0f)
                                                     : ImVec4(0.95f, 0.28f, 0.25f, 1.0f);
        ImGui::TextColored(col, "Pre-Flight: %s (%zu subjects, expected g=%d, b=%zu)",
                           atlasPreflight.compatible ? "PASS" : "MISMATCH",
                           atlasPreflight.reports.size(),
                           atlasPreflight.expectedGenus,
                           atlasPreflight.expectedBoundaryLoops);

        if (ImGui::BeginTable("CohortTopoTable", 8,
                              ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp))
        {
            ImGui::TableSetupColumn("Subject");
            ImGui::TableSetupColumn("V");
            ImGui::TableSetupColumn("F");
            ImGui::TableSetupColumn("C");
            ImGui::TableSetupColumn("g");
            ImGui::TableSetupColumn("b");
            ImGui::TableSetupColumn("Landmarks");
            ImGui::TableSetupColumn("Status");
            ImGui::TableHeadersRow();

            for (size_t i = 0; i < atlasPreflight.reports.size(); ++i)
            {
                const auto& r = atlasPreflight.reports[i];
                const bool isBad = std::find(atlasPreflight.mismatchedIndices.begin(),
                                             atlasPreflight.mismatchedIndices.end(), i) !=
                                   atlasPreflight.mismatchedIndices.end();
                const std::string lmLabel = (i < atlasEntries.size() && !atlasEntries[i].landmarkPath.empty())
                                                ? std::filesystem::path(atlasEntries[i].landmarkPath).filename().string()
                                                : "-";
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGui::TextUnformatted(r.label.c_str());
                ImGui::TableNextColumn();
                ImGui::Text("%zu", r.nVertices);
                ImGui::TableNextColumn();
                ImGui::Text("%zu", r.nFaces);
                ImGui::TableNextColumn();
                ImGui::Text("%zu", r.nComponents);
                ImGui::TableNextColumn();
                ImGui::Text("%d", r.genus);
                ImGui::TableNextColumn();
                ImGui::Text("%zu", r.nBoundaryLoops);
                ImGui::TableNextColumn();
                ImGui::TextUnformatted(lmLabel.c_str());
                ImGui::TableNextColumn();
                ImGui::TextColored(isBad ? ImVec4(0.95f, 0.28f, 0.25f, 1.0f) : ImVec4(0.2f, 0.85f, 0.3f, 1.0f),
                                   "%s", isBad ? "DIFF" : "OK");
            }
            ImGui::EndTable();
        }

        if (!atlasPreflight.compatible && !atlasPreflight.mismatchedIndices.empty() &&
            ImGui::Button("Highlight First Mismatched Subject & Loops"))
        {
            const size_t idx = atlasPreflight.mismatchedIndices.front();
            if (idx < atlasLoadedMeshes.size() && atlasLoadedMeshes[idx])
            {
                polyscope::registerSurfaceMesh("Mismatched Subject: " + atlasPreflight.reports[idx].label,
                                               atlasLoadedGeoms[idx]->vertexPositions,
                                               atlasLoadedMeshes[idx]->getFaceVertexList());
                highlightMeshShortestLoops(*atlasLoadedMeshes[idx], *atlasLoadedGeoms[idx],
                                           atlasPreflight.reports[idx], "Mismatched Subject Loops", Vector3{0, 0, 0});
            }
        }
    }

    ImGui::Separator();
    ImGui::Text("Atlas & GPA Settings:");
    ImGui::SliderInt("Outer Iterations", &ATLAS_OUTER_ITERS, 1, 5);
    ImGui::RadioButton("Shape Space (scale-norm)", &ATLAS_SPACE_MODE, 0);
    ImGui::SameLine();
    ImGui::RadioButton("Form Space (rigid mm)", &ATLAS_SPACE_MODE, 1);

    ImGui::Text("Init Mode:");
    ImGui::RadioButton("Auto##aim", &ATLAS_INIT_MODE, static_cast<int>(InitMode::AUTO));
    ImGui::SameLine();
    ImGui::RadioButton("Spectral##aim", &ATLAS_INIT_MODE, static_cast<int>(InitMode::SPECTRAL));
    ImGui::SameLine();
    ImGui::RadioButton("Procrustes##aim", &ATLAS_INIT_MODE, static_cast<int>(InitMode::PROCRUSTES));

    pathInputWithBrowse("Output Dir##aout", ATLAS_OUTPUT_DIR_BUF, sizeof(ATLAS_OUTPUT_DIR_BUF), file_dialog::PickMode::Directory, "Choose (or create) the atlas output directory");

    if (ImGui::Button("Build Atlas & SSM"))
    {
        try
        {
            if (!HAVE_ATLAS_PREFLIGHT)
            {
                loadCohortForGui(ATLAS_COHORT_PATH_BUF);
            }
            if (HAVE_ATLAS_PREFLIGHT && atlasPreflight.compatible && atlasLoadedMeshes.size() >= 2)
            {
                CohortAtlasOptions aOpts;
                aOpts.outerIterations = ATLAS_OUTER_ITERS;
                aOpts.shapeSpace = (ATLAS_SPACE_MODE == 0);
                aOpts.keepLargestComponent = ATLAS_KEEP_LARGEST;
                aOpts.initMode = static_cast<InitMode>(ATLAS_INIT_MODE);
                aOpts.targetCoarseVertices = COARSE_TARGET_VERTS;
                aOpts.bandRings = BAND_RINGS;
                aOpts.exportPcaModes = ATLAS_PCA_EXPORT_MODES;
                aOpts.numThreads = CLI_NUM_THREADS;
                aOpts.verbose = VERBOSE;

                // Use runCohortAtlas(atlasEntries, aOpts) so any discovered sidecar landmarks
                // (.mrk.json / .fcsv / .pinned) are paired and passed into registration cleanly!
                // Build into a local result: a failed rebuild must not destroy the atlas that is on screen.
                CohortAtlasResult built = runCohortAtlas(atlasEntries, aOpts);
                if (built.success)
                {
                    ATLAS_RESULT = std::move(built);
                    activeAtlasTemplateMesh = ATLAS_RESULT.templateMesh.get();
                    activeAtlasTemplateGeom = ATLAS_RESULT.templateGeom.get();
                    activeShapeModel = ATLAS_RESULT.shapeModel;
                    HAVE_ATLAS_MODEL = true;
                    registerAtlasInPolyscope();
                    ATLAS_STATUS_MSG = "Atlas built (" + std::to_string(ATLAS_RESULT.completedOuterIterations) +
                                       " iters, " + std::to_string(activeShapeModel.nModes) + " PCA modes, " +
                                       std::to_string(static_cast<int>(ATLAS_RESULT.totalMs)) + " ms).";
                }
                else
                {
                    ATLAS_STATUS_MSG = "Atlas build failed" +
                                       std::string(HAVE_ATLAS_MODEL ? " (the atlas on screen is unchanged): " : ": ") +
                                       built.errorMessage;
                }
            }
        }
        catch (const std::exception& e)
        {
            ATLAS_STATUS_MSG = std::string("Atlas error: ") + e.what();
        }
    }

    ImGui::Separator();
    pathInputWithBrowse("Saved Atlas Dir##aload", ATLAS_LOAD_DIR_BUF, sizeof(ATLAS_LOAD_DIR_BUF), file_dialog::PickMode::Directory, "Choose a saved atlas directory");
    if (ImGui::Button("Load Saved Atlas"))
    {
        try
        {
            const std::string dir = ATLAS_LOAD_DIR_BUF;
            const std::string tplPath = (std::filesystem::path(dir) / "atlas_template.vtk").string();
            // Load into temporaries and commit only when both the template and the model loaded and agree.
            std::unique_ptr<ManifoldSurfaceMesh> newTplMesh;
            std::unique_ptr<VertexPositionGeometry> newTplGeom;
            std::tie(newTplMesh, newTplGeom) = readManifoldSurfaceMeshAuto(tplPath);
            ShapeModel newModel = loadShapeModel(dir);
            if (static_cast<size_t>(newModel.nVertices) != newTplMesh->nVertices())
            {
                throw std::runtime_error("atlas_template.vtk and ssm_modes.bin disagree on the number of vertices");
            }
            // Subjects of a previously built cohort belong to a different atlas; they must not be browsed or
            // exported against this template.
            ATLAS_RESULT = CohortAtlasResult{};
            loadedAtlasTemplateMesh = std::move(newTplMesh);
            loadedAtlasTemplateGeom = std::move(newTplGeom);
            activeShapeModel = std::move(newModel);
            activeAtlasTemplateMesh = loadedAtlasTemplateMesh.get();
            activeAtlasTemplateGeom = loadedAtlasTemplateGeom.get();
            HAVE_ATLAS_MODEL = true;
            registerAtlasInPolyscope();
            ATLAS_STATUS_MSG = "Loaded saved atlas (" + std::to_string(activeShapeModel.nSubjects) +
                               " subjects, " + std::to_string(activeShapeModel.nModes) + " PCA modes).";
        }
        catch (const std::exception& e)
        {
            ATLAS_STATUS_MSG = std::string("Load saved atlas error: ") + e.what();
        }
    }

    if (!ATLAS_STATUS_MSG.empty())
    {
        ImGui::TextWrapped("%s", ATLAS_STATUS_MSG.c_str());
    }

    // Interactive PCA Mode Explorer
    if (HAVE_ATLAS_MODEL && activeAtlasTemplateMesh && psAtlasTemplate)
    {
        ImGui::Separator();
        if (ImGui::TreeNodeEx("Interactive PCA Mode Explorer", ImGuiTreeNodeFlags_DefaultOpen))
        {
            ImGui::Text("Template V=%zu | Modes=%d | Space=%s",
                        activeShapeModel.nVertices, activeShapeModel.nModes,
                        activeShapeModel.shapeSpace ? "Shape" : "Form");

            bool colorChanged = false;
            colorChanged |= ImGui::RadioButton("Pointwise Variance", &activeAtlasColorMode, 0);
            ImGui::SameLine();
            colorChanged |= ImGui::RadioButton("RMS Displacement (mm)", &activeAtlasColorMode, 1);
            if (colorChanged && activeShapeModel.pointwiseVariance.size() == activeAtlasTemplateMesh->nVertices())
            {
                auto qVar = psAtlasTemplate->addVertexScalarQuantity("Pointwise Variance", activeShapeModel.pointwiseVariance);
                auto qRms = psAtlasTemplate->addVertexScalarQuantity("RMS Displacement (mm)", activeShapeModel.pointwiseRmsDisp);
                qVar->setEnabled(activeAtlasColorMode == 0);
                qRms->setEnabled(activeAtlasColorMode == 1);
            }

            bool sliderChanged = false;
            for (size_t k = 0; k < pcaSliderSigmas.size(); ++k)
            {
                char lbl[128];
                const double pct = (static_cast<Eigen::Index>(k) < activeShapeModel.explainedRatio.size())
                                       ? (100.0 * activeShapeModel.explainedRatio(static_cast<Eigen::Index>(k)))
                                       : 0.0;
                std::snprintf(lbl, sizeof(lbl), "Mode %zu (%.1f%%)##pca", k + 1, pct);
                sliderChanged |= ImGui::SliderFloat(lbl, &pcaSliderSigmas[k], -3.0f, 3.0f, "%.2f sd");
            }
            if (sliderChanged)
            {
                updateAtlasPCAMesh();
            }
            if (ImGui::Button("Reset to Mean"))
            {
                std::fill(pcaSliderSigmas.begin(), pcaSliderSigmas.end(), 0.0f);
                updateAtlasPCAMesh();
            }

            // Subject Browser & Mean <-> Subject Morph
            if (ATLAS_RESULT.success && !ATLAS_RESULT.resampledAlignedShapes.empty())
            {
                ImGui::Separator();
                const int nSub = static_cast<int>(ATLAS_RESULT.subjectNames.size());
                selectedAtlasSubject = std::clamp(selectedAtlasSubject, 0, nSub - 1);
                if (ImGui::BeginCombo("Browse Subject", ATLAS_RESULT.subjectNames[static_cast<size_t>(selectedAtlasSubject)].c_str()))
                {
                    for (int i = 0; i < nSub; ++i)
                    {
                        const bool isSel = (i == selectedAtlasSubject);
                        if (ImGui::Selectable(ATLAS_RESULT.subjectNames[static_cast<size_t>(i)].c_str(), isSel))
                        {
                            selectedAtlasSubject = i;
                            atlasSubjectMorpherIdx = -1;
                            refreshAtlasSubjectOverlay();
                            if (subjectMorphT > 0.0f)
                            {
                                atlasSubjectMorpher.initialize(
                                    *activeAtlasTemplateMesh,
                                    activeShapeModel.meanShape,
                                    ATLAS_RESULT.resampledAlignedShapes[static_cast<size_t>(selectedAtlasSubject)],
                                    false, false);
                                atlasSubjectMorpherIdx = selectedAtlasSubject;
                                const Eigen::MatrixXd Xt = atlasSubjectMorpher.evaluate(
                                    static_cast<double>(subjectMorphT), MorphMode::LINEAR);
                                psAtlasTemplate->updateVertexPositions(
                                    matrixToPositions(*activeAtlasTemplateMesh, Xt));
                            }
                        }
                        if (isSel) ImGui::SetItemDefaultFocus();
                    }
                    ImGui::EndCombo();
                }

                if (ImGui::Checkbox("Overlay Selected Subject", &overlaySelectedSubject))
                {
                    refreshAtlasSubjectOverlay();
                }

                if (ImGui::SliderFloat("Morph Mean <-> Subject", &subjectMorphT, 0.0f, 1.0f, "%.2f"))
                {
                    if (atlasSubjectMorpherIdx != selectedAtlasSubject)
                    {
                        atlasSubjectMorpher.initialize(
                            *activeAtlasTemplateMesh,
                            activeShapeModel.meanShape,
                            ATLAS_RESULT.resampledAlignedShapes[static_cast<size_t>(selectedAtlasSubject)],
                            false, false);
                        atlasSubjectMorpherIdx = selectedAtlasSubject;
                    }
                    const Eigen::MatrixXd Xt = atlasSubjectMorpher.evaluate(static_cast<double>(subjectMorphT), MorphMode::LINEAR);
                    psAtlasTemplate->updateVertexPositions(matrixToPositions(*activeAtlasTemplateMesh, Xt));
                }
            }

            // Out-of-Sample Projection
            ImGui::Separator();
            ImGui::Text("Out-of-Sample Projection:");
            pathInputWithBrowse("Subject Mesh##proj", PROJ_SUBJECT_PATH_BUF, sizeof(PROJ_SUBJECT_PATH_BUF), file_dialog::PickMode::File, "Choose subject mesh to project");
            if (ImGui::Button("Project New Subject"))
            {
                try
                {
                    auto [sm, sg] = readManifoldSurfaceMeshAuto(PROJ_SUBJECT_PATH_BUF);
                    if (ATLAS_KEEP_LARGEST && sm->nConnectedComponents() > 1)
                    {
                        keepLargestConnectedComponent(sm, sg);
                    }
                    CohortAtlasOptions pOpts;
                    pOpts.shapeSpace = activeShapeModel.shapeSpace;
                    pOpts.initMode = static_cast<InitMode>(ATLAS_INIT_MODE);
                    pOpts.targetCoarseVertices = COARSE_TARGET_VERTS;
                    pOpts.numThreads = CLI_NUM_THREADS;
                    pOpts.verbose = VERBOSE;

                    const std::string sName = std::filesystem::path(PROJ_SUBJECT_PATH_BUF).stem().string();
                    auto projRes = projectSubjectOntoAtlasInMemory(
                        *activeAtlasTemplateMesh, *activeAtlasTemplateGeom, activeShapeModel,
                        *sm, *sg, sName, {}, pOpts);

                    if (projRes.success)
                    {
                        VertexData<Vector3> alignedPos = matrixToPositions(*activeAtlasTemplateMesh, projRes.projection.alignedShape);
                        polyscope::removeSurfaceMesh("Projected Subject", false);
                        psAtlasProjected = polyscope::registerSurfaceMesh(
                            "Projected Subject", alignedPos, activeAtlasTemplateMesh->getFaceVertexList());
                        auto qRes = psAtlasProjected->addVertexScalarQuantity("Residual Anomaly (mm)", projRes.projection.residualMag);
                        qRes->setEnabled(true);

                        std::ostringstream oss;
                        oss << std::fixed << std::setprecision(2)
                            << "Projected '" << sName << "': meanRes=" << projRes.projection.meanResidualMM
                            << "mm, med=" << projRes.projection.medianResidualMM
                            << "mm, max=" << projRes.projection.maxResidualMM
                            << "mm, mahal=" << projRes.projection.mahalanobisDist;
                        PROJECTION_STATUS_MSG = oss.str();
                    }
                    else
                    {
                        PROJECTION_STATUS_MSG = "Projection failed: " + projRes.errorMessage;
                    }
                }
                catch (const std::exception& e)
                {
                    PROJECTION_STATUS_MSG = std::string("Projection error: ") + e.what();
                }
            }
            if (!PROJECTION_STATUS_MSG.empty())
            {
                ImGui::TextWrapped("%s", PROJECTION_STATUS_MSG.c_str());
            }

            // One-click Slicer Bundle Export
            if (ATLAS_RESULT.success)
            {
                ImGui::Separator();
                if (ImGui::Button("Export Full Slicer Atlas Bundle"))
                {
                    try
                    {
                        CohortAtlasOptions eOpts;
                        eOpts.exportPcaModes = ATLAS_PCA_EXPORT_MODES;
                        if (exportCohortAtlasBundle(ATLAS_RESULT, ATLAS_OUTPUT_DIR_BUF, eOpts))
                        {
                            ATLAS_STATUS_MSG = std::string("Exported Slicer atlas bundle to ") + ATLAS_OUTPUT_DIR_BUF;
                        }
                        else
                        {
                            ATLAS_STATUS_MSG = "Failed to export atlas bundle.";
                        }
                    }
                    catch (const std::exception& e)
                    {
                        ATLAS_STATUS_MSG = std::string("Export error: ") + e.what();
                    }
                }
            }
            ImGui::TreePop();
        }
    }
}

void callback()
{
    if (ImGui::BeginTabBar("MainModeTabs"))
    {
        ImGuiTabItemFlags pairFlags = (!LAUNCH_ATLAS_TAB) ? ImGuiTabItemFlags_SetSelected : 0;
        ImGuiTabItemFlags atlasFlags = (LAUNCH_ATLAS_TAB) ? ImGuiTabItemFlags_SetSelected : 0;
        static bool appliedInitialTab = false;
        if (appliedInitialTab)
        {
            pairFlags = 0;
            atlasFlags = 0;
        }
        appliedInitialTab = true;

        // Last-resort barrier: an exception thrown by a handler must become a message, not end the session
        // (Polyscope rethrows from the frame callback, which used to terminate the process).
        if (ImGui::BeginTabItem("Pairwise Matching", nullptr, pairFlags))
        {
            try
            {
                drawPairwiseTab();
            }
            catch (const std::exception& e)
            {
                PHI_STATUS_MSG = std::string("Error: ") + e.what();
                std::cerr << "[GUI] Pairwise tab error: " << e.what() << std::endl;
            }
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Cohort Atlas & SSM", nullptr, atlasFlags))
        {
            try
            {
                drawCohortAtlasTab();
            }
            catch (const std::exception& e)
            {
                ATLAS_STATUS_MSG = std::string("Error: ") + e.what();
                std::cerr << "[GUI] Atlas tab error: " << e.what() << std::endl;
            }
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
}

// Loads an input mesh, turning every failure into one message that names the file and the likely cause.
static void readInputMeshOrThrow(const std::string& path,
                                 std::unique_ptr<ManifoldSurfaceMesh>& outMesh,
                                 std::unique_ptr<VertexPositionGeometry>& outGeom,
                                 MeshFileInfo* outInfo)
{
    std::error_code ec;
    if (!std::filesystem::exists(path, ec))
    {
        throw std::runtime_error("mesh file not found: " + path);
    }
    try
    {
        std::tie(outMesh, outGeom) = readManifoldSurfaceMeshAuto(path, outInfo);
    }
    catch (const std::exception& e)
    {
        throw std::runtime_error(
            "could not load mesh '" + path + "': " + e.what() +
            "\nHint: the solver needs a manifold, consistently oriented triangle surface. A non-manifold edge, "
            "unwelded (duplicated) vertices, or a truncated file all produce this error.");
    }
}

// Two inputs with the same file stem (e.g. subj01/pelvis.vtk and subj02/pelvis.vtk) must not share
// display names or output file names. Prefers the parent folder name; falls back to _A / _B.
static void disambiguateMeshNames(const std::string& pathA, const std::string& pathB,
                                  std::string& nameA, std::string& nameB)
{
    if (nameA != nameB) return;
    const std::string dirA = std::filesystem::path(pathA).parent_path().filename().string();
    const std::string dirB = std::filesystem::path(pathB).parent_path().filename().string();
    const std::string shared = nameA;
    if (!dirA.empty() && !dirB.empty() && dirA != dirB)
    {
        nameA = dirA + "_" + shared;
        nameB = dirB + "_" + shared;
    }
    else
    {
        nameA = shared + "_A";
        nameB = shared + "_B";
    }
    std::cout << "[Names] Both inputs are called '" << shared << "'; using '" << nameA << "' and '" << nameB
              << "' for outputs." << std::endl;
}

static int runMain(int argc, char** argv)
{
    // Configure the argument parser
    args::ArgumentParser parser("Implicit Minimal Surfaces for Bijective Correspondences.");
    args::HelpFlag help(parser, "help", "Display this help menu", {"help"});

    args::Positional<std::string> directory(parser, "directory", "The working directory.");
    args::Positional<std::string> sourceMeshFilename(parser, "source", "A triangulated surface to be matched.");
    args::Positional<std::string> targetMeshFilename(parser, "target", "A triangulated surface to be matched.");

    args::Group group(parser);
    args::Flag verbose(group, "verbose", "Verbose output", {"V", "verbose"});
    args::Flag headless(group, "headless", "Don't use the GUI.", {"l", "headless"});
    args::ValueFlag<double> epsFlag(group, "float", "Override EPSCOEF unit norm penalty.", {"eps"});
    args::ValueFlag<std::string> epsScheduleFlag(group, "csv", "Comma-separated EPSCOEF schedule (e.g. 20,50).", {"eps-schedule"});
    args::ValueFlag<int> maxItersFlag(group, "int", "Maximum L-BFGS iterations per solve.", {"max-iters"});
    args::ValueFlag<std::string> baseCurvFlag(group, "mode", "Poincare base curvature mode: arakelov or area.", {"base-curvature"});
    args::ValueFlag<std::string> initModeFlag(group, "mode", "Initialization mode: auto, spectral, procrustes, or closest.", {"init-mode"});
    args::Flag noFlatHolonomyFlag(group, "no-flat-holonomy", "Disable 4g flat-holonomy optimization for g >= 1.", {"no-flat-holonomy"});
    args::ValueFlag<std::string> phiFlag(group, "path", "Path to 2g x 2g integer homology map (.phi) file.", {"phi"});
    args::ValueFlag<std::string> metricsJsonFlag(group, "path", "Write correspondence metrics summary JSON to path.", {"metrics-json"});
    args::ValueFlag<int> threadsFlag(group, "int", "Number of worker threads (0 = hardware concurrency, 1 = single-threaded).", {"threads"});
    args::Flag coarseToFineFlag(group, "coarse-to-fine", "Enable coarse-to-fine multiresolution + sparse banded k-ring solver.", {"coarse-to-fine"});
    args::Flag denseFlag(group, "dense", "Force dense O(|V_A||V_B|) solver even for large meshes.", {"dense"});
    args::ValueFlag<int> coarseTargetFlag(group, "int", "Target coarse vertex count for coarse-to-fine mode (default: 1600).", {"coarse-target"});
    args::ValueFlag<int> bandRingsFlag(group, "int", "Fine k-ring topological band radius (0 = automatic).", {"band-rings"});

    // Phase 3 Pairwise, Cohort Atlas / SSM, Morphing & Projection flags
    args::ValueFlag<std::string> landmarksAFlag(group, "path", "Source landmarks file (.pinned, .mrk.json, or .fcsv).", {"landmarks-a"});
    args::ValueFlag<std::string> landmarksBFlag(group, "path", "Target landmarks file (.pinned, .mrk.json, or .fcsv).", {"landmarks-b"});
    args::Flag supplementAutoAnchorsFlag(group, "supplement-auto-anchors", "When sparse user landmarks are supplied, supplement distant un-anchored regions with soft automatic anchors.", {"supplement-auto-anchors"});
    args::Flag keepLargestFlag(group, "keep-largest-component", "Keep only the component with the most faces. Check discarded anatomy and matching openings first.", {"keep-largest-component"});
    args::Flag allowIncompleteFlag(group, "allow-incomplete", "Permit diagnostic outputs on completed QA failures (exit 0). Failed atlases and projections remain diagnostic only.", {"allow-incomplete"});
    args::ValueFlag<int> exportMorphFlag(group, "N", "Export N-frame pairwise morph sequence (.vtk) with POINT_DATA.", {"export-morph"});
    args::ValueFlag<std::string> morphModeFlag(group, "mode", "Morph interpolation mode: linear or arap (default: linear).", {"morph-mode"});
    args::ValueFlag<std::string> outputDirFlag(group, "dir", "Output directory for exports, atlas bundle, or projection.", {"output"});
    args::ValueFlag<std::string> atlasFlag(group, "dir_or_manifest", "Run Cohort Atlas & SSM/PCA on a directory or manifest.", {"atlas"});
    args::ValueFlag<int> atlasItersFlag(group, "M", "Outer Fréchet mean iterations for --atlas (default: 2).", {"atlas-iters"});
    args::Flag formSpaceFlag(group, "form-space", "Use Form Space (rigid-only GPA, preserving physical mm size).", {"form-space"});
    args::ValueFlag<std::string> templateFlag(group, "path_or_idx", "Initial or fixed template mesh path, name, or index for --atlas.", {"template"});
    args::Flag fixedTemplateFlag(group, "fixed-template", "Keep the user-supplied --template fixed (single registration pass onto it without Fréchet mean template updates).", {"fixed-template"});
    args::ValueFlag<std::string> templateLandmarksFlag(group, "path", "Landmark file (.mrk.json, .fcsv, or .pinned) for an external --template mesh.", {"template-landmarks"});
    args::ValueFlag<int> pcaModesFlag(group, "K", "Number of PCA modes to export as +/-2sd .vtk (default: 5).", {"pca-modes"});
    args::Flag noLooFlag(group, "no-loo", "Skip Leave-One-Out generalization QA during SSM build.", {"no-loo"});
    args::ValueFlag<int> atlasWorkersFlag(group, "W", "Concurrent subject registration workers for --atlas (0 = auto, 1 = sequential).", {"atlas-workers"});
    args::Flag earlyStopIter1Flag(group, "early-stop-iter1", "Allow --atlas to stop after outer iter 1 if template shift is already below threshold.", {"early-stop-iter1"});
    args::ValueFlag<std::string> projectSubjectFlag(group, "mesh_path", "Out-of-sample subject mesh to project onto saved atlas.", {"project-subject"});
    args::ValueFlag<std::string> atlasModelFlag(group, "atlas_dir", "Saved atlas directory containing atlas_template.vtk & ssm_modes.bin.", {"atlas-model"});

    // Parse args
    try
    {
        parser.ParseCLI(argc, argv);
    }
    catch (args::Help&)
    {
        std::cout << parser;
        return 0;
    } catch (args::ParseError& e)
    {
        std::cerr << e.what() << std::endl;
        std::cerr << parser;
        return 1;
    }

    HEADLESS = headless;
    VERBOSE = verbose;
    KEEP_LARGEST_COMPONENT = keepLargestFlag;
    ATLAS_KEEP_LARGEST = keepLargestFlag;
    SUPPLEMENT_AUTO_ANCHORS = supplementAutoAnchorsFlag;

    // Parse common optional CLI flags before dispatching by mode
    if (epsFlag)
    {
        const double val = args::get(epsFlag);
        if (!std::isfinite(val) || val <= 0.0)
        {
            std::cerr << "Invalid --eps value: must be positive." << std::endl;
            return EXIT_FAILURE;
        }
        EPSCOEF = static_cast<float>(val);
        EPS_OVERRIDDEN = true;
    }

    if (epsScheduleFlag)
    {
        EPS_SCHEDULE.clear();
        std::stringstream ss(args::get(epsScheduleFlag));
        std::string item;
        while (std::getline(ss, item, ','))
        {
            if (item.empty()) continue;
            try
            {
                double val = std::stod(item);
                if (!std::isfinite(val) || val <= 0.0)
                {
                    std::cerr << "Invalid --eps-schedule entry: " << item << std::endl;
                    return EXIT_FAILURE;
                }
                EPS_SCHEDULE.push_back(val);
            }
            catch (...)
            {
                std::cerr << "Could not parse --eps-schedule entry: " << item << std::endl;
                return EXIT_FAILURE;
            }
        }
        if (EPS_SCHEDULE.empty())
        {
            std::cerr << "--eps-schedule must contain at least one positive number." << std::endl;
            return EXIT_FAILURE;
        }
        EPSCOEF = static_cast<float>(EPS_SCHEDULE.back());
        EPS_OVERRIDDEN = true;
    }

    if (baseCurvFlag)
    {
        std::string modeStr = args::get(baseCurvFlag);
        std::transform(modeStr.begin(), modeStr.end(), modeStr.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (modeStr == "arakelov")
            POINCARE_BASE_CURVATURE_MODE = static_cast<int>(BaseCurvatureMode::ARAKELOV);
        else if (modeStr == "area")
            POINCARE_BASE_CURVATURE_MODE = static_cast<int>(BaseCurvatureMode::AREA);
        else
        {
            std::cerr << "Invalid --base-curvature '" << args::get(baseCurvFlag)
                      << "': expected 'arakelov' or 'area'." << std::endl;
            return EXIT_FAILURE;
        }
    }

    if (initModeFlag)
    {
        INIT_MODE_EXPLICIT = true;
        std::string modeStr = args::get(initModeFlag);
        std::transform(modeStr.begin(), modeStr.end(), modeStr.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (modeStr == "auto")
            INIT_MODE = static_cast<int>(InitMode::AUTO);
        else if (modeStr == "closest")
            INIT_MODE = static_cast<int>(InitMode::CLOSEST);
        else if (modeStr == "spectral")
            INIT_MODE = static_cast<int>(InitMode::SPECTRAL);
        else if (modeStr == "procrustes")
            INIT_MODE = static_cast<int>(InitMode::PROCRUSTES);
        else
        {
            std::cerr << "Invalid --init-mode '" << args::get(initModeFlag)
                      << "': expected 'auto', 'closest', 'spectral', or 'procrustes'." << std::endl;
            return EXIT_FAILURE;
        }
        ATLAS_INIT_MODE = INIT_MODE;
    }

    if (morphModeFlag)
    {
        std::string mStr = args::get(morphModeFlag);
        std::transform(mStr.begin(), mStr.end(), mStr.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (mStr == "linear") MORPH_MODE = static_cast<int>(MorphMode::LINEAR);
        else if (mStr == "arap") MORPH_MODE = static_cast<int>(MorphMode::ARAP);
        else
        {
            std::cerr << "Invalid --morph-mode '" << args::get(morphModeFlag)
                      << "': expected 'linear' or 'arap'." << std::endl;
            return EXIT_FAILURE;
        }
    }

    if (exportMorphFlag)
    {
        EXPORT_MORPH_FRAMES = args::get(exportMorphFlag);
        if (EXPORT_MORPH_FRAMES < 2)
        {
            std::cerr << "Invalid --export-morph: must be >= 2." << std::endl;
            return EXIT_FAILURE;
        }
        GUI_MORPH_EXPORT_FRAMES = EXPORT_MORPH_FRAMES;
    }

    if (noFlatHolonomyFlag)
    {
        OPTIMIZE_FLAT_HOLONOMY = false;
        INIT_FLAT_HOLONOMY_FROM_MAP = false;
    }

    if (metricsJsonFlag) METRICS_JSON_PATH = args::get(metricsJsonFlag);

    if (coarseToFineFlag && denseFlag)
    {
        std::cerr << "Error: --coarse-to-fine and --dense are mutually exclusive." << std::endl;
        return EXIT_FAILURE;
    }
    if (coarseTargetFlag)
    {
        const int ct = args::get(coarseTargetFlag);
        if (ct <= 0) { std::cerr << "Invalid --coarse-target: must be positive." << std::endl; return EXIT_FAILURE; }
        COARSE_TARGET_VERTS = static_cast<size_t>(ct);
    }
    if (bandRingsFlag)
    {
        const int br = args::get(bandRingsFlag);
        if (br < 0) { std::cerr << "Invalid --band-rings: must be >= 0." << std::endl; return EXIT_FAILURE; }
        BAND_RINGS = br;
    }
    if (maxItersFlag)
    {
        const int maxIters = args::get(maxItersFlag);
        if (maxIters <= 0) { std::cerr << "Invalid --max-iters: must be positive." << std::endl; return EXIT_FAILURE; }
        CLI_MAX_ITERS = maxIters;
    }
    if (threadsFlag) CLI_NUM_THREADS = args::get(threadsFlag);
    if (allowIncompleteFlag) ALLOW_INCOMPLETE = true;
    if (atlasItersFlag) ATLAS_OUTER_ITERS = std::max(1, args::get(atlasItersFlag));
    if (formSpaceFlag) ATLAS_SPACE_MODE = 1;
    if (pcaModesFlag) ATLAS_PCA_EXPORT_MODES = std::max(0, args::get(pcaModesFlag));

    // =========================================================================
    // MODE A: Out-of-Sample Projection (--project-subject + --atlas-model)
    // =========================================================================
    if (projectSubjectFlag)
    {
        if (!atlasModelFlag)
        {
            std::cerr << "Error: --project-subject requires --atlas-model <atlas_dir>." << std::endl;
            return EXIT_FAILURE;
        }
        const std::string subjPath = args::get(projectSubjectFlag);
        const std::string atlasDir = args::get(atlasModelFlag);
        const std::string outDir = outputDirFlag ? args::get(outputDirFlag) : (atlasDir + "/projections");

        CohortAtlasOptions pOpts;
        pOpts.keepLargestComponent = KEEP_LARGEST_COMPONENT;
        pOpts.initMode = static_cast<InitMode>(INIT_MODE);
        pOpts.baseCurvature = static_cast<BaseCurvatureMode>(POINCARE_BASE_CURVATURE_MODE);
        pOpts.supplementAutoAnchors = SUPPLEMENT_AUTO_ANCHORS;
        pOpts.targetCoarseVertices = COARSE_TARGET_VERTS;
        pOpts.bandRings = BAND_RINGS;
        pOpts.numThreads = CLI_NUM_THREADS;
        pOpts.allowIncomplete = ALLOW_INCOMPLETE;
        pOpts.verbose = VERBOSE;
        if (!EPS_SCHEDULE.empty()) pOpts.epsSchedule = EPS_SCHEDULE;
        else if (EPS_OVERRIDDEN) pOpts.epsSchedule = {static_cast<double>(EPSCOEF)};
        if (CLI_MAX_ITERS > 0) pOpts.maxIterations = CLI_MAX_ITERS;

        const std::string tplLm = landmarksAFlag ? args::get(landmarksAFlag) : "";
        const std::string subLm = landmarksBFlag ? args::get(landmarksBFlag) : "";
        auto proj = projectNewSubjectOntoAtlas(atlasDir, subjPath, outDir, pOpts, tplLm, subLm);
        if (!proj.success)
        {
            std::cerr << "Projection failed: " << proj.errorMessage << std::endl;
            return proj.qaRejected ? kExitQaFailure : EXIT_FAILURE;
        }
        const RegistrationQAVerdict projQa = evaluateSubjectQA(proj.registrationQA);
        std::cout << "[Projection] Subject='" << proj.subjectName
                  << "' | meanResidual=" << std::fixed << std::setprecision(3) << proj.projection.meanResidualMM
                  << "mm, median=" << proj.projection.medianResidualMM
                  << "mm, p95=" << proj.projection.p95ResidualMM
                  << "mm, max=" << proj.projection.maxResidualMM
                  << "mm | mahal=" << proj.projection.mahalanobisDist
                  << " | t=" << std::setprecision(0) << proj.totalMs << "ms"
                  << " -> " << outDir << std::endl;
        std::cout << formatRegistrationQA(projQa, "registration of '" + proj.subjectName + "' to the atlas template")
                  << std::endl;
        if (proj.diagnosticOnly)
            std::cerr << "[QA] Diagnostic projection only (--allow-incomplete)." << std::endl;
        return EXIT_SUCCESS;
    }

    // =========================================================================
    // MODE B: Multi-Subject Cohort Atlas & SSM (--atlas)
    // =========================================================================
    if (atlasFlag)
    {
        const std::string cohortSpec = args::get(atlasFlag);
        const std::string atlasOut = outputDirFlag ? args::get(outputDirFlag) : "atlas_export";
        std::snprintf(ATLAS_COHORT_PATH_BUF, sizeof(ATLAS_COHORT_PATH_BUF), "%s", cohortSpec.c_str());
        std::snprintf(ATLAS_OUTPUT_DIR_BUF, sizeof(ATLAS_OUTPUT_DIR_BUF), "%s", atlasOut.c_str());
        LAUNCH_ATLAS_TAB = true;

        CohortAtlasOptions aOpts;
        aOpts.outerIterations = ATLAS_OUTER_ITERS;
        aOpts.shapeSpace = (ATLAS_SPACE_MODE == 0);
        aOpts.keepLargestComponent = KEEP_LARGEST_COMPONENT;
        aOpts.initMode = static_cast<InitMode>(ATLAS_INIT_MODE);
        aOpts.baseCurvature = static_cast<BaseCurvatureMode>(POINCARE_BASE_CURVATURE_MODE);
        aOpts.supplementAutoAnchors = SUPPLEMENT_AUTO_ANCHORS;
        aOpts.targetCoarseVertices = COARSE_TARGET_VERTS;
        aOpts.bandRings = BAND_RINGS;
        aOpts.exportPcaModes = ATLAS_PCA_EXPORT_MODES;
        aOpts.computeLOO = !noLooFlag;
        aOpts.allowIncomplete = ALLOW_INCOMPLETE;
        aOpts.numThreads = CLI_NUM_THREADS;
        if (atlasWorkersFlag) aOpts.subjectWorkers = std::max(0, args::get(atlasWorkersFlag));
        if (earlyStopIter1Flag) aOpts.allowEarlyStopAfterIter1 = true;
        aOpts.verbose = VERBOSE;
        if (!EPS_SCHEDULE.empty()) aOpts.epsSchedule = EPS_SCHEDULE;
        else if (EPS_OVERRIDDEN) aOpts.epsSchedule = {static_cast<double>(EPSCOEF)};
        if (CLI_MAX_ITERS > 0) aOpts.maxIterations = CLI_MAX_ITERS;

        // Flags that only make sense for a single pair are named, not silently dropped.
        {
            std::vector<std::string> ignored;
            if (phiFlag) ignored.push_back("--phi");
            if (metricsJsonFlag) ignored.push_back("--metrics-json");
            if (landmarksAFlag) ignored.push_back("--landmarks-a");
            if (landmarksBFlag) ignored.push_back("--landmarks-b");
            if (exportMorphFlag) ignored.push_back("--export-morph");
            if (morphModeFlag) ignored.push_back("--morph-mode");
            if (denseFlag) ignored.push_back("--dense");
            if (coarseToFineFlag) ignored.push_back("--coarse-to-fine");
            if (noFlatHolonomyFlag) ignored.push_back("--no-flat-holonomy");
            if (!ignored.empty())
            {
                std::cerr << "[CohortAtlas] Warning: these flags apply to pairwise matching and are ignored with --atlas:";
                for (const auto& f : ignored) std::cerr << " " << f;
                std::cerr << " (landmarks are read from files next to each subject mesh)." << std::endl;
            }
        }

        if (templateFlag)
        {
            const std::string tSpec = args::get(templateFlag);
            bool allDigits = !tSpec.empty() && std::all_of(tSpec.begin(), tSpec.end(),
                                                           [](unsigned char c) { return std::isdigit(c); });
            if (tSpec.empty())
            {
                std::cerr << "Empty --template. Omit the option to select the medoid." << std::endl;
                return EXIT_FAILURE;
            }
            if (allDigits)
            {
                try { aOpts.templateIndex = std::stoi(tSpec); }
                catch (const std::out_of_range&)
                {
                    std::cerr << "Template index out of range: " << tSpec << std::endl;
                    return EXIT_FAILURE;
                }
            }
            else aOpts.templatePath = tSpec;
        }
        aOpts.fixedTemplate = fixedTemplateFlag;
        if (templateLandmarksFlag) aOpts.templateLandmarkPath = args::get(templateLandmarksFlag);

        if (HEADLESS)
        {
            try
            {
                auto entries = discoverCohortSubjects(cohortSpec);
                CohortAtlasResult atlas = runCohortAtlas(entries, aOpts);
                if (!atlas.success)
                {
                    std::cerr << "[CohortAtlas] Failed:\n" << atlas.errorMessage << std::endl;
                    return atlas.qaRejected ? kExitQaFailure : EXIT_FAILURE;
                }
                if (!exportCohortAtlasBundle(atlas, atlasOut, aOpts))
                {
                    std::cerr << "[CohortAtlas] Failed to export atlas bundle to " << atlasOut << std::endl;
                    return EXIT_FAILURE;
                }
                std::cout << "[CohortAtlas] Success: N=" << atlas.subjectNames.size()
                          << ", g=" << atlas.topologyCheck.expectedGenus
                          << ", V_T=" << atlas.templateMesh->nVertices()
                          << ", modes=" << atlas.shapeModel.nModes
                          << ", iters=" << atlas.completedOuterIterations
                          << ", total=" << std::fixed << std::setprecision(0) << atlas.totalMs << "ms"
                          << ", PeakRSS=" << std::setprecision(1) << atlas.peakRssMB << "MB"
                          << " -> " << atlasOut << std::endl;

                // Shared quality gate, one verdict per subject. Identical warnings are reported once.
                size_t nFail = 0, nWarn = 0;
                std::map<std::string, std::vector<std::string>> warnBySubject;
                for (const auto& q : atlas.finalSubjectQA)
                {
                    const RegistrationQAVerdict v = evaluateSubjectQA(q);
                    if (!v.passed())
                    {
                        ++nFail;
                        std::cout << formatRegistrationQA(v, "subject '" + q.name + "'") << std::endl;
                    }
                    else if (!v.warnings.empty())
                    {
                        ++nWarn;
                    }
                    if (v.passed())
                    {
                        for (const auto& w : v.warnings) warnBySubject[w].push_back(q.name);
                    }
                }
                std::cout << "[QA] " << (nFail ? "FAIL" : (nWarn ? "WARN" : "PASS")) << ": "
                          << (atlas.finalSubjectQA.size() - nFail - nWarn) << " subject(s) passed, " << nWarn
                          << " with warnings, " << nFail << " failed. Per-subject verdicts are in atlas_report.json."
                          << std::endl;
                for (const auto& kv : warnBySubject)
                {
                    std::cout << "  WARN (" << kv.second.size() << " subject" << (kv.second.size() == 1 ? "" : "s")
                              << "): " << kv.first << std::endl;
                }
                if (atlas.diagnosticOnly)
                    std::cerr << "[QA] FAIL. Diagnostic atlas only (--allow-incomplete)." << std::endl;
                return EXIT_SUCCESS;
            }
            catch (const std::exception& e)
            {
                std::cerr << "[CohortAtlas] Error: " << e.what() << std::endl;
                return EXIT_FAILURE;
            }
        }
        else
        {
            // Interactive GUI launched directly into Cohort Atlas & SSM tab
            loadCohortForGui(cohortSpec);
            polyscope::init();
            polyscope::state::userCallback = callback;
            polyscope::options::groundPlaneMode = polyscope::GroundPlaneMode::ShadowOnly;
            polyscope::view::setUpDir(polyscope::UpDir::YUp);
            polyscope::view::setFrontDir(polyscope::FrontDir::ZFront);
            polyscope::show();
            return EXIT_SUCCESS;
        }
    }

    // =========================================================================
    // MODE C: Pairwise Correspondence (or empty GUI launch when no args given)
    // =========================================================================
    if (!directory && !sourceMeshFilename && !targetMeshFilename && !HEADLESS)
    {
        LAUNCH_ATLAS_TAB = true;
        polyscope::init();
        polyscope::state::userCallback = callback;
        polyscope::options::groundPlaneMode = polyscope::GroundPlaneMode::ShadowOnly;
        polyscope::view::setUpDir(polyscope::UpDir::YUp);
        polyscope::view::setFrontDir(polyscope::FrontDir::ZFront);
        polyscope::show();
        return EXIT_SUCCESS;
    }

    if (!directory)
    {
        std::cerr << "Please specify a working directory as an argument (or use --atlas / --project-subject)." << std::endl;
        return EXIT_FAILURE;
    }
    if (!sourceMeshFilename)
    {
        std::cerr << "Please specify a source mesh file as argument." << std::endl;
        return EXIT_FAILURE;
    }
    if (!targetMeshFilename)
    {
        std::cerr << "Please specify a target mesh file as argument." << std::endl;
        return EXIT_FAILURE;
    }

    // Load mesh paths
    INPUT_DIR = args::get(directory);
    OUTPUT_DIR = outputDirFlag ? args::get(outputDirFlag) : (INPUT_DIR + "/" + OUTPUT_DIR);

    // A mesh argument that is already an absolute path is used as given; otherwise it is relative to the directory.
    auto resolveInputPath = [&](const std::string& name) -> std::string {
        const std::filesystem::path p(name);
        return p.is_absolute() ? p.string() : (std::filesystem::path(INPUT_DIR) / p).string();
    };
    std::string sourceMeshFilePath = resolveInputPath(args::get(sourceMeshFilename));
    std::string targetMeshFilePath = resolveInputPath(args::get(targetMeshFilename));
    std::snprintf(PAIR_MESH_A_PATH_BUF, sizeof(PAIR_MESH_A_PATH_BUF), "%s", sourceMeshFilePath.c_str());
    std::snprintf(PAIR_MESH_B_PATH_BUF, sizeof(PAIR_MESH_B_PATH_BUF), "%s", targetMeshFilePath.c_str());

    MESHNAME_A = polyscope::guessNiceNameFromPath(sourceMeshFilePath);
    MESHNAME_B = polyscope::guessNiceNameFromPath(targetMeshFilePath);
    disambiguateMeshNames(sourceMeshFilePath, targetMeshFilePath, MESHNAME_A, MESHNAME_B);
    const std::string extOutA = isVTKFilename(sourceMeshFilePath) ? ".vtk" : ".obj";
    OUTPUT_FILENAME_A = OUTPUT_DIR + "/" + MESHNAME_A + "_mapped" + extOutA;
    const std::string extOutB = isVTKFilename(targetMeshFilePath) ? ".vtk" : ".obj";
    OUTPUT_FILENAME_B = OUTPUT_DIR + "/" + MESHNAME_B + "_mapped" + extOutB;

    // Sidecar landmark files live next to each mesh and share its file stem.
    auto resolveDefaultLandmarkPath = [&](const std::string& meshPath) -> std::string {
        const std::filesystem::path mp(meshPath);
        const std::filesystem::path dir = mp.has_parent_path() ? mp.parent_path() : std::filesystem::path(".");
        const std::string stem = mp.stem().string();
        const char* exts[] = {".pinned", ".mrk.json", ".fcsv"};
        std::error_code ec;
        for (const char* ext : exts)
        {
            const std::filesystem::path cand = dir / (stem + ext);
            if (std::filesystem::exists(cand, ec)) return cand.string();
        }
        return (dir / (stem + LANDMARKS_EXTENSION)).string();
    };
    const bool landmarksExplicit = static_cast<bool>(landmarksAFlag) || static_cast<bool>(landmarksBFlag);
    if (static_cast<bool>(landmarksAFlag) != static_cast<bool>(landmarksBFlag))
    {
        std::cerr << "Error: --landmarks-a and --landmarks-b must be given together (only "
                  << (landmarksAFlag ? "--landmarks-a" : "--landmarks-b") << " was given)." << std::endl;
        return EXIT_FAILURE;
    }
    LANDMARKS_FILENAME_A = landmarksAFlag ? args::get(landmarksAFlag) : resolveDefaultLandmarkPath(sourceMeshFilePath);
    LANDMARKS_FILENAME_B = landmarksBFlag ? args::get(landmarksBFlag) : resolveDefaultLandmarkPath(targetMeshFilePath);
    bool landmarksExpected = false; // true when a usable pair of landmark files exists and must therefore be applied
    {
        std::error_code lmEc;
        const bool lmExistsA = std::filesystem::exists(LANDMARKS_FILENAME_A, lmEc);
        const bool lmExistsB = std::filesystem::exists(LANDMARKS_FILENAME_B, lmEc);
        if (landmarksExplicit && (!lmExistsA || !lmExistsB))
        {
            std::cerr << "Error: landmark file not found: " << (!lmExistsA ? LANDMARKS_FILENAME_A : LANDMARKS_FILENAME_B)
                      << std::endl;
            return EXIT_FAILURE;
        }
        if (!landmarksExplicit && lmExistsA != lmExistsB)
        {
            std::cerr << "[Landmarks] Warning: found a landmark file for only one mesh ("
                      << (lmExistsA ? LANDMARKS_FILENAME_A : LANDMARKS_FILENAME_B) << "); expected its partner at "
                      << (lmExistsA ? LANDMARKS_FILENAME_B : LANDMARKS_FILENAME_A) << ". No landmarks will be used."
                      << std::endl;
        }
        landmarksExpected = lmExistsA && lmExistsB;
    }
    std::snprintf(LM_PATH_BUF_A, sizeof(LM_PATH_BUF_A), "%s", LANDMARKS_FILENAME_A.c_str());
    std::snprintf(LM_PATH_BUF_B, sizeof(LM_PATH_BUF_B), "%s", LANDMARKS_FILENAME_B.c_str());

    PHI_INPUT_PATH = phiFlag ? args::get(phiFlag) : (INPUT_DIR + "/" + MESHNAME_A + "x" + MESHNAME_B + ".phi");
    PHI_OUTPUT_PATH = OUTPUT_DIR + "/" + MESHNAME_A + "x" + MESHNAME_B + ".phi";

    const auto tTotalStart = std::chrono::high_resolution_clock::now();

    // Read the meshes (auto-detecting legacy .vtk vs .obj/.ply/.off).
    readInputMeshOrThrow(sourceMeshFilePath, mesh_A, extrinsic_geometry_A, &MESH_INFO_A);
    readInputMeshOrThrow(targetMeshFilePath, mesh_B, extrinsic_geometry_B, &MESH_INFO_B);
    HAVE_PAIRWISE_MESHES = true;

    if (KEEP_LARGEST_COMPONENT)
    {
        // Kept vertices keep their relative order; the old-to-new maps let index-based landmarks follow.
        auto cA = keepLargestConnectedComponent(mesh_A, extrinsic_geometry_A);
        if (cA.modified)
        {
            CLEANUP_OLD_TO_NEW_A = cA.oldToNewVertex;
            std::cout << "[PreFlight] Cleaned A: " << cA.originalComponents << " -> 1 component (removed "
                      << cA.removedFaces << " faces, " << cA.removedVertices << " vertices)" << std::endl;
        }
        auto cB = keepLargestConnectedComponent(mesh_B, extrinsic_geometry_B);
        if (cB.modified)
        {
            CLEANUP_OLD_TO_NEW_B = cB.oldToNewVertex;
            std::cout << "[PreFlight] Cleaned B: " << cB.originalComponents << " -> 1 component (removed "
                      << cB.removedFaces << " faces, " << cB.removedVertices << " vertices)" << std::endl;
        }
    }

    // Topology Pre-Flight inspection
    TOPO_REPORT_A = inspectMeshTopology(*mesh_A, *extrinsic_geometry_A, MESHNAME_A, true, 6);
    TOPO_REPORT_B = inspectMeshTopology(*mesh_B, *extrinsic_geometry_B, MESHNAME_B, true, 6);
    PAIRWISE_TOPO_CHECK = validateCohortTopology({TOPO_REPORT_A, TOPO_REPORT_B});
    if (!PAIRWISE_TOPO_CHECK.compatible)
    {
        std::cerr << PAIRWISE_TOPO_CHECK.diagnosticSummary << std::endl;
        if (HEADLESS) return EXIT_FAILURE;
    }

    // Automatic open-surface hole capping when b >= 1 boundary loops are present (and topology is compatible)
    const size_t bA = mesh_A->nBoundaryLoops();
    const size_t bB = mesh_B->nBoundaryLoops();
    if (PAIRWISE_TOPO_CHECK.compatible && bA > 0 && bA == bB)
    {
        OPEN_SURFACE_CAPPED = true;
        capped_A = capOpenSurfaceMesh(*mesh_A, *extrinsic_geometry_A);
        capped_B = capOpenSurfaceMesh(*mesh_B, *extrinsic_geometry_B);
        solve_mesh_A = capped_A.mesh.get();
        solve_geometry_A = capped_A.geom.get();
        solve_mesh_B = capped_B.mesh.get();
        solve_geometry_B = capped_B.geom.get();
        std::cout << "[HoleCapper] Capped " << bA << " boundary loop(s): A (" << mesh_A->nVertices() << " -> "
                  << solve_mesh_A->nVertices() << " V), B (" << mesh_B->nVertices() << " -> "
                  << solve_mesh_B->nVertices() << " V), closed genus=" << solve_mesh_A->genus() << std::endl;
    }
    else
    {
        OPEN_SURFACE_CAPPED = false;
        solve_mesh_A = mesh_A.get();
        solve_geometry_A = extrinsic_geometry_A.get();
        solve_mesh_B = mesh_B.get();
        solve_geometry_B = extrinsic_geometry_B.get();
    }

    const int closedGenus = PAIRWISE_TOPO_CHECK.compatible ? solve_mesh_A->genus() : TOPO_REPORT_A.genus;
    // Default init mode: AUTO for g >= 1, CLOSEST for g == 0 (when user did not pass --init-mode)
    if (!INIT_MODE_EXPLICIT)
    {
        INIT_MODE = (closedGenus >= 1) ? static_cast<int>(InitMode::AUTO) : static_cast<int>(InitMode::CLOSEST);
    }
    const size_t maxSolveVerts = std::max(solve_mesh_A->nVertices(), solve_mesh_B->nVertices());
    if (PAIRWISE_TOPO_CHECK.compatible)
    {
        if (coarseToFineFlag)
        {
            if (closedGenus >= 1)
            {
                USE_COARSE_TO_FINE = true;
                COARSE_TO_FINE_AUTO = false;
            }
            else
            {
                std::cerr << "[CoarseToFine] Warning: --coarse-to-fine is for genus >= 1; falling back to dense solver for g=0." << std::endl;
                USE_COARSE_TO_FINE = false;
            }
        }
        else if (denseFlag)
        {
            USE_COARSE_TO_FINE = false;
        }
        else if (closedGenus >= 1 && maxSolveVerts > 2500)
        {
            USE_COARSE_TO_FINE = true;
            COARSE_TO_FINE_AUTO = true;
            std::cout << "[CoarseToFine] Auto-enabled for large mesh (g=" << closedGenus
                      << ", V=" << solve_mesh_A->nVertices() << " vs " << solve_mesh_B->nVertices()
                      << "). Pass --dense to override." << std::endl;
        }
    }

    bool haveLandmarks = false;
    if (!PAIRWISE_TOPO_CHECK.compatible)
    {
        haveLandmarks = loadLandmarks(false);
    }
    else if (USE_COARSE_TO_FINE)
    {
        // Load explicit or default .phi file if provided/present (symplecticity checked against fine cohomology)
        std::error_code ec;
        if (phiFlag)
        {
            std::string err;
            if (!loadRawPhiMatrix(PHI_INPUT_PATH, closedGenus, EXPLICIT_FINE_PHI, err))
            {
                std::cerr << err << std::endl;
                return EXIT_FAILURE;
            }
            HAS_EXPLICIT_FINE_PHI = true;
            std::cout << "[CoarseToFine] Loaded explicit fine Phi from " << PHI_INPUT_PATH << std::endl;
        }
        else if (std::filesystem::exists(PHI_INPUT_PATH, ec))
        {
            std::string err;
            if (!loadRawPhiMatrix(PHI_INPUT_PATH, closedGenus, EXPLICIT_FINE_PHI, err))
            {
                std::cerr << err << std::endl;
                return EXIT_FAILURE;
            }
            HAS_EXPLICIT_FINE_PHI = true;
            std::cout << "[CoarseToFine] Loaded default fine Phi from " << PHI_INPUT_PATH << std::endl;
        }

        haveLandmarks = loadLandmarks(/*applyToSolver=*/ false);
        if (OPEN_SURFACE_CAPPED)
        {
            auto loopPerm = matchBoundaryLoops(
                capped_A, capped_B, landmarks,
                INIT_MODE == static_cast<int>(InitMode::CLOSEST),
                CLI_NUM_THREADS);
            boundaryLandmarks = buildBoundaryCurveLandmarks(capped_A, capped_B, loopPerm, true, 1.0);
            if (DOUBLE_WELL_COEF < 15.0f)
            {
                DOUBLE_WELL_COEF = 15.0f;
            }
        }
    }
    else
    {
        intrinsic_geometry_A.reset(new IntegerCoordinatesIntrinsicTriangulation(*solve_mesh_A, *solve_geometry_A, 1e-3));
        intrinsic_geometry_B.reset(new IntegerCoordinatesIntrinsicTriangulation(*solve_mesh_B, *solve_geometry_B, 1e-3));

        intrinsic_geometry_A->requireFaceAreas();
        intrinsic_geometry_B->requireFaceAreas();

        intrinsic_geometry_A->inputEdgeLengths *= std::sqrt(1. / intrinsic_geometry_A->faceAreas.raw().sum());
        intrinsic_geometry_B->inputEdgeLengths *= std::sqrt(1. / intrinsic_geometry_B->faceAreas.raw().sum());

        intrinsic_geometry_A->flipToDelaunay();
        intrinsic_geometry_B->flipToDelaunay();

        intrinsic_geometry_A->refreshQuantities();
        intrinsic_geometry_B->refreshQuantities();

        intrinsic_geometry_A->requireMeshLengthScale();
        intrinsic_geometry_B->requireMeshLengthScale();

        minimalMatcher = std::make_unique<MinimalMatchingSolver>(
            *intrinsic_geometry_A->intrinsicMesh, *intrinsic_geometry_B->intrinsicMesh,
            *intrinsic_geometry_A, *intrinsic_geometry_B, *solve_geometry_A, *solve_geometry_B);

        if (CLI_MAX_ITERS > 0)
        {
            minimalMatcher->options.maxIterations = CLI_MAX_ITERS;
        }
        if (threadsFlag)
        {
            minimalMatcher->options.numThreads = CLI_NUM_THREADS;
        }
        if (minimalMatcher->genus() >= 1)
        {
            minimalMatcher->options.verbose = VERBOSE;
        }

        refreshSolver();

        // Load explicit or default .phi file for genus >= 1 if provided/present
        if (minimalMatcher->genus() >= 1)
        {
            std::error_code ec;
            if (phiFlag)
            {
                Eigen::MatrixXi loadedPhi;
                std::string err;
                if (!loadPhiFile(PHI_INPUT_PATH, loadedPhi, err))
                {
                    std::cerr << err << std::endl;
                    return EXIT_FAILURE;
                }
                minimalMatcher->setHomologyMap(loadedPhi);
                std::cout << "[Poincare] Loaded explicit Phi from " << PHI_INPUT_PATH << std::endl;
            }
            else if (std::filesystem::exists(PHI_INPUT_PATH, ec))
            {
                Eigen::MatrixXi loadedPhi;
                std::string err;
                if (!loadPhiFile(PHI_INPUT_PATH, loadedPhi, err))
                {
                    std::cerr << err << std::endl;
                    return EXIT_FAILURE;
                }
                minimalMatcher->setHomologyMap(loadedPhi);
                std::cout << "[Poincare] Loaded default Phi from " << PHI_INPUT_PATH << std::endl;
            }

            if (!HEADLESS && !EPS_OVERRIDDEN && minimalMatcher->poincare().isBuilt())
            {
                EPSCOEF = static_cast<float>(minimalMatcher->recommendedEpsilon());
            }
        }

        haveLandmarks = loadLandmarks(/*applyToSolver=*/ !OPEN_SURFACE_CAPPED);
        if (OPEN_SURFACE_CAPPED)
        {
            auto loopPerm = matchBoundaryLoops(
                capped_A, capped_B, landmarks,
                INIT_MODE == static_cast<int>(InitMode::CLOSEST),
                minimalMatcher->options.numThreads);
            boundaryLandmarks = buildBoundaryCurveLandmarks(capped_A, capped_B, loopPerm, true, 1.0);
            if (minimalMatcher->options.doubleWellCoeff < 15.0)
            {
                minimalMatcher->options.doubleWellCoeff = 15.0;
                DOUBLE_WELL_COEF = 15.0f;
            }
            applyLandmarksToDenseSolver(true);
        }
    }

    // Landmark files that exist must be applied. Continuing without them would silently solve a different problem.
    if (landmarksExpected && !haveLandmarks && PAIRWISE_TOPO_CHECK.compatible)
    {
        std::cerr << "Error: landmark files " << (landmarksExplicit ? "given on the command line" : "found next to the meshes")
                  << " could not be applied (" << LANDMARKS_FILENAME_A << ", " << LANDMARKS_FILENAME_B << "): "
                  << (LANDMARK_STATUS_MSG.empty() ? std::string("no landmark pairs were produced") : LANDMARK_STATUS_MSG)
                  << std::endl;
        if (HEADLESS || landmarksExplicit) return EXIT_FAILURE;
    }
    if (haveLandmarks)
    {
        std::cout << "[Landmarks] " << landmarks.size() << " landmark(s) applied from " << LANDMARKS_FILENAME_A
                  << " and " << LANDMARKS_FILENAME_B << " | " << LANDMARK_STATUS_MSG << std::endl;
    }
    else
    {
        std::cout << "[Landmarks] none" << std::endl;
    }

    if (!HEADLESS)
    {
        polyscope::init();
        polyscope::state::userCallback = callback;
        psMesh_A = polyscope::registerSurfaceMesh(MESHNAME_A, extrinsic_geometry_A->vertexPositions,
                                                  mesh_A->getFaceVertexList());
        psMesh_B = polyscope::registerSurfaceMesh(MESHNAME_B, extrinsic_geometry_B->vertexPositions,
                                                  mesh_B->getFaceVertexList());
        computeTargetMeshBBoxShift();
        updateTargetMeshVisualization();

        uvA = VertexData<Vector2>(*mesh_A);
        uvB = VertexData<Vector2>(*mesh_B);

        for (Vertex v : mesh_A->vertices())
            uvA[v] = Vector2{
                extrinsic_geometry_A->vertexPositions[v].x + extrinsic_geometry_A->vertexPositions[v].z,
                extrinsic_geometry_A->vertexPositions[v].y};
        for (Vertex v : mesh_B->vertices())
            uvB[v] = Vector2{
                extrinsic_geometry_B->vertexPositions[v].x + extrinsic_geometry_B->vertexPositions[v].z,
                extrinsic_geometry_B->vertexPositions[v].y};

        auto uvA_viz = psMesh_A->addVertexParameterizationQuantity("Source Texture", uvA);
        auto uvB_viz = psMesh_B->addVertexParameterizationQuantity("Source Texture", uvB);

        uvA_viz->setEnabled(true);
        uvA_viz->setStyle(polyscope::ParamVizStyle::LOCAL_RAD);
        uvA_viz->setCheckerSize(0.1);

        uvB_viz->setEnabled(true);
        uvB_viz->setStyle(polyscope::ParamVizStyle::LOCAL_CHECK);
        uvB_viz->setCheckerSize(0.1);

        if (mesh_A->isTriangular()) psMesh_A->setAllPermutations(polyscopePermutations(*mesh_A));
        if (mesh_B->isTriangular()) psMesh_B->setAllPermutations(polyscopePermutations(*mesh_B));

        if (haveLandmarks)
            updateLandmarkViz();

        polyscope::options::groundPlaneMode = polyscope::GroundPlaneMode::ShadowOnly;
        polyscope::view::setUpDir(polyscope::UpDir::YUp);
        polyscope::view::setFrontDir(polyscope::FrontDir::ZFront);
        polyscope::show();
    }
    else
    {
        try
        {
            if (USE_COARSE_TO_FINE)
            {
                runCoarseToFinePipeline();
                if (!saveOBJ()) return EXIT_FAILURE;

                if (HAVE_C2F_RESULT && LAST_C2F_RESULT.finePhi.size() > 0)
                {
                    std::string phiErr;
                    if (!savePhiFile(PHI_OUTPUT_PATH, LAST_C2F_RESULT.finePhi, phiErr,
                                     LAST_C2F_RESULT.finePhiBasisA, LAST_C2F_RESULT.finePhiBasisB))
                    {
                        std::cerr << phiErr << std::endl;
                        return EXIT_FAILURE;
                    }
                }

                if (EXPORT_MORPH_FRAMES >= 2 && PAIRWISE_MORPHER.isInitialized())
                {
                    const std::string morphDir = OUTPUT_DIR + "/morph";
                    exportMorphSequenceVTK(*mesh_A, PAIRWISE_MORPHER, morphDir,
                                           EXPORT_MORPH_FRAMES, static_cast<MorphMode>(MORPH_MODE));
                    std::cout << "[Morph] Exported " << EXPORT_MORPH_FRAMES << " frames ("
                              << (MORPH_MODE == static_cast<int>(MorphMode::ARAP) ? "ARAP" : "Linear")
                              << ") to " << morphDir << std::endl;
                }

                const auto tTotalEnd = std::chrono::high_resolution_clock::now();
                const auto& cs = LAST_C2F_RESULT.stats;
                const double initMs = cs.coarseDecimateMs + cs.coarseSolveMs + cs.upsampleMs + cs.fineSetupMs + cs.fineInitMs;
                const double solveMs = cs.fineSolveMs;
                const double extractMs = cs.fineExtractMs;
                const double totalMs = std::chrono::duration<double, std::milli>(tTotalEnd - tTotalStart).count();

                // The quality check runs on every headless solve, not only when a metrics file is requested.
                const MatcherMetricsSummary summary = computeCorrespondenceMetrics();
                const RegistrationQAVerdict qa = evaluatePairwiseQA(summary);
                if (!METRICS_JSON_PATH.empty())
                {
                    if (!writeMetricsJson(METRICS_JSON_PATH, summary, initMs, solveMs, extractMs, totalMs, &qa))
                    {
                        return EXIT_FAILURE;
                    }
                }
                std::cout << formatRegistrationQA(qa) << std::endl;
                if (!qa.passed())
                {
                    if (!ALLOW_INCOMPLETE)
                    {
                        std::cerr << "The outputs were written, but the result failed the quality check above (exit code "
                                  << kExitQaFailure << "). Pass --allow-incomplete to accept it." << std::endl;
                        return kExitQaFailure;
                    }
                    std::cerr << "[QA] Accepted because --allow-incomplete was given." << std::endl;
                }
            }
            else
            {
                const auto tInitStart = std::chrono::high_resolution_clock::now();
                runInitialization();
                const auto tInitEnd = std::chrono::high_resolution_clock::now();

                if (minimalMatcher->genus() >= 1 && !EPS_OVERRIDDEN && EPS_SCHEDULE.empty())
                {
                    EPS_SCHEDULE = minimalMatcher->recommendedEpsilonSchedule();
                    std::cout << "[Poincare] Using resolution-aware EPSCOEF schedule:";
                    for (double e : EPS_SCHEDULE) std::cout << " " << std::fixed << std::setprecision(1) << e;
                    std::cout << std::endl;
                }

                const auto tSolveStart = std::chrono::high_resolution_clock::now();
                solve();
                const auto tSolveEnd = std::chrono::high_resolution_clock::now();

                const auto tExtStart = std::chrono::high_resolution_clock::now();
                extractVertexCorrespondence();
                const auto tExtEnd = std::chrono::high_resolution_clock::now();

                if (!saveOBJ()) return EXIT_FAILURE;

                if (minimalMatcher->genus() >= 1 && minimalMatcher->poincare().isBuilt())
                {
                    std::string phiErr;
                    if (!savePhiFile(PHI_OUTPUT_PATH, minimalMatcher->poincare().homologyMap(), phiErr,
                                     minimalMatcher->cohomologyA().basisFingerprint(),
                                     minimalMatcher->cohomologyB().basisFingerprint()))
                    {
                        std::cerr << phiErr << std::endl;
                        return EXIT_FAILURE;
                    }
                }

                if (EXPORT_MORPH_FRAMES >= 2 && PAIRWISE_MORPHER.isInitialized())
                {
                    const std::string morphDir = OUTPUT_DIR + "/morph";
                    exportMorphSequenceVTK(*mesh_A, PAIRWISE_MORPHER, morphDir,
                                           EXPORT_MORPH_FRAMES, static_cast<MorphMode>(MORPH_MODE));
                    std::cout << "[Morph] Exported " << EXPORT_MORPH_FRAMES << " frames ("
                              << (MORPH_MODE == static_cast<int>(MorphMode::ARAP) ? "ARAP" : "Linear")
                              << ") to " << morphDir << std::endl;
                }

                const auto tTotalEnd = std::chrono::high_resolution_clock::now();
                const double initMs = std::chrono::duration<double, std::milli>(tInitEnd - tInitStart).count();
                const double solveMs = std::chrono::duration<double, std::milli>(tSolveEnd - tSolveStart).count();
                const double extractMs = std::chrono::duration<double, std::milli>(tExtEnd - tExtStart).count();
                const double totalMs = std::chrono::duration<double, std::milli>(tTotalEnd - tTotalStart).count();

                // The quality check runs on every headless solve, not only when a metrics file is requested.
                const MatcherMetricsSummary summary = computeCorrespondenceMetrics();
                const RegistrationQAVerdict qa = evaluatePairwiseQA(summary);
                if (!METRICS_JSON_PATH.empty())
                {
                    if (!writeMetricsJson(METRICS_JSON_PATH, summary, initMs, solveMs, extractMs, totalMs, &qa))
                    {
                        return EXIT_FAILURE;
                    }
                }
                std::cout << formatRegistrationQA(qa) << std::endl;
                if (!qa.passed())
                {
                    if (!ALLOW_INCOMPLETE)
                    {
                        std::cerr << "The outputs were written, but the result failed the quality check above (exit code "
                                  << kExitQaFailure << "). Pass --allow-incomplete to accept it." << std::endl;
                        return kExitQaFailure;
                    }
                    std::cerr << "[QA] Accepted because --allow-incomplete was given." << std::endl;
                }
            }
        }
        catch (const std::exception& e)
        {
            std::cerr << "Error during headless matching: " << e.what() << std::endl;
            return EXIT_FAILURE;
        }
    }

    return EXIT_SUCCESS;
}

int main(int argc, char** argv)
{
    // No exception may escape: every failure ends with its cause on stderr and a non-zero exit code,
    // never with std::terminate (SIGABRT).
    try
    {
        // Query without initializing a GUI, reading inputs or creating output.
        if (argc == 2 && std::string(argv[1]) == "--ims-capabilities")
        {
            std::cout << R"({"hdaProtocol":2,"registrationGate":2,"modelIdentity":"ims-ssm1-sha256-v1","atlasManifest":1})" << std::endl;
            return 0;
        }
        return runMain(argc, argv);
    }
    catch (const std::exception& e)
    {
        std::cerr << "Error: " << e.what() << std::endl;
        return EXIT_FAILURE;
    }
    catch (...)
    {
        std::cerr << "Error: unknown exception." << std::endl;
        return EXIT_FAILURE;
    }
}
