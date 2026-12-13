// Verify the admission policy independently of having to induce a rare line-search failure.
#include "atlas/cohort_atlas.h"
#include "utilities/lbfgs.h"
#include "tests/synthetic_meshes.h"
#include <iostream>

int main(int argc, char** argv)
{
    using namespace minimalmatching;
    SubjectRegistrationQA q;
    q.succeeded = true;
    q.initialization = "spectral";
    q.totalFacesA = q.totalFacesB = 500;
    q.slicesTotalA = q.slicesTotalB = q.slicesUniqueA = q.slicesUniqueB = 250;
    if (evaluateSubjectQA(q).passed()) return 10;
    q.optimizerStages = {{"coarse", 1., lbfgs::LBFGS_CONVERGENCE, 7}, {"fine", 2., lbfgs::LBFGS_STOP, 22}};
    if (!evaluateSubjectQA(q).passed()) return 11;
    for (int code : {lbfgs::LBFGSERR_MAXIMUMLINESEARCH, lbfgs::LBFGSERR_MAXIMUMITERATION, lbfgs::LBFGS_CANCELED})
    {
        for (int i : {0, 1})
        {
            auto bad = q;
            bad.optimizerStages[i].ret = code;
            if (evaluateSubjectQA(bad).passed()) return 12;
            std::cout << bad.optimizerStages[i].reason() << " " << code << "\n";
        }
    }
    for (auto miss : {&SubjectRegistrationQA::cappedMissingA, &SubjectRegistrationQA::cappedMissingB})
    {
        auto bad = q;
        bad.*miss = 1;
        if (evaluateSubjectQA(bad).passed()) return 13;
    }
    if (argc != 2) return 14;
    // Lower the dense threshold for this small existing torus control. Use the actual
    // coarse-to-fine and warm paths, including their intentional iteration caps.
    CohortAtlasOptions opts;
    opts.templateIndex = 0;
    opts.denseThresholdVertices = 50;
    opts.targetCoarseVertices = 240;
    opts.maxIterations = 1;
    opts.allowIncomplete = true;
    opts.subjectWorkers = 1;
    opts.numThreads = 1;
    opts.outerIterations = 2;
    opts.computeLOO = false;
    auto atlas = runCohortAtlas(discoverCohortSubjects(argv[1]), opts);
    if (!atlas.success || !atlas.diagnosticOnly || atlas.allIterQA.size() != 2)
    {
        std::cerr << atlas.errorMessage << std::endl;
        return 15;
    }
    bool coarse = false, fine = false, warm = false;
    for (const auto& iteration : atlas.allIterQA)
        for (const auto& qa : iteration)
            for (const auto& step : qa.optimizerStages)
            {
                std::cout << qa.initialization << " " << step.stage << " " << step.ret << "\n";
                if (step.completed()) continue;
                if (evaluateSubjectQA(qa).passed()) return 16;
                coarse |= step.stage == "coarse";
                fine |= step.stage == "fine";
                warm |= qa.usedWarmStart;
            }
    if (!(coarse && fine && warm)) return 17;

    // More distinct fine sites than coarse vertices guarantees an information
    // loss on each side. The diagnostic iteration cap keeps this probe small.
    std::vector<std::unique_ptr<ManifoldSurfaceMesh>> meshes;
    std::vector<std::unique_ptr<VertexPositionGeometry>> geoms;
    for (int i = 0; i < 2; ++i)
    {
        auto torus = testing::makeTorus(32, 14, 2.0, 1.0);
        meshes.push_back(std::move(torus.mesh));
        geoms.push_back(std::move(torus.geom));
    }
    opts.targetCoarseVertices = 400; // the solver enforces this minimum
    opts.outerIterations = 1;
    std::vector<std::vector<Landmark>> guides(2);
    for (size_t i = 0; i <= opts.targetCoarseVertices; ++i)
        guides[1].push_back(Landmark{{SurfacePoint(meshes[0]->vertex(i))}, {SurfacePoint(meshes[1]->vertex(i))},
                                     1.0, "site-" + std::to_string(i)});
    const auto result = runCohortAtlasInMemory({"A", "B"}, meshes, geoms, guides, opts);
    if (!result.success || result.allIterQA.size() != 1) return 18;
    const auto& combined = result.allIterQA.at(0).at(1);
    bool lossA = false, lossB = false;
    for (const auto& warning : evaluateSubjectQA(combined).warnings)
    {
        lossA |= warning.find("coarse mesh A: fiducials") != std::string::npos;
        lossB |= warning.find("coarse mesh B: fiducials") != std::string::npos;
    }
    std::cout << "Named sites: " << combined.namedSites.size() << ", coarse warnings: "
              << combined.coarseFiducialWarnings.size() << "\n";
    return (lossA && lossB && combined.namedSites.size() == guides[1].size()) ? 0 : 19;
}
