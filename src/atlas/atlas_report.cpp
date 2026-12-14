#include "atlas_report.h"
#include "model_reader.h"
#include "../utilities/registration_qa.h"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>

namespace minimalmatching
{
    // Keep filenames identical across the C++ writer and the Python reader,
    // independent of the host's locale.
    std::string sanitizeFilenameStem(const std::string& raw)
    {
        std::string out;
        for (char c : raw)
        {
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                c == '_' || c == '-' || c == '.')
                out.push_back(c);
            else if (c == ' ' || (c >= '\t' && c <= '\r'))
                out.push_back('_');
        }
        return out.empty() ? "subject" : out;
    }

    namespace
    {
        using json = nlohmann::json;

        void requireEvidence(bool ok, const std::string& field)
        {
            if (!ok) throw std::runtime_error("Invalid atlas registration evidence: " + field);
        }

        // Derive paths from the model, never from an untrusted manifest. Only
        // the primary analysis inputs are bound (not logs, plots or sessions).
        json atlasFiles(const std::filesystem::path& dir, const std::vector<std::string>& names,
                        const std::string& modelDigest)
        {
            json files = {{"ssm_modes.bin", modelDigest}};
            auto add = [&](const std::string& path) {
                requireEvidence(!files.count(path), "duplicate output " + path);
                files[path] = ModelReader::fileDigest(dir / path);
            };
            add("atlas_report.json");
            add("atlas_template.vtk");
            for (const char* path : {"ssm_model.json", "atlas_template.pinned", "atlas_template.mrk.json",
                                     "atlas_template.fcsv"})
                if (std::filesystem::exists(dir / path)) add(path);
            for (const auto& name : names)
                add("subjects/" + sanitizeFilenameStem(name) + "_resampled.vtk");
            return {{"schema", "ims-atlas-manifest-v1"}, {"sha256", files}};
        }

        size_t count(const json& row, const char* key)
        {
            const auto& value = row.at(key);
            requireEvidence(value.is_number_unsigned(), key);
            return value.get<size_t>();
        }

        // The first gate-2 reports stored only template labels. They cannot
        // establish that two different subject labels landed on distinct vertices.
        void checkNamedEvidence(const json& report, size_t vertices, size_t n)
        {
            const auto empty = json::array();
            const auto& labels = report.count("templateLandmarkLabels") ? report.at("templateLandmarkLabels") : empty;
            const auto& groups = report.count("templateLandmarkGroups") ? report.at("templateLandmarkGroups") : empty;
            const std::string message = "invalid or missing named fiducial evidence. Rebuild the atlas";
            requireEvidence(labels.is_array() && groups.is_array() &&
                            (groups.empty() || report.count("templateLandmarkLabels")), message);
            std::set<std::string> names;
            std::set<size_t> templateSites;
            if (!labels.empty())
            {
                requireEvidence(groups.size() == labels.size() && count(report, "nTemplateLandmarks") == labels.size() &&
                                report.at("templateCurveType") == "", message);
                for (size_t i = 0; i < labels.size(); ++i)
                {
                    auto name = labels.at(i).get<std::string>();
                    const auto begin = name.find_first_not_of(" \t\n\r\f\v");
                    requireEvidence(begin != std::string::npos, message);
                    name = name.substr(begin, name.find_last_not_of(" \t\n\r\f\v") - begin + 1);
                    for (char& c : name) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
                    const auto& group = groups.at(i);
                    requireEvidence(names.insert(name).second && group.is_array() && group.size() == 1 &&
                                    group.at(0).is_number_unsigned() && group.at(0).get<size_t>() < vertices &&
                                    templateSites.insert(group.at(0).get<size_t>()).second, message);
                }
            }
            auto sites = [&](const json& row, bool seed = false) -> const json& {
                if (!row.count("namedFiducials"))
                {
                    requireEvidence(labels.empty(), message);
                    return empty;
                }
                const auto& list = row.at("namedFiducials");
                requireEvidence(list.is_array(), message);
                if (list.empty()) return list; // explicitly unguided, template identity or seed
                requireEvidence(!seed && row.at("initialization") != "identity" && list.size() == labels.size() &&
                                count(row, "originalVerticesA") == vertices &&
                                count(row, "slicesTotal") >= vertices &&
                                count(row, "reverseSlices") >= count(row, "originalVerticesB"), message);
                std::set<size_t> subjectSites;
                for (size_t i = 0; i < list.size(); ++i)
                {
                    const auto& site = list.at(i);
                    const size_t b = count(site, "vertexB");
                    requireEvidence(site.at("label") == labels.at(i) && count(site, "vertexA") == groups.at(i).at(0).get<size_t>() &&
                                    b < count(row, "originalVerticesB") && subjectSites.insert(b).second, message);
                    for (const auto* field : {"snapDistanceA", "snapDistanceB"})
                    {
                        const auto& d = site.at(field);
                        requireEvidence(d.is_number() && std::isfinite(d.get<double>()) && d.get<double>() >= 0, message);
                    }
                }
                return list;
            };
            if (report.count("seedRegistration")) sites(report.at("seedRegistration"), true);
            const auto& history = report.at("initializationHistory");
            for (size_t i = 0; i < n; ++i)
            {
                const auto& finalSites = sites(report.at("subjects").at(i));
                for (size_t j = i; j < history.size(); j += n)
                {
                    const auto& row = history.at(j);
                    const auto& list = sites(row);
                    requireEvidence(row.at("initialization") == "identity" || list == finalSites, message);
                }
            }
        }

        // A diagnostic record may describe a failed solve. It must never become
        // an ordinary model merely by changing a status string.
        bool checkRow(const json& row, const std::string& name, size_t iteration, bool allowIdentity, bool requirePhi)
        {
            requireEvidence(row.at("name") == name && count(row, "outerIter") == iteration, "subject or iteration");
            const auto& qa = row.at("qa");
            const auto& status = qa.at("status");
            const auto& fails = qa.at("failures");
            const auto& warns = qa.at("warnings");
            requireEvidence(fails.is_array() && warns.is_array(), "QA lists");
            const bool failed = !fails.empty();
            requireEvidence(status == (failed ? "FAIL" : warns.empty() ? "PASS" : "WARN"), "verdict");
            requireEvidence(row.at("phiExact").is_boolean() && (failed || !requirePhi || row.at("phiExact") == true),
                            "inexact homology");
            const auto init = row.at("initialization").get<std::string>();
            const auto& stages = row.at("optimizerStages");
            const bool identity = init == "identity";
            requireEvidence(!init.empty() && (!identity || allowIdentity) && stages.is_array() &&
                            (identity == stages.empty()), "optimizer history");
            for (const auto& stage : stages)
            {
                const auto& kind = stage.at("stage");
                requireEvidence(kind == "dense" || kind == "coarse" || kind == "fine", "optimizer stage");
                const double epsilon = stage.at("epsilon").get<double>();
                requireEvidence(std::isfinite(epsilon) && epsilon > 0, "optimizer weight");
                count(stage, "iterations");
                const auto& code = stage.at("ret");
                requireEvidence(code.is_number_integer(), "optimizer return code");
                const auto reason = stage.at("reason").get<std::string>();
                if (code == 0 || code == 1)
                    requireEvidence(reason == (code == 0 ? "converged" : "relative_decrease"), "optimizer reason");
                else
                    requireEvidence(failed && !reason.empty(), "unsuccessful optimizer");
            }
            auto side = [&](const char* totalKey, const char* uniqueKey, const char* missingKey,
                            const char* faceKey, const char* invertedKey, const char* cappedKey) {
                const auto total = count(row, totalKey), unique = count(row, uniqueKey);
                const auto missing = count(row, missingKey), capped = count(row, cappedKey);
                const auto faces = count(row, faceKey), inverted = count(row, invertedKey);
                requireEvidence(total && faces && unique <= total && missing <= total && capped <= total &&
                                inverted <= faces, totalKey);
                if (!failed)
                {
                    const RegistrationQAThresholds limits;
                    requireEvidence(!missing && !capped && double(unique) / total >= limits.minUniqueSliceFraction &&
                                    double(inverted) / faces <= limits.maxInvertedFaceFraction, "invalid correspondences");
                    requireEvidence((unique == total && inverted == 0) || !warns.empty(), "missing warning");
                }
            };
            side("slicesTotal", "slicesUnique", "missing", "totalFaces", "invertedFaces", "cappedMissingA");
            side("reverseSlices", "reverseUnique", "reverseMissing", "reverseFaces", "reverseInversions", "cappedMissingB");
            return failed;
        }
    }

    AtlasTemplateGuides readAtlasGuides(const std::string& dir)
    {
        std::ifstream input(std::filesystem::path(dir) / "atlas_report.json");
        if (!input) throw std::runtime_error("Missing atlas_report.json");
        const auto report = json::parse(input);
        requireEvidence(count(report, "registrationGate") == 2, "guide format");
        const size_t vertices = count(report, "templateVertices");
        const auto& groups = report.at("templateLandmarkGroups");
        requireEvidence(groups.is_array(), "templateLandmarkGroups");
        AtlasTemplateGuides result;
        std::set<size_t> indices;
        for (const auto& group : groups)
        {
            requireEvidence(group.is_array() && !group.empty(), "empty landmark group");
            auto& dst = result.groups.emplace_back();
            for (const auto& index : group)
            {
                requireEvidence(index.is_number_unsigned() && index.get<size_t>() < vertices, "landmark index");
                dst.push_back(index.get<size_t>());
                indices.insert(dst.back());
            }
        }
        result.labels = report.at("templateLandmarkLabels").get<std::vector<std::string>>();
        result.curveType = report.at("templateCurveType").get<std::string>();
        requireEvidence(result.curveType.empty() || result.curveType == "Curve" ||
                        result.curveType == "ClosedCurve", "templateCurveType");
        requireEvidence(indices.size() == count(report, "nTemplateLandmarks") &&
                        (result.labels.empty() || result.labels.size() == result.groups.size()),
                        "landmark metadata");
        return result;
    }

    void writeAtlasManifest(const std::string& dir, const std::vector<std::string>& names)
    {
        const std::filesystem::path root(dir);
        const auto manifest = atlasFiles(root, names, ModelReader::fileDigest(root / "ssm_modes.bin"));
        std::ofstream out(root / "atlas_manifest.json", std::ios::trunc);
        out << manifest.dump(2) << '\n';
        out.close();
        if (!out) throw std::runtime_error("Failed writing atlas_manifest.json");
    }

    bool diagnosticAtlas(const std::string& dir, const std::vector<std::string>& names,
                         size_t vertices, bool shapeSpace, const std::string& modelDigest)
    {
        std::ifstream input(std::filesystem::path(dir) / "atlas_report.json");
        if (!input) throw std::runtime_error("Missing atlas_report.json");
        const auto report = json::parse(input);
        if (!report.count("registrationGate") || count(report, "registrationGate") != 2)
            throw std::runtime_error("Atlas lacks version 2 optimizer and registration evidence. Rebuild before projection.");
        requireEvidence(report.at("shapeSpace") == shapeSpace, "model coordinate space");
        const auto& subjects = report.at("subjects");
        const auto& history = report.at("initializationHistory");
        const size_t n = names.size(), rounds = count(report, "completedOuterIterations");
        const std::set<std::string> ids(names.begin(), names.end());
        requireEvidence(n && !ids.count("") && ids.size() == n && subjects.is_array() && subjects.size() == n &&
                        count(report, "nSubjects") == n && count(report, "templateVertices") == vertices &&
                        rounds && history.is_array() && history.size() % n == 0 && history.size() / n == rounds,
                        "dimensions");
        const auto& templateIndex = report.at("initialTemplateIndex");
        requireEvidence(templateIndex.is_number_integer() &&
                        (templateIndex == -1 || (templateIndex.is_number_unsigned() && templateIndex.get<size_t>() < n)),
                        "template index");
        const bool requirePhi = count(report, "genus") > 0;
        bool diagnostic = report.at("diagnosticOnly").get<bool>();
        if (report.count("seedRegistration"))
        {
            const auto& seed = report.at("seedRegistration");
            const auto name = seed.at("name").get<std::string>();
            requireEvidence(ids.count(name) == 1, "seed identity");
            diagnostic |= checkRow(seed, name, 1, false, requirePhi);
        }
        for (size_t j = 0; j < history.size(); ++j)
        {
            const size_t i = j % n;
            diagnostic |= checkRow(history.at(j), names[i], 1 + j / n,
                                   j < n && templateIndex == i, requirePhi);
        }
        for (size_t i = 0; i < n; ++i)
        {
            const auto& last = history.at(history.size() - n + i);
            const auto& row = subjects.at(i);
            diagnostic |= checkRow(row, names[i], rounds, rounds == 1 && templateIndex == i, requirePhi);
            for (const auto* key : {"initialization", "originalVerticesA", "originalVerticesB",
                                    "slicesUnique", "slicesTotal", "missing", "totalFaces",
                                    "invertedFaces", "reverseSlices", "reverseUnique", "reverseMissing",
                                    "reverseInversions", "reverseFaces", "cappedMissingA", "cappedMissingB",
                                    "optimizerStages", "phiExact", "qa"})
                requireEvidence(last.at(key) == row.at(key), key);
        }
        checkNamedEvidence(report, vertices, n);
        std::ifstream manifest(std::filesystem::path(dir) / "atlas_manifest.json");
        if (!manifest) throw std::runtime_error("Missing atlas_manifest.json. Rebuild the atlas.");
        requireEvidence(json::parse(manifest) == atlasFiles(dir, names, modelDigest),
                        "atlas files differ from the fitted run. Restore the complete run or rebuild the atlas");
        return diagnostic;
    }
}
