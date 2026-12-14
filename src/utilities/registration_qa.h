#pragma once

// One definition of "this registration can be trusted", shared by the pairwise command line, the cohort
// atlas and out-of-sample projection. Before this header each of those applied its own, weaker test
// (the atlas accepted any result with no unmapped vertex; the pairwise tool accepted everything).

#include <cstddef>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace minimalmatching
{
    // Process exit code when a run completes and writes its outputs, but the result fails the quality gate.
    // (1 is kept for usage errors and failures that produce no result.)
    constexpr int kExitQaFailure = 3;

    struct RegistrationQAThresholds
    {
        double minUniqueSliceFraction = 0.99;      // slices (one per source vertex) with exactly one +1 vortex
        double maxInvertedFaceFraction = 0.01;     // source faces whose image is flipped or collapsed
        bool requirePhiExact = true;                // genus >= 1: the map must induce the homology map it was solved with
        bool requirePhiRawReverseConsistent = true; // genus >= 1: raw reverse consistency required for PASS (and post-opt raw reverse consistency required to pass)
        double maxPhiRepairedColFraction = 0.25;    // genus >= 1: max fraction of 2g columns repaired before pre-opt failure becomes hard FAIL even with post-opt confirmation
        double phiNearbyBetterRelMargin = 0.05;     // genus >= 1: warn if a nearby symplectic Phi lowers Hodge distortion by > 5%
    };

    // Counts describing one registration. Fields that do not apply to a code path keep their defaults.
    struct RegistrationQAInput
    {
        int genus = 0;
        size_t nLandmarks = 0;

        // Slices of A x B, one per source vertex.
        size_t nSlicesA = 0, uniqueA = 0, missingA = 0;
        size_t nSlicesB = 0, uniqueB = 0, missingB = 0;
        bool haveSideB = true;
        // Slices holding only a -1 vortex: the position reported for them is not a correspondence.
        size_t negativeOnlyA = 0, negativeOnlyB = 0;
        // Faces whose discrete winding number (index_twoform / (2*pi)) was non-integral or non-finite.
        size_t nonIntegralWindingA = 0, nonIntegralWindingB = 0;

        // Mapped triangles.
        size_t facesA = 0, invertedA = 0;
        size_t facesB = 0, invertedB = 0;

        // Homology map, genus >= 1.
        bool phiChecked = false;
        bool phiExact = false;
        bool phiRawReverseChecked = false;
        bool phiRawReverseConsistent = true;
        bool phiPostOptRawReverseChecked = false;
        bool phiPostOptRawReverseConsistent = true;
        bool phiNearbyChecked = false;
        double phiHodgeDistortion = 0.0;
        double phiBestNearbyHodgeDistortion = 0.0;
        std::string phiBestNearbySource;

        // Coarse-to-fine winding gate: slices whose band did not enclose net winding +1 before the fine solve.
        bool stokesChecked = false;
        size_t stokesFailedA = 0, stokesFailedB = 0;

        // Open surfaces: vertices left unmapped after the virtual caps are removed.
        size_t uncapMissingA = 0, uncapMissingB = 0;

        // Initialization caveats reported by the automatic initializer.
        bool poseAmbiguous = false; // several initial poses fit equally well (symmetric shape)
        bool phiRepaired = false;   // the homology map needed repair and has no independent confirmation
        int phiRepairedCols = 0;
        bool reflectionFitsBetter = false; // a mirrored pose fits better than every rotation
    };

    struct RegistrationQAVerdict
    {
        std::vector<std::string> failures; // the result should not be used as it stands
        std::vector<std::string> warnings; // usable, with a caveat the user must see

        bool passed() const { return failures.empty(); }
        const char* status() const { return failures.empty() ? (warnings.empty() ? "PASS" : "WARN") : "FAIL"; }
    };

    // One record per optimize() call, including recentering and warm-start passes.
    // Retain failures even when the next epsilon returns success.
    struct OptimizerStage
    {
        std::string stage;
        double epsilon;
        int ret, iterations;

        bool completed() const { return ret == 0 || ret == 1; }
        const char* reason() const
        {
            switch (ret)
            {
            case 0: return "converged";
            case 1: return "relative_decrease";
            case 2: return "canceled";
            case -1008: return "iteration_limit";
            case -1009: return "line_search_limit";
            default: return "optimizer_error";
            }
        }
    };

    inline void checkOptimizerStages(RegistrationQAVerdict& v, const std::vector<OptimizerStage>& stages,
                                     bool required = true)
    {
        if (required && stages.empty())
            v.failures.push_back("no optimizer completion record");
        for (const auto& step : stages)
            if (!step.completed())
                v.failures.push_back(step.stage + " optimizer " + step.reason() + " (ret=" +
                                     std::to_string(step.ret) + ", epsilon=" + std::to_string(step.epsilon) + ")");
    }

    inline void writeOptimizerStages(std::ostream& out, const std::vector<OptimizerStage>& stages)
    {
        out << "[";
        bool first = true;
        for (const auto& stop : stages)
        {
            if (!first) out << ", ";
            first = false;
            out << "{\"stage\":\"" << stop.stage << "\",\"epsilon\":" << stop.epsilon
                << ",\"ret\":" << stop.ret << ",\"iterations\":" << stop.iterations
                << ",\"reason\":\"" << stop.reason() << "\"}";
        }
        out << "]";
    }

    namespace qa_detail
    {
        inline std::string percent(size_t part, size_t whole)
        {
            std::ostringstream os;
            os << std::fixed << std::setprecision(2)
               << (whole > 0 ? 100.0 * static_cast<double>(part) / static_cast<double>(whole) : 0.0) << " %";
            return os.str();
        }

        inline void checkSide(const char* side, size_t nSlices, size_t unique, size_t missing, size_t faces,
                              size_t inverted, size_t stokesFailed, bool stokesChecked, size_t uncapMissing,
                              size_t negativeOnly, size_t nonIntegralWinding, const RegistrationQAThresholds& th,
                              RegistrationQAVerdict& v)
        {
            std::ostringstream os;
            if (nonIntegralWinding > 0)
            {
                os << nonIntegralWinding << " face winding calculation" << (nonIntegralWinding == 1 ? "" : "s")
                   << " on side " << side << " were non-integral or non-finite";
                v.failures.push_back(os.str());
                os.str("");
            }
            if (negativeOnly > 0)
            {
                os << negativeOnly << " of " << nSlices << " slices of " << side
                   << " contain only a negative vortex; the position reported for them is not a correspondence";
                v.failures.push_back(os.str());
                os.str("");
            }
            if (missing > 0)
            {
                os << missing << " of " << nSlices << " vertices of " << side << " have no correspondence";
                v.failures.push_back(os.str());
                os.str("");
            }
            if (uncapMissing > 0)
            {
                os << uncapMissing << " vertices of " << side << " were left unmapped when the boundary caps were removed";
                v.failures.push_back(os.str());
                os.str("");
            }
            if (stokesChecked && stokesFailed > 0)
            {
                os << "the winding check failed on " << stokesFailed << " of " << nSlices << " slices of " << side
                   << "; their correspondences are not reliable";
                v.failures.push_back(os.str());
                os.str("");
            }
            if (nSlices > 0 && unique < nSlices)
            {
                const double frac = static_cast<double>(unique) / static_cast<double>(nSlices);
                os << (nSlices - unique) << " of " << nSlices << " slices of " << side << " ("
                   << percent(nSlices - unique, nSlices) << ") did not resolve to a single correspondence";
                (frac < th.minUniqueSliceFraction ? v.failures : v.warnings).push_back(os.str());
                os.str("");
            }
            if (faces > 0 && inverted > 0)
            {
                const double frac = static_cast<double>(inverted) / static_cast<double>(faces);
                os << inverted << " of " << faces << " faces of " << side << " (" << percent(inverted, faces)
                   << ") are inverted or collapsed under the map";
                (frac > th.maxInvertedFaceFraction ? v.failures : v.warnings).push_back(os.str());
                os.str("");
            }
        }
    } // namespace qa_detail

    inline RegistrationQAVerdict evaluateRegistrationQA(const RegistrationQAInput& in,
                                                        const RegistrationQAThresholds& th = {})
    {
        RegistrationQAVerdict v;
        qa_detail::checkSide("A", in.nSlicesA, in.uniqueA, in.missingA, in.facesA, in.invertedA, in.stokesFailedA,
                             in.stokesChecked, in.uncapMissingA, in.negativeOnlyA, in.nonIntegralWindingA, th, v);
        if (in.haveSideB)
        {
            qa_detail::checkSide("B", in.nSlicesB, in.uniqueB, in.missingB, in.facesB, in.invertedB, in.stokesFailedB,
                                 in.stokesChecked, in.uncapMissingB, in.negativeOnlyB, in.nonIntegralWindingB, th, v);
        }

        if (in.genus >= 1 && in.phiChecked && !in.phiExact)
        {
            const std::string msg =
                "the computed map does not induce the homology map it was solved with (phiExact = false); "
                "at least one handle may be matched in the wrong class";
            (th.requirePhiExact ? v.failures : v.warnings).push_back(msg);
        }
        if (in.genus >= 1 && in.phiPostOptRawReverseChecked && !in.phiPostOptRawReverseConsistent)
        {
            const std::string msg =
                "the final optimized correspondence failed the raw reverse-consistency check (Phi_BA * Phi_AB != I before repair); "
                "at least one handle may be mismatched";
            (th.requirePhiRawReverseConsistent ? v.failures : v.warnings).push_back(msg);
        }
        if (in.genus >= 1 && in.phiRawReverseChecked && !in.phiRawReverseConsistent)
        {
            const int maxAllowedRepaired =
                std::max(2, static_cast<int>(std::ceil(th.maxPhiRepairedColFraction * 2.0 * static_cast<double>(in.genus))));
            const bool confirmedPostOpt =
                in.phiPostOptRawReverseChecked && in.phiPostOptRawReverseConsistent &&
                (!in.phiChecked || in.phiExact) &&
                (in.phiRepairedCols <= maxAllowedRepaired);
            if (confirmedPostOpt)
            {
                v.warnings.push_back(
                    "the initial homology map failed pre-repair reverse consistency (Phi_BA * Phi_AB != I), "
                    "but symplectic repair and post-optimization reverse consistency succeeded; inspect repaired handles");
            }
            else
            {
                const std::string msg =
                    "the inferred homology map failed the raw reverse-consistency check (Phi_BA * Phi_AB != I before repair); "
                    "at least one handle may be mismatched";
                (th.requirePhiRawReverseConsistent ? v.failures : v.warnings).push_back(msg);
            }
        }
        if (in.genus >= 1 && in.phiNearbyChecked && in.phiHodgeDistortion > 0.0 &&
            in.phiBestNearbyHodgeDistortion > 0.0 &&
            in.phiBestNearbyHodgeDistortion < (1.0 - th.phiNearbyBetterRelMargin) * in.phiHodgeDistortion)
        {
            std::ostringstream os;
            os << std::fixed << std::setprecision(4)
               << "a nearby symplectic homology map (" << (in.phiBestNearbySource.empty() ? "candidate" : in.phiBestNearbySource)
               << ") has strictly lower harmonic distortion (" << in.phiBestNearbyHodgeDistortion
               << " vs " << in.phiHodgeDistortion << "); the active Phi may contain a Dehn twist or handle mismatch";
            v.warnings.push_back(os.str());
        }
        if (in.phiRepaired)
        {
            std::ostringstream os;
            os << "the homology map could not be confirmed independently";
            if (in.phiRepairedCols > 0)
            {
                os << ": " << in.phiRepairedCols << " column" << (in.phiRepairedCols == 1 ? " was" : "s were")
                   << " repaired from the reverse direction";
            }
            os << ". If a handle looks mismatched, add a landmark near it";
            v.warnings.push_back(os.str());
        }
        if (in.reflectionFitsBetter)
        {
            v.warnings.push_back("a mirror-image pose fits better than any rotation. If the two meshes are a left/right "
                                 "pair, mirror one of them first: this solver cannot match mirror images");
        }
        if (in.poseAmbiguous)
        {
            v.warnings.push_back("several initial poses fit equally well (the shape looks symmetric); the result may "
                                 "be a symmetry of the intended map. Add landmarks to settle it");
        }
        if (in.genus == 0 && in.nLandmarks < 3)
        {
            std::ostringstream os;
            os << "genus 0 with " << in.nLandmarks << " landmark" << (in.nLandmarks == 1 ? "" : "s")
               << ": a sphere-like surface needs at least 3 landmark pairs to fix the map; "
               << "without them the result depends on the initial pose";
            v.warnings.push_back(os.str());
        }
        return v;
    }

    // Multi-line, human-readable summary: "[QA] PASS" or "[QA] FAIL" followed by one line per reason.
    inline std::string formatRegistrationQA(const RegistrationQAVerdict& v, const std::string& label = "")
    {
        std::ostringstream os;
        os << "[QA] " << v.status();
        if (!label.empty()) os << " (" << label << ")";
        for (const auto& f : v.failures) os << "\n  FAIL: " << f;
        for (const auto& w : v.warnings) os << "\n  WARN: " << w;
        return os.str();
    }

    namespace qa_detail
    {
        inline std::string jsonEscape(const std::string& s)
        {
            std::string out;
            out.reserve(s.size() + 8);
            for (char c : s)
            {
                switch (c)
                {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\n': out += "\\n"; break;
                case '\t': out += "\\t"; break;
                default: out.push_back(c);
                }
            }
            return out;
        }
    } // namespace qa_detail

    // JSON object {"status": "...", "failures": [...], "warnings": [...]} for embedding in a report.
    inline std::string registrationQAToJson(const RegistrationQAVerdict& v)
    {
        std::ostringstream os;
        os << "{\"status\": \"" << v.status() << "\", \"failures\": [";
        for (size_t i = 0; i < v.failures.size(); ++i)
            os << (i ? ", " : "") << "\"" << qa_detail::jsonEscape(v.failures[i]) << "\"";
        os << "], \"warnings\": [";
        for (size_t i = 0; i < v.warnings.size(); ++i)
            os << (i ? ", " : "") << "\"" << qa_detail::jsonEscape(v.warnings[i]) << "\"";
        os << "]}";
        return os.str();
    }
} // namespace minimalmatching
