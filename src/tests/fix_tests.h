#pragma once

// Regression tests for the high-priority findings of PROJECT_REVIEW.md (B1-B10).
// Run with:  genus-validation --stage fixes
//
// Each module's tests live in their own header; this file adds the tests for the shared quality gate
// and runs everything. Every test here fails on the code as it stood before the fixes.

#include "utilities/registration_qa.h"

#include "tests/fix_tests_c2f.h"
#include "tests/fix_tests_cohomology.h"
#include "tests/fix_tests_landmarks.h"
#include "tests/fix_tests_spectral.h"
#include "tests/fix_tests_topology.h"

#include <iostream>
#include <string>

namespace minimalmatching
{
    // [FIX.B1*] The shared quality gate (utilities/registration_qa.h): what must fail, warn and pass.
    inline bool runFixTestsQaGate()
    {
        bool allPass = true;
        auto report = [&](const char* id, const char* what, bool ok, const std::string& detail) {
            allPass = allPass && ok;
            std::cout << "[" << id << "] " << what << ": " << (ok ? "PASS" : "FAIL") << " | " << detail << std::endl;
        };

        // A clean genus >= 1 registration of 1,000 x 1,000 vertices.
        auto clean = []() {
            RegistrationQAInput in;
            in.genus = 2;
            in.nLandmarks = 0;
            in.nSlicesA = in.uniqueA = 1000;
            in.nSlicesB = in.uniqueB = 1000;
            in.facesA = in.facesB = 2000;
            in.phiChecked = true;
            in.phiExact = true;
            in.stokesChecked = true;
            return in;
        };

        {
            const RegistrationQAVerdict v = evaluateRegistrationQA(clean());
            report("FIX.B1a", "Clean registration passes with no caveat",
                   v.passed() && v.warnings.empty() && std::string(v.status()) == "PASS",
                   std::string("status=") + v.status());
        }
        {
            RegistrationQAInput in = clean();
            in.missingA = 1;
            in.uniqueA = 999;
            const RegistrationQAVerdict v = evaluateRegistrationQA(in);
            report("FIX.B1b", "One unmapped vertex fails the gate", !v.passed(),
                   std::string("status=") + v.status() + ", failures=" + std::to_string(v.failures.size()));
        }
        {
            RegistrationQAInput in = clean();
            in.phiExact = false;
            const RegistrationQAVerdict v = evaluateRegistrationQA(in);
            report("FIX.B1c", "A map that does not induce its homology map fails the gate", !v.passed(),
                   std::string("status=") + v.status());
        }
        {
            RegistrationQAInput in = clean();
            in.stokesFailedB = 3;
            const RegistrationQAVerdict v = evaluateRegistrationQA(in);
            report("FIX.B1d", "A failed winding check fails the gate", !v.passed(), std::string("status=") + v.status());
        }
        {
            RegistrationQAInput few = clean();
            few.invertedA = 1; // 0.05 %
            RegistrationQAInput many = clean();
            many.invertedA = 30; // 1.5 %
            const RegistrationQAVerdict vFew = evaluateRegistrationQA(few);
            const RegistrationQAVerdict vMany = evaluateRegistrationQA(many);
            report("FIX.B1e", "Inverted faces warn below the threshold and fail above it",
                   vFew.passed() && !vFew.warnings.empty() && !vMany.passed(),
                   std::string("0.05%=") + vFew.status() + ", 1.5%=" + vMany.status());
        }
        {
            RegistrationQAInput few = clean();
            few.uniqueB = 997; // 99.7 %
            RegistrationQAInput many = clean();
            many.uniqueB = 980; // 98 %
            const RegistrationQAVerdict vFew = evaluateRegistrationQA(few);
            const RegistrationQAVerdict vMany = evaluateRegistrationQA(many);
            report("FIX.B1f", "Non-unique slices warn below the threshold and fail above it",
                   vFew.passed() && !vFew.warnings.empty() && !vMany.passed(),
                   std::string("99.7%=") + vFew.status() + ", 98%=" + vMany.status());
        }
        {
            RegistrationQAInput in = clean();
            in.uncapMissingA = 2;
            const RegistrationQAVerdict v = evaluateRegistrationQA(in);
            report("FIX.B1g", "Vertices lost when caps are removed fail the gate", !v.passed(),
                   std::string("status=") + v.status());
        }
        {
            RegistrationQAInput in = clean();
            in.genus = 0;
            in.phiChecked = false;
            in.nLandmarks = 0;
            const RegistrationQAVerdict v0 = evaluateRegistrationQA(in);
            in.nLandmarks = 3;
            const RegistrationQAVerdict v3 = evaluateRegistrationQA(in);
            report("FIX.B4a", "Genus 0 without 3 landmarks is flagged; with 3 it is not",
                   v0.passed() && v0.warnings.size() == 1 && v3.passed() && v3.warnings.empty(),
                   std::string("0 landmarks=") + v0.status() + ", 3 landmarks=" + v3.status());
        }
        {
            RegistrationQAInput in = clean();
            in.missingA = 1;
            in.invertedB = 1;
            const std::string json = registrationQAToJson(evaluateRegistrationQA(in));
            const bool ok = json.find("\"status\": \"FAIL\"") != std::string::npos &&
                            json.find("\"failures\": [\"") != std::string::npos &&
                            json.find("\"warnings\": [\"") != std::string::npos && json.front() == '{' &&
                            json.back() == '}';
            report("FIX.B1h", "The verdict serialises to a JSON object", ok, "bytes=" + std::to_string(json.size()));
        }
        return allPass;
    }

    inline bool runFixTests()
    {
        std::cout << "\n============================================================\n"
                  << "FIXES: regression tests for PROJECT_REVIEW.md findings B1-B10\n"
                  << "============================================================" << std::endl;
        bool ok = true;
        ok = runFixTestsQaGate() && ok;
        ok = runFixTestsCohomology() && ok;
        ok = runFixTestsLandmarks() && ok;
        ok = runFixTestsSpectral() && ok;
        ok = runFixTestsTopology() && ok;
        ok = runFixTestsCoarseToFine() && ok;
        std::cout << "FIXES OVERALL: " << (ok ? "PASS" : "FAIL") << std::endl;
        return ok;
    }
} // namespace minimalmatching
