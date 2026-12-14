"""Standalone regression checks for named atlas history. No native build required."""

import json
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "houdini_hda/src"))
import ims_stats_core as core


def row(name, *, round_number=1, named=True, identity=False):
    stages = [
        {
            "stage": "dense",
            "epsilon": 0.1,
            "ret": 0,
            "iterations": 2,
            "reason": "converged",
        }
    ]
    return {
        "name": name,
        "outerIter": round_number,
        "initialization": "identity" if identity else "closest",
        "slicesTotal": 4,
        "originalVerticesA": 4,
        "originalVerticesB": 5,
        "slicesUnique": 4,
        "missing": 0,
        "totalFaces": 4,
        "invertedFaces": 0,
        "reverseSlices": 5,
        "reverseUnique": 5,
        "reverseMissing": 0,
        "reverseFaces": 6,
        "reverseInversions": 0,
        "cappedMissingA": 0,
        "cappedMissingB": 0,
        "phiExact": True,
        "optimizerStages": [] if identity else stages,
        "qa": {"status": "PASS", "warnings": [], "failures": []},
        "namedFiducials": [
            {
                "label": s,
                "vertexA": i,
                "vertexB": i + 1,
                "snapDistanceA": 0,
                "snapDistanceB": 0.1,
            }
            for i, s in enumerate("XYZ")
        ]
        if named and not identity
        else [],
    }


def report():
    history = [
        row("A", identity=True),
        row("B"),
        row("A", round_number=2),
        row("B", round_number=2),
    ]
    return {
        "registrationGate": 2,
        "diagnosticOnly": False,
        "nSubjects": 2,
        "genus": 0,
        "initialTemplateIndex": 0,
        "templateVertices": 4,
        "completedOuterIterations": 2,
        "templateCurveType": "",
        "nTemplateLandmarks": 3,
        "templateLandmarkLabels": list("XYZ"),
        "templateLandmarkGroups": [[0], [1], [2]],
        "initializationHistory": history,
        "subjects": deepcopy(history[-2:]),
    }


class SavedSites(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def load(self, data):
        (self.folder / "atlas_report.json").write_text(json.dumps(data))
        return core.checked_atlas_report(self.folder, ["A", "B"], 4)

    def test_full_and_mixed(self):
        data = report()
        self.load(data)
        for r in data["initializationHistory"] + data["subjects"]:
            if r["name"] == "B":
                r["namedFiducials"] = []
        self.load(data)

    def test_legacy_unnamed_and_ordered_groups(self):
        for curve in ("", "Curve", "ClosedCurve"):
            data = report()
            data.update(
                templateCurveType=curve,
                templateLandmarkLabels=[],
                templateLandmarkGroups=[[0, 1, 2]],
            )
            for r in data["initializationHistory"] + data["subjects"]:
                del r["namedFiducials"]
            self.load(data)
        data = report()
        for key in (
            "templateLandmarkGroups",
            "templateLandmarkLabels",
            "nTemplateLandmarks",
        ):
            del data[key]
        for r in data["initializationHistory"] + data["subjects"]:
            del r["namedFiducials"]
        self.load(data)

    def test_missing_history_is_not_unguided(self):
        for key, idx in (
            ("initializationHistory", 0),
            ("initializationHistory", 1),
            ("subjects", 1),
        ):
            data = report()
            del data[key][idx]["namedFiducials"]
            with self.assertRaisesRegex(ValueError, "Rebuild"):
                self.load(data)

    def test_bad_template(self):
        for field, value in (
            ("templateLandmarkGroups", [[0], [1], [0]]),
            ("templateLandmarkGroups", [[0], [1], [True]]),
            ("templateLandmarkGroups", [[0], [1], [4]]),
            ("templateLandmarkGroups", [[0], [1, 2], [3]]),
            ("templateLandmarkLabels", ["X", " x ", "Z"]),
            ("templateLandmarkLabels", ["X", "Y", " "]),
            ("templateLandmarkLabels", []),
            ("templateCurveType", "Curve"),
            ("nTemplateLandmarks", 2),
        ):
            with self.subTest(field=field, value=value):
                data = report()
                data[field] = value
                with self.assertRaises(ValueError):
                    self.load(data)
        data = report()
        del data["templateLandmarkLabels"]
        with self.assertRaises(ValueError):
            self.load(data)

    def test_per_side_bounds_uniqueness_and_distances(self):
        for field, invalid in (
            ("label", "x"),
            ("label", "Y"),
            ("label", None),
            ("vertexA", 0),
            ("vertexB", 1),
            ("vertexA", 4),
            ("vertexB", 5),
            ("vertexB", -1),
            ("vertexA", False),
            ("vertexB", 2.0),
            ("snapDistanceA", -1),
            ("snapDistanceB", True),
            ("snapDistanceA", float("inf")),
            ("snapDistanceB", float("nan")),
        ):
            with self.subTest(field=field, value=invalid):
                data = report()
                for r in data["initializationHistory"] + data["subjects"]:
                    if r["name"] == "B":
                        r["namedFiducials"][2][field] = invalid
                with self.assertRaises(ValueError):
                    self.load(data)

    def test_invalid_evidence_dimensions(self):
        data = report()
        data["initializationHistory"][1].update(slicesTotal=5, slicesUnique=5, originalVerticesA=5)
        with self.assertRaisesRegex(ValueError, "template"):
            self.load(data)
        for field in ("templateCurveType", "templateLandmarkGroups"):
            data = report()
            data[field] = None
            with self.assertRaises(ValueError):
                self.load(data)

    def test_seed_and_identity(self):
        data = report()
        data["seedRegistration"] = row("B", named=False)
        self.load(data)
        del data["seedRegistration"]["namedFiducials"]
        with self.assertRaises(ValueError):
            self.load(data)
        data = report()
        data["initializationHistory"][0]["namedFiducials"] = row("A")["namedFiducials"]
        with self.assertRaises(ValueError):
            self.load(data)

    def test_records_disagree(self):
        for record in ("initializationHistory", "subjects"):
            data = report()
            data[record][1]["namedFiducials"][0]["vertexB"] = 4
            with self.assertRaisesRegex(ValueError, "changed"):
                self.load(data)
            data[record][1]["namedFiducials"] = []
            with self.assertRaisesRegex(ValueError, "changed"):
                self.load(data)

    def test_projection_collisions(self):
        projection = row("B")
        projection.update(
            registrationGate=2,
            diagnosticOnly=False,
            pcScoresMM=[1.0],
            modelIdentity={
                "schema": "ims-ssm1-sha256-v1",
                "sha256": "0" * 64,
                "coordinates": "gpa-form-xyz",
                "scores": "pcScoresMM-raw",
                "nModes": 1,
            },
        )
        self.assertEqual(core.checked_projection_scores(projection), [1.0])
        projection["namedFiducials"][2]["vertexB"] = 1
        with self.assertRaisesRegex(ValueError, "share vertex"):
            core.checked_projection_scores(projection)


if __name__ == "__main__":
    unittest.main()
