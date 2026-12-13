"""Scientific regression controls for report admission, joint PCA and validation."""

import csv
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(ROOT / "scripts"),
    str(ROOT / "tests/e2e"),
]
import ims_multi_object_ssm as joint
import ims_stats_cli as cli
from test_scientific_extensions import _write_synthetic_atlas

core = joint.core


def synthetic_parts():
    # Two disjoint asymmetric parts. Known independent pose, size and local shape changes.
    shape = np.array(
        [[0.0, 0.0, 0.0], [7.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 6.0]]
    )
    base = np.vstack([shape, shape * 0.8 + [15, 8, -6]])
    rows = []
    for j, q in enumerate((-1.0, -0.5, 0.0, 0.5, 1.0)):
        raw = base.copy()
        raw[5, 1] += q * 4
        raw[2, 2] += q * q * 3
        c, s = np.cos(q), np.sin(q)
        r = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        rows.append((raw @ r) * (1 + q * 0.2) + [5 * j, -20 + q, 31])
    return np.array(rows)


class Analysis(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.atlas = self.out / "first"
        self.names = list("ABCDE")
        self.raw = synthetic_parts()
        self.faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
        _write_synthetic_atlas(self.atlas, self.names, self.raw[:, :4], self.faces)

    def test_fold_validation(self):
        with self.assertRaisesRegex(ValueError, "training"):
            core.compute_ssm_validation_triad(self.raw[:3], ["p", "p", "q"])
        with self.assertRaisesRegex(ValueError, "participant"):
            core.compute_ssm_validation_triad(self.raw, ["x", "y", "z", "", "w"])
        with self.assertRaisesRegex(ValueError, "training"):
            core.compute_ssm_validation_triad(np.ones_like(self.raw))
        # Full rank two, but one fold contains only collinear observations.
        line = np.zeros((5, 3, 3))
        line[:, 0, 0] = np.arange(5)
        line[4, 2, 2] = 1
        result = core.compute_ssm_validation_triad(line)
        self.assertEqual(result["n_modes"], 1)
        self.assertEqual(len(result["generalization_mean_mm"]), 1)

    def test_exclusion_and_ids(self):
        design = self.out / "design.csv"
        args = SimpleNamespace(
            atlas_dir=self.atlas,
            csv=design,
            out=self.out / "validation.csv",
            seed=42,
            samples=30,
        )

        def run(ids, include, names=None):
            with design.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["subject", "subject_id", "include"])
                writer.writerows(zip(names or self.names, ids, include, strict=True))
            with redirect_stdout(io.StringIO()):
                cli._cmd_validate_ssm(args)

        for ids, include, pattern in (
            ("ppqqr", "11000", "only 2"),
            ("ppqqr", "11100", "training"),
            (["a", "b", "", "d", "e"], "11111", "subject_id"),
        ):
            with self.assertRaisesRegex(ValueError, pattern):
                run(ids, include)
            self.assertFalse(args.out.exists())
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            run("pqrst", "11111", "ABCDD")
        with self.assertRaisesRegex(ValueError, "cover"):
            run("pqrst", "11111", "ABCDF")
        with patch.object(
            cli.core,
            "compute_ssm_validation_triad",
            wraps=cli.core.compute_ssm_validation_triad,
        ) as metric:
            run("ppqrr", "11110")
            self.assertEqual(metric.call_args.args[0].shape[0], 4)
            self.assertEqual(metric.call_args.kwargs["subject_ids"], list("ppqr"))

    def test_fold_lda_uses_training_coordinates(self):
        x = np.random.default_rng(51).normal(size=(12, 4, 3))
        training, held = core._training_pca(x[:-2], x[-2:], 4)
        changed, changed_held = core._training_pca(x[:-2], x[-2:] * 100, 4)
        np.testing.assert_array_equal(training, changed)
        self.assertFalse(np.allclose(held, changed_held))
        mask = np.arange(12) < 6
        ids = np.repeat(np.arange(6), 2).tolist()
        with patch.object(
            core, "_training_pca", wraps=core._training_pca
        ) as training_pca:
            res = core._binary_lda_analysis(
                np.ones((12, 4)),
                mask,
                ~mask,
                None,
                0,
                np.random.default_rng(12),
                ids,
                coordinates=x,
            )
            self.assertTrue(res["valid"])
            self.assertEqual(training_pca.call_count, 6)
            for i, call in enumerate(training_pca.call_args_list):
                np.testing.assert_array_equal(call.args[1], x[2 * i : 2 * i + 2])
                np.testing.assert_array_equal(
                    call.args[0], np.delete(x, [2 * i, 2 * i + 1], axis=0)
                )

    def test_serialized_gpa_and_pca(self):
        other = self.out / "second"
        _write_synthetic_atlas(other, self.names, self.raw[:, 4:], self.faces)
        parts = [("A", self.atlas), ("B", other)]
        for space in ("form", "shape"):
            folder = self.out / space
            with redirect_stdout(io.StringIO()):
                joint.build_multi_object_ssm(parts, folder, space=space)
            bundle = core.load_atlas_bundle_from_disk(folder)
            model = bundle["ssm"]
            restored = joint._load_part_atlas("assembly", folder)
            raw = np.stack([restored["meshes"][k] for k in self.names])
            np.testing.assert_allclose(raw, self.raw, rtol=0, atol=2e-5)
            np.testing.assert_allclose(
                bundle["X_all"].mean(0), model["meanShape"], atol=2e-6
            )
            np.testing.assert_allclose(model["pcScores"].mean(0), 0, atol=1e-12)
            recon = model["meanShape"] + np.einsum(
                "nk,kij->nij", model["pcScores"], model["modes"]
            )
            np.testing.assert_allclose(recon, bundle["X_all"], rtol=0, atol=2e-6)
            with self.assertRaises(FileExistsError):
                joint.build_multi_object_ssm(parts, folder, space=space)
            p = folder / "atlas_report.json"
            report = json.loads(p.read_text())
            del report["jointGate"]
            p.write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                core.load_atlas_bundle_from_disk(folder)

    def test_interrupted_joint_export(self):
        other = self.out / "second"
        _write_synthetic_atlas(other, self.names, self.raw[:, 4:], self.faces)
        parts = [("A", self.atlas), ("B", other)]
        folder = self.out / "interrupted"
        with (
            patch.object(joint.csv, "writer", side_effect=OSError("short write")),
            self.assertRaisesRegex(OSError, "short write"),
        ):
            joint.build_multi_object_ssm(parts, folder, space="form")
        self.assertFalse((folder / "atlas_report.json").exists())
        for name in ("subjects", "pca_modes", "joint_pc_scores.csv", "joint_mean.vtk"):
            stale = self.out / ("existing-" + name)
            stale.mkdir()
            (stale / name).write_text("existing")
            with self.assertRaises(FileExistsError):
                joint.build_multi_object_ssm(parts, stale, space="form")
            self.assertEqual((stale / name).read_text(), "existing")
            self.assertFalse((stale / "atlas_report.json").exists())

    def test_scale_recovery(self):
        raw = np.stack([self.raw[0] * k + [k, 0, -2 * k] for k in (1, 2, 3)])
        for scale in (True, False):
            y, _, t, _ = joint._run_shared_gpa(raw, scale)
            entries = [{"report": {"procrustesTransform": tf}} for tf in t]
            sizes = core.extract_log_centroid_sizes_standalone(entries, range(3), y)[1]
            np.testing.assert_allclose(sizes / sizes[0], [1, 2, 3], atol=1e-12)
        with self.assertRaises(ValueError):
            joint._invert_procrustes(raw[0], None)

    def test_no_diagnostic_export_via_search_path(self):
        bad = self.atlas / "atlas_report.json"
        report = json.loads(bad.read_text())
        report["diagnosticOnly"] = True
        bad.write_text(json.dumps(report))
        alt = self.out / "joint"
        env = dict(os.environ, PYTHONPATH=str(ROOT / "houdini_hda/src"))
        for file, argv in (
            ("ims_stats_cli.py", ["validate-ssm", "--atlas-dir", self.atlas]),
            (
                "ims_multi_object_ssm.py",
                [
                    "--part",
                    f"A:{self.atlas}",
                    "--part",
                    f"B:{self.atlas}",
                    "--out",
                    alt,
                ],
            ),
        ):
            proc = subprocess.run(
                [sys.executable, "-B", ROOT / "scripts" / file, *argv],
                cwd=self.out,
                check=False,
                capture_output=True,
                text=True,
                env=env,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("Diagnostic", proc.stderr)
        self.assertFalse(alt.exists())
        self.assertFalse((self.atlas / "ssm_validation_triad.csv").exists())


if __name__ == "__main__":
    unittest.main()
