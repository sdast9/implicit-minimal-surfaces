"""Synthetic acceptance and rejection cases for fitted atlas files and pairwise QA."""

import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "tests/blender_validation/fixtures"
sys.path.insert(0, str(ROOT / "houdini_hda/src"))
import ims_stats_core as core


def check(value, message):
    if not value:
        raise AssertionError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    path.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")


def open_cohort(folder, named):
    """Cut out one triangle while preserving the fixture's per-mesh landmark order."""
    folder.mkdir()
    for path in sorted((FIX / "train").glob("*.vtk")):
        lines = path.read_text().splitlines()
        faces = lines.index("POLYGONS 768 3072")
        lines[faces] = "POLYGONS 767 3068"
        del lines[faces + 20]
        (folder / path.name).write_text("\n".join(lines) + "\n")
        pins = path.with_suffix(".pinned")
        if not named:
            shutil.copyfile(pins, folder / pins.name)
            continue
        sites = [{"id": str(i), "label": f"site{i}", "positionStatus": "defined",
                  "position": list(map(float, lines[5 + int(vertex)].split()))}
                 for i, vertex in enumerate(pins.read_text().split())]
        save(folder / (path.stem + ".mrk.json"),
             {"markups": [{"type": "Fiducial", "coordinateSystem": "LPS", "controlPoints": sites}]})
    return folder


def exercise(binary, out):
    print("Test output", out, flush=True)

    def run(tag, expected, *args):
        dest, log = out / tag, out / (tag + ".log")
        cmd = [binary, "--headless", "--threads", 2, "--output", dest, *args]
        with log.open("x") as stream:
            rc = subprocess.run(list(map(str, cmd)), cwd=out, stdout=stream, stderr=subprocess.STDOUT).returncode
        check(rc == expected, f"{tag} returned {rc}, expected {expected}. See {log}")
        if rc == 1:
            check(not (dest / "atlas_report.json").exists() and not list(dest.glob("*_project*")),
                  f"Published invalid output in {dest}")
        return dest

    train = FIX / "train"
    atlas = ("--atlas", train, "--fixed-template")
    by_index = run("index", 0, *atlas, "--template", 1)
    by_file = run("filename", 0, *atlas, "--template", "subject1.vtk")
    for folder in (by_index, by_file):
        report = read(folder / "atlas_report.json")
        check(report["fixedTemplate"] and report["initialTemplateIndex"] == 1 and
              report["initialTemplateName"] == "subject1", "Wrong registration template")
    check((by_index / "ssm_modes.bin").read_bytes() == (by_file / "ssm_modes.bin").read_bytes(),
          "Member selection changed the fit")
    run("missing", 1, *atlas, "--template", out / "missing.vtk")
    run("index-range", 1, *atlas, "--template", 99)
    run("index-overflow", 1, *atlas, "--template", "9" * 30)
    run("no-selector", 1, *atlas)
    run("override", 1, *atlas, "--template", 0, "--template-landmarks", train / "subject1.pinned")
    alias = out / "alias"
    alias.mkdir()
    shutil.copyfile(train / "subject2.vtk", alias / "subject1.vtk")
    manifest = out / "cohort.txt"
    manifest.write_text(f"{train / 'subject1.vtk'}\n{alias / 'subject1.vtk'}\n")
    run("ambiguous", 1, "--atlas", manifest, "--template", "subject1.vtk")

    def project(tag, model, expected):
        return run(tag, expected, "--atlas-model", model, "--project-subject", FIX / "heldout/subject3.vtk",
                   "--landmarks-b", FIX / "heldout/subject3.pinned")

    def reject(tag, folder):
        try:
            core.load_atlas_bundle_from_disk(folder)
        except (ValueError, FileNotFoundError):
            pass
        else:
            raise AssertionError("Python accepted " + tag)
        project(tag + "-blocked", folder, 1)

    # Include a successful relocation control and a same-dimension diagnostic fit.
    model = shutil.copytree(by_index, out / "relocated")
    data = core.load_atlas_bundle_from_disk(model)
    project("heldout", model, 0)
    diag = run("diagnostic", 0, *atlas, "--template", 1, "--max-iters", 1, "--allow-incomplete")
    check(read(diag / "atlas_report.json")["diagnosticOnly"], "Expected a failed model")
    mixed = shutil.copytree(model, out / "mixed-model")
    shutil.copyfile(diag / "ssm_modes.bin", mixed / "ssm_modes.bin")
    reject("mixed-model", mixed)
    mixed = shutil.copytree(model, out / "mixed-subject")
    shutil.copyfile(mixed / "subjects/subject1_resampled.vtk", mixed / "subjects/subject0_resampled.vtk")
    reject("mixed-subject", mixed)
    missing = shutil.copytree(model, out / "no-manifest", ignore=shutil.ignore_patterns("atlas_manifest.json"))
    reject("no-manifest", missing)
    changed = shutil.copytree(model, out / "report")
    report = read(changed / "atlas_report.json")
    report["totalMs"] += 1
    save(changed / "atlas_report.json", report)
    reject("report", changed)
    disguised = shutil.copytree(missing, out / "curve-label")
    save(disguised / "atlas_report.json", {
        "geomType": "curve", "subjects": read(disguised / "atlas_report.json")["subjects"]
    })
    save(disguised / "atlas_template.json", {})
    reject("curve-label", disguised)
    reordered = shutil.copytree(model, out / "reindexed")
    mesh = data["tmpl"]
    points, faces = mesh["points"], np.asarray(mesh["faces"])
    ids = np.arange(len(points))
    sites = np.loadtxt(model / "atlas_template.pinned", dtype=int)
    free = np.setdiff1d(ids, sites)
    ids[free] = free[::-1]
    np.testing.assert_array_equal(points[ids][ids[faces]], points[faces])
    core.write_vtk_polydata_standalone(reordered / "atlas_template.vtk", points[ids], ids[faces])
    reject("reindexed", reordered)

    # Exercise numeric validation independently of the digest comparison.
    for defect in ("negative-eigenvalue", "nonfinite-mean", "invalid-count", "wrong-space"):
        folder = shutil.copytree(model, out / defect)
        report = read(folder / "atlas_report.json")
        ssm = data["ssm"]
        path = folder / "ssm_modes.bin"
        raw = bytearray(path.read_bytes())
        start = 25 + sum(4 + len(s.encode()) for s in ssm["subjectNames"])
        if defect == "negative-eigenvalue":
            offset = start + 8 * ssm["nVertices"] * (5 + 3 * ssm["nModes"])
            struct.pack_into("<d", raw, offset, -1.0)
        elif defect == "nonfinite-mean":
            struct.pack_into("<d", raw, start, float("nan"))
        elif defect == "invalid-count":
            struct.pack_into("<I", raw, 4, 0xffffffff)
        else:
            report["shapeSpace"] = not report["shapeSpace"]
            save(folder / "atlas_report.json", report)
        path.write_bytes(raw)
        save(folder / "atlas_manifest.json", core.atlas_manifest(folder, report))
        reject(defect, folder)
    print("Template selection, model integrity, and invalid numeric data checks passed", flush=True)

    for label in ("named", "pins"):
        inputs = open_cohort(out / ("open-" + label), label == "named")
        fitted = run(label, 0, "--atlas", inputs, "--template", 0, "--atlas-iters", 1)
        bundle = core.load_atlas_bundle_from_disk(fitted)
        row = bundle["ssm"]["registrationReport"]["subjects"][1]
        check(row["slicesTotal"] > row["originalVerticesA"] == 384, "Expected temporary cap on template")
        check(row["reverseSlices"] > row["originalVerticesB"] == 384, "Expected temporary cap on subject")
        check(len(row["namedFiducials"]) == (6 if label == "named" else 0), "Wrong site count")
    np.testing.assert_allclose(core.load_atlas_bundle_from_disk(out / "named")["X_all"], bundle["X_all"], atol=1e-5)
    bad = shutil.copytree(out / "named", out / "cap-site")
    report = read(bad / "atlas_report.json")
    for key in ("initializationHistory", "subjects"):
        report[key][1]["namedFiducials"][0]["vertexB"] = 384
    save(bad / "atlas_report.json", report)
    save(bad / "atlas_manifest.json", core.atlas_manifest(bad, report))
    reject("cap-site", bad)
    print("Open surface named sites, pins and artificial cap checks passed", flush=True)

    def pair(tag, expected, *flags, lobe=False):
        directory, a, b = (FIX / "lobe", "A", "B") if lobe else (train, "subject0", "subject1")
        metrics = out / tag / "metrics.json"
        run(tag, expected, directory, a + ".vtk", b + ".vtk", "--landmarks-a", directory / (a + ".pinned"),
            "--landmarks-b", directory / (b + ".pinned"), "--metrics-json", metrics, *flags)
        result = read(metrics)
        stages = result["optimizerStages"]
        check(stages and (result["qa"]["status"] == "FAIL") == (expected == 3), "Pairwise QA mismatch")
        if expected == 3:
            check(any(s["reason"] == "iteration_limit" for s in stages), stages)
            check(any("iteration_limit" in reason for reason in result["qa"]["failures"]), result["qa"])
        else:
            check(all(s["ret"] in (0, 1) for s in stages), stages)
        return result

    pair("limit", 3, "--max-iters", 1, lobe=True)
    failed = pair("coarse-limit", 3, "--coarse-to-fine", "--max-iters", 1)
    check({s["stage"] for s in failed["optimizerStages"]} == {"coarse", "fine"}, failed["optimizerStages"])
    pair("coarse", 0, "--coarse-to-fine")
    baseline = pair("dense", 0, "--dense")
    augmented = pair("supplement", 0, "--dense", "--supplement-auto-anchors")
    check(baseline["autoAnchorCount"] == 0 and 0 < augmented["autoAnchorCount"] <= 8, "Anchor choice ignored")
    print("Pairwise optimizer stages and supplementary anchor checks passed", flush=True)


if __name__ == "__main__":
    exercise(Path(sys.argv[1]).resolve(), Path(tempfile.mkdtemp(dir=Path.cwd(), prefix="surface-guards-")))
