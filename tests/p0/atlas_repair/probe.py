"""Atlas admission and publication checks. Uses only the bundled synthetic torus."""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FIX = ROOT / "tests/blender_validation/fixtures"
MESH = FIX / "train/subject0.vtk"
SITES = [("north", 0), ("east", 96), ("south", 192), ("west", 288)]
SOLVER = Path(sys.argv[2]).resolve() if len(sys.argv) == 3 else ROOT / "build/bin/implicit-minimal-matcher"


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def read(file):
    return json.loads(file.read_text())


def mark(file, sites, kind="Fiducial", unplaced=False):
    raw = MESH.read_text().split("POINTS 384 double")[1].split()
    points = []
    for k, (label, i) in enumerate(sites):
        points.append(
            {
                "id": str(k + 1),
                "label": label,
                "position": list(map(float, raw[3 * i : 3 * i + 3])),
                "positionStatus": "undefined" if unplaced and k == 1 else "defined",
            }
        )
    file.write_text(
        json.dumps(
            {"markups": [{"type": kind, "coordinateSystem": "LPS", "controlPoints": points}]}
        )
    )


def short_write():
    import resource
    import signal

    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (4096, 4096))


def probe(out):
    out.mkdir(parents=True, exist_ok=False)
    calls = {}
    binary = sha(SOLVER)

    def run(tag, expected, *args, dest=None, short=False):
        dest = dest or out / tag
        cmd = list(map(str, [SOLVER, "--headless", "--threads", 2, "--output", dest, *args]))
        log = out / (tag + ".log")
        with log.open("x") as f:
            rc = subprocess.run(
                cmd,
                check=False,
                stdout=f,
                stderr=subprocess.STDOUT,
                cwd=out,
                preexec_fn=short_write if short else None,
            ).returncode
        calls[tag] = {"exit": rc, "expected": expected, "command": cmd, "log": sha(log)}
        (out / "calls.json").write_text(
            json.dumps({"binary": binary, "calls": calls}, indent=2) + "\n"
        )
        require(rc == expected, f"{tag} got {rc}, expected {expected}. See {log}")
        require(not list(dest.glob(".ims-*.pending")), tag)
        print(tag, rc, flush=True)
        return dest

    def report(folder):
        row = read(folder / "atlas_report.json")
        require(row["registrationGate"] == 2, folder)
        return row

    train = ("--atlas", FIX / "train", "--template", 0, "--atlas-iters", 1)
    for n in (1, 2):
        capped = (*train, "--max-iters", 1, "--atlas-workers", n)
        blocked = run(f"cap-{n}", 3, *capped)
        require(not (blocked / "atlas_report.json").exists(), "failed cap published")
        diagnostic = report(run(f"diag-{n}", 0, *capped, "--allow-incomplete"))
        require(diagnostic["diagnosticOnly"], "normal cap")
        subjects = diagnostic["subjects"]
        require(
            subjects[0]["initialization"] == "identity" and not subjects[0]["optimizerStages"],
            "identity",
        )
        for q in subjects[1:]:
            require(q["qa"]["status"] == "FAIL" and len(q["optimizerStages"]) == 2, q)
            for stop in q["optimizerStages"]:
                require(
                    stop["ret"] == -1008
                    and stop["reason"] == "iteration_limit"
                    and stop["iterations"] == 1,
                    stop,
                )
    template = out / "external.vtk"
    shutil.copyfile(MESH, template)

    def pair(tag):
        folder = out / (tag + "-inputs")
        folder.mkdir()
        for s in "AB":
            shutil.copyfile(MESH, folder / (s + ".vtk"))
        return folder

    def args(inputs):
        return (
            "--atlas",
            inputs,
            "--template",
            template,
            "--init-mode",
            "closest",
            "--atlas-iters",
            1,
        )

    inputs = pair("points")
    mark(inputs / "A.mrk.json", SITES)
    b = inputs / "B.mrk.json"
    # Same subjects, geometry and labels, four file orders, two independent
    # processes for each. Compare only deterministic outputs, excluding timings.
    orders = (SITES, SITES[2:] + SITES[:2], SITES[1:] + SITES[:1], SITES[::-1])
    repeat = {}
    for i, order in enumerate(orders * 2):
        mark(b, order)
        tag = ("ordered", "permuted")[i] if i < 2 else f"permutation-{i}"
        fitted = run(tag, 0, *args(inputs))
        repeat[tag] = {
            "labels": [label for label, _ in order],
            "files": {name: sha(fitted / name) for name in
                      ("subjects/A_resampled.vtk", "subjects/B_resampled.vtk", "ssm_modes.bin")},
        }
        (out / "repeat.json").write_text(json.dumps(repeat, indent=2) + "\n")
        require(repeat[tag]["files"] == repeat["ordered"]["files"], f"permutation changed outputs in {tag}")
    model = out / "permuted"
    mark(b, orders[1])
    atlas = report(model)
    require(not atlas["diagnosticOnly"] and atlas["seedRegistration"]["optimizerStages"], "seed QA")
    require(atlas["templateLandmarkLabels"] == [a for a, _ in SITES], "report labels")
    exported = read(model / "atlas_template.mrk.json")["markups"][0]["controlPoints"]
    require([p["label"] for p in exported] == atlas["templateLandmarkLabels"], "template labels")
    subject = inputs / "B.vtk"

    def project(folder, site):
        return (
            "--atlas-model",
            folder,
            "--project-subject",
            subject,
            "--init-mode",
            "closest",
            "--landmarks-b",
            site,
        )

    projected = run("project", 0, *project(model, b))
    previous = projected / "B_projection.json"
    first = read(previous)
    require(
        first["registrationGate"] == 2 and not first["diagnosticOnly"] and first["optimizerStages"],
        "projection QA",
    )
    second = run("project-permute", 0, *project(model, inputs / "A.mrk.json"))
    require(
        sha(projected / "B_projected.vtk") == sha(second / "B_projected.vtk"), "changed projection"
    )
    csv_site = out / "reordered.fcsv"
    rows = ["# Markups fiducial file version = 4.10", "# CoordinateSystem = LPS"]
    for i, point in enumerate(read(b)["markups"][0]["controlPoints"]):
        rows.append(
            ",".join(map(str, [i, *point["position"], 0, 0, 0, 1, 1, 1, 0, point["label"], "", ""]))
        )
    csv_site.write_text("\n".join(rows) + "\n")
    by_csv = run("project-fcsv", 0, *project(model, csv_site))
    require(
        sha(projected / "B_projected.vtk") == sha(by_csv / "B_projected.vtk"),
        "changed FCSV pairing",
    )
    additional = read(b)
    additional["markups"] *= 2
    extra_site = out / "extra.mrk.json"
    extra_site.write_text(json.dumps(additional))
    run("multiple-markups", 1, *project(model, extra_site))
    swapped = out / "changed-order"
    swapped.mkdir()
    (swapped / "other.log").write_text("existing log\n")
    run("allow-log", 0, *project(model, b), dest=swapped)
    require((swapped / "other.log").read_text() == "existing log\n", "unrelated output overwritten")
    # Repeated or read-only targets cannot be paired with a new map.
    previous_hash = sha(previous)
    run("repeat-projection", 1, *project(model, b), dest=projected)
    require(sha(previous) == previous_hash, "replaced projection")
    stale = out / "stale"
    stale.mkdir()
    old = stale / previous.name
    shutil.copyfile(previous, old)
    old.chmod(0o444)
    run("readonly", 1, *project(model, b), dest=stale)
    require(
        sha(old) == previous_hash and not (stale / "B_projected.vtk").exists(), "mixed projection"
    )
    if sys.platform != "win32":
        small = run("short-write", 1, *project(model, b), short=True)
        require(
            "write error" in (out / "short-write.log").read_text() and not list(small.iterdir()),
            "partial output",
        )
    # The same iteration budget must reject projection and seed transfer.
    run("cap-projection", 3, *project(model, b), "--max-iters", 1)
    diag = run(
        "cap-projection-retain", 0, *project(model, b), "--max-iters", 1, "--allow-incomplete"
    )
    record = read(diag / "B_projection.json")
    require(
        record["diagnosticOnly"]
        and record["qa"]["status"] == "FAIL"
        and record["optimizerStages"][-1]["ret"] == -1008,
        "projection cap",
    )
    run("cap-seed", 3, *args(inputs), "--max-iters", 1, "--allow-incomplete")
    stale_model = out / "changed-guides"
    shutil.copytree(model, stale_model)
    mark(stale_model / "atlas_template.mrk.json", SITES[1:] + SITES[:1])
    run("reject-changed-guides", 1, *project(stale_model, b))
    unguided = pair("without")
    old_bundle = sha(model / "atlas_report.json")
    run("reject-rebuild", 1, *args(unguided), dest=model)
    require(sha(model / "atlas_report.json") == old_bundle, "replaced atlas")
    clean = run("unmarked", 0, *args(unguided))
    require(report(clean)["nTemplateLandmarks"] == 0, "unexpected guides")
    shutil.copyfile(model / "atlas_template.mrk.json", clean / "atlas_template.mrk.json")
    run("reject-stray", 1, *project(clean, b))
    for label, sites in [
        ("missing", SITES[:1] + SITES[2:]),
        ("duplicate", SITES[:3] + [("NORTH", 288)]),
        ("mismatch", SITES[:3] + [("extra", 288)]),
        ("unplaced", SITES),
    ]:
        mark(b, sites, unplaced=label == "unplaced")
        run("bad-seed-" + label, 1, *args(inputs))
        run("bad-project-" + label, 1, *project(model, b))
    curves = pair("curves")
    for letter in "AB":
        (curves / (letter + ".pinned")).write_text("0 1 2\n96\n")
    pins = run("pins", 0, *args(curves), "--allow-incomplete")
    group = report(pins)["templateLandmarkGroups"]
    require([len(g) for g in group] == [3, 1], "flattened curve")
    require(
        [
            [int(s) for s in line.split()]
            for line in (pins / "atlas_template.pinned").read_text().splitlines()
        ]
        == group,
        "pin round trip",
    )
    (curves / "B.pinned").write_text("0\n96\n")
    run("mixed-point-curve", 1, *args(curves))
    paths = pair("paths")
    ordered = [("p0", 0), ("p1", 1), ("p2", 2)]
    for letter in "AB":
        mark(paths / (letter + ".mrk.json"), ordered, kind="Curve")
    track = run("curve", 0, *args(paths), "--allow-incomplete")
    curve = read(track / "atlas_template.mrk.json")["markups"][0]
    require(
        curve["type"] == "Curve" and len(report(track)["templateLandmarkGroups"]) == 1, "curve type"
    )
    run("curve-project", 0, *project(track, paths / "A.mrk.json"), "--allow-incomplete")
    mark(paths / "B.mrk.json", ordered, kind="ClosedCurve")
    run("curve-closure", 1, *args(paths))
    require(sha(SOLVER) == binary, "solver changed during probes")
    print("passed", len(calls))


if __name__ == "__main__":
    probe(Path(sys.argv[1]).resolve())
