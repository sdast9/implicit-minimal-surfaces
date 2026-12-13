"""Measure zero-motion displacement. Test report integrity, without an accuracy cutoff."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e2e"))
from test_scientific_extensions import _make_icosphere


def sample(angle):
    # Independent sampling on one analytic, asymmetric surface. Rotate the
    # sampling directions first, keeping the underlying shape in the same pose.
    v, f = _make_icosphere(1.0, 2)
    c, s = np.cos(angle), np.sin(angle)
    q = v @ [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    q = q @ [[1, 0, 0], [0, c, -s], [0, s, c]]
    return q * [16, 10, 8] * (1 + 0.22 * q[:, :1] ** 3), f


def evaluate(binary, out, angle):
    out.mkdir()
    inputs = {}
    for side, a in [("A", 0.0), ("B", angle)]:
        v, f = sample(a)
        inputs[side] = v
        with (out / (side + ".obj")).open("w") as stream:
            np.savetxt(stream, v, fmt="v %.16g %.16g %.16g")
            np.savetxt(stream, f + 1, fmt="f %d %d %d")
    with (out / "fit.log").open("w") as log:
        fit = subprocess.run([binary, out, "A.obj", "B.obj", "--output", out,
                              "--headless", "--threads", "1", "--init-mode", "closest",
                              "--metrics-json", out / "metrics.json"],
                             cwd=out, stdout=log, stderr=subprocess.STDOUT)
    if fit.returncode not in (0, 3):
        raise RuntimeError(f"Unexpected failure in {out}")
    qa = json.loads((out / "metrics.json").read_text())["qa"]["status"]
    if qa not in ("PASS", "WARN", "FAIL") or (qa == "FAIL") != (fit.returncode == 3):
        raise AssertionError(f"QA and exit code disagree in {out}")
    result = {"exit": fit.returncode, "qa": qa}
    for side, points in inputs.items():
        mesh = out / (side + "_mapped.obj")
        vertices = np.array([line.split()[1:4] for line in mesh.read_text().splitlines()
                             if line.startswith("v ")], dtype=float)
        if vertices.shape != points.shape or not np.isfinite(vertices).all():
            raise ValueError(f"Invalid coordinates in {mesh}")
        error = np.linalg.norm(vertices - points, axis=1)
        result[side] = {"mean": float(error.mean()), "max": float(error.max()),
                        "p95": float(np.percentile(error, 95))}
    return result


if __name__ == "__main__":
    root = Path(tempfile.mkdtemp(prefix="transfer-", dir=Path.cwd()))
    print("Transfer evidence", root, flush=True)
    results = {name: evaluate(str(Path(sys.argv[1]).resolve()), root / name, angle)
               for name, angle in (("identical", 0.0), ("resampled", 0.37))}
    record = json.dumps(results, allow_nan=False, indent=2)
    (root / "displacement.json").write_text(record + "\n")
    print(record)
    if any(case["qa"] == "FAIL" for case in results.values()):
        raise AssertionError("Registration failed QA. See the retained displacement report.")
