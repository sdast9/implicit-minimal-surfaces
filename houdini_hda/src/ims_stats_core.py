"""Pure-Python + NumPy Statistical Shape Analysis Core for ImplicitMinimalSurfaces.

Zero Houdini (hou) dependencies — runs identically inside the Houdini SOP HDA
(bundled ahead of ims_group_stats.py), from the standalone CLI (scripts/ims_stats_cli.py),
Jupyter notebooks, or 3D Slicer Python.

Provides:
1. Standalone VTK/SSM disk loaders (load_atlas_bundle_from_disk)
2. Exact Full-3V RRPP Procrustes ANOVA & MANCOVA (1-Way, 2-Way, Continuous Covariates,
   Allometry log(CentroidSize), and Longitudinal Time + Group*Time with split-plot)
3. Multivariate PC tests (Hotelling's T^2 / Pillai's Trace), Mode-by-Mode FDR tests,
   Subject-aware LOSO/LOO-CV Regularized LDA, and Vertex-wise 3D Hotelling's T^2
4. Standard 3-Metric SSM Validation Triad (Compactness, LOO/LOSO Generalization mm,
   Monte Carlo Specificity mm)
5. Local Surface Scalars (Cotangent Mean/Gaussian Curvature & Ray-Cast Wall Thickness)
   + Scalar-Field Group Stats
6. Out-of-Sample Group Classifier artifact (group_classifier.json) & Clinical Percentile Scoring
"""

import csv
import glob
import hashlib
import json
import math
import os
import re
import struct
import sys
import tempfile
import numpy as np


# ---------------------------------------------------------------------------
# Pure-Python/NumPy Math Helpers (F-distribution SF & Benjamini-Hochberg FDR)
# ---------------------------------------------------------------------------

def _betacf(a, b, x):
    """Lentz's continued fraction for regularized incomplete beta function I_x(a, b)."""
    max_it = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_it + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc_scalar(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _f_sf_array(f_vals, df1, df2):
    """Exact upper-tail survival function P(F_{df1, df2} >= f_vals) for 1D array."""
    f = np.asarray(f_vals, dtype=np.float64)
    if df1 <= 0 or df2 <= 0:
        return np.ones_like(f)
    try:
        from scipy.stats import f as scipy_f
        out = scipy_f.sf(np.maximum(f, 0.0), df1, df2)
        return np.clip(np.asarray(out, dtype=np.float64), 0.0, 1.0)
    except Exception:
        pass
    out = np.ones_like(f)
    a = 0.5 * float(df2)
    b = 0.5 * float(df1)
    for i, fv in enumerate(f):
        if fv <= 0.0 or not math.isfinite(fv):
            out[i] = 1.0
        else:
            x = float(df2) / (float(df2) + float(df1) * float(fv))
            out[i] = min(1.0, max(0.0, _betainc_scalar(a, b, x)))
    return out


def _bh_fdr(pvals):
    """Benjamini-Hochberg FDR adjusted p-values (monotonic step-up)."""
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.zeros((0,), dtype=np.float64)
    order = np.argsort(p)
    p_sorted = p[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    adj_sorted = p_sorted * (float(m) / ranks)
    adj_sorted = np.minimum.accumulate(adj_sorted[::-1])[::-1]
    adj_sorted = np.clip(adj_sorted, 0.0, 1.0)
    out = np.empty_like(adj_sorted)
    out[order] = adj_sorted
    return out


def _faces_as_tri_array_core(faces):
    """Ensure faces are an (F, 3) int32 ndarray (fan-triangulating polygons if needed)."""
    if isinstance(faces, np.ndarray) and faces.ndim == 2 and faces.shape[1] == 3:
        return faces.astype(np.int32, copy=False)
    tris = []
    if faces is not None:
        for f in faces:
            if len(f) == 3:
                tris.append((int(f[0]), int(f[1]), int(f[2])))
            elif len(f) > 3:
                p0 = int(f[0])
                for k in range(1, len(f) - 1):
                    tris.append((p0, int(f[k]), int(f[k + 1])))
    return np.asarray(tris, dtype=np.int32) if tris else np.zeros((0, 3), dtype=np.int32)


# ---------------------------------------------------------------------------
# Standalone VTK & SSM Disk I/O (zero hou dependencies)
# ---------------------------------------------------------------------------

_CORE_VTK_DTYPE_MAP = {
    "float": (">f4", 4),
    "double": (">f8", 8),
    "int": (">i4", 4),
    "unsigned_int": (">u4", 4),
    "short": (">i2", 2),
    "unsigned_short": (">u2", 2),
    "char": ("i1", 1),
    "unsigned_char": ("u1", 1),
    "vtktypeint64": (">i8", 8),
    "long": (">i8", 8),
}


def read_vtk_polydata_standalone(path):
    """Read legacy VTK 4.2 PolyData (.vtk, ASCII or BINARY) without Houdini."""
    with open(path, "rb") as f:
        data = f.read()
    n = len(data)
    pos = 0

    def read_line():
        nonlocal pos
        if pos >= n:
            return None
        nl = data.find(b"\n", pos)
        if nl == -1:
            line = data[pos:]
            pos = n
        else:
            line = data[pos:nl]
            pos = nl + 1
        return line.decode("ascii", errors="replace").strip()

    header = read_line()
    if not header or not header.startswith("# vtk"):
        raise ValueError(f"Not a legacy VTK file: {path}")
    _title = read_line()
    fmt = (read_line() or "").upper()
    is_binary = (fmt == "BINARY")

    points = np.zeros((0, 3), dtype=np.float64)
    faces = np.zeros((0, 3), dtype=np.int32)
    scalars = {}
    vectors = {}
    n_point_data = 0
    in_point_data = False

    def read_ascii_floats(count):
        vals = []
        while len(vals) < count and pos < n:
            line = read_line()
            if line is None:
                break
            if not line:
                continue
            for p in line.split():
                vals.append(float(p))
        return np.array(vals[:count], dtype=np.float64)

    def read_ascii_ints(count):
        vals = []
        while len(vals) < count and pos < n:
            line = read_line()
            if line is None:
                break
            if not line:
                continue
            for p in line.split():
                vals.append(int(p))
        return np.array(vals[:count], dtype=np.int32)

    def read_binary_array(dtype_name, count):
        nonlocal pos
        dt_str, itemsize = _CORE_VTK_DTYPE_MAP.get(dtype_name.lower(), (">f4", 4))
        arr = np.frombuffer(data, dtype=np.dtype(dt_str), count=count, offset=pos)
        pos += count * itemsize
        while pos < n and data[pos:pos + 1] in (b"\r", b"\n"):
            pos += 1
        return arr

    while pos < n:
        line = read_line()
        if line is None:
            break
        if not line:
            continue
        tokens = line.split()
        kw = tokens[0].upper()

        if kw == "POINTS":
            n_pts = int(tokens[1])
            dtype_name = tokens[2] if len(tokens) > 2 else "float"
            if is_binary:
                points = read_binary_array(dtype_name, n_pts * 3).astype(np.float64).reshape(n_pts, 3)
            else:
                points = read_ascii_floats(n_pts * 3).reshape(n_pts, 3)
        elif kw == "POLYGONS":
            n_polys = int(tokens[1])
            total_ints = int(tokens[2])
            raw = read_binary_array("int", total_ints).astype(np.int32) if is_binary else read_ascii_ints(total_ints)
            if n_polys > 0 and total_ints == 4 * n_polys and np.all(raw[0::4] == 3):
                faces = raw.reshape(n_polys, 4)[:, 1:4].copy()
            else:
                idx = 0
                f_list = []
                for _ in range(n_polys):
                    if idx >= len(raw):
                        break
                    cnt = int(raw[idx])
                    idx += 1
                    f_list.append(raw[idx:idx + cnt].copy())
                    idx += cnt
                faces = _faces_as_tri_array_core(f_list)
        elif kw == "POINT_DATA":
            n_point_data = int(tokens[1])
            in_point_data = True
        elif kw == "CELL_DATA":
            in_point_data = False
        elif kw == "SCALARS" and in_point_data:
            name = tokens[1]
            dtype_name = tokens[2] if len(tokens) > 2 else "float"
            num_comp = int(tokens[3]) if len(tokens) > 3 else 1
            save_pos = pos
            next_line = read_line()
            if next_line is None or not next_line.upper().startswith("LOOKUP_TABLE"):
                pos = save_pos
            count = n_point_data * num_comp
            arr = read_binary_array(dtype_name, count).astype(np.float64) if is_binary else read_ascii_floats(count)
            if num_comp > 1:
                arr = arr.reshape(n_point_data, num_comp)
            scalars[name] = arr
        elif kw == "VECTORS" and in_point_data:
            name = tokens[1]
            dtype_name = tokens[2] if len(tokens) > 2 else "float"
            count = n_point_data * 3
            arr = read_binary_array(dtype_name, count).astype(np.float64) if is_binary else read_ascii_floats(count)
            vectors[name] = arr.reshape(n_point_data, 3)

    return {"points": points, "faces": faces, "scalars": scalars, "vectors": vectors}


def write_vtk_polydata_standalone(path, points, faces, scalars=None, vectors=None,
                                  title="ImplicitMinimalSurfaces"):
    """Write a Legacy VTK 4.2 BINARY PolyData file without Houdini."""
    pts = np.asarray(points, dtype=">f4")
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("write_vtk_polydata_standalone: points must be (N, 3)")
    n_pts = len(pts)
    F = _faces_as_tri_array_core(faces)
    n_polys = len(F)
    poly_arr = np.empty((n_polys, 4), dtype=">i4")
    poly_arr[:, 0] = 3
    poly_arr[:, 1:] = F.astype(">i4")

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"# vtk DataFile Version 4.2\n")
        f.write((title[:240] + "\n").encode("ascii", errors="replace"))
        f.write(b"BINARY\n")
        f.write(b"DATASET POLYDATA\n")
        f.write(f"POINTS {n_pts} float\n".encode("ascii"))
        f.write(pts.tobytes())
        f.write(b"\n")
        f.write(f"POLYGONS {n_polys} {n_polys * 4}\n".encode("ascii"))
        f.write(poly_arr.tobytes())
        f.write(b"\n")
        if scalars or vectors:
            f.write(f"POINT_DATA {n_pts}\n".encode("ascii"))
            if scalars:
                for name, arr in scalars.items():
                    a = np.asarray(arr, dtype=">f4")
                    if a.ndim == 1 and len(a) == n_pts:
                        f.write(f"SCALARS {name} float 1\n".encode("ascii"))
                        f.write(b"LOOKUP_TABLE default\n")
                        f.write(a.tobytes())
                        f.write(b"\n")
            if vectors:
                for name, arr in vectors.items():
                    a = np.asarray(arr, dtype=">f4")
                    if a.ndim == 2 and a.shape == (n_pts, 3):
                        f.write(f"VECTORS {name} float\n".encode("ascii"))
                        f.write(a.tobytes())
                        f.write(b"\n")


def _require_registration_qa(record, context):
    qa = record.get("qa") if isinstance(record, dict) else None
    if (not isinstance(qa, dict) or qa.get("status") not in ("PASS", "WARN")
            or qa.get("failures") != []):
        raise ValueError(f"{context}: missing or failed registration QA")


_REGISTRATION_FIELDS = (
    "initialization", "slicesTotal", "slicesUnique", "missing", "totalFaces", "invertedFaces",
    "reverseSlices", "reverseUnique", "reverseMissing", "reverseFaces", "reverseInversions",
    "cappedMissingA", "cappedMissingB", "optimizerStages", "phiExact", "qa",
)


def _checked_registration(record, context, allow_identity=False, require_phi=False):
    _require_registration_qa(record, context)
    if type(record.get("phiExact")) is not bool or (require_phi and not record["phiExact"]):
        raise ValueError(f"{context}: missing or inexact homology evidence")
    warnings = record["qa"].get("warnings")
    if not isinstance(warnings, list) or record["qa"]["status"] != ("WARN" if warnings else "PASS"):
        raise ValueError(f"{context}: inconsistent warnings")
    init = record.get("initialization")
    stages = record.get("optimizerStages")
    identity = init == "identity"
    if (not isinstance(init, str) or not init or (identity and not allow_identity)
            or not isinstance(stages, list) or bool(stages) == identity):
        raise ValueError(f"{context}: missing or unexpected optimizer stages")
    for stage in stages:
        if not isinstance(stage, dict):
            raise ValueError(f"{context}: malformed optimizer stage")
        code = stage.get("ret")
        weight = stage.get("epsilon")
        steps = stage.get("iterations")
        if (stage.get("stage") not in ("dense", "fine", "coarse")
                or type(code) is not int or code not in (0, 1)
                or stage.get("reason") != ("converged", "relative_decrease")[code]
                or type(weight) not in (int, float) or not math.isfinite(weight) or weight <= 0
                or type(steps) is not int or steps < 0):
            raise ValueError(f"{context}: incomplete or failed optimizer stage")
    for keys in (("slicesTotal", "slicesUnique", "missing", "totalFaces", "invertedFaces", "cappedMissingA"),
                 ("reverseSlices", "reverseUnique", "reverseMissing", "reverseFaces", "reverseInversions", "cappedMissingB")):
        counts = [record.get(k) for k in keys]
        if any(type(v) is not int or v < 0 for v in counts):
            raise ValueError(f"{context}: missing or invalid registration counts")
        total, unique, missing, faces, inverted, capped = counts
        if (not total or not faces or missing or capped or unique > total
                or unique / total < 0.99 or inverted / faces > 0.01
                or ((inverted or unique != total) and not warnings)):
            raise ValueError(f"{context}: registration counts contradict eligibility")


def _require_gate(report):
    if (type(report.get("registrationGate")) is not int or report["registrationGate"] != 2
            or report.get("diagnosticOnly") is not False):
        raise ValueError("Expected non-diagnostic version 2 registration evidence. Rebuild the atlas.")


class _ModelReader:
    """Digest exactly the SSM1 bytes used in the fit, without reopening the path."""

    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()

    def read(self, count):
        block = self.stream.read(count)
        if len(block) != count:
            raise ValueError("Truncated ssm_modes.bin")
        self.digest.update(block)
        return block

    def finish(self, shape_flag, modes):
        if self.stream.read(1) or shape_flag not in (0, 1):
            raise ValueError("Unexpected trailing bytes or invalid shape-space flag in ssm_modes.bin")
        return {
            "schema": "ims-ssm1-sha256-v1",
            "sha256": self.digest.hexdigest(),
            "coordinates": "gpa-shape-xyz" if shape_flag else "gpa-form-xyz",
            "scores": "pcScoresMM-raw",
            "nModes": modes,
        }


def _score_identity(identity, context):
    digest = identity.get("sha256") if isinstance(identity, dict) else None
    if (not isinstance(digest, str) or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
            or identity.get("schema") != "ims-ssm1-sha256-v1"
            or identity.get("coordinates") not in ("gpa-shape-xyz", "gpa-form-xyz")
            or identity.get("scores") != "pcScoresMM-raw"
            or type(identity.get("nModes")) is not int or identity["nModes"] < 1):
        raise ValueError(f"{context}: missing or invalid fitted model identity or score convention. "
                         "Regenerate the classifier and projections from the same atlas.")
    return dict(identity)


def _fiducial_keys(labels, context):
    """Match the C++ trim and ASCII case normalization without folding Unicode names."""
    table = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
    keys = [s.strip(" \t\n\r\v\f").translate(table) for s in labels if isinstance(s, str)]
    if len(keys) != len(labels) or "" in keys or len(set(keys)) != len(keys):
        raise ValueError(f"{context}: missing or duplicate named fiducial labels")


def _checked_sites(row, context, *, required=False):
    """Check the two *snapped* sets separately, including the subject side."""
    if required and "namedFiducials" not in row:
        raise ValueError(f"{context}: no named fiducial snap evidence. Rebuild the named atlas.")
    sites = row.get("namedFiducials", [])
    if not isinstance(sites, list) or not all(isinstance(s, dict) for s in sites):
        raise ValueError(f"{context}: invalid namedFiducials list")
    if not sites:
        return sites
    _fiducial_keys([s.get("label") for s in sites], context)
    for side, slices in (("A", row["slicesTotal"]), ("B", row["reverseSlices"])):
        total = row.get("originalVertices" + side)
        if type(total) is not int or not 0 < total <= slices:
            raise ValueError(f"{context}: invalid original vertex count on side {side}. Rebuild the named atlas.")
        seen = {}
        for s in sites:
            v = s.get("vertex" + side)
            distance = s.get("snapDistance" + side)
            if (type(v) is not int or not 0 <= v < total or type(distance) not in (int, float)
                    or not 0 <= distance <= sys.float_info.max):
                raise ValueError(f"{context}: invalid named fiducial vertex or distance on side {side}")
            if v in seen:
                raise ValueError(f"{context}: named fiducials {seen[v]!r} and {s['label']!r} "
                                 f"share vertex {v} on side {side}")
            seen[v] = s["label"]
    return sites


def _check_atlas_fiducials(report):
    """Require auditable snaps in named atlases. Keep pins and curves ordered."""
    labels = report.get("templateLandmarkLabels", [])
    groups = report.get("templateLandmarkGroups", [])
    if (not isinstance(labels, list) or not isinstance(groups, list)
            or (groups and "templateLandmarkLabels" not in report)):
        raise ValueError("Missing or malformed template landmark labels")
    if labels:
        _fiducial_keys(labels, "template")
        if (report.get("templateCurveType") != "" or type(report.get("nTemplateLandmarks")) is not int
                or report["nTemplateLandmarks"] != len(labels)
                or len(groups) != len(labels)
                or not all(isinstance(g, list) and len(g) == 1 and type(g[0]) is int
                           and 0 <= g[0] < report["templateVertices"] for g in groups)
                or len({g[0] for g in groups}) != len(labels)):
            raise ValueError("Named template fiducials need distinct single vertices. Rebuild the atlas.")
    if "seedRegistration" in report and _checked_sites(
            report["seedRegistration"], "template seed", required=bool(labels)):
        raise ValueError("Unexpected named fiducials on unguided template seed transfer")

    previous = {}
    for row in report["initializationHistory"] + report["subjects"]:
        name = row["name"]
        # An absent sidecar produces an explicit empty list. Earlier named
        # reports that never recorded the subject's snaps must be rebuilt.
        sites = _checked_sites(row, name, required=bool(labels))
        if row["initialization"] == "identity":
            if sites:
                raise ValueError("Unexpected named fiducials on identity")
            continue
        if sites and (row["originalVerticesA"] != report["templateVertices"]
                      or [s["label"] for s in sites] != labels
                      or [[s["vertexA"]] for s in sites] != groups):
            raise ValueError(f"{name}: named fiducials disagree with template sites")
        if previous.setdefault(name, sites) != sites:
            raise ValueError(f"{name}: named fiducials changed between registration records")


def checked_projection_scores(data):
    _require_gate(data)
    _checked_registration(data, "projection")
    _checked_sites(data, "projection")
    identity = _score_identity(data.get("modelIdentity"), "Projection")
    scores = data.get("pcScoresMM")
    if (not isinstance(scores, list) or len(scores) != identity["nModes"] or
            any(type(x) not in (int, float) or not math.isfinite(x) for x in scores)):
        raise ValueError("Expected finite raw pcScoresMM in the projection report")
    return scores


def checked_atlas_report(atlas_dir, names, n_vertices):
    """Validate eligibility and subject identity before using a saved model."""
    with open(os.path.join(atlas_dir, "atlas_report.json"), encoding="utf-8") as f:
        report = json.load(f)
    if not isinstance(report, dict):
        raise ValueError("Expected an atlas report")
    subjects = report.get("subjects")
    if (not names or not all(names) or not isinstance(subjects, list) or len(set(names)) != len(names)
            or not all(isinstance(row, dict) for row in subjects)
            or [row.get("name") for row in subjects] != names):
        raise ValueError("Atlas QA and binary subject IDs or order disagree")
    for row in subjects:
        _require_registration_qa(row, row["name"])
    if report.get("diagnosticOnly", False) or report.get("qa", {}).get("status") == "FAIL":
        raise ValueError("Diagnostic or failed atlas cannot enter analysis")
    # Never downgrade a surface report to a different workflow.
    if "registrationGate" not in report and "initializationHistory" not in report:
        if report.get("geomType") == "curve":
            if (os.path.isfile(os.path.join(atlas_dir, "atlas_template.vtk"))
                    or not os.path.isfile(os.path.join(atlas_dir, "atlas_template.json"))):
                raise ValueError("Expected a curve template. Surface models require registration QA.")
            return report
        if (report.get("multiPart") is True and report.get("partsChecked") is True
                and report.get("jointGate") == 2):
            return report
    _require_gate(report)
    count = report.get("completedOuterIterations")
    history = report.get("initializationHistory")
    template = report.get("initialTemplateIndex")
    genus = report.get("genus")
    if (type(genus) is not int or genus < 0
            or type(report.get("nSubjects")) is not int or report["nSubjects"] != len(names)
            or type(report.get("templateVertices")) is not int or report["templateVertices"] != n_vertices
            or type(template) is not int or not -1 <= template < len(names)
            or type(count) is not int or count < 1 or not isinstance(history, list)
            or len(history) != count * len(names)):
        raise ValueError("Incomplete atlas registration QA. Rebuild with per-iteration checks.")
    if "seedRegistration" in report:
        seed = report["seedRegistration"]
        if (not isinstance(seed, dict) or seed.get("name") not in names
                or type(seed.get("outerIter")) is not int or seed["outerIter"] != 1):
            raise ValueError("Inconsistent template seed identity")
        _checked_registration(seed, "template seed", require_phi=genus > 0)
    for i, row in enumerate(history):
        it, idx = divmod(i, len(names))
        if (not isinstance(row, dict) or row.get("name") != names[idx]
                or type(row.get("outerIter")) is not int or row["outerIter"] != it + 1):
            raise ValueError("Atlas QA iteration or subject mismatch")
        _checked_registration(row, f"{names[idx]} iteration {it + 1}", it == 0 and idx == template, genus > 0)
    for i, (row, last) in enumerate(zip(subjects, history[-len(names):])):
        _checked_registration(row, names[i], count == 1 and i == template, genus > 0)
        if (type(row.get("outerIter")) is not int or row["outerIter"] != count
                or any(row[k] != last[k] for k in _REGISTRATION_FIELDS)):
            raise ValueError("Final subject QA disagrees with registration history")
    _check_atlas_fiducials(report)
    return report


def checked_subject_entries(atlas_dir, ssm):
    entries = []
    report = ssm["registrationReport"]
    for row in report["subjects"]:
        name = row["name"]
        # Match atlas_report.cpp::sanitizeFilenameStem.
        # Python str.isalnum()/isspace() would also accept Unicode characters.
        stem = re.sub(rb"\s", b"_", name.encode("utf-8"))
        safe = re.sub(rb"[^A-Za-z0-9_.-]", b"", stem).decode("ascii") or "subject"
        if report.get("multiPart") or report.get("geomType") == "curve":
            safe = name
            if "/" in safe or "\\" in safe or os.path.splitdrive(safe)[0]:
                raise ValueError("Expected a subject name without a directory")
        path = os.path.join(atlas_dir, "subjects", safe + "_resampled.vtk")
        entries.append({"name": name, "path": path, "report": row})
    if len({os.path.realpath(e["path"]) for e in entries}) != len(entries):
        raise ValueError("Atlas subject filenames collide")
    return entries


_ATLAS_SIDECARS = ("ssm_model.json", "atlas_template.pinned", "atlas_template.mrk.json", "atlas_template.fcsv")


def _atlas_file_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atlas_manifest(atlas_dir, report, model_digest=None):
    """Compute the same relative file set as the solver. Never follow paths from the manifest."""
    files = ["atlas_report.json", "atlas_template.vtk"]
    files.extend(f for f in _ATLAS_SIDECARS if os.path.exists(os.path.join(atlas_dir, f)))
    entries = checked_subject_entries(atlas_dir, {"registrationReport": report})
    files.extend("subjects/" + os.path.basename(e["path"]) for e in entries)
    digests = {f: _atlas_file_digest(os.path.join(atlas_dir, f)) for f in files}
    digests["ssm_modes.bin"] = model_digest or _atlas_file_digest(os.path.join(atlas_dir, "ssm_modes.bin"))
    return {"schema": "ims-atlas-manifest-v1", "sha256": digests}


def _verify_atlas_manifest(atlas_dir, report, identity, shape_space):
    if report.get("shapeSpace") is not shape_space:
        raise ValueError("Atlas report and fitted model coordinate spaces disagree")
    filename = os.path.join(atlas_dir, "atlas_manifest.json")
    if not os.path.isfile(filename):
        raise ValueError("Missing atlas_manifest.json. Rebuild the atlas before analysis.")
    with open(filename, encoding="utf-8") as stream:
        manifest = json.load(stream)
    expected = atlas_manifest(atlas_dir, report, identity["sha256"])
    if manifest != expected:
        raise ValueError("Atlas files differ from the fitted run. Restore the complete run or rebuild the atlas.")
    return tuple(expected["sha256"])


def load_ssm_model_standalone(atlas_dir):
    """Load ssm_modes.bin (SSM1 format) + optional ssm_model.json from atlas_dir."""
    bin_path = os.path.join(atlas_dir, "ssm_modes.bin")
    if not os.path.isfile(bin_path):
        raise FileNotFoundError(f"ssm_modes.bin not found in {atlas_dir}")

    with open(bin_path, "rb") as stream:
        f = _ModelReader(stream)
        magic = f.read(4)
        if magic != b"SSM1":
            raise ValueError(f"Invalid ssm_modes.bin magic header: {magic!r}")
        nV, nSub, nM = struct.unpack("<III", f.read(12))
        ss_flag = struct.unpack("<B", f.read(1))[0]
        ref_scale = struct.unpack("<d", f.read(8))[0]

        payload = 8 * (5 * nV + (3 * nV + nSub + 3) * nM)
        name_bytes = os.fstat(stream.fileno()).st_size - 25 - 4 * nSub - payload
        if (not nV or not nSub or nM >= nSub or nM > 3 * nV or name_bytes < nSub
                or not math.isfinite(ref_scale) or ref_scale <= 0):
            raise ValueError("Invalid SSM dimensions or reference scale")
        subject_names = []
        for _ in range(nSub):
            slen = struct.unpack("<I", f.read(4))[0]
            if not 0 < slen <= name_bytes:
                raise ValueError("Invalid SSM subject name length")
            name_bytes -= slen
            subject_names.append(f.read(slen).decode("utf-8"))
        if name_bytes:
            raise ValueError("Inconsistent SSM payload size")

        mean_shape = np.frombuffer(f.read(3 * nV * 8), dtype="<f8").reshape(nV, 3).copy()
        pw_var = np.frombuffer(f.read(nV * 8), dtype="<f8").copy()
        pw_rms = np.frombuffer(f.read(nV * 8), dtype="<f8").copy()

        if nM > 0:
            modes = np.frombuffer(f.read(3 * nV * nM * 8), dtype="<f8").reshape(nM, nV, 3).copy()
            eigenvalues = np.frombuffer(f.read(nM * 8), dtype="<f8").copy()
            explained = np.frombuffer(f.read(nM * 8), dtype="<f8").copy()
            cumulative = np.frombuffer(f.read(nM * 8), dtype="<f8").copy()
            pc_scores = np.frombuffer(f.read(nSub * nM * 8), dtype="<f8").reshape(nM, nSub).T.copy()
        else:
            modes = np.zeros((0, nV, 3), dtype=np.float64)
            eigenvalues = np.zeros((0,), dtype=np.float64)
            explained = np.zeros((0,), dtype=np.float64)
            cumulative = np.zeros((0,), dtype=np.float64)
            pc_scores = np.zeros((nSub, 0), dtype=np.float64)
        identity = f.finish(ss_flag, nM)

    if (not all(np.isfinite(arr).all() for arr in (mean_shape, pw_var, pw_rms, modes, eigenvalues,
                                                   explained, cumulative, pc_scores))
            or np.any(pw_var < 0) or np.any(pw_rms < 0) or np.any(eigenvalues <= 0)
            or any(np.any((arr < 0) | (arr > 1 + 1e-10)) for arr in (explained, cumulative))):
        raise ValueError("Invalid SSM coordinates, dispersion, eigenvalues, ratios or scores")
    std_devs = np.sqrt(eigenvalues)
    report = checked_atlas_report(atlas_dir, subject_names, nV)
    verified = ()
    if "registrationGate" in report or report.get("multiPart"):
        verified = _verify_atlas_manifest(atlas_dir, report, identity, bool(ss_flag))

    json_meta = {}
    json_path = os.path.join(atlas_dir, "ssm_model.json")
    if os.path.isfile(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as jf:
                json_meta = json.load(jf)
        except Exception:
            pass

    return {
        "modelIdentity": identity,
        "registrationReport": report,
        "verifiedFiles": verified,
        "nVertices": int(nV),
        "nSubjects": int(nSub),
        "nModes": int(nM),
        "shapeSpace": bool(ss_flag),
        "referenceScale": float(ref_scale),
        "subjectNames": subject_names,
        "meanShape": mean_shape,
        "pointwiseVariance": pw_var,
        "pointwiseRmsDisp": pw_rms,
        "modes": modes,
        "eigenvalues": eigenvalues,
        "stdDevs": std_devs,
        "explained": explained,
        "cumulative": cumulative,
        "pcScores": pc_scores,
        "meta": json_meta,
    }


def load_atlas_bundle_from_disk(atlas_dir):
    """Load complete Atlas bundle (template, ssm, subject entries, X_all (N, V, 3)) from disk."""
    atlas_dir = os.path.abspath(os.path.expanduser(atlas_dir))
    tmpl_path = os.path.join(atlas_dir, "atlas_template.vtk")
    if not os.path.isfile(tmpl_path):
        raise FileNotFoundError(f"atlas_template.vtk not found in {atlas_dir}")
    ssm = load_ssm_model_standalone(atlas_dir)
    tmpl = read_vtk_polydata_standalone(tmpl_path)

    entries = checked_subject_entries(atlas_dir, ssm)
    if len(tmpl["points"]) != ssm["nVertices"]:
        raise ValueError("Atlas template and binary model vertex counts disagree")
    X_list = []
    for ent in entries:
        if not os.path.isfile(ent["path"]):
            raise FileNotFoundError(f"Resampled subject mesh missing: {ent['path']}")
        m = read_vtk_polydata_standalone(ent["path"])
        if (not np.isfinite(m["points"]).all() or m["points"].shape != tmpl["points"].shape
                or not np.array_equal(m["faces"], tmpl["faces"])):
            raise ValueError(f"Invalid resampling or connectivity mismatch for {ent['name']}")
        X_list.append(m["points"])
    X_all = np.asarray(X_list, dtype=np.float64) if X_list else np.zeros((0, len(tmpl["points"]), 3), dtype=np.float64)
    return {
        "atlas_dir": atlas_dir,
        "tmpl": tmpl,
        "ssm": ssm,
        "entries": entries,
        "X_all": X_all,
    }


def _try_parse_float(val):
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def _include_flag(value, subject):
    flag = (value or "").strip().lower()
    if flag in ("yes", "true", "y", "t"):
        return True
    if flag in ("no", "false", "n", "f"):
        return False
    numeric = _try_parse_float(flag)
    if numeric in (0.0, 1.0):
        return bool(numeric)
    raise ValueError(f"{subject}: invalid include value {value!r}. Enter 1 or 0.")


def load_design_rows_from_csv_core(
    csv_path, factor_a_name="Factor A", factor_b_name="Factor B", covariate_names=None
):
    """Load subject factor + numeric covariate rows from CSV with flexible column matching."""
    rows = []
    if not csv_path or not os.path.isfile(csv_path):
        return rows
    fa_l = factor_a_name.lower().strip()
    fb_l = factor_b_name.lower().strip()
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return rows
        fmap = {c.strip().lower(): c for c in reader.fieldnames if c}
        if len(fmap) != len(reader.fieldnames):
            raise ValueError("Empty or duplicate column name in design CSV")

        def _pick(cands):
            for c in cands:
                if c in fmap:
                    return fmap[c]
            return None

        col_subj = _pick(["subject", "subject_name", "name", "file", "mesh"])
        if col_subj is None:
            raise ValueError("Missing subject column in design CSV")
        col_a = _pick([fa_l, "factor_a", "factora", "group", "group_a", "class", "condition"])
        col_b = _pick([fb_l, "factor_b", "factorb", "maneuver", "timepoint", "state", "factor2"])
        col_id = _pick(["subject_id", "subjectid", "patient_id", "id", "block"])
        col_inc = _pick(["include", "active", "use"])

        reserved = {c for c in (col_subj, col_a, col_b, col_id, col_inc) if c}
        raw_recs = list(reader)
        if any(None in rec for rec in raw_recs):
            raise ValueError("Extra fields in design CSV. Check the header and quoted values.")

        # Determine covariate columns: either explicitly requested or auto-detected numeric columns
        cov_cols = []
        if covariate_names:
            for cn in covariate_names:
                c_hit = fmap.get(cn.strip().lower())
                if c_hit and c_hit not in reserved:
                    cov_cols.append((cn.strip(), c_hit))
        else:
            for orig_col in reader.fieldnames:
                if not orig_col or orig_col in reserved:
                    continue
                vals = [_try_parse_float(r.get(orig_col)) for r in raw_recs]
                if vals and sum(v is not None for v in vals) >= max(2, int(0.8 * len(vals))):
                    cov_cols.append((orig_col.strip(), orig_col))

        for rec in raw_recs:
            sname = (rec.get(col_subj) or "").strip()
            if not sname:
                raise ValueError("Missing subject name in design CSV")
            val_a = (rec.get(col_a) or "").strip() if col_a else ""
            val_b = (rec.get(col_b) or "").strip() if col_b else ""
            sid = (rec.get(col_id) or "").strip() if col_id else ""
            inc = _include_flag(rec.get(col_inc), sname) if col_inc else True
            covs = {}
            for cname, orig_col in cov_cols:
                fv = _try_parse_float(rec.get(orig_col))
                if fv is not None:
                    covs[cname] = fv
            rows.append({
                "name": sname,
                "factor_a": val_a,
                "factor_b": val_b,
                "subject_id": sid,
                "include": inc,
                "covariates": covs,
            })
    return rows


def select_group_scans(bundle, raw_rows, covariate_names=None):
    """Use one inclusion rule for group statistics in the CLI and Houdini."""
    by_name = {row["name"]: row for row in raw_rows}
    if len(by_name) != len(raw_rows):
        raise ValueError("Duplicate scan name in group design")
    rows = []
    for idx, entry in enumerate(bundle["entries"]):
        name = entry["name"]
        if name not in by_name:
            raise ValueError(f"Missing design row for {name}. Mark exclusions explicitly.")
        if by_name[name]["include"]:
            rows.append(dict(by_name[name], idx=idx))
    indices = [row["idx"] for row in rows]
    names = covariate_names or sorted({k for r in rows for k in r.get("covariates", {})})
    covariates = {}
    for name in names:
        if not name or name in covariates:
            raise ValueError(f"Empty or duplicate covariate name {name!r}")
        values = [r.get("covariates", {}).get(name) for r in rows]
        if any(x is None or not math.isfinite(x) for x in values):
            raise ValueError(f"Covariate {name!r} requires a finite value for each included scan.")
        covariates[name] = np.asarray(values, dtype=np.float64)
    if len(indices) < 4:
        raise ValueError("Group comparison requires at least four included scans.")
    return rows, bundle["X_all"][indices], indices, covariates


# ---------------------------------------------------------------------------
# RRPP Linear Model, MANCOVA & Longitudinal Permutation Engine
# ---------------------------------------------------------------------------

def _orthonormal_basis(X, tol=1e-10):
    """Return thin orthonormal column basis Q for design matrix X (handles rank deficiency)."""
    if X.size == 0 or X.shape[1] == 0:
        return np.zeros((X.shape[0], 0), dtype=np.float64)
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    rank = int(np.sum(s > tol * max(1.0, float(s[0]) if len(s) else 1.0)))
    return U[:, :rank]


def _one_hot(labels, levels):
    n = len(labels)
    M = np.zeros((n, len(levels)), dtype=np.float64)
    idx_map = {lv: j for j, lv in enumerate(levels)}
    for i, lv in enumerate(labels):
        if lv in idx_map:
            M[i, idx_map[lv]] = 1.0
    return M


def _build_factorial_matrices(labels_a, labels_b=None):
    """Build design matrices for 1-way (A) or 2-way (A, B, A:B) models."""
    n = len(labels_a)
    X0 = np.ones((n, 1), dtype=np.float64)
    lv_a = sorted(set(labels_a))
    Xa = _one_hot(labels_a, lv_a)[:, 1:] if len(lv_a) > 1 else np.zeros((n, 0), dtype=np.float64)
    if labels_b is None:
        return {"lv_a": lv_a, "X0": X0, "Xa": Xa}

    lv_b = sorted(set(labels_b))
    Xb = _one_hot(labels_b, lv_b)[:, 1:] if len(lv_b) > 1 else np.zeros((n, 0), dtype=np.float64)
    inter_cols = []
    for ja in range(Xa.shape[1]):
        for jb in range(Xb.shape[1]):
            inter_cols.append(Xa[:, ja] * Xb[:, jb])
    Xab = np.column_stack(inter_cols) if inter_cols else np.zeros((n, 0), dtype=np.float64)
    return {"lv_a": lv_a, "lv_b": lv_b, "X0": X0, "Xa": Xa, "Xb": Xb, "Xab": Xab}


def _ss_and_f(Y, Q_red, Q_full):
    """Exact Type II/marginal SS, df, F, and R^2 comparing Q_full vs Q_red on Y (N, P)."""
    n = Y.shape[0]
    df_red = Q_red.shape[1]
    df_full = Q_full.shape[1]
    df_eff = max(0, df_full - df_red)
    df_err = max(0, n - df_full)

    fit_red = Q_red @ (Q_red.T @ Y) if df_red > 0 else np.zeros_like(Y)
    fit_full = Q_full @ (Q_full.T @ Y) if df_full > 0 else np.zeros_like(Y)
    resid_red = Y - fit_red
    resid_full = Y - fit_full

    ss_tot = float(np.sum((Y - Y.mean(axis=0, keepdims=True)) ** 2))
    ss_red = float(np.sum(resid_red * resid_red))
    ss_err = float(np.sum(resid_full * resid_full))
    ss_eff = max(0.0, ss_red - ss_err)
    r2 = (ss_eff / ss_tot) if ss_tot > 1e-18 else 0.0
    if df_eff > 0 and df_err > 0 and ss_err > 1e-18:
        f_stat = (ss_eff / float(df_eff)) / (ss_err / float(df_err))
    else:
        f_stat = 0.0
    return {
        "ss": ss_eff, "ss_err": ss_err, "ss_tot": ss_tot,
        "df_eff": df_eff, "df_err": df_err, "r2": r2, "F": f_stat,
        "fit_red": fit_red, "resid_red": resid_red,
    }


def _make_perm_indices(n, n_perms, rng, perm_mode="free", subject_ids=None):
    """Generate (n_perms, n) permutation index arrays (free, whole_plot, or split_plot)."""
    perms = np.empty((n_perms, n), dtype=np.int32)
    if perm_mode == "free" or not subject_ids:
        for p in range(n_perms):
            perms[p] = rng.permutation(n)
        return perms

    blocks = {}
    for i, sid in enumerate(subject_ids):
        blocks.setdefault(sid, []).append(i)
    block_list = [np.asarray(idxs, dtype=np.int32) for idxs in blocks.values()]

    if perm_mode == "split_plot":
        base = np.arange(n, dtype=np.int32)
        for p in range(n_perms):
            arr = base.copy()
            for bl in block_list:
                if len(bl) > 1:
                    arr[bl] = bl[rng.permutation(len(bl))]
            perms[p] = arr
        return perms

    by_size = {}
    for bl in block_list:
        by_size.setdefault(len(bl), []).append(bl)
    base = np.arange(n, dtype=np.int32)
    for p in range(n_perms):
        arr = base.copy()
        for sz, bls in by_size.items():
            if len(bls) <= 1:
                continue
            order = rng.permutation(len(bls))
            for src_i, dst_i in enumerate(order):
                arr[bls[src_i]] = bls[dst_i]
        perms[p] = arr
    return perms


def _rrpp_term_test(Y, X_red, X_full, n_perms, rng, perm_mode="free", subject_ids=None):
    """Exact RRPP permutation test for a single linear-model term (works for 1D or ND Y)."""
    Y2 = Y[:, None] if Y.ndim == 1 else np.asarray(Y, dtype=np.float64)
    Q_red = _orthonormal_basis(X_red)
    Q_full = _orthonormal_basis(X_full)
    obs = _ss_and_f(Y2, Q_red, Q_full)
    if (obs["df_eff"] <= 0 or obs["df_err"] <= 0 or Q_full.shape[1] < X_full.shape[1]):
        raise ValueError("Non-estimable test. Check for redundant predictors, empty cells or "
                         "insufficient residual degrees of freedom.")

    fit_red = obs["fit_red"]
    resid_red = obs["resid_red"]
    f_obs = obs["F"]
    df_eff = float(obs["df_eff"])
    df_err = float(obs["df_err"])

    perms = _make_perm_indices(Y2.shape[0], n_perms, rng, perm_mode=perm_mode, subject_ids=subject_ids)
    ge_count = 0
    for p in range(n_perms):
        Yp = fit_red + resid_red[perms[p]]
        r_red = Yp - Q_red @ (Q_red.T @ Yp)
        r_full = Yp - Q_full @ (Q_full.T @ Yp)
        ss_r = float(np.sum(r_red * r_red))
        ss_e = float(np.sum(r_full * r_full))
        ss_ef = max(0.0, ss_r - ss_e)
        fp = (ss_ef / df_eff) / (ss_e / df_err) if ss_e > 1e-18 else 0.0
        if fp >= f_obs - 1e-12:
            ge_count += 1

    p_val = (1.0 + ge_count) / float(n_perms + 1)
    return {
        "ss": obs["ss"], "r2": obs["r2"], "F": f_obs,
        "df_eff": obs["df_eff"], "df_err": obs["df_err"], "p_perm": p_val,
    }


def _normalize_subject_ids(subject_ids, n):
    """Normalize Subject IDs so blanks map to unique per-scan IDs; report whether any ID repeats."""
    if not subject_ids or len(subject_ids) != n:
        return [f"__scan_{i}" for i in range(n)], False
    norm = [str(s).strip() if str(s).strip() else f"__scan_{i}" for i, s in enumerate(subject_ids)]
    return norm, (len(set(norm)) < n)


def _infer_contrast_perm_mode(labels, norm_sids):
    """Choose valid permutation scheme ('free', 'whole_plot', or 'split_plot') for a contrast."""
    n = len(labels)
    if not norm_sids or len(norm_sids) != n or len(set(norm_sids)) == n:
        return "free"
    by_sid = {}
    for lbl, sid in zip(labels, norm_sids):
        by_sid.setdefault(sid, set()).add(lbl)
    if any(len(v) > 1 for v in by_sid.values()):
        return "split_plot"
    return "whole_plot"


def _infer_numeric_perm_mode(values, norm_sids):
    """Choose valid permutation scheme ('free', 'whole_plot', or 'split_plot') for a numeric covariate."""
    n = len(values)
    if not norm_sids or len(norm_sids) != n or len(set(norm_sids)) == n:
        return "free"
    by_sid = {}
    for val, sid in zip(values, norm_sids):
        by_sid.setdefault(sid, []).append(float(val))
    if any((max(vs) - min(vs)) > 1e-9 for vs in by_sid.values() if len(vs) > 1):
        return "split_plot"
    return "whole_plot"


def _permute_labels_array(labels_arr, norm_sids, perm_mode, rng):
    """Permute a 1D label array while respecting subject pairings ('free', 'split_plot', 'whole_plot')."""
    n = len(labels_arr)
    if perm_mode == "free" or not norm_sids:
        return labels_arr[rng.permutation(n)]

    blocks = {}
    for i, sid in enumerate(norm_sids):
        blocks.setdefault(sid, []).append(i)
    block_list = [np.asarray(idxs, dtype=np.int32) for idxs in blocks.values()]

    if perm_mode == "split_plot":
        out = labels_arr.copy()
        for bl in block_list:
            if len(bl) > 1:
                out[bl] = labels_arr[bl[rng.permutation(len(bl))]]
        return out

    block_lbls = np.asarray([labels_arr[bl[0]] for bl in block_list], dtype=labels_arr.dtype)
    perm_lbls = block_lbls[rng.permutation(len(block_list))]
    out = np.empty_like(labels_arr)
    for b_i, bl in enumerate(block_list):
        out[bl] = perm_lbls[b_i]
    return out


def _standardize_covariates(covariates, n):
    """Standardize {name: 1D array of length n} into z-scored columns + metadata."""
    out = {}
    if not covariates:
        return out
    for cname, arr in covariates.items():
        v = np.asarray(arr, dtype=np.float64)
        if v.ndim != 1 or len(v) != n or not np.all(np.isfinite(v)):
            raise ValueError(f"Covariate {cname!r} requires a finite value for each included scan.")
        mu = float(np.mean(v))
        sd = float(np.std(v, ddof=1)) if n > 1 else 0.0
        if sd <= 1e-12:
            raise ValueError(f"Covariate {cname!r} is constant among the included scans.")
        z = (v - mu) / sd
        out[cname] = {"raw": v, "z": z[:, None], "mean": mu, "sd": sd}
    return out


def _hstack_nonempty(mats, n):
    valid = [m for m in mats if m is not None and m.size > 0 and m.shape[1] > 0]
    if not valid:
        return np.zeros((n, 0), dtype=np.float64)
    return np.hstack(valid)


def _run_procrustes_anova(
    Y_full, labels_a, labels_b, is_two_way, has_repeated, subject_ids, n_perms, rng,
    covariates=None, longitudinal_cov=None,
):
    """Run 1-way, 2-way, MANCOVA, or Longitudinal (Time + Group*Time) Type II RRPP Procrustes ANOVA."""
    n = len(labels_a)
    norm_sids, any_rep = _normalize_subject_ids(subject_ids, n)
    rep = bool(has_repeated or any_rep)
    cov_std = _standardize_covariates(covariates, n)
    cov_names = list(cov_std.keys())

    mats = _build_factorial_matrices(labels_a, labels_b if is_two_way else None)
    X0 = mats["X0"]
    Xa = mats["Xa"]
    Xb = mats.get("Xb", np.zeros((n, 0), dtype=np.float64))
    Xab = mats.get("Xab", np.zeros((n, 0), dtype=np.float64))

    cov_cols = [cov_std[c]["z"] for c in cov_names]
    X_cov_all = _hstack_nonempty(cov_cols, n)

    # Longitudinal interaction: Factor A x longitudinal_cov
    if longitudinal_cov and longitudinal_cov not in cov_std:
        raise ValueError(f"Missing longitudinal covariate {longitudinal_cov!r}.")
    has_long = bool(longitudinal_cov and Xa.shape[1] > 0)
    if has_long:
        z_t = cov_std[longitudinal_cov]["z"][:, 0]
        X_at = np.column_stack([Xa[:, j] * z_t for j in range(Xa.shape[1])])
    else:
        X_at = np.zeros((n, 0), dtype=np.float64)

    terms = {}

    # Main effect: Factor A (adjusted for Factor B if 2-way, and all covariates)
    X_red_a = _hstack_nonempty([X0, Xb if is_two_way else None, X_cov_all], n)
    X_full_a = _hstack_nonempty([X_red_a, Xa], n)
    pm_a = _infer_contrast_perm_mode(labels_a, norm_sids) if rep else "free"
    terms["factor_a"] = _rrpp_term_test(Y_full, X_red_a, X_full_a, n_perms, rng, perm_mode=pm_a, subject_ids=norm_sids)
    terms["factor_a"]["perm_scheme"] = pm_a

    # Main effect: Factor B & A:B interaction (if 2-way)
    if is_two_way:
        X_red_b = _hstack_nonempty([X0, Xa, X_cov_all], n)
        X_full_b = _hstack_nonempty([X_red_b, Xb], n)
        pm_b = _infer_contrast_perm_mode(labels_b, norm_sids) if rep else "free"
        terms["factor_b"] = _rrpp_term_test(Y_full, X_red_b, X_full_b, n_perms, rng, perm_mode=pm_b, subject_ids=norm_sids)
        terms["factor_b"]["perm_scheme"] = pm_b

        X_ab_add = _hstack_nonempty([X0, Xa, Xb, X_cov_all], n)
        X_ab_full = _hstack_nonempty([X_ab_add, Xab], n)
        pm_i = "split_plot" if rep else "free"
        terms["interaction"] = _rrpp_term_test(Y_full, X_ab_add, X_ab_full, n_perms, rng, perm_mode=pm_i, subject_ids=norm_sids)
        terms["interaction"]["perm_scheme"] = pm_i

    # Continuous covariates (Type II marginal: adjusted for Factor A, Factor B, and all other covariates)
    for cname in cov_names:
        other_covs = [cov_std[o]["z"] for o in cov_names if o != cname]
        X_red_c = _hstack_nonempty([X0, Xa, Xb if is_two_way else None] + other_covs, n)
        X_full_c = _hstack_nonempty([X_red_c, cov_std[cname]["z"]], n)
        pm_c = _infer_numeric_perm_mode(cov_std[cname]["raw"], norm_sids) if rep else "free"
        t_c = _rrpp_term_test(Y_full, X_red_c, X_full_c, n_perms, rng, perm_mode=pm_c, subject_ids=norm_sids)
        t_c["perm_scheme"] = pm_c
        t_c["cov_name"] = cname
        terms[f"cov:{cname}"] = t_c

    # Longitudinal Group x Time interaction (adjusted for Factor A, Factor B, and all covariates)
    if has_long:
        X_red_lt = _hstack_nonempty([X0, Xa, Xb if is_two_way else None, X_cov_all], n)
        X_full_lt = _hstack_nonempty([X_red_lt, X_at], n)
        pm_lt = _infer_numeric_perm_mode(cov_std[longitudinal_cov]["raw"], norm_sids) if rep else "free"
        t_lt = _rrpp_term_test(Y_full, X_red_lt, X_full_lt, n_perms, rng, perm_mode=pm_lt, subject_ids=norm_sids)
        t_lt["perm_scheme"] = pm_lt
        t_lt["cov_name"] = longitudinal_cov
        terms[f"long:{longitudinal_cov}"] = t_lt

    scheme = "mancova_rrpp" if cov_names else ("split_plot_repeated" if (is_two_way and rep) else ("type2_rrpp" if is_two_way else f"{pm_a}_rrpp"))
    if has_long:
        scheme = "longitudinal_split_plot_rrpp" if rep else "longitudinal_rrpp"
    return {"terms": terms, "perm_scheme": scheme, "cov_names": cov_names, "longitudinal_cov": longitudinal_cov if has_long else None}


def compute_covariate_slope_3d(
    X_all, tmpl_pts, tmpl_faces, labels_a, labels_b, is_two_way, covariates, target_cov_name, alpha=0.05
):
    """Compute partial 3D regression slope beta_c (V, 3) per +1 SD of target_cov_name + vertex FDR."""
    n, n_v, _ = X_all.shape
    cov_std = _standardize_covariates(covariates, n)
    if not target_cov_name or target_cov_name not in cov_std:
        return None

    mats = _build_factorial_matrices(labels_a, labels_b if is_two_way else None)
    other_covs = [cov_std[o]["z"] for o in cov_std if o != target_cov_name]
    X_nuis = _hstack_nonempty([mats["X0"], mats["Xa"], mats.get("Xb") if is_two_way else None] + other_covs, n)
    z_c = cov_std[target_cov_name]["z"]  # (n, 1)

    # Frisch-Waugh-Lovell partial regression: residualize both z_c and Y against X_nuis
    Q_nuis = _orthonormal_basis(X_nuis)
    z_res = z_c - (Q_nuis @ (Q_nuis.T @ z_c)) if Q_nuis.shape[1] > 0 else z_c.copy()
    z_ss = float(np.sum(z_res * z_res))
    if z_ss <= 1e-12:
        return None

    Y = X_all.reshape(n, 3 * n_v)
    Y_res = Y - (Q_nuis @ (Q_nuis.T @ Y)) if Q_nuis.shape[1] > 0 else (Y - Y.mean(axis=0, keepdims=True))

    # Partial slope per 1 SD of covariate: (3V,) -> (V, 3)
    beta_flat = (z_res[:, 0] @ Y_res) / z_ss
    slope_per_sd = beta_flat.reshape(n_v, 3)

    # Vertex-wise partial F-test (3D residual vs 3D partial fit)
    fit_c = z_res @ beta_flat[None, :]  # (n, 3V)
    err_full = (Y_res - fit_c).reshape(n, n_v, 3)
    ss_err_v = np.sum(err_full * err_full, axis=(0, 2))  # (V,)
    ss_eff_v = np.sum(fit_c.reshape(n, n_v, 3) ** 2, axis=(0, 2))  # (V,)
    df_err = max(1, n - Q_nuis.shape[1] - 1)
    f_v = np.where(ss_err_v > 1e-18, (ss_eff_v / 1.0) / (ss_err_v / float(df_err)), 0.0)
    p_raw = _f_sf_array(f_v, 3, 3 * df_err)
    p_fdr = _bh_fdr(p_raw)
    sig_mask = (p_fdr < float(alpha)).astype(np.float64)

    normals = _compute_vertex_normals(tmpl_pts, tmpl_faces)
    signed_slope = np.sum(slope_per_sd * normals, axis=1)
    mag_slope = np.linalg.norm(slope_per_sd, axis=1)

    return {
        "cov_name": target_cov_name,
        "cov_mean": cov_std[target_cov_name]["mean"],
        "cov_sd": cov_std[target_cov_name]["sd"],
        "slope_per_sd": slope_per_sd,          # (V, 3) mm per +1 SD
        "slope_mag_mm": mag_slope,             # (V,)
        "signed_slope_mm": signed_slope,       # (V,)
        "vertex_F": f_v,
        "vertex_p_raw": p_raw,
        "vertex_p_fdr": p_fdr,
        "vertex_sig": sig_mask,
        "n_sig_fdr": int(np.sum(sig_mask > 0.5)),
        "pct_sig_fdr": 100.0 * float(np.mean(sig_mask > 0.5)) if n_v > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# Multivariate PC Test (Hotelling's T^2 / Pillai's Trace) & Mode-by-Mode Tests
# ---------------------------------------------------------------------------

def _hotelling_t2_stat(Z, mask_a, mask_b):
    Za = Z[mask_a]
    Zb = Z[mask_b]
    na, nb = len(Za), len(Zb)
    k = Z.shape[1]
    if na < 2 or nb < 2 or k == 0:
        return 0.0
    diff = Zb.mean(axis=0) - Za.mean(axis=0)
    ca = Za - Za.mean(axis=0, keepdims=True)
    cb = Zb - Zb.mean(axis=0, keepdims=True)
    S = (ca.T @ ca + cb.T @ cb) / float(na + nb - 2)
    tr_scale = float(np.trace(S)) / float(k) if k > 0 else 1.0
    ridge = (1e-6 * max(tr_scale, 1e-12)) if (na + nb - 2 > k) else (0.05 * max(tr_scale, 1e-12))
    S_reg = S + ridge * np.eye(k)
    try:
        sol = np.linalg.solve(S_reg, diff)
    except np.linalg.LinAlgError:
        sol = np.linalg.pinv(S_reg) @ diff
    return float((na * nb) / float(na + nb) * float(diff @ sol))


def _pillai_trace_stat(Z, labels, levels):
    n, k = Z.shape
    if n <= len(levels) or k == 0 or len(levels) < 2:
        return 0.0
    mu = Z.mean(axis=0, keepdims=True)
    T = (Z - mu).T @ (Z - mu)
    H = np.zeros((k, k), dtype=np.float64)
    for lv in levels:
        m = np.array([x == lv for x in labels], dtype=bool)
        ng = int(np.sum(m))
        if ng == 0:
            continue
        dg = Z[m].mean(axis=0, keepdims=True) - mu
        H += float(ng) * (dg.T @ dg)
    tr_scale = float(np.trace(T)) / float(k)
    T_reg = T + (1e-6 * max(tr_scale, 1e-12)) * np.eye(k)
    try:
        mat = np.linalg.solve(T_reg, H)
    except np.linalg.LinAlgError:
        mat = np.linalg.pinv(T_reg) @ H
    return float(np.clip(np.trace(mat), 0.0, float(min(k, len(levels) - 1))))


def _multivariate_pc_test(Z_k, labels, n_perms, rng, subject_ids=None):
    levels = sorted(set(labels))
    n = len(labels)
    if len(levels) < 2 or Z_k.shape[1] == 0:
        return {"method": "none", "stat": 0.0, "p_perm": 1.0, "k_modes": Z_k.shape[1], "perm_scheme": "free"}
    norm_sids, _ = _normalize_subject_ids(subject_ids, n)
    perm_mode = _infer_contrast_perm_mode(labels, norm_sids)

    if len(levels) == 2:
        la, lb = levels[0], levels[1]
        y_arr = np.array([1 if x == lb else 0 for x in labels], dtype=np.int32)
        obs = _hotelling_t2_stat(Z_k, y_arr == 0, y_arr == 1)
        ge = 0
        valid_p = 0
        for _ in range(n_perms):
            yp = _permute_labels_array(y_arr, norm_sids, perm_mode, rng)
            if int(np.sum(yp == 0)) < 2 or int(np.sum(yp == 1)) < 2:
                continue
            valid_p += 1
            if _hotelling_t2_stat(Z_k, yp == 0, yp == 1) >= obs - 1e-12:
                ge += 1
        return {
            "method": "Hotelling T^2", "stat": obs,
            "p_perm": (1.0 + ge) / float(valid_p + 1),
            "k_modes": Z_k.shape[1], "perm_scheme": perm_mode,
        }

    lbl_arr = np.asarray(labels, dtype=object)
    obs = _pillai_trace_stat(Z_k, labels, levels)
    ge = 0
    for _ in range(n_perms):
        perm_lbls = _permute_labels_array(lbl_arr, norm_sids, perm_mode, rng).tolist()
        if _pillai_trace_stat(Z_k, perm_lbls, levels) >= obs - 1e-12:
            ge += 1
    return {
        "method": "Pillai Trace", "stat": obs,
        "p_perm": (1.0 + ge) / float(n_perms + 1),
        "k_modes": Z_k.shape[1], "perm_scheme": perm_mode,
    }


def _mode_by_mode_tests(Z_k, labels_primary, labels_a, labels_b, is_two_way, has_repeated, subject_ids, n_perms, rng):
    """Per-mode univariate tests with BH-FDR & Bonferroni (plus 2-way term F/p if active)."""
    n, k = Z_k.shape
    levels = sorted(set(labels_primary))
    rows = []
    if k == 0 or len(levels) < 2:
        return rows

    norm_sids, any_rep = _normalize_subject_ids(subject_ids, n)
    rep = bool(has_repeated or any_rep)
    pm_prim = _infer_contrast_perm_mode(labels_primary, norm_sids) if rep else "free"

    raw_ps = []
    if len(levels) == 2:
        y_arr = np.array([1 if x == levels[1] else 0 for x in labels_primary], dtype=np.int32)
        ma = (y_arr == 0)
        mb = (y_arr == 1)
        na, nb = int(np.sum(ma)), int(np.sum(mb))
        perm_y = [_permute_labels_array(y_arr, norm_sids, pm_prim, rng) for _ in range(n_perms)]
        for m in range(k):
            col = Z_k[:, m]
            xa, xb = col[ma], col[mb]
            va = float(np.var(xa, ddof=1)) if na > 1 else 0.0
            vb = float(np.var(xb, ddof=1)) if nb > 1 else 0.0
            se = math.sqrt(va / max(1, na) + vb / max(1, nb))
            t_obs = float((xb.mean() - xa.mean()) / se) if se > 1e-18 else 0.0
            sp = math.sqrt(((na - 1) * va + (nb - 1) * vb) / max(1, na + nb - 2))
            d = float((xb.mean() - xa.mean()) / sp) if sp > 1e-18 else 0.0
            j_corr = 1.0 - 3.0 / max(1.0, 4.0 * (na + nb) - 9.0)
            hedges_g = d * j_corr

            ge = 0
            valid_p = 0
            abs_t = abs(t_obs)
            for yp in perm_y:
                pa, pb = col[yp == 0], col[yp == 1]
                pna, pnb = len(pa), len(pb)
                if pna < 2 or pnb < 2:
                    continue
                valid_p += 1
                pva = float(np.var(pa, ddof=1))
                pvb = float(np.var(pb, ddof=1))
                pse = math.sqrt(pva / pna + pvb / pnb)
                pt = abs(float((pb.mean() - pa.mean()) / pse)) if pse > 1e-18 else 0.0
                if pt >= abs_t - 1e-12:
                    ge += 1
            p_perm = (1.0 + ge) / float(valid_p + 1)
            raw_ps.append(p_perm)
            rows.append({
                "mode": m + 1, "test": "Welch t", "stat": t_obs,
                "effect_name": "Hedges g", "effect": hedges_g,
                "p_perm": p_perm,
            })
    else:
        mats = _build_factorial_matrices(labels_primary)
        X0, Xa = mats["X0"], mats["Xa"]
        for m in range(k):
            r = _rrpp_term_test(
                Z_k[:, m], X0, np.hstack([X0, Xa]), n_perms, rng, perm_mode=pm_prim, subject_ids=norm_sids
            )
            raw_ps.append(r["p_perm"])
            rows.append({
                "mode": m + 1, "test": "1-Way F", "stat": r["F"],
                "effect_name": "eta^2", "effect": r["r2"],
                "p_perm": r["p_perm"],
            })

    fdr = _bh_fdr(raw_ps)
    for m, r in enumerate(rows):
        r["p_fdr"] = float(fdr[m])
        r["p_bonf"] = float(min(1.0, raw_ps[m] * k))

    if is_two_way and labels_b is not None:
        mats2 = _build_factorial_matrices(labels_a, labels_b)
        X0, Xa, Xb, Xab = mats2["X0"], mats2["Xa"], mats2["Xb"], mats2["Xab"]
        X_a = np.hstack([X0, Xa])
        X_b = np.hstack([X0, Xb])
        X_ab_add = np.hstack([X0, Xa, Xb])
        X_full = np.hstack([X0, Xa, Xb, Xab])
        pm_a = _infer_contrast_perm_mode(labels_a, norm_sids) if rep else "free"
        pm_b = _infer_contrast_perm_mode(labels_b, norm_sids) if rep else "free"
        pm_i = "split_plot" if rep else "free"
        for m, r in enumerate(rows):
            col = Z_k[:, m]
            ra = _rrpp_term_test(col, X_b, X_ab_add, n_perms, rng, perm_mode=pm_a, subject_ids=norm_sids)
            rb = _rrpp_term_test(col, X_a, X_ab_add, n_perms, rng, perm_mode=pm_b, subject_ids=norm_sids)
            ri = _rrpp_term_test(col, X_ab_add, X_full, n_perms, rng, perm_mode=pm_i, subject_ids=norm_sids)
            r["tw_fa_F"] = ra["F"]
            r["tw_fa_p"] = ra["p_perm"]
            r["tw_fb_F"] = rb["F"]
            r["tw_fb_p"] = rb["p_perm"]
            r["tw_int_F"] = ri["F"]
            r["tw_int_p"] = ri["p_perm"]

    return rows


# ---------------------------------------------------------------------------
# Supervised Regularized LDA (LOSO/LOO-CV) & Out-of-Sample Classifier
# ---------------------------------------------------------------------------

def _fit_reg_lda_binary(Za, Zb, shrink=0.10):
    na, nb = len(Za), len(Zb)
    k = Za.shape[1]
    mu_a = Za.mean(axis=0)
    mu_b = Zb.mean(axis=0)
    ca = Za - mu_a[None, :]
    cb = Zb - mu_b[None, :]
    Sw = (ca.T @ ca + cb.T @ cb) / float(max(1, na + nb - 2))
    tr_s = float(np.trace(Sw)) / float(max(1, k))
    Sw_reg = (1.0 - shrink) * Sw + shrink * max(tr_s, 1e-12) * np.eye(k)
    diff = mu_b - mu_a
    try:
        w = np.linalg.solve(Sw_reg, diff)
    except np.linalg.LinAlgError:
        w = np.linalg.pinv(Sw_reg) @ diff
    d2 = max(0.0, float(diff @ w))
    w_norm = float(np.linalg.norm(w))
    w_unit = (w / w_norm) if w_norm > 1e-18 else np.zeros_like(w)
    thresh = 0.5 * float((mu_a + mu_b) @ w_unit)
    return w_unit, thresh, d2, mu_a, mu_b


def _roc_auc_binary(scores, y_bin):
    """Exact ROC AUC via Mann-Whitney rank sum (y_bin in {0, 1})."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y_bin, dtype=np.int32)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return wins / float(len(pos) * len(neg))


def _centered_rank(s, shape):
    """Roundoff-aware rank, also excluding the null dimension introduced by centering."""
    if not len(s) or s[0] <= 0:
        return 0
    tol = np.finfo(np.float64).eps * max(shape) * s[0]
    return min(shape[0] - 1, int(np.count_nonzero(s > tol)))


def _training_pca(training, heldout, limit):
    """Projection conditional on the existing correspondences and alignment."""
    mean = training.mean(axis=0)
    centered = (training - mean).reshape(len(training), -1)
    _, singular, modes = np.linalg.svd(centered, full_matrices=False)
    rank = min(limit, _centered_rank(singular, centered.shape))
    if not rank or not np.any(training != training[0]):
        raise ValueError("No training shape variation in validation fold")
    return (centered @ modes[:rank].T,
            (heldout - mean).reshape(len(heldout), -1) @ modes[:rank].T)


def _binary_lda_analysis(Z_k, mask_a, mask_b, modes_k, n_perms, rng, subject_ids=None, *, coordinates):
    """Subject-aware LOO/LOSO-CV Regularized LDA + restricted permutation p-value + 3D axis."""
    idx_a = np.flatnonzero(mask_a)
    idx_b = np.flatnonzero(mask_b)
    na, nb = len(idx_a), len(idx_b)
    k = Z_k.shape[1]
    def unavailable():
        return {
            "valid": False, "loo_acc": 0.0, "loo_auc": 0.5,
            "mahalanobis_d2": 0.0, "p_perm": 1.0, "axis_3d": None,
            "cv_scheme": "LOO-CV", "n_cv_folds": 0, "perm_scheme": "free",
        }

    if na < 2 or nb < 2 or k == 0:
        return unavailable()
    idx_all = np.concatenate([idx_a, idx_b])
    X_sub = np.asarray(coordinates)[idx_all]
    Z_sub = Z_k[idx_all]
    y_sub = np.concatenate([np.zeros(na, dtype=np.int32), np.ones(nb, dtype=np.int32)])
    n_sub = len(y_sub)

    norm_all, _ = _normalize_subject_ids(subject_ids, len(Z_k))
    sub_sids = [norm_all[i] for i in idx_all]

    fold_map = {}
    for i, sid in enumerate(sub_sids):
        fold_map.setdefault(sid, []).append(i)
    folds = [np.asarray(idxs, dtype=np.int32) for idxs in fold_map.values()]
    is_grouped_cv = (len(folds) < n_sub)
    cv_scheme = "LOSO-CV" if is_grouped_cv else "LOO-CV"

    w_unit, thresh, d2_obs, mu_a, mu_b = _fit_reg_lda_binary(Z_sub[y_sub == 0], Z_sub[y_sub == 1])

    loo_scores = np.zeros((n_sub,), dtype=np.float64)
    loo_preds = np.zeros((n_sub,), dtype=np.int32)
    for fold_idx in folds:
        keep = np.ones((n_sub,), dtype=bool)
        keep[fold_idx] = False
        yt = y_sub[keep]
        if np.sum(yt == 0) < 1 or np.sum(yt == 1) < 1:
            return unavailable()
        try:
            Zt, test = _training_pca(X_sub[keep], X_sub[fold_idx], k)
        except ValueError:
            return unavailable()
        wi, ti, _, _, _ = _fit_reg_lda_binary(Zt[yt == 0], Zt[yt == 1])
        # Fold origins differ. Use signed distance from each training decision plane.
        margin = test @ wi - ti
        loo_scores[fold_idx] = margin
        loo_preds[fold_idx] = (margin >= 0).astype(np.int32)

    loo_acc = float(np.mean(loo_preds == y_sub))
    loo_auc = _roc_auc_binary(loo_scores, y_sub)

    perm_mode = _infer_contrast_perm_mode(y_sub.tolist(), sub_sids)
    n_p = min(int(n_perms), 2000)
    ge = 0
    valid_p = 0
    for _ in range(n_p):
        yp = _permute_labels_array(y_sub, sub_sids, perm_mode, rng)
        if int(np.sum(yp == 0)) < 2 or int(np.sum(yp == 1)) < 2:
            continue
        valid_p += 1
        _, _, d2_p, _, _ = _fit_reg_lda_binary(Z_sub[yp == 0], Z_sub[yp == 1])
        if d2_p >= d2_obs - 1e-12:
            ge += 1
    p_perm = (1.0 + ge) / float(valid_p + 1)

    proj_sep = float((mu_b - mu_a) @ w_unit)
    axis_pc = proj_sep * w_unit
    axis_3d = np.tensordot(axis_pc, modes_k[:k], axes=([0], [0])) if (modes_k is not None and len(modes_k) >= k) else None

    return {
        "valid": True,
        "loo_acc": loo_acc,
        "loo_auc": loo_auc,
        "cv_scheme": cv_scheme,
        "n_cv_folds": len(folds),
        "perm_scheme": perm_mode,
        "mahalanobis_d2": d2_obs,
        "p_perm": p_perm,
        "axis_3d": axis_3d,
        "w_unit": w_unit.tolist(),
        "threshold": float(thresh),
        "mu_a": mu_a.tolist(),
        "mu_b": mu_b.tolist(),
    }


def build_classifier_artifact(res, Z_k, mask_a, mask_b, shrink=0.10, *, model_identity=None):
    """Build JSON-serializable group_classifier.json artifact for out-of-sample scoring."""
    lda = res.get("lda", {})
    if not lda.get("valid"):
        return None
    Za = np.asarray(Z_k[mask_a], dtype=np.float64)
    Zb = np.asarray(Z_k[mask_b], dtype=np.float64)
    k = Z_k.shape[1]
    w_unit = np.asarray(lda["w_unit"], dtype=np.float64)
    thresh = float(lda.get("threshold", 0.0))

    sa = (Za @ w_unit).astype(np.float64)
    sb = (Zb @ w_unit).astype(np.float64)

    def _group_pc_block(Zg):
        ng = len(Zg)
        mu = Zg.mean(axis=0)
        cg = Zg - mu[None, :]
        S = (cg.T @ cg) / float(max(1, ng - 1))
        tr = float(np.trace(S)) / float(max(1, k))
        S_reg = (1.0 - shrink) * S + shrink * max(tr, 1e-12) * np.eye(k)
        S_inv = np.linalg.pinv(S_reg)
        return {"n": int(ng), "mean": mu.tolist(), "cov_inv": S_inv.tolist()}

    la = res["level_a"]
    lb = res["level_b"]
    return {
        "schema": "ims-group-classifier-v2",
        "modelIdentity": _score_identity(model_identity, "Classifier training"),
        "factor_name": res.get("factor_a_name", "Factor A"),
        "contrast_factor": res.get("contrast_factor", "factor_a"),
        "level_a": la,
        "level_b": lb,
        "k_modes": int(k),
        "shrink": float(shrink),
        "w_unit": w_unit.tolist(),
        "threshold": thresh,
        "lda_proj": {
            la: {
                "mean": float(np.mean(sa)),
                "sd": float(np.std(sa, ddof=1)) if len(sa) > 1 else 1e-6,
                "scores": [float(x) for x in sa],
            },
            lb: {
                "mean": float(np.mean(sb)),
                "sd": float(np.std(sb, ddof=1)) if len(sb) > 1 else 1e-6,
                "scores": [float(x) for x in sb],
            },
        },
        "pc_groups": {
            la: _group_pc_block(Za),
            lb: _group_pc_block(Zb),
        },
        "cv_metrics": {
            "scope": "Training-fold PCA and LDA on fixed atlas correspondences and alignment",
            "cv_scheme": lda.get("cv_scheme", "LOO-CV"),
            "loo_acc": float(lda.get("loo_acc", 0.0)),
            "loo_auc": float(lda.get("loo_auc", 0.5)),
            "mahalanobis_d2": float(lda.get("mahalanobis_d2", 0.0)),
            "p_perm": float(lda.get("p_perm", 1.0)),
        },
    }


def save_group_classifier(artifact, path):
    if artifact is None:
        return None
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as staging:
        pending = os.path.join(staging, "classifier.json")
        with open(pending, "w", encoding="utf-8") as f:
            json.dump(artifact, f, indent=2, allow_nan=False)
        os.replace(pending, path)
    return path


def publish_group_classifier(artifact, path):
    """Projection must never pick up a previous contrast after a classifier-free comparison."""
    if artifact is not None:
        return save_group_classifier(artifact, path), None
    if not os.path.isfile(path):
        return None, None
    folder = tempfile.mkdtemp(prefix="previous-classifier-", dir=os.path.dirname(os.path.abspath(path)))
    previous = os.path.join(folder, os.path.basename(path))
    os.replace(path, previous)
    return None, previous


def load_group_classifier(path):
    if not path or not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def score_projected_subject(pc_scores, classifier, *, model_identity=None):
    """Require the complete raw PC vector and identity from the model that produced it."""
    if not isinstance(classifier, dict) or classifier.get("schema") != "ims-group-classifier-v2":
        raise ValueError("Expected a version 2 group classifier. Refit it from the original atlas.")
    trained = _score_identity(classifier.get("modelIdentity"), "Classifier")
    if _score_identity(model_identity, "Input") != trained:
        raise ValueError("Classifier and input fitted model identities or score conventions differ. "
                         "Project the subject using the exact atlas used to train the classifier.")
    k = classifier.get("k_modes")
    raw = np.asarray(pc_scores, dtype=np.float64)
    if (type(k) is not int or not 1 <= k <= trained["nModes"]
            or raw.shape != (trained["nModes"],) or not np.isfinite(raw).all()):
        raise ValueError("Expected one finite raw pcScoresMM value per fitted model mode")
    z = raw[:k]

    w = np.asarray(classifier["w_unit"], dtype=np.float64)
    thresh = float(classifier["threshold"])
    la = classifier["level_a"]
    lb = classifier["level_b"]

    lda_score = float(z @ w)
    pred = lb if lda_score >= thresh else la

    # 1D Gaussian posterior P(class | lda_score) with equal priors
    pa_info = classifier["lda_proj"][la]
    pb_info = classifier["lda_proj"][lb]
    sd_a = max(float(pa_info["sd"]), 1e-6)
    sd_b = max(float(pb_info["sd"]), 1e-6)
    log_la = -0.5 * ((lda_score - float(pa_info["mean"])) / sd_a) ** 2 - math.log(sd_a)
    log_lb = -0.5 * ((lda_score - float(pb_info["mean"])) / sd_b) ** 2 - math.log(sd_b)
    m_log = max(log_la, log_lb)
    ea = math.exp(log_la - m_log)
    eb = math.exp(log_lb - m_log)
    post_a = ea / (ea + eb)
    post_b = eb / (ea + eb)

    # Empirical percentiles within each group's LDA score distribution
    sa_train = np.asarray(pa_info["scores"], dtype=np.float64)
    sb_train = np.asarray(pb_info["scores"], dtype=np.float64)
    pct_a = 100.0 * float(np.mean(sa_train <= lda_score)) if len(sa_train) else 50.0
    pct_b = 100.0 * float(np.mean(sb_train <= lda_score)) if len(sb_train) else 50.0

    # Group-specific Mahalanobis D^2 in K-mode PC space
    mahal_d2 = {}
    for lv in (la, lb):
        gb = classifier["pc_groups"][lv]
        d = z - np.asarray(gb["mean"], dtype=np.float64)
        S_inv = np.asarray(gb["cov_inv"], dtype=np.float64)
        mahal_d2[lv] = max(0.0, float(d @ (S_inv @ d)))

    return {
        "level_a": la,
        "level_b": lb,
        "k_modes": k,
        "lda_score": lda_score,
        "threshold": thresh,
        "modelIdentity": trained,
        "predicted_class": pred,
        "posterior": {la: post_a, lb: post_b},
        "percentile": {la: pct_a, lb: pct_b},
        "mahalanobis_d2": mahal_d2,
        "mahalanobis_d": {lv: math.sqrt(v) for lv, v in mahal_d2.items()},
    }


def format_classification_report(cls_res):
    if not cls_res:
        return ""
    la, lb = cls_res["level_a"], cls_res["level_b"]
    pred = cls_res["predicted_class"]
    p_pred = cls_res["posterior"][pred] * 100.0
    lines = [
        "--- Out-of-Sample Group Classification ---",
        f"Predicted Class: {pred} (Posterior = {p_pred:.1f}%, LDA score = {cls_res['lda_score']:+.3f}, threshold = {cls_res['threshold']:+.3f})",
        f"  {la}: P={cls_res['posterior'][la]*100:.1f}%, Mahalanobis D={cls_res['mahalanobis_d'][la]:.2f} (D^2={cls_res['mahalanobis_d2'][la]:.2f}), LDA pct={cls_res['percentile'][la]:.1f}%",
        f"  {lb}: P={cls_res['posterior'][lb]*100:.1f}%, Mahalanobis D={cls_res['mahalanobis_d'][lb]:.2f} (D^2={cls_res['mahalanobis_d2'][lb]:.2f}), LDA pct={cls_res['percentile'][lb]:.1f}%",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Vertex-Wise 3D Surface Testing (Mean Diff, Signed Normal, Hotelling's T^2)
# ---------------------------------------------------------------------------

def _compute_vertex_normals(pts, faces):
    """Area-weighted unit vertex normals for a triangulated surface (V, 3)."""
    V = np.asarray(pts, dtype=np.float64)
    F = _faces_as_tri_array_core(faces)
    n_v = len(V)
    vn = np.zeros((n_v, 3), dtype=np.float64)
    if len(F) == 0:
        return vn
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    np.add.at(vn, F[:, 0], fn)
    np.add.at(vn, F[:, 1], fn)
    np.add.at(vn, F[:, 2], fn)
    lens = np.linalg.norm(vn, axis=1, keepdims=True)
    return np.where(lens > 1e-18, vn / np.maximum(lens, 1e-18), 0.0)


def _vertex_hotelling_t2(X_a, X_b):
    """Vectorized 3D two-sample Hotelling's T^2 across all V vertices simultaneously."""
    na, n_v, _ = X_a.shape
    nb = X_b.shape[0]
    if na < 2 or nb < 2 or n_v == 0:
        return np.zeros((n_v,), dtype=np.float64)
    mu_a = X_a.mean(axis=0)
    mu_b = X_b.mean(axis=0)
    diff = mu_b - mu_a
    ca = X_a - mu_a[None, :, :]
    cb = X_b - mu_b[None, :, :]
    S = (np.einsum("nvi,nvj->vij", ca, ca) + np.einsum("nvi,nvj->vij", cb, cb)) / float(na + nb - 2)
    tr = np.maximum(np.trace(S, axis1=1, axis2=2) / 3.0, 1e-12)
    ridge = 1e-5 * tr
    S[:, 0, 0] += ridge
    S[:, 1, 1] += ridge
    S[:, 2, 2] += ridge
    sol = np.linalg.solve(S, diff[..., None])[..., 0]
    t2 = ((na * nb) / float(na + nb)) * np.sum(diff * sol, axis=1)
    return np.maximum(0.0, t2)


def _vertex_wise_contrast(X_all, mask_a, mask_b, tmpl_pts, tmpl_faces, alpha, do_fwer, n_perms, rng, subject_ids=None):
    """Compute localized vertex-wise difference, signed normal offset, Hotelling's T^2, FDR & FWER."""
    idx_a = np.flatnonzero(mask_a)
    idx_b = np.flatnonzero(mask_b)
    X_a = X_all[idx_a]
    X_b = X_all[idx_b]
    na, nb = len(X_a), len(X_b)
    n_v = X_all.shape[1]

    mean_a = X_a.mean(axis=0) if na > 0 else tmpl_pts.copy()
    mean_b = X_b.mean(axis=0) if nb > 0 else tmpl_pts.copy()
    diff_vec = mean_b - mean_a
    diff_mm = np.linalg.norm(diff_vec, axis=1)
    normals = _compute_vertex_normals(tmpl_pts, tmpl_faces)
    signed_mm = np.sum(diff_vec * normals, axis=1)

    t2 = _vertex_hotelling_t2(X_a, X_b)
    df1 = 3
    df2 = na + nb - 4
    if df2 >= 1 and (na + nb - 2) > 0:
        f_vals = (float(df2) / float(df1 * (na + nb - 2))) * t2
        p_raw = _f_sf_array(f_vals, df1, df2)
    else:
        p_raw = np.ones((n_v,), dtype=np.float64)

    p_fdr = _bh_fdr(p_raw)
    p_fwer = None
    if do_fwer and na >= 2 and nb >= 2:
        idx_all = np.concatenate([idx_a, idx_b])
        X_sub = X_all[idx_all]
        y_sub = np.concatenate([np.zeros(na, dtype=np.int32), np.ones(nb, dtype=np.int32)])
        norm_all, _ = _normalize_subject_ids(subject_ids, len(X_all))
        sub_sids = [norm_all[i] for i in idx_all]
        perm_mode = _infer_contrast_perm_mode(y_sub.tolist(), sub_sids)

        n_fp = min(int(n_perms), 500)
        max_t2_list = []
        for _ in range(n_fp):
            yp = _permute_labels_array(y_sub, sub_sids, perm_mode, rng)
            if int(np.sum(yp == 0)) < 2 or int(np.sum(yp == 1)) < 2:
                continue
            t2_p = _vertex_hotelling_t2(X_sub[yp == 0], X_sub[yp == 1])
            max_t2_list.append(float(np.max(t2_p)) if len(t2_p) else 0.0)
        if max_t2_list:
            max_t2 = np.asarray(max_t2_list, dtype=np.float64)
            p_fwer = (1.0 + np.sum(max_t2[:, None] >= t2[None, :] - 1e-12, axis=0)) / float(len(max_t2) + 1)

    sig_mask = (p_fdr < float(alpha)).astype(np.float64)
    return {
        "mean_a": mean_a,
        "mean_b": mean_b,
        "diff_vec": diff_vec,
        "diff_mm": diff_mm,
        "signed_mm": signed_mm,
        "vertex_t2": t2,
        "vertex_p_raw": p_raw,
        "vertex_p_fdr": p_fdr,
        "vertex_p_fwer": p_fwer,
        "vertex_sig": sig_mask,
        "n_sig_fdr": int(np.sum(sig_mask > 0.5)),
        "pct_sig_fdr": 100.0 * float(np.mean(sig_mask > 0.5)) if n_v > 0 else 0.0,
        "n_sig_fwer": int(np.sum(p_fwer < float(alpha))) if p_fwer is not None else -1,
    }


# ---------------------------------------------------------------------------
# Item 3: Standard 3-Metric SSM Validation Triad
# ---------------------------------------------------------------------------

def select_validation_scans(bundle, design_rows):
    """Match exact scan names in model order and keep only explicitly included scans."""
    by_name = {row["name"]: row for row in design_rows}
    if len(by_name) != len(design_rows):
        raise ValueError("Duplicate scan name in validation design")
    names = [entry["name"] for entry in bundle["entries"]]
    if any(name not in by_name for name in names):
        raise ValueError("The validation table or CSV must cover the atlas. Mark exclusions explicitly.")
    indices = [i for i, name in enumerate(names) if by_name[name]["include"]]
    if len(indices) < 3:
        raise ValueError(f"Matched only {len(indices)} included scans. Validation requires at least 3.")
    subject_ids = [by_name[names[i]]["subject_id"] for i in indices]
    if not all(subject_ids):
        raise ValueError("Enter Subject ID (subject_id) for each included scan. Repeat IDs for the same participant.")
    return bundle["X_all"][indices], subject_ids


def compute_ssm_validation_triad(
    X_all, subject_ids=None, n_specificity_samples=200, max_modes=None, seed=42
):
    """Compute Compactness, LOO/LOSO Generalization (mm), and Monte Carlo Specificity (mm).

    X_all: (N, V, 3) aligned cohort surfaces in common correspondence.
    Returns dict with mode counts k = 1..M and per-k metrics.
    """
    X = np.asarray(X_all, dtype=np.float64)
    if X.ndim != 3 or X.shape[-1] != 3 or not np.isfinite(X).all():
        raise ValueError("Expected finite (N, V, 3) aligned shapes")
    n, n_v, _ = X.shape
    if n < 3 or n_v == 0:
        raise ValueError("SSM Validation Triad requires at least 3 aligned subjects.")
    if subject_ids is not None:
        subject_ids = list(subject_ids)
        if len(subject_ids) != n or any(s is None or not str(s).strip() for s in subject_ids):
            raise ValueError("Expected one nonempty participant ID per scan")
    norm_sids, has_rep = _normalize_subject_ids(subject_ids, n)
    fold_map = {}
    for i, sid in enumerate(norm_sids):
        fold_map.setdefault(sid, []).append(i)
    folds = [np.asarray(idxs, dtype=np.int32) for idxs in fold_map.values()]
    cv_scheme = "LOSO" if has_rep else "LOO"

    # Full-cohort PCA for Compactness and Specificity
    mu_all = X.mean(axis=0)  # (V, 3)
    Y_all = (X - mu_all[None, :, :]).reshape(n, 3 * n_v)
    U, s, Vt = np.linalg.svd(Y_all, full_matrices=False)
    evals = (s * s) / float(max(1, n - 1))
    # Shrink the available modes to the common numerical rank across folds.
    min_train = min(n - len(f) for f in folds)
    m_max = min(_centered_rank(s, Y_all.shape), min_train - 1)
    if max_modes is not None and int(max_modes) > 0:
        m_max = min(m_max, int(max_modes))
    if m_max < 1:
        raise ValueError("No estimable modes: at least two distinct training shapes are needed per fold")

    # Generalization(k): LOO or LOSO mean vertex-wise Euclidean error (mm)
    gen_per_subj = np.zeros((n, m_max), dtype=np.float64)
    for fold_idx in folds:
        keep = np.ones((n,), dtype=bool)
        keep[fold_idx] = False
        X_tr = X[keep]
        mu_tr = X_tr.mean(axis=0)
        Y_tr = (X_tr - mu_tr[None, :, :]).reshape(len(X_tr), 3 * n_v)
        _, s_tr, Vt_tr = np.linalg.svd(Y_tr, full_matrices=False)
        m_max = min(m_max, _centered_rank(s_tr, Y_tr.shape))
        if not m_max or not np.any(X_tr != X_tr[0]):
            raise ValueError("No training shape variation in validation fold")
        B_tr = Vt_tr[:m_max]  # (m_max, 3V)

        for si in fold_idx:
            d_hold = (X[si] - mu_tr).reshape(3 * n_v)
            coeffs = B_tr @ d_hold  # (m_max,)
            recon = np.zeros((3 * n_v,), dtype=np.float64)
            for k in range(m_max):
                recon += coeffs[k] * B_tr[k]
                diff_v = (d_hold - recon).reshape(n_v, 3)
                gen_per_subj[si, k] = float(np.mean(np.linalg.norm(diff_v, axis=1)))

    # A later fold can reduce the common rank. Only compare modes seen in every fold.
    gen_per_subj = gen_per_subj[:, :m_max]
    tot_var = float(np.sum(evals))
    explained = evals[:m_max] / tot_var
    compactness = np.cumsum(explained)
    gen_mean = gen_per_subj.mean(axis=0)
    gen_sd = gen_per_subj.std(axis=0, ddof=1) if n > 1 else np.zeros((m_max,), dtype=np.float64)

    # Specificity(k): Monte Carlo synthetic samples from N(0, diag(lambda_1..k)) -> nearest real shape
    rng = np.random.default_rng(None if int(seed) == 0 else int(seed))
    n_syn = max(20, int(n_specificity_samples))
    stds = np.sqrt(np.maximum(evals[:m_max], 0.0))
    B_all = Vt[:m_max]  # (m_max, 3V)
    Z_syn = rng.standard_normal((n_syn, m_max)) * stds[None, :]

    spec_mean = np.zeros((m_max,), dtype=np.float64)
    spec_sd = np.zeros((m_max,), dtype=np.float64)
    X_centered = (X - mu_all[None, :, :])  # (N, V, 3)
    syn_accum = np.zeros((n_syn, 3 * n_v), dtype=np.float64)
    for k in range(m_max):
        syn_accum += Z_syn[:, k:k + 1] * B_all[k:k + 1, :]
        S_3d = syn_accum.reshape(n_syn, n_v, 3)
        # Exact mean vertex-wise Euclidean distance to each real cohort shape
        min_d = np.full((n_syn,), np.inf, dtype=np.float64)
        for j in range(n):
            diff = S_3d - X_centered[j][None, :, :]
            d_j = np.mean(np.linalg.norm(diff, axis=2), axis=1)
            min_d = np.minimum(min_d, d_j)
        spec_mean[k] = float(np.mean(min_d))
        spec_sd[k] = float(np.std(min_d, ddof=1)) if n_syn > 1 else 0.0

    return {
        "n_subjects": int(n),
        "n_vertices": int(n_v),
        "n_modes": int(m_max),
        "cv_scheme": cv_scheme,
        "n_specificity_samples": int(n_syn),
        "modes": list(range(1, m_max + 1)),
        "explained_var": explained.tolist(),
        "compactness": compactness.tolist(),
        "generalization_mean_mm": gen_mean.tolist(),
        "generalization_sd_mm": gen_sd.tolist(),
        "specificity_mean_mm": spec_mean.tolist(),
        "specificity_sd_mm": spec_sd.tolist(),
    }


def export_ssm_validation_csv(triad, out_csv):
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "mode_k", "explained_var_pct", "compactness_pct",
            "generalization_mean_mm", "generalization_sd_mm",
            "specificity_mean_mm", "specificity_sd_mm",
        ])
        for i, k in enumerate(triad["modes"]):
            w.writerow([
                k,
                f"{triad['explained_var'][i]*100.0:.4f}",
                f"{triad['compactness'][i]*100.0:.4f}",
                f"{triad['generalization_mean_mm'][i]:.6f}",
                f"{triad['generalization_sd_mm'][i]:.6f}",
                f"{triad['specificity_mean_mm'][i]:.6f}",
                f"{triad['specificity_sd_mm'][i]:.6f}",
            ])
    return out_csv


def format_ssm_validation_report(triad):
    lines = [
        f"SSM Validation Triad (N={triad['n_subjects']}, V={triad['n_vertices']}, "
        f"{triad['cv_scheme']} Gen, M_syn={triad['n_specificity_samples']} Spec):",
        "  k | Compactness | Gen (mean+/-SD mm) | Spec (mean+/-SD mm)",
    ]
    for i, k in enumerate(triad["modes"]):
        lines.append(
            f" {k:2d} |   {triad['compactness'][i]*100.0:6.2f}%   | "
            f"{triad['generalization_mean_mm'][i]:6.3f} +/- {triad['generalization_sd_mm'][i]:5.3f}   | "
            f"{triad['specificity_mean_mm'][i]:6.3f} +/- {triad['specificity_sd_mm'][i]:5.3f}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Item 4: Local Surface Scalars (Cotangent Curvature & Ray-Cast Wall Thickness)
# ---------------------------------------------------------------------------

def compute_surface_curvature(pts, faces):
    """Vectorized discrete mean curvature (H) and Gaussian curvature (K) on a triangle mesh."""
    V = np.asarray(pts, dtype=np.float64)
    F = _faces_as_tri_array_core(faces)
    n_v = len(V)
    if n_v == 0 or len(F) == 0:
        return {
            "mean_curvature": np.zeros((n_v,), dtype=np.float64),
            "gaussian_curvature": np.zeros((n_v,), dtype=np.float64),
            "vertex_area": np.zeros((n_v,), dtype=np.float64),
        }

    p0 = V[F[:, 0]]
    p1 = V[F[:, 1]]
    p2 = V[F[:, 2]]
    e01 = p1 - p0
    e02 = p2 - p0
    e12 = p2 - p1
    cross0 = np.cross(e01, e02)
    dbl_area = np.maximum(np.linalg.norm(cross0, axis=1), 1e-18)
    tri_area = 0.5 * dbl_area

    # Cotangents of interior angles at vertices 0, 1, 2
    cot0 = np.sum(e01 * e02, axis=1) / dbl_area
    cot1 = np.sum((-e01) * e12, axis=1) / dbl_area
    cot2 = np.sum((-e02) * (-e12), axis=1) / dbl_area
    cot0 = np.clip(cot0, -1e4, 1e4)
    cot1 = np.clip(cot1, -1e4, 1e4)
    cot2 = np.clip(cot2, -1e4, 1e4)

    # Interior angles for Gauss-Bonnet angle deficit
    n01 = np.maximum(np.linalg.norm(e01, axis=1), 1e-18)
    n02 = np.maximum(np.linalg.norm(e02, axis=1), 1e-18)
    n12 = np.maximum(np.linalg.norm(e12, axis=1), 1e-18)
    ang0 = np.arccos(np.clip(np.sum(e01 * e02, axis=1) / (n01 * n02), -1.0, 1.0))
    ang1 = np.arccos(np.clip(np.sum((-e01) * e12, axis=1) / (n01 * n12), -1.0, 1.0))
    ang2 = np.maximum(0.0, math.pi - ang0 - ang1)

    # Barycentric vertex area A_i = sum(tri_area / 3)
    v_area = np.zeros((n_v,), dtype=np.float64)
    np.add.at(v_area, F[:, 0], tri_area / 3.0)
    np.add.at(v_area, F[:, 1], tri_area / 3.0)
    np.add.at(v_area, F[:, 2], tri_area / 3.0)
    safe_area = np.maximum(v_area, 1e-18)

    # Cotangent Laplacian Lx_i = 0.5 * sum_j (cot a_ij + cot b_ij) (x_j - x_i)
    Lx = np.zeros((n_v, 3), dtype=np.float64)
    # Edge (0, 1) opposite angle 2
    w01 = 0.5 * cot2[:, None] * e01
    np.add.at(Lx, F[:, 0], w01)
    np.add.at(Lx, F[:, 1], -w01)
    # Edge (1, 2) opposite angle 0
    w12 = 0.5 * cot0[:, None] * e12
    np.add.at(Lx, F[:, 1], w12)
    np.add.at(Lx, F[:, 2], -w12)
    # Edge (2, 0) opposite angle 1
    w20 = 0.5 * cot1[:, None] * (-e02)
    np.add.at(Lx, F[:, 2], w20)
    np.add.at(Lx, F[:, 0], -w20)

    # Mean curvature vector H_vec = Lx / (2 * A_i); for outward normal n, Lx points inward (-n) on convex surfaces
    normals = _compute_vertex_normals(V, F)
    H_vec = Lx / (2.0 * safe_area[:, None])
    H_signed = -np.sum(H_vec * normals, axis=1)

    # Gaussian curvature K_i = (2*pi - sum(theta)) / A_i (zero out boundary vertices)
    ang_sum = np.zeros((n_v,), dtype=np.float64)
    np.add.at(ang_sum, F[:, 0], ang0)
    np.add.at(ang_sum, F[:, 1], ang1)
    np.add.at(ang_sum, F[:, 2], ang2)
    K = (2.0 * math.pi - ang_sum) / safe_area

    # Detect boundary vertices (edges with count == 1) and zero K on open boundaries
    e_a = np.concatenate([F[:, 0], F[:, 1], F[:, 2]])
    e_b = np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    lo_e = np.minimum(e_a, e_b).astype(np.int64)
    hi_e = np.maximum(e_a, e_b).astype(np.int64)
    keys = lo_e * int(n_v) + hi_e
    uniq, counts = np.unique(keys, return_counts=True)
    bnd_keys = uniq[counts == 1]
    if len(bnd_keys) > 0:
        bnd_v = np.unique(np.concatenate([bnd_keys // int(n_v), bnd_keys % int(n_v)]))
        K[bnd_v] = 0.0

    return {
        "mean_curvature": H_signed,
        "gaussian_curvature": K,
        "vertex_area": v_area,
    }


def compute_raycast_wall_thickness(pts, faces, max_dist=None):
    """Vectorized Moller-Trumbore inward ray-cast wall thickness (mm) with AABB slab pruning."""
    V = np.asarray(pts, dtype=np.float64)
    F = _faces_as_tri_array_core(faces)
    n_v = len(V)
    n_f = len(F)
    if n_v == 0 or n_f == 0:
        return np.zeros((n_v,), dtype=np.float64)

    normals = _compute_vertex_normals(V, F)
    bbox_diag = float(np.linalg.norm(V.max(axis=0) - V.min(axis=0)))
    eps_offset = max(1e-5 * bbox_diag, 1e-7)
    t_limit = float(max_dist) if (max_dist is not None and max_dist > 0.0) else (2.0 * bbox_diag)

    v0 = V[F[:, 0]]
    v1 = V[F[:, 1]]
    v2 = V[F[:, 2]]
    edge1 = v1 - v0
    edge2 = v2 - v0

    # Per-triangle AABB for fast ray-box pruning
    tri_min = np.minimum(np.minimum(v0, v1), v2) - 1e-7
    tri_max = np.maximum(np.maximum(v0, v1), v2) + 1e-7

    origins = V - eps_offset * normals
    dirs = -normals
    thick = np.zeros((n_v,), dtype=np.float64)

    for i in range(n_v):
        d = dirs[i]
        d_norm = float(np.linalg.norm(d))
        if d_norm < 1e-12:
            continue
        o = origins[i]

        # Vectorized slab test against all triangle AABBs
        with np.errstate(divide="ignore", invalid="ignore"):
            inv_d = np.where(np.abs(d) > 1e-15, 1.0 / d, np.inf)
            t1 = (tri_min - o[None, :]) * inv_d[None, :]
            t2 = (tri_max - o[None, :]) * inv_d[None, :]
        # For axes with d == 0, check origin inside slab
        zero_ax = np.abs(d) <= 1e-15
        if np.any(zero_ax):
            inside_z = np.all((o[zero_ax][None, :] >= tri_min[:, zero_ax]) & (o[zero_ax][None, :] <= tri_max[:, zero_ax]), axis=1)
            t1[:, zero_ax] = -np.inf
            t2[:, zero_ax] = np.inf
        else:
            inside_z = np.ones((n_f,), dtype=bool)

        tmin = np.max(np.minimum(t1, t2), axis=1)
        tmax = np.min(np.maximum(t1, t2), axis=1)
        cand = np.flatnonzero(inside_z & (tmax >= np.maximum(0.0, tmin)) & (tmin <= t_limit))
        if len(cand) == 0:
            continue

        # Exact Moller-Trumbore on candidate triangles
        e1 = edge1[cand]
        e2 = edge2[cand]
        pvec = np.cross(d[None, :], e2)
        det = np.sum(e1 * pvec, axis=1)
        valid_det = np.abs(det) > 1e-12
        if not np.any(valid_det):
            continue
        cand = cand[valid_det]
        e1 = e1[valid_det]
        e2 = e2[valid_det]
        pvec = pvec[valid_det]
        inv_det = 1.0 / det[valid_det]

        tvec = o[None, :] - v0[cand]
        u = np.sum(tvec * pvec, axis=1) * inv_det
        qvec = np.cross(tvec, e1)
        v_bary = np.sum(d[None, :] * qvec, axis=1) * inv_det
        t_hit = np.sum(e2 * qvec, axis=1) * inv_det

        hits = (u >= -1e-6) & (v_bary >= -1e-6) & (u + v_bary <= 1.0 + 1e-6) & (t_hit > eps_offset) & (t_hit <= t_limit)
        if np.any(hits):
            thick[i] = float(np.min(t_hit[hits])) + eps_offset

    return thick


def compute_cohort_surface_scalars(X_all, faces, compute_thickness=True, compute_curvature=True):
    """Compute per-subject scalar fields (N, V) across a corresponding cohort."""
    X = np.asarray(X_all, dtype=np.float64)
    F = _faces_as_tri_array_core(faces)
    n, n_v, _ = X.shape
    out = {}
    if compute_thickness:
        T = np.zeros((n, n_v), dtype=np.float64)
        for i in range(n):
            T[i] = compute_raycast_wall_thickness(X[i], F)
        out["wall_thickness_mm"] = T
    if compute_curvature:
        H = np.zeros((n, n_v), dtype=np.float64)
        K = np.zeros((n, n_v), dtype=np.float64)
        for i in range(n):
            c = compute_surface_curvature(X[i], F)
            H[i] = c["mean_curvature"]
            K[i] = c["gaussian_curvature"]
        out["mean_curvature"] = H
        out["gaussian_curvature"] = K
    return out


def run_scalar_field_group_stats(
    S_all, field_name, labels_a, labels_b, is_two_way, has_repeated, subject_ids,
    mask_a, mask_b, n_perms, alpha, rng, covariates=None, longitudinal_cov=None,
):
    """Run RRPP omnibus test + vertex-wise Welch t + BH-FDR on an (N, V) scalar field."""
    S = np.asarray(S_all, dtype=np.float64)
    n, n_v = S.shape
    S_cent = S - S.mean(axis=0, keepdims=True)
    U_s, s_s, _ = np.linalg.svd(S_cent, full_matrices=False)
    r_s = int(np.sum(s_s > 1e-12 * max(1.0, float(s_s[0]) if len(s_s) else 1.0)))
    Y_s = U_s[:, :r_s] * s_s[None, :r_s] if r_s > 0 else np.zeros((n, 1), dtype=np.float64)

    omnibus = _run_procrustes_anova(
        Y_s, labels_a, labels_b, is_two_way, has_repeated, subject_ids, n_perms, rng,
        covariates=covariates, longitudinal_cov=longitudinal_cov,
    )

    Sa = S[mask_a]
    Sb = S[mask_b]
    na, nb = len(Sa), len(Sb)
    mean_a = Sa.mean(axis=0) if na > 0 else np.zeros((n_v,), dtype=np.float64)
    mean_b = Sb.mean(axis=0) if nb > 0 else np.zeros((n_v,), dtype=np.float64)
    diff = mean_b - mean_a

    if na >= 2 and nb >= 2:
        va = np.var(Sa, axis=0, ddof=1)
        vb = np.var(Sb, axis=0, ddof=1)
        se2 = va / float(na) + vb / float(nb)
        t_stat = np.where(se2 > 1e-18, diff / np.sqrt(np.maximum(se2, 1e-18)), 0.0)
        f_vals = t_stat * t_stat
        df2 = max(1, na + nb - 2)
        p_raw = _f_sf_array(f_vals, 1, df2)
    else:
        t_stat = np.zeros((n_v,), dtype=np.float64)
        p_raw = np.ones((n_v,), dtype=np.float64)

    p_fdr = _bh_fdr(p_raw)
    sig_mask = (p_fdr < float(alpha)).astype(np.float64)
    return {
        "field_name": field_name,
        "omnibus": omnibus,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "diff_scalar": diff,
        "abs_diff_scalar": np.abs(diff),
        "vertex_t": t_stat,
        "vertex_p_raw": p_raw,
        "vertex_p_fdr": p_fdr,
        "vertex_sig": sig_mask,
        "n_sig_fdr": int(np.sum(sig_mask > 0.5)),
        "pct_sig_fdr": 100.0 * float(np.mean(sig_mask > 0.5)) if n_v > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# Unified Pure-Python Group Stats Runner, Report Formatter & Exporter
# ---------------------------------------------------------------------------

def _resolve_contrast_labels(rows_inc, contrast_factor, level_a_req, level_b_req):
    if contrast_factor == "factor_b":
        c_labels = [r["factor_b"] for r in rows_inc]
    elif contrast_factor == "cell":
        c_labels = [f"{r['factor_a']}:{r['factor_b']}" for r in rows_inc]
    else:
        c_labels = [r["factor_a"] for r in rows_inc]

    levels = sorted(set(c_labels))
    if (len(levels) < 2 or any(v and v not in levels for v in (level_a_req, level_b_req))
            or (level_a_req and level_a_req == level_b_req)):
        raise ValueError(f"Select two distinct, included contrast levels from {levels}.")
    la = level_a_req or next(lv for lv in levels if lv != level_b_req)
    lb = level_b_req or next(lv for lv in levels if lv != la)
    return c_labels, levels, la, lb


def extract_log_centroid_sizes_standalone(entries, included_indices, X_all):
    """Extract log(CentroidSize) per included subject from atlas_report GPA scales or aligned RMS."""
    sizes = []
    source = "gpa_scale"
    for k_i, idx in enumerate(included_indices):
        ent = entries[idx]
        rep = ent.get("report", {}) if isinstance(ent.get("report"), dict) else {}
        xf = rep.get("procrustesTransform") if isinstance(rep.get("procrustesTransform"), dict) else None
        sc = float(xf.get("scale", 0.0)) if xf else 0.0
        pts_al = X_all[k_i]
        rms_al = float(np.sqrt(np.mean(np.sum((pts_al - pts_al.mean(axis=0)) ** 2, axis=1))))
        if sc > 1e-12:
            sizes.append(rms_al / sc)
        else:
            sizes.append(rms_al)
            source = "aligned_rms"
    arr = np.maximum(np.asarray(sizes, dtype=np.float64), 1e-12)
    return np.log(arr), arr, source


def run_group_stats_core(
    X_all, tmpl_pts, tmpl_faces, ssm, rows_inc,
    atlas_dir="",
    n_total=None,
    design_mode="one_way",
    factor_a_name="Factor A",
    factor_b_name="Factor B",
    k_modes=0,
    n_perms=1000,
    alpha=0.05,
    do_fwer=False,
    seed=42,
    contrast_factor="factor_a",
    level_a_req="",
    level_b_req="",
    covariates=None,
    include_allometry=False,
    longitudinal_cov=None,
    target_field="3d_shape",
    log_cs=None,
    raw_cs=None,
    cs_src="aligned_rms",
):
    """Execute complete Group / Factorial / MANCOVA / Longitudinal / Scalar-Field analysis."""
    is_two_way = (design_mode == "two_way")
    n_inc, n_v, _ = X_all.shape
    if n_total is None:
        n_total = n_inc

    labels_a = [r["factor_a"] for r in rows_inc]
    labels_b = [r["factor_b"] for r in rows_inc] if is_two_way else None
    if not all(labels_a) or (is_two_way and not all(labels_b)):
        raise ValueError("Supply the selected factor labels for every included scan.")
    if len(set(labels_a)) < 2:
        raise RuntimeError(f"'{factor_a_name}' needs at least 2 distinct levels (found {sorted(set(labels_a))}).")
    if is_two_way and len(set(labels_b)) < 2:
        raise RuntimeError(f"'{factor_b_name}' needs at least 2 distinct levels in 2-Way mode.")

    sids_raw = [r.get("subject_id", "") for r in rows_inc]
    if (longitudinal_cov or any(sids_raw)) and not all(sids_raw):
        raise ValueError("Provide subject_id for every included scan, repeating it across visits.")
    sids, has_repeated = _normalize_subject_ids(sids_raw, n_inc)
    cf = contrast_factor if is_two_way else "factor_a"
    c_labels, c_levels, level_a, level_b = _resolve_contrast_labels(rows_inc, cf, level_a_req, level_b_req)
    for level in (level_a, level_b):
        if len({sid for sid, label in zip(sids, c_labels) if label == level}) < 2:
            raise ValueError(f"Contrast level {level!r} needs at least two participants.")
    mask_a = np.array([x == level_a for x in c_labels], dtype=bool)
    mask_b = np.array([x == level_b for x in c_labels], dtype=bool)

    # Exact full-rank orthonormal projection of centered 3V coordinates -> (N_inc, r)
    Y_flat = (X_all - X_all.mean(axis=0, keepdims=True)).reshape(n_inc, 3 * n_v)
    U_y, s_y, _ = np.linalg.svd(Y_flat, full_matrices=False)
    r_eff = int(np.sum(s_y > 1e-12 * max(1.0, float(s_y[0]) if len(s_y) else 1.0)))
    Y_exact = U_y[:, :r_eff] * s_y[None, :r_eff] if r_eff > 0 else np.zeros((n_inc, 1), dtype=np.float64)

    inc_indices = [r["idx"] for r in rows_inc]
    n_avail_modes = int(ssm["nModes"])
    if n_avail_modes <= 0:
        raise ValueError("Group analysis requires at least one fitted PCA mode.")
    k_use = int(np.clip(k_modes if k_modes > 0 else n_avail_modes, 1, max(1, n_avail_modes)))
    Z_k = ssm["pcScores"][inc_indices, :k_use].astype(np.float64) if n_avail_modes > 0 else np.zeros((n_inc, 0), dtype=np.float64)

    # Centroid size
    if log_cs is None or raw_cs is None:
        rms = np.array([
            float(np.sqrt(np.mean(np.sum((X_all[i] - X_all[i].mean(axis=0)) ** 2, axis=1))))
            for i in range(n_inc)
        ], dtype=np.float64)
        raw_cs = np.maximum(rms, 1e-12)
        log_cs = np.log(raw_cs)

    # Assemble covariates dict (user covariates + optional log(CentroidSize) allometry control)
    cov_dict = dict(covariates or {})
    if include_allometry:
        cov_dict["log(CentroidSize)"] = np.asarray(log_cs, dtype=np.float64)

    n_perms = max(99, int(n_perms))
    rng = np.random.default_rng(None if int(seed) == 0 else int(seed))

    # Gate 1a: Exact Full-3V RRPP Procrustes ANOVA / MANCOVA / Longitudinal
    proc_anova = _run_procrustes_anova(
        Y_exact, labels_a, labels_b, is_two_way, has_repeated, sids, n_perms, rng,
        covariates=cov_dict, longitudinal_cov=longitudinal_cov,
    )

    # Gate 1b: Multivariate PC test
    mv_test = _multivariate_pc_test(Z_k, c_labels, n_perms, rng, subject_ids=sids)

    # Gate 2: Mode-by-mode univariate tests + FDR
    mode_rows = _mode_by_mode_tests(
        Z_k, c_labels, labels_a, labels_b, is_two_way, has_repeated, sids, n_perms, rng
    )

    # Gate 3: Subject-aware Cross-Validated Regularized LDA
    lda_res = _binary_lda_analysis(Z_k, mask_a, mask_b, ssm["modes"], n_perms, rng,
                                   subject_ids=sids, coordinates=X_all)

    # Gate 4: Localized Vertex-Wise Surface Testing
    vtx_res = _vertex_wise_contrast(
        X_all, mask_a, mask_b, tmpl_pts, tmpl_faces, alpha, do_fwer, n_perms, rng, subject_ids=sids
    )

    # Gate 5: Centroid Size / Allometry Check
    cs_anova = _run_procrustes_anova(
        log_cs, labels_a, labels_b, is_two_way, has_repeated, sids, n_perms, rng
    )

    # Optional: Partial 3D regression slope for primary continuous covariate (for cov_slope morph)
    primary_cov = longitudinal_cov if (longitudinal_cov and longitudinal_cov in cov_dict) else (
        next(iter(cov_dict.keys()), None)
    )
    cov_slope = (
        compute_covariate_slope_3d(
            X_all, tmpl_pts, tmpl_faces, labels_a, labels_b, is_two_way, cov_dict, primary_cov, alpha=alpha
        )
        if primary_cov else None
    )

    # Optional: Scalar-field Group Stats (wall_thickness_mm, mean_curvature, gaussian_curvature)
    scalar_stats = None
    if target_field in ("wall_thickness_mm", "mean_curvature", "gaussian_curvature"):
        want_t = (target_field == "wall_thickness_mm")
        want_c = (target_field in ("mean_curvature", "gaussian_curvature"))
        sc_map = compute_cohort_surface_scalars(X_all, tmpl_faces, compute_thickness=want_t, compute_curvature=want_c)
        if target_field in sc_map:
            scalar_stats = run_scalar_field_group_stats(
                sc_map[target_field], target_field, labels_a, labels_b, is_two_way, has_repeated,
                sids, mask_a, mask_b, n_perms, alpha, rng,
                covariates=cov_dict, longitudinal_cov=longitudinal_cov,
            )

    level_means = {}
    for lv in c_levels:
        mlv = np.array([x == lv for x in c_labels], dtype=bool)
        level_means[lv] = X_all[mlv].mean(axis=0)

    res = {
        "atlas_dir": atlas_dir,
        "design_mode": design_mode,
        "is_two_way": is_two_way,
        "has_repeated": has_repeated,
        "factor_a_name": factor_a_name,
        "factor_b_name": factor_b_name,
        "n_included": n_inc,
        "n_total": int(n_total),
        "k_modes": k_use,
        "n_perms": n_perms,
        "alpha": float(alpha),
        "contrast_factor": cf,
        "contrast_levels": c_levels,
        "level_a": level_a,
        "level_b": level_b,
        "n_level_a": int(np.sum(mask_a)),
        "n_level_b": int(np.sum(mask_b)),
        "proc_anova": proc_anova,
        "mv_test": mv_test,
        "mode_rows": mode_rows,
        "lda": lda_res,
        "vertex": vtx_res,
        "centroid_size": {
            "anova": cs_anova, "source": cs_src,
            "mean_a": float(raw_cs[mask_a].mean()), "mean_b": float(raw_cs[mask_b].mean()),
        },
        "covariate_names": list(cov_dict.keys()),
        "include_allometry": bool(include_allometry),
        "longitudinal_cov": proc_anova.get("longitudinal_cov"),
        "cov_slope": cov_slope,
        "target_field": target_field,
        "scalar_stats": scalar_stats,
        "level_means": level_means,
        "tmpl_points": tmpl_pts,
        "tmpl_faces": _faces_as_tri_array_core(tmpl_faces),
    }

    # Build out-of-sample classifier artifact
    res["classifier_artifact"] = build_classifier_artifact(
        res, Z_k, mask_a, mask_b, model_identity=ssm.get("modelIdentity")
    )
    return res


def format_group_stats_report_core(res):
    """Build concise, publication-style text report for Group / MANCOVA / Longitudinal / Scalar Stats."""
    fa = res["factor_a_name"]
    fb = res["factor_b_name"]
    lines = []
    covs = res.get("covariate_names", [])
    cov_tag = f" + Covs({', '.join(covs)})" if covs else ""
    long_c = res.get("longitudinal_cov")
    long_tag = f" + {fa}x{long_c}" if long_c else ""

    if res["is_two_way"]:
        scheme = "Mixed Repeated-Measures (Split-Plot)" if res["has_repeated"] else "Independent 2-Way (Type II RRPP)"
        lines.append(f"Design: 2-Way ({fa} x {fb}{cov_tag}{long_tag}) | {scheme} | N={res['n_included']}/{res['n_total']} | K={res['k_modes']} PCs | {res['n_perms']} perms")
    else:
        rep_tag = " | Repeated-Subject Blocked" if res["has_repeated"] else ""
        lines.append(f"Design: 1-Way ({fa}{cov_tag}{long_tag}){rep_tag} | N={res['n_included']}/{res['n_total']} | K={res['k_modes']} PCs | {res['n_perms']} perms")

    def _term_label(k):
        if k == "factor_a":
            return fa
        if k == "factor_b":
            return fb
        if k == "interaction":
            return f"{fa} x {fb}"
        if k.startswith("cov:"):
            return f"Cov({k[4:]})"
        if k.startswith("long:"):
            return f"{fa} x {k[5:]}"
        return k

    lines.append("")
    hdr1 = "1. Omnibus Full-3V Procrustes MANCOVA (RRPP):" if covs else "1. Omnibus Full-3V Procrustes ANOVA (RRPP):"
    lines.append(hdr1)
    for k, t in res["proc_anova"]["terms"].items():
        sig = " *" if t["p_perm"] < res["alpha"] else ""
        pm = f" [{t['perm_scheme']}]" if "perm_scheme" in t else ""
        lines.append(f"   {_term_label(k):22s}: F({t['df_eff']},{t['df_err']}) = {t['F']:.3f}, R^2 = {t['r2']*100:.1f}%, p = {t['p_perm']:.4f}{pm}{sig}")

    mv = res["mv_test"]
    mv_sig = " *" if mv["p_perm"] < res["alpha"] else ""
    lines.append(f"   Multivariate PC ({mv['method']}, K={mv['k_modes']}): stat = {mv['stat']:.3f}, p = {mv['p_perm']:.4f}{mv_sig}")

    cs = res["centroid_size"]
    cs_str = ", ".join(f"{_term_label(k)} p={v['p_perm']:.4f}" for k, v in cs["anova"]["terms"].items())
    lines.append(f"   Centroid Size (Allometry Check): {cs_str}")

    if res.get("cov_slope") is not None:
        cs_sl = res["cov_slope"]
        lines.append(
            f"   Covariate 3D Slope ({cs_sl['cov_name']}): mean={float(np.mean(cs_sl['slope_mag_mm'])):.3f} mm/SD "
            f"(max {float(np.max(cs_sl['slope_mag_mm'])):.3f}) | FDR<{res['alpha']}: {cs_sl['n_sig_fdr']} verts ({cs_sl['pct_sig_fdr']:.1f}%)"
        )

    if res.get("scalar_stats") is not None:
        ss = res["scalar_stats"]
        lines.append("")
        lines.append(f"1b. Scalar-Field Group Stats ({ss['field_name']}):")
        for k, t in ss["omnibus"]["terms"].items():
            sig = " *" if t["p_perm"] < res["alpha"] else ""
            lines.append(f"   {_term_label(k):22s}: F({t['df_eff']},{t['df_err']}) = {t['F']:.3f}, R^2 = {t['r2']*100:.1f}%, p = {t['p_perm']:.4f}{sig}")
        lines.append(
            f"   Vertex Scalar Diff ({res['level_b']} - {res['level_a']}): mean={float(np.mean(ss['diff_scalar'])):+.4f}, "
            f"max|diff|={float(np.max(ss['abs_diff_scalar'])):.4f} | FDR<{res['alpha']}: {ss['n_sig_fdr']} verts ({ss['pct_sig_fdr']:.1f}%)"
        )

    lines.append("")
    lines.append(f"2. Active Contrast: {res['level_a']} (n={res['n_level_a']}) vs {res['level_b']} (n={res['n_level_b']})")
    lda = res["lda"]
    if lda["valid"]:
        lsig = " *" if lda["p_perm"] < res["alpha"] else ""
        cv_lbl = lda.get("cv_scheme", "LOO-CV")
        pm_lbl = lda.get("perm_scheme", "free")
        lines.append(
            f"   Training-fold PCA and regularized LDA on fixed atlas coordinates: {cv_lbl} Acc = {lda['loo_acc']*100:.1f}%, AUC = {lda['loo_auc']:.3f}, "
            f"Mahalanobis D^2 = {lda['mahalanobis_d2']:.2f}, p = {lda['p_perm']:.4f} ({pm_lbl}){lsig}"
        )
    v = res["vertex"]
    v_line = (
        f"   Vertex-Wise Surface: mean diff = {float(np.mean(v['diff_mm'])):.3f} mm "
        f"(max {float(np.max(v['diff_mm'])):.3f} mm) | "
        f"FDR<{res['alpha']}: {v['n_sig_fdr']}/{len(v['diff_mm'])} verts ({v['pct_sig_fdr']:.1f}%)"
    )
    if v["n_sig_fwer"] >= 0:
        v_line += f" | FWER<{res['alpha']}: {v['n_sig_fwer']} verts"
    lines.append(v_line)

    lines.append("")
    lines.append("3. Mode-by-Mode Comparisons:")
    for r in res["mode_rows"]:
        sig = " *" if r["p_fdr"] < res["alpha"] else ""
        base = (
            f"   PC{r['mode']:02d}: {r['test']}={r['stat']:+.3f}, {r['effect_name']}={r['effect']:+.2f}, "
            f"p={r['p_perm']:.4f}, p_FDR={r['p_fdr']:.4f}{sig}"
        )
        if "tw_int_p" in r:
            base += f" | 2-Way p({fa}={r['tw_fa_p']:.3f}, {fb}={r['tw_fb_p']:.3f}, int={r['tw_int_p']:.3f})"
        lines.append(base)
    return "\n".join(lines)


def export_group_stats_bundle(res, out_dir):
    """Write summary CSV, mode CSV, vertex VTK, level mean VTKs, and group_classifier.json."""
    os.makedirs(out_dir, exist_ok=True)
    fa = res["factor_a_name"]
    fb = res["factor_b_name"]

    def _term_label(k):
        if k == "factor_a":
            return fa
        if k == "factor_b":
            return fb
        if k == "interaction":
            return f"{fa}x{fb}"
        if k.startswith("cov:"):
            return f"cov_{k[4:]}"
        if k.startswith("long:"):
            return f"{fa}x{k[5:]}"
        return k

    # 1. Summary CSV
    sum_path = os.path.join(out_dir, "group_stats_summary.csv")
    with open(sum_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "term_or_metric", "statistic", "df_or_k", "effect_size", "p_value"])
        for k, t in res["proc_anova"]["terms"].items():
            w.writerow(["procrustes_mancova_rrpp", _term_label(k), f"{t['F']:.6f}", f"{t['df_eff']},{t['df_err']}", f"R2={t['r2']:.6f}", f"{t['p_perm']:.6f}"])
        mv = res["mv_test"]
        w.writerow(["multivariate_pc", mv["method"], f"{mv['stat']:.6f}", mv["k_modes"], f"perm={mv.get('perm_scheme', 'free')}", f"{mv['p_perm']:.6f}"])
        for k, t in res["centroid_size"]["anova"]["terms"].items():
            w.writerow(["centroid_size_allometry", _term_label(k), f"{t['F']:.6f}", f"{t['df_eff']},{t['df_err']}", f"R2={t['r2']:.6f}", f"{t['p_perm']:.6f}"])
        lda = res["lda"]
        if lda["valid"]:
            cv_lbl = lda.get("cv_scheme", "LOO-CV")
            pm_lbl = lda.get("perm_scheme", "free")
            w.writerow([
                "regularized_lda", f"{res['level_a']}_vs_{res['level_b']}",
                f"D2={lda['mahalanobis_d2']:.6f}", res["k_modes"],
                f"{cv_lbl}_acc={lda['loo_acc']:.4f};AUC={lda['loo_auc']:.4f};perm={pm_lbl}",
                f"{lda['p_perm']:.6f}",
            ])
        v = res["vertex"]
        w.writerow(["vertex_wise", f"{res['level_a']}_vs_{res['level_b']}", f"mean_diff_mm={float(np.mean(v['diff_mm'])):.6f}", len(v["diff_mm"]), f"sig_fdr={v['n_sig_fdr']} ({v['pct_sig_fdr']:.2f}%)", f"alpha={res['alpha']}"])
        if res.get("scalar_stats") is not None:
            ss = res["scalar_stats"]
            for k, t in ss["omnibus"]["terms"].items():
                w.writerow([f"scalar_{ss['field_name']}_rrpp", _term_label(k), f"{t['F']:.6f}", f"{t['df_eff']},{t['df_err']}", f"R2={t['r2']:.6f}", f"{t['p_perm']:.6f}"])

    # 2. Mode-by-mode CSV
    modes_path = os.path.join(out_dir, "group_modes.csv")
    with open(modes_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        hdr = ["mode", "test", "stat", "effect_name", "effect", "p_perm", "p_fdr", "p_bonf"]
        if res["is_two_way"]:
            hdr += ["tw_factor_a_F", "tw_factor_a_p", "tw_factor_b_F", "tw_factor_b_p", "tw_interaction_F", "tw_interaction_p"]
        w.writerow(hdr)
        for r in res["mode_rows"]:
            row = [r["mode"], r["test"], f"{r['stat']:.6f}", r["effect_name"], f"{r['effect']:.6f}", f"{r['p_perm']:.6f}", f"{r['p_fdr']:.6f}", f"{r['p_bonf']:.6f}"]
            if res["is_two_way"]:
                row += [
                    f"{r.get('tw_fa_F', 0.0):.6f}", f"{r.get('tw_fa_p', 1.0):.6f}",
                    f"{r.get('tw_fb_F', 0.0):.6f}", f"{r.get('tw_fb_p', 1.0):.6f}",
                    f"{r.get('tw_int_F', 0.0):.6f}", f"{r.get('tw_int_p', 1.0):.6f}",
                ]
            w.writerow(row)

    # 3. Vertex-wise annotated VTK
    v = res["vertex"]
    v_scalars = {
        "group_diff_mm": v["diff_mm"],
        "group_signed_mm": v["signed_mm"],
        "vertex_t2": v["vertex_t2"],
        "vertex_p_raw": v["vertex_p_raw"],
        "vertex_p_fdr": v["vertex_p_fdr"],
        "vertex_sig": v["vertex_sig"],
    }
    if v["vertex_p_fwer"] is not None:
        v_scalars["vertex_p_fwer"] = v["vertex_p_fwer"]
    if res.get("cov_slope") is not None:
        v_scalars["cov_signed_slope_mm"] = res["cov_slope"]["signed_slope_mm"]
        v_scalars["cov_slope_p_fdr"] = res["cov_slope"]["vertex_p_fdr"]
    if res.get("scalar_stats") is not None:
        ss = res["scalar_stats"]
        v_scalars[f"{ss['field_name']}_diff"] = ss["diff_scalar"]
        v_scalars[f"{ss['field_name']}_p_fdr"] = ss["vertex_p_fdr"]
        v_scalars[f"{ss['field_name']}_sig"] = ss["vertex_sig"]
    vtk_path = os.path.join(out_dir, "group_vertex_stats.vtk")
    write_vtk_polydata_standalone(vtk_path, res["tmpl_points"], res["tmpl_faces"], scalars=v_scalars)

    # 4. Per-level mean surface VTKs
    for lv, mpts in res["level_means"].items():
        safe = "".join(c if (c.isalnum() or c in "_-.") else "_" for c in str(lv)) or "level"
        write_vtk_polydata_standalone(os.path.join(out_dir, f"mean_{safe}.vtk"), mpts, res["tmpl_faces"])

    # 5. Out-of-Sample Group Classifier JSON
    cls_path, previous = publish_group_classifier(
        res.get("classifier_artifact"), os.path.join(out_dir, "group_classifier.json")
    )

    return {
        "out_dir": out_dir,
        "summary_csv": sum_path,
        "modes_csv": modes_path,
        "vertex_vtk": vtk_path,
        "classifier_json": cls_path,
        "previous_classifier": previous,
    }
