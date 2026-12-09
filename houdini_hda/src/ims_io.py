"""I/O utilities for Implicit Minimal Surfaces Houdini SOP HDA.

Pure Python + NumPy (no third-party dependencies beyond Houdini's bundled numpy):
- Legacy VTK 4.2 PolyData reader (ASCII and big-endian BINARY) with POINT_DATA scalars/vectors
- Fast OBJ writer from hou.Geometry (preserving vertex order 1-to-1)
- Binary ssm_modes.bin + ssm_model.json loader
- Landmark (.pinned, .mrk.json, .fcsv) reader/writer
- Fast hou.Geometry population via NumPy bulk attribute APIs + viridis/turbo colormap
"""

import json
import math
import os
import struct
import numpy as np
import hou


# ---------------------------------------------------------------------------
# Colormaps (Viridis & Turbo-like LUTs for viewport visualization)
# ---------------------------------------------------------------------------

_VIRIDIS_STOPS = np.array([
    [0.267004, 0.004874, 0.329415],
    [0.282327, 0.140926, 0.457517],
    [0.253935, 0.265254, 0.529983],
    [0.206756, 0.371758, 0.553117],
    [0.163625, 0.471133, 0.558148],
    [0.127568, 0.566949, 0.550556],
    [0.134692, 0.658636, 0.517649],
    [0.266941, 0.748751, 0.440573],
    [0.477504, 0.821444, 0.318195],
    [0.741388, 0.873449, 0.149561],
    [0.993248, 0.906157, 0.143936],
], dtype=np.float32)


def scalar_to_rgb(values, vmin=None, vmax=None):
    """Map 1D float array to (N, 3) float32 RGB using Viridis."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, 3), dtype=np.float32)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return np.full((arr.size, 3), 0.5, dtype=np.float32)
    lo = float(np.min(arr[finite])) if vmin is None else float(vmin)
    hi = float(np.max(arr[finite])) if vmax is None else float(vmax)
    span = hi - lo
    if span < 1e-12:
        t = np.full(arr.size, 0.5, dtype=np.float64)
    else:
        t = np.clip((arr - lo) / span, 0.0, 1.0)
    t = np.where(finite, t, 0.0)
    idx_f = t * (len(_VIRIDIS_STOPS) - 1)
    i0 = np.floor(idx_f).astype(np.int32)
    i1 = np.minimum(i0 + 1, len(_VIRIDIS_STOPS) - 1)
    frac = (idx_f - i0).astype(np.float32)[:, None]
    rgb = _VIRIDIS_STOPS[i0] * (1.0 - frac) + _VIRIDIS_STOPS[i1] * frac
    return np.ascontiguousarray(rgb, dtype=np.float32)


_COOLWARM_STOPS = np.array([
    [0.145, 0.275, 0.720],
    [0.340, 0.525, 0.880],
    [0.640, 0.765, 0.960],
    [0.920, 0.920, 0.920],
    [0.965, 0.690, 0.560],
    [0.880, 0.390, 0.310],
    [0.680, 0.080, 0.160],
], dtype=np.float32)


def diverging_scalar_to_rgb(values, vabs=None):
    """Map signed 1D float array symmetrically around 0 to Cool-Warm RGB."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, 3), dtype=np.float32)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return np.full((arr.size, 3), 0.92, dtype=np.float32)
    if vabs is None:
        m = float(np.percentile(np.abs(arr[finite]), 98.0))
        if m < 1e-6:
            m = float(np.max(np.abs(arr[finite])))
    else:
        m = float(vabs)
    if m < 1e-12:
        t = np.full(arr.size, 0.5, dtype=np.float64)
    else:
        t = np.clip(0.5 + 0.5 * (arr / m), 0.0, 1.0)
    t = np.where(finite, t, 0.5)
    idx_f = t * (len(_COOLWARM_STOPS) - 1)
    i0 = np.floor(idx_f).astype(np.int32)
    i1 = np.minimum(i0 + 1, len(_COOLWARM_STOPS) - 1)
    frac = (idx_f - i0).astype(np.float32)[:, None]
    rgb = _COOLWARM_STOPS[i0] * (1.0 - frac) + _COOLWARM_STOPS[i1] * frac
    return np.ascontiguousarray(rgb, dtype=np.float32)


# ---------------------------------------------------------------------------
# OBJ Writer (strictly preserves Houdini point indices 0..N-1)
# ---------------------------------------------------------------------------

def write_geo_to_obj(geo, path):
    """Write a Houdini hou.Geometry surface mesh to Wavefront OBJ, preserving point order."""
    n_pts = len(geo.points())
    if n_pts == 0:
        raise ValueError("Cannot export empty geometry to OBJ.")

    pts = np.frombuffer(
        geo.pointFloatAttribValuesAsString("P"), dtype=np.float32
    ).reshape(n_pts, 3)

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    lines = [f"# Exported by ImplicitMinimalSurfaces HDA (V={n_pts})\n"]
    # Format vertices
    for x, y, z in pts:
        lines.append(f"v {x:.8g} {y:.8g} {z:.8g}\n")

    n_faces = 0
    for prim in geo.prims():
        if prim.type() != hou.primType.Polygon:
            continue
        verts = prim.vertices()
        if len(verts) < 3:
            continue
        idxs = [v.point().number() + 1 for v in verts]
        if len(idxs) == 3:
            lines.append(f"f {idxs[0]} {idxs[1]} {idxs[2]}\n")
            n_faces += 1
        else:
            # Fan-triangulate polygons > 3 vertices so geometry-central always gets triangles
            p0 = idxs[0]
            for k in range(1, len(idxs) - 1):
                lines.append(f"f {p0} {idxs[k]} {idxs[k + 1]}\n")
                n_faces += 1

    if n_faces == 0:
        raise ValueError("Geometry has no polygon faces to export.")

    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(lines)
    return n_pts, n_faces


# ---------------------------------------------------------------------------
# Legacy VTK 4.2 PolyData Reader (ASCII & Binary)
# ---------------------------------------------------------------------------

_VTK_DTYPE_MAP = {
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


def read_vtk_polydata(path):
    """Read legacy VTK PolyData (.vtk, ASCII or BINARY).

    Returns dict:
      {
        "points": np.ndarray (N, 3) float64,
        "faces": list[np.ndarray] or np.ndarray (F, 3) int32,
        "scalars": {name: np.ndarray (N,) float64},
        "vectors": {name: np.ndarray (N, 3) float64},
      }
    """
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
    faces = []
    scalars = {}
    vectors = {}
    n_point_data = 0
    in_point_data = False

    def read_ascii_floats(count):
        nonlocal pos
        vals = []
        while len(vals) < count and pos < n:
            line = read_line()
            if line is None:
                break
            if not line:
                continue
            parts = line.split()
            for p in parts:
                vals.append(float(p))
        return np.array(vals[:count], dtype=np.float64)

    def read_ascii_ints(count):
        nonlocal pos
        vals = []
        while len(vals) < count and pos < n:
            line = read_line()
            if line is None:
                break
            if not line:
                continue
            parts = line.split()
            for p in parts:
                vals.append(int(p))
        return np.array(vals[:count], dtype=np.int32)

    def read_binary_array(dtype_name, count):
        nonlocal pos
        dt_str, itemsize = _VTK_DTYPE_MAP.get(dtype_name.lower(), (">f4", 4))
        byte_len = count * itemsize
        arr = np.frombuffer(data, dtype=np.dtype(dt_str), count=count, offset=pos)
        pos += byte_len
        # Skip optional trailing newline after binary block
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
                raw = read_binary_array(dtype_name, n_pts * 3)
                points = raw.astype(np.float64).reshape(n_pts, 3)
            else:
                points = read_ascii_floats(n_pts * 3).reshape(n_pts, 3)

        elif kw == "POLYGONS":
            n_polys = int(tokens[1])
            total_ints = int(tokens[2])
            if is_binary:
                raw = read_binary_array("int", total_ints).astype(np.int32)
            else:
                raw = read_ascii_ints(total_ints)
            # Fast path if all triangles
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
                faces = f_list

        elif kw == "POINT_DATA":
            n_point_data = int(tokens[1])
            in_point_data = True

        elif kw == "CELL_DATA":
            in_point_data = False

        elif kw == "SCALARS" and in_point_data:
            name = tokens[1]
            dtype_name = tokens[2] if len(tokens) > 2 else "float"
            num_comp = int(tokens[3]) if len(tokens) > 3 else 1
            # Next line is usually LOOKUP_TABLE default
            save_pos = pos
            next_line = read_line()
            if next_line is None or not next_line.upper().startswith("LOOKUP_TABLE"):
                pos = save_pos
            count = n_point_data * num_comp
            if is_binary:
                arr = read_binary_array(dtype_name, count).astype(np.float64)
            else:
                arr = read_ascii_floats(count)
            if num_comp > 1:
                arr = arr.reshape(n_point_data, num_comp)
            scalars[name] = arr

        elif kw == "VECTORS" and in_point_data:
            name = tokens[1]
            dtype_name = tokens[2] if len(tokens) > 2 else "float"
            count = n_point_data * 3
            if is_binary:
                arr = read_binary_array(dtype_name, count).astype(np.float64)
            else:
                arr = read_ascii_floats(count)
            vectors[name] = arr.reshape(n_point_data, 3)

        elif kw == "FIELD" and in_point_data:
            n_arrays = int(tokens[2]) if len(tokens) > 2 else 0
            for _ in range(n_arrays):
                fline = read_line()
                if not fline:
                    break
                ftoks = fline.split()
                fname = ftoks[0]
                ncomp = int(ftoks[1])
                ntup = int(ftoks[2])
                fdtype = ftoks[3]
                if is_binary:
                    arr = read_binary_array(fdtype, ncomp * ntup).astype(np.float64)
                else:
                    arr = read_ascii_floats(ncomp * ntup)
                if ncomp == 1:
                    scalars[fname] = arr
                elif ncomp == 3:
                    vectors[fname] = arr.reshape(ntup, 3)

    return {
        "points": points,
        "faces": faces,
        "scalars": scalars,
        "vectors": vectors,
    }


def read_obj_mesh(path):
    """Lightweight Wavefront OBJ reader returning points (N, 3) float64 and faces (F, 3) int32."""
    pts = []
    faces = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                pts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif line.startswith("f "):
                parts = line.split()[1:]
                idxs = []
                for p in parts:
                    vi = int(p.split("/")[0])
                    if vi < 0:
                        vi = len(pts) + vi
                    else:
                        vi -= 1
                    idxs.append(vi)
                for k in range(1, len(idxs) - 1):
                    faces.append((idxs[0], idxs[k], idxs[k + 1]))
    return {
        "points": np.asarray(pts, dtype=np.float64),
        "faces": np.asarray(faces, dtype=np.int32),
        "scalars": {},
        "vectors": {},
    }


def read_surface_mesh(path):
    """Read .vtk or .obj surface mesh."""
    lo = path.lower()
    if lo.endswith(".vtk"):
        return read_vtk_polydata(path)
    if lo.endswith(".obj"):
        return read_obj_mesh(path)
    raise ValueError(f"Unsupported mesh format for Python loader: {path}")


# ---------------------------------------------------------------------------
# Populate hou.Geometry from parsed mesh dict
# ---------------------------------------------------------------------------

def populate_geo_from_mesh(geo, points, faces, scalars=None, vectors=None, color_by=None):
    """Build a Houdini hou.Geometry in bulk from NumPy points/faces and optional attributes."""
    geo.clear()
    pts = np.asarray(points, dtype=np.float32)
    n_pts = len(pts)
    if n_pts == 0:
        return

    geo.createPoints(np.asarray(points, dtype=np.float64).tolist())

    if isinstance(faces, np.ndarray) and faces.ndim == 2 and len(faces) > 0:
        # Fast bulk polygon creation
        geo.createPolygons(faces.astype(np.int32).tolist(), True)
    elif faces:
        for f in faces:
            poly = geo.createPolygon()
            for vi in f:
                poly.addVertex(geo.point(int(vi)))

    if scalars:
        for name, arr in scalars.items():
            a = np.asarray(arr, dtype=np.float32)
            if a.ndim == 1 and len(a) == n_pts:
                if geo.findPointAttrib(name) is None:
                    geo.addAttrib(hou.attribType.Point, name, 0.0)
                geo.setPointFloatAttribValuesFromString(name, a.tobytes())

    if vectors:
        for name, arr in vectors.items():
            a = np.asarray(arr, dtype=np.float32)
            if a.ndim == 2 and a.shape == (n_pts, 3):
                if geo.findPointAttrib(name) is None:
                    geo.addAttrib(hou.attribType.Point, name, (0.0, 0.0, 0.0))
                geo.setPointFloatAttribValuesFromString(
                    name, np.ascontiguousarray(a).tobytes()
                )

    if color_by and scalars and color_by in scalars:
        rgb = scalar_to_rgb(scalars[color_by])
        if geo.findPointAttrib("Cd") is None:
            geo.addAttrib(hou.attribType.Point, "Cd", (1.0, 1.0, 1.0))
        geo.setPointFloatAttribValuesFromString("Cd", rgb.tobytes())


# ---------------------------------------------------------------------------
# SSM Binary Loader (ssm_modes.bin + ssm_model.json)
# ---------------------------------------------------------------------------

def load_ssm_model(atlas_dir):
    """Load ssm_modes.bin (SSM1 format) + optional ssm_model.json from atlas_dir."""
    bin_path = os.path.join(atlas_dir, "ssm_modes.bin")
    if not os.path.isfile(bin_path):
        raise FileNotFoundError(f"ssm_modes.bin not found in {atlas_dir}")

    with open(bin_path, "rb") as f:
        magic = f.read(4)
        if magic != b"SSM1":
            raise ValueError(f"Invalid ssm_modes.bin magic header: {magic!r}")
        nV, nSub, nM = struct.unpack("<III", f.read(12))
        ss_flag = struct.unpack("<B", f.read(1))[0]
        ref_scale = struct.unpack("<d", f.read(8))[0]

        subject_names = []
        for _ in range(nSub):
            slen = struct.unpack("<I", f.read(4))[0]
            subject_names.append(f.read(slen).decode("utf-8", errors="replace") if slen else "")

        mean_shape = np.frombuffer(f.read(3 * nV * 8), dtype="<f8").reshape(nV, 3).copy()
        pw_var = np.frombuffer(f.read(nV * 8), dtype="<f8").copy()
        pw_rms = np.frombuffer(f.read(nV * 8), dtype="<f8").copy()

        if nM > 0:
            # Eigen column-major (3V x nM) -> C-order (nM, nV, 3)
            modes = np.frombuffer(f.read(3 * nV * nM * 8), dtype="<f8").reshape(nM, nV, 3).copy()
            eigenvalues = np.frombuffer(f.read(nM * 8), dtype="<f8").copy()
            explained = np.frombuffer(f.read(nM * 8), dtype="<f8").copy()
            cumulative = np.frombuffer(f.read(nM * 8), dtype="<f8").copy()
            pc_scores = np.frombuffer(f.read(nSub * nM * 8), dtype="<f8").reshape(nM, nSub).T.copy()
            std_devs = np.sqrt(np.maximum(0.0, eigenvalues))
        else:
            modes = np.zeros((0, nV, 3), dtype=np.float64)
            eigenvalues = np.zeros((0,), dtype=np.float64)
            explained = np.zeros((0,), dtype=np.float64)
            cumulative = np.zeros((0,), dtype=np.float64)
            pc_scores = np.zeros((nSub, 0), dtype=np.float64)
            std_devs = np.zeros((0,), dtype=np.float64)

    json_meta = {}
    json_path = os.path.join(atlas_dir, "ssm_model.json")
    if os.path.isfile(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as jf:
                json_meta = json.load(jf)
        except Exception:
            pass

    return {
        "nVertices": int(nV),
        "nSubjects": int(nSub),
        "nModes": int(nM),
        "shapeSpace": bool(ss_flag),
        "referenceScale": float(ref_scale),
        "subjectNames": subject_names,
        "meanShape": mean_shape,
        "pointwiseVariance": pw_var,
        "pointwiseRmsDisp": pw_rms,
        "modes": modes,             # (nM, nV, 3)
        "eigenvalues": eigenvalues, # (nM,)
        "stdDevs": std_devs,        # (nM,)
        "explained": explained,
        "cumulative": cumulative,
        "pcScores": pc_scores,      # (nSub, nM)
        "meta": json_meta,
    }


# ---------------------------------------------------------------------------
# Landmark (.pinned, .mrk.json, .fcsv) helpers
# ---------------------------------------------------------------------------

def parse_point_selection_string(pattern, max_points):
    """Parse Houdini point selection string (e.g. '12 45 90-92') preserving order."""
    if not pattern or not pattern.strip():
        return []
    out = []
    for tok in pattern.replace(",", " ").split():
        if "-" in tok:
            parts = tok.split("-", 1)
            try:
                a, b = int(parts[0]), int(parts[1])
                step = 1 if b >= a else -1
                for idx in range(a, b + step, step):
                    if 0 <= idx < max_points:
                        out.append(idx)
            except ValueError:
                continue
        else:
            try:
                idx = int(tok)
                if 0 <= idx < max_points:
                    out.append(idx)
            except ValueError:
                continue
    return out


def write_pinned_landmarks(path, index_lists):
    """Write .pinned file: one landmark per line (1 index = point, 2+ = curve)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for idxs in index_lists:
            f.write(" ".join(str(int(i)) for i in idxs) + "\n")


def write_slicer_mrk_json(path, labels, positions, markup_type="Fiducial", coord_sys="LPS"):
    """Write 3D Slicer .mrk.json file."""
    cps = []
    for i, (lbl, pos) in enumerate(zip(labels, positions)):
        cps.append({
            "id": str(i + 1),
            "label": lbl or f"L-{i + 1}",
            "position": [float(pos[0]), float(pos[1]), float(pos[2])],
            "positionStatus": "defined",
        })
    doc = {
        "@schema": "https://raw.githubusercontent.com/slicer/slicer/master/Modules/Loadable/Markups/Resources/Schema/markups-schema-v1.0.3.json#",
        "markups": [{
            "type": markup_type,
            "coordinateSystem": coord_sys,
            "coordinateUnits": "mm",
            "controlPoints": cps,
        }],
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, indent=2)


def read_landmarks_to_indices(path, geo):
    """Read .pinned, .mrk.json, or .fcsv and snap to nearest vertex indices on geo.

    Returns list of (label, [vertex_indices], markup_type).
    """
    n_pts = len(geo.points())
    if n_pts == 0:
        return []
    pts = np.frombuffer(
        geo.pointFloatAttribValuesAsString("P"), dtype=np.float32
    ).reshape(n_pts, 3).astype(np.float64)

    lo = path.lower()
    if lo.endswith(".pinned") or lo.endswith(".txt"):
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                s = line.replace(",", " ").replace(";", " ").strip()
                if not s:
                    continue
                idxs = [int(t) for t in s.split() if 0 <= int(t) < n_pts]
                if idxs:
                    mtype = "Curve" if len(idxs) > 1 else "Fiducial"
                    rows.append((f"L-{i + 1}", idxs, mtype))
        return rows

    if lo.endswith(".mrk.json") or lo.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            doc = json.load(f)
        markups = doc.get("markups", [doc])
        if not markups:
            return []
        m = markups[0]
        mtype = m.get("type", "Fiducial")
        csys = (m.get("coordinateSystem") or "LPS").upper()
        flip_xy = (csys == "RAS")
        cps = m.get("controlPoints", [])
        snapped = []
        for i, cp in enumerate(cps):
            p = cp.get("position")
            if not isinstance(p, (list, tuple)) or len(p) < 3:
                continue
            q = np.array([float(p[0]), float(p[1]), float(p[2])], dtype=np.float64)
            if flip_xy:
                q[0] = -q[0]
                q[1] = -q[1]
            vi = int(np.argmin(np.sum((pts - q) ** 2, axis=1)))
            lbl = cp.get("label") or f"L-{i + 1}"
            snapped.append((lbl, vi))
        if mtype.lower() in ("curve", "closedcurve") and len(snapped) >= 2:
            return [("Curve-1", [vi for _, vi in snapped], mtype)]
        return [(lbl, [vi], "Fiducial") for lbl, vi in snapped]

    if lo.endswith(".fcsv"):
        csys = "LPS"
        snapped = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                if s.startswith("#"):
                    if "coordinatesystem" in s.lower() and "=" in s:
                        val = s.split("=", 1)[1].strip().upper()
                        if val in ("RAS", "0"):
                            csys = "RAS"
                    continue
                cols = [c.strip() for c in s.split(",")]
                if len(cols) < 4:
                    continue
                q = np.array([float(cols[1]), float(cols[2]), float(cols[3])], dtype=np.float64)
                if csys == "RAS":
                    q[0] = -q[0]
                    q[1] = -q[1]
                vi = int(np.argmin(np.sum((pts - q) ** 2, axis=1)))
                lbl = cols[11] if len(cols) >= 12 and cols[11] else cols[0]
                snapped.append((lbl, [vi], "Fiducial"))
        return snapped

    raise ValueError(f"Unsupported landmark format: {path}")


# ---------------------------------------------------------------------------
# Legacy VTK 4.2 PolyData Binary Writer (3D Slicer & ParaView compatible)
# ---------------------------------------------------------------------------

def write_vtk_polydata(path, points, faces, scalars=None, vectors=None,
                       title="ImplicitMinimalSurfaces HDA"):
    """Write a Legacy VTK 4.2 BINARY PolyData file with POINT_DATA scalars/vectors."""
    pts = np.asarray(points, dtype=">f4")
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("write_vtk_polydata: points must be (N, 3)")
    n_pts = len(pts)

    if isinstance(faces, np.ndarray) and faces.ndim == 2:
        n_polys = len(faces)
        k = faces.shape[1]
        poly_arr = np.empty((n_polys, k + 1), dtype=">i4")
        poly_arr[:, 0] = k
        poly_arr[:, 1:] = faces.astype(">i4")
        poly_bytes = poly_arr.tobytes()
        total_ints = n_polys * (k + 1)
    else:
        flat = []
        n_polys = len(faces)
        for f in faces:
            flat.append(len(f))
            flat.extend(int(v) for v in f)
        poly_bytes = np.asarray(flat, dtype=">i4").tobytes()
        total_ints = len(flat)

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"# vtk DataFile Version 4.2\n")
        f.write((title[:240] + "\n").encode("ascii", errors="replace"))
        f.write(b"BINARY\n")
        f.write(b"DATASET POLYDATA\n")
        f.write(f"POINTS {n_pts} float\n".encode("ascii"))
        f.write(pts.tobytes())
        f.write(b"\n")
        f.write(f"POLYGONS {n_polys} {total_ints}\n".encode("ascii"))
        f.write(poly_bytes)
        f.write(b"\n")

        has_pd = bool(scalars) or bool(vectors)
        if has_pd:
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
