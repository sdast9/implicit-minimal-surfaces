"""3D scene colormap legend & viewport label geometry + detail metadata.

- Stamps uniform detail attributes (ims_legend_*, ims_label_banner, ims_labels_json).
- Builds pre-triangulated 3D scene geometry (ims_legend, ims_labels prim groups)
  via font + divide SOP verbs for viewport inspection, flipbooks, and renders.
- Supports repositioning (side/anchor + XYZ offset + scale) and 180-degree Y-flip
  for back-to-front viewing on both 3D legends and 3D labels.
"""

import json
import numpy as np
import hou


_ACTIVE_LABEL_ANCHOR = "above"
_ACTIVE_LABEL_OFFSET = (0.0, 0.0, 0.0)


def configure_label_placement(node):
    """Cache active label anchor and XYZ offset from node parms for the current cook."""
    global _ACTIVE_LABEL_ANCHOR, _ACTIVE_LABEL_OFFSET
    if node is None:
        _ACTIVE_LABEL_ANCHOR = "above"
        _ACTIVE_LABEL_OFFSET = (0.0, 0.0, 0.0)
        return
    p_anc = node.parm("label_anchor")
    _ACTIVE_LABEL_ANCHOR = p_anc.evalAsString() if p_anc is not None else "above"
    p_off = node.parmTuple("label_offset")
    if p_off is not None:
        try:
            vals = p_off.eval()
            _ACTIVE_LABEL_OFFSET = (float(vals[0]), float(vals[1]), float(vals[2]))
        except Exception:
            _ACTIVE_LABEL_OFFSET = (0.0, 0.0, 0.0)
    else:
        _ACTIVE_LABEL_OFFSET = (0.0, 0.0, 0.0)


def sample_palette_rgb(t, palette="sequential"):
    """Sample RGB in [0, 1] for normalized scalar t in [0, 1] matching ims_io colormaps."""
    t_clamped = float(np.clip(t, 0.0, 1.0))
    stops = _COOLWARM_STOPS if palette == "diverging" else _VIRIDIS_STOPS
    idx_f = t_clamped * (len(stops) - 1)
    i0 = int(np.floor(idx_f))
    i1 = min(i0 + 1, len(stops) - 1)
    frac = idx_f - i0
    rgb = stops[i0] * (1.0 - frac) + stops[i1] * frac
    return (float(rgb[0]), float(rgb[1]), float(rgb[2]))


def format_legend_value(value, digits=2):
    """Format tick value cleanly with fixed decimals or compact scientific notation."""
    v = float(value)
    d = max(0, min(6, int(digits)))
    av = abs(v)
    if av > 0.0 and (av < 1e-3 or av >= 1e5):
        return f"{v:.{d}e}"
    return f"{v:.{d}f}"


def bbox_top_anchor(pts, lift=0.08):
    """Return [x, y, z] anchor for a 3D label relative to `pts`, honoring label_anchor & label_offset."""
    p = np.asarray(pts, dtype=np.float64)
    if p.ndim != 2 or len(p) == 0:
        return [0.0, 0.0, 0.0]
    lo = p.min(axis=0)
    hi = p.max(axis=0)
    span_x = float(max(1e-3, hi[0] - lo[0]))
    span_y = float(max(1e-3, hi[1] - lo[1]))
    cx = 0.5 * float(lo[0] + hi[0])
    cy = 0.5 * float(lo[1] + hi[1])
    cz = 0.5 * float(lo[2] + hi[2])

    anc = _ACTIVE_LABEL_ANCHOR
    if anc == "below":
        base = [cx, float(lo[1]) - float(lift) * span_y, cz]
    elif anc == "left":
        base = [float(lo[0]) - float(lift) * span_x, cy, cz]
    elif anc == "right":
        base = [float(hi[0]) + float(lift) * span_x, cy, cz]
    elif anc == "center":
        base = [cx, cy, cz]
    else:  # "above"
        base = [cx, float(hi[1]) + float(lift) * span_y, cz]

    ox, oy, oz = _ACTIVE_LABEL_OFFSET
    return [base[0] + ox, base[1] + oy, base[2] + oz]


def stamp_legend_meta(
    geo,
    active=False,
    title="",
    units="",
    vmin=0.0,
    vmax=1.0,
    palette="sequential",
    swatches=None,
):
    """Stamp standardized legend metadata detail attributes onto geo."""
    _set_detail(geo, "ims_legend_active", 1 if active else 0)
    _set_detail(geo, "ims_legend_title", str(title or ""))
    _set_detail(geo, "ims_legend_units", str(units or ""))
    _set_detail(geo, "ims_legend_vmin", float(vmin))
    _set_detail(geo, "ims_legend_vmax", float(vmax))
    _set_detail(geo, "ims_legend_palette", str(palette or "sequential"))
    _set_detail(geo, "ims_legend_swatch_json", json.dumps(swatches or []))


def stamp_labels_meta(geo, banner="", anchors=None):
    """Stamp viewport header banner and 3D panel label anchors onto geo."""
    _set_detail(geo, "ims_label_banner", str(banner or ""))
    _set_detail(geo, "ims_labels_json", json.dumps(anchors or []))


_HALIGN_MAP = {"left": 0, "center": 1, "right": 2}
_VALIGN_MAP = {"top": 0, "center": 1, "bottom": 2, "baseline": 3}


def _font_geometry(text, size, halign, valign, position, color, rotate=0.0, flip_y=False):
    """Render `text` as pre-triangulated filled polygons (readPVD font + divide pattern)."""
    if not text:
        return hou.Geometry()
    h_idx = _HALIGN_MAP.get(halign, int(halign) if isinstance(halign, int) else 0)
    v_idx = _VALIGN_MAP.get(valign, int(valign) if isinstance(valign, int) else 1)
    verb = hou.sopNodeTypeCategory().nodeVerb("font")
    verb.setParms({
        "text": str(text),
        "fontsize": 1.0,
        "halign": h_idx,
        "valign": v_idx,
        "type": 2,
        "hole": 1,
        "t": (0.0, 0.0, 0.0),
        "r": (0.0, 0.0, 0.0),
    })
    raw = hou.Geometry()
    verb.execute(raw, [])
    if len(raw.prims()):
        out_geo = hou.Geometry()
        div = hou.sopNodeTypeCategory().nodeVerb("divide")
        div.setParms({"convex": True, "numsides": 3, "usemaxsides": True})
        div.execute(out_geo, [raw])
        rot_y = 180.0 if flip_y else 0.0
        xform = (
            hou.hmath.buildScale(float(size), float(size), 1.0)
            * hou.hmath.buildRotate((0.0, rot_y, float(rotate)), "xyz")
            * hou.hmath.buildTranslate(float(position[0]), float(position[1]), float(position[2]))
        )
        out_geo.transform(xform)
    else:
        out_geo = raw

    if out_geo.findPointAttrib("Cd") is None:
        out_geo.addAttrib(hou.attribType.Point, "Cd", (1.0, 1.0, 1.0))
    n_pts = len(out_geo.points())
    if n_pts > 0:
        col = np.asarray(color, dtype=np.float32)[:3]
        flat = np.tile(col, (n_pts, 1))
        out_geo.setPointFloatAttribValuesFromString("Cd", np.ascontiguousarray(flat).tobytes())
    return out_geo


def _build_scene_legend_geo(node, scene_bbox, title, units, vmin, vmax, palette, swatches):
    """Build a 3D scene legend (color bar or swatches + ticks + labels) positioned around scene_bbox."""
    lgeo = hou.Geometry()
    lgeo.addAttrib(hou.attribType.Point, "Cd", (1.0, 1.0, 1.0))
    grp = lgeo.createPrimGroup("ims_legend")

    sz = scene_bbox.sizevec()
    scale = float(node.evalParm("legend_scene_scale")) if node.parm("legend_scene_scale") else 1.0
    scale = max(0.2, min(4.0, scale))
    side = node.parm("legend_scene_side").evalAsString() if node.parm("legend_scene_side") else "right"
    flip_y = bool(node.evalParm("legend_scene_flip")) if node.parm("legend_scene_flip") else False
    off_parm = node.parmTuple("legend_scene_offset")
    ox, oy, oz = (tuple(float(v) for v in off_parm.eval()) if off_parm is not None else (0.0, 0.0, 0.0))

    text_col = tuple(float(c) for c in node.evalParmTuple("legend_text_color")) if node.parmTuple("legend_text_color") else (0.95, 0.95, 0.95)
    n_ticks = max(2, int(node.evalParm("legend_ticks"))) if node.parm("legend_ticks") else 5
    digits = int(node.evalParm("legend_digits")) if node.parm("legend_digits") else 2

    z0 = float(scene_bbox.center()[2])
    h = max(1e-3, float(sz[1])) * 0.75 * scale
    w = h * 0.10
    tick_len = h * 0.035
    gap = h * 0.025

    def _add_pt(pos, col):
        pt = lgeo.createPoint()
        pt.setPosition(hou.Vector3(pos))
        pt.setAttribValue("Cd", tuple(float(c) for c in col))
        return pt

    horizontal = (side in ("top", "bottom")) and not (palette == "categorical" and swatches)

    if palette == "categorical" and swatches:
        sw_size = h * 0.08
        step = sw_size * 1.65
        if side == "left":
            x0 = float(scene_bbox.minvec()[0]) - max(float(sz[0]) * 0.15, w * 1.5) - sw_size
            y0_base = float(scene_bbox.center()[1]) - 0.5 * h
            lbl_halign = "right"
            lbl_x = x0 - gap
        elif side == "top":
            x0 = float(scene_bbox.center()[0]) - 0.5 * sw_size
            y0_base = float(scene_bbox.maxvec()[1]) + max(float(sz[1]) * 0.12, sw_size * 1.5)
            lbl_halign = "left"
            lbl_x = x0 + sw_size + gap
        elif side == "bottom":
            x0 = float(scene_bbox.center()[0]) - 0.5 * sw_size
            y0_base = float(scene_bbox.minvec()[1]) - max(float(sz[1]) * 0.12, sw_size * 1.5) - h
            lbl_halign = "left"
            lbl_x = x0 + sw_size + gap
        else:  # right
            x0 = float(scene_bbox.maxvec()[0]) + max(float(sz[0]) * 0.15, w * 1.5)
            y0_base = float(scene_bbox.center()[1]) - 0.5 * h
            lbl_halign = "left"
            lbl_x = x0 + sw_size + gap

        top_y = y0_base + h - sw_size
        for i, sw in enumerate(swatches):
            sy = top_y - i * step
            scol = tuple(float(c) for c in sw.get("color", [0.8, 0.8, 0.8]))
            poly = lgeo.createPolygon()
            for pos in ((x0, sy, z0), (x0 + sw_size, sy, z0), (x0 + sw_size, sy + sw_size, z0), (x0, sy + sw_size, z0)):
                poly.addVertex(_add_pt(pos, scol))
            grp.add(poly)
            lbl_g = _font_geometry(
                sw.get("label", ""),
                sw_size * 0.72,
                lbl_halign,
                "center",
                (lbl_x, sy + 0.5 * sw_size, z0),
                text_col,
            )
            if len(lbl_g.prims()):
                p0 = len(lgeo.prims())
                lgeo.merge(lbl_g)
                grp.add(lgeo.prims()[p0:])

        full_title = f"{title} [{units}]" if (title and units) else (title or units)
        if full_title:
            title_g = _font_geometry(
                full_title,
                h * 0.06,
                "right" if side == "left" else "left",
                "bottom",
                (x0 + sw_size if side == "left" else x0, y0_base + h + h * 0.05, z0),
                text_col,
            )
            if len(title_g.prims()):
                p0 = len(lgeo.prims())
                lgeo.merge(title_g)
                grp.add(lgeo.prims()[p0:])

    elif horizontal:
        bar_len = max(1e-3, float(sz[0])) * 0.75 * scale
        bar_t = max(1e-3, bar_len * 0.065)
        h_tick = bar_t * 0.45
        h_gap = bar_t * 0.35
        x0 = float(scene_bbox.center()[0]) - 0.5 * bar_len
        if side == "top":
            y0_base = float(scene_bbox.maxvec()[1]) + max(float(sz[1]) * 0.14, bar_t * 1.8)
        else:
            y0_base = float(scene_bbox.minvec()[1]) - max(float(sz[1]) * 0.14, bar_t * 1.8) - bar_t

        segs = 40
        for i in range(segs):
            f0 = i / float(segs)
            f1 = (i + 1) / float(segs)
            c0 = sample_palette_rgb(f0, palette)
            c1 = sample_palette_rgb(f1, palette)
            xx0 = x0 + bar_len * f0
            xx1 = x0 + bar_len * f1
            poly = lgeo.createPolygon()
            for pos, col in (
                ((xx0, y0_base, z0), c0),
                ((xx1, y0_base, z0), c1),
                ((xx1, y0_base + bar_t, z0), c1),
                ((xx0, y0_base + bar_t, z0), c0),
            ):
                poly.addVertex(_add_pt(pos, col))
            grp.add(poly)

        label_sz = min(bar_len * 0.048, (bar_len * 0.55) / max(1, n_ticks - 1))
        for i in range(n_ticks):
            frac = i / float(n_ticks - 1)
            xx = x0 + bar_len * frac
            val = float(vmin) + frac * (float(vmax) - float(vmin))
            line = lgeo.createPolygon(is_closed=False)
            if side == "top":
                line.addVertex(_add_pt((xx, y0_base + bar_t, z0), text_col))
                line.addVertex(_add_pt((xx, y0_base + bar_t + h_tick, z0), text_col))
                lbl_y = y0_base + bar_t + h_tick + h_gap
                lbl_va = "bottom"
            else:
                line.addVertex(_add_pt((xx, y0_base, z0), text_col))
                line.addVertex(_add_pt((xx, y0_base - h_tick, z0), text_col))
                lbl_y = y0_base - h_tick - h_gap
                lbl_va = "top"
            grp.add(line)
            lbl_g = _font_geometry(
                format_legend_value(val, digits),
                label_sz,
                "center",
                lbl_va,
                (xx, lbl_y, z0),
                text_col,
            )
            if len(lbl_g.prims()):
                p0 = len(lgeo.prims())
                lgeo.merge(lbl_g)
                grp.add(lgeo.prims()[p0:])

        full_title = f"{title} [{units}]" if (title and units) else (title or units)
        if full_title:
            if side == "top":
                ty = y0_base + bar_t + h_tick + h_gap + label_sz * 1.45
                tva = "bottom"
            else:
                ty = y0_base - h_tick - h_gap - label_sz * 1.45
                tva = "top"
            title_g = _font_geometry(
                full_title,
                label_sz * 1.12,
                "center",
                tva,
                (x0 + 0.5 * bar_len, ty, z0),
                text_col,
            )
            if len(title_g.prims()):
                p0 = len(lgeo.prims())
                lgeo.merge(title_g)
                grp.add(lgeo.prims()[p0:])
    else:
        labels_left = (side == "left")
        if labels_left:
            x0 = float(scene_bbox.minvec()[0]) - max(float(sz[0]) * 0.15, w * 1.5) - w
        else:
            x0 = float(scene_bbox.maxvec()[0]) + max(float(sz[0]) * 0.15, w * 1.5)
        y0_base = float(scene_bbox.center()[1]) - 0.5 * h

        segs = 40
        for i in range(segs):
            f0 = i / float(segs)
            f1 = (i + 1) / float(segs)
            c0 = sample_palette_rgb(f0, palette)
            c1 = sample_palette_rgb(f1, palette)
            yy0 = y0_base + h * f0
            yy1 = y0_base + h * f1
            poly = lgeo.createPolygon()
            for pos, col in (
                ((x0, yy0, z0), c0),
                ((x0 + w, yy0, z0), c0),
                ((x0 + w, yy1, z0), c1),
                ((x0, yy1, z0), c1),
            ):
                poly.addVertex(_add_pt(pos, col))
            grp.add(poly)

        label_sz = min(h * 0.055, (h * 0.62) / max(1, n_ticks - 1))
        for i in range(n_ticks):
            frac = i / float(n_ticks - 1)
            yy = y0_base + h * frac
            val = float(vmin) + frac * (float(vmax) - float(vmin))
            line = lgeo.createPolygon(is_closed=False)
            if labels_left:
                line.addVertex(_add_pt((x0, yy, z0), text_col))
                line.addVertex(_add_pt((x0 - tick_len, yy, z0), text_col))
                lx = x0 - tick_len - gap
                ha = "right"
            else:
                line.addVertex(_add_pt((x0 + w, yy, z0), text_col))
                line.addVertex(_add_pt((x0 + w + tick_len, yy, z0), text_col))
                lx = x0 + w + tick_len + gap
                ha = "left"
            grp.add(line)
            lbl_g = _font_geometry(
                format_legend_value(val, digits),
                label_sz,
                ha,
                "center",
                (lx, yy, z0),
                text_col,
            )
            if len(lbl_g.prims()):
                p0 = len(lgeo.prims())
                lgeo.merge(lbl_g)
                grp.add(lgeo.prims()[p0:])

        full_title = f"{title} [{units}]" if (title and units) else (title or units)
        if full_title:
            title_g = _font_geometry(
                full_title,
                h * 0.06,
                "right" if labels_left else "left",
                "bottom",
                (x0 + w if labels_left else x0, y0_base + h + h * 0.05, z0),
                text_col,
            )
            if len(title_g.prims()):
                p0 = len(lgeo.prims())
                lgeo.merge(title_g)
                grp.add(lgeo.prims()[p0:])

    # Optional 180-degree Y-flip around the legend's own center for back-to-front viewing
    if flip_y and len(lgeo.points()) > 0:
        lbb = lgeo.boundingBox()
        lc = lbb.center()
        flip_xf = (
            hou.hmath.buildTranslate(-lc[0], -lc[1], -lc[2])
            * hou.hmath.buildRotate((0.0, 180.0, 0.0), "xyz")
            * hou.hmath.buildTranslate(lc[0], lc[1], lc[2])
        )
        lgeo.transform(flip_xf)

    # Apply user XYZ offset relative to scene geometry
    if (ox != 0.0 or oy != 0.0 or oz != 0.0) and len(lgeo.points()) > 0:
        lgeo.transform(hou.hmath.buildTranslate(ox, oy, oz))

    return lgeo


def append_scene_overlays(node, geo):
    """Append 3D scene legend and/or 3D scene labels based on Visualize overlay parms."""
    if geo is None or len(geo.points()) == 0:
        return

    bbox = geo.boundingBox()
    sz = bbox.sizevec()
    base_h = max(1e-3, float(sz[1]))

    show_leg = bool(node.evalParm("show_legend")) if node.parm("show_legend") else True
    if show_leg:
        active = int(geo.attribValue("ims_legend_active")) if geo.findGlobalAttrib("ims_legend_active") else 0
        if active:
            title = str(geo.attribValue("ims_legend_title")) if geo.findGlobalAttrib("ims_legend_title") else ""
            units = str(geo.attribValue("ims_legend_units")) if geo.findGlobalAttrib("ims_legend_units") else ""
            vmin = float(geo.attribValue("ims_legend_vmin")) if geo.findGlobalAttrib("ims_legend_vmin") else 0.0
            vmax = float(geo.attribValue("ims_legend_vmax")) if geo.findGlobalAttrib("ims_legend_vmax") else 1.0
            palette = str(geo.attribValue("ims_legend_palette")) if geo.findGlobalAttrib("ims_legend_palette") else "sequential"
            sw_raw = str(geo.attribValue("ims_legend_swatch_json")) if geo.findGlobalAttrib("ims_legend_swatch_json") else "[]"
            try:
                swatches = json.loads(sw_raw)
            except Exception:
                swatches = []
            lgeo = _build_scene_legend_geo(node, bbox, title, units, vmin, vmax, palette, swatches)
            if len(lgeo.prims()):
                geo.merge(lgeo)

    show_lbl = bool(node.evalParm("show_labels")) if node.parm("show_labels") else True
    if show_lbl:
        raw = str(geo.attribValue("ims_labels_json")) if geo.findGlobalAttrib("ims_labels_json") else "[]"
        try:
            anchors = json.loads(raw)
        except Exception:
            anchors = []
        if anchors:
            scale_mult = float(node.evalParm("label_size")) if node.parm("label_size") else 1.0
            fsize = base_h * 0.045 * max(0.25, scale_mult)
            lbl_flip = bool(node.evalParm("label_scene_flip")) if node.parm("label_scene_flip") else False
            lbl_anc = node.parm("label_anchor").evalAsString() if node.parm("label_anchor") else "above"
            if lbl_anc == "below":
                ha, va = "center", "top"
            elif lbl_anc == "left":
                ha, va = ("left" if lbl_flip else "right"), "center"
            elif lbl_anc == "right":
                ha, va = ("right" if lbl_flip else "left"), "center"
            elif lbl_anc == "center":
                ha, va = "center", "center"
            else:
                ha, va = "center", "bottom"

            lbl_grp = geo.findPrimGroup("ims_labels") or geo.createPrimGroup("ims_labels")
            for item in anchors:
                txt = str(item.get("text", "")).strip()
                pos = item.get("pos")
                if not txt or not pos or len(pos) != 3:
                    continue
                col = item.get("color", [0.96, 0.96, 0.96])
                tg = _font_geometry(txt, fsize, ha, va, pos, col, flip_y=lbl_flip)
                if len(tg.prims()):
                    p0 = len(geo.prims())
                    geo.merge(tg)
                    lbl_grp.add(geo.prims()[p0:])
