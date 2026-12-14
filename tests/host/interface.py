"""Exercise the actual packaged controls, wired geometry and output safety in hython."""

import csv
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path

import hou
import numpy as np


def require(value, what):
    if not value:
        raise AssertionError(what)


def rejects(fn, text=""):
    try:
        fn()
    except (hou.NodeError, ValueError) as exc:
        require(text in str(exc), str(exc))
        return
    raise AssertionError("Expected rejection " + text)


def check_interface(node, builder):
    api = node.hdaModule()
    actual = node.type().definition().parmTemplateGroup()
    expected = builder._build_parm_template_group()
    count = 0
    for parm in expected.entriesWithoutFolders():
        key = parm.name()
        if parm.type() == hou.parmTemplateType.Separator:
            continue
        loaded = actual.find(key)
        require(loaded is not None and loaded.type() == parm.type(), key)
        require(loaded.isHidden() == parm.isHidden(), "Visibility mismatch " + key)
        require(loaded.help() == parm.help(), "Tooltip mismatch " + key)
        if parm.type() == hou.parmTemplateType.Menu:
            require(loaded.menuItems() == parm.menuItems(), key + " menu")
            require(loaded.menuLabels() == parm.menuLabels(), key + " labels")
        if parm.scriptCallback():
            require(loaded.scriptCallback() == parm.scriptCallback(), key + " callback")
        for code in (loaded.scriptCallback(), loaded.tags().get("script_action", "")):
            for method in re.findall(r'(?:phm|hdaModule)\(\)\.(\w+)\(', code):
                require(callable(getattr(api, method, None)), "Missing callback " + method)
        count += 1
    for name, expected_code in [("ims_cook", builder.INTERNAL_COOK_SCRIPT)] + [
            ("ims_aux_" + suffix, builder._aux_cook_script(slot))
            for slot, suffix in enumerate(("template", "deformed", "subject"), 1)]:
        require(node.node(name).parm("python").unexpandedString() == expected_code, "Internal SOP drift " + name)
    for name in ("clear_btn", "lm_import_btn"):
        require(node.parm(name) is None, name + " still exposed")
    for name in ("multi_part_mode", "geom_type", "curve_n_samples", "curve_closed",
                 "part_attrib", "multi_part_invert_procrustes", "extra_cli_args"):
        require(actual.find(name).isHidden(), name + " still exposed")
    for key, value in (("geom_type", "curve"), ("multi_part_mode", 1), ("extra_cli_args", "--output elsewhere")):
        node.parm(key).set(value)
        rejects(lambda: api.run_solver({"node": node}), "unsupported")
        node.parm("surface_reset_btn").pressButton()
        require(not api._legacy_surface_options(node), "Legacy options were not reset")
    for mode in ("pairwise", "atlas", "project"):
        node.parm("mode").set(mode)
        for init in ("closest", "auto"):
            node.parm("init_mode").set(init)
            node.updateParmStates()
            require(node.parm("supplement_auto_anchors").isHidden() == (init != "auto"),
                    "Supplementary anchor visibility in " + mode)
        for res in ("dense", "auto", "coarse_to_fine"):
            node.parm("solver_res_mode").set(res)
            node.parm("band_rings").set(3)
            node.updateParmStates()
            flags = api._common_solver_flags(node, mode)
            dense = mode == "pairwise" and res == "dense"
            require(node.parm("solver_res_mode").isHidden() == (mode != "pairwise"), "Resolution visibility")
            for name, flag in (("band_rings", "--band-rings"), ("coarse_target", "--coarse-target")):
                require(node.parm(name).isHidden() == dense, name + " visibility")
                require((flag in flags) != dense, "Missing or ignored " + flag)
            require(("--dense" in flags) == dense, "Dense mode mismatch")
    node.parm("solver_res_mode").set("auto")
    node.parm("band_rings").set(0)
    print("Packaged controls and callbacks checked", count, flush=True)


def check_permutations(api):
    # Rigid rotation must leave a seeded permutation of XYZ vectors unchanged in score space.
    rng = np.random.default_rng(21)
    modes = rng.normal(size=(4, 20, 3))
    ssm = dict(nSubjects=5, nModes=4, nVertices=20, shapeSpace=False, modes=modes,
               pcScores=rng.normal(size=(5, 4)), explained=np.ones(4) / 4.)
    a = api.run_parallel_analysis_mc(ssm, n_trials=50, seed=17)
    ssm["modes"] = modes @ np.linalg.qr(rng.normal(size=(3, 3)))[0]
    b = api.run_parallel_analysis_mc(ssm, n_trials=50, seed=17)
    for key in ("mean_pct", "p95_pct"):
        np.testing.assert_allclose(a[key], b[key], atol=1e-4, rtol=0.)
    del ssm["pcScores"]
    rejects(lambda: api.run_parallel_analysis_mc(ssm, n_trials=10), "scores")
    print("Seeded XYZ permutation rotation check passed", flush=True)


def wire(node, paths, work):
    api = node.hdaModule()
    for i, path in enumerate(paths):
        mesh = api.read_surface_mesh(str(path))
        geo = hou.Geometry()
        api.populate_geo_from_mesh(geo, mesh["points"], mesh["faces"])
        dest = work / (path.stem + ".bgeo.sc")
        geo.saveToFile(str(dest))
        source = node.parent().createNode("file", "sample_" + path.stem)
        source.parm("file").set(str(dest))
        node.setInput(i, source)


def exercise(builder, binary, work, fix):
    node = hou.node("/obj").createNode("geo").createNode(builder.NODE_TYPE_NAME)
    api = node.hdaModule()
    args = {"node": node}
    for k, v in dict(background=0, work_dir=str(work / "wired"), matcher_bin=str(binary),
                     threads=2, show_legend=0, show_labels=0, show_landmarks=0, mc_trials=20).items():
        node.parm(k).set(v)
    check_interface(node, builder)
    check_permutations(api)
    sentinel = work / "wired" / "cohort_inputs" / "keep.txt"
    sentinel.parent.mkdir(parents=True, exist_ok=True)
    sentinel.write_text("unrelated")

    def solve(mode):
        node.parm("mode").set(mode)
        api.run_solver(args)
        require(node.evalParm("status").startswith(("PASS", "WARN")), node.evalParm("qa_report"))
        return Path(api._mode_output_dir(node, mode))

    def verify_cook(points=None):
        node.cook(force=True)
        require(not node.errors(), node.errors())
        count = len(node.geometry().points())
        require(count > 0 if points is None else count == points, (node.evalParm("status"), count))

    node.parm("mode").set("pairwise")
    lobe = [fix / "lobe" / (side + ".vtk") for side in "AB"]
    wire(node, lobe, work)
    pins = [p.with_suffix(".pinned").read_text().split() for p in lobe]
    node.parm("num_landmarks").set(len(pins[0]))
    for i, (a, b) in enumerate(zip(*pins), 1):
        node.parm("lm_a" + str(i)).set(a)
        node.parm("lm_b" + str(i)).set(b)
    for invalid in ("", "1 2", "999999"):
        node.parm("lm_b1").set(invalid)
        rejects(lambda: api.run_solver(args))
        verify_cook(0)
    node.parm("lm_b1").set(pins[1][0])
    node.parm("lm_file_a").set(str(lobe[0].with_suffix(".pinned")))
    rejects(lambda: api.run_solver(args))
    node.parm("lm_file_a").set("")
    node.parm("morph_mode").set("linear")
    pair = solve("pairwise")
    require((pair / "metrics.json").exists(), "Missing wired metrics")
    for view in ("morph", "mapped_a", "mapped_b", "correspondence_qa"):
        node.parm("pairwise_view").set(view)
        node.parm("pairwise_color").set("surface_error_mm")
        verify_cook()
    node.parm("pairwise_view").set("morph")
    node.parm("morph_mode").set("arap")
    rejects(lambda: api._cook_pairwise(node, hou.Geometry()), "ARAP")
    node.parm("autoload").set(0)
    pair2 = solve("pairwise")
    require(pair != pair2 and pair.exists(), "Pairwise input overwrite")
    verify_cook(0)
    api.reload_result(args)
    verify_cook(162)
    node.parm("autoload").set(1)
    node.parm("morph_mode").set("linear")
    node.parm("matcher_bin").set("/usr/bin/true")
    rejects(lambda: api.run_solver(args), "compatible")
    verify_cook(0)
    old = os.environ.get("IMS_MATCHER_BIN")
    try:
        os.environ["IMS_MATCHER_BIN"] = "/usr/bin/false"
        node.parm("default_matcher_btn").pressButton()
        require(node.evalParm("matcher_bin") == "/usr/bin/true", "Failed probe cleared saved path")
        os.environ["IMS_MATCHER_BIN"] = str(binary)
        node.parm("run_btn").pressButton()
        require("Use Default Matcher" in node.evalParm("qa_report"), "Missing stale path guidance")
        require("Incompatible Matcher Binary" in node.evalParm("status"), "Missing preflight status")
        require(node.evalParm("matcher_bin") == "/usr/bin/true", "Silently switched solvers")
        node.parm("default_matcher_btn").pressButton()
        require(not node.evalParm("matcher_bin") and api._binary_path(node) == str(binary),
                "Compatible default did not clear stale path")
    finally:
        if old is None:
            os.environ.pop("IMS_MATCHER_BIN", None)
        else:
            os.environ["IMS_MATCHER_BIN"] = old
        node.parm("matcher_bin").set(str(binary))
    print("Saved matcher path and explicit recovery to a verified default passed", flush=True)
    print("Wired pair, both mapped views, QA, invalid picks and stale display checked", flush=True)

    node.parm("mode").set("atlas")
    train = sorted((fix / "train").glob("*.vtk"))
    wire(node, train, work)
    node.parm("atlas_template").set("0")
    pins = [p.with_suffix(".pinned").read_text().split() for p in train]
    node.parm("atlas_num_lm_groups").set(len(pins[0]))
    api.sync_atlas_landmark_subjects(args)
    for i, group in enumerate(zip(*pins), 1):
        for j, pt in enumerate(group, 1):
            node.parm(f"atlas_lm_pt_{i}_{j}").set(pt)
    node.parm("atlas_lm_pt_1_2").set("")
    rejects(lambda: api.run_solver(args))
    node.parm("atlas_lm_pt_1_2").set(pins[1][0])
    atlas = solve("atlas")
    node.parm("show_landmarks").set(1)
    verify_cook(420)
    node.parm("show_landmarks").set(0)
    verify_cook(384)
    for suffix in ("template", "deformed", "subject"):
        aux = node.node("ims_aux_" + suffix)
        aux.cook(force=True)
        require(not aux.errors() and len(aux.geometry().points()) > 0, (suffix, aux.errors()))
    require(sentinel.read_text() == "unrelated", "Shared folder changed")
    require(len(list((atlas / "cohort_inputs").glob("*.obj"))) == 3, "Shared staging")
    model = api.load_ssm_model(str(atlas))
    api.export_cohort_qa_button(args)
    with (atlas / "qa_export/cohort_qa_summary.csv").open() as stream:
        exported = list(csv.DictReader(stream))
    source = json.loads((atlas / "atlas_report.json").read_text())
    require([row["solver_verdict"] for row in exported] ==
            [row["qa"]["status"] for row in source["subjects"]], "Incorrect exported verdict")
    for view in ("template", "subject_morph", "correspondence_qa", "pca_recon", "pca"):
        node.parm("atlas_view").set(view)
        verify_cook()
    session = atlas / "ssm_session.json"
    digest = hashlib.sha256(session.read_bytes()).digest()
    node.parm("atlas_model_dir").set(str(atlas))
    rejects(lambda: api.run_solver(args), "Clear Atlas Model Dir")
    verify_cook(0)
    require(hashlib.sha256(session.read_bytes()).digest() == digest, "Previous session changed")
    api.load_ssm_button(args)
    verify_cook(384)
    node.parm("gs_source").set("table")
    node.parm("gs_num_subjects").set(3)
    for i, name in enumerate(model["subjectNames"], 1):
        node.parm(f"gs_subj_name{i}").set(name)
        node.parm(f"gs_subj_id{i}").set(str(i))
    api.run_ssm_validation_button(args)
    require("3 participants" in node.evalParm("ssm_summary"), node.evalParm("status"))
    node.parm("gs_subj_id2").set("")
    api.run_ssm_validation_button(args)
    require(node.evalParm("status").startswith("SSM validation failed"), "Missing ID allowed")
    print("Wired atlas, session reload, folder safety and participant checks passed", flush=True)

    named = work / "Follow up 1.vtk"
    shutil.copyfile(fix / "heldout/subject3.vtk", named)
    node.parm("project_mesh_file").set(str(named))
    node.parm("project_subject_lm").set(str(fix / "heldout/subject3.pinned"))
    out = solve("project")
    report = json.loads((out / "Follow_up_1_projection.json").read_text())
    require(report["modelIdentity"] == model["modelIdentity"], "Wrong projection model")
    verify_cook(384)
    print("Projection with spaces passed", flush=True)

    # Exercise the subprocess and polling path without a graphical event loop.
    # Use the same matcher and the same output checks as the foreground path.
    def start_job(cancel=False):
        api._surface_state(node, "project", "pending")
        dest = api._begin_surface_run(node, "project")
        node.parm("supplement_auto_anchors").set(1)
        for init in ("closest", "auto"):
            node.parm("init_mode").set(init)
            flags, _, _ = api._build_project_command(node, str(binary))
            require(("--supplement-auto-anchors" in flags) == (init == "auto"),
                    "Projection anchor option ignored or applied to a non-auto initialization")
        node.parm("supplement_auto_anchors").set(0)
        cmd, _, report = api._build_project_command(node, str(binary))
        require("--supplement-auto-anchors" not in cmd, "Unexpected auto-anchors")
        log = api._log_path(node, "project")
        job = dict(node=node, mode="project", start=time.monotonic(), log=log,
                   report=report, out_dir=dest)
        if cancel:
            cmd = ["/bin/sleep", "20"]
        with open(log, "w") as handle:
            api._launch_background(job, cmd, {"stdout": handle, "stderr": handle, "cwd": str(work)})
        return job["proc"]

    proc = start_job()
    node.setName("renamed_during_projection", unique_name=True)
    verify_cook(0)
    proc.wait(timeout=90)
    api._poll_procs()
    verify_cook(384)
    proc = start_job(cancel=True)
    node.setName("renamed_before_cancel", unique_name=True)
    api.cancel_solver(args)
    require("Waiting" in node.evalParm("status"), "Cancellation reported too early")
    proc.wait(timeout=10)
    api._poll_procs()
    require(node.evalParm("status") == "Cancelled.", "Cancellation not confirmed")
    verify_cook(0)
    print("Manual background polling, node rename and cancellation checked", flush=True)
