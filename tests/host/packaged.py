"""Check the shipped definition in a fresh hython process, without rebuilding it."""

import hashlib
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

import hou
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "houdini_hda"
FIX = ROOT / "tests/blender_validation/fixtures"


def check(value, description):
    if not value:
        raise AssertionError(description)


def saved_outputs(builder, accepted, diagnostic, work):
    """Exercise actual downstream SOPs without the solving node's in-memory state."""
    for folder, valid in ((accepted, True), (diagnostic, False)):
        parent = hou.node("/obj").createNode("geo")
        node = parent.createNode(builder.NODE_TYPE_NAME)
        for name, value in dict(mode="atlas", atlas_model_dir=str(folder), atlas_view="template",
                                show_legend=0, show_landmarks=0, show_labels=0).items():
            node.parm(name).set(value)
        for port in (1, 0, 2, 3):
            sink = parent.createNode("null")
            sink.setInput(0, node, port)
            try:
                sink.cook(force=True)
                geo = sink.geometry()
                count = len(geo.points()) if geo is not None else 0
            except hou.OperationFailed:
                if valid:
                    raise
                count = 0
            check(count == (384 if valid else 0), f"Unexpected points at port {port} for {folder}: {count}")

    # A same-size file replacement retaining mtime must invalidate a warm cache, too.
    copied = shutil.copytree(accepted, work / "mixed")
    api = node.hdaModule()
    session = copied / "ssm_session.json"
    node.parm("atlas_model_dir").set(str(session))
    check(Path(api._atlas_dir_for_node(node)) == copied, "Copied session selected its original directory")
    record = json.loads(session.read_bytes())
    record["modelIdentity"]["sha256"] = "0" * 64
    session.write_text(json.dumps(record))
    try:
        api.load_ssm_button({"node": node})
    except hou.NodeError as exc:
        check("another model" in str(exc), str(exc))
    else:
        raise AssertionError("Restored stale PCA settings")
    api._cached_ssm(node, str(copied))
    old = copied / "subjects/subject0_resampled.vtk"
    new = copied / "subjects/subject1_resampled.vtk"
    st = old.stat()
    shutil.copyfile(new, old)
    os.utime(old, ns=(st.st_atime_ns, st.st_mtime_ns))
    try:
        api._cached_ssm(node, str(copied))
    except ValueError as exc:
        check("differ" in str(exc), str(exc))
    else:
        raise AssertionError("HDA accepted changed resampling after cache hit")
    print("Fresh-node saved outputs, diagnostic rejection and cache invalidation passed", flush=True)


def fixed_template(node, api, solve, success):
    node.parm("atlas_template").set("subject1.vtk")
    node.parm("atlas_template_mode").set("fixed")
    node.parm("show_landmarks").set(0)
    node.parm("atlas_subject_idx").set(0)
    folder = solve("atlas", success)
    model = api.load_ssm_model(str(folder))
    report = model["registrationReport"]
    check(report["fixedTemplate"] and report["initialTemplateName"] == "subject1", "Wrong fixed template")
    tmpl = api.read_surface_mesh(str(folder / "atlas_template.vtk"))
    subj = api.read_surface_mesh(str(folder / "subjects/subject0_resampled.vtk"))
    check(np.linalg.norm(tmpl["points"] - model["meanShape"]) > 0.01, "Trivial mean control")
    for view, t, expected in (("template", 0, tmpl["points"]), ("subject_morph", 0, model["meanShape"]),
                              ("subject_morph", 1, subj["points"])):
        node.parm("atlas_view").set(view)
        node.parm("atlas_morph_t").set(t)
        node.cook(force=True)
        check(not node.errors(), node.errors())
        coords = np.array(node.geometry().pointFloatAttribValues("P")).reshape(-1, 3)
        np.testing.assert_allclose(coords, expected, atol=5e-6, rtol=0)
    geo = hou.Geometry()
    api.cook_aux(node, geo, 2)
    measured = np.array(geo.pointFloatAttribValues("displacement_mm"))
    np.testing.assert_allclose(measured, subj["scalars"]["displacement_mm"], atol=5e-6, rtol=0)
    print("Fixed template, fitted mean, morph endpoints and solver displacement agree", flush=True)
    node.parm("atlas_template").set("0")
    node.parm("atlas_template_mode").set("initial")
    node.parm("atlas_view").set("pca")


def exercise(binary, work):
    check(not hou.isUIAvailable(), "Use an isolated hython process")
    check(not (work / "solve").exists(), "Choose a new test folder")
    spec = importlib.util.spec_from_file_location("ims_builder", SOURCE / "build_hda.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    asset = Path(builder.HDA_FILE)
    hou.hda.installFile(str(asset))
    node = hou.node("/obj").createNode("geo").createNode(builder.NODE_TYPE_NAME)
    definition = node.type().definition()
    check(Path(definition.libraryFilePath()).resolve() == asset, "Unexpected asset")
    check(definition.sections()["PythonModule"].contents() == builder._assemble_python_module(),
          "Embedded code differs from source")
    for section in definition.sections().values():
        check("/Users/" not in section.contents(), "Host-specific path in " + section.name())
    api = node.hdaModule()
    print("Host", hou.applicationVersionString(), "asset", hashlib.sha256(asset.read_bytes()).hexdigest(), flush=True)
    check(not node.evalParm("matcher_bin"), "Hard-coded executable")
    try:
        api._check_matcher("/usr/bin/true")
    except hou.NodeError:
        pass
    else:
        raise AssertionError("Accepted unrelated executable")
    node.parm("matcher_bin").set(str(binary))
    node.parm("work_dir").set(str(work / "solve"))
    node.parm("background").set(0)
    node.parm("threads").set(2)
    node.parm("autoload").set(1)

    def solve(mode, expected):
        node.parm("mode").set(mode)
        api.run_solver({"node": node})
        status = node.evalParm("status")
        print(mode, status, flush=True)
        check(status.startswith(expected), node.evalParm("qa_report"))
        return Path(api._mode_output_dir(node, mode))

    for side in ("A", "B"):
        node.parm("mesh_" + side.lower() + "_file").set(str(FIX / "lobe" / (side + ".vtk")))
        node.parm("lm_file_" + side.lower()).set(str(FIX / "lobe" / (side + ".pinned")))
    success = ("PASS", "WARN")
    node.parm("lm_file_b").set("")
    try:
        api._build_pairwise_command(node, str(binary))
    except hou.NodeError as exc:
        check("both pairwise" in str(exc), str(exc))
    else:
        raise AssertionError("Incomplete pair of landmark files was silently ignored")
    node.parm("lm_file_b").set(str(FIX / "lobe/B.pinned"))
    pair = solve("pairwise", success)
    check((pair/"metrics.json").is_file(), "No metrics")
    check(api._cook_pairwise(node, hou.Geometry()), "Pairwise load")

    node.parm("cohort_source").set("folder")
    node.parm("cohort_path").set(str(FIX / "train"))
    node.parm("atlas_template").set("0")
    node.parm("atlas_iters").set(2)
    atlas = solve("atlas", success)
    model = api.load_ssm_model(str(atlas))
    check(model["nSubjects"] == 3 and model["nVertices"] == 384, "Unexpected model")
    check(api._cook_atlas(node, hou.Geometry()), "Atlas load")
    node.parm("project_mesh_file").set(str(FIX / "heldout/subject3.vtk"))
    node.parm("project_subject_lm").set(str(FIX / "heldout/subject3.pinned"))
    projection = solve("project", success)
    report = projection / "subject3_projection.json"
    raw = report.read_bytes()
    check(json.loads(raw)["modelIdentity"] == model["modelIdentity"], "Wrong model")
    geo = hou.Geometry()
    check(api._cook_project(node, geo) and len(geo.points()) == 384, "Projection load")
    # The viewport legend and labels add primitives to Output 0. Check the
    # actual projected mesh with these display options switched off.
    node.parm("show_legend").set(0)
    node.parm("show_labels").set(0)
    node.cook(force=True)
    check(not node.errors(), node.errors())
    check(len(node.geometry().points()) == 384, "Internal projection SOP cook")
    # Exercise the embedded classifier with a known, one-dimensional decision rule.
    # The two group distributions below are a test fixture only.
    classifier_path = atlas / "group_stats_export/group_classifier.json"
    classifier_path.parent.mkdir(exist_ok=True)
    classifier = {
        "schema": "ims-group-classifier-v2", "modelIdentity": model["modelIdentity"],
        "k_modes": 1, "level_a": "A", "level_b": "B", "w_unit": [1.0], "threshold": 0.0,
        "lda_proj": {k: {"mean": m, "sd": 1.0, "scores": [m]} for k, m in [("A", -1), ("B", 1)]},
        "pc_groups": {k: {"mean": [m], "cov_inv": [[1.0]]} for k, m in [("A", -1), ("B", 1)]},
    }
    classifier_path.write_text(json.dumps(classifier))
    classified = hou.Geometry()
    check(api._cook_project(node, classified), "Classification cook failed")
    expected = "B" if json.loads(raw)["pcScoresMM"][0] >= 0 else "A"
    check(classified.attribValue("cls_predicted_class") == expected, "Wrong classification")
    repeat = solve("project", success)
    check(projection != repeat and report.read_bytes() == raw, "Reused projection output")
    check((repeat / report.name).exists(), "Missing second projection")
    node.parm("atlas_space").set("form")
    second = solve("atlas", success)
    other = api.load_ssm_model(str(second))["modelIdentity"]
    check(second != atlas and other["nModes"] == model["nModes"], "Expected equal rank")
    check(other["sha256"] != model["modelIdentity"]["sha256"], "Expected different fitted models")
    classifier["modelIdentity"] = other
    classifier_path.write_text(json.dumps(classifier))
    node.parm("mode").set("project")
    try:
        api._cook_project(node, hou.Geometry())
    except hou.NodeError as exc:
        check("identities" in str(exc), str(exc))
    else:
        raise AssertionError("Accepted a classifier from the wrong model")
    print("Correct classifier accepted, equal-rank mismatch rejected", flush=True)
    fixed_template(node, api, solve, success)
    node.parm("max_iters").set(1)
    failed = solve("project", "QA FAIL")
    check(not (failed / report.name).exists(), "Rejected projection was published")
    check(not api._cook_project(node, hou.Geometry()), "Stale projection displayed")
    rejected = solve("atlas", "QA FAIL")
    check(not (rejected / "atlas_report.json").exists(), "Rejected atlas published")
    node.parm("allow_incomplete").set(1)
    diagnostic = solve("atlas", "DIAGNOSTIC ONLY")
    try:
        api.load_ssm_model(str(diagnostic))
    except ValueError:
        pass
    else:
        raise AssertionError("Diagnostic atlas loaded for analysis")
    saved_outputs(builder, atlas, diagnostic, work)
    spec = importlib.util.spec_from_file_location("ims_interface", Path(__file__).with_name("interface.py"))
    interface = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(interface)
    interface.exercise(builder, binary, work, FIX)
    print("Packaged HDA controls passed", flush=True)


if __name__ == "__main__":
    exercise(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
