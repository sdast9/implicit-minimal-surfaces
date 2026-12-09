"""Build script for Sop: stevenabramowitch::dev::ImplicitMinimalSurfaces::1.0 (.hdanc).

Run inside Houdini (or hython):
    exec(open("/Users/stevenabramowitch/Downloads/deformetrica_alt/houdini_hda/build_hda.py").read())

Creates:
    /Users/stevenabramowitch/Downloads/deformetrica_alt/houdini_hda/
        sop_stevenabramowitch.dev.ImplicitMinimalSurfaces.1.0.hdanc
"""

import os
import hou

SCRIPT_DIR = "/Users/stevenabramowitch/Downloads/deformetrica_alt/houdini_hda"
SRC_DIR = os.path.join(SCRIPT_DIR, "src")
HDA_FILE = os.path.join(
    SCRIPT_DIR,
    "sop_stevenabramowitch.dev.ImplicitMinimalSurfaces.1.0.hdanc",
)
NODE_TYPE_NAME = "stevenabramowitch::dev::ImplicitMinimalSurfaces::1.0"
NODE_LABEL = "Implicit Minimal Surfaces (Dev)"
DEFAULT_BINARY = (
    "/Users/stevenabramowitch/Downloads/deformetrica_alt/"
    "implicit-minimal-surfaces/build/bin/implicit-minimal-matcher"
)


def _assemble_python_module():
    order = ["ims_io.py", "ims_topology.py", "ims_stats_core.py", "ims_group_stats.py", "ims_runner.py", "ims_cook.py"]
    parts = [
        '"""Bundled PythonModule for stevenabramowitch::dev::ImplicitMinimalSurfaces::1.0."""\n'
    ]
    for fname in order:
        fpath = os.path.join(SRC_DIR, fname)
        with open(fpath, "r", encoding="utf-8") as f:
            code = f.read()
        parts.append(f"\n# ==================== {fname} ====================\n")
        parts.append(code)
    return "\n".join(parts)


INTERNAL_COOK_SCRIPT = '''"""Internal Python SOP cook delegating to parent HDA PythonModule."""
node = hou.pwd()
parent = node.parent()
geo = node.geometry()

# Touch reactive parameters so Houdini tracks cook dependencies on sliders/menus
for _pname in (
    "mode", "result_version", "passthrough",
    "pairwise_view", "pairwise_color", "morph_driver", "morph_start_frame",
    "morph_t", "morph_mode",
    "morph_procrustes", "morph_align_scale",
    "show_landmarks", "num_landmarks", "show_boundary_loops",
    "atlas_view", "atlas_color", "atlas_model_dir",
    "pca_mode_1", "pca_mode_2", "pca_mode_3",
    "pca_mode_4", "pca_mode_5", "pca_mode_6",
    "atlas_subject_driver", "atlas_start_frame",
    "atlas_subject_idx", "atlas_morph_t",
    "atlas_qa_display", "atlas_qa_color", "atlas_qa_color_scale",
    "atlas_qa_color_max", "atlas_qa_pattern_freq", "atlas_qa_subject_alpha",
    "atlas_pca_k", "atlas_pca_recon_layout",
    "gs_target_field", "gs_map_layout", "gs_map_color",
    "gs_morph_mode", "gs_morph_t", "gs_morph_exag",
    "project_color_residual",
):
    _p = parent.parm(_pname)
    if _p is not None:
        _p.eval()

# Mark node time-dependent when driving pairwise morph or atlas subject via timeline
_mode = parent.parm("mode").evalAsString()
if (
    _mode == "pairwise"
    and parent.parm("pairwise_view").evalAsString() == "morph"
    and parent.parm("morph_driver") is not None
    and parent.parm("morph_driver").evalAsString() == "timeline"
):
    hou.frame()
elif (
    _mode == "atlas"
    and parent.parm("atlas_view").evalAsString() in ("correspondence_qa", "subject_morph", "pca_recon")
    and parent.parm("atlas_subject_driver") is not None
    and parent.parm("atlas_subject_driver").evalAsString() == "timeline"
):
    hou.frame()

try:
    parent.hdaModule().cook(parent, geo)
except hou.Error:
    raise
except Exception as exc:
    raise hou.NodeError(f"ImplicitMinimalSurfaces cook error: {exc}")
'''


def _aux_cook_script(slot):
    return f'''"""Internal auxiliary Python SOP for Output {slot}."""
node = hou.pwd()
parent = node.parent()
geo = node.geometry()

for _pname in (
    "mode", "result_version", "passthrough",
    "atlas_model_dir", "atlas_subject_driver", "atlas_start_frame",
    "atlas_subject_idx", "atlas_qa_color", "atlas_qa_color_scale",
    "atlas_qa_color_max", "atlas_qa_pattern_freq", "atlas_pca_k",
):
    _p = parent.parm(_pname)
    if _p is not None:
        _p.eval()

if (
    parent.parm("mode").evalAsString() == "atlas"
    and parent.parm("atlas_subject_driver") is not None
    and parent.parm("atlas_subject_driver").evalAsString() == "timeline"
):
    hou.frame()

try:
    parent.hdaModule().cook_aux(parent, geo, {slot})
except hou.Error:
    raise
except Exception as exc:
    raise hou.NodeError(f"ImplicitMinimalSurfaces aux output {slot} error: {{exc}}")
'''


def _select_action_script(input_index):
    return (
        "import soputils\n"
        "node = kwargs['node']\n"
        "idx = kwargs.get('script_multiparm_index', '')\n"
        "lm_type_parm = node.parm('lm_type' + str(idx))\n"
        "is_curve = (lm_type_parm is not None and lm_type_parm.evalAsString() == 'curve')\n"
        "kwargs['geometrytype'] = (hou.geometryType.Points,)\n"
        f"kwargs['inputindex'] = {input_index}\n"
        "kwargs['ordered'] = is_curve\n"
        "soputils.selectGroupParm(kwargs)\n"
    )


def _build_parm_template_group():
    ptg = hou.ParmTemplateGroup()

    def _btn(name, label, cb, join=False):
        t = hou.ButtonParmTemplate(name, label, script_callback=cb,
                                   script_callback_language=hou.scriptLanguage.Python)
        t.setJoinWithNext(join)
        return t

    # =========================================================================
    # Tab 1: Run
    # =========================================================================
    tab_run = hou.FolderParmTemplate("tab_run", "Run", folder_type=hou.folderType.Tabs)

    p_mode = hou.MenuParmTemplate(
        "mode", "Mode",
        menu_items=("pairwise", "atlas", "project"),
        menu_labels=("Pairwise Matching", "Cohort Atlas & SSM", "Out-of-Sample Projection"),
        default_value=0,
    )
    tab_run.addParmTemplate(p_mode)

    p_bin = hou.StringParmTemplate(
        "matcher_bin", "Matcher Binary", 1,
        default_value=(DEFAULT_BINARY,),
        string_type=hou.stringParmType.FileReference,
        file_type=hou.fileType.Any,
    )
    tab_run.addParmTemplate(p_bin)

    p_wdir = hou.StringParmTemplate(
        "work_dir", "Work Folder", 1,
        default_value=("",),
        string_type=hou.stringParmType.FileReference,
        file_type=hou.fileType.Directory,
    )
    tab_run.addParmTemplate(p_wdir)

    tab_run.addParmTemplate(hou.SeparatorParmTemplate("sep_run1"))
    tab_run.addParmTemplate(_btn("run_btn", "Run Solver", "hou.phm().run_solver(kwargs)", join=True))
    tab_run.addParmTemplate(_btn("cancel_btn", "Cancel", "hou.phm().cancel_solver(kwargs)", join=True))
    tab_run.addParmTemplate(_btn("reload_btn", "Reload Result", "hou.phm().reload_result(kwargs)"))
    tab_run.addParmTemplate(_btn("show_log_btn", "View Log", "hou.phm().show_log(kwargs)", join=True))
    tab_run.addParmTemplate(_btn("open_dir_btn", "Open Work Folder", "hou.phm().open_work_dir(kwargs)", join=True))
    tab_run.addParmTemplate(_btn("clear_btn", "Delete Generated Files", "hou.phm().clear_files(kwargs)"))

    tab_run.addParmTemplate(hou.SeparatorParmTemplate("sep_run2"))
    p_bg = hou.ToggleParmTemplate("background", "Run in Background", default_value=True)
    p_bg.setJoinWithNext(True)
    tab_run.addParmTemplate(p_bg)
    tab_run.addParmTemplate(hou.ToggleParmTemplate("autoload", "Load Result When Finished", default_value=True))

    p_pass = hou.MenuParmTemplate(
        "passthrough", "Before First Run Show",
        menu_items=("input0", "empty"),
        menu_labels=("Input 0 Passthrough", "Empty Geometry"),
        default_value=0,
    )
    tab_run.addParmTemplate(p_pass)

    p_status = hou.StringParmTemplate("status", "Status", 1, default_value=("Ready",))
    tab_run.addParmTemplate(p_status)

    p_qa = hou.StringParmTemplate("qa_report", "QA Verdict & Report", 1, default_value=("",))
    p_qa.setTags({"editor": "1", "editorlines": "4-10"})
    tab_run.addParmTemplate(p_qa)

    p_ver = hou.IntParmTemplate("result_version", "Result Version", 1, default_value=(0,), min=0)
    tab_run.addParmTemplate(p_ver)

    ptg.append(tab_run)

    # =========================================================================
    # Tab 2: Pairwise Matching
    # =========================================================================
    tab_pw = hou.FolderParmTemplate("tab_pairwise", "Pairwise", folder_type=hou.folderType.Tabs)

    p_pw_view = hou.MenuParmTemplate(
        "pairwise_view", "Viewport Display",
        menu_items=("morph", "mapped_a", "mapped_b", "input_a", "input_b", "both_inputs"),
        menu_labels=(
            "Live Morph (A -> B)", "Mapped Mesh A (-> B)", "Mapped Mesh B (-> A)",
            "Input 0 (Mesh A)", "Input 1 (Mesh B)", "Both Inputs + Landmarks",
        ),
        default_value=0,
    )
    tab_pw.addParmTemplate(p_pw_view)

    p_pw_col = hou.MenuParmTemplate(
        "pairwise_color", "Color By",
        menu_items=("displacement_mm", "mapped_valid", "none"),
        menu_labels=("Displacement (mm)", "Mapped Valid", "None"),
        default_value=0,
    )
    tab_pw.addParmTemplate(p_pw_col)

    tab_pw.addParmTemplate(hou.SeparatorParmTemplate("sep_pw_morph"))
    p_mdrv = hou.MenuParmTemplate(
        "morph_driver", "Morph Driven By",
        menu_items=("timeline", "slider"),
        menu_labels=("Houdini Timeline ($F)", "Manual Morph t Slider"),
        default_value=0,
    )
    tab_pw.addParmTemplate(p_mdrv)
    p_msf = hou.IntParmTemplate("morph_start_frame", "Start Frame", 1, default_value=(1,), min=1, max=10000)
    p_msf.setJoinWithNext(True)
    tab_pw.addParmTemplate(p_msf)
    p_upb = hou.ToggleParmTemplate("update_playbar", "Set Playbar End Frame on Solve/Reload", default_value=True)
    p_upb.setJoinWithNext(True)
    tab_pw.addParmTemplate(p_upb)
    tab_pw.addParmTemplate(_btn("set_playbar_btn", "Set Playbar Range", "hou.phm().set_playbar_button(kwargs)"))
    p_mt = hou.FloatParmTemplate("morph_t", "Morph t", 1, default_value=(0.0,), min=0.0, max=1.0,
                                 min_is_strict=True, max_is_strict=True)
    tab_pw.addParmTemplate(p_mt)

    p_mmode = hou.MenuParmTemplate(
        "morph_mode", "Morph Mode",
        menu_items=("linear", "arap"),
        menu_labels=("Linear (Instant)", "ARAP Polar-SLERP"),
        default_value=1,
    )
    tab_pw.addParmTemplate(p_mmode)

    p_mproc = hou.ToggleParmTemplate("morph_procrustes", "Procrustes Align B -> A (Linear)", default_value=True)
    p_mproc.setJoinWithNext(True)
    tab_pw.addParmTemplate(p_mproc)
    tab_pw.addParmTemplate(hou.ToggleParmTemplate("morph_align_scale", "Align Scale", default_value=False))

    p_emorph = hou.ToggleParmTemplate("export_morph", "Export ARAP/Linear Morph Frames", default_value=True)
    p_emorph.setJoinWithNext(True)
    tab_pw.addParmTemplate(p_emorph)
    tab_pw.addParmTemplate(hou.IntParmTemplate("morph_frames", "Frames", 1, default_value=(11,), min=2, max=100))

    tab_pw.addParmTemplate(hou.SeparatorParmTemplate("sep_pw_files"))
    p_fa = hou.StringParmTemplate(
        "mesh_a_file", "Mesh A File (optional override)", 1, default_value=("",),
        string_type=hou.stringParmType.FileReference,
    )
    p_fb = hou.StringParmTemplate(
        "mesh_b_file", "Mesh B File (optional override)", 1, default_value=("",),
        string_type=hou.stringParmType.FileReference,
    )
    p_phi = hou.StringParmTemplate(
        "phi_file", "Explicit .phi Homology Map (optional)", 1, default_value=("",),
        string_type=hou.stringParmType.FileReference,
    )
    tab_pw.addParmTemplate(p_fa)
    tab_pw.addParmTemplate(p_fb)
    tab_pw.addParmTemplate(p_phi)

    ptg.append(tab_pw)

    # =========================================================================
    # Tab 3: Landmarks (Interactive Viewport Picking + Slicer I/O)
    # =========================================================================
    tab_lm = hou.FolderParmTemplate("tab_landmarks", "Landmarks", folder_type=hou.folderType.Tabs)

    p_show_lm = hou.ToggleParmTemplate("show_landmarks", "Show Landmarks in Viewport", default_value=True)
    tab_lm.addParmTemplate(p_show_lm)

    # Multiparm matching PolyFEM sideset selection pattern
    mp_lm = hou.FolderParmTemplate(
        "num_landmarks", "Landmarks", folder_type=hou.folderType.MultiparmBlock
    )
    mp_lm.addParmTemplate(hou.StringParmTemplate("lm_label#", "Label", 1, default_value=("L-#",)))
    mp_lm.addParmTemplate(hou.MenuParmTemplate(
        "lm_type#", "Type",
        menu_items=("point", "curve"),
        menu_labels=("Point", "Geodesic Curve (Ordered)"),
        default_value=0,
    ))
    p_lma = hou.StringParmTemplate("lm_a#", "Mesh A Points (Input 0)", 1, default_value=("",))
    p_lma.setTags({
        "script_action": _select_action_script(0),
        "script_action_help": "Pick point(s) on Mesh A (Input 0) in the viewport.",
        "script_action_icon": "BUTTONS_reselect",
    })
    mp_lm.addParmTemplate(p_lma)

    p_lmb = hou.StringParmTemplate("lm_b#", "Mesh B Points (Input 1)", 1, default_value=("",))
    p_lmb.setTags({
        "script_action": _select_action_script(1),
        "script_action_help": "Pick point(s) on Mesh B (Input 1) in the viewport.",
        "script_action_icon": "BUTTONS_reselect",
    })
    mp_lm.addParmTemplate(p_lmb)
    tab_lm.addParmTemplate(mp_lm)

    tab_lm.addParmTemplate(hou.SeparatorParmTemplate("sep_lm_io"))
    p_lfa = hou.StringParmTemplate(
        "lm_file_a", "Landmark File A (.mrk.json/.fcsv/.pinned)", 1, default_value=("",),
        string_type=hou.stringParmType.FileReference,
    )
    p_lfb = hou.StringParmTemplate(
        "lm_file_b", "Landmark File B (.mrk.json/.fcsv/.pinned)", 1, default_value=("",),
        string_type=hou.stringParmType.FileReference,
    )
    tab_lm.addParmTemplate(p_lfa)
    tab_lm.addParmTemplate(p_lfb)

    p_lfmt = hou.MenuParmTemplate(
        "lm_export_fmt", "Export Format",
        menu_items=("mrk_json", "pinned"),
        menu_labels=("3D Slicer (.mrk.json)", "Vertex Indices (.pinned)"),
        default_value=0,
    )
    tab_lm.addParmTemplate(p_lfmt)
    tab_lm.addParmTemplate(_btn("lm_import_btn", "Import Files -> Multiparm", "hou.phm().import_landmarks(kwargs)", join=True))
    tab_lm.addParmTemplate(_btn("lm_export_btn", "Export Multiparm -> Files", "hou.phm().export_landmarks(kwargs)", join=True))
    tab_lm.addParmTemplate(_btn("lm_clear_btn", "Clear All", "hou.phm().clear_landmarks(kwargs)"))

    ptg.append(tab_lm)

    # =========================================================================
    # Tab 4: Cohort Atlas & SSM
    # =========================================================================
    tab_at = hou.FolderParmTemplate("tab_atlas", "Atlas & SSM", folder_type=hou.folderType.Tabs)

    tab_at.addParmTemplate(hou.MenuParmTemplate(
        "cohort_source", "Cohort Source",
        menu_items=("inputs", "folder"),
        menu_labels=("Wired SOP Inputs (2..64)", "Directory or Manifest File"),
        default_value=0,
    ))
    tab_at.addParmTemplate(hou.StringParmTemplate(
        "cohort_path", "Cohort Directory / Manifest", 1, default_value=("",),
        string_type=hou.stringParmType.FileReference,
        file_type=hou.fileType.Any,
    ))
    tab_at.addParmTemplate(hou.MenuParmTemplate(
        "atlas_space", "GPA Space",
        menu_items=("shape", "form"),
        menu_labels=("Shape Space (Rigid + Scale)", "Form Space (Rigid Only, Physical mm)"),
        default_value=0,
    ))
    p_ait = hou.IntParmTemplate("atlas_iters", "Atlas Iterations", 1, default_value=(2,), min=1, max=10)
    p_ait.setJoinWithNext(True)
    tab_at.addParmTemplate(p_ait)
    p_pm = hou.IntParmTemplate("pca_modes", "Export PCA Modes (0=all N-1)", 1, default_value=(0,), min=0, max=63)
    p_pm.setJoinWithNext(True)
    tab_at.addParmTemplate(p_pm)
    p_psd = hou.MenuParmTemplate(
        "pca_export_sd", "Export SD Range",
        menu_items=("1", "2", "3"),
        menu_labels=("±1 SD", "±2 SD", "±3 SD"),
        default_value=1,
    )
    tab_at.addParmTemplate(p_psd)
    tab_at.addParmTemplate(hou.StringParmTemplate("atlas_template", "Initial Template (optional path/index)", 1, default_value=("",)))
    tab_at.addParmTemplate(hou.StringParmTemplate(
        "atlas_model_dir", "Atlas Model Dir (blank = Work Folder)", 1, default_value=("",),
        string_type=hou.stringParmType.FileReference,
        file_type=hou.fileType.Directory,
    ))
    tab_at.addParmTemplate(_btn("load_ssm_btn", "Load Saved SSM", "hou.phm().load_ssm_button(kwargs)", join=True))
    tab_at.addParmTemplate(_btn("save_ssm_btn", "Save SSM State", "hou.phm().save_ssm_button(kwargs)"))

    tab_at.addParmTemplate(hou.SeparatorParmTemplate("sep_at_mc"))
    p_mce = hou.ToggleParmTemplate("mc_enable", "Filter Modes by Monte Carlo Noise Floor (Parallel Analysis)", default_value=True)
    tab_at.addParmTemplate(p_mce)
    p_mcm = hou.MenuParmTemplate(
        "mc_method", "Parallel Analysis Method",
        menu_items=("permutation", "wishart"),
        menu_labels=("3D-Vertex Permutation (Buja-Eyuboglu, Rigorous)", "Isotropic Gaussian (Horn-Wishart)"),
        default_value=0,
    )
    tab_at.addParmTemplate(p_mcm)
    p_mcn = hou.IntParmTemplate("mc_trials", "Monte Carlo Trials (N)", 1, default_value=(1000,), min=10, max=10000)
    p_mcn.setJoinWithNext(True)
    tab_at.addParmTemplate(p_mcn)
    p_mct = hou.MenuParmTemplate(
        "mc_threshold", "Noise Cutoff",
        menu_items=("p95", "mean"),
        menu_labels=("95th Percentile (Recommended)", "Mean Noise"),
        default_value=0,
    )
    tab_at.addParmTemplate(p_mct)
    p_mcs = hou.IntParmTemplate("mc_seed", "Random Seed (0=random)", 1, default_value=(42,), min=0, max=999999)
    p_mcs.setJoinWithNext(True)
    tab_at.addParmTemplate(p_mcs)
    tab_at.addParmTemplate(_btn("mc_run_btn", "Run Monte Carlo Filter", "hou.phm().run_mc_noise_filter_button(kwargs)"))

    tab_at.addParmTemplate(hou.SeparatorParmTemplate("sep_at_exp"))
    p_sact = hou.IntParmTemplate("ssm_active_modes", "Active SSM Modes", 1, default_value=(6,), min=0, max=63, is_hidden=True)
    tab_at.addParmTemplate(p_sact)
    p_ssum = hou.StringParmTemplate("ssm_summary", "SSM Summary", 1, default_value=("Run Atlas & SSM or Reload to inspect available modes.",))
    p_ssum.setTags({"editor": "1", "editorlines": "3-7"})
    tab_at.addParmTemplate(p_ssum)
    tab_at.addParmTemplate(hou.MenuParmTemplate(
        "atlas_view", "Explorer View",
        menu_items=("pca", "correspondence_qa", "pca_recon", "group_map", "group_morph", "subject_morph", "template", "inputs"),
        menu_labels=(
            "PCA Mode Explorer",
            "Correspondence QA (Deformed Atlas vs Subject)",
            "PCA K-Mode Reconstruction vs Deformed Atlas",
            "Group Comparison Map (Diff / Significance)",
            "Group Morph (Level A <-> Level B)",
            "Mean <-> Subject Morph",
            "Fréchet Mean Template",
            "Wired Cohort Inputs",
        ),
        default_value=0,
    ))
    tab_at.addParmTemplate(hou.MenuParmTemplate(
        "atlas_color", "Colormap",
        menu_items=("rms_displacement_mm", "pointwise_variance", "mode_displacement_mm", "none"),
        menu_labels=("RMS Displacement (mm)", "Pointwise Variance", "Mode Displacement (mm)", "None"),
        default_value=0,
    ))

    for k in range(1, 7):
        p_mk = hou.FloatParmTemplate(
            f"pca_mode_{k}", f"Mode {k} (SD)", 1, default_value=(0.0,), min=-3.0, max=3.0
        )
        p_mk.setConditional(hou.parmCondType.HideWhen, f"{{ ssm_active_modes < {k} }}")
        tab_at.addParmTemplate(p_mk)
    tab_at.addParmTemplate(_btn("reset_pca_btn", "Reset PCA Modes", "hou.phm().reset_pca_modes(kwargs)", join=True))
    tab_at.addParmTemplate(_btn("export_pca_btn", "Export Mode VTKs (±SD)", "hou.phm().export_pca_modes_button(kwargs)", join=True))
    tab_at.addParmTemplate(_btn("export_qa_btn", "Export Cohort QA (CSV + VTKs)", "hou.phm().export_cohort_qa_button(kwargs)"))
    p_svs = hou.IntParmTemplate("ssm_val_samples", "Specificity Samples (M)", 1, default_value=(200,), min=20, max=2000)
    p_svs.setJoinWithNext(True)
    tab_at.addParmTemplate(p_svs)
    tab_at.addParmTemplate(_btn("ssm_val_btn", "Run SSM Validation Triad", "hou.phm().run_ssm_validation_button(kwargs)"))

    tab_at.addParmTemplate(hou.SeparatorParmTemplate("sep_at_subj"))
    _subj_hide = "{ atlas_view != correspondence_qa atlas_view != subject_morph atlas_view != pca_recon }"
    p_sdrv = hou.MenuParmTemplate(
        "atlas_subject_driver", "Subject Driven By",
        menu_items=("manual", "timeline"),
        menu_labels=("Manual Subject Index", "Houdini Timeline ($F)"),
        default_value=0,
    )
    p_sdrv.setConditional(hou.parmCondType.HideWhen, _subj_hide)
    p_sdrv.setJoinWithNext(True)
    tab_at.addParmTemplate(p_sdrv)

    p_asf = hou.IntParmTemplate("atlas_start_frame", "Start Frame", 1, default_value=(1,), min=1, max=10000)
    p_asf.setConditional(hou.parmCondType.HideWhen, _subj_hide + " { atlas_subject_driver != timeline }")
    tab_at.addParmTemplate(p_asf)

    p_sidx = hou.IntParmTemplate("atlas_subject_idx", "Subject Index", 1, default_value=(0,), min=0, max=63)
    p_sidx.setConditional(hou.parmCondType.HideWhen, _subj_hide + " { atlas_subject_driver == timeline }")
    p_sidx.setJoinWithNext(True)
    tab_at.addParmTemplate(p_sidx)
    p_amt = hou.FloatParmTemplate("atlas_morph_t", "Mean <-> Subject t", 1, default_value=(0.0,), min=0.0, max=1.0)
    p_amt.setConditional(hou.parmCondType.HideWhen, "{ atlas_view != subject_morph }")
    tab_at.addParmTemplate(p_amt)

    p_qadisp = hou.MenuParmTemplate(
        "atlas_qa_display", "QA Layout",
        menu_items=("overlay", "side_by_side", "contact_sheet", "deformed_only", "subject_only"),
        menu_labels=(
            "Overlay (Deformed Atlas + Subject)",
            "Side-by-Side (Atlas | Deformed | Subject)",
            "Cohort Contact-Sheet Grid (All Subjects)",
            "Deformed Atlas Only",
            "Original Subject Only (Aligned)",
        ),
        default_value=0,
    )
    p_qadisp.setConditional(hou.parmCondType.HideWhen, "{ atlas_view != correspondence_qa }")
    tab_at.addParmTemplate(p_qadisp)

    p_qacol = hou.MenuParmTemplate(
        "atlas_qa_color", "QA Coloring",
        menu_items=(
            "surface_error_mm", "distinct", "corr_rgb", "displacement_mm",
            "distortion_area", "distortion_sd", "checkerboard", "stripes",
        ),
        menu_labels=(
            "Surface Error Heatmap (P2T mm)",
            "Two-Tone (Cyan Atlas vs Orange Subject)",
            "Correspondence Map (Template RGB)",
            "Deformation from Mean (mm)",
            "Area Distortion (log2 Area Ratio)",
            "Shear / Fold-Over (Sym. Dirichlet + Magenta)",
            "Template Checkerboard (Tangential Drift)",
            "Template Iso-Stripes (Tangential Drift)",
        ),
        default_value=0,
    )
    p_qacol.setConditional(hou.parmCondType.HideWhen, "{ atlas_view != correspondence_qa }")
    tab_at.addParmTemplate(p_qacol)

    p_qacsc = hou.MenuParmTemplate(
        "atlas_qa_color_scale", "Colorbar Scale",
        menu_items=("auto", "fixed"),
        menu_labels=("Auto (Per-Subject Max)", "Fixed Max (Cohort-Comparable)"),
        default_value=0,
    )
    p_qacsc.setConditional(hou.parmCondType.HideWhen, "{ atlas_view != correspondence_qa atlas_view != pca_recon }")
    p_qacsc.setJoinWithNext(True)
    tab_at.addParmTemplate(p_qacsc)

    p_qacmax = hou.FloatParmTemplate(
        "atlas_qa_color_max", "Fixed Max (mm / ratio)", 1,
        default_value=(5.0,), min=0.01, max=100.0, min_is_strict=True,
    )
    p_qacmax.setConditional(
        hou.parmCondType.HideWhen,
        "{ atlas_view != correspondence_qa atlas_view != pca_recon } { atlas_qa_color_scale != fixed }",
    )
    tab_at.addParmTemplate(p_qacmax)

    p_qafreq = hou.FloatParmTemplate(
        "atlas_qa_pattern_freq", "Pattern Frequency",
        1, default_value=(8.0,), min=2.0, max=32.0, min_is_strict=True,
    )
    p_qafreq.setConditional(
        hou.parmCondType.HideWhen,
        "{ atlas_view != correspondence_qa } { atlas_qa_color != checkerboard atlas_qa_color != stripes }",
    )
    tab_at.addParmTemplate(p_qafreq)

    p_pcak = hou.IntParmTemplate("atlas_pca_k", "PCA Modes (K)", 1, default_value=(3,), min=0, max=63)
    p_pcak.setConditional(hou.parmCondType.HideWhen, "{ atlas_view != pca_recon }")
    p_pcak.setJoinWithNext(True)
    tab_at.addParmTemplate(p_pcak)

    p_pcalay = hou.MenuParmTemplate(
        "atlas_pca_recon_layout", "PCA Recon Layout",
        menu_items=("overlay", "side_by_side", "recon_only"),
        menu_labels=(
            "Overlay (K-Mode Recon + Deformed Atlas)",
            "Side-by-Side (Deformed Atlas | K-Mode Recon)",
            "K-Mode Reconstruction Only",
        ),
        default_value=0,
    )
    p_pcalay.setConditional(hou.parmCondType.HideWhen, "{ atlas_view != pca_recon }")
    tab_at.addParmTemplate(p_pcalay)

    p_qaalp = hou.FloatParmTemplate(
        "atlas_qa_subject_alpha", "Reference Opacity (Overlay)", 1,
        default_value=(0.45,), min=0.05, max=1.0, min_is_strict=True, max_is_strict=True,
    )
    p_qaalp.setConditional(
        hou.parmCondType.HideWhen,
        "{ atlas_view != correspondence_qa atlas_view != pca_recon } "
        "{ atlas_view == correspondence_qa atlas_qa_display != overlay } "
        "{ atlas_view == pca_recon atlas_pca_recon_layout != overlay }",
    )
    tab_at.addParmTemplate(p_qaalp)

    ptg.append(tab_at)

    # =========================================================================
    # Tab 5: Group & Factorial Stats (1-Way & 2-Way RRPP, LDA, Vertex Testing)
    # =========================================================================
    tab_gs = hou.FolderParmTemplate("tab_group_stats", "Group Stats", folder_type=hou.folderType.Tabs)

    p_gssrc = hou.MenuParmTemplate(
        "gs_source", "Factor Assignment Source",
        menu_items=("table", "csv"),
        menu_labels=("In-HDA Subject Table", "CSV File (Large Cohorts)"),
        default_value=0,
    )
    p_gssrc.setJoinWithNext(True)
    tab_gs.addParmTemplate(p_gssrc)

    p_gsdes = hou.MenuParmTemplate(
        "gs_design", "Design",
        menu_items=("one_way", "two_way"),
        menu_labels=("1-Way (2+ Groups)", "2-Way Factorial (Factor A x Factor B)"),
        default_value=0,
    )
    tab_gs.addParmTemplate(p_gsdes)

    p_gfa = hou.StringParmTemplate("gs_factor_a_name", "Factor A Name", 1, default_value=("Factor A",))
    p_gfa.setJoinWithNext(True)
    tab_gs.addParmTemplate(p_gfa)
    p_gfb = hou.StringParmTemplate("gs_factor_b_name", "Factor B Name", 1, default_value=("Factor B",))
    p_gfb.setConditional(hou.parmCondType.HideWhen, "{ gs_design != two_way }")
    tab_gs.addParmTemplate(p_gfb)

    p_gcn = hou.StringParmTemplate("gs_cov_name", "Covariate Name (optional)", 1, default_value=("",))
    p_gcn.setJoinWithNext(True)
    tab_gs.addParmTemplate(p_gcn)
    p_gcallo = hou.ToggleParmTemplate("gs_cov_allometry", "Control log(CentroidSize)", default_value=False)
    p_gcallo.setJoinWithNext(True)
    tab_gs.addParmTemplate(p_gcallo)
    tab_gs.addParmTemplate(hou.ToggleParmTemplate("gs_longitudinal", "Longitudinal (Group*Time)", default_value=False))

    tab_gs.addParmTemplate(hou.MenuParmTemplate(
        "gs_target_field", "Target Response Field",
        menu_items=("3d_shape", "wall_thickness_mm", "mean_curvature", "gaussian_curvature"),
        menu_labels=(
            "3D Shape Coordinates (Full SSM)",
            "Local Wall Thickness (mm, Ray-Cast)",
            "Mean Curvature (H, Cotangent)",
            "Gaussian Curvature (K, Gauss-Bonnet)",
        ),
        default_value=0,
    ))

    p_gcsv = hou.StringParmTemplate(
        "gs_csv_path", "Group CSV File", 1, default_value=("",),
        string_type=hou.stringParmType.FileReference,
    )
    p_gcsv.setConditional(hou.parmCondType.HideWhen, "{ gs_source != csv }")
    tab_gs.addParmTemplate(p_gcsv)

    tab_gs.addParmTemplate(_btn("gs_populate_btn", "Populate from Atlas", "hou.phm().populate_group_table_button(kwargs)", join=True))
    tab_gs.addParmTemplate(_btn("gs_autotag_btn", "Auto-Tag from Names", "hou.phm().auto_tag_groups_button(kwargs)", join=True))
    tab_gs.addParmTemplate(_btn("gs_import_csv_btn", "Import CSV -> Table", "hou.phm().import_group_csv_button(kwargs)", join=True))
    tab_gs.addParmTemplate(_btn("gs_export_csv_btn", "Export Table -> CSV", "hou.phm().export_group_csv_button(kwargs)"))

    mp_gs = hou.FolderParmTemplate(
        "gs_num_subjects", "Subject Factor Assignments", folder_type=hou.folderType.MultiparmBlock
    )
    mp_gs.setConditional(hou.parmCondType.HideWhen, "{ gs_source != table }")
    p_gsn = hou.StringParmTemplate("gs_subj_name#", "Subject", 1, default_value=("",))
    p_gsn.setJoinWithNext(True)
    mp_gs.addParmTemplate(p_gsn)
    p_gsfa = hou.StringParmTemplate("gs_factor_a#", "Factor A", 1, default_value=("",))
    p_gsfa.setJoinWithNext(True)
    mp_gs.addParmTemplate(p_gsfa)
    p_gsfb = hou.StringParmTemplate("gs_factor_b#", "Factor B", 1, default_value=("",))
    p_gsfb.setConditional(hou.parmCondType.HideWhen, "{ gs_design != two_way }")
    p_gsfb.setJoinWithNext(True)
    mp_gs.addParmTemplate(p_gsfb)
    p_gsid = hou.StringParmTemplate("gs_subj_id#", "Subject ID (Paired)", 1, default_value=("",))
    p_gsid.setJoinWithNext(True)
    mp_gs.addParmTemplate(p_gsid)
    p_gscv = hou.StringParmTemplate("gs_cov_val#", "Covariate", 1, default_value=("",))
    p_gscv.setJoinWithNext(True)
    mp_gs.addParmTemplate(p_gscv)
    mp_gs.addParmTemplate(hou.ToggleParmTemplate("gs_include#", "Include", default_value=True))
    tab_gs.addParmTemplate(mp_gs)

    tab_gs.addParmTemplate(hou.SeparatorParmTemplate("sep_gs_stat"))
    p_gsk = hou.IntParmTemplate("gs_k_modes", "PC Modes (0=Auto PA)", 1, default_value=(0,), min=0, max=63)
    p_gsk.setJoinWithNext(True)
    tab_gs.addParmTemplate(p_gsk)
    p_gsp = hou.IntParmTemplate("gs_n_perms", "Permutations", 1, default_value=(1000,), min=99, max=10000)
    p_gsp.setJoinWithNext(True)
    tab_gs.addParmTemplate(p_gsp)
    p_gsa = hou.FloatParmTemplate("gs_alpha", "Alpha", 1, default_value=(0.05,), min=0.001, max=0.25)
    tab_gs.addParmTemplate(p_gsa)

    p_gsseed = hou.IntParmTemplate("gs_seed", "Random Seed (0=random)", 1, default_value=(42,), min=0, max=999999)
    p_gsseed.setJoinWithNext(True)
    tab_gs.addParmTemplate(p_gsseed)
    tab_gs.addParmTemplate(hou.ToggleParmTemplate("gs_vertex_fwer", "Compute Vertex Permutation Max-T2 FWER", default_value=False))

    p_gscf = hou.MenuParmTemplate(
        "gs_contrast_factor", "Active Contrast Factor",
        menu_items=("factor_a", "factor_b", "cell"),
        menu_labels=("Factor A", "Factor B", "Factor A : Factor B Cell"),
        default_value=0,
    )
    p_gscf.setConditional(hou.parmCondType.HideWhen, "{ gs_design != two_way }")
    tab_gs.addParmTemplate(p_gscf)

    p_gsla = hou.StringParmTemplate("gs_level_a", "Contrast Level A (blank=auto)", 1, default_value=("",))
    p_gsla.setJoinWithNext(True)
    tab_gs.addParmTemplate(p_gsla)
    tab_gs.addParmTemplate(hou.StringParmTemplate("gs_level_b", "Contrast Level B (blank=auto)", 1, default_value=("",)))

    tab_gs.addParmTemplate(_btn("gs_run_btn", "Run Group Comparison", "hou.phm().run_group_stats_button(kwargs)", join=True))
    tab_gs.addParmTemplate(_btn("gs_export_btn", "Export Group Stats (CSV + VTKs)", "hou.phm().export_group_stats_button(kwargs)"))

    p_gsrep = hou.StringParmTemplate("gs_report", "Statistical Comparison Report", 1, default_value=("Assign groups and click 'Run Group Comparison'.",))
    p_gsrep.setTags({"editor": "1", "editorlines": "8-16"})
    tab_gs.addParmTemplate(p_gsrep)

    tab_gs.addParmTemplate(hou.SeparatorParmTemplate("sep_gs_viz"))
    p_gsml = hou.MenuParmTemplate(
        "gs_map_layout", "Group Map Layout",
        menu_items=("mean_map", "side_by_side", "overlay"),
        menu_labels=("Mean Atlas Difference Map", "Side-by-Side (Level A | Diff | Level B)", "Overlay (Level A + Level B)"),
        default_value=0,
    )
    p_gsml.setJoinWithNext(True)
    tab_gs.addParmTemplate(p_gsml)
    tab_gs.addParmTemplate(hou.MenuParmTemplate(
        "gs_map_color", "Group Map Coloring",
        menu_items=(
            "signed_normal_mm", "mean_diff_mm", "fdr_sig_mask", "vertex_t2",
            "cov_slope_mm", "scalar_field_diff", "scalar_field_sig",
        ),
        menu_labels=(
            "Signed Normal Difference (mm, Cool-Warm)",
            "Mean Difference Magnitude (mm, Viridis)",
            "FDR Significance Mask (p_FDR < Alpha)",
            "Vertex-Wise Hotelling T^2",
            "Covariate Slope (mm per SD, Cool-Warm)",
            "Scalar Field Diff (Thickness / Curvature)",
            "Scalar Field FDR Significance",
        ),
        default_value=0,
    ))

    p_gsmm = hou.MenuParmTemplate(
        "gs_morph_mode", "Group Morph Axis",
        menu_items=("mean_diff", "lda_axis", "cov_slope"),
        menu_labels=(
            "Group Mean Difference (A -> B)",
            "Regularized LDA Discriminant Axis",
            "Continuous Covariate Slope (-2 SD -> +2 SD)",
        ),
        default_value=0,
    )
    p_gsmm.setJoinWithNext(True)
    tab_gs.addParmTemplate(p_gsmm)
    p_gsmt = hou.FloatParmTemplate("gs_morph_t", "Group Morph t (A -> B)", 1, default_value=(0.5,), min=0.0, max=1.0, min_is_strict=True, max_is_strict=True)
    p_gsmt.setJoinWithNext(True)
    tab_gs.addParmTemplate(p_gsmt)
    tab_gs.addParmTemplate(hou.FloatParmTemplate("gs_morph_exag", "Exaggeration (x)", 1, default_value=(1.0,), min=0.5, max=5.0, min_is_strict=True))

    ptg.append(tab_gs)

    # =========================================================================
    # Tab 6: Out-of-Sample Projection
    # =========================================================================
    tab_pr = hou.FolderParmTemplate("tab_project", "Projection", folder_type=hou.folderType.Tabs)
    tab_pr.addParmTemplate(hou.StringParmTemplate(
        "project_mesh_file", "Subject Mesh File (blank = Input 0)", 1, default_value=("",),
        string_type=hou.stringParmType.FileReference,
    ))
    tab_pr.addParmTemplate(hou.ToggleParmTemplate("project_color_residual", "Color by Residual (mm)", default_value=True))
    ptg.append(tab_pr)

    # =========================================================================
    # Tab 6: Topology & Solver
    # =========================================================================
    tab_slv = hou.FolderParmTemplate("tab_solver", "Topology & Solver", folder_type=hou.folderType.Tabs)

    tab_slv.addParmTemplate(_btn("check_topo_btn", "Run Topology Pre-Flight", "hou.phm().check_topology(kwargs)", join=True))
    tab_slv.addParmTemplate(hou.ToggleParmTemplate("show_boundary_loops", "Highlight Boundary Loops", default_value=False))
    p_tdi = hou.ToggleParmTemplate("topo_drop_islands", "Drop Floating Islands", default_value=True)
    p_tdi.setJoinWithNext(True)
    tab_slv.addParmTemplate(p_tdi)
    p_tmhd = hou.FloatParmTemplate("topo_max_hole_diam", "Max Hole Diam to Cap (mm, 0=off)", 1, default_value=(0.0,), min=0.0, max=100.0)
    p_tmhd.setJoinWithNext(True)
    tab_slv.addParmTemplate(p_tmhd)
    tab_slv.addParmTemplate(_btn("clean_topo_btn", "Auto-Clean Small Defects", "hou.phm().clean_topology_button(kwargs)"))
    p_trep = hou.StringParmTemplate("topology_report", "Topology Pre-Flight", 1, default_value=("",))
    p_trep.setTags({"editor": "1", "editorlines": "4-8"})
    tab_slv.addParmTemplate(p_trep)

    tab_slv.addParmTemplate(hou.SeparatorParmTemplate("sep_slv1"))
    tab_slv.addParmTemplate(hou.MenuParmTemplate(
        "init_mode", "Initialization Mode",
        menu_items=("auto", "spectral", "procrustes", "closest"),
        menu_labels=("Auto (0-landmark)", "Spectral", "Procrustes", "Closest Point"),
        default_value=0,
    ))
    tab_slv.addParmTemplate(hou.MenuParmTemplate(
        "solver_res_mode", "Resolution Mode",
        menu_items=("auto", "coarse_to_fine", "dense"),
        menu_labels=("Auto", "Coarse-to-Fine + Banded", "Dense"),
        default_value=0,
    ))
    p_ct = hou.IntParmTemplate("coarse_target", "Coarse Target Vertices", 1, default_value=(1600,), min=100, max=20000)
    p_ct.setJoinWithNext(True)
    tab_slv.addParmTemplate(p_ct)
    tab_slv.addParmTemplate(hou.IntParmTemplate("band_rings", "Band Rings (0=auto)", 1, default_value=(0,), min=0, max=20))

    p_eps = hou.FloatParmTemplate("eps", "Epsilon (0=default)", 1, default_value=(0.0,), min=0.0, max=10.0)
    p_eps.setJoinWithNext(True)
    tab_slv.addParmTemplate(p_eps)
    tab_slv.addParmTemplate(hou.IntParmTemplate("max_iters", "Max Iters (0=default)", 1, default_value=(0,), min=0, max=2000))
    tab_slv.addParmTemplate(hou.StringParmTemplate("eps_schedule", "Eps Schedule (optional)", 1, default_value=("",)))

    p_klc = hou.ToggleParmTemplate("keep_largest_component", "Keep Largest Component", default_value=False)
    p_klc.setJoinWithNext(True)
    tab_slv.addParmTemplate(p_klc)
    tab_slv.addParmTemplate(hou.ToggleParmTemplate("allow_incomplete", "Allow Incomplete (QA Gate)", default_value=False))

    p_thr = hou.IntParmTemplate("threads", "Threads (0=all cores)", 1, default_value=(0,), min=0, max=64)
    p_thr.setJoinWithNext(True)
    tab_slv.addParmTemplate(p_thr)
    tab_slv.addParmTemplate(hou.IntParmTemplate("atlas_workers", "Atlas Workers (0=auto)", 1, default_value=(2,), min=0, max=16))

    p_es1 = hou.ToggleParmTemplate("early_stop_iter1", "Early Stop After Iter 1 (Speed)", default_value=True)
    p_es1.setJoinWithNext(True)
    tab_slv.addParmTemplate(p_es1)
    tab_slv.addParmTemplate(hou.ToggleParmTemplate("compute_loo", "Compute Leave-One-Out QA", default_value=False))

    tab_slv.addParmTemplate(hou.StringParmTemplate("extra_cli_args", "Additional CLI Options", 1, default_value=("",)))

    ptg.append(tab_slv)
    _apply_tooltips(ptg)
    return ptg


_PARM_HELP = {
    # --- Tab 1: Run ---
    "mode": (
        "Choose which workflow to run:\n"
        "- Pairwise Matching: Find a smooth point-to-point correspondence and morph between two shapes (Input 0 and Input 1).\n"
        "- Cohort Atlas & SSM: Build an average template shape (Frechet mean) and PCA Statistical Shape Model from 2 or more shapes.\n"
        "- Out-of-Sample Projection: Fit a new shape (Input 0) onto an already-built Atlas & SSM to measure how it differs from the population."
    ),
    "matcher_bin": (
        "Path to the compiled 'implicit-minimal-matcher' command-line solver. "
        "Leave at the default unless you moved or rebuilt the project in a different folder."
    ),
    "work_dir": (
        "Folder where exported input meshes, solver logs, and output VTK/SSM files are saved. "
        "Leave blank to automatically create an 'ims_work/<node_name>' folder next to your .hipnc file."
    ),
    "run_btn": (
        "Export the wired input mesh(es) and launch the solver for the currently selected Mode. "
        "Watch the Status field below for progress."
    ),
    "cancel_btn": "Stop a solver run that is currently running in the background.",
    "reload_btn": (
        "Clear the node's memory cache and re-read the output meshes/SSM files from the Work Folder. "
        "Useful if you ran the solver externally or edited files on disk."
    ),
    "show_log_btn": "Open a popup showing the solver's console output and any warnings or error messages.",
    "open_dir_btn": "Open the current Work Folder in macOS Finder so you can inspect or copy exported VTK, JSON, and CSV files.",
    "clear_btn": "Delete all temporary inputs, logs, and generated results inside the Work Folder to start fresh.",
    "background": (
        "When enabled, the solver runs in the background so Houdini stays interactive while solving. "
        "Turn off if you want Houdini to wait until the solve finishes (useful for scripting/batching)."
    ),
    "autoload": "Automatically load and display the new result in the viewport as soon as the solver finishes.",
    "passthrough": (
        "What to show in the viewport before you have run the solver for the first time: "
        "either pass Input 0 straight through, or output empty geometry."
    ),
    "status": "Live progress and final exit verdict (PASS, QA FAIL, or ERROR) of the most recent solver run.",
    "qa_report": (
        "Quality-assurance summary from the solver. Checks for unmapped vertices, inverted triangles, "
        "winding/homology issues, and symmetry warnings."
    ),
    "result_version": (
        "Internal counter automatically incremented each time a solve finishes or Reload Result is clicked "
        "to force Houdini to refresh the viewport."
    ),

    # --- Tab 2: Pairwise ---
    "pairwise_view": (
        "Choose what to inspect in the viewport in Pairwise mode:\n"
        "- Live Morph (A -> B): Scrub smoothly from Mesh A to Mesh B using Morph t.\n"
        "- Mapped Mesh A / B: View the final corresponding surface.\n"
        "- Input 0 / Input 1 / Both Inputs: Inspect raw inputs, boundary loops, and picked landmarks before solving."
    ),
    "pairwise_color": (
        "Color the mesh in the viewport by a computed point attribute:\n"
        "- Displacement (mm): How far each vertex moved from Mesh A.\n"
        "- Mapped Valid: Highlights any vertices that failed to find a valid correspondence.\n"
        "- None: Default uncolored surface."
    ),
    "morph_driver": (
        "Choose how to scrub the pairwise morph:\n"
        "- Houdini Timeline ($F): Play or scrub Houdini's timeline from Start Frame to Start Frame + Frames - 1 to view each exported morph frame.\n"
        "- Manual Morph t Slider: Scrub the Morph t slider directly without depending on the timeline."
    ),
    "morph_start_frame": "First Houdini timeline frame corresponding to Mesh A (morph_000.vtk, t = 0). Default is 1.",
    "update_playbar": (
        "Automatically set Houdini's global and playback timeline end frame to match the number of exported morph frames "
        "whenever a Pairwise solve finishes or Reload Result is clicked."
    ),
    "set_playbar_btn": "Immediately update Houdini's playbar start and end frames to match the exported pairwise morph sequence.",
    "morph_t": (
        "Blend factor from Mesh A (t = 0) to Mesh B (t = 1). "
        "Drag interactively in the viewport after solving—no re-solving needed."
    ),
    "morph_mode": (
        "Interpolation style for Morph t:\n"
        "- ARAP Polar-SLERP: As-Rigid-As-Possible rotation-aware morph (avoids shrinking/collapsing during large bends; uses exported morph frames).\n"
        "- Linear (Instant): Straight-line blending between corresponding vertices computed live in memory."
    ),
    "morph_procrustes": (
        "In Linear morph mode, rigidly align Mapped Mesh B onto Mesh A first so the morph shows pure shape change "
        "rather than rigid translation/rotation."
    ),
    "morph_align_scale": "Also match overall size (isotropic scale) when Procrustes-aligning Mesh B to Mesh A in Linear morph mode.",
    "export_morph": (
        "Save a sequence of intermediate .vtk morph frames during the solve. "
        "Keep enabled if you want to scrub smooth ARAP morphs in the viewport or open them in ParaView."
    ),
    "morph_frames": "Number of evenly spaced frames to precompute for ARAP morph scrubbing (default 11 gives 0.0, 0.1, ..., 1.0).",
    "mesh_a_file": (
        "Optional path to a .vtk, .obj, .ply, or .off file for Mesh A. "
        "Leave blank to use whatever geometry is wired into Input 0."
    ),
    "mesh_b_file": (
        "Optional path to a .vtk, .obj, .ply, or .off file for Mesh B. "
        "Leave blank to use whatever geometry is wired into Input 1."
    ),
    "phi_file": (
        "Optional precomputed .phi homology-map file for high-genus shapes (g >= 1). "
        "Leave blank to let the solver infer the handle correspondence automatically."
    ),

    # --- Tab 3: Landmarks ---
    "show_landmarks": (
        "Draw picked landmark points, geodesic curves, and correspondence lines in the viewport "
        "when viewing Input 0, Input 1, or Both Inputs."
    ),
    "num_landmarks": (
        "Optional paired landmarks to guide registration (especially helpful on symmetric or genus-0 shapes). "
        "Click '+' to add a pair, then use the arrow buttons to pick matching points directly on Mesh A and Mesh B."
    ),
    "lm_label#": "Human-readable name for this landmark (e.g., 'ASIS', 'PubicSym', or 'Ridge1'). Used when exporting to 3D Slicer.",
    "lm_type#": (
        "Point: A single matching vertex on Mesh A and Mesh B.\n"
        "Geodesic Curve (Ordered): An ordered chain of 2 or more vertices traced along a ridge or boundary on both meshes."
    ),
    "lm_a#": (
        "Vertex index (or space-separated indices) on Mesh A (Input 0). "
        "Click the reselect arrow button on the right to pick point(s) directly in the viewport, then press Enter."
    ),
    "lm_b#": (
        "Matching vertex index (or space-separated indices) on Mesh B (Input 1). "
        "Click the reselect arrow button on the right to pick the corresponding point(s) in the viewport, then press Enter."
    ),
    "lm_file_a": "Optional landmark file for Mesh A (.mrk.json or .fcsv from 3D Slicer, or .pinned vertex indices).",
    "lm_file_b": "Optional matching landmark file for Mesh B (.mrk.json, .fcsv, or .pinned). Must be provided together with Landmark File A.",
    "lm_export_fmt": (
        "File format used by 'Export Multiparm -> Files':\n"
        "- 3D Slicer (.mrk.json): 3D coordinates compatible with 3D Slicer Markups.\n"
        "- Vertex Indices (.pinned): Exact vertex indices for this specific mesh connectivity."
    ),
    "lm_import_btn": "Load Landmark File A and B, snap coordinates to the nearest vertices on Input 0/1, and populate the Landmarks list above.",
    "lm_export_btn": "Save the landmarks picked in the list above to files in your Work Folder so you can reuse them or open them in 3D Slicer.",
    "lm_clear_btn": "Remove all entries from the Landmarks list above.",

    # --- Tab 4: Atlas & SSM ---
    "cohort_source": (
        "Where to get the collection of shapes for building the Atlas & SSM:\n"
        "- Wired SOP Inputs: Use all meshes wired into this node's inputs (2 to 64 shapes).\n"
        "- Directory or Manifest File: Read meshes (and optional sidecar landmark files) from a folder or text list on disk."
    ),
    "cohort_path": "Folder containing .vtk/.obj/.ply/.off cohort meshes, or a text manifest listing one mesh path per line (used when Cohort Source is Directory/Manifest).",
    "atlas_space": (
        "How subjects are aligned before computing the mean shape and PCA modes:\n"
        "- Shape Space: Removes position, rotation, and overall size differences (focuses purely on shape).\n"
        "- Form Space: Removes only position and rotation, preserving true physical size (e.g., mm)."
    ),
    "atlas_iters": "Number of outer Frechet-mean refinement passes (default 2: pass 1 builds the initial mean, pass 2 refines with fast warm-started alignment).",
    "pca_modes": (
        "How many principal component modes to export as .vtk meshes into pca_modes/. "
        "With N shapes there are at most N - 1 modes; leave at 0 (Auto) to export all available N - 1 modes."
    ),
    "pca_export_sd": (
        "Standard deviation range (+/-1 SD, +/-2 SD, or +/-3 SD) used when exporting PCA mode meshes "
        "(mode_XX_minus<SD>sd.vtk / mode_XX_plus<SD>sd.vtk) to pca_modes/."
    ),
    "mc_enable": (
        "Run Horn's Parallel Analysis (Monte Carlo PCA on isotropic Gaussian random cohorts of the same "
        "subject count N and shape-space dimension 3V - 7) to estimate the noise floor. "
        "Modes explaining less variance than noise are marked [NOISE] and automatically hidden in the slider list."
    ),
    "mc_method": (
        "Statistical null model for Parallel Analysis:\n"
        "- 3D-Vertex Permutation (Buja-Eyuboglu, Rigorous — Recommended): Non-parametric and SO(3) rotation-invariant. "
        "Permutes each vertex's 3D displacement vector independently across subjects, preserving exact per-vertex variance while destroying cross-vertex correlations.\n"
        "- Isotropic Gaussian (Horn-Wishart): Parametric null assuming equal i.i.d. Gaussian noise at every vertex (instant Bartlett Wishart sampling)."
    ),
    "mc_trials": "Number of Monte Carlo simulations to run (default 1000). Higher values give smoother 95th-percentile noise estimates.",
    "mc_threshold": (
        "How strictly to threshold against Monte Carlo noise:\n"
        "- 95th Percentile (Recommended): Retain a PCA mode only if it explains more variance than 95% of random noise cohorts.\n"
        "- Mean Noise: Retain any mode explaining more variance than the average noise cohort."
    ),
    "mc_seed": "Fixed random seed for reproducible Monte Carlo noise estimates (set to 0 for a fresh random seed every run).",
    "mc_run_btn": "Recompute the Monte Carlo noise floor on the loaded SSM and update the active Mode sliders without re-running the Atlas solve.",
    "ssm_active_modes": "Internal count of retained PCA modes in the loaded SSM, used to hide unused or below-noise Mode sliders.",
    "ssm_summary": "Displays how many subjects and PCA modes (max N - 1) are in the loaded Statistical Shape Model, plus each mode's percent explained variance.",
    "export_pca_btn": "Immediately write +/-1, +/-2, or +/-3 SD .vtk meshes for the loaded SSM into pca_modes/ without re-running the Atlas solve.",
    "atlas_template": (
        "Optional starting template subject (filename or 0-based index). "
        "Leave blank to automatically pick the most central (medoid) subject in the cohort."
    ),
    "atlas_model_dir": (
        "Path to a previously exported Work Folder, atlas_out/ folder, or ssm_session.json file. "
        "Leave blank to use the Atlas built in this node's Work Folder, then click 'Load Saved SSM' to manipulate its PCs immediately."
    ),
    "load_ssm_btn": (
        "Load a previously built SSM from Atlas Model Dir (or Work Folder) directly into the live PCA Mode Explorer—no wired input meshes required. "
        "Automatically restores Parallel Analysis settings and saved PC slider values from ssm_session.json if present."
    ),
    "save_ssm_btn": (
        "Write ssm_session.json (recording the SSM bundle paths, Parallel Analysis settings, and your current PC 1-6 slider pose) "
        "to the Work Folder so you can re-import and continue manipulating the PCs in any future Houdini session."
    ),
    "atlas_view": (
        "Choose what to view in Atlas & SSM mode:\n"
        "- PCA Mode Explorer: Deform the average shape live with the Mode 1-6 sliders.\n"
        "- Correspondence QA (Deformed Atlas vs Subject): Compare the Atlas Template and each subject's deformed Atlas against its original target subject mesh (aligned in the exact GPA frame) with bidirectional P2T surface-error heatmaps, distortion metrics, checkerboard/iso-stripes, and contact-sheet grids.\n"
        "- PCA K-Mode Reconstruction vs Deformed Atlas: Compare a subject's K-mode PCA reconstruction against its full deformed Atlas to evaluate SSM compactness and truncation residuals.\n"
        "- Mean <-> Subject Morph: Blend between the average template and any individual cohort subject.\n"
        "- Frechet Mean Template: View the undeformed average shape.\n"
        "- Wired Cohort Inputs: Preview all raw wired input meshes together."
    ),
    "atlas_color": (
        "Color the Atlas mesh by:\n"
        "- RMS Displacement (mm): Average shape variation across the cohort at each vertex.\n"
        "- Pointwise Variance: Total 3D coordinate variance at each vertex.\n"
        "- Mode Displacement (mm): How far each vertex moved from the mean under your current PCA slider settings.\n"
        "- None: Uncolored surface."
    ),
    "pca_mode_1": "Deform the average shape along Principal Component 1 (the largest mode of shape variation) in standard deviations (-3 to +3 SD).",
    "pca_mode_2": "Deform the average shape along Principal Component 2 in standard deviations (-3 to +3 SD).",
    "pca_mode_3": "Deform the average shape along Principal Component 3 in standard deviations (-3 to +3 SD).",
    "pca_mode_4": "Deform the average shape along Principal Component 4 in standard deviations (-3 to +3 SD).",
    "pca_mode_5": "Deform the average shape along Principal Component 5 in standard deviations (-3 to +3 SD).",
    "pca_mode_6": "Deform the average shape along Principal Component 6 in standard deviations (-3 to +3 SD).",
    "reset_pca_btn": "Reset all PCA Mode sliders (Modes 1-6) back to 0.0 (the undeformed average shape).",
    "export_qa_btn": (
        "Compute and export a full-cohort QA summary table (qa_export/cohort_qa_summary.csv) and "
        "per-subject QA-annotated VTK meshes (<name>_qa.vtk with surface_error_mm, displacement_mm, "
        "log_area_ratio, sym_dirichlet, is_inverted, and pca_residual_mm) for ParaView or publication."
    ),
    "atlas_subject_driver": (
        "Choose how to step through cohort subjects in Correspondence QA, PCA Recon, or Mean <-> Subject Morph views:\n"
        "- Manual Subject Index: Pick a single subject with the Subject Index slider.\n"
        "- Houdini Timeline ($F): Scrub Houdini's timeline (frame = Start Frame + subject_idx) to flipbook through the entire cohort."
    ),
    "atlas_start_frame": "First Houdini timeline frame corresponding to Subject 0 when Subject Driven By is set to Timeline ($F).",
    "atlas_subject_idx": "0-based index of which cohort subject to inspect in 'Correspondence QA', 'PCA K-Mode Reconstruction', or 'Mean <-> Subject Morph' view.",
    "atlas_morph_t": "Blend from the average template (0.0) to the selected cohort subject (1.0) in 'Mean <-> Subject Morph' view.",
    "atlas_qa_display": (
        "Layout for Correspondence QA view:\n"
        "- Overlay (Deformed Atlas + Subject): Superimposes the deformed Atlas directly on the GPA-aligned original subject mesh to spot any surface gaps or misalignment.\n"
        "- Side-by-Side (Atlas | Deformed | Subject): Places the undeformed Atlas Template (left), Deformed Atlas (center), and Original Subject (right) side-by-side.\n"
        "- Cohort Contact-Sheet Grid (All Subjects): Lays out all N deformed cohort subjects in a 2D grid for at-a-glance outlier detection.\n"
        "- Deformed Atlas Only / Original Subject Only: Isolate either mesh while keeping identical framing."
    ),
    "atlas_qa_color": (
        "Color scheme for Correspondence QA view:\n"
        "- Surface Error Heatmap (P2T mm): Exact bidirectional point-to-triangle distance (Viridis) on both the deformed Atlas and aligned Subject.\n"
        "- Two-Tone (Cyan Atlas vs Orange Subject): Classic high-contrast registration check—tight fit shows clean marbling, gaps show solid patches.\n"
        "- Correspondence Map (Template RGB): Maps undeformed Atlas 3D coordinates to RGB so you can verify anatomical regions match without twisting or sliding.\n"
        "- Deformation from Mean (mm): Colors by distance moved from the Frechet mean template.\n"
        "- Area Distortion (log2 Area Ratio): Cool-Warm diverging map (blue = compression, white = isometric, red = expansion).\n"
        "- Shear / Fold-Over (Sym. Dirichlet + Magenta): Viridis map of isometric distortion with bright magenta highlighting any inverted/folded triangles.\n"
        "- Template Checkerboard / Iso-Stripes: Procedural 3D pattern evaluated on the undeformed Atlas and mapped 1-to-1 to reveal tangential sliding or shear."
    ),
    "atlas_qa_color_scale": (
        "Choose how heatmap colors are scaled:\n"
        "- Auto (Per-Subject Max): Stretches the colormap to each subject's own range.\n"
        "- Fixed Max (Cohort-Comparable): Locks the upper bound to Fixed Max across all subjects so colors mean the exact same error everywhere."
    ),
    "atlas_qa_color_max": "Fixed upper bound (in mm for error/displacement, or abs log2 ratio / SD excess for distortion) when Colorbar Scale is set to Fixed Max.",
    "atlas_qa_pattern_freq": "Spatial frequency (cycles across the bounding box) for Template Checkerboard and Template Iso-Stripes QA coloring.",
    "atlas_pca_k": "Number of leading PCA modes (K) used to reconstruct the selected subject in 'PCA K-Mode Reconstruction' view (0 = Fréchet mean only).",
    "atlas_pca_recon_layout": (
        "Layout for PCA K-Mode Reconstruction view:\n"
        "- Overlay (K-Mode Recon + Deformed Atlas): Superimposes the K-mode PCA reconstruction (colored by pca_residual_mm) against the translucent full deformed Atlas.\n"
        "- Side-by-Side (Deformed Atlas | K-Mode Recon): Places the full deformed Atlas (left) next to the K-mode reconstruction (right).\n"
        "- K-Mode Reconstruction Only: Isolate the K-mode reconstruction mesh."
    ),
    "atlas_qa_subject_alpha": "Opacity (Alpha) of the reference mesh (original target subject or full deformed Atlas) in Overlay layout so you can see through to the primary mesh underneath.",

    # --- Tab 5: Group Stats ---
    "gs_source": (
        "Where to read subject group/factor assignments:\n"
        "- In-HDA Subject Table: Edit factor labels directly in the multiparm table below (ideal for small-to-medium cohorts).\n"
        "- CSV File: Read subject, factor_a, optional factor_b, and optional subject_id columns from an external CSV (ideal for large cohorts)."
    ),
    "gs_design": (
        "Statistical model design:\n"
        "- 1-Way (2+ Groups): Compare 2 or more levels of Factor A (Shape ~ Factor A).\n"
        "- 2-Way Factorial (Factor A x Factor B): Test main effects of Factor A, Factor B, and their interaction (Shape ~ A + B + A:B), automatically using split-plot permutations if Subject ID repeats across Factor B."
    ),
    "gs_factor_a_name": "Custom display label for Factor A used in reports and CSV headers (e.g., 'Group', 'Diagnosis', 'Sex').",
    "gs_factor_b_name": "Custom display label for Factor B in 2-Way designs (e.g., 'Condition', 'Timepoint', 'Maneuver', 'Load').",
    "gs_csv_path": "Path to a CSV file containing 'subject' and factor columns ('factor_a' / custom name, optional 'factor_b', 'subject_id', 'include').",
    "gs_populate_btn": "Auto-fill the Subject Factor Assignments table with all subjects from the loaded Atlas & SSM.",
    "gs_autotag_btn": "Attempt to infer Factor A (and Factor B / Subject ID in 2-Way mode) from wired SOP attributes or underscore/hyphen-separated subject filenames.",
    "gs_import_csv_btn": "Load rows from Group CSV File into the editable In-HDA Subject Table.",
    "gs_export_csv_btn": "Save the current In-HDA Subject Table to <atlas_dir>/group_design.csv for reuse or external analysis.",
    "gs_num_subjects": "Per-subject factor assignments for statistical group and factorial comparisons.",
    "gs_subj_name#": "Subject name matching atlas_report.json / subjects/*_resampled.vtk.",
    "gs_factor_a#": "Factor A level for this subject (e.g., 'Control', 'Patient').",
    "gs_factor_b#": "Factor B level for this subject in 2-Way factorial designs (e.g., 'Baseline', 'Loaded').",
    "gs_subj_id#": "Optional subject/patient identifier for repeated scans or paired designs. When identical IDs repeat, Leave-One-Subject-Out CV (LOSO-CV) and subject-restricted (whole-plot / split-plot) permutations are used automatically.",
    "gs_include#": "Uncheck to exclude this subject from the statistical comparison without rebuilding the Atlas.",
    "gs_k_modes": "Number of leading PCA modes used for Hotelling's T^2 / Pillai's trace, mode-by-mode tests, and Regularized LDA (0 = automatically use the Parallel Analysis retained mode count).",
    "gs_n_perms": "Number of permutations for RRPP Procrustes ANOVA, Hotelling's T^2 / Pillai's trace, per-mode tests, and LDA significance (default 1000).",
    "gs_alpha": "Significance threshold alpha used for reporting flags and FDR vertex significance masking (default 0.05).",
    "gs_seed": "Fixed random seed for reproducible permutation p-values (set to 0 for a fresh random seed).",
    "gs_vertex_fwer": "Also compute permutation max-T^2 family-wise error rate (FWER) adjusted p-values across all vertices (more conservative than BH-FDR; adds ~1-3s).",
    "gs_contrast_factor": "Which factor defines the pairwise Level A vs Level B contrast for LDA, vertex-wise surface testing, and viewport morphing in 2-Way designs.",
    "gs_level_a": "First level for the pairwise contrast (leave blank to automatically pick the first sorted level).",
    "gs_level_b": "Second level for the pairwise contrast (leave blank to automatically pick the second sorted level).",
    "gs_run_btn": "Run 1-Way or 2-Way RRPP Procrustes ANOVA, multivariate PC test, FDR mode-by-mode tests, LOO/LOSO-CV Regularized LDA, vertex-wise Hotelling's T^2, and centroid-size check.",
    "gs_export_btn": "Export group_stats_summary.csv, group_modes.csv, group_vertex_stats.vtk, and per-level mean VTKs into <atlas_dir>/group_stats_export/.",
    "gs_report": "Summary of omnibus RRPP Procrustes ANOVA, multivariate PC test, centroid-size allometry check, cross-validated LDA, vertex-wise FDR hits, and mode-by-mode tests.",
    "gs_map_layout": "Viewport layout when Explorer View is set to 'Group Comparison Map': Mean Atlas Difference Map, Side-by-Side (Level A | Diff | Level B), or Overlay.",
    "gs_map_color": "Vertex coloring for 'Group Comparison Map': Signed Normal Difference (mm, Cool-Warm), Mean Difference Magnitude (mm), FDR Significance Mask, or Vertex Hotelling's T^2.",
    "gs_morph_mode": "Direction for 'Group Morph (Level A <-> Level B)': raw Group Mean Difference vector or Regularized LDA Discriminant Axis.",
    "gs_morph_t": "Morph blend from Level A (0.0) through midpoint (0.5) to Level B (1.0) in 'Group Morph' view.",
    "gs_morph_exag": "Geometric exaggeration multiplier (1.0 = true physical difference, >1.0 amplifies subtle anatomical shifts for visualization).",

    # --- Tab 6: Projection ---
    "project_mesh_file": (
        "Optional path to a new subject mesh (.vtk/.obj/.ply/.off) to project onto the Atlas. "
        "Leave blank to use the mesh wired into Input 0."
    ),
    "project_color_residual": (
        "Color the projected mesh by 'residual_mm' (the local error that the PCA shape model could not explain), "
        "highlighting anatomical anomalies or out-of-distribution regions."
    ),

    # --- Tab 6: Topology & Solver ---
    "check_topo_btn": (
        "Inspect all wired input meshes for vertex/face counts, disconnected pieces, holes (boundary loops b), "
        "and handles (genus g). Shapes should share the same genus g and boundary count b before solving."
    ),
    "show_boundary_loops": "Highlight open boundary edges/holes in bright red on the input mesh so you can spot unintended holes before solving.",
    "topology_report": "Summary of vertex/face counts, connected components, genus (g), and open boundary loops (b) for every wired input.",
    "init_mode": (
        "How the solver creates the starting guess before optimization:\n"
        "- Auto: Recommended default (0-landmark automatic initialization).\n"
        "- Spectral / Procrustes / Closest: Alternative initializers if Auto struggles on an unusual shape."
    ),
    "solver_res_mode": (
        "Controls speed vs. memory for large meshes:\n"
        "- Auto: Automatically uses Coarse-to-Fine for high-genus meshes with >2,500 vertices.\n"
        "- Coarse-to-Fine + Banded: Fast, low-memory multi-resolution solve.\n"
        "- Dense: Full-resolution direct solve (best only for small meshes)."
    ),
    "coarse_target": "Target vertex count for the coarse level when Coarse-to-Fine mode is active (default 1600).",
    "band_rings": "Number of vertex neighborhood rings for the sparse banded refinement pass (0 = choose automatically).",
    "eps": "Regularization parameter epsilon controlling map smoothness (0 = use the solver's built-in default).",
    "max_iters": "Maximum optimizer iterations per stage (0 = use the solver's built-in default).",
    "eps_schedule": "Optional comma-separated coarse-to-fine epsilon schedule (e.g., '0.5,0.1,0.02'). Leave blank for default.",
    "keep_largest_component": (
        "Automatically discard small floating mesh islands (common after marching-cubes segmentation) "
        "and keep only the main connected surface."
    ),
    "allow_incomplete": (
        "If enabled, treat a QA gate failure (exit code 3) as a completed run instead of flagging FAIL. "
        "Useful when inspecting partial or difficult registrations."
    ),
    "threads": "Number of CPU threads for parallel solver stages (0 = automatically use all available CPU cores).",
    "atlas_workers": (
        "Number of cohort subjects to register concurrently during Atlas & SSM builds "
        "(default 2 for faster multi-core runs; raise to 3-4 on 16+ GB Macs for larger cohorts, "
        "0 = memory-capped auto <= 1.4 GB, 1 = sequential)."
    ),
    "early_stop_iter1": (
        "Enabled by default for speed: allows the Atlas solver to stop after outer iteration 1 "
        "if the Frechet mean template shift is already below tolerance, skipping an unnecessary second pass."
    ),
    "compute_loo": (
        "Compute Leave-One-Out (LOO) generalization error curves in ssm_model.json during SSM builds. "
        "Off by default (--no-loo) for fastest SSM generation; enable when you need LOO generalization metrics."
    ),
    "ssm_val_samples": "Number of synthetic Monte Carlo shapes drawn from the fitted Gaussian PCA model to estimate SSM Specificity (mm) per mode count K (default 200).",
    "ssm_val_btn": "Compute the standard 3-metric SSM Validation Triad (Compactness %, LOO/LOSO Generalization mm, and Monte Carlo Specificity mm), write ssm_validation_triad.csv, and update SSM Summary.",
    "gs_cov_name": "Optional continuous covariate label (e.g., 'Age', 'BMI', 'Time_Months', 'Load_N'). Values can be entered in the table's Covariate column or read from CSV.",
    "gs_cov_allometry": "Automatically include log(CentroidSize) as a continuous covariate in Procrustes MANCOVA to control for static allometry (size-related shape variation).",
    "gs_longitudinal": "Include a Group x Time interaction term in the MANCOVA model when a continuous time covariate is supplied, testing whether groups follow different shape trajectories over time.",
    "gs_target_field": (
        "Select which anatomical field to analyze in Group Stats:\n"
        "- 3D Shape Coordinates: Full 3D vertex coordinates and PCA modes.\n"
        "- Local Wall Thickness: Ray-cast opposing-wall thickness (mm) per vertex.\n"
        "- Mean / Gaussian Curvature: Intrinsic cotangent H / Gauss-Bonnet K scalar field per vertex."
    ),
    "gs_cov_val#": "Optional numeric covariate value for this subject (e.g., age, BMI, timepoint, or load). Leave blank if unused.",
    "topo_drop_islands": "When running Auto-Clean Small Defects, remove disconnected small floating mesh islands and keep only the largest connected component.",
    "topo_max_hole_diam": "Maximum boundary loop diameter (mm) to automatically cap with a centroid fan during Auto-Clean Small Defects (0 = leave all holes open).",
    "clean_topo_btn": "Run automated small-defect topological pre-cleaning on wired inputs (removing floating islands and capping small pinholes) and write *_cleaned.vtk files into <work_dir>/cleaned_inputs/ with a before/after (V, F, comp, g, b) audit.",
    "extra_cli_args": "Advanced: any additional command-line flags passed straight through to implicit-minimal-matcher.",
}


def _apply_tooltips(ptg):
    """Attach novice-friendly tooltips to every non-separator/non-tab parameter."""
    missing = []

    def _walk(templates):
        out = []
        for t in templates:
            kind = t.type()
            if kind == hou.parmTemplateType.Folder:
                if t.name() in _PARM_HELP:
                    t.setHelp(_PARM_HELP[t.name()])
                children = _walk(t.parmTemplates())
                t.setParmTemplates(children)
            elif kind != hou.parmTemplateType.Separator:
                h = _PARM_HELP.get(t.name())
                if h:
                    t.setHelp(h)
                else:
                    missing.append(t.name())
            out.append(t)
        return out

    new_entries = _walk(ptg.entries())
    ptg.clear()
    for e in new_entries:
        ptg.append(e)
    if missing:
        raise RuntimeError(f"Missing tooltips for parameters: {missing}")


def build():
    os.makedirs(SCRIPT_DIR, exist_ok=True)
    if os.path.exists(HDA_FILE):
        os.remove(HDA_FILE)

    obj = hou.node("/obj")
    tmp_geo = obj.createNode("geo", "__ims_build_tmp")
    try:
        subnet = tmp_geo.createNode("subnet", "ims_builder")
        py_sop = subnet.createNode("python", "ims_cook")
        py_sop.parm("python").set(INTERNAL_COOK_SCRIPT)
        py_sop.setInput(0, subnet.indirectInputs()[0])

        out0 = subnet.createNode("output", "output0")
        out0.parm("outputidx").set(0)
        out0.setInput(0, py_sop)
        out0.setDisplayFlag(True)
        out0.setRenderFlag(True)

        aux_specs = (
            (1, "ims_aux_template", "output1"),
            (2, "ims_aux_deformed", "output2"),
            (3, "ims_aux_subject", "output3"),
        )
        for slot, py_name, out_name in aux_specs:
            aux_py = subnet.createNode("python", py_name)
            aux_py.parm("python").set(_aux_cook_script(slot))
            aux_py.setInput(0, subnet.indirectInputs()[0])
            out_n = subnet.createNode("output", out_name)
            out_n.parm("outputidx").set(slot)
            out_n.setInput(0, aux_py)

        subnet.layoutChildren()

        hda_node = subnet.createDigitalAsset(
            name=NODE_TYPE_NAME,
            hda_file_name=HDA_FILE,
            description=NODE_LABEL,
            min_num_inputs=0,
            max_num_inputs=64,
        )
        defn = hda_node.type().definition()
        defn.setParmTemplateGroup(_build_parm_template_group())
        defn.addSection("PythonModule", _assemble_python_module())
        defn.updateFromNode(hda_node)
        defn.save(HDA_FILE)
        hou.hda.installFile(HDA_FILE)
        print(f"Built and installed {NODE_TYPE_NAME} -> {HDA_FILE}")
    finally:
        tmp_geo.destroy()


if __name__ == "__main__" or "__file__" not in globals():
    build()
