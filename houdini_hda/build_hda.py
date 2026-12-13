"""Build script for Sop: stevenabramowitch::dev::ImplicitMinimalSurfaces::1.0 (.hdanc).

Run from the checkout with hython houdini_hda/build_hda.py

Creates:
    <SCRIPT_DIR>/sop_stevenabramowitch.dev.ImplicitMinimalSurfaces.1.0.hdanc
"""

import os
import hou

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(SCRIPT_DIR, "src")
HDA_FILE = os.path.join(
    SCRIPT_DIR,
    "sop_stevenabramowitch.dev.ImplicitMinimalSurfaces.1.0.hdanc",
)
NODE_TYPE_NAME = "stevenabramowitch::dev::ImplicitMinimalSurfaces::1.0"
NODE_LABEL = "Implicit Minimal Surfaces (Dev)"
DEFAULT_BINARY = ""  # Resolve on the machine running this asset.


def _assemble_python_module():
    order = [
        "ims_io.py",
        "ims_legend.py",
        "ims_topology.py",
        "ims_stats_core.py",
        "ims_multipart.py",
        "ims_curves.py",
        "ims_group_stats.py",
        "ims_runner.py",
        "ims_cook.py",
        "ims_plots.py",
    ]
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
    "mode", "geom_type", "result_version", "passthrough",
    "pairwise_view", "pairwise_color",
    "pairwise_qa_display", "pairwise_qa_color", "pairwise_qa_color_scale",
    "pairwise_qa_color_max", "pairwise_qa_pattern_freq", "pairwise_qa_target_alpha",
    "morph_driver", "morph_start_frame",
    "morph_t", "morph_mode",
    "morph_procrustes", "morph_align_scale",
    "show_landmarks", "num_landmarks", "show_boundary_loops",
    "atlas_num_lm_groups", "atlas_num_lm_files", "atlas_template_lm_file",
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
    "show_legend",
    "legend_scene_side", "legend_scene_scale", "legend_scene_flip",
    "legend_scene_offsetx", "legend_scene_offsety", "legend_scene_offsetz",
    "legend_ticks", "legend_digits",
    "legend_text_colorr", "legend_text_colorg", "legend_text_colorb",
    "show_labels", "label_anchor", "label_size", "label_show_filenames",
    "label_offsetx", "label_offsety", "label_offsetz",
    "label_scene_flip",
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
        "node.hdaModule().on_landmarks_changed({'node': node})\n"
    )


def _atlas_select_action_script():
    return (
        "import soputils\n"
        "node = kwargs['node']\n"
        "pname = kwargs['parm'].name()\n"
        "parts = pname.split('_')\n"
        "g_idx = parts[-2] if len(parts) >= 2 else '1'\n"
        "r_idx = parts[-1] if len(parts) >= 1 else '1'\n"
        "lm_type_parm = node.parm(f'atlas_lm_type{g_idx}')\n"
        "is_curve = (lm_type_parm is not None and lm_type_parm.evalAsString() == 'curve')\n"
        "s_idx_parm = node.parm(f'atlas_lm_subj_idx_{g_idx}_{r_idx}')\n"
        "in_idx = int(s_idx_parm.eval()) if s_idx_parm is not None else 0\n"
        "kwargs['geometrytype'] = (hou.geometryType.Points,)\n"
        "kwargs['inputindex'] = in_idx\n"
        "kwargs['ordered'] = is_curve\n"
        "soputils.selectGroupParm(kwargs)\n"
        "node.hdaModule().on_atlas_landmarks_changed({'node': node})\n"
    )


def _hide(parm, expr):
    if (
        isinstance(parm, hou.FolderParmTemplate)
        and parm.folderType() == hou.folderType.Tabs
        and hasattr(parm, "setTabConditional")
    ):
        parm.setTabConditional(hou.parmCondType.HideWhen, expr)
    parm.setConditional(hou.parmCondType.HideWhen, expr)
    return parm


def _build_parm_template_group():
    ptg = hou.ParmTemplateGroup()

    def _btn(name, label, cb, join=False, hide=None):
        t = hou.ButtonParmTemplate(
            name, label,
            script_callback=cb,
            script_callback_language=hou.scriptLanguage.Python,
        )
        t.setJoinWithNext(join)
        if hide:
            _hide(t, hide)
        return t

    # =========================================================================
    # Tab 1: Setup & Run  (Pre-solve inputs & execution ONLY)
    # =========================================================================
    tab_setup = hou.FolderParmTemplate("tab_run", "Setup & Run", folder_type=hou.folderType.Tabs)

    p_mode = hou.MenuParmTemplate(
        "mode", "Mode",
        menu_items=("pairwise", "atlas", "project"),
        menu_labels=("Pairwise Matching", "Cohort Atlas & SSM", "Out-of-Sample Projection"),
        default_value=0,
    )
    tab_setup.addParmTemplate(p_mode)

    p_gtype = hou.MenuParmTemplate(
        "geom_type", "Geometry Type",
        menu_items=("surface", "curve"),
        menu_labels=("3D Surface Meshes (IMS C++ Solver)", "2D / 3D Curves (Elastic SRVF — HDA Only)"),
        default_value=0,
    )
    tab_setup.addParmTemplate(p_gtype)

    p_cns = _hide(
        hou.IntParmTemplate("curve_n_samples", "Curve Resample Points", 1, default_value=(128,), min=16, max=1024),
        "{ geom_type == surface }",
    )
    p_cns.setJoinWithNext(True)
    tab_setup.addParmTemplate(p_cns)

    p_ccl = _hide(
        hou.MenuParmTemplate(
            "curve_closed", "Curve Closure",
            menu_items=("auto", "open", "closed"),
            menu_labels=("Auto-Detect", "Open Curves", "Closed Loops"),
            default_value=0,
        ),
        "{ geom_type == surface }",
    )
    tab_setup.addParmTemplate(p_ccl)

    p_bin = _hide(
        hou.StringParmTemplate(
            "matcher_bin", "Matcher Binary", 1,
            default_value=(DEFAULT_BINARY,),
            string_type=hou.stringParmType.FileReference,
            file_type=hou.fileType.Any,
        ),
        "{ geom_type == curve }",
    )
    tab_setup.addParmTemplate(p_bin)

    p_wdir = hou.StringParmTemplate(
        "work_dir", "Work Folder", 1,
        default_value=("",),
        string_type=hou.stringParmType.FileReference,
        file_type=hou.fileType.Directory,
    )
    tab_setup.addParmTemplate(p_wdir)

    # --- Pairwise Run Inputs ---
    tab_setup.addParmTemplate(hou.SeparatorParmTemplate("sep_setup_pw"))
    _pw_surf_hide = "{ mode != pairwise } { geom_type == curve }"
    tab_setup.addParmTemplate(_hide(
        hou.StringParmTemplate(
            "mesh_a_file", "Mesh A File (blank = Input 0)", 1, default_value=("",),
            string_type=hou.stringParmType.FileReference,
        ),
        _pw_surf_hide,
    ))
    tab_setup.addParmTemplate(_hide(
        hou.StringParmTemplate(
            "mesh_b_file", "Mesh B File (blank = Input 1)", 1, default_value=("",),
            string_type=hou.stringParmType.FileReference,
        ),
        _pw_surf_hide,
    ))
    tab_setup.addParmTemplate(_hide(
        hou.StringParmTemplate(
            "phi_file", "Explicit .phi Homology Map (optional)", 1, default_value=("",),
            string_type=hou.stringParmType.FileReference,
        ),
        _pw_surf_hide,
    ))
    p_emorph = _hide(
        hou.ToggleParmTemplate("export_morph", "Export Morph Frames on Solve", default_value=True),
        "{ mode != pairwise }",
    )
    p_emorph.setJoinWithNext(True)
    tab_setup.addParmTemplate(p_emorph)
    tab_setup.addParmTemplate(_hide(
        hou.IntParmTemplate("morph_frames", "Frames", 1, default_value=(11,), min=2, max=100),
        "{ mode != pairwise } { export_morph == 0 }",
    ))

    # --- Atlas & SSM Run Inputs ---
    tab_setup.addParmTemplate(_hide(
        hou.MenuParmTemplate(
            "cohort_source", "Cohort Source",
            menu_items=("inputs", "folder"),
            menu_labels=("Wired SOP Inputs (2..64)", "Directory or Manifest File"),
            default_value=0,
        ),
        "{ mode != atlas } { geom_type == curve }",
    ))
    tab_setup.addParmTemplate(_hide(
        hou.StringParmTemplate(
            "cohort_path", "Cohort Directory / Manifest", 1, default_value=("",),
            string_type=hou.stringParmType.FileReference,
            file_type=hou.fileType.Any,
        ),
        "{ mode != atlas } { cohort_source == inputs } { geom_type == curve }",
    ))
    tab_setup.addParmTemplate(_hide(
        hou.MenuParmTemplate(
            "atlas_space", "GPA Space",
            menu_items=("shape", "form"),
            menu_labels=("Shape Space (Rigid + Scale)", "Form Space (Rigid Only, Physical mm)"),
            default_value=0,
        ),
        "{ mode != atlas }",
    ))
    p_ait = _hide(
        hou.IntParmTemplate("atlas_iters", "Atlas Iterations", 1, default_value=(2,), min=1, max=10),
        "{ mode != atlas }",
    )
    p_ait.setJoinWithNext(True)
    tab_setup.addParmTemplate(p_ait)
    tab_setup.addParmTemplate(_hide(
        hou.IntParmTemplate("pca_modes", "Export PCA Modes (0=all N-1)", 1, default_value=(0,), min=0, max=63),
        "{ mode != atlas }",
    ))
    tab_setup.addParmTemplate(_hide(
        hou.StringParmTemplate(
            "atlas_template", "Custom Atlas / Template Mesh (blank = auto medoid)", 1, default_value=("",),
            string_type=hou.stringParmType.FileReference,
            file_type=hou.fileType.Any,
        ),
        "{ mode != atlas } { geom_type == curve }",
    ))
    tab_setup.addParmTemplate(_hide(
        hou.MenuParmTemplate(
            "atlas_template_mode", "Custom Template Mode",
            menu_items=("initial", "fixed"),
            menu_labels=("Use as Initial Template (Update to Fréchet Mean)", "Keep Template Fixed (Register Cohort Directly)"),
            default_value=0,
        ),
        "{ mode != atlas } { geom_type == curve } { atlas_template == \"\" }",
    ))
    tab_setup.addParmTemplate(_hide(
        hou.StringParmTemplate(
            "atlas_model_dir", "Atlas Model Dir (blank = Work Folder)", 1, default_value=("",),
            string_type=hou.stringParmType.FileReference,
            file_type=hou.fileType.Directory,
        ),
        "{ mode == pairwise }",
    ))
    tab_setup.addParmTemplate(_btn(
        "load_ssm_btn", "Load Saved SSM", "hou.phm().load_ssm_button(kwargs)",
        join=True, hide="{ mode != atlas }",
    ))
    tab_setup.addParmTemplate(_btn(
        "save_ssm_btn", "Save SSM State", "hou.phm().save_ssm_button(kwargs)",
        hide="{ mode != atlas }",
    ))

    # --- Projection Run Inputs ---
    tab_setup.addParmTemplate(_hide(
        hou.StringParmTemplate(
            "project_mesh_file", "Subject Mesh File (blank = Input 0)", 1, default_value=("",),
            string_type=hou.stringParmType.FileReference,
        ),
        "{ mode != project }",
    ))

    for key, label in (
        ("project_template_lm", "Template Landmarks (optional)"),
        ("project_subject_lm", "Subject Landmarks (optional)"),
    ):
        tab_setup.addParmTemplate(_hide(
            hou.StringParmTemplate(key, label, 1, default_value=("",),
                                   string_type=hou.stringParmType.FileReference),
            "{ mode != project } { geom_type == curve }",
        ))

    # --- Execution & Status ---
    tab_setup.addParmTemplate(hou.SeparatorParmTemplate("sep_run1"))
    tab_setup.addParmTemplate(_btn("run_btn", "Run Solver", "hou.phm().run_solver(kwargs)", join=True))
    tab_setup.addParmTemplate(_btn("cancel_btn", "Cancel", "hou.phm().cancel_solver(kwargs)", join=True))
    tab_setup.addParmTemplate(_btn("reload_btn", "Reload Result", "hou.phm().reload_result(kwargs)"))
    tab_setup.addParmTemplate(_btn("show_log_btn", "View Log", "hou.phm().show_log(kwargs)", join=True))
    tab_setup.addParmTemplate(_btn("open_dir_btn", "Open Work Folder", "hou.phm().open_work_dir(kwargs)", join=True))
    tab_setup.addParmTemplate(_btn("clear_btn", "Delete Generated Files", "hou.phm().clear_files(kwargs)"))

    tab_setup.addParmTemplate(hou.SeparatorParmTemplate("sep_run2"))
    p_bg = hou.ToggleParmTemplate("background", "Run in Background", default_value=True)
    p_bg.setJoinWithNext(True)
    tab_setup.addParmTemplate(p_bg)
    tab_setup.addParmTemplate(hou.ToggleParmTemplate("autoload", "Load Result When Finished", default_value=True))

    p_pass = hou.MenuParmTemplate(
        "passthrough", "Before First Run Show",
        menu_items=("input0", "empty"),
        menu_labels=("Input 0 Passthrough", "Empty Geometry"),
        default_value=0,
    )
    tab_setup.addParmTemplate(p_pass)

    p_status = hou.StringParmTemplate("status", "Status", 1, default_value=("Ready",))
    tab_setup.addParmTemplate(p_status)

    p_qa = hou.StringParmTemplate("qa_report", "QA Verdict & Report", 1, default_value=("",))
    p_qa.setTags({"editor": "1", "editorlines": "4-10"})
    tab_setup.addParmTemplate(p_qa)

    p_ver = hou.IntParmTemplate("result_version", "Result Version", 1, default_value=(0,), min=0, is_hidden=True)
    tab_setup.addParmTemplate(p_ver)

    ptg.append(tab_setup)

    # =========================================================================
    # Tab 2: Landmarks  (Pairwise & Cohort Atlas 3D Surface Modes)
    # =========================================================================
    tab_lm = hou.FolderParmTemplate("tab_landmarks", "Landmarks", folder_type=hou.folderType.Tabs)
    _hide(tab_lm, "{ mode == project } { geom_type == curve }")

    # --- Pairwise Landmarks ---
    p_lm_src = _hide(
        hou.StringParmTemplate(
            "lm_active_source", "Active Landmark Source", 1,
            default_value=("None — automatic 0-landmark solve",),
        ),
        "{ mode != pairwise }",
    )
    tab_lm.addParmTemplate(p_lm_src)

    mp_lm = _hide(
        hou.FolderParmTemplate(
            "num_landmarks", "Picked Landmarks", folder_type=hou.folderType.MultiparmBlock
        ),
        "{ mode != pairwise }",
    )
    mp_lm.setScriptCallback("hou.phm().on_landmarks_changed(kwargs)")
    mp_lm.setScriptCallbackLanguage(hou.scriptLanguage.Python)
    mp_lm.addParmTemplate(hou.StringParmTemplate("lm_label#", "Label", 1, default_value=("L-#",)))
    mp_lm.addParmTemplate(hou.MenuParmTemplate(
        "lm_type#", "Type",
        menu_items=("point", "curve"),
        menu_labels=("Point", "Geodesic Curve (Ordered)"),
        default_value=0,
    ))
    p_lma = hou.StringParmTemplate(
        "lm_a#", "Mesh A Points (Input 0)", 1, default_value=("",),
        script_callback="hou.phm().on_landmarks_changed(kwargs)",
        script_callback_language=hou.scriptLanguage.Python,
    )
    p_lma.setTags({
        "script_action": _select_action_script(0),
        "script_action_help": "Pick point(s) on Mesh A (Input 0) in the viewport.",
        "script_action_icon": "BUTTONS_reselect",
    })
    mp_lm.addParmTemplate(p_lma)

    p_lmb = hou.StringParmTemplate(
        "lm_b#", "Mesh B Points (Input 1)", 1, default_value=("",),
        script_callback="hou.phm().on_landmarks_changed(kwargs)",
        script_callback_language=hou.scriptLanguage.Python,
    )
    p_lmb.setTags({
        "script_action": _select_action_script(1),
        "script_action_help": "Pick point(s) on Mesh B (Input 1) in the viewport.",
        "script_action_icon": "BUTTONS_reselect",
    })
    mp_lm.addParmTemplate(p_lmb)
    tab_lm.addParmTemplate(mp_lm)

    tab_lm.addParmTemplate(_hide(hou.SeparatorParmTemplate("sep_lm_io"), "{ mode != pairwise }"))
    p_lfa = _hide(
        hou.StringParmTemplate(
            "lm_file_a", "Landmark File A (.mrk.json/.fcsv/.pinned)", 1, default_value=("",),
            string_type=hou.stringParmType.FileReference,
            script_callback="hou.phm().on_landmarks_changed(kwargs)",
            script_callback_language=hou.scriptLanguage.Python,
        ),
        "{ mode != pairwise }",
    )
    p_lfb = _hide(
        hou.StringParmTemplate(
            "lm_file_b", "Landmark File B (.mrk.json/.fcsv/.pinned)", 1, default_value=("",),
            string_type=hou.stringParmType.FileReference,
            script_callback="hou.phm().on_landmarks_changed(kwargs)",
            script_callback_language=hou.scriptLanguage.Python,
        ),
        "{ mode != pairwise }",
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
    tab_lm.addParmTemplate(_btn("lm_import_btn", "Import Files -> Multiparm", "hou.phm().import_landmarks(kwargs)", join=True, hide="{ mode != pairwise }"))
    tab_lm.addParmTemplate(_btn("lm_export_btn", "Export Multiparm -> Files", "hou.phm().export_landmarks(kwargs)", join=True, hide="{ mode != pairwise }"))
    tab_lm.addParmTemplate(_btn("lm_clear_btn", "Clear All (Picked + Files)", "hou.phm().clear_landmarks(kwargs)", hide="{ mode != pairwise }"))

    # --- Cohort Atlas & SSM Landmarks ---
    p_alm_src = _hide(
        hou.StringParmTemplate(
            "atlas_lm_active_source", "Active Cohort Landmarks", 1,
            default_value=("None — automatic 0-landmark atlas solve",),
        ),
        "{ mode != atlas }",
    )
    tab_lm.addParmTemplate(p_alm_src)
    tab_lm.addParmTemplate(_btn(
        "atlas_lm_sync_btn", "Sync Subjects from Inputs / Folder",
        "hou.phm().sync_atlas_landmark_subjects(kwargs)", join=True, hide="{ mode != atlas }",
    ))
    tab_lm.addParmTemplate(_btn(
        "atlas_lm_export_btn", "Export Picked -> Files",
        "hou.phm().export_atlas_landmarks(kwargs)", join=True, hide="{ mode != atlas }",
    ))
    tab_lm.addParmTemplate(_btn(
        "atlas_lm_clear_btn", "Clear Cohort Landmarks",
        "hou.phm().clear_atlas_landmarks(kwargs)", hide="{ mode != atlas }",
    ))

    mp_alm = _hide(
        hou.FolderParmTemplate(
            "atlas_num_lm_groups", "Corresponding Landmark Groups",
            folder_type=hou.folderType.MultiparmBlock,
        ),
        "{ mode != atlas }",
    )
    mp_alm.setScriptCallback("hou.phm().on_atlas_landmarks_changed(kwargs)")
    mp_alm.setScriptCallbackLanguage(hou.scriptLanguage.Python)

    fld_agrp = hou.FolderParmTemplate(
        "atlas_lm_grp_fld#", "Landmark Group #",
        folder_type=hou.folderType.Collapsible,
    )
    p_albl = hou.StringParmTemplate("atlas_lm_label#", "Label", 1, default_value=("L-#",))
    p_albl.setJoinWithNext(True)
    fld_agrp.addParmTemplate(p_albl)
    fld_agrp.addParmTemplate(hou.MenuParmTemplate(
        "atlas_lm_type#", "Type",
        menu_items=("point", "curve"),
        menu_labels=("Point", "Geodesic Curve (Ordered)"),
        default_value=0,
    ))

    mp_apts = hou.FolderParmTemplate(
        "atlas_lm_pts_#", "Subject Picks",
        folder_type=hou.folderType.MultiparmBlock,
    )
    p_asidx = hou.IntParmTemplate("atlas_lm_subj_idx_#_#", "Input #", 1, default_value=(0,), min=0, max=63)
    p_asidx.setJoinWithNext(True)
    mp_apts.addParmTemplate(p_asidx)
    p_asnm = hou.StringParmTemplate("atlas_lm_subj_name_#_#", "Subject", 1, default_value=("",))
    p_asnm.setJoinWithNext(True)
    mp_apts.addParmTemplate(p_asnm)
    p_apt = hou.StringParmTemplate(
        "atlas_lm_pt_#_#", "Points", 1, default_value=("",),
        script_callback="hou.phm().on_atlas_landmarks_changed(kwargs)",
        script_callback_language=hou.scriptLanguage.Python,
    )
    p_apt.setTags({
        "script_action": _atlas_select_action_script(),
        "script_action_help": "Pick corresponding point(s) on this subject's wired input in the viewport.",
        "script_action_icon": "BUTTONS_reselect",
    })
    mp_apts.addParmTemplate(p_apt)
    fld_agrp.addParmTemplate(mp_apts)
    mp_alm.addParmTemplate(fld_agrp)
    mp_alm.addParmTemplate(hou.SeparatorParmTemplate("atlas_lm_grp_sep#"))
    tab_lm.addParmTemplate(mp_alm)

    tab_lm.addParmTemplate(_hide(hou.SeparatorParmTemplate("sep_atlas_lm_files"), "{ mode != atlas }"))
    tab_lm.addParmTemplate(_hide(
        hou.StringParmTemplate(
            "atlas_template_lm_file", "Custom Template Landmark File (optional)", 1, default_value=("",),
            string_type=hou.stringParmType.FileReference,
            script_callback="hou.phm().on_atlas_landmarks_changed(kwargs)",
            script_callback_language=hou.scriptLanguage.Python,
        ),
        "{ mode != atlas } { atlas_template == \"\" }",
    ))
    mp_afiles = _hide(
        hou.FolderParmTemplate(
            "atlas_num_lm_files", "Per-Subject Landmark Files (.mrk.json / .fcsv / .pinned)",
            folder_type=hou.folderType.MultiparmBlock,
        ),
        "{ mode != atlas }",
    )
    mp_afiles.setScriptCallback("hou.phm().on_atlas_landmarks_changed(kwargs)")
    mp_afiles.setScriptCallbackLanguage(hou.scriptLanguage.Python)
    p_afsubj = hou.StringParmTemplate("atlas_lm_file_subj#", "Subject", 1, default_value=("",))
    p_afsubj.setJoinWithNext(True)
    mp_afiles.addParmTemplate(p_afsubj)
    p_afpath = hou.StringParmTemplate(
        "atlas_lm_file_path#", "Landmark File", 1, default_value=("",),
        string_type=hou.stringParmType.FileReference,
        script_callback="hou.phm().on_atlas_landmarks_changed(kwargs)",
        script_callback_language=hou.scriptLanguage.Python,
    )
    mp_afiles.addParmTemplate(p_afpath)
    tab_lm.addParmTemplate(mp_afiles)

    tab_lm.addParmTemplate(hou.SeparatorParmTemplate("sep_lm_supp"))
    tab_lm.addParmTemplate(hou.ToggleParmTemplate(
        "supplement_auto_anchors",
        "Supplement Sparse Landmarks with Soft Auto-Anchors (--supplement-auto-anchors)",
        default_value=False,
    ))

    ptg.append(tab_lm)

    # =========================================================================
    # Tab 3: Visualize  (Strictly Post-Solve Viewport Controls)
    # =========================================================================
    tab_viz = hou.FolderParmTemplate("tab_visualize", "Visualize", folder_type=hou.folderType.Tabs)

    # --- Pairwise Visualization ---
    tab_viz.addParmTemplate(_hide(
        hou.MenuParmTemplate(
            "pairwise_view", "Viewport Display",
            menu_items=("morph", "correspondence_qa", "mapped_a", "mapped_b", "input_a", "input_b", "both_inputs"),
            menu_labels=(
                "Live Morph (A -> B)",
                "Correspondence QA (Mapped A vs Target B)",
                "Mapped Mesh A (-> B)",
                "Mapped Mesh B (-> A)",
                "Input 0 (Mesh A)",
                "Input 1 (Mesh B)",
                "Both Inputs + Landmarks",
            ),
            default_value=0,
        ),
        "{ mode != pairwise }",
    ))
    tab_viz.addParmTemplate(_hide(
        hou.MenuParmTemplate(
            "pairwise_color", "Color By",
            menu_items=(
                "displacement_mm", "surface_error_mm", "distortion_area", "distortion_sd",
                "corr_rgb", "checkerboard", "stripes", "mapped_valid", "none",
            ),
            menu_labels=(
                "Displacement (mm)", "Surface Error P2T (mm)", "Area Distortion (log2)",
                "Shear / Fold-Over (SD-2)", "Correspondence RGB", "Checkerboard Transfer",
                "Stripes Transfer", "Mapped Valid", "None",
            ),
            default_value=0,
        ),
        "{ mode != pairwise } { pairwise_view == correspondence_qa } { pairwise_view == input_a } { pairwise_view == input_b } { pairwise_view == both_inputs }",
    ))
    _pw_qa_hide = "{ mode != pairwise } { pairwise_view != correspondence_qa }"
    tab_viz.addParmTemplate(_hide(
        hou.MenuParmTemplate(
            "pairwise_qa_display", "QA Layout",
            menu_items=("overlay", "side_by_side", "mapped_only"),
            menu_labels=("Overlay (Mapped A + Target B)", "Side-by-Side (Input A | Mapped A | Target B)", "Mapped A Only"),
            default_value=0,
        ),
        _pw_qa_hide,
    ))
    tab_viz.addParmTemplate(_hide(
        hou.MenuParmTemplate(
            "pairwise_qa_color", "QA Colormap",
            menu_items=(
                "surface_error_mm", "distinct", "corr_rgb", "checkerboard",
                "stripes", "distortion_area", "distortion_sd", "displacement_mm",
            ),
            menu_labels=(
                "Surface Error P2T (mm)", "Distinct (Mapped vs Target)", "Correspondence RGB",
                "Checkerboard Transfer", "Stripes Transfer", "Area Distortion (log2)",
                "Shear / Fold-Over (SD-2)", "Displacement (mm)",
            ),
            default_value=0,
        ),
        _pw_qa_hide,
    ))
    _pw_scale_hide = (
        "{ mode != pairwise } "
        "{ pairwise_view != correspondence_qa pairwise_view != mapped_a } "
        "{ pairwise_view == mapped_a pairwise_color != surface_error_mm pairwise_color != distortion_area pairwise_color != distortion_sd }"
    )
    p_pwcs = _hide(
        hou.MenuParmTemplate(
            "pairwise_qa_color_scale", "Colorbar Scale",
            menu_items=("auto", "fixed"),
            menu_labels=("Auto (Per-Pair Max)", "Fixed Max"),
            default_value=0,
        ),
        _pw_scale_hide,
    )
    p_pwcs.setJoinWithNext(True)
    tab_viz.addParmTemplate(p_pwcs)
    tab_viz.addParmTemplate(_hide(
        hou.FloatParmTemplate("pairwise_qa_color_max", "Fixed Max", 1, default_value=(5.0,), min=0.01, max=50.0, min_is_strict=True),
        _pw_scale_hide + " { pairwise_qa_color_scale != fixed }",
    ))
    tab_viz.addParmTemplate(_hide(
        hou.FloatParmTemplate("pairwise_qa_pattern_freq", "Pattern Frequency", 1, default_value=(8.0,), min=1.0, max=40.0, min_is_strict=True),
        "{ mode != pairwise } { pairwise_view == correspondence_qa pairwise_qa_color != checkerboard pairwise_qa_color != stripes } "
        "{ pairwise_view == mapped_a pairwise_color != checkerboard pairwise_color != stripes } "
        "{ pairwise_view != correspondence_qa pairwise_view != mapped_a }",
    ))
    tab_viz.addParmTemplate(_hide(
        hou.FloatParmTemplate("pairwise_qa_target_alpha", "Target B Transparency (Alpha)", 1, default_value=(0.35,), min=0.05, max=1.0, min_is_strict=True, max_is_strict=True),
        _pw_qa_hide + " { pairwise_qa_display != overlay }",
    ))
    _pw_morph_hide = "{ mode != pairwise } { pairwise_view != morph }"
    tab_viz.addParmTemplate(_hide(
        hou.MenuParmTemplate(
            "morph_driver", "Morph Driven By",
            menu_items=("timeline", "slider"),
            menu_labels=("Houdini Timeline ($F)", "Manual Morph t Slider"),
            default_value=0,
        ),
        _pw_morph_hide,
    ))
    p_msf = _hide(
        hou.IntParmTemplate("morph_start_frame", "Start Frame", 1, default_value=(1,), min=1, max=10000),
        _pw_morph_hide + " { morph_driver == slider }",
    )
    p_msf.setJoinWithNext(True)
    tab_viz.addParmTemplate(p_msf)
    p_upb = _hide(
        hou.ToggleParmTemplate("update_playbar", "Set Playbar End Frame on Solve/Reload", default_value=True),
        _pw_morph_hide + " { morph_driver == slider }",
    )
    p_upb.setJoinWithNext(True)
    tab_viz.addParmTemplate(p_upb)
    tab_viz.addParmTemplate(_btn(
        "set_playbar_btn", "Set Playbar Range", "hou.phm().set_playbar_button(kwargs)",
        hide=_pw_morph_hide + " { morph_driver == slider }",
    ))
    tab_viz.addParmTemplate(_hide(
        hou.FloatParmTemplate(
            "morph_t", "Morph t", 1, default_value=(0.0,), min=0.0, max=1.0,
            min_is_strict=True, max_is_strict=True,
        ),
        _pw_morph_hide + " { morph_driver == timeline }",
    ))
    tab_viz.addParmTemplate(_hide(
        hou.MenuParmTemplate(
            "morph_mode", "Morph Mode",
            menu_items=("linear", "arap"),
            menu_labels=("Linear (Instant)", "ARAP Polar-SLERP"),
            default_value=1,
        ),
        _pw_morph_hide + " { geom_type == curve }",
    ))
    p_mproc = _hide(
        hou.ToggleParmTemplate("morph_procrustes", "Procrustes Align B -> A (Linear)", default_value=True),
        _pw_morph_hide + " { morph_mode == arap geom_type == surface }",
    )
    p_mproc.setJoinWithNext(True)
    tab_viz.addParmTemplate(p_mproc)
    tab_viz.addParmTemplate(_hide(
        hou.ToggleParmTemplate("morph_align_scale", "Align Scale", default_value=False),
        _pw_morph_hide + " { morph_mode == arap geom_type == surface } { morph_procrustes == 0 }",
    ))

    p_show_lm = _hide(
        hou.ToggleParmTemplate("show_landmarks", "Show Landmarks in Viewport", default_value=True),
        "{ mode == project } { geom_type == curve }",
    )
    p_show_lm.setJoinWithNext(True)
    tab_viz.addParmTemplate(p_show_lm)
    tab_viz.addParmTemplate(_hide(
        hou.ToggleParmTemplate("show_boundary_loops", "Highlight Boundary Loops", default_value=False),
        "{ mode != pairwise } { geom_type == curve }",
    ))

    # --- Atlas & SSM Visualization ---
    tab_viz.addParmTemplate(
        hou.IntParmTemplate("ssm_active_modes", "Active SSM Modes", 1, default_value=(6,), min=0, max=63, is_hidden=True)
    )
    p_ssum = _hide(
        hou.StringParmTemplate(
            "ssm_summary", "SSM Summary", 1,
            default_value=("Run Atlas & SSM or Reload to inspect available modes.",),
        ),
        "{ mode != atlas }",
    )
    p_ssum.setTags({"editor": "1", "editorlines": "3-7"})
    tab_viz.addParmTemplate(p_ssum)

    tab_viz.addParmTemplate(_hide(
        hou.MenuParmTemplate(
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
        ),
        "{ mode != atlas }",
    ))
    tab_viz.addParmTemplate(_hide(
        hou.MenuParmTemplate(
            "atlas_color", "Colormap",
            menu_items=("rms_displacement_mm", "pointwise_variance", "mode_displacement_mm", "none"),
            menu_labels=("RMS Displacement (mm)", "Pointwise Variance", "Mode Displacement (mm)", "None"),
            default_value=0,
        ),
        "{ mode != atlas } { atlas_view == inputs } { atlas_view == correspondence_qa } "
        "{ atlas_view == pca_recon } { atlas_view == group_map } { atlas_view == group_morph }",
    ))

    for k in range(1, 7):
        tab_viz.addParmTemplate(_hide(
            hou.FloatParmTemplate(f"pca_mode_{k}", f"Mode {k} (SD)", 1, default_value=(0.0,), min=-3.0, max=3.0),
            f"{{ mode != atlas }} {{ atlas_view != pca }} {{ ssm_active_modes < {k} }}",
        ))
    tab_viz.addParmTemplate(_btn(
        "reset_pca_btn", "Reset PCA Modes", "hou.phm().reset_pca_modes(kwargs)",
        hide="{ mode != atlas } { atlas_view != pca }",
    ))

    _subj_hide = "{ mode != atlas } { atlas_view != correspondence_qa atlas_view != subject_morph atlas_view != pca_recon }"
    p_sdrv = _hide(
        hou.MenuParmTemplate(
            "atlas_subject_driver", "Subject Driven By",
            menu_items=("manual", "timeline"),
            menu_labels=("Manual Subject Index", "Houdini Timeline ($F)"),
            default_value=0,
        ),
        _subj_hide,
    )
    p_sdrv.setJoinWithNext(True)
    tab_viz.addParmTemplate(p_sdrv)
    tab_viz.addParmTemplate(_hide(
        hou.IntParmTemplate("atlas_start_frame", "Start Frame", 1, default_value=(1,), min=1, max=10000),
        _subj_hide + " { atlas_subject_driver != timeline }",
    ))
    p_sidx = _hide(
        hou.IntParmTemplate("atlas_subject_idx", "Subject Index", 1, default_value=(0,), min=0, max=63),
        _subj_hide + " { atlas_subject_driver == timeline }",
    )
    p_sidx.setJoinWithNext(True)
    tab_viz.addParmTemplate(p_sidx)
    tab_viz.addParmTemplate(_hide(
        hou.FloatParmTemplate("atlas_morph_t", "Mean <-> Subject t", 1, default_value=(0.0,), min=0.0, max=1.0),
        "{ mode != atlas } { atlas_view != subject_morph }",
    ))

    tab_viz.addParmTemplate(_hide(
        hou.MenuParmTemplate(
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
        ),
        "{ mode != atlas } { atlas_view != correspondence_qa }",
    ))
    tab_viz.addParmTemplate(_hide(
        hou.MenuParmTemplate(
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
        ),
        "{ mode != atlas } { atlas_view != correspondence_qa }",
    ))

    _scale_hide = "{ mode != atlas } { atlas_view != correspondence_qa atlas_view != pca_recon atlas_view != group_map }"
    p_qacsc = _hide(
        hou.MenuParmTemplate(
            "atlas_qa_color_scale", "Colorbar Scale",
            menu_items=("auto", "fixed"),
            menu_labels=("Auto (Per-Subject Max)", "Fixed Max (Cohort-Comparable)"),
            default_value=0,
        ),
        _scale_hide,
    )
    p_qacsc.setJoinWithNext(True)
    tab_viz.addParmTemplate(p_qacsc)
    tab_viz.addParmTemplate(_hide(
        hou.FloatParmTemplate(
            "atlas_qa_color_max", "Fixed Max (mm / ratio)", 1,
            default_value=(5.0,), min=0.01, max=100.0, min_is_strict=True,
        ),
        _scale_hide + " { atlas_qa_color_scale != fixed }",
    ))
    tab_viz.addParmTemplate(_hide(
        hou.FloatParmTemplate(
            "atlas_qa_pattern_freq", "Pattern Frequency",
            1, default_value=(8.0,), min=2.0, max=32.0, min_is_strict=True,
        ),
        "{ mode != atlas } { atlas_view != correspondence_qa } { atlas_qa_color != checkerboard atlas_qa_color != stripes }",
    ))

    p_pcak = _hide(
        hou.IntParmTemplate("atlas_pca_k", "PCA Modes (K)", 1, default_value=(3,), min=0, max=63),
        "{ mode != atlas } { atlas_view != pca_recon }",
    )
    p_pcak.setJoinWithNext(True)
    tab_viz.addParmTemplate(p_pcak)
    tab_viz.addParmTemplate(_hide(
        hou.MenuParmTemplate(
            "atlas_pca_recon_layout", "PCA Recon Layout",
            menu_items=("overlay", "side_by_side", "recon_only"),
            menu_labels=(
                "Overlay (K-Mode Recon + Deformed Atlas)",
                "Side-by-Side (K-Mode Recon | Deformed Atlas | Subject)",
                "K-Mode Reconstruction Only",
            ),
            default_value=0,
        ),
        "{ mode != atlas } { atlas_view != pca_recon }",
    ))

    # Group Map / Group Morph visualization controls (moved here from Group Stats)
    p_gsml = _hide(
        hou.MenuParmTemplate(
            "gs_map_layout", "Group Map Layout",
            menu_items=("mean_map", "side_by_side", "overlay"),
            menu_labels=("Mean Atlas Difference Map", "Side-by-Side (Level A | Diff | Level B)", "Overlay (Level A + Level B)"),
            default_value=0,
        ),
        "{ mode != atlas } { atlas_view != group_map }",
    )
    p_gsml.setJoinWithNext(True)
    tab_viz.addParmTemplate(p_gsml)
    tab_viz.addParmTemplate(_hide(
        hou.MenuParmTemplate(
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
        ),
        "{ mode != atlas } { atlas_view != group_map }",
    ))

    p_gsmm = _hide(
        hou.MenuParmTemplate(
            "gs_morph_mode", "Group Morph Axis",
            menu_items=("mean_diff", "lda_axis", "cov_slope"),
            menu_labels=(
                "Group Mean Difference (A -> B)",
                "Regularized LDA Discriminant Axis",
                "Continuous Covariate Slope (-2 SD -> +2 SD)",
            ),
            default_value=0,
        ),
        "{ mode != atlas } { atlas_view != group_morph }",
    )
    p_gsmm.setJoinWithNext(True)
    tab_viz.addParmTemplate(p_gsmm)
    p_gsmt = _hide(
        hou.FloatParmTemplate(
            "gs_morph_t", "Group Morph t (A -> B)", 1, default_value=(0.5,),
            min=0.0, max=1.0, min_is_strict=True, max_is_strict=True,
        ),
        "{ mode != atlas } { atlas_view != group_morph }",
    )
    p_gsmt.setJoinWithNext(True)
    tab_viz.addParmTemplate(p_gsmt)
    tab_viz.addParmTemplate(_hide(
        hou.FloatParmTemplate("gs_morph_exag", "Exaggeration (x)", 1, default_value=(1.0,), min=0.5, max=5.0, min_is_strict=True),
        "{ mode != atlas } { atlas_view != group_morph }",
    ))

    tab_viz.addParmTemplate(_hide(
        hou.FloatParmTemplate(
            "atlas_qa_subject_alpha", "Reference Opacity (Overlay)", 1,
            default_value=(0.45,), min=0.05, max=1.0, min_is_strict=True, max_is_strict=True,
        ),
        "{ mode != atlas } "
        "{ atlas_view != correspondence_qa atlas_view != pca_recon atlas_view != group_map } "
        "{ atlas_view == correspondence_qa atlas_qa_display != overlay atlas_qa_display != contact_sheet } "
        "{ atlas_view == pca_recon atlas_pca_recon_layout != overlay } "
        "{ atlas_view == group_map gs_map_layout != overlay }",
    ))

    # --- Projection Visualization ---
    tab_viz.addParmTemplate(_hide(
        hou.ToggleParmTemplate("project_color_residual", "Color by Residual (mm)", default_value=True),
        "{ mode != project }",
    ))

    # --- 3D Legend & Viewport Labels ---
    fld_ov = hou.FolderParmTemplate(
        "folder_overlays", "Legend & Labels (3D Scene)",
        folder_type=hou.folderType.Collapsible,
    )
    fld_ov.addParmTemplate(hou.ToggleParmTemplate("show_legend", "Show Colormap Legend", default_value=True))
    _leg_scene_hide = "{ show_legend == 0 }"
    p_lside = _hide(
        hou.MenuParmTemplate(
            "legend_scene_side", "Legend Side",
            menu_items=("right", "left", "top", "bottom"),
            menu_labels=("Right", "Left", "Top", "Bottom"),
            default_value=0,
        ),
        _leg_scene_hide,
    )
    p_lside.setJoinWithNext(True)
    fld_ov.addParmTemplate(p_lside)
    p_lscl = _hide(
        hou.FloatParmTemplate("legend_scene_scale", "Legend Scale", 1, default_value=(1.0,), min=0.25, max=3.0, min_is_strict=True),
        _leg_scene_hide,
    )
    p_lscl.setJoinWithNext(True)
    fld_ov.addParmTemplate(p_lscl)
    fld_ov.addParmTemplate(_hide(
        hou.ToggleParmTemplate("legend_scene_flip", "Mirror Legend (Back-to-Front)", default_value=False),
        _leg_scene_hide,
    ))
    fld_ov.addParmTemplate(_hide(
        hou.FloatParmTemplate("legend_scene_offset", "Legend Offset (XYZ)", 3, default_value=(0.0, 0.0, 0.0)),
        _leg_scene_hide,
    ))
    p_ltik = _hide(
        hou.IntParmTemplate("legend_ticks", "Ticks", 1, default_value=(5,), min=2, max=11),
        "{ show_legend == 0 }",
    )
    p_ltik.setJoinWithNext(True)
    fld_ov.addParmTemplate(p_ltik)
    fld_ov.addParmTemplate(_hide(
        hou.IntParmTemplate("legend_digits", "Decimals", 1, default_value=(2,), min=0, max=5),
        "{ show_legend == 0 }",
    ))
    fld_ov.addParmTemplate(_hide(
        hou.FloatParmTemplate(
            "legend_text_color", "Text Color", 3,
            default_value=(0.95, 0.95, 0.95), min=0.0, max=1.0,
            look=hou.parmLook.ColorSquare, naming_scheme=hou.parmNamingScheme.RGBA,
        ),
        "{ show_legend == 0 } { show_labels == 0 }",
    ))

    fld_ov.addParmTemplate(hou.SeparatorParmTemplate("sep_ov_lbl"))
    fld_ov.addParmTemplate(hou.ToggleParmTemplate("show_labels", "Show Viewport Labels", default_value=True))
    p_lanc = _hide(
        hou.MenuParmTemplate(
            "label_anchor", "Label Anchor",
            menu_items=("above", "below", "left", "right", "center"),
            menu_labels=("Above Geometry", "Below Geometry", "Left of Geometry", "Right of Geometry", "Center"),
            default_value=0,
        ),
        "{ show_labels == 0 }",
    )
    p_lanc.setJoinWithNext(True)
    fld_ov.addParmTemplate(p_lanc)
    p_lsz = _hide(
        hou.FloatParmTemplate("label_size", "Label Size", 1, default_value=(1.0,), min=0.4, max=3.0, min_is_strict=True),
        "{ show_labels == 0 }",
    )
    p_lsz.setJoinWithNext(True)
    fld_ov.addParmTemplate(p_lsz)
    fld_ov.addParmTemplate(_hide(
        hou.ToggleParmTemplate("label_show_filenames", "Include Filenames / Extensions", default_value=True),
        "{ show_labels == 0 }",
    ))
    fld_ov.addParmTemplate(_hide(
        hou.FloatParmTemplate("label_offset", "Label Offset (XYZ)", 3, default_value=(0.0, 0.0, 0.0)),
        "{ show_labels == 0 }",
    ))
    fld_ov.addParmTemplate(_hide(
        hou.ToggleParmTemplate("label_scene_flip", "Mirror Labels (Back-to-Front)", default_value=False),
        "{ show_labels == 0 }",
    ))
    tab_viz.addParmTemplate(fld_ov)

    ptg.append(tab_viz)

    # =========================================================================
    # Tab 4: Analysis & Plots  (Atlas & SSM Mode ONLY)
    # =========================================================================
    tab_an = hou.FolderParmTemplate("tab_analysis", "Analysis & Plots", folder_type=hou.folderType.Tabs)
    _hide(tab_an, "{ mode != atlas }")

    # --- PCA Scores & Plots ---
    tab_an.addParmTemplate(_btn(
        "show_pc_plot_btn", "Show PC Score Plot", "hou.phm().show_pc_plot_button(kwargs)", join=True,
    ))
    tab_an.addParmTemplate(_btn(
        "export_pc_plots_btn", "Export PC Plots (SVG / PNG / CSV)", "hou.phm().export_pc_plots_button(kwargs)",
    ))
    p_ppt = hou.MenuParmTemplate(
        "pc_plot_type", "Plot Type",
        menu_items=("scatter", "sd_line", "scree", "pairplot"),
        menu_labels=(
            "PC Score Scatter (PCx vs PCy)",
            "PC Score Line (-3 SD to +3 SD)",
            "Scree & Cumulative Variance",
            "PC1-PC3 Pair-Plot Grid",
        ),
        default_value=0,
    )
    tab_an.addParmTemplate(p_ppt)
    p_pcx = _hide(
        hou.IntParmTemplate("pc_x_axis", "X Axis (PC #)", 1, default_value=(1,), min=1, max=12),
        "{ pc_plot_type != scatter }",
    )
    p_pcx.setJoinWithNext(True)
    tab_an.addParmTemplate(p_pcx)
    tab_an.addParmTemplate(_hide(
        hou.IntParmTemplate("pc_y_axis", "Y Axis (PC #)", 1, default_value=(2,), min=1, max=12),
        "{ pc_plot_type != scatter }",
    ))
    p_pcb = _hide(
        hou.MenuParmTemplate(
            "pc_color_by", "Color Points By",
            menu_items=("group", "group_b", "group_ab", "none"),
            menu_labels=("Group (Factor A)", "Group (Factor B)", "Group (Factor A x B)", "Uniform Color"),
            default_value=0,
        ),
        "{ pc_plot_type == scree }",
    )
    p_pcb.setJoinWithNext(True)
    tab_an.addParmTemplate(p_pcb)
    p_psl = _hide(
        hou.ToggleParmTemplate("pc_show_labels", "Show Subject Labels", default_value=True),
        "{ pc_plot_type == scree } { pc_plot_type == pairplot }",
    )
    p_psl.setJoinWithNext(True)
    tab_an.addParmTemplate(p_psl)
    tab_an.addParmTemplate(_hide(
        hou.ToggleParmTemplate("pc_show_ellipses", "Show 95% Group Ellipses", default_value=True),
        "{ pc_plot_type == scree } { pc_plot_type == sd_line } { pc_color_by == none }",
    ))

    tab_an.addParmTemplate(hou.SeparatorParmTemplate("sep_an_exp"))
    # --- Exports & SSM Validation ---
    p_psd = hou.MenuParmTemplate(
        "pca_export_sd", "Export SD Range",
        menu_items=("1", "2", "3"),
        menu_labels=("±1 SD", "±2 SD", "±3 SD"),
        default_value=1,
    )
    p_psd.setJoinWithNext(True)
    tab_an.addParmTemplate(p_psd)
    tab_an.addParmTemplate(_btn("export_pca_btn", "Export Mode VTKs (±SD)", "hou.phm().export_pca_modes_button(kwargs)", join=True))
    tab_an.addParmTemplate(_btn("export_qa_btn", "Export Cohort QA (CSV + VTKs)", "hou.phm().export_cohort_qa_button(kwargs)"))

    p_svs = hou.IntParmTemplate("ssm_val_samples", "Specificity Samples (M)", 1, default_value=(200,), min=20, max=2000)
    p_svs.setJoinWithNext(True)
    tab_an.addParmTemplate(p_svs)
    tab_an.addParmTemplate(_btn("ssm_val_btn", "Run SSM Validation Triad", "hou.phm().run_ssm_validation_button(kwargs)"))

    # --- Parallel Analysis / Monte Carlo Noise Filter ---
    tab_an.addParmTemplate(hou.SeparatorParmTemplate("sep_at_mc"))
    tab_an.addParmTemplate(
        hou.ToggleParmTemplate("mc_enable", "Filter Modes by Monte Carlo Noise Floor (Parallel Analysis)", default_value=True)
    )
    tab_an.addParmTemplate(_hide(
        hou.MenuParmTemplate(
            "mc_method", "Parallel Analysis Method",
            menu_items=("permutation", "wishart"),
            menu_labels=("3D-Vertex Permutation (Buja-Eyuboglu, Rigorous)", "Isotropic Gaussian (Horn-Wishart)"),
            default_value=0,
        ),
        "{ mc_enable == 0 }",
    ))
    p_mcn = _hide(
        hou.IntParmTemplate("mc_trials", "Monte Carlo Trials (N)", 1, default_value=(1000,), min=10, max=10000),
        "{ mc_enable == 0 }",
    )
    p_mcn.setJoinWithNext(True)
    tab_an.addParmTemplate(p_mcn)
    tab_an.addParmTemplate(_hide(
        hou.MenuParmTemplate(
            "mc_threshold", "Noise Cutoff",
            menu_items=("p95", "mean"),
            menu_labels=("95th Percentile (Recommended)", "Mean Noise"),
            default_value=0,
        ),
        "{ mc_enable == 0 }",
    ))
    p_mcs = _hide(
        hou.IntParmTemplate("mc_seed", "Random Seed (0=random)", 1, default_value=(42,), min=0, max=999999),
        "{ mc_enable == 0 }",
    )
    p_mcs.setJoinWithNext(True)
    tab_an.addParmTemplate(p_mcs)
    tab_an.addParmTemplate(_btn(
        "mc_run_btn", "Run Monte Carlo Filter", "hou.phm().run_mc_noise_filter_button(kwargs)",
        hide="{ mc_enable == 0 }",
    ))

    # --- Group & Factorial Stats ---
    tab_an.addParmTemplate(hou.SeparatorParmTemplate("sep_gs_main"))
    p_gssrc = hou.MenuParmTemplate(
        "gs_source", "Factor Assignment Source",
        menu_items=("table", "csv"),
        menu_labels=("In-HDA Subject Table", "CSV File (Large Cohorts)"),
        default_value=0,
    )
    p_gssrc.setJoinWithNext(True)
    tab_an.addParmTemplate(p_gssrc)
    tab_an.addParmTemplate(hou.MenuParmTemplate(
        "gs_design", "Design",
        menu_items=("one_way", "two_way"),
        menu_labels=("1-Way (2+ Groups)", "2-Way Factorial (Factor A x Factor B)"),
        default_value=0,
    ))

    p_gfa = hou.StringParmTemplate("gs_factor_a_name", "Factor A Name", 1, default_value=("Factor A",))
    p_gfa.setJoinWithNext(True)
    tab_an.addParmTemplate(p_gfa)
    tab_an.addParmTemplate(_hide(
        hou.StringParmTemplate("gs_factor_b_name", "Factor B Name", 1, default_value=("Factor B",)),
        "{ gs_design != two_way }",
    ))

    p_gcn = hou.StringParmTemplate("gs_cov_name", "Covariate Name (optional)", 1, default_value=("",))
    p_gcn.setJoinWithNext(True)
    tab_an.addParmTemplate(p_gcn)
    p_gcallo = hou.ToggleParmTemplate("gs_cov_allometry", "Control log(CentroidSize)", default_value=False)
    p_gcallo.setJoinWithNext(True)
    tab_an.addParmTemplate(p_gcallo)
    tab_an.addParmTemplate(_hide(
        hou.ToggleParmTemplate("gs_longitudinal", "Longitudinal (Group*Time)", default_value=False),
        '{ gs_cov_name == "" }',
    ))

    tab_an.addParmTemplate(hou.MenuParmTemplate(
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

    tab_an.addParmTemplate(_hide(
        hou.StringParmTemplate(
            "gs_csv_path", "Group CSV File", 1, default_value=("",),
            string_type=hou.stringParmType.FileReference,
        ),
        "{ gs_source != csv }",
    ))

    tab_an.addParmTemplate(_btn(
        "gs_populate_btn", "Populate from Atlas", "hou.phm().populate_group_table_button(kwargs)",
        join=True, hide="{ gs_source != table }",
    ))
    tab_an.addParmTemplate(_btn(
        "gs_autotag_btn", "Auto-Tag from Names", "hou.phm().auto_tag_groups_button(kwargs)",
        join=True, hide="{ gs_source != table }",
    ))
    tab_an.addParmTemplate(_btn(
        "gs_import_csv_btn", "Import CSV -> Table", "hou.phm().import_group_csv_button(kwargs)",
        join=True, hide="{ gs_source != csv }",
    ))
    tab_an.addParmTemplate(_btn(
        "gs_export_csv_btn", "Export Table -> CSV", "hou.phm().export_group_csv_button(kwargs)",
        hide="{ gs_source != table }",
    ))

    mp_gs = _hide(
        hou.FolderParmTemplate("gs_num_subjects", "Subject Factor Assignments", folder_type=hou.folderType.MultiparmBlock),
        "{ gs_source != table }",
    )
    p_gsn = hou.StringParmTemplate("gs_subj_name#", "Subject", 1, default_value=("",))
    p_gsn.setJoinWithNext(True)
    mp_gs.addParmTemplate(p_gsn)
    p_gsfa = hou.StringParmTemplate("gs_factor_a#", "Factor A", 1, default_value=("",))
    p_gsfa.setJoinWithNext(True)
    mp_gs.addParmTemplate(p_gsfa)
    p_gsfb = _hide(
        hou.StringParmTemplate("gs_factor_b#", "Factor B", 1, default_value=("",)),
        "{ gs_design != two_way }",
    )
    p_gsfb.setJoinWithNext(True)
    mp_gs.addParmTemplate(p_gsfb)
    p_gsid = hou.StringParmTemplate("gs_subj_id#", "Subject ID (Paired)", 1, default_value=("",))
    p_gsid.setJoinWithNext(True)
    mp_gs.addParmTemplate(p_gsid)
    p_gscv = hou.StringParmTemplate("gs_cov_val#", "Covariate", 1, default_value=("",))
    p_gscv.setJoinWithNext(True)
    mp_gs.addParmTemplate(p_gscv)
    mp_gs.addParmTemplate(hou.ToggleParmTemplate("gs_include#", "Include", default_value=True))
    tab_an.addParmTemplate(mp_gs)

    tab_an.addParmTemplate(hou.SeparatorParmTemplate("sep_gs_stat"))
    p_gsk = hou.IntParmTemplate("gs_k_modes", "PC Modes (0=Auto PA)", 1, default_value=(0,), min=0, max=63)
    p_gsk.setJoinWithNext(True)
    tab_an.addParmTemplate(p_gsk)
    p_gsp = hou.IntParmTemplate("gs_n_perms", "Permutations", 1, default_value=(1000,), min=99, max=10000)
    p_gsp.setJoinWithNext(True)
    tab_an.addParmTemplate(p_gsp)
    tab_an.addParmTemplate(hou.FloatParmTemplate("gs_alpha", "Alpha", 1, default_value=(0.05,), min=0.001, max=0.25))

    p_gsseed = hou.IntParmTemplate("gs_seed", "Random Seed (0=random)", 1, default_value=(42,), min=0, max=999999)
    p_gsseed.setJoinWithNext(True)
    tab_an.addParmTemplate(p_gsseed)
    tab_an.addParmTemplate(hou.ToggleParmTemplate("gs_vertex_fwer", "Compute Vertex Permutation Max-T2 FWER", default_value=False))

    tab_an.addParmTemplate(_hide(
        hou.MenuParmTemplate(
            "gs_contrast_factor", "Active Contrast Factor",
            menu_items=("factor_a", "factor_b", "cell"),
            menu_labels=("Factor A", "Factor B", "Factor A : Factor B Cell"),
            default_value=0,
        ),
        "{ gs_design != two_way }",
    ))
    p_gsla = hou.StringParmTemplate("gs_level_a", "Contrast Level A (blank=auto)", 1, default_value=("",))
    p_gsla.setJoinWithNext(True)
    tab_an.addParmTemplate(p_gsla)
    tab_an.addParmTemplate(hou.StringParmTemplate("gs_level_b", "Contrast Level B (blank=auto)", 1, default_value=("",)))

    tab_an.addParmTemplate(_btn("gs_run_btn", "Run Group Comparison", "hou.phm().run_group_stats_button(kwargs)", join=True))
    tab_an.addParmTemplate(_btn("gs_export_btn", "Export Group Stats (CSV + VTKs)", "hou.phm().export_group_stats_button(kwargs)"))

    p_gsrep = hou.StringParmTemplate(
        "gs_report", "Statistical Comparison Report", 1,
        default_value=("Assign groups and click 'Run Group Comparison'.",),
    )
    p_gsrep.setTags({"editor": "1", "editorlines": "8-16"})
    tab_an.addParmTemplate(p_gsrep)

    ptg.append(tab_an)

    # =========================================================================
    # Tab 5: Advanced Solver  (Topology Pre-Flight + Surface Solver Tuning)
    # =========================================================================
    tab_slv = hou.FolderParmTemplate("tab_solver", "Advanced Solver", folder_type=hou.folderType.Tabs)

    tab_slv.addParmTemplate(_btn("check_topo_btn", "Run Topology Pre-Flight", "hou.phm().check_topology(kwargs)"))
    p_tdi = _hide(
        hou.ToggleParmTemplate("topo_drop_islands", "Drop Floating Islands", default_value=True),
        "{ geom_type == curve }",
    )
    p_tdi.setJoinWithNext(True)
    tab_slv.addParmTemplate(p_tdi)
    p_tmhd = _hide(
        hou.FloatParmTemplate("topo_max_hole_diam", "Max Hole Diam to Cap (mm, 0=off)", 1, default_value=(0.0,), min=0.0, max=100.0),
        "{ geom_type == curve }",
    )
    p_tmhd.setJoinWithNext(True)
    tab_slv.addParmTemplate(p_tmhd)
    tab_slv.addParmTemplate(_btn(
        "clean_topo_btn", "Auto-Clean Small Defects", "hou.phm().clean_topology_button(kwargs)",
        hide="{ geom_type == curve }",
    ))
    p_trep = hou.StringParmTemplate("topology_report", "Topology Pre-Flight", 1, default_value=("",))
    p_trep.setTags({"editor": "1", "editorlines": "4-8"})
    tab_slv.addParmTemplate(p_trep)

    tab_slv.addParmTemplate(hou.SeparatorParmTemplate("sep_slv1"))
    _surf_only = "{ geom_type == curve }"
    tab_slv.addParmTemplate(_hide(
        hou.MenuParmTemplate(
            "init_mode", "Initialization Mode",
            menu_items=("auto", "spectral", "procrustes", "closest"),
            menu_labels=("Auto (0-landmark)", "Spectral", "Procrustes", "Closest Point"),
            default_value=0,
        ),
        _surf_only,
    ))
    tab_slv.addParmTemplate(_hide(
        hou.MenuParmTemplate(
            "solver_res_mode", "Resolution Mode",
            menu_items=("auto", "coarse_to_fine", "dense"),
            menu_labels=("Auto", "Coarse-to-Fine + Banded", "Dense"),
            default_value=0,
        ),
        _surf_only,
    ))
    p_ct = _hide(
        hou.IntParmTemplate("coarse_target", "Coarse Target Vertices", 1, default_value=(1600,), min=100, max=20000),
        "{ geom_type == curve } { solver_res_mode == dense }",
    )
    p_ct.setJoinWithNext(True)
    tab_slv.addParmTemplate(p_ct)
    tab_slv.addParmTemplate(_hide(
        hou.IntParmTemplate("band_rings", "Band Rings (0=auto)", 1, default_value=(0,), min=0, max=20),
        "{ geom_type == curve } { solver_res_mode == dense }",
    ))

    p_eps = _hide(
        hou.FloatParmTemplate("eps", "Epsilon (0=default)", 1, default_value=(0.0,), min=0.0, max=10.0),
        _surf_only,
    )
    p_eps.setJoinWithNext(True)
    tab_slv.addParmTemplate(p_eps)
    tab_slv.addParmTemplate(_hide(
        hou.IntParmTemplate("max_iters", "Max Iters (0=default)", 1, default_value=(0,), min=0, max=2000),
        _surf_only,
    ))
    tab_slv.addParmTemplate(_hide(
        hou.StringParmTemplate("eps_schedule", "Eps Schedule (optional)", 1, default_value=("",)),
        _surf_only,
    ))

    p_klc = _hide(
        hou.ToggleParmTemplate("keep_largest_component", "Keep Largest Component", default_value=False),
        _surf_only,
    )
    p_klc.setJoinWithNext(True)
    tab_slv.addParmTemplate(p_klc)
    tab_slv.addParmTemplate(_hide(
        hou.ToggleParmTemplate("allow_incomplete", "Allow Incomplete (QA Gate)", default_value=False),
        _surf_only,
    ))

    p_mp = _hide(
        hou.ToggleParmTemplate("multi_part_mode", "Multi-Part Geometry Mode", default_value=False),
        _surf_only,
    )
    p_mp.setJoinWithNext(True)
    tab_slv.addParmTemplate(p_mp)
    tab_slv.addParmTemplate(_hide(
        hou.ToggleParmTemplate("multi_part_invert_procrustes", "Preserve Relative Part Pose", default_value=True),
        "{ geom_type == curve } { multi_part_mode == 0 }",
    ))
    tab_slv.addParmTemplate(_hide(
        hou.StringParmTemplate("part_attrib", "Part Attribute (blank=components)", 1, default_value=("name",)),
        "{ geom_type == curve } { multi_part_mode == 0 }",
    ))

    p_thr = _hide(
        hou.IntParmTemplate("threads", "Threads (0=all cores)", 1, default_value=(0,), min=0, max=64),
        _surf_only,
    )
    p_thr.setJoinWithNext(True)
    tab_slv.addParmTemplate(p_thr)
    tab_slv.addParmTemplate(_hide(
        hou.IntParmTemplate("atlas_workers", "Atlas Workers (0=auto)", 1, default_value=(2,), min=0, max=16),
        "{ geom_type == curve } { mode != atlas }",
    ))

    p_es1 = _hide(
        hou.ToggleParmTemplate("early_stop_iter1", "Early Stop After Iter 1 (Speed)", default_value=True),
        "{ geom_type == curve } { mode != atlas }",
    )
    p_es1.setJoinWithNext(True)
    tab_slv.addParmTemplate(p_es1)
    tab_slv.addParmTemplate(_hide(
        hou.ToggleParmTemplate("compute_loo", "Compute Leave-One-Out QA", default_value=False),
        "{ geom_type == curve } { mode != atlas }",
    ))

    tab_slv.addParmTemplate(_hide(
        hou.StringParmTemplate("extra_cli_args", "Additional CLI Options", 1, default_value=("",)),
        _surf_only,
    ))

    ptg.append(tab_slv)
    _apply_tooltips(ptg)
    return ptg


_PARM_HELP = {
    # --- Tab 1: Setup & Run ---
    "mode": (
        "Choose which workflow to run:\n"
        "- Pairwise Matching: Find a smooth point-to-point correspondence and morph between two shapes (Input 0 and Input 1).\n"
        "- Cohort Atlas & SSM: Build an average template shape (Frechet mean) and PCA Statistical Shape Model from 2 or more shapes.\n"
        "- Out-of-Sample Projection: Fit a new shape (Input 0) onto an already-built Atlas & SSM to measure how it differs from the population."
    ),
    "geom_type": (
        "Choose the input geometry representation:\n"
        "- 3D Surface Meshes (IMS C++ Solver): Calls the C++ Implicit Minimal Surfaces solver on triangle meshes.\n"
        "- 2D / 3D Curves (Elastic SRVF — HDA Only): Runs the lightweight pure-Python/NumPy elastic SRVF curve matcher packaged inside this HDA on open or closed 2D/3D polylines (no external C++ binary required)."
    ),
    "curve_n_samples": "Number of uniform arc-length sample points per curve when Geometry Type is set to 2D / 3D Curves (default 128).",
    "curve_closed": (
        "How to treat polyline closure in Curve mode:\n"
        "- Auto-Detect: Uses each Houdini polygon primitive's closed flag (or matching first/last point).\n"
        "- Open Curves: Force all curves to be treated as open arcs with fixed endpoints.\n"
        "- Closed Loops: Force all curves to be treated as periodic loops with automatic start-point search."
    ),
    "matcher_bin": (
        "Path to the compiled 'implicit-minimal-matcher' command-line solver. "
        "Leave blank to use IMS_MATCHER_BIN or the build/bin executable beside the project. "
        "An incompatible executable stops before the solve."
    ),
    "work_dir": (
        "Use a dedicated folder. Each surface solve keeps a separate result subfolder. "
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
    "export_morph": (
        "Save a sequence of intermediate .vtk morph frames during the solve. "
        "Keep enabled if you want to scrub smooth ARAP morphs in the viewport or open them in ParaView."
    ),
    "morph_frames": "Number of evenly spaced frames to precompute for ARAP morph scrubbing (default 11 gives 0.0, 0.1, ..., 1.0).",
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
    "atlas_template": (
        "Optional starting template subject (filename or 0-based index). "
        "Leave blank to automatically pick the most central (medoid) subject in the cohort."
    ),
    "atlas_model_dir": (
        "Path to a previously exported Work Folder, atlas_out/ folder, or ssm_session.json file. "
        "Leave blank to use the Atlas built in this node's Work Folder."
    ),
    "load_ssm_btn": (
        "Load a previously built SSM from Atlas Model Dir (or Work Folder) directly into the live PCA Mode Explorer—no wired input meshes required. "
        "Automatically restores Parallel Analysis settings and saved PC slider values from ssm_session.json if present."
    ),
    "save_ssm_btn": (
        "Write ssm_session.json (recording the SSM bundle paths, Parallel Analysis settings, and your current PC 1-6 slider pose) "
        "to the Work Folder so you can re-import and continue manipulating the PCs in any future Houdini session."
    ),
    "project_template_lm": (
        "Template landmark file for this projection. Leave blank to use the matching "
        "template file saved with the atlas. Match the subject file format and labels."
    ),
    "project_subject_lm": (
        "Landmarks placed on this subject mesh. Use the same unique names as the template "
        "for Slicer points. For ordered pins and curves, match order and grouping."
    ),
    "project_mesh_file": (
        "Optional path to a new subject mesh (.vtk/.obj/.ply/.off) to project onto the Atlas. "
        "Leave blank to use the mesh wired into Input 0."
    ),

    # --- Tab 2: Landmarks ---
    "lm_active_source": (
        "Read-only indicator showing which landmark source will be sent to the solver: "
        "picked multiparm pairs (takes priority), landmark files, or 0-landmark automatic solve."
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
    "lm_clear_btn": "Clear ALL picked multiparm landmarks AND both Landmark File A / B paths, and refresh the viewport.",
    "atlas_lm_active_source": (
        "Read-only indicator showing which cohort landmark source will be sent to the Atlas solver: "
        "picked corresponding landmark groups (takes priority), per-subject landmark files, or 0-landmark automatic solve."
    ),
    "atlas_lm_sync_btn": (
        "Populate subject rows inside each Landmark Group and the Per-Subject Landmark Files list from wired SOP inputs "
        "or the Cohort Directory / Manifest (auto-detecting existing sidecar landmark files)."
    ),
    "atlas_lm_export_btn": "Save picked cohort landmark groups to per-subject .mrk.json or .pinned files in <work_dir>/atlas_landmarks/ and populate the file list.",
    "atlas_lm_clear_btn": "Clear all cohort landmark groups, per-subject landmark file paths, and custom template landmark file path.",
    "atlas_num_lm_groups": (
        "Corresponding landmark groups across cohort subjects. Each group is placed in a collapsible folder with a separator "
        "between groups so large landmark sets stay organized."
    ),
    "atlas_lm_grp_fld#": "Collapsible folder for a single corresponding landmark across cohort subjects.",
    "atlas_lm_label#": "Human-readable anatomical name for this landmark group (e.g., 'ASIS', 'PubicSym', 'Ridge1').",
    "atlas_lm_type#": "Point (single matching vertex per subject) or Geodesic Curve (ordered chain of vertices per subject).",
    "atlas_lm_pts_#": "Per-subject vertex picks belonging to this corresponding landmark group.",
    "atlas_lm_subj_idx_#_#": "0-based wired SOP input index for this cohort subject (used by the viewport point picker).",
    "atlas_lm_subj_name_#_#": "Subject name/stem matching the wired SOP input or cohort file.",
    "atlas_lm_pt_#_#": "Vertex index (or space-separated indices) on this subject. Click the reselect arrow to pick directly in the viewport.",
    "atlas_template_lm_file": (
        "Optional landmark file (.mrk.json, .fcsv, or .pinned) for your Custom Atlas / Template Mesh. "
        "If left blank while cohort subjects have landmarks, the solver automatically transfers landmarks onto your template."
    ),
    "atlas_num_lm_files": "Per-subject landmark files (.mrk.json, .fcsv, or .pinned) passed to the Cohort Atlas solver via an auto-generated manifest.",
    "atlas_lm_file_subj#": "Cohort subject stem/name this landmark file belongs to.",
    "atlas_lm_file_path#": "Path to this subject's .mrk.json, .fcsv, or .pinned landmark file.",

    # --- Tab 3: Visualize ---
    "pairwise_view": (
        "Choose what to inspect in the viewport in Pairwise mode:\n"
        "- Live Morph (A -> B): Scrub smoothly from Mesh A to Mesh B using Morph t or the timeline.\n"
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
        "- Houdini Timeline ($F): Play or scrub Houdini's timeline from Start Frame to Start Frame + Frames - 1.\n"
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
        "- ARAP Polar-SLERP: As-Rigid-As-Possible rotation-aware morph (uses exported morph frames).\n"
        "- Linear (Instant): Straight-line blending between corresponding vertices computed live in memory."
    ),
    "morph_procrustes": (
        "In Linear morph mode, rigidly align Mapped Mesh B onto Mesh A first so the morph shows pure shape change "
        "rather than rigid translation/rotation."
    ),
    "morph_align_scale": "Also match overall size (isotropic scale) when Procrustes-aligning Mesh B to Mesh A in Linear morph mode.",
    "show_landmarks": (
        "Draw picked landmark points, geodesic curves, and correspondence lines in the viewport "
        "when viewing Input 0, Input 1, or Both Inputs."
    ),
    "show_boundary_loops": "Highlight open boundary edges/holes in bright red on the input mesh so you can spot unintended holes before solving.",
    "ssm_active_modes": "Internal count of retained PCA modes in the loaded SSM, used to hide unused or below-noise Mode sliders.",
    "ssm_summary": "Displays how many subjects and PCA modes (max N - 1) are in the loaded Statistical Shape Model, plus each mode's percent explained variance.",
    "atlas_view": (
        "Choose what to view in Atlas & SSM mode:\n"
        "- PCA Mode Explorer: Deform the average shape live with the Mode 1-6 sliders.\n"
        "- Correspondence QA (Deformed Atlas vs Subject): Compare the Atlas Template and each subject's deformed Atlas against its original target subject mesh.\n"
        "- PCA K-Mode Reconstruction vs Deformed Atlas: Compare a subject's K-mode PCA reconstruction against its full deformed Atlas.\n"
        "- Group Comparison Map / Group Morph: Visualize group differences, FDR significance, and discriminant morphs.\n"
        "- Mean <-> Subject Morph: Blend between the average template and any individual cohort subject.\n"
        "- Frechet Mean Template / Wired Cohort Inputs: View the undeformed average shape or raw inputs."
    ),
    "atlas_color": (
        "Color the Atlas mesh by:\n"
        "- RMS Displacement (mm): Average shape variation across the cohort at each vertex.\n"
        "- Pointwise Variance: Total 3D coordinate variance at each vertex.\n"
        "- Mode Displacement (mm): How far each vertex moved from the mean under your current PCA slider settings.\n"
        "- None: Uncolored surface."
    ),
    "pca_mode_1": "Deform the average shape along Principal Component 1 in standard deviations (-3 to +3 SD).",
    "pca_mode_2": "Deform the average shape along Principal Component 2 in standard deviations (-3 to +3 SD).",
    "pca_mode_3": "Deform the average shape along Principal Component 3 in standard deviations (-3 to +3 SD).",
    "pca_mode_4": "Deform the average shape along Principal Component 4 in standard deviations (-3 to +3 SD).",
    "pca_mode_5": "Deform the average shape along Principal Component 5 in standard deviations (-3 to +3 SD).",
    "pca_mode_6": "Deform the average shape along Principal Component 6 in standard deviations (-3 to +3 SD).",
    "reset_pca_btn": "Reset all PCA Mode sliders (Modes 1-6) back to 0.0 (the undeformed average shape).",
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
        "- Overlay: Superimposes the deformed Atlas directly on the GPA-aligned original subject mesh.\n"
        "- Side-by-Side: Places the undeformed Atlas Template (left), Deformed Atlas (center), and Original Subject (right).\n"
        "- Cohort Contact-Sheet Grid: Lays out all N deformed cohort subjects in a 2D grid.\n"
        "- Deformed Atlas Only / Original Subject Only: Isolate either mesh."
    ),
    "atlas_qa_color": (
        "Color scheme for Correspondence QA view:\n"
        "- Surface Error Heatmap (P2T mm): Exact bidirectional point-to-triangle distance (Viridis).\n"
        "- Two-Tone (Cyan Atlas vs Orange Subject): High-contrast registration check.\n"
        "- Correspondence Map (Template RGB): Maps undeformed Atlas 3D coordinates to RGB.\n"
        "- Deformation from Mean (mm): Distance moved from the Frechet mean template.\n"
        "- Area Distortion (log2 Area Ratio): Cool-Warm diverging map.\n"
        "- Shear / Fold-Over (Sym. Dirichlet + Magenta): Viridis distortion + magenta fold-overs.\n"
        "- Template Checkerboard / Iso-Stripes: Procedural 3D pattern revealing tangential drift."
    ),
    "atlas_qa_color_scale": (
        "Choose how heatmap colors are scaled:\n"
        "- Auto (Per-Subject Max): Stretches the colormap to each subject's own range.\n"
        "- Fixed Max (Cohort-Comparable): Locks the upper bound to Fixed Max across all subjects."
    ),
    "atlas_qa_color_max": "Fixed upper bound (in mm for error/displacement, or abs log2 ratio / SD excess for distortion) when Colorbar Scale is set to Fixed Max.",
    "atlas_qa_pattern_freq": "Spatial frequency (cycles across the bounding box) for Template Checkerboard and Template Iso-Stripes QA coloring.",
    "atlas_pca_k": "Number of leading PCA modes (K) used to reconstruct the selected subject in 'PCA K-Mode Reconstruction' view (0 = Fréchet mean only).",
    "atlas_pca_recon_layout": (
        "Layout for PCA K-Mode Reconstruction view:\n"
        "- Overlay: Superimposes the K-mode PCA reconstruction against the translucent full deformed Atlas.\n"
        "- Side-by-Side: Places K-Mode Recon (left), Deformed Atlas (center), and Original Subject (right).\n"
        "- K-Mode Reconstruction Only: Isolate the K-mode reconstruction mesh."
    ),
    "atlas_qa_subject_alpha": "Opacity (Alpha) of the reference mesh in Overlay / Contact-Sheet layouts.",
    "gs_map_layout": "Viewport layout when Explorer View is set to 'Group Comparison Map': Mean Atlas Difference Map, Side-by-Side (Level A | Diff | Level B), or Overlay.",
    "gs_map_color": "Vertex coloring for 'Group Comparison Map': Signed Normal Difference (mm, Cool-Warm), Mean Difference Magnitude (mm), FDR Significance Mask, Vertex Hotelling's T^2, Covariate Slope, or Scalar Field.",
    "gs_morph_mode": "Direction for 'Group Morph (Level A <-> Level B)': Group Mean Difference vector, Regularized LDA Discriminant Axis, or Continuous Covariate Slope.",
    "gs_morph_t": "Morph blend from Level A (0.0) through midpoint (0.5) to Level B (1.0) in 'Group Morph' view.",
    "gs_morph_exag": "Geometric exaggeration multiplier (1.0 = true physical difference, >1.0 amplifies subtle anatomical shifts for visualization).",
    "project_color_residual": (
        "Color the projected mesh by 'residual_mm' (the local error that the PCA shape model could not explain), "
        "highlighting anatomical anomalies or out-of-distribution regions."
    ),
    "folder_overlays": "Configure the 3D scene colormap legend and viewport labels (atlas, deformed, subject, filenames) across all views.",
    "show_legend": "Display a 3D scene colorbar or categorical swatch legend (prim group 'ims_legend') matching the active viewport coloring. Turn off before exporting the mesh from Output 0.",
    "legend_ticks": "Number of numeric tick marks along the colormap legend (default 5).",
    "legend_digits": "Decimal places displayed on legend tick labels (default 2).",
    "legend_text_color": "RGB text color used for legend ticks, title, and labels.",
    "show_labels": "Display 3D scene panel labels (prim group 'ims_labels': Atlas Template, Deformed Atlas, Original Subject, filenames, etc.). Turn off before exporting the mesh from Output 0.",
    "label_size": "Scale multiplier for 3D scene label text size (default 1.0).",
    "label_show_filenames": "When enabled, include full filenames/stems in viewport labels; disable for shorter cleaned names.",

    # --- Tab 4: Analysis & Plots ---
    "show_pc_plot_btn": "Open an interactive floating PC score / -3 to +3 SD line / scree / pair-plot window. Hover points for subject details and click any point to select that subject in the 3D viewport.",
    "export_pc_plots_btn": "Export publication-ready PC scatter plots, -3 SD to +3 SD score line plot (pc_sd_lines), Scree plot, PC1-PC3 pair-plot (SVG + PNG), and pc_scores_table.csv (with subject names, groups, SD & mm scores) into <atlas_dir>/plots/.",
    "pc_plot_type": "Chart shown in the interactive PC Plot window: 2D PC Score Scatter, per-PC -3 SD to +3 SD Score Line (0 = Mean), Scree & Cumulative Variance, or PC1-PC3 Pair-Plot Grid.",
    "pc_x_axis": "Principal Component index (1-based) plotted on the horizontal axis of the PC Score Scatter plot.",
    "pc_y_axis": "Principal Component index (1-based) plotted on the vertical axis of the PC Score Scatter plot.",
    "pc_color_by": "Color cohort subjects across all PC plots by their Group Statistics assignment (Factor A, Factor B, or Factor A x B) or use a single uniform color.",
    "pc_show_labels": "Display subject names next to each point in the PC Score Scatter and -3 SD to +3 SD Line plots.",
    "pc_show_ellipses": "Draw 95% confidence ellipses around each group (requires >= 3 subjects per group) in PC scatter and pair plots.",
    "pca_export_sd": (
        "Standard deviation range (+/-1 SD, +/-2 SD, or +/-3 SD) used when exporting PCA mode meshes "
        "(mode_XX_minus<SD>sd.vtk / mode_XX_plus<SD>sd.vtk) to pca_modes/."
    ),
    "export_pca_btn": "Immediately write +/-1, +/-2, or +/-3 SD .vtk meshes for the loaded SSM into pca_modes/ without re-running the Atlas solve.",
    "export_qa_btn": (
        "Compute and export a full-cohort QA summary table (qa_export/cohort_qa_summary.csv) and "
        "per-subject QA-annotated VTK meshes (<name>_qa.vtk) for ParaView or publication."
    ),
    "ssm_val_samples": "Number of synthetic Monte Carlo shapes drawn from the fitted Gaussian PCA model to estimate SSM Specificity (mm) per mode count K (default 200).",
    "ssm_val_btn": "Compute the 3-metric SSM Validation Triad (Compactness %, LOO/LOSO Generalization mm, and Monte Carlo Specificity mm), write ssm_validation_triad.csv, and update SSM Summary.",
    "mc_enable": (
        "Run Parallel Analysis (Monte Carlo PCA noise floor) to identify statistically significant PCA modes. "
        "Modes explaining less variance than noise are marked [NOISE] and automatically hidden in the slider list."
    ),
    "mc_method": (
        "Statistical null model for Parallel Analysis:\n"
        "- 3D-Vertex Permutation (Buja-Eyuboglu, Rigorous — Recommended): Non-parametric and SO(3) rotation-invariant.\n"
        "- Isotropic Gaussian (Horn-Wishart): Parametric null assuming equal i.i.d. Gaussian noise at every vertex."
    ),
    "mc_trials": "Number of Monte Carlo simulations to run (default 1000). Higher values give smoother 95th-percentile noise estimates.",
    "mc_threshold": (
        "How strictly to threshold against Monte Carlo noise:\n"
        "- 95th Percentile (Recommended): Retain a PCA mode only if it explains more variance than 95% of random noise cohorts.\n"
        "- Mean Noise: Retain any mode explaining more variance than the average noise cohort."
    ),
    "mc_seed": "Fixed random seed for reproducible Monte Carlo noise estimates (set to 0 for a fresh random seed every run).",
    "mc_run_btn": "Recompute the Monte Carlo noise floor on the loaded SSM and update the active Mode sliders without re-running the Atlas solve.",
    "gs_source": (
        "Where to read subject group/factor assignments:\n"
        "- In-HDA Subject Table: Edit factor labels directly in the multiparm table below.\n"
        "- CSV File: Read subject, factor_a, optional factor_b, and optional subject_id columns from an external CSV."
    ),
    "gs_design": (
        "Statistical model design:\n"
        "- 1-Way (2+ Groups): Compare 2 or more levels of Factor A (Shape ~ Factor A).\n"
        "- 2-Way Factorial (Factor A x Factor B): Test main effects of Factor A, Factor B, and their interaction."
    ),
    "gs_factor_a_name": "Custom display label for Factor A used in reports and CSV headers (e.g., 'Group', 'Diagnosis', 'Sex').",
    "gs_factor_b_name": "Custom display label for Factor B in 2-Way designs (e.g., 'Condition', 'Timepoint', 'Maneuver', 'Load').",
    "gs_cov_name": "Optional continuous covariate label (e.g., 'Age', 'BMI', 'Time_Months', 'Load_N').",
    "gs_cov_allometry": "Automatically include log(CentroidSize) as a continuous covariate in Procrustes MANCOVA to control for static allometry.",
    "gs_longitudinal": "Include a Group x Time interaction term in the MANCOVA model when a continuous time covariate is supplied.",
    "gs_target_field": (
        "Select which anatomical field to analyze in Group Stats:\n"
        "- 3D Shape Coordinates: Full 3D vertex coordinates and PCA modes.\n"
        "- Local Wall Thickness: Ray-cast opposing-wall thickness (mm) per vertex.\n"
        "- Mean / Gaussian Curvature: Intrinsic cotangent H / Gauss-Bonnet K scalar field per vertex."
    ),
    "gs_csv_path": "Path to a CSV file containing 'subject' and factor columns ('factor_a' / custom name, optional 'factor_b', 'subject_id', 'include').",
    "gs_populate_btn": "Auto-fill the Subject Factor Assignments table with all subjects from the loaded Atlas & SSM.",
    "gs_autotag_btn": "Attempt to infer Factor A (and Factor B / Subject ID in 2-Way mode) from wired SOP attributes or filenames.",
    "gs_import_csv_btn": "Load rows from Group CSV File into the editable In-HDA Subject Table.",
    "gs_export_csv_btn": "Save the current In-HDA Subject Table to <atlas_dir>/group_design.csv for reuse or external analysis.",
    "gs_num_subjects": "Per-subject factor assignments for statistical group and factorial comparisons.",
    "gs_subj_name#": "Subject name matching atlas_report.json / subjects/*_resampled.vtk.",
    "gs_factor_a#": "Factor A level for this subject (e.g., 'Control', 'Patient').",
    "gs_factor_b#": "Factor B level for this subject in 2-Way factorial designs (e.g., 'Baseline', 'Loaded').",
    "gs_subj_id#": "Optional subject/patient identifier for repeated scans or paired designs.",
    "gs_cov_val#": "Optional numeric covariate value for this subject (e.g., age, BMI, timepoint, or load). Leave blank if unused.",
    "gs_include#": "Uncheck to exclude this subject from the statistical comparison without rebuilding the Atlas.",
    "gs_k_modes": "Number of leading PCA modes used for Hotelling's T^2 / Pillai's trace, mode-by-mode tests, and Regularized LDA (0 = Auto PA).",
    "gs_n_perms": "Number of permutations for RRPP Procrustes ANOVA, Hotelling's T^2 / Pillai's trace, per-mode tests, and LDA significance (default 1000).",
    "gs_alpha": "Significance threshold alpha used for reporting flags and FDR vertex significance masking (default 0.05).",
    "gs_seed": "Fixed random seed for reproducible permutation p-values (set to 0 for a fresh random seed).",
    "gs_vertex_fwer": "Also compute permutation max-T^2 family-wise error rate (FWER) adjusted p-values across all vertices.",
    "gs_contrast_factor": "Which factor defines the pairwise Level A vs Level B contrast for LDA, vertex-wise surface testing, and viewport morphing in 2-Way designs.",
    "gs_level_a": "First level for the pairwise contrast (leave blank to automatically pick the first sorted level).",
    "gs_level_b": "Second level for the pairwise contrast (leave blank to automatically pick the second sorted level).",
    "gs_run_btn": "Run 1-Way or 2-Way RRPP Procrustes ANOVA, multivariate PC test, FDR mode-by-mode tests, LOO/LOSO-CV Regularized LDA, vertex-wise Hotelling's T^2, and centroid-size check.",
    "gs_export_btn": "Export group_stats_summary.csv, group_modes.csv, group_vertex_stats.vtk, and per-level mean VTKs into <atlas_dir>/group_stats_export/.",
    "gs_report": "Summary of omnibus RRPP Procrustes ANOVA, multivariate PC test, centroid-size allometry check, cross-validated LDA, vertex-wise FDR hits, and mode-by-mode tests.",

    # --- Tab 5: Advanced Solver ---
    "check_topo_btn": (
        "Inspect all wired input meshes for vertex/face counts, disconnected pieces, holes (boundary loops b), "
        "and handles (genus g). Shapes should share the same genus g and boundary count b before solving."
    ),
    "topo_drop_islands": "When running Auto-Clean Small Defects, remove disconnected small floating mesh islands and keep only the largest connected component.",
    "topo_max_hole_diam": "Maximum boundary loop diameter (mm) to automatically cap with a centroid fan during Auto-Clean Small Defects (0 = leave all holes open).",
    "clean_topo_btn": "Run automated small-defect topological pre-cleaning on wired inputs and write *_cleaned.vtk files into <work_dir>/cleaned_inputs/.",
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
        "Keep failed registrations for inspection. Diagnostic results remain ineligible for analysis even when the solver exits successfully."
    ),
    "multi_part_mode": (
        "Enable for multi-part assemblies (e.g., femur + tibia or multi-organ meshes). "
        "Splits each input by the Part Attribute (or connected components) and registers each matching part independently."
    ),
    "multi_part_invert_procrustes": (
        "When building a joint Multi-Part Atlas/SSM, undo each part's individual Procrustes alignment "
        "before running shared assembly GPA so relative positions and orientations between parts are preserved."
    ),
    "part_attrib": (
        "Primitive string or integer attribute used to identify matching parts across inputs (e.g., 'name', 'part', or 'class'). "
        "Leave blank (or if absent on the geometry) to split by connected components."
    ),
    "threads": "Number of CPU threads for parallel solver stages (0 = automatically use all available CPU cores).",
    "atlas_workers": (
        "Number of cohort subjects to register concurrently during Atlas & SSM builds "
        "(default 2; 0 = memory-capped auto <= 1.4 GB, 1 = sequential)."
    ),
    "early_stop_iter1": (
        "Enabled by default for speed: allows the Atlas solver to stop after outer iteration 1 "
        "if the Frechet mean template shift is already below tolerance."
    ),
    "compute_loo": (
        "Compute Leave-One-Out (LOO) generalization error curves in ssm_model.json during SSM builds."
    ),
    "extra_cli_args": "Advanced: any additional command-line flags passed straight through to implicit-minimal-matcher.",
    "atlas_template_mode": (
        "Choose how the custom atlas/template mesh is used during Cohort Atlas & SSM builds:\n"
        "- Use as Initial Template: Start from your mesh and update it to the cohort Fréchet mean.\n"
        "- Keep Template Fixed: Register every cohort subject directly onto your mesh without updating the template."
    ),
    "supplement_auto_anchors": (
        "Opt-in (--supplement-auto-anchors): When sparse user landmarks (<14) are supplied on genus >= 1 surfaces, "
        "supplement distant un-anchored regions with soft salient auto-anchors outside an exclusion radius around your landmarks."
    ),
    "pairwise_qa_display": (
        "Layout for Pairwise Correspondence QA view:\n"
        "- Overlay: Superimposes solid Mapped A -> B on semi-transparent Target B.\n"
        "- Side-by-Side: Places Input A (left), Mapped A -> B (center), and Target B (right).\n"
        "- Mapped A Only: Isolate the mapped mesh."
    ),
    "pairwise_qa_color": (
        "Color scheme for Pairwise Correspondence QA view (matching SSM Correspondence QA):\n"
        "Surface Error P2T (mm), Distinct (Mapped vs Target), Correspondence RGB, Checkerboard / Stripes Transfer, "
        "Area Distortion (log2), Shear / Fold-Over (SD-2), or Displacement (mm)."
    ),
    "pairwise_qa_color_scale": "Choose Auto (per-pair max) or Fixed Max colorbar scaling for Pairwise QA heatmaps.",
    "pairwise_qa_color_max": "Fixed upper bound for Pairwise QA heatmaps when Colorbar Scale is set to Fixed Max.",
    "pairwise_qa_pattern_freq": "Spatial frequency (cycles across the bounding box) for Pairwise Checkerboard and Stripes transfer maps.",
    "pairwise_qa_target_alpha": "Opacity (Alpha) of Target Mesh B in Pairwise QA Overlay mode.",
    "legend_scene_side": "Side of the scene bounding box where the 3D scene colormap legend is placed (Right, Left, Top, or Bottom).",
    "legend_scene_scale": "Scale multiplier for the 3D scene legend bar height and text size.",
    "legend_scene_flip": "Mirror/rotate the 3D scene legend 180 degrees around Y so it reads left-to-right when viewing back-to-front.",
    "legend_scene_offset": "Fine-tune the 3D scene legend position (X, Y, Z) in scene units relative to the geometry.",
    "label_anchor": "Where to anchor per-panel 3D labels relative to each mesh bounding box (Above, Below, Left, Right, or Center).",
    "label_offset": "Fine-tune the 3D label position offset (X, Y, Z) in scene units relative to the chosen anchor.",
    "label_scene_flip": "Mirror/rotate 3D scene labels 180 degrees around Y so they read left-to-right when viewing back-to-front.",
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
        try:
            import viewerstate.utils as _vsu
            _ntype = hou.sopNodeTypeCategory().nodeType(NODE_TYPE_NAME)
            if _ntype is not None:
                _vsu.unregister_pystate_embedded(_ntype)
        except Exception:
            pass
        print(f"Built and installed {NODE_TYPE_NAME} -> {HDA_FILE}")
    finally:
        tmp_geo.destroy()


if __name__ == "__main__":
    build()
