# -*- coding: utf-8 -*-
"""
Local (browser GPU) + Server (CPU) app using the one-view-at-a-time pattern.
UI-only module: delegates data/logic to logic_main.py

- Client (vtk.js) and Server (image stream) each get their own renderer + window.
- UI mounts exactly one view at a time with v_if (no v_show).
- No sharing live VTK renderers/windows across modes; only data is shared.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

# ------------------- Render mode / GL -------------------
# Force client-only mode; remove CPU/server mode
DEFAULT_RENDER_MODE = "client"
if DEFAULT_RENDER_MODE == "server":
    # Helps headless servers; harmless on client mode
    os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")

SHOW_NATIVE_SCALAR_BAR = False

# ------------------- VTK / trame imports -------------------
from vtkmodules.vtkRenderingOpenGL2 import *  # noqa: F401
from vtkmodules.vtkInteractionStyle import *  # noqa: F401
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera

import vtk
from vtkmodules.vtkFiltersGeometry import vtkGeometryFilter
from vtkmodules.vtkIOXML import (
    vtkXMLUnstructuredGridReader,
    vtkXMLPolyDataWriter,
    vtkXMLGenericDataObjectReader,  # Read both .vtu and .vtp
)
from vtkmodules.vtkRenderingCore import (
    vtkRenderer,
    vtkRenderWindow,
    vtkActor,
    vtkDataSetMapper,
    vtkRenderWindowInteractor,
)
try:
    from vtkmodules.vtkRenderingAnnotation import vtkScalarBarActor  # VTK >=9
except Exception:
    try:
        from vtkmodules.vtkRenderingCore import vtkScalarBarActor
    except Exception:
        vtkScalarBarActor = None  # type: ignore

from vtkmodules.vtkCommonCore import vtkFloatArray, vtkStringArray
from vtkmodules.vtkCommonDataModel import vtkUnstructuredGrid, vtkPolyData, vtkCellArray

from trame.app import get_server
from trame.ui.vuetify3 import VAppLayout
from trame.widgets import vuetify3 as v3, vtk as vtkw, html

# Ensure frontend modules are enabled so assets are served
try:
    import trame_vtk  # type: ignore
    import trame_vuetify  # type: ignore
except Exception:
    pass
import time

import time
try:
    import asyncio
except Exception:
    asyncio = None

def defer(fn, delay_s=0.06):
    """
    Run fn after a short delay so the browser can paint any overlay
    that was just enabled. Order:
      1) asyncio loop call_later (non-blocking, preferred)
      2) tiny blocking sleep (last resort; OK after state.flush())
    """
    # Try asyncio if a loop is running
    if asyncio is not None:
        try:
            loop = asyncio.get_running_loop()
            loop.call_later(delay_s, fn)
            return
        except RuntimeError:
            # no running loop -> fall through
            pass

    # LAST RESORT: block briefly *after* state.flush()
    time.sleep(delay_s)
    fn()


_T0 = time.perf_counter()

def _ts(msg: str):
    """Wall clock + relative time since app start."""
    try:
        wall = time.strftime("%H:%M:%S")
    except Exception:
        wall = "??:??:??"
    dt = time.perf_counter() - _T0
    print(f"[{wall} +{dt:7.3f}s] {msg}", flush=True)

def _ds_stats(ds):
    """Return (pts, cells) safely for logging."""
    try:
        return (int(ds.GetNumberOfPoints()), int(ds.GetNumberOfCells()))
    except Exception:
        return (-1, -1)

# ------------------- DATA PATHS -------------------
ROOT = Path(__file__).parent.resolve()
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "output"
DATA_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)

# ------------------- External logic -------------------
import logic_main as logic
BASE_OPTIONS, DEFAULT_DESIGN = logic.build_design_options(DATA_DIR)

# ------------------- Reader -------------------
reader = vtkXMLGenericDataObjectReader()  # Read both .vtu and .vtp

# ======================================================
# Helpers (NEW): robust TC assignment + label extraction
# ======================================================

def _ordered_unique(seq: List[str]) -> List[str]:
    seen = set(); out = []
    for s in seq:
        if s not in seen:
            seen.add(s); out.append(s)
    return out

def _extract_cell_labels(ds: vtkPolyData | vtkUnstructuredGrid) -> Tuple[List[str], List[str]]:
    """Find material labels per cell (strings), return (labels_per_cell, ordered_unique_labels)."""
    cd = ds.GetCellData()
    n_cells = ds.GetNumberOfCells()
    if n_cells == 0:
        return [], []
    name_candidates = ["Material", "MaterialName", "material", "materials", "Name", "Names"]
    id_candidates = ["MaterialId", "MaterialID", "material_id", "mat_id", "RegionId", "RegionID"]

    # String arrays first
    for n in name_candidates:
        arr = cd.GetAbstractArray(n)
        if arr and isinstance(arr, vtkStringArray) and arr.GetNumberOfTuples() == n_cells:
            labels = [arr.GetValue(i) for i in range(n_cells)]
            return labels, _ordered_unique(labels)

    # Numeric ids → strings
    for n in id_candidates:
        arr = cd.GetAbstractArray(n)
        if arr and arr.GetNumberOfTuples() == n_cells:
            labels = []
            try:
                for i in range(n_cells):
                    labels.append(str(arr.GetTuple1(i)))
            except Exception:
                for i in range(n_cells):
                    labels.append(str(arr.GetValue(i)))
            return labels, _ordered_unique(labels)

    return [], []

def _assign_tc_from_mapping_local(ds, label_to_value: Dict[str, float]) -> bool:
    """
    Local fallback if logic.assign_thermal_conductivity_from_mapping is unavailable.
    Only overwrites cells whose label exists in mapping; preserves others if array exists.
    Returns True if any value changed.
    """
    changed = False
    labels_per_cell, _ = _extract_cell_labels(ds)
    n_cells = ds.GetNumberOfCells()
    if n_cells == 0 or not labels_per_cell:
        return False

    cd = ds.GetCellData()
    arr = cd.GetArray("thermal_conductivity")
    if arr is None or arr.GetNumberOfTuples() != n_cells:
        arr = vtkFloatArray()
        arr.SetName("thermal_conductivity")
        arr.SetNumberOfComponents(1)
        arr.SetNumberOfTuples(n_cells)
        # Initialize to 0
        for i in range(n_cells):
            arr.SetValue(i, 0.0)
        # Replace existing array if present
        if cd.GetArray("thermal_conductivity") is not None:
            cd.RemoveArray("thermal_conductivity")
        cd.AddArray(arr)

    # Apply mapping
    for i, lab in enumerate(labels_per_cell):
        if lab in label_to_value:
            new_val = float(label_to_value[lab])
            old_val = float(arr.GetTuple1(i))
            if new_val != old_val:
                arr.SetValue(i, new_val)
                changed = True

    if changed:
        ds.Modified()
    return changed

def _ensure_dummy_input(mapper):
    try:
        if mapper.GetInput() is None and mapper.GetInputAlgorithm() is None:
            mapper.SetInputData(vtk.vtkPolyData())  # empty but valid
    except Exception:
        pass

# ======================================================
# Scene class
# ======================================================

class Scene:
    def __init__(self, name: str):
        self.name = name
        self.mapper = vtkDataSetMapper()
        self.actor = vtkActor()
        self.actor.SetMapper(self.mapper)

        self.renderer = vtkRenderer()
        self.renderer.AddActor(self.actor)
        self.renderer.SetBackground(0.1, 0.1, 0.12)

        self.scalar_bar = None
        if vtkScalarBarActor is not None and SHOW_NATIVE_SCALAR_BAR:
            try:
                sb = vtkScalarBarActor()
                sb.VisibilityOff()
                try:
                    self.renderer.AddViewProp(sb)
                except Exception:
                    self.renderer.AddActor2D(sb)
                self.scalar_bar = sb
            except Exception:
                self.scalar_bar = None

        self.ren_win = vtkRenderWindow()
        self.ren_win.AddRenderer(self.renderer)

        # Ensure mapper always has a valid input (prevents serializer crash)
        _ensure_dummy_input(self.mapper)

    def sync_scalar_bar(self):
        if not self.scalar_bar:
            return
        try:
            if self.mapper.GetScalarVisibility() and self.mapper.GetLookupTable() is not None:
                self.scalar_bar.SetLookupTable(self.mapper.GetLookupTable())
                self.scalar_bar.VisibilityOn()
            else:
                self.scalar_bar.VisibilityOff()
        except Exception:
            pass

# LUT utils
try:
    from vtkmodules.vtkCommonCore import vtkLookupTable
except Exception:
    try:
        from vtkmodules.vtkRenderingCore import vtkLookupTable
    except Exception:
        vtkLookupTable = None

def style_scalar_bar(sb):
    try:
        if not sb:
            return
        try: sb.SetMaximumWidthInPixels(80)
        except Exception: pass
        try: sb.SetMaximumHeightInPixels(220)
        except Exception: pass
        try: sb.SetNumberOfLabels(5)
        except Exception: pass
        try: sb.SetTitle("SurfaceTemperature")
        except Exception: pass
        try:
            sb.SetPosition(0.88, 0.10)
            sb.SetPosition2(0.08, 0.35)
        except Exception: pass
        try:
            tp = sb.GetTitleTextProperty(); lp = sb.GetLabelTextProperty()
            try: tp.SetFontFamilyToArial(); lp.SetFontFamilyToArial()
            except Exception: pass
            try: tp.SetFontSize(16); lp.SetFontSize(12)
            except Exception: pass
            for p in (tp, lp):
                try: p.BoldOff(); p.ItalicOff(); p.ShadowOff()
                except Exception: pass
            try: sb.SetTitleTextProperty(tp); sb.SetLabelTextProperty(lp)
            except Exception: pass
        except Exception:
            pass
    except Exception:
        pass

def apply_color_range(vmin: float, vmax: float):
    """Force both client & server to display the same scalar range on mappers."""
    try:
        if _SHARED_LUT is not None and hasattr(_SHARED_LUT, "SetRange"):
            _SHARED_LUT.SetRange(vmin, vmax)
    except Exception:
        pass

    for s in (scene_client, scene_server):
        try: s.mapper.UseLookupTableScalarRangeOff()
        except Exception: pass
        try: s.mapper.SetScalarRange(vmin, vmax)
        except Exception: pass
        try: s.mapper.InterpolateScalarsBeforeMappingOn()
        except Exception: pass
        if s.scalar_bar:
            try: s.scalar_bar.VisibilityOff()
            except Exception: pass

    update_html_legend(vmin, vmax)

    for s in (scene_client, scene_server):
        try: s.mapper.UseLookupTableScalarRangeOff()
        except Exception: pass
        try: s.mapper.SetScalarRange(vmin, vmax)
        except Exception: pass
        try: s.mapper.InterpolateScalarsBeforeMappingOn()
        except Exception: pass
        if s.scalar_bar:
            try: s.scalar_bar.VisibilityOff()
            except Exception: pass

# Create distinct client/server scenes
# Create distinct client/server scenes
scene_client = Scene("client")
scene_server = Scene("server")

# Hidden client warm-up scene (for pre-uploading to vtk.js/GPU)
_warm_scene = Scene("warmup")


_SHARED_LUT = logic.make_lut_red_yellow_green_blue()
for s in (scene_client, scene_server):
    try:
        s.mapper.SetLookupTable(_SHARED_LUT)
        s.mapper.UseLookupTableScalarRangeOn()
    except Exception:
        pass
    if s.scalar_bar:
        try:
            s.scalar_bar.SetLookupTable(_SHARED_LUT)
            style_scalar_bar(s.scalar_bar)
        except Exception:
            pass

# Server interactor (optional/headless)
HEADLESS = os.environ.get("HEADLESS", "").strip() == "1" or not os.environ.get("DISPLAY", "")
iren = vtkRenderWindowInteractor()
iren.SetRenderWindow(scene_server.ren_win)
iren.SetInteractorStyle(vtkInteractorStyleTrackballCamera())
if not HEADLESS:
    try:
        iren.Initialize()
    except Exception:
        scene_server.ren_win.SetOffScreenRendering(1)

# ------------------- TRAME APP / UI -------------------
server = get_server(client_type="vue3")
try:
    server.enable_module(trame_vtk)       # type: ignore[name-defined]
    server.enable_module(trame_vuetify)   # type: ignore[name-defined]
except Exception:
    pass

state, ctrl = server.state, server.controller


# Shared apply function extracted from Step 5 so Step 4 can reuse
def apply_temperature_and_save(*_):
    try:
        tmin = float(state.t_min); tmax = float(state.t_max)
    except Exception:
        tmin, tmax = state.t_min, state.t_max
    if tmax < tmin:
        tmin, tmax = tmax, tmin
    ds = reader.GetOutput()
    out_ext = ".vtp" if isinstance(ds, vtkPolyData) else ".vtu"
    out_name = f"updated_{Path(state.base_choice).name}{out_ext}"
    out_path = OUT_DIR / out_name
    try:
        ds = logic.apply_temperature_profile(ds, tmin, tmax)
        logic.write_dataset(ds, out_path)
        print(f"[temp][save] wrote -> {out_path}")
    except Exception as e:
        print("[temp][save][error]", e)
    try:
        _sync_both_scenes_from_reader()
        apply_color_range(tmin, tmax)
        state.show_material_legend = False; state.show_legend = True
        if state.render_mode == "client":
            _local_view_update()
        else:
            try: scene_server.ren_win.Render()
            except Exception: pass
            _remote_view_update()
    except Exception as e:
        print("[temp][post][error]", e)

ctrl.apply_temperature_and_save = apply_temperature_and_save

def _apply_boundary_choice(*_):
    # Use current state.boundary_kind
    kind = state.boundary_kind or "external"
    print(f"[STEP4][APPLY] {kind}")
    _load_step4_with_spinner(kind)

ctrl.apply_boundary_choice = _apply_boundary_choice

def tc_commit_and_apply(name, value, index, **_):
    # 1) write the FRESH client value into server state
    tc_set(name, value)

    # 2) run apply on the next event loop tick (so the state change is committed)
    try:
        server.call_later(0, lambda **__: _apply_tc_for_index(index))
    except Exception:
        _apply_tc_for_index(index)

ctrl.tc_commit_and_apply = tc_commit_and_apply

def tc_set(name, value, **_):
    key = str(name)
    print(f"[tc][input] {key} -> '{value}'")
    m = dict(state.tc_edit_map or {})
    m[key] = value
    state.tc_edit_map = m   # reassign to change reference => triggers watcher
    # mirror into the row
    for e in state.tc_entries or []:
        if e.get("name") == key:
            e["tc"] = value
    state.tc_entries = list(state.tc_entries)

ctrl.tc_set = tc_set



state.base_options = BASE_OPTIONS
state.base_choice = DEFAULT_DESIGN
state.t_min = 20.0
state.t_max = 80.0
state.render_mode = DEFAULT_RENDER_MODE  # always 'client'

state.show_legend = False
state.show_material_legend = False
state.material_legend_title = "Material"
state.material_legend_items = []

# Step 2 states
state.materials_available = False
state.material_entries = []
state.tc_available = False
state.tc_entries = []
state.tc_edit_map = {}            # name -> string

#
# state.active_step = 0
# state.step1_done = False
# state.step2_done = False
# state.step3_done = False
# state.step4_done = False
# state.step5_done = False


state.active_step = 0
state.step1_done = False
state.step2_done = False
state.step3_done = False
state.step4_done = False
state.step5_done = False

# --- Step 4 loading UX + tiny LRU cache (NEW) ---
state.loading_step4 = False
state.loading_msg = ""

# Step 3 - busy state for the button/spinner
state.step3_busy = False
state.step3_msg = ""

# Step 3 busy flag (NEW)
state.setdefault("step3_busy", False)
# Step 4 (menu spinner + colors like earlier script)
state.setdefault("step4_busy", False)          # controls the small inline spinner
state.setdefault("step4_busy_color", "primary")
state.setdefault("step4_load_token", 0)
state.setdefault("step4_current", "")

state.setdefault("step4_cache_busy", False)
# Title-level cache spinner state
state.setdefault("show_step4_cache_spinner", True)
state.setdefault("step4_cache_idle_value", 0)
state.setdefault("step4_cache_idle_color", "grey-lighten-1")
state.setdefault("step4_cache_busy_color", "primary")
state.setdefault("step4_cache_spinner_color", state.step4_cache_idle_color)

# --- warm-upload progress flags for Step 4 ---
state.setdefault("step4_warm_busy", False)
state.setdefault("step4_warm_pending", 0)

# keep spinner until visible canvas settles (client will ping ready) ---
state.setdefault("step4_settle_busy", False)


# --- NEW: gating flags for “truly interactive” clear ---
state.setdefault("step4_client_ready", False)              # visible view rendered
state.setdefault("step4_warm_ready_for_current", False)    # warm upload done for the active boundary
state.setdefault("step4_expected_kind", "")                # 'external' | 'internal'
state.setdefault("step4_active_token", 0)                  # snapshot at start of a load
state.setdefault("step4_warm_ready_hits", 0)               # count warm view 'READY' pings
state.setdefault("step4_warm_done", {"external": False, "internal": False})
# New: allow skipping warm gating after first success
state.setdefault("step4_warm_gate_enabled", True)

# after other state defaults
state.boundary_items = [
    {"title": "External", "value": "external"},
    {"title": "Internal", "value": "internal"},
]


from collections import OrderedDict
_DATA_CACHE = OrderedDict()   # path -> vtkDataObject
_MAX_CACHE = 2                # keep "external" + "internal"

_DEFERRED_WARM_BATCHES = []   # List[Tuple[str, vtkDataObject]]

def _push_cache(path, ds):
    added = path not in _DATA_CACHE
    _DATA_CACHE[path] = ds
    _DATA_CACHE.move_to_end(path)
    evicted = None
    while len(_DATA_CACHE) > _MAX_CACHE:
        evicted = _DATA_CACHE.popitem(last=False)
    keys = list(_DATA_CACHE.keys())
    _ts(f"[CACHE] {'added' if added else 'updated'}: {path}")
    if evicted:
        _ts(f"[CACHE] evicted: {evicted[0]}")
    _ts(f"[CACHE] keys now: {keys}")

def _get_cached(path):
    hit = path in _DATA_CACHE
    _ts(f"[CACHE] {'HIT' if hit else 'MISS'} for {path}")
    return _DATA_CACHE.get(path)


USE_NEW_TC_EVENTS = os.environ.get("USE_NEW_TC_EVENTS", "0") == "1"
COMMIT_ON_STEP2_CONFIRM = False

# View update placeholders (populated when views mount)
_local_view_update = lambda: None
_remote_view_update = lambda: None

# ------------------- Camera reset -------------------
def _do_reset_camera(*_):
    try:
        if state.render_mode == "client":
            fn = getattr(ctrl, "local_view_reset_camera", None)
            if callable(fn): fn()
            else: scene_client.renderer.ResetCamera(); _local_view_update()
        else:
            fn = getattr(ctrl, "remote_view_reset_camera", None)
            if callable(fn): fn()
            else: scene_server.renderer.ResetCamera()
            try: scene_server.ren_win.Render()
            except Exception: pass
            _remote_view_update()
    except Exception:
        pass

ctrl.reset_camera = _do_reset_camera

def _schedule_fit_active_view(done=None):
    """Nudge a couple of frames through the client/server view, then call done()."""
    if state.render_mode == "client":
        _ts("[FIT] client stage0: local_view.update()")
        _local_view_update()
        def _stage1(**_):
            _ts("[FIT] client stage1: reset_camera + update")
            try:
                fn = getattr(ctrl, "local_view_reset_camera", None)
                if callable(fn): fn()
            except Exception: pass
            _local_view_update()
            def _stage2(**__):
                _ts("[FIT] client stage2: reset_camera + update (final)")
                try:
                    fn2 = getattr(ctrl, "local_view_reset_camera", None)
                    if callable(fn2): fn2()
                except Exception: pass
                _local_view_update()
                if callable(done):
                    done()
            try:
                server.call_later(0.30, _stage2)
            except Exception:
                _stage2()
        try:
            server.call_later(0.05, _stage1)
        except Exception:
            _stage1()
    else:
        _ts("[FIT] server stage0: Render x2")
        try:
            scene_server.ren_win.Render(); scene_server.ren_win.Render()
        except Exception: pass
        _remote_view_update()
        def _stage1(**_):
            _ts("[FIT] server stage1: reset_camera + Render")
            try:
                fn = getattr(ctrl, "remote_view_reset_camera", None)
                if callable(fn): fn()
                else: scene_server.renderer.ResetCamera()
            except Exception: pass
            try: scene_server.ren_win.Render()
            except Exception: pass
            _remote_view_update()
            def _stage2(**__):
                _ts("[FIT] server stage2: reset_camera + Render (final)")
                try:
                    fn2 = getattr(ctrl, "remote_view_reset_camera", None)
                    if callable(fn2): fn2()
                    else: scene_server.renderer.ResetCamera()
                except Exception: pass
                try: scene_server.ren_win.Render()
                except Exception: pass
                _remote_view_update()
                if callable(done):
                    done()
            try:
                server.call_later(0.30, _stage2)
            except Exception:
                _stage2()
        try:
            server.call_later(0.05, _stage1)
        except Exception:
            _stage1()


# ------------------- Bind dataset to scene -------------------
def _bind_dataset_to_scene(ds: vtkUnstructuredGrid | vtkPolyData, scene: Scene):
    mapper = scene.mapper
    actor = scene.actor

    try:
        n_pts = ds.GetNumberOfPoints() if ds else 0
        n_cells = ds.GetNumberOfCells() if ds else 0
    except Exception:
        n_pts, n_cells = 0, 0

    if n_cells > 0 and isinstance(ds, vtkUnstructuredGrid):
        gf = vtkGeometryFilter()
        gf.SetInputData(ds)
        gf.Update()
        mapper.SetInputConnection(gf.GetOutputPort())
    elif n_pts > 0 and isinstance(ds, vtkUnstructuredGrid):
        poly = vtkPolyData()
        poly.SetPoints(ds.GetPoints())
        poly.GetPointData().ShallowCopy(ds.GetPointData())
        verts = vtkCellArray()
        for i in range(n_pts):
            verts.InsertNextCell(1); verts.InsertCellPoint(i)
        poly.SetVerts(verts)
        mapper.SetInputData(poly)
        actor.GetProperty().SetPointSize(3)
    else:
        mapper.SetInputData(ds)

    pd = ds.GetPointData() if ds else None
    cd = ds.GetCellData() if ds else None

    desired_name = None
    desired_loc = None
    active = None
    scalar_loc = None

    try:
        if cd and cd.GetArray("thermal_conductivity"):
            desired_name = "thermal_conductivity"; desired_loc = "cell"
            active = cd.GetArray("thermal_conductivity"); scalar_loc = "cell"
        elif pd and pd.GetArray("SurfaceTemperature"):
            desired_name = "SurfaceTemperature"; desired_loc = "point"
            active = pd.GetArray("SurfaceTemperature"); scalar_loc = "point"
    except Exception:
        pass

    # Support direct RGBA colors under 'MaterialColor' from either cell or point data (prefer cell)
    mat_arr = None
    mat_loc = None
    if desired_name is None:
        try:
            if cd and cd.GetArray("MaterialColor") is not None:
                mat_arr = cd.GetArray("MaterialColor"); mat_loc = "cell"
            elif pd and pd.GetArray("MaterialColor") is not None:
                mat_arr = pd.GetArray("MaterialColor"); mat_loc = "point"
        except Exception:
            mat_arr = None; mat_loc = None
        if mat_arr is not None:
            mapper.ScalarVisibilityOn()
            # Select correct data association
            if mat_loc == "cell":
                try: mapper.SetScalarModeToUseCellFieldData()
                except Exception:
                    try: mapper.SetScalarModeToUseCellData()
                    except Exception: pass
            else:
                try: mapper.SetScalarModeToUsePointFieldData()
                except Exception:
                    try: mapper.SetScalarModeToUsePointData()
                    except Exception: pass
            try: mapper.SelectColorArray("MaterialColor")
            except Exception: pass
            # Use direct scalars when unsigned char RGB/RGBA
            try:
                is_direct = (mat_arr.GetDataType() == vtk.VTK_UNSIGNED_CHAR and mat_arr.GetNumberOfComponents() in (3, 4))
            except Exception:
                is_direct = False
            if is_direct:
                try: mapper.SetColorModeToDirectScalars()
                except Exception: pass
            else:
                try: mapper.SetColorModeToMapScalars()
                except Exception: pass
        else:
            if pd and pd.GetScalars():
                active = pd.GetScalars(); scalar_loc = "point"
            elif cd and cd.GetScalars():
                active = cd.GetScalars(); scalar_loc = "cell"

    if active is not None and (desired_name is not None or mat_arr is None):
        mapper.ScalarVisibilityOn()
        loc = (desired_loc or scalar_loc)
        if loc == "cell":
            used_field_mode = False
            try: mapper.SetScalarModeToUseCellFieldData(); used_field_mode = True
            except Exception: used_field_mode = False
            if used_field_mode:
                try: mapper.SelectColorArray(desired_name or (active.GetName() if active else None))
                except Exception: pass
            else:
                try:
                    if desired_name:
                        cd = ds.GetCellData()
                        if cd: cd.SetActiveScalars(desired_name)
                except Exception: pass
                try: mapper.SetScalarModeToUseCellData()
                except Exception: pass
        else:
            used_field_mode = False
            try: mapper.SetScalarModeToUsePointFieldData(); used_field_mode = True
            except Exception: used_field_mode = False
            if used_field_mode:
                try: mapper.SelectColorArray(desired_name or (active.GetName() if active else None))
                except Exception: pass
            else:
                try:
                    if desired_name:
                        pd = ds.GetPointData()
                        if pd: pd.SetActiveScalars(desired_name)
                except Exception: pass
                try: mapper.SetScalarModeToUsePointData()
                except Exception: pass

        try:
            if desired_name: mapper.SelectColorArray(desired_name)
            elif active.GetName(): mapper.SelectColorArray(active.GetName())
        except Exception: pass

        is_direct = False
        try:
            is_direct = (active.GetDataType() == vtk.VTK_UNSIGNED_CHAR and active.GetNumberOfComponents() in (3, 4))
        except Exception:
            pass

        if is_direct:
            try: mapper.SetColorModeToDirectScalars()
            except Exception: pass
        else:
            mapper.SetColorModeToMapScalars()
            try: rng = active.GetRange()
            except Exception: rng = None
            if rng and (rng[1] - rng[0]) > 0:
                mapper.SetScalarRange(rng)
            try:
                mapper.SetLookupTable(_SHARED_LUT)
                mapper.UseLookupTableScalarRangeOn()
            except Exception: pass
    elif mat_arr is None:
        mapper.ScalarVisibilityOff()
        prop = actor.GetProperty()
        prop.SetRepresentationToSurface()
        prop.BackfaceCullingOff()
        prop.SetColor(1.0, 1.0, 1.0)
        prop.SetOpacity(1.0)

    if scene.scalar_bar:
        try:
            scene.scalar_bar.SetLookupTable(_SHARED_LUT)
            style_scalar_bar(scene.scalar_bar)
            scene.scalar_bar.VisibilityOff()
        except Exception:
            pass

    scene.sync_scalar_bar()
    scene.renderer.ResetCamera()

# ------------------- TC editor rebuild/sync -------------------
def _rebuild_material_entries_from_ds():
    try:
        ds = reader.GetOutput()
        ordered, counts = logic.extract_material_labels_and_counts(ds)
        if not ordered:
            state.material_entries = []; state.materials_available = False
            return False
        applied, items = logic.detect_and_assign_material_colors(ds)
        style_map = {it["name"]: it["style"] for it in items} if applied else {}
        entries = []
        for lab in ordered:
            entries.append({
                "old": lab, "new": lab,
                "count": counts.get(lab, 0),
                "style": style_map.get(lab, "background: #888; width: 40px; height: 14px; border-radius: 2px;"),
            })
        state.material_entries = entries; state.materials_available = True
        state.material_legend_title = "Material"
        return True
    except Exception:
        state.material_entries = []; state.materials_available = False
        return False

def _extract_step1_materials_from_current_ds():
    try:
        ds = reader.GetOutput()
        applied, items = logic.detect_and_assign_material_colors(ds)
        if not (applied and items):
            items = logic.build_legend_items_from_materialcolor(ds)
        if items:
            state.step1_material_legend_items = items
            state.step1_materials_available = True
        else:
            state.step1_material_legend_items = []
            state.step1_materials_available = False
    except Exception:
        state.step1_material_legend_items = []
        state.step1_materials_available = False






def _rebuild_tc_entries_from_ds():
    try:
        ds = reader.GetOutput()
        ordered, tc_map = logic.summarize_tc_by_material(ds)
        if not ordered:
            state.tc_entries = []; state.tc_available = False; state.tc_edit_map = {}
            return False
        applied, items = logic.detect_and_assign_material_colors(ds)
        style_map = {it["name"]: it["style"] for it in items} if applied else {}
        entries = []; edit_map = {}
        for lab in ordered:
            val = tc_map.get(lab, "")
            val_str = "" if val == "" or val is None else f"{val}"
            entries.append({
                "name": lab,
                "tc": val_str,
                "tc_saved": val_str,
                "dirty": False,
                "style": style_map.get(lab, "background: #888; width: 40px; height: 14px; border-radius: 2px;"),
            })
            edit_map[lab] = val_str

        # Merge with existing user edits, preserving edits
        # current = dict(state.tc_edit_map or {})
        # merged = dict(edit_map); merged.update(current)
        state.tc_entries = entries
        state.tc_available = True
        # state.tc_edit_map = merged
        state.tc_edit_map = dict(edit_map)
        # print("[tc][rebuild] entries:", entries)
        # print("[tc][rebuild] edit_map:", merged)
        return True
    except Exception as e:
        print("[tc][rebuild][error]", e)
        state.tc_entries = []; state.tc_available = False; state.tc_edit_map = {}
        return False

def _refresh_tc_saved_from_ds():
    try:
        ds = reader.GetOutput()
        ordered, tc_map = logic.summarize_tc_by_material(ds)
        map_str = {k: ("" if v == "" or v is None else f"{v}") for k, v in (tc_map or {}).items()}
        updated = False
        for entry in list(state.tc_entries or []):
            name = entry.get("name", "")
            saved = map_str.get(name, "")
            if entry.get("tc_saved", None) != saved:
                entry["tc_saved"] = saved; updated = True
            cur = str(entry.get("tc", ""))
            try:
                state.tc_edit_map[name] = cur
            except Exception:
                pass
            # dirty flag
            try:
                is_dirty = (float(cur) != float(saved))
            except Exception:
                is_dirty = (cur != saved)
            entry["dirty"] = is_dirty
        if updated:
            state.tc_entries = list(state.tc_entries)
        print("[tc][refresh_saved] map:", map_str)
    except Exception as e:
        print("[tc][refresh_saved][error]", e)

# ------------------- Name-based input handler (PRINTS ADDED) -------------------
def _on_tc_by_name(name, value, **_):
    key = str(name)
    print(f"[tc][input] {key} -> '{value}'")
    try:
        tmp = dict(state.tc_edit_map or {})
    except Exception:
        tmp = {}
    tmp[key] = value
    state.tc_edit_map = tmp
    # mirror into entries
    idx = None
    for i, e in enumerate(list(state.tc_entries or [])):
        if e.get("name") == key:
            idx = i; break
    if idx is not None:
        entry = state.tc_entries[idx]
        entry["tc"] = value
        saved = str(entry.get("tc_saved", ""))
        try:
            dirty = (float(value) != float(saved))
        except Exception:
            dirty = (str(value) != saved)
        entry["dirty"] = dirty
        state.tc_entries = list(state.tc_entries)
    print("[tc][input] edit_map snapshot:", dict(state.tc_edit_map))

# ------------------- APPLY (PRINTS + fallback assign) -------------------
def _apply_tc_for_index(index=None, **kwargs):
    """Apply thermal_conductivity mapping from current edit map. Index is for UX; we always apply the full map."""
    try:
        # Build numeric mapping from edit_map
        label_to_value: Dict[str, float] = {}
        for k, v in (state.tc_edit_map or {}).items():
            if v is None or v == "":
                continue
            try:
                label_to_value[str(k)] = float(v)
            except Exception:
                print(f"[tc][apply] skip parse error: {k} -> '{v}'")
        print("[tc][apply] incoming mapping:", label_to_value)

        if not label_to_value:
            print("[tc][apply] nothing to apply")
            return

        ds = reader.GetOutput()

        changed = False
        # Try external logic
        try:
            changed = logic.assign_thermal_conductivity_from_mapping(ds, label_to_value)
            print("[tc][apply] logic.assign_... ->", changed)
        except Exception as e:
            print("[tc][apply] logic fallback due to:", e)
            changed = _assign_tc_from_mapping_local(ds, label_to_value)
            print("[tc][apply] local_assign ->", changed)

        # Update rendering
        if changed:
            _bind_dataset_to_scene(ds, scene_client)
            _bind_dataset_to_scene(ds, scene_server)
            try:
                cd = ds.GetCellData(); arr = cd.GetArray("thermal_conductivity") if cd else None
                if arr:
                    rng = arr.GetRange()
                    if rng and (rng[1] - rng[0]) > 0:
                        apply_color_range(rng[0], rng[1])
                        print(f"[tc][apply] range -> {rng[0]:.6g} .. {rng[1]:.6g}")
                state.legend_title = "thermal_conductivity"
                state.show_legend = True
                state.show_material_legend = False
            except Exception:
                pass

            # Invalidate downstream steps and return to Step 2
            try:
                state.step5_done = False
                state.step4_done = False
                state.step3_done = False
                state.step2_done = False
                state.active_step = 1  # Step 2
                try:
                    state.flush()
                except Exception:
                    pass
                _ts("[tc][apply] invalidated steps 3–5 and moved back to Step 2")
            except Exception:
                pass
        else:
            print("[tc][apply] no cell values changed")

        _refresh_tc_saved_from_ds()

        # Paint now
        if state.render_mode == "client":
            _local_view_update()
        else:
            try: scene_server.ren_win.Render()
            except Exception: pass
            _remote_view_update()

    except Exception as e:
        print("[tc][apply][error]", e)

# ------------------- Simple index-based mirror (kept) -------------------
def _on_tc_value(i, value, **_):
    try:
        idx = int(i)
        if 0 <= idx < len(state.tc_entries):
            entry = state.tc_entries[idx]
            entry["tc"] = value
            saved = str(entry.get("tc_saved", ""))
            try:
                dirty = (float(value) != float(saved))
            except Exception:
                dirty = (str(value) != saved)
            entry["dirty"] = dirty
            state.tc_entries = list(state.tc_entries)
    except Exception:
        pass

# ------------------- Sync scenes from reader -------------------
def _sync_both_scenes_from_reader():
    ds = reader.GetOutput()

    applied_mat, items = logic.detect_and_assign_material_colors(ds)
    if not (applied_mat and items):
        items = logic.build_legend_items_from_materialcolor(ds)

    have_st = False; have_tc = False
    rng_st = None; rng_tc = None
    try:
        pd = ds.GetPointData(); cd = ds.GetCellData()
        scal_st = pd.GetArray("SurfaceTemperature") if pd else None
        scal_tc = cd.GetArray("thermal_conductivity") if cd else None
        if scal_st:
            have_st = True; rng_st = scal_st.GetRange()
        if scal_tc:
            have_tc = True; rng_tc = scal_tc.GetRange()
    except Exception:
        pass

    _bind_dataset_to_scene(ds, scene_client)
    _bind_dataset_to_scene(ds, scene_server)

    try:
        if int(state.active_step or 0) == 0:
            if items:
                state.step1_material_legend_items = items
                state.step1_materials_available = True
            else:
                state.step1_material_legend_items = []
                state.step1_materials_available = False
    except Exception:
        pass

    if have_st:
        try:
            tmin = float(state.t_min); tmax = float(state.t_max)
            if tmax < tmin: tmin, tmax = tmax, tmin
            apply_color_range(tmin, tmax)
        except Exception:
            if rng_st and (rng_st[1]-rng_st[0])>0:
                apply_color_range(rng_st[0], rng_st[1])
        state.legend_title = "SurfaceTemperature"
        state.show_legend = True
        state.show_material_legend = False
        state.materials_available = False
        state.material_entries = []
        _rebuild_tc_entries_from_ds()
    elif have_tc:
        if rng_tc and (rng_tc[1]-rng_tc[0])>0:
            apply_color_range(rng_tc[0], rng_tc[1])
        state.legend_title = "thermal_conductivity"
        state.show_legend = True
        state.show_material_legend = False
        state.materials_available = False
        state.material_entries = []
        _rebuild_tc_entries_from_ds()
    else:
        if items:
            state.material_legend_items = items
            state.show_material_legend = True
            state.show_legend = False
            state.materials_available = False
            _rebuild_material_entries_from_ds()
            _rebuild_tc_entries_from_ds()
        else:
            for s in (scene_client, scene_server):
                if s.scalar_bar:
                    try: s.scalar_bar.VisibilityOff()
                    except Exception: pass
            state.show_legend = False
            state.show_material_legend = False
            state.materials_available = False
            state.material_entries = []
            state.tc_available = False
            state.tc_entries = []


# ------------------- Sync from an arbitrary dataset (no reader.Update) -------------------
def _sync_from_ds(ds):
    applied_mat, items = logic.detect_and_assign_material_colors(ds)
    if not (applied_mat and items):
        items = logic.build_legend_items_from_materialcolor(ds)

    have_st = False; have_tc = False
    rng_st = None; rng_tc = None
    try:
        pd = ds.GetPointData(); cd = ds.GetCellData()
        scal_st = pd.GetArray("SurfaceTemperature") if pd else None
        scal_tc = cd.GetArray("thermal_conductivity") if cd else None
        if scal_st:
            have_st = True; rng_st = scal_st.GetRange()
        if scal_tc:
            have_tc = True; rng_tc = scal_tc.GetRange()
    except Exception:
        pass

    _bind_dataset_to_scene(ds, scene_client)
    _bind_dataset_to_scene(ds, scene_server)

    try:
        if int(state.active_step or 0) == 0:
            if items:
                state.step1_material_legend_items = items
                state.step1_materials_available = True
            else:
                state.step1_material_legend_items = []
                state.step1_materials_available = False
    except Exception:
        pass

    if have_st:
        try:
            tmin = float(state.t_min); tmax = float(state.t_max)
            if tmax < tmin: tmin, tmax = tmax, tmin
            apply_color_range(tmin, tmax)
        except Exception:
            if rng_st and (rng_st[1]-rng_st[0]) > 0:
                apply_color_range(rng_st[0], rng_st[1])
        state.legend_title = "SurfaceTemperature"
        state.show_legend = True
        state.show_material_legend = False
        state.materials_available = False
        state.material_entries = []
        _rebuild_tc_entries_from_ds()
    elif have_tc:
        if rng_tc and (rng_tc[1]-rng_tc[0]) > 0:
            apply_color_range(rng_tc[0], rng_tc[1])
        state.legend_title = "thermal_conductivity"
        state.show_legend = True
        state.show_material_legend = False
        state.materials_available = False
        state.material_entries = []
        _rebuild_tc_entries_from_ds()
    else:
        if items:
            state.material_legend_items = items
            state.show_material_legend = True
            state.show_legend = False
            state.materials_available = False
            _rebuild_material_entries_from_ds()
            _rebuild_tc_entries_from_ds()
        else:
            for s in (scene_client, scene_server):
                if s.scalar_bar:
                    try: s.scalar_bar.VisibilityOff()
                    except Exception: pass
            state.show_legend = False
            state.show_material_legend = False
            state.materials_available = False
            state.material_entries = []
            state.tc_available = False
            state.tc_entries = []

# ------------------- Hidden client warm upload -------------------
def _client_warm_upload(ds, label=""):
    """
    Push 'ds' through the hidden LocalView so vtk.js builds client buffers.
    Drives step4_warm_busy/pending so the title spinner reflects warm status.
    Returns (ok: bool, elapsed_s: float or None).
    """
    # Mark warm start
    try:
        state.step4_warm_pending = int(state.step4_warm_pending or 0) + 1
        state.step4_warm_busy = True
        try: state.flush()
        except Exception: pass
    except Exception:
        pass

    try:
        _bind_dataset_to_scene(ds, _warm_scene)
        fn = getattr(ctrl, "warm_view_update", None)
        if not callable(fn):
            _ts(f"[WARMUP][DEFER] warm_view_update not ready; will run later when client connects ({label})")
            return False, None
        t0 = time.perf_counter()
        fn()  # triggers upload to client (vtk.js)
        dt = time.perf_counter() - t0
        _ts(f"[WARMUP][OK] client-upload '{label}' in {dt:.3f}s  pts,cells={_ds_stats(ds)}")

        try:
            if str(label) in ("external", "internal"):
                done_map = dict(state.step4_warm_done or {})
                done_map[str(label)] = True
                state.step4_warm_done = done_map
                try:
                    state.flush()
                except Exception:
                    pass
        except Exception:
            pass

        return True, dt

    except Exception as e:
        _ts(f"[WARMUP][ERROR] {label}: {e}")
        return False, None
    finally:
        # Mark warm end
        try:
            state.step4_warm_pending = max(0, int(state.step4_warm_pending or 0) - 1)
            if state.step4_warm_pending == 0:
                state.step4_warm_busy = False
            try: state.flush()
            except Exception: pass
        except Exception:
            pass


def _warm_client_both(ds_ext, ds_int):
    """
    Warm client for external/internal. If warm_view_update isn't ready yet,
    defer to on_server_ready and log both the deferral and the eventual run.
    """
    need_defer = []
    if ds_ext is not None:
        ok, _ = _client_warm_upload(ds_ext, "external")
        if not ok:
            need_defer.append(("external", ds_ext))
    if ds_int is not None:
        ok, _ = _client_warm_upload(ds_int, "internal")
        if not ok:
            need_defer.append(("internal", ds_int))

    if need_defer:
        # Save for the warm view's on_ready (hidden view)
        try:
            _DEFERRED_WARM_BATCHES.extend(need_defer)
            _ts(f"[WARMUP][DEFER] will run on warm view 'on_ready' for {', '.join(l for l, _ in need_defer)}")
        except Exception as e:
            _ts(f"[WARMUP][DEFER][ERROR] {e}")



# ------------------- Load / init -------------------
def load_base(path: str):
    print("[load] reading:", path)
    reader.SetFileName(path)
    reader.Update()
    _sync_both_scenes_from_reader()
    _schedule_fit_active_view()

try:
    _init_path = logic.get_step1_path(DEFAULT_DESIGN)
except Exception:
    _init_path = DEFAULT_DESIGN



# load_base(_init_path)

load_base(_init_path)

# ============= NEW: Prefetch step-4 data into cache =============
def _cache_step4_kind(kind: str):
    """Load a step-4 dataset (external/internal) with a throwaway reader and cache a deep copy."""
    try:
        path = logic.get_step4_path(state.base_choice, kind)
    except Exception:
        _ts(f"[STEP4][PREFETCH] path resolve failed for {kind}")
        return
    if not os.path.exists(path):
        _ts(f"[STEP4][PREFETCH] missing file: {path}")
        return
    if _get_cached(path) is not None:
        _ts(f"[STEP4][PREFETCH] cache hit for {kind}")
        return
    _ts(f"[STEP4][PREFETCH] reading {kind} -> {path}")
    r = vtkXMLGenericDataObjectReader()
    r.SetFileName(path)
    t0 = time.perf_counter()
    r.Update()
    ds = r.GetOutput()
    if ds is None:
        _ts(f"[STEP4][PREFETCH] no data for {kind}")
        return
    if isinstance(ds, vtk.vtkPolyData):
        copy = vtk.vtkPolyData(); copy.DeepCopy(ds)
    else:
        copy = vtk.vtkUnstructuredGrid(); copy.DeepCopy(ds)
    _push_cache(path, copy)
    _ts(f"[STEP4][PREFETCH] {kind} done in {(time.perf_counter()-t0):.3f}s  pts,cells={_ds_stats(copy)}")

def _prefetch_step4_cache(done=None):
    if state.step4_cache_busy:
        if callable(done):
            try:
                server.call_later(0.01, done)
            except Exception:
                done()
        return

    state.step4_cache_busy = True
    try: state.flush()
    except Exception: pass
    _ts("[STEP4][PREFETCH] start for external+internal")

    def _run(**_):
        try:
            for k in ("external", "internal"):
                _cache_step4_kind(k)

            # Warm the client: immediate if possible, or defer until client connects.
            try:
                p_ext = logic.get_step4_path(state.base_choice, "external")
                p_int = logic.get_step4_path(state.base_choice, "internal")
                ds_ext = _get_cached(p_ext)
                ds_int = _get_cached(p_int)
                if (ds_ext is not None) or (ds_int is not None):
                    _warm_client_both(ds_ext, ds_int)
                _ts("[WARMUP] requested (immediate or deferred)")
            except Exception as e:
                _ts(f"[WARMUP] skipped due to error: {e}")



        finally:
            state.step4_cache_busy = False
            try:
                state.flush()
            except Exception:
                pass
            _ts("[STEP4][PREFETCH] finished")
            if callable(done):
                done()

    try:
        server.call_later(0.02, _run)
    except Exception:
        _run()


# ================================================================

def _load_step4_with_spinner(boundary_kind: str):
    # Guard re-entrancy: ignore if already busy
    if state.step4_busy:
        _ts("[STEP4][APPLY] ignored (busy)")
        return

    # Bump load token so late timers from previous loads won't fire
    # Bump load token so late timers from previous loads won't fire
    try:
        state.step4_load_token = int(state.step4_load_token or 0) + 1
    except Exception:
        state.step4_load_token = 1

    # --- NEW: snapshot token + reset gating for this generation ---
    state.step4_active_token = int(state.step4_load_token or 0)
    state.step4_expected_kind = str(boundary_kind or "")
    state.step4_client_ready = False
    state.step4_warm_ready_for_current = False
    state.step4_warm_ready_hits = 0


    # Spinner/overlay ON
    state.step4_busy = True
    state.loading_step4 = True
    state.loading_msg = f"Loading {boundary_kind} surface…"
    try:
        state.flush()
    except Exception:
        pass

    _ts(f"[STEP4][APPLY] {boundary_kind}")
    _ts("[STEP4][SCHED] scheduling _do_load")

    def _do_load(**_):
        t0_all = time.perf_counter()
        load_source = "unknown"
        try:
            # --- Resolve path
            try:
                base = os.path.dirname(logic.get_step4_path(state.base_choice, "external"))
            except Exception:
                base = str(DATA_DIR)
            _ts(f"[STEP4][RESOLVE] base={base} kind={boundary_kind}")

            try:
                path = logic.get_step4_path(state.base_choice, boundary_kind)
            except Exception:
                path = logic.get_step4_path(state.base_choice, "external")

            exists = os.path.exists(path)
            _ts(f"[STEP4][PATH] {path}  exists={exists}")
            if not exists:
                raise FileNotFoundError(path)

            # --- Load dataset (cache or disk)
            cached = _get_cached(path)
            if cached is not None:
                pts, cells = _ds_stats(cached)
                _ts(f"[STEP4][CACHE] hit  pts={pts}  cells={cells}")
                load_source = "cache"

                # Align filename for future operations, but DO NOT call reader.Update()
                try:
                    reader.SetFileName(path)
                except Exception:
                    pass

                # Bind + sync directly from the cached dataset (no reader.Update cost)
                _bind_dataset_to_scene(cached, scene_client)
                _bind_dataset_to_scene(cached, scene_server)
                _sync_from_ds(cached)


            else:
                # Disk read
                _ts("[STEP4][READ] start reader.Update()")
                t0 = time.perf_counter()
                reader.SetFileName(path)
                reader.Update()
                t_read = time.perf_counter() - t0
                ds = reader.GetOutput()
                pts, cells = _ds_stats(ds)
                _ts(f"[STEP4][READ] done in {t_read:.3f}s  pts={pts}  cells={cells}")

                # Deep copy for cache so later filters won’t mutate cached data
                t0 = time.perf_counter()
                if isinstance(ds, vtk.vtkPolyData):
                    copy = vtk.vtkPolyData(); copy.DeepCopy(ds)
                else:
                    copy = vtk.vtkUnstructuredGrid(); copy.DeepCopy(ds)
                _ts(f"[STEP4][CACHE] deep copy took {(time.perf_counter()-t0):.3f}s")
                _push_cache(path, copy)
                load_source = "disk"

                # Bind new ds
                _bind_dataset_to_scene(copy, scene_client)
                _bind_dataset_to_scene(copy, scene_server)

                # Sync UI/legends and table state
                _sync_both_scenes_from_reader()

                state.step4_current = boundary_kind
                _ts(f"[STEP4][SHOW] now displaying: {state.step4_current}")

            # Sanity: confirm mapper has input
            try:
                ci = scene_client.mapper.GetInput()
                si = scene_server.mapper.GetInput()
                cpts, ccells = _ds_stats(ci) if ci else (-1, -1)
                spts, scells = _ds_stats(si) if si else (-1, -1)
                _ts(f"[STEP4][BIND] client mapper input pts={cpts} cells={ccells}")
                _ts(f"[STEP4][BIND] server mapper input pts={spts} cells={scells}")
            except Exception:
                pass

            # --- Finish AFTER we’ve forced a couple of paints
            def _finish():
                _ts("[STEP4][PAINT] at least one frame presented")
                total = time.perf_counter() - t0_all
                _ts(f"[STEP4][LOAD][SUCCESS] kind={boundary_kind} source={load_source} total={total:.3f}s")

                # For client mode: wait for client to report ready (two RAFs) -> mark_client_ready() -> view_first_ready()
                # For server mode: we can finalize immediately after paints
                if str(state.render_mode) != "client":
                    try:
                        ctrl.view_first_ready()
                    except Exception:
                        # fallback clear
                        state.step4_busy = False
                        state.loading_step4 = False
                        state.step4_settle_busy = False
                        state.loading_msg = ""
                        try:
                            state.flush()
                        except Exception:
                            pass
                    return

                # Client path: keep settle flag ON so client watcher pings back
                state.step4_settle_busy = True
                try:
                    state.flush()
                except Exception:
                    pass
                _ts("[STEP4][SPINNER] waiting for client on_ready to clear")

            # Keep spinner a bit longer until the visible view confirms readiness (via client RAFs)
            state.step4_settle_busy = True
            try:
                state.flush()
            except Exception:
                pass

            _schedule_fit_active_view(done=_finish)

            # Safety net: watchdog—if something blocks, don’t leave spinner forever
            def _watchdog(**__):
                if state.step4_busy or state.loading_step4 or (state.render_mode == "client" and state.step4_settle_busy):
                    _ts("[STEP4][WATCHDOG] forcing ready after 30s via view_first_ready()")
                    try:
                        ctrl.view_first_ready()
                    except Exception:
                        # fallback clear
                        state.step4_busy = False
                        state.loading_step4 = False
                        state.step4_settle_busy = False
                        state.loading_msg = ""
                        try:
                            state.flush()
                        except Exception:
                            pass
            try:
                server.call_later(30.0, _watchdog)
            except Exception:
                try:
                    import asyncio
                    loop = asyncio.get_running_loop()
                    loop.call_later(30.0, _watchdog)
                except Exception:
                    pass

        except Exception as e:
            _ts(f"[STEP4][ERROR] {e}")
            state.step4_busy = False
            state.loading_step4 = False
            state.loading_msg = ""
            try:
                state.flush()
            except Exception:
                pass

    defer(lambda: _do_load(), delay_s=0.02)



# ------------------- HTML legend -------------------
state.legend_style_ramp = ""
state.legend_label0 = ""; state.legend_label1 = ""; state.legend_label2 = ""; state.legend_label3 = ""; state.legend_label4 = ""
state.legend_title = "SurfaceTemperature"

def update_html_legend(vmin: float, vmax: float):
    try:
        grad = logic.css_gradient_from_colormap(_SHARED_LUT, n=32)
    except Exception:
        grad = "linear-gradient(to top, #000 0%, #fff 100%)"
    state.legend_style_ramp = (
        f"background: {grad}; width: 14px; height: 220px; "
        "border-radius: 2px; border: 1px solid rgba(255,255,255,0.6);"
    )
    vals = [vmin + i*(vmax-vmin)/4.0 for i in range(5)]
    state.legend_label0 = f"{vals[0]:.3g}"
    state.legend_label1 = f"{vals[1]:.3g}"
    state.legend_label2 = f"{vals[2]:.3g}"
    state.legend_label3 = f"{vals[3]:.3g}"
    state.legend_label4 = f"{vals[4]:.3g}"

# ------------------- UI -------------------
with VAppLayout(server) as root:
    html.Style(
        """
        .v-application .v-app-bar { display: none !important; height: 0 !important; }
        .v-application .v-main    { padding-top: 0 !important; }
        .step-title { display: flex; align-items: center; gap: 8px; }
        .done-badge { display: inline-flex; align-items: center; justify-content: center; width: 18px; height: 18px; border: 1px solid #a5d6a7; border-radius: 3px; }
        .done-badge .v-icon { color: #4caf50 !important; font-size: 14px; line-height: 1; }
        """
    )

    with v3.VNavigationDrawer(location="right", width=380, permanent=True):
        with v3.VSheet(elevation=0, classes="pa-4"):
            html.Div("DeepSim Demo.", classes="text-h6 font-weight-medium mb-1")
            html.Div("The purpose of the demo is to illustrate the simulation work flow.", classes="text-body-2 text-medium-emphasis")
        v3.VDivider(classes="my-2")

        with v3.VExpansionPanels(v_model=("active_step", state.active_step)):
            # Step 1
            with v3.VExpansionPanel():
                with v3.VExpansionPanelTitle(classes="step-title"):
                    html.Span("Step 1: Select Design")
                    with html.Span(classes="done-badge"):
                        v3.VIcon("mdi-check", v_show=("step1_done",), color="success")
                with v3.VExpansionPanelText():
                    v3.VSelect(
                        v_model=("base_choice", state.base_choice),
                        items=("base_options", state.base_options),
                        label="Design folder", density="compact", hide_details=True, clearable=False,
                    )
                    def _confirm_step1(*_):
                        _extract_step1_materials_from_current_ds()
                        state.step1_done = True; state.active_step = 1
                        try:
                            step2_path = logic.get_step2_path(state.base_choice)
                            load_base(step2_path)
                        except Exception:
                            pass
                    v3.VBtn("Confirm & Continue", color="success", variant="elevated", classes="mt-3", click=_confirm_step1)

            # Step 2
            with v3.VExpansionPanel(disabled=("!step1_done",)):
                with v3.VExpansionPanelTitle(classes="step-title"):
                    html.Span("Step 2: Update Design Parameters")
                    with html.Span(classes="done-badge"):
                        v3.VIcon("mdi-check", v_show=("step2_done",), color="success")
                with v3.VExpansionPanelText():
                    with html.Div(v_if=("tc_available", state.tc_available)):
                        html.Div("Type to edit each material's thermal conductivity. Press Apply to update the view.",
                                 classes="text-body-2 text-medium-emphasis mb-2")
                        with html.Div(
                                v_for="(item, i) in tc_entries",
                                key=("item.name",),
                                # name | input | Log | Apply
                                style="display: grid; grid-template-columns: auto 1fr auto; align-items: center; gap: 8px; margin-bottom: 6px;",
                        ):
                            html.Div(v_text="item.name", classes="text-caption", style="font-weight: 600;")

                            v3.VTextField(
                                v_model=("tc_edit_map[item.name]",),
                                type="text",
                                inputmode="decimal",
                                density="compact",
                                hide_details=True,
                                variant="outlined",
                                label="Thermal conductivity",
                                events={
                                    # send every keystroke to the server -> prints [tc][input] and updates tc_edit_map
                                    "update:modelValue": (ctrl.tc_set, "[item.name, $event]"),
                                    "keyup.enter": (_apply_tc_for_index, "[i]"),
                                    "blur": (_apply_tc_for_index, "[i]"),
                                },
                            )

                            v3.VBtn(
                                "Apply",
                                size="x-small",
                                variant="tonal",
                                color="primary",
                                density="compact",
                                classes="ma-0",
                                click=(ctrl.tc_commit_and_apply, "[item.name, tc_edit_map[item.name], i]"),
                                disabled=("loading_step4",),
                            )

                    with html.Div(v_if=("!tc_available",)):
                        html.Div("No material labels detected. Thermal conductivity assignment is unavailable.",
                                 classes="text-body-2 text-medium-emphasis")

                    def _confirm_step2(*_):
                        try:
                            if COMMIT_ON_STEP2_CONFIRM:
                                _apply_tc_for_index()
                        except Exception:
                            pass
                        try:
                            ds = reader.GetOutput()
                            path = reader.GetFileName()
                            if path:
                                logic.write_dataset(ds, path)
                                print(f"[tc][save] wrote -> {path}")
                            else:
                                print("[tc][save] reader has no fileName; skipping")
                        except Exception as e:
                            print("[tc][save][error]", e)
                        state.step2_done = True; state.active_step = 2
                    v3.VBtn("Confirm & Continue", color="success", variant="elevated", classes="mt-3", click=_confirm_step2)

            # Step 3
            with v3.VExpansionPanel(disabled=("!step2_done",)):
                with v3.VExpansionPanelTitle(classes="step-title"):
                    html.Span("Step 3: Modelization")
                    with html.Span(classes="done-badge"):
                        v3.VIcon("mdi-check", v_show=("step3_done",), color="success")
                with v3.VExpansionPanelText():
                    html.Div("Modelized geometry is displayed when this step opens.", classes="text-body-2 text-medium-emphasis")


                    def _confirm_step3(*_):
                        if state.step3_busy:
                            _ts("[STEP3] click ignored (already busy)")
                            return

                        state.step3_busy = True
                        state.step3_msg = "Preparing Step 4…"
                        # Reset warm gating at the start of Step 3 (new pipeline)
                        try:
                            state.step4_warm_gate_enabled = True
                        except Exception:
                            pass
                        try:
                            state.flush()
                            _ts("[STEP3] overlay state flushed; browser can paint now")
                        except Exception:
                            pass

                        def _do_step3_work(**__):
                            _ts("[STEP3] heavy work starts (modelization + prefetch)")
                            try:
                                ds = reader.GetOutput()
                                logic.run_modelization(ds)
                                _sync_both_scenes_from_reader()
                            except Exception as e:
                                print("[step3][error]", e)

                            _schedule_fit_active_view()

                            def _after_prefetch():
                                state.boundary_kind = "external"
                                state.step3_done = True
                                state.active_step = 3
                                try:
                                    _load_step4_with_spinner("external")
                                finally:
                                    state.step3_busy = False
                                    state.step3_msg = ""
                                    try:
                                        state.flush()
                                    except Exception:
                                        pass
                                    _ts("[STEP3] finished; switched to Step 4")

                            _prefetch_step4_cache(done=_after_prefetch)

                        # Use the portable defer
                        defer(lambda: _do_step3_work(), delay_s=0.08)  # 60–100 ms works well


                    # v3.VBtn("Confirm & Continue", color="success", variant="elevated", classes="mt-3", click=_confirm_step3)
                    v3.VBtn(
                        "Confirm & Continue",
                        color="success",
                        variant="elevated",
                        classes="mt-3",
                        click=lambda *_: _confirm_step3(),
                        loading=("step3_busy",),
                        disabled=("step3_busy",),
                    )

                    with v3.VOverlay(
                        v_model=("step3_busy", False),
                        persistent=True,
                        scrim=True,
                        contained=True,
                        content_style="display:flex; align-items:center; justify-content:center;",
                    ):
                        with v3.VSheet(
                            elevation=8,
                            classes="pa-4",
                            rounded=True,
                            style="min-width: 260px; display:flex; align-items:center; gap:12px;"
                        ):
                            v3.VProgressCircular(indeterminate=True, color="primary", size=22, width=3)
                            html.Div(v_text=("step3_msg", "Working…"), classes="text-body-2")

            # Step 4
            with v3.VExpansionPanel(disabled=("!step3_done",)):
                with v3.VExpansionPanelTitle(classes="step-title"):
                    html.Span("Step 4: Set Boundary Condition")

                    v3.VProgressCircular(
                        v_show=("show_step4_cache_spinner", True),
                        # unified busy: loader, overlay, warm uploads, plus client settle until view is interactive
                        indeterminate=("step4_busy || loading_step4 || (step4_warm_gate_enabled && step4_warm_busy) || (render_mode === 'client' && step4_settle_busy)", False),
                        model_value=("step4_cache_idle_value", 0),
                        color=("step4_cache_spinner_color", "grey-lighten-1"),
                        size=18,
                        width=3,
                        classes="ml-1",
                        style="min-width:22px;"
                    )

                    with html.Span(classes="done-badge"):
                        v3.VIcon("mdi-check", v_show=("step4_done",), color="success")
                with v3.VExpansionPanelText():

                    # --- Step 4 UI (replace the toggle + place spinner + Apply) ---
                    html.Div("Boundary surface to display", classes="text-subtitle-2 mb-2")

                    with html.Div(style="display: flex; align-items: center; gap: 8px;"):
                        v3.VSelect(
                            v_model=("boundary_kind", "external"),
                            items=("boundary_items", []),  # bind to state
                            item_title="title",  # explicit mapping for Vuetify 3
                            item_value="value",
                            density="compact",
                            hide_details=True,
                            style="max-width: 220px;",
                            disabled=("loading_step4",),
                        )

                        v3.VBtn(
                            "APPLY",
                            color="primary",
                            density="comfortable",
                            click=ctrl.apply_boundary_choice,
                            # disabled when busy; matches title spinner exactly
                            disabled=("step4_busy || loading_step4 || (step4_warm_gate_enabled && step4_warm_busy) || (render_mode === 'client' && step4_settle_busy)",),
                        )

                    v3.VTextField(v_model=("t_min", state.t_min), label="min_temperature (°C)",
                                  type="text", inputmode="decimal", density="comfortable", hide_details=True,
                                  disabled=("loading_step4",))
                    v3.VTextField(v_model=("t_max", state.t_max), label="max_temperature (°C)",
                                  type="text", inputmode="decimal", density="comfortable", hide_details=True,
                                  disabled=("loading_step4",))

                    # Step 4 overlay (aligned with spinner + Apply)
                    with v3.VOverlay(
                        v_if=("step4_busy || loading_step4 || (step4_warm_gate_enabled && step4_warm_busy) || (render_mode === 'client' && step4_settle_busy)",),
                        model_value=True,
                        persistent=True,
                        scrim=True,
                        contained=True,
                        content_style="display:flex; align-items:center; justify-content:center;",
                    ):
                        with v3.VSheet(
                            elevation=8,
                            classes="pa-4",
                            rounded=True,
                            style="min-width: 260px; display:flex; align-items:center; gap:12px;"
                        ):
                            v3.VProgressCircular(indeterminate=True, color="primary", size=22, width=3)
                            html.Div(v_text=("loading_msg", "Preparing view…"), classes="text-body-2")

                    def _confirm_step4(*_):
                        try:
                            tmin = float(state.t_min); tmax = float(state.t_max)
                        except Exception:
                            tmin, tmax = state.t_min, state.t_max
                        try:
                            tmin, tmax = logic.normalize_boundary_conditions(tmin, tmax)
                        except Exception:
                            pass
                        state.t_min, state.t_max = tmin, tmax
                        # Apply temperature and save here (moved from Step 5)
                        apply_temperature_and_save()
                        state.step4_done = True; state.active_step = 4
                    v3.VBtn("Confirm & Continue", color="success", variant="elevated", classes="mt-3", click=_confirm_step4)

            # Step 5
            with v3.VExpansionPanel(disabled=("!step4_done",)):
                with v3.VExpansionPanelTitle(classes="step-title"):
                    html.Span("Step 5: Simulation")
                    with html.Span(classes="done-badge"):
                        v3.VIcon("mdi-check", v_show=("step5_done",), color="success")
                with v3.VExpansionPanelText():
                    def _confirm_step5(*_):
                        # No need to apply again; Step 4 already applied and saved
                        state.step5_done = True
                        try: state.active_step = None
                        except Exception: state.active_step = -1
                    v3.VBtn("Confirm & Continue", color="success", variant="elevated", classes="mt-2", click=_confirm_step5)

    with v3.VMain(style="height: 100vh;"):
        with html.Div(style="position: relative; height: 100%;"):
            # Client view (vtk.js)
            with html.Div(v_if=("render_mode === 'client'",), style="height: 100%;"):
                with vtkw.VtkLocalView(scene_client.ren_win, on_ready=(ctrl.view_first_ready,), style="height: 100%;") as local_view:


                    def _vu_local():
                        local_view.update()
                    _local_view_update = _vu_local
                    ctrl.local_view_update = local_view.update
                    try: ctrl.local_view_reset_camera = local_view.reset_camera
                    except Exception: pass

                    # Client watcher — when step4_settle_busy flips ON, wait 2 RAFs then notify server
                    html.Script("""
                    (function() {
                      if (window.__ds_settle_installed) return;
                      window.__ds_settle_installed = true;
                      function twoRAFsThen(fn){ requestAnimationFrame(() => requestAnimationFrame(fn)); }
                      try {
                        const st = window.trame?.state;
                        if (st && typeof st.watch === "function") {
                          st.watch("step4_settle_busy", (v) => { if (v) twoRAFsThen(() => { $server?.ctrl?.mark_client_ready?.(); }); });
                        } else {
                          let last = null;
                          setInterval(() => {
                            const v = window.trame?.state?.get?.("step4_settle_busy");
                            if (v !== last) { last = v; if (v) twoRAFsThen(() => { $server?.ctrl?.mark_client_ready?.(); }); }
                          }, 120);
                        }
                      } catch (e) { console.warn("[SETTLE] watcher install error", e); }
                    })();
                    """)

            # Server view removed from UI (CPU render mode disabled)
            # ...existing code...


            # Hidden warm view (always mounted, 1×1px, no clicks)
            def _on_warm_ready(**_):
                _ts("[WARMUP][READY] hidden warm view mounted in browser")

                # --- Count warm mounts (you observed interactivity on the 2nd one)
                try:
                    state.step4_warm_ready_hits = int(state.step4_warm_ready_hits or 0) + 1
                except Exception:
                    state.step4_warm_ready_hits = 1
                _ts(f"[STEP4][GATE] warm_ready_hits={state.step4_warm_ready_hits}")

                # --- If we're in the active Step 4 generation (client mode), use the 2nd hit as "warm ready"
                try:
                    tok_active = int(state.step4_active_token or 0)
                    tok_current = int(state.step4_load_token or 0)
                except Exception:
                    tok_active = tok_current = 0

                if (
                        str(state.render_mode) == "client"
                        and int(state.active_step or -1) == 3
                        and tok_active == tok_current
                        and state.step4_warm_ready_hits >= 2
                ):
                    # Mark warm-ready for the *current* boundary and attempt to clear spinner via the gate
                    state.step4_warm_ready_for_current = True
                    try:
                        state.flush()
                    except Exception:
                        pass
                    _attempt_clear_step4_busy("warm_ready_hits>=2")

                # --- Run any deferred warm uploads (unchanged)
                try:
                    if _DEFERRED_WARM_BATCHES:
                        _ts("[WARMUP][RUN_LATER] running deferred warms...")
                        pending = list(_DEFERRED_WARM_BATCHES)
                        _DEFERRED_WARM_BATCHES.clear()
                        for label, ds in pending:
                            _client_warm_upload(ds, label)
                        _ts("[WARMUP][RUN_LATER] completed")
                except Exception as e:
                    _ts(f"[WARMUP][RUN_LATER][ERROR] {e}")


            with html.Div(
                    style="position:absolute; width:1px; height:1px; overflow:hidden; opacity:0; pointer-events:none; top:0; left:0; z-index:-1;"):
                with vtkw.VtkLocalView(
                        _warm_scene.ren_win,
                        on_ready=(_on_warm_ready,),  # <-- fires when vtk.js canvas is ready
                        style="width:1px; height:1px;"
                ) as warm_view:
                    def _warm_update():
                        try:
                            _warm_scene.ren_win.Render()  # be safe
                        except Exception:
                            pass
                        warm_view.update()


                    ctrl.warm_view_update = _warm_update  # <-- what _client_warm_upload() calls

            # HTML Legend
            with html.Div(v_if=("show_legend", state.show_legend),
                          style="position: absolute; right: 16px; bottom: 16px; z-index: 20; display: flex; align-items: stretch; gap: 8px;"):
                with html.Div(style="display: flex; flex-direction: column; justify-content: space-between; text-align: right; font-size: 12px; line-height: 1; color: white;"):
                    html.Div(v_text=("legend_label4", "")); html.Div(v_text=("legend_label3", ""))
                    html.Div(v_text=("legend_label2", "")); html.Div(v_text=("legend_label1", ""))
                    html.Div(v_text=("legend_label0", ""))
                html.Div(style=("legend_style_ramp", ""))
                with html.Div(style="writing-mode: vertical-rl; transform: rotate(180deg); color: white; font-size: 14px; font-weight: 500; align-self: center;"):
                    html.Span(v_text=("legend_title", "SurfaceTemperature"))

            # Material Legend
            with html.Div(v_if=("show_material_legend", state.show_material_legend),
                          style="position: absolute; right: 16px; bottom: 16px; z-index: 21; display: flex; flex-direction: column; gap: 6px; background: rgba(0,0,0,0.35); padding: 8px; border-radius: 6px;"):
                html.Div(v_text=("material_legend_title", "Material"),
                         style="color: white; font-size: 14px; font-weight: 500; margin-bottom: 4px;")
                with html.Div(v_for="(item, i) in material_legend_items",
                              style="display: flex; align-items: center; justify-content: space-between; gap: 8px;"):
                    html.Div(v_text="item.name", style="color: white; font-size: 12px; white-space: nowrap;")
                    html.Div(style=("item.style",))

            # Reset icon
            with html.Div(style="position: absolute; right: 16px; bottom: 260px; z-index: 1002; pointer-events: auto;"):
                v3.VIcon("mdi-image-filter-center-focus-strong", click=ctrl.reset_camera,
                         color="white", style="cursor: pointer; opacity: 0.9; font-size: 28px;",
                         disabled=("loading_step4",))




# ------------------- Reactivity -------------------
@state.change("base_choice")
def _on_base_choice(base_choice, **_):
    state.show_legend = False; state.show_material_legend = False
    state.step1_done = False; state.step2_done = False; state.step3_done = False; state.step4_done = False; state.step5_done = False
    state.active_step = 0
    state.boundary_kind = "external"
    state.step1_materials_available = False
    state.step1_material_legend_items = []
    # reset warm gating when the base changes
    try:
        state.step4_warm_gate_enabled = True
    except Exception:
        pass
    try:
        step1_path = logic.get_step1_path(base_choice)
        load_base(step1_path)
    except Exception:
        load_base(base_choice)

@state.change("render_mode")
def _on_render_mode(render_mode, **_):
    _schedule_fit_active_view()
    # If we switch away from client mode, ensure any pending client-settle flag is cleared
    try:
        if str(render_mode) != "client" and state.step4_settle_busy:
            state.step4_settle_busy = False
            try:
                state.flush()
            except Exception:
                pass
    except Exception:
        pass
@state.change("active_step")
def _on_active_step_changed(active_step, **_):
    try:
        idx = int(active_step) if active_step is not None else -1
    except Exception:
        idx = -1

    if idx == 0:
        try:
            step1_path = logic.get_step1_path(state.base_choice)
        except Exception:
            step1_path = state.base_choice
        load_base(step1_path)

    elif idx == 1:
        try:
            step2_path = logic.get_step2_path(state.base_choice)
        except Exception:
            try:
                step2_path = logic.get_step1_path(state.base_choice)
            except Exception:
                step2_path = state.base_choice
        load_base(step2_path)
        _rebuild_tc_entries_from_ds()

    elif idx == 2:
        try:
            step3_path = logic.get_step3_path(state.base_choice)
        except Exception:
            step3_path = logic.get_step2_path(state.base_choice)
        load_base(step3_path)
        # (Optional) mark we're no longer showing Step 4
        # state.step4_current = ""

    elif idx == 3:
        # Ensure boundary_kind has a value
        if not getattr(state, "boundary_kind", None):
            state.boundary_kind = "external"

        # If we aren't already loading, trigger (re)load of Step 4 dataset.
        # We always call the loader here so re-opening Step 4 switches
        # back from the Step 3 dataset. Cache makes this fast.
        if not state.step4_busy and not state.loading_step4:
            _ts("[UI] Opening Step 4 -> (re)load current boundary dataset")
            _load_step4_with_spinner(state.boundary_kind or "external")
        else:
            _ts("[UI] Step 4 open requested but loader is busy; skipping duplicate call")



@state.change("t_min")
def _on_t_min_changed(t_min, **_):
    try:
        if state.step4_done or state.step5_done:
            state.step4_done = False; state.step5_done = False; state.show_legend = False
            if state.active_step is not None and int(state.active_step) >= 4:
                state.active_step = 3
    except Exception:
        pass

@state.change("t_max")
def _on_t_max_changed(t_max, **_):
    try:
        if state.step4_done or state.step5_done:
            state.step4_done = False; state.step5_done = False; state.show_legend = False
            if state.active_step is not None and int(state.active_step) >= 4:
                state.active_step = 3
    except Exception:
        pass


@state.change("boundary_kind")
def _on_boundary_kind_changed(boundary_kind, **_):
    # Do nothing here; we load when user clicks APPLY
    pass

def _initial_paint(**_):
    try:
        has_input = bool(scene_client.mapper.GetInput()) or bool(scene_client.mapper.GetInputAlgorithm())
    except Exception:
        has_input = False

    if state.render_mode == "client":
        if has_input:
            _local_view_update()
    else:
        try:
            scene_server.ren_win.Render()
        except Exception:
            pass
        _remote_view_update()

# Option A (recommended): comment this out entirely.
# ctrl.on_server_ready.add(_initial_paint)


@state.change("tc_edit_map")
def _watch_tc_edit_map(tc_edit_map, **_):
    print("[tc][watch] tc_edit_map ->", tc_edit_map)

@state.change("step4_busy")
def _watch_step4_busy(step4_busy=None, **_):
    _ts(f"[STEP4][SPINNER] busy={step4_busy}")

@state.change("step3_busy")
def _watch_step3_busy(step3_busy=None, **_):
    _ts(f"[STEP3][BUSY] {step3_busy}")


def _attempt_clear_step4_busy(reason: str = ""):
    """Clear Step-4 busy only when the *current* generation is ready. After first success in client mode, skip warm gating."""
    # Enforce “generation” safety
    try:
        tok_active = int(state.step4_active_token or 0)
        tok_current = int(state.step4_load_token or 0)
    except Exception:
        tok_active = tok_current = 0
    if tok_active != tok_current:
        _ts(f"[STEP4][GATE] skip clear (token changed {tok_active} -> {tok_current}) {reason}")
        return

    # Server mode: no warm gating needed — clear immediately
    if str(state.render_mode) != "client":
        state.step4_busy = False
        state.loading_step4 = False
        state.step4_settle_busy = False
        state.loading_msg = ""
        try: state.flush()
        except Exception: pass
        _ts(f"[STEP4][GATE] cleared (server) via {reason}")
        return

    # Client mode: optionally require warm depending on the gating flag
    require_warm = bool(getattr(state, "step4_warm_gate_enabled", True))

    if not bool(state.step4_client_ready):
        _ts(f"[STEP4][GATE] waiting  client_ready={state.step4_client_ready}  warm_ready={state.step4_warm_ready_for_current}  {reason}")
        return

    if require_warm and not bool(state.step4_warm_ready_for_current):
        _ts(f"[STEP4][GATE] waiting  client_ready={state.step4_client_ready}  warm_ready={state.step4_warm_ready_for_current}  {reason}")
        return

    # Tiny debounce so the frame that flipped the flags can present
    def _do_clear(**_):
        state.step4_busy = False
        state.loading_step4 = False
        state.step4_settle_busy = False
        state.loading_msg = ""
        # After the first successful clear in client mode, turn off warm gating for subsequent applies
        try:
            state.step4_warm_gate_enabled = False
        except Exception:
            pass
        try: state.flush()
        except Exception: pass
        _ts(f"[STEP4][GATE] busy cleared after gate ({reason})  (require_warm={require_warm})")

    try:
        server.call_later(0.15, _do_clear)
    except Exception:
        defer(_do_clear, delay_s=0.15)


# Unified handler: clear Step 4 busy flags when the visible view reports first ready
def _view_first_ready(**_):
    # This is called by both LocalView and RemoteView.
    _ts("[STEP4][VIEW] on_ready / first render")
    # If a different generation has started, that gate will decide.
    try:
        token_snapshot = int(state.step4_load_token or 0)
    except Exception:
        token_snapshot = None

    # Server mode clears immediately via the gate
    if str(state.render_mode) != "client":
        _attempt_clear_step4_busy("visible_ready(server)")
        return

    # Client mode: only mark the flag; the gate clears when warm is also done
    state.step4_client_ready = True
    try: state.flush()
    except Exception: pass
    _attempt_clear_step4_busy("visible_ready(client)")

ctrl.view_first_ready = _view_first_ready

# Client two-RAF callback from browser to mark the first presented frame for this generation
# This is triggered by the html.Script watcher when step4_settle_busy flips true.
def _mark_client_ready(**_):
    if str(state.render_mode) == "client":
        state.step4_client_ready = True
        try:
            state.flush()
        except Exception:
            pass
        _attempt_clear_step4_busy("client_twoRAFs")

ctrl.mark_client_ready = _mark_client_ready


if __name__ == "__main__":
    try:
        port = int(os.environ.get("PORT", 8080))
    except Exception:
        port = 8080
    server.start(address="0.0.0.0", port=port)
