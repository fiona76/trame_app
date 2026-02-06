# -*- coding: utf-8 -*-
"""
Local (browser GPU) + Server (CPU) app using the one-view-at-a-time pattern.
UI-only module: delegates data/logic to logic_main.py

- Client (vtk.js) and Server (image stream) each get their own renderer + window.
- UI mounts exactly one view at a time with v_if (no v_show).
- No sharing live VTK renderers/windows across modes; only data is shared.

This avoids stale WebGL / OpenGL state when toggling modes.
"""

from __future__ import annotations

import os
from pathlib import Path

# Only force software GL for server mode
DEFAULT_RENDER_MODE = os.environ.get("DEFAULT_RENDER_MODE", "client")
if DEFAULT_RENDER_MODE == "server":
    os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
print(f"[app_ui] DEFAULT_RENDER_MODE={DEFAULT_RENDER_MODE}", flush=True)

# Keep native VTK scalar bar hidden (use HTML legend for both modes)
SHOW_NATIVE_SCALAR_BAR = False

# --- VTK / trame imports ---
from vtkmodules.vtkRenderingOpenGL2 import *  # noqa: F401
from vtkmodules.vtkInteractionStyle import *  # noqa: F401
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera

import vtk
from vtkmodules.vtkFiltersGeometry import vtkGeometryFilter
from vtkmodules.vtkIOXML import (
    vtkXMLUnstructuredGridReader,
    vtkXMLPolyDataWriter,              # kept for type hints
    vtkXMLGenericDataObjectReader,     # Read both .vtu and .vtp
)
from vtkmodules.vtkRenderingCore import (
    vtkRenderer,
    vtkRenderWindow,
    vtkActor,
    vtkDataSetMapper,
    vtkRenderWindowInteractor,
)
# --- robust scalar bar import (kept but we'll hide native bars and use an HTML legend for consistency)
try:
    from vtkmodules.vtkRenderingAnnotation import vtkScalarBarActor  # VTK >= 9
except Exception:
    try:
        from vtkmodules.vtkRenderingCore import vtkScalarBarActor
    except Exception:
        vtkScalarBarActor = None  # type: ignore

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

# ------------------------------
# DATA PATHS / DEMO FILES
# ------------------------------
ROOT = Path(__file__).parent.resolve()
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "output"
DATA_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)

# Centralize design selection and logic in external module
import logic_main as logic
BASE_OPTIONS, DEFAULT_DESIGN = logic.build_design_options(DATA_DIR)
print(f"[app_ui] BASE_OPTIONS={len(BASE_OPTIONS)} DEFAULT_DESIGN={DEFAULT_DESIGN}", flush=True)

# ------------------------------
# DATA / IO HELPERS
# ------------------------------
# reader = vtkXMLUnstructuredGridReader()
reader = vtkXMLGenericDataObjectReader()  # Read both .vtu and .vtp

# ------------------------------
# SCENE FACTORY (separate scenes for client/server)
# ------------------------------
class Scene:
    def __init__(self, name: str):
        self.name = name
        self.mapper = vtkDataSetMapper()
        self.actor = vtkActor()
        self.actor.SetMapper(self.mapper)

        # Attach a safe placeholder so early renders have valid input
        try:
            _ph = vtkPolyData()
            self.mapper.SetInputData(_ph)
        except Exception:
            pass

        self.renderer = vtkRenderer()
        self.renderer.AddActor(self.actor)
        self.renderer.SetBackground(0.1, 0.1, 0.12)

        # Keep native VTK scalar bar optional but hidden; we'll show a unified HTML legend instead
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

    # Attach LUT to this scene's scalar bar based on this scene's mapper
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


# --- Color/ScalarBar utilities (shared config) ---
# vtkLookupTable moved modules across VTK builds. Try CommonCore first; fallback to RenderingCore.
try:
    from vtkmodules.vtkCommonCore import vtkLookupTable  # common on VTK 9 wheels
except Exception:
    try:
        from vtkmodules.vtkRenderingCore import vtkLookupTable
    except Exception:
        vtkLookupTable = None


def style_scalar_bar(sb):
    try:
        if not sb:
            return
        # Size hints
        try:
            sb.SetMaximumWidthInPixels(80)
        except Exception:
            pass
        try:
            sb.SetMaximumHeightInPixels(220)
        except Exception:
            pass
        # Labels / title
        try:
            sb.SetNumberOfLabels(5)
        except Exception:
            pass
        try:
            sb.SetTitle("SurfaceTemperature")
            sb.SetTitleVisibility(True)
        except Exception:
            pass
        # Placement (normalized viewport)
        try:
            sb.SetPosition(0.88, 0.10)
            sb.SetPosition2(0.08, 0.35)
        except Exception:
            pass
        # Fonts
        try:
            tp = sb.GetTitleTextProperty(); lp = sb.GetLabelTextProperty()
            try:
                tp.SetFontFamilyToArial(); lp.SetFontFamilyToArial()
            except Exception:
                pass
            try:
                tp.SetFontSize(16); lp.SetFontSize(12)
            except Exception:
                pass
            for p in (tp, lp):
                try:
                    p.BoldOff(); p.ItalicOff(); p.ShadowOff()
                except Exception:
                    pass
            try:
                sb.SetTitleTextProperty(tp); sb.SetLabelTextProperty(lp)
            except Exception:
                pass
        except Exception:
            pass
    except Exception:
        # Fully guarded to avoid breaking the app on exotic builds
        pass


def apply_color_range(vmin: float, vmax: float):
    """Force both client & server to display the same scalar range on mappers.
    Bars are HTML-based now; we still set mapper ranges for rendering.
    """
    try:
        if _SHARED_LUT is not None and hasattr(_SHARED_LUT, "SetRange"):
            _SHARED_LUT.SetRange(vmin, vmax)
    except Exception:
        pass

    for s in (scene_client, scene_server):
        try:
            s.mapper.UseLookupTableScalarRangeOff()
        except Exception:
            pass
        try:
            s.mapper.SetScalarRange(vmin, vmax)
        except Exception:
            pass
        try:
            s.mapper.InterpolateScalarsBeforeMappingOn()
        except Exception:
            pass
        if s.scalar_bar:
            try:
                s.scalar_bar.VisibilityOff()  # Always keep native bar hidden
            except Exception:
                pass

    # Update HTML legend state
    update_html_legend(vmin, vmax)

    for s in (scene_client, scene_server):
        # Ensure mappers use explicit range, not the LUT's internal range
        try:
            s.mapper.UseLookupTableScalarRangeOff()
        except Exception:
            pass
        try:
            s.mapper.SetScalarRange(vmin, vmax)
        except Exception:
            pass
        try:
            s.mapper.InterpolateScalarsBeforeMappingOn()
        except Exception:
            pass
        # Keep native scalar bar hidden if it exists
        if s.scalar_bar:
            try:
                s.scalar_bar.VisibilityOff()
            except Exception:
                pass

# Create distinct client/server scenes
scene_client = Scene("client")
scene_server = Scene("server")

# Apply shared LUT to both scenes (from logic)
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

# Interactor for server (CPU) path only (optional/headless)
HEADLESS = os.environ.get("HEADLESS", "").strip() == "1" or not os.environ.get("DISPLAY", "")
print(f"[app_ui] HEADLESS={HEADLESS}", flush=True)
iren = vtkRenderWindowInteractor()
iren.SetRenderWindow(scene_server.ren_win)
iren.SetInteractorStyle(vtkInteractorStyleTrackballCamera())
if not HEADLESS:
    try:
        iren.Initialize()
    except Exception:
        scene_server.ren_win.SetOffScreenRendering(1)

# ------------------------------
# TRAME APP / UI
# ------------------------------
server = get_server(client_type="vue3")
try:
    server.enable_module(trame_vtk)       # type: ignore[name-defined]
    server.enable_module(trame_vuetify)   # type: ignore[name-defined]
except Exception:
    pass

state, ctrl = server.state, server.controller

state.base_options = BASE_OPTIONS
state.base_choice = DEFAULT_DESIGN
state.t_min = 20.0
state.t_max = 80.0
state.render_mode = DEFAULT_RENDER_MODE  # 'client' or 'server'
# Show HTML legend only after user applies temperature
state.show_legend = False
# Material legend state (for categorical cell materials)
state.show_material_legend = False
state.material_legend_title = "Material"  # fixed typo
state.material_legend_items = []  # list of { name, style }
# Step 2 materials editor state
state.materials_available = False
state.material_entries = []  # list of { old, new, count, style }
state.active_step = 0  # currently opened panel index (0-based)
state.step1_done = False
state.step2_done = False
state.step3_done = False
state.step4_done = False
state.step5_done = False

# Step 4 boundary selection state
state.boundary_kind = "external"  # or "internal"

# Update helpers bound at view creation (per scene)
_local_view_update = lambda: None
_remote_view_update = lambda: None

# Add a robust controller action for camera reset (avoids lambda/closure pitfalls)
def _do_reset_camera(*_):
    try:
        if state.render_mode == "client":
            # Prefer the local (vtk.js) view's native reset to keep client camera in sync
            fn = getattr(ctrl, "local_view_reset_camera", None)
            if callable(fn):
                fn()
            else:
                scene_client.renderer.ResetCamera()
                _local_view_update()
        else:
            # Prefer the remote view's native reset to handle server render + push
            fn = getattr(ctrl, "remote_view_reset_camera", None)
            if callable(fn):
                fn()
            else:
                scene_server.renderer.ResetCamera()
                try:
                    scene_server.ren_win.Render()
                except Exception:
                    pass
                _remote_view_update()
    except Exception:
        # Avoid breaking UI on rare errors
        pass

ctrl.reset_camera = _do_reset_camera

# ------------------------------
# VIEW FITTING HELPER (must be defined before load_base is called)
# ------------------------------

def _schedule_fit_active_view():
    """Fit the active view to current data with two staged resets after updates.
    Handles asynchronous client (vtk.js) updates and server renders.
    """
    if state.render_mode == "client":
        # Stage 1: push update, then reset shortly after (~100ms)
        _local_view_update()
        def _stage1(**_):
            try:
                fn = getattr(ctrl, "local_view_reset_camera", None)
                if callable(fn):
                    fn()
            except Exception:
                pass
            _local_view_update()
            # Stage 2: another reset later (~450ms)
            def _stage2(**__):
                try:
                    fn2 = getattr(ctrl, "local_view_reset_camera", None)
                    if callable(fn2):
                        fn2()
                except Exception:
                    pass
                _local_view_update()
                # Stage 3: final pass (~900ms) to catch first-load delays
                def _stage3(**___):
                    try:
                        fn3 = getattr(ctrl, "local_view_reset_camera", None)
                        if callable(fn3):
                            fn3()
                    except Exception:
                        pass
                    _local_view_update()
                try:
                    server.call_later(0.45, _stage3)
                except Exception:
                    _stage3()
            try:
                server.call_later(0.35, _stage2)
            except Exception:
                _stage2()
        try:
            server.call_later(0.10, _stage1)
        except Exception:
            _stage1()
    else:
        # Server: render, then reset, render again; repeat with a second pass and final pass
        try:
            scene_server.ren_win.Render()
        except Exception:
            pass
        _remote_view_update()
        def _stage1(**_):
            try:
                fn = getattr(ctrl, "remote_view_reset_camera", None)
                if callable(fn):
                    fn()
                else:
                    scene_server.renderer.ResetCamera()
            except Exception:
                pass
            try:
                scene_server.ren_win.Render()
            except Exception:
                pass
            _remote_view_update()
            def _stage2(**__):
                try:
                    fn2 = getattr(ctrl, "remote_view_reset_camera", None)
                    if callable(fn2):
                        fn2()
                    else:
                        scene_server.renderer.ResetCamera()
                except Exception:
                    pass
                try:
                    scene_server.ren_win.Render()
                except Exception:
                    pass
                _remote_view_update()
                def _stage3(**___):
                    try:
                        fn3 = getattr(ctrl, "remote_view_reset_camera", None)
                        if callable(fn3):
                            fn3()
                        else:
                            scene_server.renderer.ResetCamera()
                    except Exception:
                        pass
                    try:
                        scene_server.ren_win.Render()
                    except Exception:
                        pass
                    _remote_view_update()
                try:
                    server.call_later(0.45, _stage3)
                except Exception:
                    _stage3()
            try:
                server.call_later(0.35, _stage2)
            except Exception:
                _stage2()
        try:
            server.call_later(0.10, _stage1)
        except Exception:
            _stage1()

# ------------------------------
# PIPELINE / DATA BINDING
# ------------------------------

def _bind_dataset_to_scene(ds: vtkUnstructuredGrid | vtkPolyData, scene: Scene):
    """Bind dataset to mapper/actor for a given scene with scalar coloring from point or cell data."""
    mapper = scene.mapper
    actor = scene.actor

    # Pick an appropriate geometry input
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
            verts.InsertNextCell(1)
            verts.InsertCellPoint(i)
        poly.SetVerts(verts)
        mapper.SetInputData(poly)
        actor.GetProperty().SetPointSize(3)
    else:
        mapper.SetInputData(ds)

    # Decide scalar coloring preference: numerical fields first, then direct material colors
    pd = ds.GetPointData() if ds else None
    cd = ds.GetCellData() if ds else None

    desired_name = None
    desired_loc = None  # "point" or "cell"
    active = None
    scalar_loc = None

    try:
        # Highest priority: thermal_conductivity (cell)
        if cd and cd.GetArray("thermal_conductivity"):
            desired_name = "thermal_conductivity"
            desired_loc = "cell"
            active = cd.GetArray("thermal_conductivity")
            scalar_loc = "cell"
        # Next: SurfaceTemperature (point)
        elif pd and pd.GetArray("SurfaceTemperature"):
            desired_name = "SurfaceTemperature"
            desired_loc = "point"
            active = pd.GetArray("SurfaceTemperature")
            scalar_loc = "point"
    except Exception:
        desired_name = None
        desired_loc = None
        active = None
        scalar_loc = None

    # If no preferred numerical field, allow direct material color if present
    mat_arr = None
    if desired_name is None:
        try:
            mat_arr = cd.GetArray("MaterialColor") if cd else None
        except Exception:
            mat_arr = None
        if mat_arr is not None:
            mapper.ScalarVisibilityOn()
            try:
                mapper.SetScalarModeToUseCellFieldData()
            except Exception:
                try:
                    mapper.SetScalarModeToUseCellData()
                except Exception:
                    pass
            try:
                mapper.SelectColorArray("MaterialColor")
            except Exception:
                pass
            try:
                mapper.SetColorModeToDirectScalars()
            except Exception:
                try:
                    mapper.SetColorModeToMapScalars()
                except Exception:
                    pass
        else:
            # Fallback to any active scalars
            if pd and pd.GetScalars():
                active = pd.GetScalars()
                scalar_loc = "point"
            elif cd and cd.GetScalars():
                active = cd.GetScalars()
                scalar_loc = "cell"

    # Apply numerical scalar coloring when active is set (either preferred or fallback)
    if active is not None and desired_name is not None or (active is not None and mat_arr is None):
        mapper.ScalarVisibilityOn()
        # Choose scalar mode with preference for FieldData so SelectColorArray works reliably
        loc = (desired_loc or scalar_loc)
        if loc == "cell":
            used_field_mode = False
            try:
                # Prefer field data + explicit selection of array by name
                mapper.SetScalarModeToUseCellFieldData()
                used_field_mode = True
            except Exception:
                used_field_mode = False
            if used_field_mode:
                try:
                    mapper.SelectColorArray(desired_name or (active.GetName() if active else None))
                except Exception:
                    pass
            else:
                # Fallback: use active cell scalars and set them explicitly
                try:
                    if desired_name:
                        cd = ds.GetCellData()
                        if cd:
                            cd.SetActiveScalars(desired_name)
                except Exception:
                    pass
                try:
                    mapper.SetScalarModeToUseCellData()
                except Exception:
                    pass
        else:
            used_field_mode = False
            try:
                mapper.SetScalarModeToUsePointFieldData()
                used_field_mode = True
            except Exception:
                used_field_mode = False
            if used_field_mode:
                try:
                    mapper.SelectColorArray(desired_name or (active.GetName() if active else None))
                except Exception:
                    pass
            else:
                try:
                    if desired_name:
                        pd = ds.GetPointData()
                        if pd:
                            pd.SetActiveScalars(desired_name)
                except Exception:
                    pass
                try:
                    mapper.SetScalarModeToUsePointData()
                except Exception:
                    pass
        # Select array name if we didn't already (harmless if already set)
        try:
            if desired_name:
                mapper.SelectColorArray(desired_name)
            elif active.GetName():
                mapper.SelectColorArray(active.GetName())
        except Exception:
            pass
        # Direct vs mapped scalars
        is_direct = False
        try:
            is_direct = (
                active.GetDataType() == vtk.VTK_UNSIGNED_CHAR
                and active.GetNumberOfComponents() in (3, 4)
            )
        except Exception:
            pass

        if is_direct:
            try:
                mapper.SetColorModeToDirectScalars()
            except Exception:
                pass
        else:
            mapper.SetColorModeToMapScalars()
            try:
                rng = active.GetRange()
            except Exception:
                rng = None
            if rng and (rng[1] - rng[0]) > 0:
                mapper.SetScalarRange(rng)
            try:
                mapper.SetLookupTable(_SHARED_LUT)
                mapper.UseLookupTableScalarRangeOn()
            except Exception:
                pass
    elif mat_arr is None:
        # No scalars at all: draw as white surface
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
            scene.scalar_bar.VisibilityOff()  # keep native bar hidden by policy
        except Exception:
            pass

    scene.sync_scalar_bar()
    scene.renderer.ResetCamera()
    try:
        scene.renderer.ResetCameraClippingRange()
    except Exception:
        pass


def _rebuild_material_entries_from_ds():
    """Populate state.material_entries based on current dataset materials; returns availability bool."""
    try:
        ds = reader.GetOutput()
        ordered, counts = logic.extract_material_labels_and_counts(ds)
        if not ordered:
            state.material_entries = []
            state.materials_available = False
            return False
        # Ensure colors are assigned and grab styles
        applied, items = logic.detect_and_assign_material_colors(ds)
        style_map = {it["name"]: it["style"] for it in items} if applied else {}
        entries = []
        for lab in ordered:
            entries.append({
                "old": lab,
                "new": lab,
                "count": counts.get(lab, 0),
                "style": style_map.get(lab, "background: #888; width: 40px; height: 14px; border-radius: 2px;"),
            })
        state.material_entries = entries
        state.materials_available = True
        # Also update the material legend title consistently
        state.material_legend_title = "Material"
        return True
    except Exception:
        state.material_entries = []
        state.materials_available = False
        return False


def _sync_both_scenes_from_reader():
    ds = reader.GetOutput()

    # Prefer material categories if present and no numerical field
    applied_mat, items = logic.detect_and_assign_material_colors(ds)

    # Determine if our desired numerical scalars exist
    have_st = False
    have_tc = False
    rng_st = None
    rng_tc = None
    try:
        pd = ds.GetPointData(); cd = ds.GetCellData()
        scal_st = pd.GetArray("SurfaceTemperature") if pd else None
        scal_tc = cd.GetArray("thermal_conductivity") if cd else None
        if scal_st:
            have_st = True
            rng_st = scal_st.GetRange()
        if scal_tc:
            have_tc = True
            rng_tc = scal_tc.GetRange()
    except Exception:
        pass

    _bind_dataset_to_scene(ds, scene_client)
    _bind_dataset_to_scene(ds, scene_server)

    # Choose legend: prefer SurfaceTemperature, then thermal_conductivity
    if have_st:
        # Lock to UI values if present
        try:
            tmin = float(state.t_min); tmax = float(state.t_max)
            if tmax < tmin:
                tmin, tmax = tmax, tmin
            apply_color_range(tmin, tmax)
        except Exception:
            if rng_st and (rng_st[1] - rng_st[0]) > 0:
                apply_color_range(rng_st[0], rng_st[1])
        state.legend_title = "SurfaceTemperature"
        state.show_legend = True
        state.show_material_legend = False
        state.materials_available = False
        state.material_entries = []
    elif have_tc:
        # Use data range for TC
        if rng_tc and (rng_tc[1] - rng_tc[0]) > 0:
            apply_color_range(rng_tc[0], rng_tc[1])
        state.legend_title = "thermal_conductivity"
        state.show_legend = True
        state.show_material_legend = False
        # Keep materials editor available if desired; here we hide to reduce confusion
        state.materials_available = False
        state.material_entries = []
    else:
        # No numerical scalars: show material legend if available
        if applied_mat:
            state.material_legend_items = items
            state.show_material_legend = True
            state.show_legend = False
            state.materials_available = False
            _rebuild_material_entries_from_ds()
        else:
            for s in (scene_client, scene_server):
                if s.scalar_bar:
                    try:
                        s.scalar_bar.VisibilityOff()
                    except Exception:
                        pass
            state.show_legend = False
            state.show_material_legend = False
            state.materials_available = False
            state.material_entries = []


# ------------------------------
# DATA LOAD / TRANSFORM
# ------------------------------

def load_base(path: str):
    print(f"[app_ui] load_base(): path={path}", flush=True)
    try:
        reader.SetFileName(path)
        print("[app_ui] reader.Update() starting", flush=True)
        reader.Update()
        print("[app_ui] reader.Update() done", flush=True)
        print("[app_ui] _sync_both_scenes_from_reader() starting", flush=True)
        _sync_both_scenes_from_reader()
        print("[app_ui] _sync_both_scenes_from_reader() done", flush=True)
        # Robust fit of active view after data is pushed
        print("[app_ui] _schedule_fit_active_view()", flush=True)
        _schedule_fit_active_view()
        print("[app_ui] load_base(): complete", flush=True)
    except Exception as e:
        import traceback, sys
        print("[app_ui] Exception in load_base:", e, file=sys.stderr)
        traceback.print_exc()
        raise


# Initialize with Step 1 dataset for default design
try:
    _init_path = logic.get_step1_path(DEFAULT_DESIGN)
except Exception:
    # Best effort: if resolution fails, fall back to any selection value directly
    _init_path = DEFAULT_DESIGN
print(f"[app_ui] init dataset: {_init_path}", flush=True)
load_base(_init_path)
print("[app_ui] load_base completed", flush=True)


# ------------------------------
# HTML Legend (consistent across client/server)
# ------------------------------
state.legend_style_ramp = ""  # full CSS style string for the gradient bar
state.legend_label0 = ""
state.legend_label1 = ""
state.legend_label2 = ""
state.legend_label3 = ""
state.legend_label4 = ""
state.legend_title = "SurfaceTemperature"


def update_html_legend(vmin: float, vmax: float):
    # Build gradient CSS from LUT via logic
    try:
        grad = logic.css_gradient_from_colormap(_SHARED_LUT, n=32)
    except Exception:
        grad = "linear-gradient(to top, #000 0%, #fff 100%)"
    # Compose full style string bound as a single :style
    state.legend_style_ramp = (
        f"background: {grad}; width: 14px; height: 220px; "
        "border-radius: 2px; border: 1px solid rgba(255,255,255,0.6);"
    )
    # 5 ticks inclusive (bottom to top)
    vals = [vmin + i * (vmax - vmin) / 4.0 for i in range(5)]
    # Assign as strings to avoid locale/precision surprises in template
    state.legend_label0 = f"{vals[0]:.3g}"
    state.legend_label1 = f"{vals[1]:.3g}"
    state.legend_label2 = f"{vals[2]:.3g}"
    state.legend_label3 = f"{vals[3]:.3g}"
    state.legend_label4 = f"{vals[4]:.3g}"


# ------------------------------
# UI LAYOUT
# ------------------------------
print("[app_ui] building UI layout...", flush=True)
try:
    with VAppLayout(server) as root:
        html.Style(
            """
            .v-application .v-app-bar { display: none !important; height: 0 !important; }
            .v-application .v-main    { padding-top: 0 !important; }
            /* Completed step visuals */
            .step-title { display: flex; align-items: center; gap: 8px; }
            /* Light green bordered box that is always present */
            .done-badge { display: inline-flex; align-items: center; justify-content: center; width: 18px; height: 18px; border: 1px solid #a5d6a7; border-radius: 3px; }
            /* Green check icon when step is done */
            .done-badge .v-icon { color: #4caf50 !important; font-size: 14px; line-height: 1; }
            """
        )

        with v3.VNavigationDrawer(location="right", width=380, permanent=True):
            with v3.VSheet(elevation=0, classes="pa-4"):
                html.Div("DeepSim Demo.", classes="text-h6 font-weight-medium mb-1")
                html.Div(
                    "The purpose of the demo is to illustrate the simulation work flow.",
                    classes="text-body-2 text-medium-emphasis",
                )

            v3.VDivider(classes="my-2")

            with v3.VSheet(elevation=0, classes="px-4 pb-2"):
                html.Div("Render mode", classes="text-subtitle-2 mb-2")
                with v3.VBtnToggle(
                    v_model=("render_mode", state.render_mode),
                    mandatory=True,
                    density="compact",
                    rounded=True,
                    variant="outlined",
                    classes="mb-2",
                ):
                    v3.VBtn("Client (WebGL2)", value="client", size="small")
                    v3.VBtn("Server (CPU)", value="server", size="small")

            # Ordered steps with gating
            with v3.VExpansionPanels(v_model=("active_step", state.active_step)):
                # Step 1: Select Design
                with v3.VExpansionPanel():
                    with v3.VExpansionPanelTitle(classes="step-title"):
                        html.Span("Step 1: Select Design")
                        # Always show the box; only show the check when done
                        with html.Span(classes="done-badge"):
                            v3.VIcon("mdi-check", v_show=("step1_done",), color="success")
                    with v3.VExpansionPanelText():
                        v3.VSelect(
                            v_model=("base_choice", state.base_choice),
                            items=("base_options", state.base_options),
                            label="Design folder",
                            density="compact",
                            hide_details=True,
                            clearable=False,
                        )
                        def _confirm_step1(*_):
                            # Move to step 2 and display its dataset variant from the same folder
                            state.step1_done = True
                            state.active_step = 1  # open next
                            try:
                                step2_path = logic.get_step2_path(state.base_choice)
                                load_base(step2_path)
                            except Exception:
                                pass
                        v3.VBtn("Confirm & Continue", color="success", variant="elevated", classes="mt-3", click=_confirm_step1)

                # Step 2: Update Design Parameters (Materials)
                with v3.VExpansionPanel(disabled=("!step1_done",)):
                    with v3.VExpansionPanelTitle(classes="step-title"):
                        html.Span("Step 2: Update Design Parameters")
                        with html.Span(classes="done-badge"):
                            v3.VIcon("mdi-check", v_show=("step2_done",), color="success")
                    with v3.VExpansionPanelText():
                        with html.Div(v_if=("materials_available", state.materials_available)):
                            html.Div("Material labels detected in the dataset.", classes="text-body-2 text-medium-emphasis mb-2")
                            with html.Div(v_for="(item, i) in material_entries", style="display: grid; grid-template-columns: auto 1fr auto; align-items: center; gap: 8px; margin-bottom: 8px;"):
                                # Color swatch and current value
                                with html.Div(style="display: flex; align-items: center; gap: 8px;"):
                                    # Removed color swatch and label to reduce clutter
                                    # html.Div(style=("item.style",))
                                    # html.Div("Current value:", classes="text-caption text-medium-emphasis")
                                    html.Div(v_text="item.old", classes="text-caption", style="font-weight: 600;")
                            # Editable field
                            v3.VTextField(
                                v_model=("item.new",),
                                density="compact",
                                hide_details=True,
                                variant="outlined",
                                label="New label",
                            )
                            # Update button
                            def _on_update_material(index=None, **kwargs):
                                try:
                                    i = int(index) if index is not None else None
                                except Exception:
                                    i = None
                                if i is None:
                                    return
                                # Fetch latest entry and apply update
                                try:
                                    entry = state.material_entries[i]
                                except Exception:
                                    return
                                old = str(entry.get("old", ""))
                                new = str(entry.get("new", "")).strip()
                                if not new or new == old:
                                    return
                                ds = reader.GetOutput()
                                changed = False
                                try:
                                    changed = logic.update_material_label(ds, old, new)
                                except Exception:
                                    changed = False
                                if changed:
                                    # Refresh entries, legend, and scenes
                                    _rebuild_material_entries_from_ds()
                                    _sync_both_scenes_from_reader()
                                    # Paint active view
                                    if state.render_mode == "client":
                                        _local_view_update()
                                    else:
                                        try:
                                            scene_server.ren_win.Render()
                                        except Exception:
                                            pass
                                        _remote_view_update()
                            v3.VBtn("Update", color="primary", density="comfortable", variant="tonal", click=(_on_update_material, "[i]"))
                        with html.Div(v_if=("!materials_available",)):
                            html.Div("(Optional) No material labels detected. Nothing to edit here.", classes="text-body-2 text-medium-emphasis")

                        def _confirm_step2(*_):
                            # Re-read current ds and ensure material view reflects latest
                            _rebuild_material_entries_from_ds()
                            # Eagerly load Step 3 dataset so the view is ready before opening
                            try:
                                step3_path = logic.get_step3_path(state.base_choice)
                            except Exception:
                                try:
                                    step3_path = logic.get_step2_path(state.base_choice)
                                except Exception:
                                    step3_path = state.base_choice
                            load_base(step3_path)
                            state.step2_done = True
                            state.active_step = 2
                            # Immediately snap camera once, then schedule robust staged fit
                            try:
                                ctrl.reset_camera()
                            except Exception:
                                pass
                            def _post_open(**__):
                                _schedule_fit_active_view()
                            try:
                                server.call_later(0.40, _post_open)
                            except Exception:
                                _post_open()
                        v3.VBtn("Confirm & Continue", color="success", variant="elevated", classes="mt-3", click=_confirm_step2)

                # Step 3: Modelization
                with v3.VExpansionPanel(disabled=("!step2_done",)):
                    with v3.VExpansionPanelTitle(classes="step-title"):
                        html.Span("Step 3: Modelization")
                        with html.Span(classes="done-badge"):
                            v3.VIcon("mdi-check", v_show=("step3_done",), color="success")
                    with v3.VExpansionPanelText():
                        # Placeholder - intentionally minimal; dataset is auto-loaded on open
                        html.Div("Modelized geometry is displayed when this step opens.", classes="text-body-2 text-medium-emphasis")
                        def _confirm_step3(*_):
                            # Keep hook for future processing and mark as done
                            try:
                                ds = reader.GetOutput()
                                logic.run_modelization(ds)
                                _sync_both_scenes_from_reader()
                            except Exception:
                                pass
                            # Fit view robustly to new geometry
                            _schedule_fit_active_view()
                            state.step3_done = True
                            state.active_step = 3
                        v3.VBtn("Confirm & Continue", color="success", variant="elevated", classes="mt-3", click=_confirm_step3)

                # Step 4: Set Boundary Condition
                with v3.VExpansionPanel(disabled=("!step3_done",)):
                    with v3.VExpansionPanelTitle(classes="step-title"):
                        html.Span("Step 4: Set Boundary Condition")
                        with html.Span(classes="done-badge"):
                            v3.VIcon("mdi-check", v_show=("step4_done",), color="success")
                    with v3.VExpansionPanelText():
                        html.Div("Boundary surface to display", classes="text-subtitle-2 mb-2")
                        with v3.VBtnToggle(
                            v_model=("boundary_kind", state.boundary_kind),
                            mandatory=True,
                            density="compact",
                            rounded=True,
                            variant="outlined",
                            classes="mb-3",
                        ):
                            v3.VBtn("External", value="external", size="small")
                            v3.VBtn("Internal", value="internal", size="small")

                        v3.VTextField(
                            v_model=("t_min", state.t_min),
                            label="min_temperature (°C)",
                            type="number",
                            density="comfortable",
                            hide_details=True,
                        )
                        v3.VTextField(
                            v_model=("t_max", state.t_max),
                            label="max_temperature (°C)",
                            type="number",
                            density="comfortable",
                            hide_details=True,
                        )
                        def _confirm_step4(*_):
                            # Optionally normalize values
                            try:
                                tmin, tmax = logic.normalize_boundary_conditions(state.t_min, state.t_max)
                                state.t_min, state.t_max = tmin, tmax
                            except Exception:
                                pass
                            state.step4_done = True
                            state.active_step = 4
                        v3.VBtn("Confirm & Continue", color="success", variant="elevated", classes="mt-3", click=_confirm_step4)

                # Step 5: Simulation
                with v3.VExpansionPanel(disabled=("!step4_done",)):
                    with v3.VExpansionPanelTitle(classes="step-title"):
                        html.Span("Step 5: Simulation")
                        with html.Span(classes="done-badge"):
                            v3.VIcon("mdi-check", v_show=("step5_done",), color="success")
                    with v3.VExpansionPanelText():
                        def on_apply(*_):
                            tmin = float(state.t_min)
                            tmax = float(state.t_max)
                            if tmax < tmin:
                                tmin, tmax = tmax, tmin
                            # Output file based on current dataset type and design folder name
                            ds = reader.GetOutput()
                            out_ext = ".vtp" if isinstance(ds, vtkPolyData) else ".vtu"
                            out_name = f"updated_{Path(state.base_choice).name}{out_ext}"
                            out_path = OUT_DIR / out_name
                            # Delegate to logic for simulation and write
                            ds = logic.apply_temperature_profile(ds, tmin, tmax)
                            logic.write_dataset(ds, out_path)

                            # Re-bind both scenes and force identical color range (UI values)
                            _sync_both_scenes_from_reader()
                            apply_color_range(tmin, tmax)

                            # Ensure native bars stay hidden
                            for s in (scene_client, scene_server):
                                if s.scalar_bar:
                                    try:
                                        s.scalar_bar.VisibilityOff()
                                    except Exception:
                                        pass

                            # Show continuous HTML legend, hide material legend when temperature is applied
                            state.show_material_legend = False
                            state.show_legend = True

                            # Paint immediately
                            if state.render_mode == "client":
                                _local_view_update()
                            else:
                                try:
                                    scene_server.ren_win.Render()
                                except Exception:
                                    pass
                                _remote_view_update()

                        v3.VBtn(
                            "Apply temperature & Save",
                            color="primary",
                            classes="mt-2 mr-2",
                            click=on_apply,
                        )
                        def _confirm_step5(*_):
                            on_apply()
                            state.step5_done = True
                            try:
                                state.active_step = None
                            except Exception:
                                state.active_step = -1
                        v3.VBtn("Confirm & Continue", color="success", variant="elevated", classes="mt-2", click=_confirm_step5)

        with html.Div(style="position: relative; height: 100%;"):
            # Client (browser GPU) — vtk.js
            with html.Div(v_if=("render_mode === 'client'",), style="height: 100%;"):
                with vtkw.VtkLocalView(
                    scene_client.ren_win,
                    style="height: 100%;",
                ) as local_view:
                    def _vu_local():
                        local_view.update()
                    _local_view_update = _vu_local
                    # Expose local view controls on controller for external actions (like reset)
                    ctrl.local_view_update = local_view.update
                    try:
                        ctrl.local_view_reset_camera = local_view.reset_camera
                    except Exception:
                        pass

            # Server (CPU) — image stream
            with html.Div(v_if=("render_mode === 'server'",), style="height: 100%;"):
                with vtkw.VtkRemoteView(scene_server.ren_win, server=server, style="height: 100%;") as remote_view:
                    def _vu_remote():
                        try:
                            scene_server.ren_win.Render()
                        except Exception:
                            pass
                        remote_view.update()
                    _remote_view_update = _vu_remote
                    # Expose remote view controls on controller
                    ctrl.remote_view_update = remote_view.update
                    try:
                        ctrl.remote_view_reset_camera = remote_view.reset_camera
                    except Exception:
                        pass

            # Unified HTML Legend (bottom-right)
            with html.Div(v_if=("show_legend", state.show_legend), style="position: absolute; right: 16px; bottom: 16px; z-index: 20; display: flex; align-items: stretch; gap: 8px;"):
                # Labels (right aligned)
                with html.Div(style="display: flex; flex-direction: column; justify-content: space-between; text-align: right; font-size: 12px; line-height: 1; color: white;"):
                    html.Div(v_text=("legend_label4", state.legend_label4))
                    html.Div(v_text=("legend_label3", state.legend_label3))
                    html.Div(v_text=("legend_label2", state.legend_label2))
                    html.Div(v_text=("legend_label1", state.legend_label1))
                    html.Div(v_text=("legend_label0", state.legend_label0))
                # Gradient bar
                html.Div(style=("legend_style_ramp", state.legend_style_ramp))
                # Title (vertical)
                with html.Div(style="writing-mode: vertical-rl; transform: rotate(180deg); color: white; font-size: 14px; font-weight: 500; align-self: center;"):
                    html.Span(v_text=("legend_title", state.legend_title))

            # Stacked Material Legend (bottom-right, above reset)
            with html.Div(
                v_if=("show_material_legend", state.show_material_legend),
                style="position: absolute; right: 16px; bottom: 16px; z-index: 21; display: flex; flex-direction: column; gap: 6px; background: rgba(0,0,0,0.35); padding: 8px; border-radius: 6px;",
            ):
                html.Div(v_text=("material_legend_title", state.material_legend_title), style="color: white; font-size: 14px; font-weight: 500; margin-bottom: 4px;")
                with html.Div(v_for="(item, i) in material_legend_items", style="display: flex; align-items: center; justify-content: space-between; gap: 8px;"):
                    html.Div(v_text="item.name", style="color: white; font-size: 12px; white-space: nowrap;")
                    html.Div(style=("item.style",))

            # Reset icon (bottom-right, offset above legend)
            with html.Div(style="position: absolute; right: 16px; bottom: 260px; z-index: 1002; pointer-events: auto;"):
                v3.VIcon(
                    "mdi-image-filter-center-focus-strong",
                    click=ctrl.reset_camera,
                    color="white",
                    style="cursor: pointer; opacity: 0.9; font-size: 28px;",
                )

    print("[app_ui] UI layout created", flush=True)
except Exception as _e:
    import traceback, sys
    print("[app_ui] Exception while building UI layout:", _e, file=sys.stderr)
    traceback.print_exc()
    raise

# ------------------------------
# REACTIVE HANDLERS
# ------------------------------
@state.change("base_choice")
def _on_base_choice(base_choice, **_):
    # Hide legends when switching designs; new base may recolor with materials
    state.show_legend = False
    state.show_material_legend = False
    # Reset ordered step flow
    state.step1_done = False
    state.step2_done = False
    state.step3_done = False
    state.step4_done = False
    state.step5_done = False
    state.active_step = 0
    # Reset boundary selection to default for new design
    state.boundary_kind = "external"
    # Load Step 1 dataset from selected design folder
    try:
        step1_path = logic.get_step1_path(base_choice)
        load_base(step1_path)
    except Exception:
        # Fallback: try to treat selection as a direct file path
        load_base(base_choice)
    # Immediately try a camera reset, then schedule robust staged fits to catch first-load races
    try:
        ctrl.reset_camera()
    except Exception:
        pass
    def _post_reset(**__):
        _schedule_fit_active_view()
    try:
        server.call_later(0.50, _post_reset)
    except Exception:
        _post_reset()


@state.change("render_mode")
def _on_render_mode(render_mode, **_):
    # When toggling, fit the mounted view to its data
    _schedule_fit_active_view()
#     # On toggle, render only the newly mounted view, then reset after it is mounted
#     if render_mode == "client":
#         _local_view_update()
#         def _post_local_reset(**_):
#             try:
#                 fn = getattr(ctrl, "local_view_reset_camera", None)
#                 if callable(fn):
#                   fn()
#             except Exception:
#               pass
#             _local_view_update()
#         try:
#           server.call_later(0.03, _post_local_reset)
#         except Exception:
#           _post_local_reset()
#     else:
#         try:
#             scene_server.ren_win.Render()
#         except Exception:
#             pass
#         _remote_view_update()
#         def _post_remote_reset(**_):
#             try:
#                 fn = getattr(ctrl, "remote_view_reset_camera", None)
#                 if callable(fn):
#                   fn()
#                 else:
#                   scene_server.renderer.ResetCamera()
#             except Exception:
#               pass
#             try:
#               scene_server.ren_win.Render()
#             except Exception:
#               pass
#             _remote_view_update()
#         try:
#           server.call_later(0.03, _post_remote_reset)
#         except Exception:
#           _post_remote_reset()

# New: when switching panels, ensure panel-specific datasets are shown
@state.change("active_step")
def _on_active_step_changed(active_step, **_):
    try:
        idx = int(active_step) if active_step is not None else -1
    except Exception:
        idx = -1
    if idx == 0:
        # Step 1 panel opened: load the Step 1 dataset (e.g., base_0_material.*) for current design
        try:
            step1_path = logic.get_step1_path(state.base_choice)
        except Exception:
            step1_path = state.base_choice
        load_base(step1_path)
    elif idx == 1:
        # Step 2 panel opened: load the Step 2 dataset (e.g., *_tc.* or appropriate variant)
        try:
            step2_path = logic.get_step2_path(state.base_choice)
        except Exception:
            # Fallback to Step 1 dataset if resolution fails
            try:
                step2_path = logic.get_step1_path(state.base_choice)
            except Exception:
                step2_path = state.base_choice
        load_base(step2_path)
    elif idx == 2:
        # Step 3 panel opened: load the modelized dataset
        try:
            step3_path = logic.get_step3_path(state.base_choice)
        except Exception:
            # Fallback to Step 2 or Step 1 handled in logic
            step3_path = logic.get_step2_path(state.base_choice)
        load_base(step3_path)
        # Extra delayed fit to account for panel transition/layout settling
        def _fit_after_open(**__):
            _schedule_fit_active_view()
        try:
            server.call_later(0.40, _fit_after_open)
        except Exception:
            _fit_after_open()
    elif idx == 3:
        # Step 4 panel opened: load the boundary dataset per current toggle
        try:
            step4_path = logic.get_step4_path(state.base_choice, state.boundary_kind)
        except Exception:
            try:
                step4_path = logic.get_step4_path(state.base_choice, "external")
            except Exception:
                step4_path = logic.get_step2_path(state.base_choice)
        load_base(step4_path)
    # We intentionally don't auto-switch further steps when
