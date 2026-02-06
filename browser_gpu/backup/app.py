# -*- coding: utf-8 -*-
"""
Local (browser GPU) + Server (CPU) app using the **one-view-at-a-time** pattern.
- Client (vtk.js) and Server (image stream) each get their **own** renderer + render window.
- UI mounts **exactly one** view at a time with `v_if` (no `v_show`).
- No sharing live VTK renderers/windows across modes; only **data** is shared.

This avoids stale WebGL / OpenGL state when toggling modes.
"""

import os
from pathlib import Path

# Only force software GL for server mode
DEFAULT_RENDER_MODE = os.environ.get("DEFAULT_RENDER_MODE", "client")
if DEFAULT_RENDER_MODE == "server":
    os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")

# Keep native VTK scalar bar hidden (use HTML legend for both modes)
SHOW_NATIVE_SCALAR_BAR = False

# --- VTK / trame imports ---
from vtkmodules.vtkRenderingOpenGL2 import *  # noqa: F401
from vtkmodules.vtkInteractionStyle import *  # noqa: F401
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera

import vtk
from vtkmodules.vtkFiltersGeometry import vtkGeometryFilter
from vtkmodules.vtkIOXML import (
    vtkXMLUnstructuredGridWriter,
    vtkXMLUnstructuredGridReader,
    vtkXMLPolyDataWriter,              # NEW: support saving .vtp
    vtkXMLGenericDataObjectReader,     # NEW: support reading .vtu/.vtp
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


from vtkmodules.vtkCommonCore import vtkFloatArray, vtkUnsignedCharArray, vtkStringArray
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

# Centralize design selectaion in external module
import demo_main as demo
BASE_OPTIONS, DEFAULT_VTU = demo.build_design_options(DATA_DIR)

# ------------------------------
# DATA / IO HELPERS
# ------------------------------
# reader = vtkXMLUnstructuredGridReader()
reader = vtkXMLGenericDataObjectReader()  # Read both .vtu and .vtp

# Demo VTU files are assumed to already exist (no on-the-fly generation)

# ------------------------------
# SCENE FACTORY (separate scenes for client/server)
# ------------------------------
class Scene:
    def __init__(self, name: str):
        self.name = name
        self.mapper = vtkDataSetMapper()
        self.actor = vtkActor()
        self.actor.SetMapper(self.mapper)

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

from vtkmodules.vtkRenderingCore import vtkColorTransferFunction


def _lerp(a, b, t):
    return a + (b - a) * t


def make_lut_blue_white_red(n=256):
    """Create a consistent blue→white→red color map usable in both VTK and vtk.js.
    Returns a vtkScalarsToColors: either vtkLookupTable (preferred) or
    vtkColorTransferFunction (fallback if LUT not available).
    """
    blue = (59/255.0, 76/255.0, 192/255.0)
    white = (221/255.0, 221/255.0, 221/255.0)
    red  = (180/255.0, 4/255.0, 38/255.0)

    if vtkLookupTable is not None:
        lut = vtkLookupTable()
        lut.SetNumberOfTableValues(n)
        lut.Build()
        for i in range(n):
            t = i / (n - 1)
            if t < 0.5:
                u = t / 0.5
                r = _lerp(blue[0], white[0], u)
                g = _lerp(blue[1], white[1], u)
                b = _lerp(blue[2], white[2], u)
            else:
                u = (t - 0.5) / 0.5
                r = _lerp(white[0], red[0], u)
                g = _lerp(white[1], red[1], u)
                b = _lerp(white[2], red[2], u)
            lut.SetTableValue(i, r, g, b, 1.0)
        return lut

    # Fallback: use a ColorTransferFunction (works with SetLookupTable as well)
    ctf = vtkColorTransferFunction()
    ctf.RemoveAllPoints()
    for i in range(n):
        t = i / (n - 1)
        if t < 0.5:
            u = t / 0.5
            r = _lerp(blue[0], white[0], u)
            g = _lerp(blue[1], white[1], u)
            b = _lerp(blue[2], white[2], u)
        else:
            u = (t - 0.5) / 0.5
            r = _lerp(white[0], red[0], u)
            g = _lerp(white[1], red[1], u)
            b = _lerp(white[2], red[2], u)
        ctf.AddRGBPoint(t, r, g, b)
    return ctf

# New: red→yellow→green→blue color map
def make_lut_red_yellow_green_blue(n=256):
    """Red → Yellow → Green → Blue colormap across [0,1]."""
    red    = (1.0, 0.0, 0.0)
    yellow = (1.0, 1.0, 0.0)
    green  = (0.0, 1.0, 0.0)
    blue   = (0.0, 0.0, 1.0)

    if vtkLookupTable is not None:
        lut = vtkLookupTable()
        lut.SetNumberOfTableValues(n)
        lut.Build()
        for i in range(n):
            t = i / (n - 1)
            if t < 1/3:
                u = t / (1/3)
                r = _lerp(red[0], yellow[0], u)
                g = _lerp(red[1], yellow[1], u)
                b = _lerp(red[2], yellow[2], u)
            elif t < 2/3:
                u = (t - 1/3) / (1/3)
                r = _lerp(yellow[0], green[0], u)
                g = _lerp(yellow[1], green[1], u)
                b = _lerp(yellow[2], green[2], u)
            else:
                u = (t - 2/3) / (1/3)
                r = _lerp(green[0], blue[0], u)
                g = _lerp(green[1], blue[1], u)
                b = _lerp(green[2], blue[2], u)
            lut.SetTableValue(i, r, g, b, 1.0)
        return lut

    # Fallback: CTF with 4 anchor points
    ctf = vtkColorTransferFunction()
    ctf.RemoveAllPoints()
    ctf.AddRGBPoint(0.00, *red)
    ctf.AddRGBPoint(0.33, *yellow)
    ctf.AddRGBPoint(0.66, *green)
    ctf.AddRGBPoint(1.00, *blue)
    return ctf


def sample_rgb_from_colormap(cmap, n=32):
    """Return list of CSS rgb strings sampled from VTK LUT/CTF uniformly in [0,1]."""
    colors = []
    for i in range(n):
        t = i / (n - 1)
        try:
            if hasattr(cmap, "GetTableValue"):
                r, g, b, a = cmap.GetTableValue(int(t * (cmap.GetNumberOfTableValues()-1)))
            else:
                r, g, b = cmap.GetColor(t)
        except Exception:
            r = g = b = t
        colors.append(f"rgb({int(r*255)}, {int(g*255)}, {int(b*255)})")
    return colors


def css_gradient_from_colormap(cmap, n=32):
    stops = sample_rgb_from_colormap(cmap, n)
    parts = []
    for i, rgb in enumerate(stops):
        pct = int(i * 100 / (len(stops)-1))
        parts.append(f"{rgb} {pct}%")
    # vertical legend: low at bottom, high at top
    return "linear-gradient(to top, " + ", ".join(parts) + ")"


# Centralized scalar bar styling helper (safe across VTK builds)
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

# Apply shared LUT to both scenes
_SHARED_LUT = make_lut_red_yellow_green_blue()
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
state.base_choice = DEFAULT_VTU
state.t_min = 20.0
state.t_max = 80.0
state.render_mode = DEFAULT_RENDER_MODE  # 'client' or 'server'
# Show HTML legend only after user applies temperature
state.show_legend = False
# Material legend state (for categorical cell materials)
state.show_material_legend = False
state.material_legend_title = "Mateiral"
state.material_legend_items = []  # list of { name, style }

# Step gating state
state.active_step = 0  # currently opened panel index (0-based)
state.step1_done = False
state.step2_done = False
state.step3_done = False
state.step4_done = False
state.step5_done = False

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
# MATERIAL COLORING HELPERS
# ------------------------------

def _material_palette(n):
    """Return n distinct RGB tuples in [0,1]."""
    base = [
        (0.121, 0.467, 0.706),  # blue
        (1.000, 0.498, 0.054),  # orange
        (0.172, 0.627, 0.172),  # green
        (0.839, 0.152, 0.157),  # red
        (0.580, 0.404, 0.741),  # purple
        (0.549, 0.337, 0.294),  # brown
        (0.890, 0.467, 0.761),  # pink
        (0.498, 0.498, 0.498),  # gray
        (0.737, 0.741, 0.133),  # olive
        (0.090, 0.745, 0.811),  # cyan
    ]
    if n <= len(base):
        return base[:n]
    out = list(base)
    # extend via simple HSV-like wheel
    for i in range(n - len(base)):
        h = (i / max(1, n - len(base)))
        s, v = 0.65, 0.95
        k = int(h * 6)
        f = h * 6 - k
        p = v * (1 - s)
        q = v * (1 - f * s)
        t = v * (1 - (1 - f) * s)
        if k % 6 == 0:
            r, g, b = v, t, p
        elif k == 1:
            r, g, b = q, v, p
        elif k == 2:
            r, g, b = p, v, t
        elif k == 3:
            r, g, b = p, q, v
        elif k == 4:
            r, g, b = t, p, v
        else:
            r, g, b = v, p, q
        out.append((r, g, b))
    return out[:n]


def _find_cell_array(cd, names):
    for n in names:
        try:
            arr = cd.GetAbstractArray(n)
            if arr:
                return arr, n
        except Exception:
            pass
    return None, None


def _detect_and_apply_material_colors(ds) -> bool:
    """Detect per-cell materials and assign a direct RGB color array.
    Also populate the stacked HTML legend state.
    Returns True if material coloring was applied.
    """
    try:
        if ds is None:
            return False
        cd = ds.GetCellData()
        n_cells = ds.GetNumberOfCells()
        if not cd or n_cells == 0:
            return False

        # Prefer string names if present, else numeric IDs
        name_arr, _ = _find_cell_array(
            cd,
            ["Material", "MaterialName", "material", "materials", "Name", "Names"],
        )
        id_arr, _ = _find_cell_array(
            cd,
            ["MaterialId", "MaterialID", "material_id", "mat_id", "RegionId", "RegionID"],
        )

        labels = None
        if name_arr and isinstance(name_arr, vtkStringArray):
            labels = [name_arr.GetValue(i) for i in range(n_cells)]
        elif id_arr:
            try:
                # tuples may be returned for numeric arrays
                labels = [str(id_arr.GetTuple1(i)) for i in range(n_cells)]
            except Exception:
                labels = [str(id_arr.GetValue(i)) for i in range(n_cells)]
        else:
            # No obvious materials field
            return False

        # Unique labels in first-seen order
        seen = set()
        ordered = []
        for lab in labels:
            if lab not in seen:
                seen.add(lab)
                ordered.append(lab)

        colors = _material_palette(len(ordered))
        label_to_rgb = {lab: colors[i] for i, lab in enumerate(ordered)}

        # Build direct color array (unsigned char, 3 comps)
        carr_name = "MaterialColor"
        carr = vtkUnsignedCharArray()
        carr.SetName(carr_name)
        carr.SetNumberOfComponents(3)
        carr.SetNumberOfTuples(n_cells)
        for i, lab in enumerate(labels):
            r, g, b = label_to_rgb[lab]
            carr.SetTuple3(i, int(r * 255 + 0.5), int(g * 255 + 0.5), int(b * 255 + 0.5))

        # Replace if exists, then add
        try:
            if cd.GetArray(carr_name):
                cd.RemoveArray(carr_name)
        except Exception:
            pass
        cd.AddArray(carr)
        # Do not rely on "active scalars"; we'll select by name in the mapper

        # Update stacked legend items
        items = []
        for lab in ordered:
            r, g, b = label_to_rgb[lab]
            items.append({
                "name": lab,
                "style": f"background: rgb({int(r*255)},{int(g*255)},{int(b*255)}); "
                         "width: 40px; height: 14px; border: 1px solid rgba(255,255,255,0.8); "
                         "border-radius: 2px;",
            })
        state.material_legend_items = items
        state.show_material_legend = True
        # Keep temperature legend hidden until applied
        state.show_legend = False
        return True
    except Exception:
        return False


# ------------------------------
# PIPELINE / DATA BINDING
# ------------------------------
# python
# File: `browser_gpu/app.py`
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

    # Prefer direct material colors if present (cell array: unsigned char RGB)
    cd = ds.GetCellData() if ds else None
    mat_arr = None
    try:
        mat_arr = cd.GetArray("MaterialColor") if cd else None
    except Exception:
        mat_arr = None

    if mat_arr is not None:
        mapper.ScalarVisibilityOn()
        # Select by name from cell data regardless of "active" flags
        try:
            mapper.SetScalarModeToUseCellFieldData()
        except Exception:
            # Fallback to cell data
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
            # As a fallback, map scalars but it won't be truly categorical
            try:
                mapper.SetColorModeToMapScalars()
            except Exception:
                pass
        # Native scalar bars stay hidden; HTML material legend is used instead
    else:
        # Standard scalar coloring: prefer point scalars; fallback to cell scalars
        pd = ds.GetPointData() if ds else None
        active = pd.GetScalars() if pd and pd.GetScalars() else None
        scalar_loc = "point" if active is not None else "cell"

        if active is None and cd and cd.GetScalars():
            active = cd.GetScalars()
            scalar_loc = "cell"

        if active is not None:
            mapper.ScalarVisibilityOn()
            if scalar_loc == "cell":
                mapper.SetScalarModeToUseCellData()
            else:
                mapper.SetScalarModeToUsePointData()
            try:
                # Ensure we color by the chosen array
                if active.GetName():
                    mapper.SelectColorArray(active.GetName())
            except Exception:
                pass
            # Detect if this is a direct color array (unsigned char RGB[A])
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
                rng = active.GetRange()
                if rng and (rng[1] - rng[0]) > 0:
                    mapper.SetScalarRange(rng)
                try:
                    mapper.SetLookupTable(_SHARED_LUT)
                    mapper.UseLookupTableScalarRangeOn()
                except Exception:
                    pass
        else:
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

# def _bind_dataset_to_scene(ds: vtkUnstructuredGrid | vtkPolyData, scene: Scene):
#     """Bind dataset to mapper/actor for a given scene with scalar coloring if present."""
#     mapper = scene.mapper
#     actor = scene.actor
#
#     # If unstructured grid has cells, show surface; otherwise handle points
#     try:
#         n_pts = ds.GetNumberOfPoints() if ds else 0
#         n_cells = ds.GetNumberOfCells() if ds else 0
#     except Exception:
#         n_pts, n_cells = 0, 0
#
#     if n_cells > 0:
#         gf = vtkGeometryFilter()
#         gf.SetInputData(ds)
#         gf.Update()
#         mapper.SetInputConnection(gf.GetOutputPort())
#     elif n_pts > 0 and isinstance(ds, vtkUnstructuredGrid):
#         poly = vtkPolyData()
#         poly.SetPoints(ds.GetPoints())
#         poly.GetPointData().ShallowCopy(ds.GetPointData())
#         verts = vtkCellArray()
#         for i in range(n_pts):
#             verts.InsertNextCell(1)
#             verts.InsertCellPoint(i)
#         poly.SetVerts(verts)
#         mapper.SetInputData(poly)
#         actor.GetProperty().SetPointSize(3)
#     else:
#         mapper.SetInputData(ds)
#
#     # Scalar coloring if available
#     pd = ds.GetPointData() if ds else None
#     active = pd.GetScalars() if pd else None
#     if active is not None:
#         mapper.ScalarVisibilityOn()
#         mapper.SetScalarModeToUsePointData()
#         mapper.SelectColorArray(active.GetName())
#         mapper.SetColorModeToMapScalars()
#         rng = active.GetRange()
#         if rng and (rng[1] - rng[0]) > 0:
#             # Force both scenes to share the same scalar range
#             mapper.SetScalarRange(rng)
#         # Ensure our shared LUT is used even if a prior LUT existed
#         try:
#             mapper.SetLookupTable(_SHARED_LUT)
#             mapper.UseLookupTableScalarRangeOn()
#         except Exception:
#             pass
#     else:
#         mapper.ScalarVisibilityOff()
#         prop = actor.GetProperty()
#         prop.SetRepresentationToSurface()
#         prop.BackfaceCullingOff()
#         prop.SetColor(1.0, 1.0, 1.0)
#         prop.SetOpacity(1.0)
#
#     # Match scalar bar styling and LUT
#     if scene.scalar_bar:
#         try:
#             scene.scalar_bar.SetLookupTable(_SHARED_LUT)
#             style_scalar_bar(scene.scalar_bar)
#         except Exception:
#             pass
#
#     scene.sync_scalar_bar()
#     scene.renderer.ResetCamera()


def _sync_both_scenes_from_reader():
    ds = reader.GetOutput()

    # Prefer material categories if present and no temperature yet
    applied_mat = _detect_and_apply_material_colors(ds)

    # Determine if our desired scalars exist
    have_st = False
    rng = None
    try:
        pd = ds.GetPointData(); scal = pd.GetArray("SurfaceTemperature") if pd else None
        if scal:
            have_st = True
            rng = scal.GetRange()
            # Hide material legend when temperature is available (we'll use continuous legend)
            state.show_material_legend = False
    except Exception:
        have_st = False

    _bind_dataset_to_scene(ds, scene_client)
    _bind_dataset_to_scene(ds, scene_server)

    # If SurfaceTemperature exists and UI provides desired bounds, lock to them
    if have_st:
        try:
            tmin = float(state.t_min); tmax = float(state.t_max)
            if tmax < tmin:
                tmin, tmax = tmax, tmin
            apply_color_range(tmin, tmax)
        except Exception:
            # Fall back to data range
            if rng and (rng[1] - rng[0]) > 0:
                apply_color_range(rng[0], rng[1])
        # Show continuous legend
        state.show_legend = True
    else:
        # No temperature: show material legend if we applied material coloring; hide legends otherwise
        if applied_mat:
            state.show_material_legend = True
            state.show_legend = False
        else:
            for s in (scene_client, scene_server):
                if s.scalar_bar:
                    try:
                        s.scalar_bar.VisibilityOff()
                    except Exception:
                        pass
            state.show_legend = False
            state.show_material_legend = False


# ------------------------------
# DATA LOAD / TRANSFORM
# ------------------------------
def load_base(path: str):
    reader.SetFileName(path)
    reader.Update()
    _sync_both_scenes_from_reader()
    # Paint whichever view is active
    if state.render_mode == "client":
        _local_view_update()
    else:
        try:
            scene_server.ren_win.Render()
        except Exception:
            pass
        _remote_view_update()


# Initialize with default
load_base(DEFAULT_VTU)


def apply_temperature_profile_and_save(
    ds: vtkUnstructuredGrid | vtkPolyData, t_min: float, t_max: float, out_path: Path
) -> vtkUnstructuredGrid | vtkPolyData:
    n_pts = ds.GetNumberOfPoints()
    if n_pts == 0:
        return ds

    # Build per-point temperatures from z
    z_min, z_max = float("inf"), float("-inf")
    zs = []
    for i in range(n_pts):
        z = ds.GetPoint(i)[2]
        zs.append(z)
        if z < z_min:
            z_min = z
        if z > z_max:
            z_max = z
    z_span = max(1e-12, z_max - z_min)

    temps = vtkFloatArray()
    temps.SetName("SurfaceTemperature")
    temps.SetNumberOfComponents(1)
    temps.SetNumberOfTuples(n_pts)
    for i, z in enumerate(zs):
        norm = (z - z_min) / z_span
        temps.SetValue(i, float(t_min + norm * (t_max - t_min)))

    pd = ds.GetPointData()
    if pd.GetArray("SurfaceTemperature") is not None:
        pd.RemoveArray("SurfaceTemperature")
    pd.AddArray(temps)
    pd.SetActiveScalars("SurfaceTemperature")

    # Use the matching writer
    if isinstance(ds, vtkUnstructuredGrid):
        writer = vtkXMLUnstructuredGridWriter()
    elif isinstance(ds, vtkPolyData):
        writer = vtkXMLPolyDataWriter()
    else:
        raise TypeError("Unsupported dataset type for saving")

    writer.SetFileName(str(out_path))
    writer.SetInputData(ds)
    writer.Write()
    return ds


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
    # Build gradient CSS from LUT
    try:
        grad = css_gradient_from_colormap(_SHARED_LUT, n=32)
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
                        v3.VIcon("mdi-check", v_show=("step1_done",))
                with v3.VExpansionPanelText():
                    v3.VSelect(
                        v_model=("base_choice", state.base_choice),
                        items=("base_options", state.base_options),
                        label="Base design (.vtu or .vtp)",
                        density="compact",
                        hide_details=True,
                        clearable=False,
                    )
                    def _confirm_step1(*_):
                        state.step1_done = True
                        state.active_step = 1  # open next
                    v3.VBtn("Confirm & Continue", color="success", variant="elevated", classes="mt-3", click=_confirm_step1)

            # Step 2: Update Design Parameters
            with v3.VExpansionPanel(disabled=("!step1_done",)):
                with v3.VExpansionPanelTitle(classes="step-title"):
                    html.Span("Step 2: Update Design Parameters")
                    with html.Span(classes="done-badge"):
                        v3.VIcon("mdi-check", v_show=("step2_done",))
                with v3.VExpansionPanelText():
                    # Placeholder - intentionally empty for now
                    html.Div("(Optional) No parameters to edit for this demo.", classes="text-body-2 text-medium-emphasis")
                    def _confirm_step2(*_):
                        state.step2_done = True
                        state.active_step = 2
                    v3.VBtn("Confirm & Continue", color="success", variant="elevated", classes="mt-3", click=_confirm_step2)

            # Step 3: Modelization
            with v3.VExpansionPanel(disabled=("!step2_done",)):
                with v3.VExpansionPanelTitle(classes="step-title"):
                    html.Span("Step 3: Modelization")
                    with html.Span(classes="done-badge"):
                        v3.VIcon("mdi-check", v_show=("step3_done",))
                with v3.VExpansionPanelText():
                    # Placeholder - intentionally empty for now
                    html.Div("(Optional) Placeholder for modelization step.", classes="text-body-2 text-medium-emphasis")
                    def _confirm_step3(*_):
                        state.step3_done = True
                        state.active_step = 3
                    v3.VBtn("Confirm & Continue", color="success", variant="elevated", classes="mt-3", click=_confirm_step3)

            # Step 4: Set Boundary Condition
            with v3.VExpansionPanel(disabled=("!step3_done",)):
                with v3.VExpansionPanelTitle(classes="step-title"):
                    html.Span("Step 4: Set Boundary Condition")
                    with html.Span(classes="done-badge"):
                        v3.VIcon("mdi-check", v_show=("step4_done",))
                with v3.VExpansionPanelText():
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
                            tmin = float(state.t_min); tmax = float(state.t_max)
                            if tmax < tmin:
                                state.t_min, state.t_max = tmax, tmin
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
                        v3.VIcon("mdi-check", v_show=("step5_done",))
                with v3.VExpansionPanelText():
                    def on_apply(*_):
                        tmin = float(state.t_min)
                        tmax = float(state.t_max)
                        if tmax < tmin:
                            tmin, tmax = tmax, tmin
                        in_path = Path(state.base_choice)
                        # Preserve extension of input (.vtu or .vtp)
                        out_ext = in_path.suffix
                        out_name = f"updated_{in_path.stem}{out_ext}"
                        out_path = OUT_DIR / out_name
                        ds = reader.GetOutput()
                        apply_temperature_profile_and_save(ds, tmin, tmax, out_path)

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

    with v3.VMain(style="height: 100vh;"):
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
    load_base(base_choice)


@state.change("render_mode")
def _on_render_mode(render_mode, **_):
    # On toggle, render only the newly mounted view
    if render_mode == "client":
        _local_view_update()
    else:
        try:
            scene_server.ren_win.Render()
        except Exception:
            pass
        _remote_view_update()


# --- Ensure initial paint when server is ready ---
def _initial_paint(**_):
    if state.render_mode == "client":
        _local_view_update()
    else:
        try:
            scene_server.ren_win.Render()
        except Exception:
            pass
        _remote_view_update()

ctrl.on_server_ready.add(_initial_paint)

# ------------------------------
# START SERVER
# ------------------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    host = os.environ.get("HOST", "127.0.0.1")
    server.start(host=host, port=port, inbrowser=False)
