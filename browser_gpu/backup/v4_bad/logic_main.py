# -*- coding: utf-8 -*-
"""
logic_main.py

Encapsulates non-UI logic for the browser_gpu app. The UI (app_ui.py) should
only orchestrate views and state, while delegating data IO, processing, and
utilities to this module.

Structure maps to the 5-step flow:
- Step 1: Design selection -> build_design_options(), read_dataset()
- Step 2: Update design parameters -> update_design_parameters() [stub]
- Step 3: Modelization -> run_modelization() [stub]
- Step 4: Boundary conditions -> normalize_boundary_conditions() helper
- Step 5: Simulation -> apply_temperature_profile() and write_dataset()

Also includes color map helpers and material detection utilities used by UI.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple, Iterable, Optional

# VTK imports
import vtk
from vtkmodules.vtkIOXML import (
    vtkXMLUnstructuredGridWriter,
    vtkXMLPolyDataWriter,
    vtkXMLGenericDataObjectReader,
)
from vtkmodules.vtkCommonCore import vtkFloatArray, vtkUnsignedCharArray, vtkStringArray
from vtkmodules.vtkCommonDataModel import vtkUnstructuredGrid, vtkPolyData

# Colormap utilities
try:
    from vtkmodules.vtkCommonCore import vtkLookupTable  # preferred
except Exception:  # pragma: no cover - fallback for exotic VTK builds
    try:
        from vtkmodules.vtkRenderingCore import vtkLookupTable
    except Exception:  # type: ignore
        vtkLookupTable = None  # type: ignore

from vtkmodules.vtkRenderingCore import vtkColorTransferFunction


# ------------------------------
# Step 1 - Design selection
# ------------------------------

def build_design_options(data_dir: Path | str) -> Tuple[List[Dict[str, str]], str]:
    """Return selectable design folder options and the default folder path.

    - options: list of {"title": folder_name, "value": absolute_folder_path}
    - default: absolute path to a preferred folder if present; otherwise the first

    We consider any direct subdirectory of data_dir as a design.
    """
    d = Path(data_dir)
    if not d.is_dir():
        raise FileNotFoundError(f"Data directory not found: {d}")

    # Collect immediate subdirectories (designs)
    dirs = sorted([p for p in d.iterdir() if p.is_dir()])
    options: List[Dict[str, str]] = [{"title": p.name, "value": str(p.resolve())} for p in dirs]

    if not options:
        # Backwards-compatibility: if flat files exist, synthesize single-folder options from roots
        # This lets existing demos still appear as designs.
        flat_candidates = [
            d / "internal_mesh.vtp",
            d / "base_1.vtu",
        ]
        present = [p for p in flat_candidates if p.is_file()]
        if not present:
            raise FileNotFoundError(
                f"No design folders found under {d}. Create subfolders like 'base_0', 'base_1', ..."
            )
        # Create pseudo-options that point to data_dir; UI will still work but step paths will resolve to flat files
        options = [{"title": d.name, "value": str(d.resolve())}]

    # Prefer base_0 if present, otherwise first
    default = options[0]["value"]
    for opt in options:
        if Path(opt["value"]).name == "base_0":
            default = opt["value"]
            break
    return options, default


def _cand_paths(folder: Path, stem: str, exts: Iterable[str] = (".vtp", ".vtu")) -> List[Path]:
    """Helper: build candidate paths for given stem and potential extensions, preserving order."""
    out: List[Path] = []
    for ext in exts:
        out.append(folder / f"{stem}{ext}")
    return out


def get_step1_path(design_dir: Path | str) -> str:
    """Return an absolute file path to display for Step 1 within the given design folder.

    Preference order within a folder named X (same geometry, different data):
      X_material, X_boundary, X_modelized, X_boundary_internal, X (fallback)
    We try .vtp then .vtu for each base name.
    """
    d = Path(design_dir)
    base = d.name
    candidates: List[Path] = []
    for stem in (f"{base}_material", f"{base}_boundary", f"{base}_modelized", f"{base}_boundary_internal", base):
        candidates.extend(_cand_paths(d, stem))
    for p in candidates:
        if p.is_file():
            return str(p.resolve())
    # As a final fallback, pick any .vtp/.vtu inside the folder
    for p in sorted(d.glob("*.vt[pu]")):
        if p.is_file():
            return str(p.resolve())
    raise FileNotFoundError(f"No dataset file found for Step 1 in design folder: {d}")


def get_step2_path(design_dir: Path | str) -> str:
    """Return an absolute file path to display for Step 2 within the given design folder.

    Preference order:
      X_tc, X_material, X_modelized, X_boundary, X_boundary_internal, X (fallback)
    """
    d = Path(design_dir)
    base = d.name
    candidates: List[Path] = []
    for stem in (f"{base}_tc", f"{base}_material", f"{base}_modelized", f"{base}_boundary", f"{base}_boundary_internal", base):
        candidates.extend(_cand_paths(d, stem))
    for p in candidates:
        if p.is_file():
            return str(p.resolve())
    # Fallback: reuse Step 1 path if nothing else
    try:
        return get_step1_path(d)
    except Exception:
        pass
    # As a final fallback, pick any .vtp/.vtu inside the folder
    for p in sorted(d.glob("*.vt[pu]")):
        if p.is_file():
            return str(p.resolve())
    raise FileNotFoundError(f"No dataset file found for Step 2 in design folder: {d}")


def get_step3_path(design_dir: Path | str) -> str:
    """Return the modelized dataset for Step 3 within the given design folder.

    Preference order:
      X_modelized, then fallback to Step 2 or Step 1 if not found.
    """
    d = Path(design_dir)
    base = d.name
    candidates: List[Path] = []
    for stem in (f"{base}_modelized",):
        candidates.extend(_cand_paths(d, stem))
    for p in candidates:
        if p.is_file():
            return str(p.resolve())
    # Fallbacks
    try:
        return get_step2_path(d)
    except Exception:
        pass
    return get_step1_path(d)


def get_step4_path(design_dir: Path | str, kind: str = "external") -> str:
    """Return the boundary dataset for Step 4 within the given design folder.

    kind:
      - "internal" -> X_boundary_internal
      - "external" (default) -> X_boundary

    Fallbacks: try the other one, then Step 2, then Step 1.
    """
    d = Path(design_dir)
    base = d.name
    stamps: List[str]
    if str(kind).lower() == "internal":
        stamps = [f"{base}_boundary_internal", f"{base}_boundary"]
    else:
        stamps = [f"{base}_boundary", f"{base}_boundary_internal"]
    for stem in stamps:
        for p in _cand_paths(d, stem):
            if p.is_file():
                return str(p.resolve())
    # Fallbacks
    try:
        return get_step2_path(d)
    except Exception:
        pass
    return get_step1_path(d)


def read_dataset(path: Path | str) -> vtkUnstructuredGrid | vtkPolyData:
    """Read a .vtu or .vtp dataset using a generic reader and return the dataset."""
    reader = vtkXMLGenericDataObjectReader()
    reader.SetFileName(str(path))
    reader.Update()
    ds = reader.GetOutput()
    if isinstance(ds, (vtkUnstructuredGrid, vtkPolyData)):
        return ds
    # In rare cases, the output may be None or an unexpected type
    raise TypeError(f"Unsupported or empty dataset at: {path}")


# ------------------------------
# Step 2 - Update design parameters (placeholder)
# ------------------------------

def update_design_parameters(
    ds: vtkUnstructuredGrid | vtkPolyData,
    params: Optional[Dict] = None,
) -> vtkUnstructuredGrid | vtkPolyData:
    """Placeholder for updating design parameters.

    This is a no-op for now. Implement your parameter-driven geometry/data
    modifications here and return the updated dataset.
    """
    return ds


# ------------------------------
# Step 3 - Modelization (placeholder)
# ------------------------------

def run_modelization(
    ds: vtkUnstructuredGrid | vtkPolyData,
    params: Optional[Dict] = None,
) -> vtkUnstructuredGrid | vtkPolyData:
    """Placeholder for modelization step.

    For future use: construct/solve a model and annotate ds with outputs.
    """
    return ds


# ------------------------------
# Step 4 - Boundary condition helpers
# ------------------------------

def normalize_boundary_conditions(t_min: float, t_max: float) -> Tuple[float, float]:
    """Ensure t_min <= t_max; return the normalized pair."""
    try:
        tmin = float(t_min)
        tmax = float(t_max)
    except Exception:
        return t_min, t_max
    if tmax < tmin:
        tmin, tmax = tmax, tmin
    return tmin, tmax


# ------------------------------
# Step 5 - Simulation utilities
# ------------------------------

def apply_temperature_profile(
    ds: vtkUnstructuredGrid | vtkPolyData,
    t_min: float,
    t_max: float,
    array_name: str = "SurfaceTemperature",
) -> vtkUnstructuredGrid | vtkPolyData:
    """Compute a simple vertical gradient temperature on point data and attach it."""
    n_pts = ds.GetNumberOfPoints() if ds else 0
    if n_pts == 0:
        return ds

    # Collect z range
    z_min, z_max = float("inf"), float("-inf")
    zs: List[float] = []
    for i in range(n_pts):
        z = ds.GetPoint(i)[2]
        zs.append(z)
        if z < z_min:
            z_min = z
        if z > z_max:
            z_max = z
    z_span = max(1e-12, z_max - z_min)

    temps = vtkFloatArray()
    temps.SetName(array_name)
    temps.SetNumberOfComponents(1)
    temps.SetNumberOfTuples(n_pts)
    for i, z in enumerate(zs):
        norm = (z - z_min) / z_span
        temps.SetValue(i, float(t_min + norm * (t_max - t_min)))

    pd = ds.GetPointData()
    if pd.GetArray(array_name) is not None:
        pd.RemoveArray(array_name)
    pd.AddArray(temps)
    pd.SetActiveScalars(array_name)
    return ds


def write_dataset(ds: vtkUnstructuredGrid | vtkPolyData, out_path: Path | str) -> None:
    """Write dataset preserving the extension (.vtu/.vtp)."""
    p = Path(out_path)
    if isinstance(ds, vtkUnstructuredGrid):
        writer = vtkXMLUnstructuredGridWriter()
    elif isinstance(ds, vtkPolyData):
        writer = vtkXMLPolyDataWriter()
    else:
        raise TypeError("Unsupported dataset type for saving")
    writer.SetFileName(str(p))
    writer.SetInputData(ds)
    writer.Write()


# ------------------------------
# Material detection & HTML legend data
# ------------------------------

def _material_palette(n: int) -> List[tuple[float, float, float]]:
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


def detect_and_assign_material_colors(
    ds: vtkUnstructuredGrid | vtkPolyData,
) -> Tuple[bool, List[Dict[str, str]]]:
    """Detect per-cell material labels/ids and assign a direct RGB cell array.

    Returns (applied, legend_items) where legend_items is a list of
    {"name": label, "style": css_style} for the UI to display. The dataset is
    modified in-place when applied is True.
    """
    if ds is None:
        return False, []

    cd = ds.GetCellData()
    n_cells = ds.GetNumberOfCells() if ds else 0
    if not cd or n_cells == 0:
        return False, []

    def _find_cell_array(names: Iterable[str]):
        for n in names:
            try:
                arr = cd.GetAbstractArray(n)
                if arr:
                    return arr, n
            except Exception:
                pass
        return None, None

    name_arr, _ = _find_cell_array(["Material", "MaterialName", "material", "materials", "Name", "Names"])
    id_arr, _ = _find_cell_array(["MaterialId", "MaterialID", "material_id", "mat_id", "RegionId", "RegionID"])

    labels: Optional[List[str]] = None
    if name_arr and isinstance(name_arr, vtkStringArray):
        labels = [name_arr.GetValue(i) for i in range(n_cells)]
    elif id_arr:
        try:
            labels = [str(id_arr.GetTuple1(i)) for i in range(n_cells)]
        except Exception:
            labels = [str(id_arr.GetValue(i)) for i in range(n_cells)]
    if not labels:
        return False, []

    # Order of first appearance
    seen = set()
    ordered: List[str] = []
    for lab in labels:
        if lab not in seen:
            seen.add(lab)
            ordered.append(lab)

    colors = _material_palette(len(ordered))
    label_to_rgb = {lab: colors[i] for i, lab in enumerate(ordered)}

    carr_name = "MaterialColor"
    carr = vtkUnsignedCharArray()
    carr.SetName(carr_name)
    carr.SetNumberOfComponents(3)
    carr.SetNumberOfTuples(n_cells)
    for i, lab in enumerate(labels):
        r, g, b = label_to_rgb[lab]
        carr.SetTuple3(i, int(r * 255 + 0.5), int(g * 255 + 0.5), int(b * 255 + 0.5))

    try:
        if cd.GetArray(carr_name):
            cd.RemoveArray(carr_name)
    except Exception:
        pass
    cd.AddArray(carr)

    items: List[Dict[str, str]] = []
    for lab in ordered:
        r, g, b = label_to_rgb[lab]
        items.append(
            {
                "name": lab,
                "style": (
                    f"background: rgb({int(r*255)},{int(g*255)},{int(b*255)}); "
                    "width: 40px; height: 14px; border: 1px solid rgba(255,255,255,0.8); "
                    "border-radius: 2px;"
                ),
            }
        )

    return True, items


# ------------------------------
# Material helpers for Step 2 (labels & updates)
# ------------------------------

def _find_material_arrays(ds: vtkUnstructuredGrid | vtkPolyData):
    cd = ds.GetCellData() if ds else None
    if not cd:
        return None, None
    def _get(names: Iterable[str]):
        for n in names:
            try:
                arr = cd.GetAbstractArray(n)
                if arr is not None:
                    return arr, n
            except Exception:
                pass
        return None, None
    name_arr, name_key = _get(["Material", "MaterialName", "material", "materials", "Name", "Names"])
    id_arr, id_key = _get(["MaterialId", "MaterialID", "material_id", "mat_id", "RegionId", "RegionID"])
    return (name_arr, name_key), (id_arr, id_key)


def extract_material_labels_and_counts(ds: vtkUnstructuredGrid | vtkPolyData):
    if ds is None:
        return [], {}
    (name_arr, _), (id_arr, _) = _find_material_arrays(ds)
    cd = ds.GetCellData() if ds else None
    n_cells = ds.GetNumberOfCells() if ds else 0
    labels: List[str] = []
    if name_arr and isinstance(name_arr, vtkStringArray):
        labels = [name_arr.GetValue(i) for i in range(n_cells)]
    elif id_arr:
        try:
            labels = [str(id_arr.GetTuple1(i)) for i in range(n_cells)]
        except Exception:
            labels = [str(id_arr.GetValue(i)) for i in range(n_cells)]
    ordered: List[str] = []
    counts: Dict[str, int] = {}
    seen = set()
    for lab in labels:
        if lab not in seen:
            seen.add(lab)
            ordered.append(lab)
        counts[lab] = counts.get(lab, 0) + 1
    return ordered, counts


def update_material_label(ds: vtkUnstructuredGrid | vtkPolyData, old: str, new: str) -> bool:
    """Update material label values in-place; returns True if any change was made."""
    if ds is None or not new:
        return False
    (name_arr, _), _ = _find_material_arrays(ds)
    if not name_arr or not isinstance(name_arr, vtkStringArray):
        return False
    n = name_arr.GetNumberOfValues()
    changed = False
    for i in range(n):
        if name_arr.GetValue(i) == old:
            name_arr.SetValue(i, new)
            changed = True
    return changed


# New: Thermal conductivity helpers for Step 2

def ensure_tc_array(ds: vtkUnstructuredGrid | vtkPolyData, default_value: float = 0.0, name: str = "thermal_conductivity") -> bool:
    """Ensure a per-cell float array exists; create with default values if missing.

    Returns True if a new array was created, False if it already existed.
    """
    if ds is None:
        return False
    cd = ds.GetCellData()
    if not cd:
        return False
    arr = cd.GetArray(name)
    if arr is not None:
        return False
    n_cells = ds.GetNumberOfCells()
    tc = vtkFloatArray()
    tc.SetName(name)
    tc.SetNumberOfComponents(1)
    tc.SetNumberOfTuples(n_cells)
    for i in range(n_cells):
        tc.SetValue(i, float(default_value))
    cd.AddArray(tc)
    return True


def build_material_tc_entries(ds: vtkUnstructuredGrid | vtkPolyData, name: str = "thermal_conductivity") -> List[Dict[str, object]]:
    """Build UI entries for materials with their current thermal conductivity if uniform.

    Each entry: { name: str, tc: str, count: int, style: str }
    tc is a string for binding; empty string when values vary among cells.
    """
    ordered, counts = extract_material_labels_and_counts(ds)
    if not ordered:
        return []
    # Assign styles using existing helper
    _, items = detect_and_assign_material_colors(ds)
    style_map = {it["name"]: it["style"] for it in items}

    # Gather current per-cell tc values
    cd = ds.GetCellData()
    arr = cd.GetArray(name) if cd else None
    # Build labels for each cell once
    (name_arr, _), (id_arr, _) = _find_material_arrays(ds)
    n_cells = ds.GetNumberOfCells()
    cell_labels: List[str] = []
    if name_arr and isinstance(name_arr, vtkStringArray):
        cell_labels = [name_arr.GetValue(i) for i in range(n_cells)]
    elif id_arr:
        try:
            cell_labels = [str(id_arr.GetTuple1(i)) for i in range(n_cells)]
        except Exception:
            cell_labels = [str(id_arr.GetValue(i)) for i in range(n_cells)]
    # Map from label to set of tc values
    tc_map: Dict[str, set] = {lab: set() for lab in ordered}
    if arr is not None:
        for i in range(n_cells):
            lab = cell_labels[i]
            try:
                v = float(arr.GetTuple1(i))
            except Exception:
                try:
                    v = float(arr.GetValue(i))
                except Exception:
                    v = 0.0
            tc_map[lab].add(v)

    entries: List[Dict[str, object]] = []
    for lab in ordered:
        vals = sorted(tc_map[lab]) if arr is not None else []
        if len(vals) == 1:
            tc_str = f"{vals[0]:g}"
        else:
            tc_str = ""
        entries.append({
            "name": lab,
            "tc": tc_str,
            "count": counts.get(lab, 0),
            "style": style_map.get(lab, "background: #888; width: 40px; height: 14px; border-radius: 2px;"),
        })
    return entries


def set_thermal_conductivity_by_material(
    ds: vtkUnstructuredGrid | vtkPolyData,
    mapping: Dict[str, float],
    name: str = "thermal_conductivity",
) -> Tuple[float, float]:
    """Apply per-material thermal conductivity values to a per-cell array.

    mapping: { material_label: value }
    Returns overall (vmin, vmax) for the resulting array.
    """
    if ds is None or not mapping:
        return 0.0, 0.0
    cd = ds.GetCellData()
    if not cd:
        return 0.0, 0.0
    # Ensure array exists
    ensure_tc_array(ds, default_value=0.0, name=name)
    arr = cd.GetArray(name)
    if arr is None:
        return 0.0, 0.0

    # Build labels per cell
    (name_arr, _), (id_arr, _) = _find_material_arrays(ds)
    n_cells = ds.GetNumberOfCells()
    if name_arr and isinstance(name_arr, vtkStringArray):
        def lab_at(i):
            return name_arr.GetValue(i)
    elif id_arr:
        try:
            def lab_at(i):
                return str(id_arr.GetTuple1(i))
        except Exception:
            def lab_at(i):
                return str(id_arr.GetValue(i))
    else:
        return 0.0, 0.0

    # Apply mapping
    for i in range(n_cells):
        lab = lab_at(i)
        if lab in mapping and mapping[lab] is not None:
            try:
                arr.SetValue(i, float(mapping[lab]))
            except Exception:
                arr.SetTuple1(i, float(mapping[lab]))

    # Compute range
    vmin, vmax = float("inf"), float("-inf")
    for i in range(n_cells):
        try:
            v = float(arr.GetTuple1(i))
        except Exception:
            v = float(arr.GetValue(i))
        if v < vmin:
            vmin = v
        if v > vmax:
            vmax = v
    if vmin == float("inf"):
        vmin, vmax = 0.0, 0.0
    return vmin, vmax


def get_tc_range(ds: vtkUnstructuredGrid | vtkPolyData, name: str = "thermal_conductivity") -> Tuple[float, float]:
    """Get data range of the thermal conductivity cell array if present."""
    if ds is None:
        return 0.0, 0.0
    cd = ds.GetCellData()
    if not cd:
        return 0.0, 0.0
    arr = cd.GetArray(name)
    if arr is None:
        return 0.0, 0.0
    try:
        r = arr.GetRange()
        return float(r[0]), float(r[1])
    except Exception:
        # Manual range
        n = arr.GetNumberOfTuples()
        vmin, vmax = float("inf"), float("-inf")
        for i in range(n):
            try:
                v = float(arr.GetTuple1(i))
            except Exception:
                v = float(arr.GetValue(i))
            if v < vmin:
                vmin = v
            if v > vmax:
                vmax = v
        if vmin == float("inf"):
            return 0.0, 0.0
        return vmin, vmax


# ------------------------------
# Colormap helpers used by UI (shared LUT + HTML ramp)
# ------------------------------

def make_lut_red_yellow_green_blue():
    """Create a red->yellow->green->blue LUT for continuous scalars."""
    ctf = vtkColorTransferFunction()
    # Define a perceptual sequence: red (hot) -> yellow -> green -> blue (cold)
    ctf.AddRGBPoint(0.0, 0.80, 0.10, 0.10)   # red
    ctf.AddRGBPoint(0.33, 0.98, 0.85, 0.20)  # yellow
    ctf.AddRGBPoint(0.66, 0.20, 0.70, 0.30)  # green-ish
    ctf.AddRGBPoint(1.0, 0.12, 0.30, 0.80)   # blue

    if vtkLookupTable is None:
        return ctf  # type: ignore

    # Sample the transfer function into a LUT for VTK mappers
    lut = vtkLookupTable()
    lut.SetNumberOfTableValues(256)
    lut.Build()
    for i in range(256):
        x = i / 255.0
        r, g, b = ctf.GetColor(x)
        lut.SetTableValue(i, r, g, b, 1.0)
    return lut


def css_gradient_from_colormap(lut_or_ctf, n: int = 32) -> str:
    """Build a CSS linear-gradient from a LUT/CTF for use as an HTML legend background."""
    if hasattr(lut_or_ctf, "GetNumberOfTableValues"):
        # Treat as LUT
        lut = lut_or_ctf
        n = min(max(8, n), getattr(lut, "GetNumberOfTableValues", lambda: n)())
        stops = []
        for i in range(n):
            r, g, b, *_ = lut.GetTableValue(int(i * (lut.GetNumberOfTableValues() - 1) / max(1, n - 1)))
            pct = int(100 * i / max(1, n - 1))
            stops.append(f"rgb({int(r*255)},{int(g*255)},{int(b*255)}) {pct}%")
        return f"linear-gradient(to top, {', '.join(stops)})"
    else:
        # Treat as CTF
        ctf = lut_or_ctf
        stops = []
        for i in range(n):
            x = i / max(1, n - 1)
            r, g, b = ctf.GetColor(x)
            pct = int(100 * i / max(1, n - 1))
            stops.append(f"rgb({int(r*255)},{int(g*255)},{int(b*255)}) {pct}%")
        return f"linear-gradient(to top, {', '.join(stops)})"
