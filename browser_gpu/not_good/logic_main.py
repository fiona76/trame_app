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

# --- Step 2 default value (random once per session) ---
import random
DEFAULT_THERMAL_CONDUCTIVITY: float = float(random.randint(1, 50))


# ------------------------------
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
            d / "base_2.vtu",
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
      X_boundary, X_modelized, X_boundary_internal, X_material, X (fallback)
    We try .vtp then .vtu for each base name.
    """
    d = Path(design_dir)
    base = d.name
    candidates: List[Path] = []
    for stem in (f"{base}_boundary", f"{base}_modelized", f"{base}_boundary_internal", f"{base}_material", base):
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
      X_material, X_modelized, X_boundary, X_boundary_internal, X (fallback)
    """
    d = Path(design_dir)
    base = d.name
    candidates: List[Path] = []
    for stem in (f"{base}_material", f"{base}_modelized", f"{base}_boundary", f"{base}_boundary_internal", base):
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
                if arr:
                    return arr, n
            except Exception:
                pass
        return None, None
    name_arr, name_key = _get(["Material", "MaterialName", "material", "materials", "Name", "Names"])
    id_arr, id_key = _get(["MaterialId", "MaterialID", "material_id", "mat_id", "RegionId", "RegionID"])
    return (name_arr, name_key), (id_arr, id_key)


def ensure_material_string_array(ds: vtkUnstructuredGrid | vtkPolyData, target_name: str = "Material") -> vtkStringArray | None:
    """Ensure there is a vtkStringArray of materials on cell data; create from id array if needed."""
    if ds is None:
        return None
    (name_arr, _), (id_arr, _) = _find_material_arrays(ds)
    cd = ds.GetCellData()
    n_cells = ds.GetNumberOfCells() if ds else 0
    if name_arr and isinstance(name_arr, vtkStringArray):
        return name_arr  # already present
    if not id_arr or n_cells == 0:
        return None
    # Create a string array from ids
    out = vtkStringArray()
    out.SetName(target_name)
    out.SetNumberOfComponents(1)
    out.SetNumberOfTuples(n_cells)
    try:
        for i in range(n_cells):
            out.SetValue(i, str(id_arr.GetTuple1(i)))
    except Exception:
        for i in range(n_cells):
            out.SetValue(i, str(id_arr.GetValue(i)))
    # Remove any existing string array with the same name
    try:
        if cd.GetArray(target_name):
            cd.RemoveArray(target_name)
    except Exception:
        pass
    cd.AddArray(out)
    return out


def extract_material_labels_and_counts(
    ds: vtkUnstructuredGrid | vtkPolyData,
) -> Tuple[List[str], Dict[str, int]]:
    """Return ordered unique material labels and their cell counts. Ensures a string array exists when possible."""
    if ds is None:
        return [], {}
    cd = ds.GetCellData()
    n_cells = ds.GetNumberOfCells() if ds else 0
    if not cd or n_cells == 0:
        return [], {}

    (name_arr, _), (id_arr, _) = _find_material_arrays(ds)
    labels: List[str] = []
    if name_arr and isinstance(name_arr, vtkStringArray):
        labels = [name_arr.GetValue(i) for i in range(n_cells)]
    elif id_arr:
        try:
            labels = [str(id_arr.GetTuple1(i)) for i in range(n_cells)]
        except Exception:
            labels = [str(id_arr.GetValue(i)) for i in range(n_cells)]
    else:
        return [], {}

    # ensure editable string array exists for future updates
    ensure_material_string_array(ds)

    ordered: List[str] = []
    seen = set()
    counts: Dict[str, int] = {}
    for lab in labels:
        if lab not in seen:
            seen.add(lab)
            ordered.append(lab)
        counts[lab] = counts.get(lab, 0) + 1
    return ordered, counts


def update_material_label(
    ds: vtkUnstructuredGrid | vtkPolyData,
    old_label: str,
    new_label: str,
) -> bool:
    """Rename a material label in-place on a string cell array; refresh colors. Returns True if change applied."""
    if ds is None or old_label is None:
        return False
    new_label = (new_label or "").strip()
    if new_label == "":
        return False
    arr = ensure_material_string_array(ds)
    if arr is None:
        return False
    n = arr.GetNumberOfTuples()
    changed = False
    for i in range(n):
        if arr.GetValue(i) == old_label:
            arr.SetValue(i, new_label)
            changed = True
    if changed:
        # Rebuild colors to reflect new label ordering
        detect_and_assign_material_colors(ds)
    return changed


# ------------------------------
# Step 2 - Thermal conductivity utilities
# ------------------------------

def compute_safe_range(vmin: float, vmax: float, pad: float = 1.0) -> Tuple[float, float]:
    """Return a non-degenerate range; when vmin==vmax, pad around it."""
    try:
        a = float(vmin); b = float(vmax)
    except Exception:
        return vmin, vmax
    if b > a:
        return a, b
    if b < a:
        return b, a
    # equal
    return a - pad * 0.5, b + pad * 0.5


def build_default_conductivity_mapping(ds: vtkUnstructuredGrid | vtkPolyData, default_value: Optional[float] = None) -> Dict[str, float]:
    """Create a mapping from each material label to a conductivity value (all default)."""
    if default_value is None:
        default_value = DEFAULT_THERMAL_CONDUCTIVITY
    ordered, _ = extract_material_labels_and_counts(ds)
    return {lab: float(default_value) for lab in ordered}


def apply_material_conductivity(
    ds: vtkUnstructuredGrid | vtkPolyData,
    mapping: Dict[str, float],
    array_name: str = "ThermalConductivity",
) -> vtkUnstructuredGrid | vtkPolyData:
    """Attach/update a per-cell float array of thermal conductivity based on material labels.

    - mapping: dict[label -> value]
    - array_name: name of the cell data array to write
    """
    if ds is None:
        return ds
    cd = ds.GetCellData()
    n_cells = ds.GetNumberOfCells() if ds else 0
    if not cd or n_cells == 0:
        return ds

    m_arr = ensure_material_string_array(ds)
    if m_arr is None:
        return ds

    arr = vtkFloatArray()
    arr.SetName(array_name)
    arr.SetNumberOfComponents(1)
    arr.SetNumberOfTuples(n_cells)

    # Use default mapping fallbacks if label not present
    fallback = DEFAULT_THERMAL_CONDUCTIVITY
    for i in range(n_cells):
        label = m_arr.GetValue(i)
        val = float(mapping.get(label, fallback))
        arr.SetValue(i, val)

    # Replace any existing array of same name
    try:
        if cd.GetArray(array_name):
            cd.RemoveArray(array_name)
    except Exception:
        pass
    cd.AddArray(arr)
    try:
        cd.SetActiveScalars(array_name)
    except Exception:
        pass
    return ds


def apply_default_conductivity(
    ds: vtkUnstructuredGrid | vtkPolyData,
    default_value: Optional[float] = None,
    array_name: str = "ThermalConductivity",
) -> Tuple[vtkUnstructuredGrid | vtkPolyData, float]:
    """Convenience: fill array_name with a single default value across all materials.

    Returns (dataset, used_default_value).
    """
    if default_value is None:
        default_value = DEFAULT_THERMAL_CONDUCTIVITY
    mapping = build_default_conductivity_mapping(ds, default_value)
    ds = apply_material_conductivity(ds, mapping, array_name=array_name)
    return ds, float(default_value)


# ------------------------------
# Colormap helpers (shared by UI)
# ------------------------------

def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def make_lut_blue_white_red(n: int = 256):
    blue = (59 / 255.0, 76 / 255.0, 192 / 255.0)
    white = (221 / 255.0, 221 / 255.0, 221 / 255.0)
    red = (180 / 255.0, 4 / 255.0, 38 / 255.0)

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


def make_lut_red_yellow_green_blue(n: int = 256):
    red = (1.0, 0.0, 0.0)
    yellow = (1.0, 1.0, 0.0)
    green = (0.0, 1.0, 0.0)
    blue = (0.0, 0.0, 1.0)

    if vtkLookupTable is not None:
        lut = vtkLookupTable()
        lut.SetNumberOfTableValues(n)
        lut.Build()
        for i in range(n):
            t = i / (n - 1)
            if t < 1 / 3:
                u = t / (1 / 3)
                r = _lerp(red[0], yellow[0], u)
                g = _lerp(red[1], yellow[1], u)
                b = _lerp(red[2], yellow[2], u)
            elif t < 2 / 3:
                u = (t - 1 / 3) / (1 / 3)
                r = _lerp(yellow[0], green[0], u)
                g = _lerp(yellow[1], green[1], u)
                b = _lerp(yellow[2], green[2], u)
            else:
                u = (t - 2 / 3) / (1 / 3)
                r = _lerp(green[0], blue[0], u)
                g = _lerp(green[1], blue[1], u)
                b = _lerp(green[2], blue[2], u)
            lut.SetTableValue(i, r, g, b, 1.0)
        return lut

    ctf = vtkColorTransferFunction()
    ctf.RemoveAllPoints()
    ctf.AddRGBPoint(0.00, *red)
    ctf.AddRGBPoint(0.33, *yellow)
    ctf.AddRGBPoint(0.66, *green)
    ctf.AddRGBPoint(1.00, *blue)
    return ctf


def sample_rgb_from_colormap(cmap, n: int = 32) -> List[str]:
    colors: List[str] = []
    for i in range(n):
        t = i / (n - 1)
        try:
            if hasattr(cmap, "GetTableValue"):
                r, g, b, a = cmap.GetTableValue(int(t * (cmap.GetNumberOfTableValues() - 1)))
            else:
                r, g, b = cmap.GetColor(t)
        except Exception:
            r = g = b = t
        colors.append(f"rgb({int(r*255)}, {int(g*255)}, {int(b*255)})")
    return colors


def css_gradient_from_colormap(cmap, n: int = 32) -> str:
    stops = sample_rgb_from_colormap(cmap, n)
    parts = []
    for i, rgb in enumerate(stops):
        pct = int(i * 100 / (len(stops) - 1))
        parts.append(f"{rgb} {pct}%")
    return "linear-gradient(to top, " + ", ".join(parts) + ")"


__all__ = [
    # Step 1
    "build_design_options",
    "get_step1_path",
    "get_step2_path",
    "read_dataset",
    # Step 2 stubs
    "update_design_parameters",
    # Step 3 stubs
    "run_modelization",
    # Step 4 helpers
    "normalize_boundary_conditions",
    # Step 5
    "apply_temperature_profile",
    "write_dataset",
    # Materials & colors
    "detect_and_assign_material_colors",
    "ensure_material_string_array",
    "extract_material_labels_and_counts",
    "update_material_label",
    # Step 2 conductivity utilities
    "DEFAULT_THERMAL_CONDUCTIVITY",
    "compute_safe_range",
    "build_default_conductivity_mapping",
    "apply_material_conductivity",
    "apply_default_conductivity",
    # Colormaps
    "make_lut_blue_white_red",
    "make_lut_red_yellow_green_blue",
    "sample_rgb_from_colormap",
    "css_gradient_from_colormap",
]
