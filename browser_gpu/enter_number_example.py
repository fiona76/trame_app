# app_tc_editor.py
# Trame app to view a VTP and interactively edit per-material "thermal_conductivity"
# coloring, then save to base_0_tc.vtp on confirmation.

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, List, Tuple, Dict

# --- VTK imports
import vtk
from vtkmodules.vtkCommonCore import vtkFloatArray, vtkStringArray
from vtkmodules.vtkCommonDataModel import vtkPolyData
from vtkmodules.vtkRenderingCore import (
    vtkActor,
    vtkPolyDataMapper,
    vtkRenderWindow,
    vtkRenderer,
)
from vtkmodules.vtkFiltersCore import vtkTriangleFilter
from vtkmodules.vtkIOXML import (
    vtkXMLGenericDataObjectReader,
    vtkXMLPolyDataReader,
    vtkXMLPolyDataWriter,
)

# --- trame imports
from trame.app import get_server
from trame.ui.vuetify3 import SinglePageLayout
from trame.widgets import vtk as vtkw, vuetify3 as v
from trame.widgets import html as w_html


# --------------------------------------------------------------------------------------
# Helpers copied/adapted from your script
# --------------------------------------------------------------------------------------
def _ordered_unique(seq: Iterable[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for s in seq:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _extract_material_labels(pd: vtkPolyData) -> Tuple[List[str], List[str]]:
    """Return (labels_per_cell, ordered_unique_labels).

    Accepts either a cell vtkStringArray with names or a numeric id array coerced to str.
    """
    cd = pd.GetCellData()
    n_cells = pd.GetNumberOfCells()
    # Try common string arrays first
    name_candidates = [
        "Material", "MaterialName", "material", "materials", "Name", "Names",
    ]
    id_candidates = [
        "MaterialId", "MaterialID", "material_id", "mat_id", "RegionId", "RegionID",
    ]

    # string labels
    for n in name_candidates:
        arr = cd.GetAbstractArray(n)
        if arr and isinstance(arr, vtkStringArray) and arr.GetNumberOfTuples() == n_cells:
            labels = [arr.GetValue(i) for i in range(n_cells)]
            return labels, _ordered_unique(labels)

    # numeric ids -> string labels
    for n in id_candidates:
        arr = cd.GetAbstractArray(n)
        if arr and arr.GetNumberOfTuples() == n_cells:
            labels: List[str] = []
            try:
                for i in range(n_cells):
                    labels.append(str(arr.GetTuple1(i)))
            except Exception:
                for i in range(n_cells):
                    labels.append(str(arr.GetValue(i)))
            return labels, _ordered_unique(labels)

    return [], []


def assign_thermal_conductivity(
    pd: vtkPolyData, values_by_label: Dict[str, float]
) -> vtkPolyData:
    """Create/replace a cell data float array named 'thermal_conductivity' based on material labels."""
    labels, ordered = _extract_material_labels(pd)
    n_cells = pd.GetNumberOfCells()
    if n_cells == 0:
        raise RuntimeError("Dataset has no cells")
    if not ordered:
        raise RuntimeError("No material labels or ids found in cell data")

    # Fallback: if any label missing, use last provided value or 1.0
    fallback = (list(values_by_label.values()) or [1.0])[-1]

    out = vtkFloatArray()
    out.SetName("thermal_conductivity")
    out.SetNumberOfComponents(1)
    out.SetNumberOfTuples(n_cells)

    for i, lab in enumerate(labels):
        out.SetValue(i, float(values_by_label.get(lab, fallback)))

    cd = pd.GetCellData()
    if cd.GetArray("thermal_conductivity") is not None:
        cd.RemoveArray("thermal_conductivity")
    cd.AddArray(out)
    return pd


def read_polydata(path: Path) -> vtkPolyData:
    reader = vtkXMLGenericDataObjectReader()
    reader.SetFileName(str(path))
    reader.Update()
    ds = reader.GetOutput()
    if not isinstance(ds, vtkPolyData):
        raise TypeError(f"Expected vtkPolyData (.vtp); got: {type(ds).__name__}")
    return ds


def try_read_tc_array(pd: vtkPolyData) -> Dict[str, float] | None:
    """If the dataset has 'thermal_conductivity', try to infer label->value mapping."""
    labels, ordered = _extract_material_labels(pd)
    arr = pd.GetCellData().GetArray("thermal_conductivity")
    if not ordered or arr is None:
        return None
    # For each label, take the first value encountered in the cells
    first_val = {}
    for i, lab in enumerate(labels):
        if lab not in first_val:
            first_val[lab] = float(arr.GetTuple1(i))
        if len(first_val) == len(ordered):
            break
    return first_val


# --------------------------------------------------------------------------------------
# App configuration (paths and defaults)
# --------------------------------------------------------------------------------------
ROOT = Path(__file__).parent.resolve()
DATA_DIR = ROOT / "data" / "base_0"
IN_MATERIAL = DATA_DIR / "base_0_material.vtp"
OUT_TC = DATA_DIR / "base_0_tc.vtp"

DEFAULT_VALUES = [1.0, 5.0, 50.0, 100.0]  # used only when no tc file exists yet


# --------------------------------------------------------------------------------------
# Build VTK pipeline once; update scalars when user applies changes
# --------------------------------------------------------------------------------------
renderer = vtkRenderer()
renderer.SetBackground(0.08, 0.08, 0.1)
render_window = vtkRenderWindow()
render_window.AddRenderer(renderer)

actor = vtkActor()
mapper = vtkPolyDataMapper()
mapper.SetScalarModeToUseCellFieldData()
mapper.SetColorModeToMapScalars()
mapper.SetScalarVisibility(True)
mapper.SelectColorArray("thermal_conductivity")
actor.SetMapper(mapper)
renderer.AddActor(actor)

# Optional triangle filter to ensure good rendering for polygonal cells
tri_filter = vtkTriangleFilter()

# Colorbar
scalar_bar = vtk.vtkScalarBarActor()
scalar_bar.SetTitle("thermal conductivity")
scalar_bar.SetNumberOfLabels(5)
# renderer.AddActor2D(scalar_bar)  # deprecated in VTK 9.5+
renderer.AddViewProp(scalar_bar)


def load_initial_dataset():
    """Load base_0_tc if present; otherwise load base_0_material and seed defaults."""
    if OUT_TC.exists():
        pd = read_polydata(OUT_TC)
    else:
        pd = read_polydata(IN_MATERIAL)
    # ensure triangleized
    tri_filter.SetInputData(pd)
    tri_filter.Update()
    pd = tri_filter.GetOutput()

    # Determine materials
    _, ordered = _extract_material_labels(pd)
    if not ordered:
        raise RuntimeError("Could not find material labels/ids in input file.")

    # Determine initial values
    tc_map = try_read_tc_array(pd)
    if tc_map is None:
        # Seed defaults in order of first appearance, extending with last value if needed
        values = list(DEFAULT_VALUES)
        if len(values) < len(ordered):
            values += [values[-1]] * (len(ordered) - len(values))
        tc_map = {lab: float(val) for lab, val in zip(ordered, values)}

    # Ensure the dataset has the array we will color by
    assign_thermal_conductivity(pd, tc_map)

    # Push to mapper and colorbar
    mapper.SetInputData(pd)
    mapper.Update()

    rng = pd.GetCellData().GetArray("thermal_conductivity").GetRange()
    mapper.SetScalarRange(*rng)
    scalar_bar.SetLookupTable(mapper.GetLookupTable())
    return pd, ordered, tc_map


DATASET, MATERIALS_ORDER, TC_MAP = load_initial_dataset()
renderer.ResetCamera()


# --------------------------------------------------------------------------------------
# trame UI & callbacks
# --------------------------------------------------------------------------------------
server = get_server(client_type="vue3")
state, ctrl = server.state, server.controller

# Expose paths and materials in UI state
state.in_material_path = str(IN_MATERIAL)
state.out_tc_path = str(OUT_TC)
state.materials = MATERIALS_ORDER
# Keep values in a parallel list aligned with materials for simple reactivity
state.tc_values = [float(TC_MAP[m]) for m in state.materials]
state.status = "Ready."


def _values_dict_from_state() -> Dict[str, float]:
    return {lab: float(val) for lab, val in zip(state.materials, state.tc_values)}


@ctrl.trigger("apply_one")
def apply_one(idx: int):
    """Apply a single field change and re-color."""
    try:
        vals = _values_dict_from_state()
        pd = mapper.GetInput()
        assign_thermal_conductivity(pd, vals)
        pd.GetCellData().GetArray("thermal_conductivity").Modified()
        mapper.Update()
        # update ranges/legend
        rng = pd.GetCellData().GetArray("thermal_conductivity").GetRange()
        mapper.SetScalarRange(*rng)
        ctrl.view_update()
        state.status = f"Applied {state.materials[idx]} = {state.tc_values[idx]}"
    except Exception as e:
        state.status = f"Apply failed: {e}"


@ctrl.trigger("apply_all")
def apply_all():
    """Apply all fields at once."""
    try:
        vals = _values_dict_from_state()
        pd = mapper.GetInput()
        assign_thermal_conductivity(pd, vals)
        pd.GetCellData().GetArray("thermal_conductivity").Modified()
        mapper.Update()
        rng = pd.GetCellData().GetArray("thermal_conductivity").GetRange()
        mapper.SetScalarRange(*rng)
        ctrl.view_update()
        state.status = "Applied all values."
    except Exception as e:
        state.status = f"Apply all failed: {e}"


@ctrl.trigger("confirm_save")
def confirm_save():
    """Write/overwrite base_0_tc.vtp."""
    try:
        out_path = Path(state.out_tc_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        writer = vtkXMLPolyDataWriter()
        writer.SetFileName(str(out_path))
        writer.SetInputData(mapper.GetInput())
        if writer.Write() == 0:
            raise RuntimeError("VTK writer returned failure.")
        state.status = f"Saved: {out_path}"
    except Exception as e:
        state.status = f"Save failed: {e}"


# --- UI ---
with SinglePageLayout(server) as layout:
    layout.title.set_text("Thermal Conductivity Editor")

    with layout.toolbar:
        v.VSpacer()
        v.VBtn("Apply All", color="primary", click=ctrl.apply_all, variant="flat")
        v.VBtn("Confirm & Save", color="success", click=ctrl.confirm_save, variant="flat")
    with layout.content:
        with v.VContainer(fluid=True, classes="pa-0 fill-height"):
            with v.VRow(classes="fill-height ma-0"):
                # Left: VTK view
                with v.VCol(cols=8, classes="pa-0"):
                    view = vtkw.VtkRemoteView(render_window, ref="view")
                    ctrl.view_update = view.update
                # Right: Controls
                with v.VCol(cols=4, classes="pa-4"):
                    w_html.Div("Step 1: Geometry", classes="text-subtitle-1 font-weight-bold")
                    v.VTextField(
                        v_model=("in_material_path",),
                        label="Input material .vtp",
                        readonly=True,
                        density="compact",
                        variant="outlined",
                        prepend_icon="mdi-file",
                    )
                    v.VTextField(
                        v_model=("out_tc_path",),
                        label="Output .vtp (will overwrite on save)",
                        density="compact",
                        variant="outlined",
                        prepend_icon="mdi-content-save",
                    )
                    v.VDivider(classes="my-3")
                    w_html.Div("Step 2: Update Design Parameters", classes="text-subtitle-1 font-weight-bold")
                    w_html.Div("Type to edit each material's thermal conductivity. Press Apply to update view.", classes="text-body-2 text-medium-emphasis")
                    with v.VRow(classes="mt-2", dense=True):
                        v.VCol("Material", cols=5, classes="text-caption font-weight-bold")
                        v.VCol("Thermal conductivity", cols=5, classes="text-caption font-weight-bold")
                        v.VCol("", cols=2)
                    # Dynamic list of rows
                    with v.VContainer(fluid=True, classes="pa-0"):
                        for i, lab in enumerate(MATERIALS_ORDER):
                            with v.VRow(dense=True, classes="align-center"):
                                v.VCol(lab, cols=5, classes="text-body-2")
                                with v.VCol(cols=5):
                                    v.VTextField(
                                        v_model=(f"tc_values[{i}]",),
                                        type="number",
                                        density="compact",
                                        variant="outlined",
                                        hide_details=True,
                                    )
                                with v.VCol(cols=2):
                                    v.VBtn(
                                        "Apply",
                                        density="compact",
                                        color="primary",
                                        variant="tonal",
                                        click=(ctrl.apply_one, [i]),
                                    )
                    v.VDivider(classes="my-3")
                    v.VAlert(
                        ("status",),
                        type="info",
                        variant="tonal",
                        border="start",
                        prominent=True,
                    )

    # Auto-render once UI is ready
    @layout.on_ready
    def _ready(**_):
        ctrl.view_update()


if __name__ == "__main__":
    # Ensure data folder exists (in case someone runs outside your tree)
    if not IN_MATERIAL.exists() and not OUT_TC.exists():
        raise FileNotFoundError(
            f"Could not find input file:\n  {IN_MATERIAL}\n"
            f"(or an existing {OUT_TC})."
        )
    server.start()
