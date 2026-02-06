# -*- coding: utf-8 -*-
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Tuple

import vtk
from vtkmodules.vtkCommonCore import vtkFloatArray, vtkStringArray
from vtkmodules.vtkCommonDataModel import vtkPolyData
from vtkmodules.vtkIOXML import vtkXMLGenericDataObjectReader, vtkXMLPolyDataWriter
from vtkmodules.vtkRenderingCore import (
    vtkActor,
    vtkPolyDataMapper,
    vtkRenderer,
    vtkRenderWindow,
)

from trame.app import get_server
from trame.ui.vuetify3 import VAppLayout
from trame.widgets import vuetify3 as v3, vtk as vtkw, html

# -------- Paths ----------
IN_PATH = Path("/home/fiona-wang/Documents/trame_app/browser_gpu/data/base_0/base_0_tc.vtp")
OUT_PATH = IN_PATH  # overwrite same file on confirm
# ------------------------


def _ordered_unique(seq: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for s in seq:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _extract_material_labels(pd: vtkPolyData) -> Tuple[List[str], List[str]]:
    cd = pd.GetCellData()
    n_cells = pd.GetNumberOfCells()
    name_candidates = ["Material", "MaterialName", "material", "materials", "Name", "Names"]
    id_candidates = ["MaterialId", "MaterialID", "material_id", "mat_id", "RegionId", "RegionID"]

    # String labels
    for n in name_candidates:
        arr = cd.GetAbstractArray(n)
        if arr and isinstance(arr, vtkStringArray) and arr.GetNumberOfTuples() == n_cells:
            labels = [arr.GetValue(i) for i in range(n_cells)]
            return labels, _ordered_unique(labels)

    # Numeric ids -> strings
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


def _ensure_tc_array(pd: vtkPolyData, label_to_value: Dict[str, float]) -> None:
    labels_per_cell, _ = _extract_material_labels(pd)
    if not labels_per_cell:
        raise RuntimeError("No material labels/ids found in cell data")

    n_cells = pd.GetNumberOfCells()
    if n_cells == 0:
        raise RuntimeError("Dataset has no cells")

    arr = vtkFloatArray()
    arr.SetName("thermal_conductivity")
    arr.SetNumberOfComponents(1)
    arr.SetNumberOfTuples(n_cells)
    for i, lab in enumerate(labels_per_cell):
        arr.SetValue(i, float(label_to_value[lab]))

    cd = pd.GetCellData()
    if cd.GetArray("thermal_conductivity") is not None:
        cd.RemoveArray("thermal_conductivity")
    cd.AddArray(arr)


def _safe_key(label: str) -> str:
    # top-level state keys must be simple strings
    key = re.sub(r"[^0-9a-zA-Z_]", "_", label)
    if not re.match(r"^[A-Za-z_]", key):
        key = f"v_{key}"
    return f"tc_{key}"


# ----------------- load dataset -----------------
if not IN_PATH.is_file():
    raise FileNotFoundError(f"Input VTP not found: {IN_PATH}")

reader = vtkXMLGenericDataObjectReader()
reader.SetFileName(str(IN_PATH))
reader.Update()
ds = reader.GetOutput()
if not isinstance(ds, vtkPolyData):
    raise TypeError(f"Expected vtkPolyData; got: {type(ds).__name__}")

labels_per_cell, ordered_labels = _extract_material_labels(ds)
if not ordered_labels:
    raise RuntimeError("Could not find material labels/ids in the file.")

# Recover mapping from existing tc array if present
tc_arr = ds.GetCellData().GetArray("thermal_conductivity")
if tc_arr and tc_arr.GetNumberOfTuples() == ds.GetNumberOfCells():
    acc: Dict[str, float] = {}
    for i, lab in enumerate(labels_per_cell):
        if lab not in acc:
            acc[lab] = float(tc_arr.GetTuple1(i))
    label_to_value = {lab: acc.get(lab, 1.0) for lab in ordered_labels}
else:
    default_values = [1.0, 5.0, 50.0, 100.0]
    while len(default_values) < len(ordered_labels):
        default_values.append(default_values[-1])
    label_to_value = {lab: float(default_values[i]) for i, lab in enumerate(ordered_labels)}
    _ensure_tc_array(ds, label_to_value)

# --------------- VTK pipeline -------------------
mapper = vtkPolyDataMapper()
mapper.SetInputData(ds)
mapper.SetScalarModeToUseCellFieldData()
mapper.SelectColorArray("thermal_conductivity")
mapper.SetColorModeToMapScalars()
mapper.SetScalarVisibility(True)
mapper.SetScalarRange(min(label_to_value.values()), max(label_to_value.values()))

actor = vtkActor()
actor.SetMapper(mapper)

renderer = vtkRenderer()
renderer.AddActor(actor)
renderer.SetBackground(1, 1, 1)  # white bg
renderer.ResetCamera()

ren_win = vtkRenderWindow()
ren_win.AddRenderer(renderer)
ren_win.SetSize(1200, 700)

# ---------------- Trame app ---------------------
server = get_server(client_type="vue3")
state, ctrl = server.state, server.controller

# Top-level keys per material (← important change)
state.material_labels = ordered_labels
state.material_keys = {lab: _safe_key(lab) for lab in ordered_labels}

# Initialize the top-level state values
for lab in ordered_labels:
    key = state.material_keys[lab]
    state.setdefault(key, f"{label_to_value[lab]}")  # strings for safer editing

state.status_msg = ""

print("[init] material labels:", state.material_labels)
print("[init] keys:", state.material_keys)
print("[init] initial values:", {k: state[k] for k in state.material_keys.values()})


def print_values():
    snap = {lab: state[state.material_keys[lab]] for lab in state.material_labels}
    print("[debug] current values:", snap)


def apply_values():
    incoming = {lab: state[state.material_keys[lab]] for lab in state.material_labels}
    print("[apply] incoming:", incoming)

    for lab in state.material_labels:
        key = state.material_keys[lab]
        try:
            val = float(state[key])
        except Exception:
            state.status_msg = f"Invalid number for '{lab}'"
            print(f"[apply] parse error for {lab}:", state[key])
            return
        label_to_value[lab] = val

    _ensure_tc_array(ds, label_to_value)
    vmin, vmax = min(label_to_value.values()), max(label_to_value.values())
    if vmin == vmax:
        vmax = vmin + 1e-6
    mapper.SetScalarRange(vmin, vmax)

    ds.Modified()
    mapper.Modified()

    ctrl.view_update()
    state.status_msg = "Applied ✓ (viewer updated)"
    print("[apply] applied mapping:", dict(label_to_value))


def confirm_and_write():
    apply_values()
    writer = vtkXMLPolyDataWriter()
    writer.SetFileName(str(OUT_PATH))
    writer.SetInputData(ds)
    ok = writer.Write() != 0
    state.status_msg = f"Wrote: {OUT_PATH}" if ok else f"Failed to write: {OUT_PATH}"
    print("[confirm] write", "OK" if ok else "FAILED", "->", OUT_PATH)


ctrl.apply_values = apply_values
ctrl.confirm_write = confirm_and_write
ctrl.print_values = print_values

with VAppLayout(server, fluid=True) as layout:
    # Top bar
    with v3.VAppBar(density="comfortable", flat=True, color="white"):
        v3.VAppBarTitle("Thermal Conductivity Annotator (Trame + VTK)")
        html.Div("Step 2: Update Design Parameters", classes="text-body-2 ml-6")
        v3.VSpacer()
        v3.VBtn("Print values", variant="text", click=ctrl.print_values, class_="mr-2")
        v3.VBtn("Apply", color="primary", variant="flat", click=ctrl.apply_values, class_="mr-2")
        v3.VBtn("Confirm & Overwrite", color="success", variant="flat", click=ctrl.confirm_write)

    # Main content
    with v3.VContainer(fluid=True, classes="pa-4"):
        with v3.VRow():
            # Left: client-side view (vtk.js)
            with v3.VCol(cols=8):
                view = vtkw.VtkLocalView(ren_win, ref="view")
                ctrl.view_update = view.update
                v3.VCardText(
                    "Rotate: left-drag • Pan: right-drag • Zoom: wheel",
                    classes="mt-2 text-medium-emphasis",
                )

            # Right: controls
            with v3.VCol(cols=4):
                with v3.VCard(classes="mb-4"):
                    v3.VCardTitle("Thermal conductivity (W/m·K)")
                    v3.VDivider()
                    v3.VCardText("Edit values then click Apply to update the colors.")

                with v3.VRow():
                    for lab in state.material_labels:
                        key = state.material_keys[lab]
                        with v3.VCol(cols=12, classes="pb-1"):
                            v3.VTextField(
                                v_model=(key,),           # <-- top-level reactive key
                                label=f"{lab}",
                                type="text",
                                inputmode="decimal",
                                density="comfortable",
                                variant="outlined",
                                hide_details=True,
                                suffix="W/m·K",
                                # change=ctrl.apply_values,  # uncomment if you want apply on Enter/blur
                            )
                            v3.VBtn(
                                "APPLY",
                                size="small",
                                variant="text",
                                class_="ml-2",
                                click=ctrl.apply_values,
                            )

                v3.VDivider(classes="my-2")
                v3.VAlert(
                    ("status_msg",),
                    type=("info",),
                    variant=("tonal",),
                    density=("compact",),
                    border=("start",),
                    class_="mt-2",
                )

if __name__ == "__main__":
    server.start()
