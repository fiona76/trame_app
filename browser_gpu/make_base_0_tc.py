# -*- coding: utf-8 -*-
"""
Generate a thermal conductivity annotated VTP from base_0_material.vtp.

- Reads:  browser_gpu/data/base_0/base_0_material.vtp
- Writes: browser_gpu/data/base_0/base_0_tc.vtp

Rule: assign per-cell thermal conductivity by material label order of first appearance.
Default values (in order): [1, 5, 10, 50]

Usage:
    python make_base_0_tc.py

Optional CLI:
    python make_base_0_tc.py --in path/to/input.vtp --out path/to/output.vtp \
        --values 1 5 10 50
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, List, Tuple

import vtk
from vtkmodules.vtkCommonCore import vtkFloatArray, vtkStringArray
from vtkmodules.vtkCommonDataModel import vtkPolyData
from vtkmodules.vtkIOXML import (
    vtkXMLGenericDataObjectReader,
    vtkXMLPolyDataWriter,
)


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


def assign_thermal_conductivity(pd: vtkPolyData, values: List[float]) -> Tuple[vtkPolyData, List[Tuple[str, float]]]:
    """Create/replace a cell data float array named 'thermal_conductivity' based on material labels.

    Materials are assigned values by order of first appearance.
    Returns the dataset and the (label, value) mapping used.
    """
    labels, ordered = _extract_material_labels(pd)
    n_cells = pd.GetNumberOfCells()
    if n_cells == 0:
        raise RuntimeError("Dataset has no cells")
    if not ordered:
        raise RuntimeError("No material labels or ids found in cell data")

    # Build mapping label -> value by order
    if len(values) < len(ordered):
        # Extend with the last provided value
        extend_val = values[-1]
        vv = list(values) + [extend_val] * (len(ordered) - len(values))
    else:
        vv = list(values[: len(ordered)])
    mapping = list(zip(ordered, vv))
    table = {lab: val for lab, val in mapping}

    # Create/replace the cell data array
    out = vtkFloatArray()
    out.SetName("thermal_conductivity")
    out.SetNumberOfComponents(1)
    out.SetNumberOfTuples(n_cells)
    for i, lab in enumerate(labels):
        out.SetValue(i, float(table[lab]))

    cd = pd.GetCellData()
    if cd.GetArray("thermal_conductivity") is not None:
        cd.RemoveArray("thermal_conductivity")
    cd.AddArray(out)
    # Do not set active scalars by default; let the viewer choose
    return pd, mapping


def main():
    root = Path(__file__).parent.resolve()
    default_in = root / "data" / "base_0" / "base_0_material.vtp"
    default_out = root / "data" / "base_0" / "base_0_tc.vtp"

    ap = argparse.ArgumentParser(description="Generate base_0_tc.vtp with thermal_conductivity per material")
    ap.add_argument("--in", dest="in_path", default=str(default_in), help="Input .vtp with materials")
    ap.add_argument("--out", dest="out_path", default=str(default_out), help="Output .vtp path")
    ap.add_argument(
        "--values",
        dest="values",
        nargs="*",
        type=float,
        default=[1.0, 5.0, 50.0, 100.0],
        help="Thermal conductivities in order of first appearance",
    )
    args = ap.parse_args()

    in_path = Path(args.in_path)
    out_path = Path(args.out_path)

    if not in_path.is_file():
        raise FileNotFoundError(f"Input file not found: {in_path}")

    # Read dataset (generic reader)
    reader = vtkXMLGenericDataObjectReader()
    reader.SetFileName(str(in_path))
    reader.Update()
    ds = reader.GetOutput()
    if not isinstance(ds, vtkPolyData):
        raise TypeError(f"Expected vtkPolyData (.vtp); got: {type(ds).__name__}")

    ds, mapping = assign_thermal_conductivity(ds, args.values)

    # Write dataset
    writer = vtkXMLPolyDataWriter()
    writer.SetFileName(str(out_path))
    writer.SetInputData(ds)
    if writer.Write() == 0:
        raise RuntimeError(f"Failed to write: {out_path}")

    print("Wrote:", out_path)
    print("Mapping (label -> thermal_conductivity):")
    for lab, val in mapping:
        print(f"  {lab} -> {val}")


if __name__ == "__main__":
    main()

