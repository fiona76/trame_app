# Browser GPU app (VTK + trame)

This app now follows a clean separation of concerns:
- `app_ui.py`: UI only (Vuetify 3 + trame). Creates views and binds to data.
- `logic_main.py`: Logic and data helpers (IO, stubs for the 5 steps, colormap/material utils).
- `app.py`: Backward-compatibility shim that imports `app_ui.py`.

## Prerequisites
- Python 3.11+ (tested with 3.12)
- A modern browser with WebGL2 enabled

## Setup
```bash
python3 -m venv .venv_browser_gpu
source .venv_browser_gpu/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Run (local)
```bash
python app_ui.py
```
Or for backwards compatibility:
```bash
python app.py
```
Then open the URL printed in the terminal.

## Cloud Run / Docker
The Dockerfile is configured to start `app_ui.py` and bind to `${PORT}`.

## 5-step flow mapping
- Step 1: Design selection → `logic_main.build_design_options()` and file IO helpers
- Step 2: Update thermal conductivity per material → live edit + color, save on confirm
- Step 3: Modelization → `logic_main.run_modelization()` (stub)
- Step 4: Boundary conditions → `logic_main.normalize_boundary_conditions()`
- Step 5: Simulation → `logic_main.apply_temperature_profile()` + `logic_main.write_dataset()`

These stubs are ready for your future implementations without touching the UI.

## Step 2: Thermal conductivity editing
If the dataset contains a cell-data array named "Material" (or similar), the Step 2 panel shows a list of materials with an input box for thermal conductivity.
- Type a value and press Enter to apply it to all cells of that material. The 3D view updates immediately and colors by the `thermal_conductivity` cell array.
- Nothing is written to disk during editing. Click "Confirm & Continue" to overwrite the current Step 2 dataset file with the in-memory updates.

Notes:
- If no material labels are found, Step 2 shows a notice and no inputs.
- A `thermal_conductivity` per-cell float array is created on-the-fly if missing.
- The color legend updates to reflect the range of thermal conductivity values.

## Behavior notes
- When you open Step 3: the app automatically loads the modelized dataset for the selected design (e.g., `base_0_modelized.vtp`).
- When you open Step 4: a toggle lets you switch between External and Internal boundaries. The view updates instantly to show:
  - External → `base_0_boundary.vtp`
  - Internal → `base_0_boundary_internal.vtp`
