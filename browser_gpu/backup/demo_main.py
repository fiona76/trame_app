# -*- coding: utf-8 -*-
"""
Demo main module that encapsulates "design selection" for the trame demo.

New behavior:
- Do not generate demo VTU files.
- Assume files already exist under the provided data directory.
- Only list existing `base_1.vtu` and `base_2.vtu`.

Usage from app.py (same folder):
    from pathlib import Path
    import demo_main as demo

    DATA_DIR = Path(__file__).parent / "data"
    options, default_vtu = demo.build_design_options(DATA_DIR)

This file can be maintained independently without touching app.py.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Dict, Tuple

# No VTK imports here; we only list existing files


def build_design_options(data_dir: Path | str) -> Tuple[List[Dict[str, str]], str]:
    """Return selectable options and the default VTU path using existing files only.

    - options: list of {"title": file_name, "value": absolute_path}
    - default: absolute path to base_1.vtu if present; otherwise the first existing candidate

    Raises:
        FileNotFoundError: if neither base_1.vtu nor base_2.vtu exist in data_dir.
    """
    d = Path(data_dir)

    candidates = ["internal_mesh.vtp"]
    # candidates = ["base_1.vtu", "base_2.vtu"]
    options: List[Dict[str, str]] = []

    for name in candidates:
        p = d / name
        if p.is_file():
            options.append({"title": name, "value": str(p)})

    if not options:
        expected = ", ".join(candidates)
        raise FileNotFoundError(
            f"No demo VTU files found in {d}. Expected: {expected}"
        )

    # Prefer base_1.vtu as default if present; otherwise first existing
    default = next((o["value"] for o in options if o["title"] == "base_1.vtu"), options[0]["value"])
    return options, default


__all__ = [
    "build_design_options",
]
