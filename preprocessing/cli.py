"""
CLI entry-point helpers for the preprocessing stage.

Provides pick_input_file() — a file picker that opens a native Windows
dialog (tkinter) and falls back to a plain input() prompt if tkinter is
unavailable (headless / CI environments).
"""

import os

_SUPPORTED = {".lcc", ".ply", ".las", ".laz"}

_FILETYPES = [
    ("Point cloud files", "*.lcc *.ply *.las *.laz"),
    ("Gaussian Splatting", "*.lcc"),
    ("LiDAR", "*.ply *.las *.laz"),
    ("All files", "*.*"),
]


def _pick_via_dialog() -> str:
    """Open a native Windows file-picker dialog. Raises RuntimeError on failure."""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()          # hide the blank root window
    root.lift()              # bring above other windows
    root.focus_force()       # ensure it gets focus so dialog appears on top
    root.attributes("-topmost", True)

    path = filedialog.askopenfilename(
        title="Select point cloud file",
        filetypes=_FILETYPES,
    )
    root.destroy()

    if not path:
        raise RuntimeError("No file selected.")
    return path


def _pick_via_input() -> str:
    """Plain terminal prompt fallback."""
    supported = ", ".join(sorted(_SUPPORTED))
    print(f"\nSupported formats: {supported}")
    while True:
        path = input("Enter path to point cloud file: ").strip().strip('"').strip("'")
        if not path:
            print("  No path entered. Try again.")
            continue
        ext = os.path.splitext(path)[1].lower()
        if not os.path.exists(path):
            print(f"  File not found: {path}")
            continue
        if ext not in _SUPPORTED:
            print(f"  Unsupported format '{ext}'. Supported: {supported}")
            continue
        return path


def pick_input_file() -> str:
    """
    Prompt the user to pick a raw point cloud file.

    Tries to open a native Windows file-picker dialog (tkinter).
    Falls back to a plain input() prompt if tkinter is unavailable.

    Returns
    -------
    str
        Absolute path to the selected file (validated: exists + supported extension).

    Raises
    ------
    SystemExit
        If the user cancels the dialog or presses Ctrl+C.
    """
    try:
        path = _pick_via_dialog()
    except Exception:
        path = _pick_via_input()

    # Normalise to OS path separators and verify
    path = os.path.normpath(path)
    ext = os.path.splitext(path)[1].lower()

    if not os.path.exists(path):
        print(f"\n  ERROR: File not found: {path}")
        raise SystemExit(1)

    if ext not in _SUPPORTED:
        supported = ", ".join(sorted(_SUPPORTED))
        print(f"\n  ERROR: Unsupported format '{ext}'. Supported: {supported}")
        raise SystemExit(1)

    return path
