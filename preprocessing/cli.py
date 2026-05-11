"""
CLI entry-point helpers for the preprocessing stage.

Provides pick_input_file() — a file picker that opens a native Windows
dialog (tkinter) and falls back to a plain input() prompt if tkinter is
unavailable (headless / CI environments).
"""

import os

_SUPPORTED_RAW = {".lcc", ".ply", ".las", ".laz"}
_SUPPORTED_PREPROCESSED = {".ply"}

_FILETYPES_RAW = [
    ("Point cloud files", "*.lcc *.ply *.las *.laz"),
    ("Gaussian Splatting", "*.lcc"),
    ("LiDAR", "*.ply *.las *.laz"),
    ("All files", "*.*"),
]

_FILETYPES_PREPROCESSED = [
    ("Preprocessed cloud", "*_preprocessed.ply"),
    ("PLY files", "*.ply"),
    ("All files", "*.*"),
]


def _pick_via_dialog(title: str, filetypes: list) -> str:
    """Open a native Windows file-picker dialog. Raises RuntimeError on failure."""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()          # hide the blank root window
    root.lift()              # bring above other windows
    root.focus_force()       # ensure it gets focus so dialog appears on top
    root.attributes("-topmost", True)

    path = filedialog.askopenfilename(
        title=title,
        filetypes=filetypes,
    )
    root.destroy()

    if not path:
        raise RuntimeError("No file selected.")
    return path


def _pick_via_input(supported: set, prompt: str) -> str:
    """Plain terminal prompt fallback."""
    supported_str = ", ".join(sorted(supported))
    print(f"\nSupported formats: {supported_str}")
    while True:
        path = input(f"{prompt}: ").strip().strip('"').strip("'")
        if not path:
            print("  No path entered. Try again.")
            continue
        ext = os.path.splitext(path)[1].lower()
        if not os.path.exists(path):
            print(f"  File not found: {path}")
            continue
        if ext not in supported:
            print(f"  Unsupported format '{ext}'. Supported: {supported_str}")
            continue
        return path


def _pick_file(title: str, filetypes: list, supported: set, input_prompt: str) -> str:
    """Shared picker: tries tkinter dialog, falls back to input() prompt."""
    try:
        path = _pick_via_dialog(title, filetypes)
    except Exception:
        path = _pick_via_input(supported, input_prompt)

    path = os.path.normpath(path)
    ext = os.path.splitext(path)[1].lower()

    if not os.path.exists(path):
        print(f"\n  ERROR: File not found: {path}")
        raise SystemExit(1)

    if ext not in supported:
        supported_str = ", ".join(sorted(supported))
        print(f"\n  ERROR: Unsupported format '{ext}'. Supported: {supported_str}")
        raise SystemExit(1)

    return path


def pick_input_file() -> str:
    """
    Prompt the user to pick a raw point cloud file (.lcc/.ply/.las/.laz).

    Tries a native Windows file-picker dialog; falls back to input() prompt.

    Raises
    ------
    SystemExit
        If the user cancels or the chosen file is invalid.
    """
    return _pick_file(
        title="Select raw point cloud file",
        filetypes=_FILETYPES_RAW,
        supported=_SUPPORTED_RAW,
        input_prompt="Enter path to raw point cloud file",
    )


def pick_run_folder() -> str:
    """
    Prompt the user to pick a directory to resume from (e.g. to re-run
    Region Growing). The chosen directory can be either:
      - a run folder directly (contains *_floor.ply), or
      - a scan / storey parent that the caller will resolve into run folders.

    Tries tkinter's askdirectory; falls back to an input() prompt.
    """
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.lift()
        root.focus_force()
        root.attributes("-topmost", True)
        path = filedialog.askdirectory(title="Select run folder (or scan parent)")
        root.destroy()
        if not path:
            raise RuntimeError("No folder selected.")
    except Exception:
        while True:
            path = input("Enter path to run folder: ").strip().strip('"').strip("'")
            if not path:
                print("  No path entered. Try again.")
                continue
            if not os.path.isdir(path):
                print(f"  Directory not found: {path}")
                continue
            break

    path = os.path.normpath(path)
    if not os.path.isdir(path):
        print(f"\n  ERROR: Directory not found: {path}")
        raise SystemExit(1)
    return path


def pick_preprocessed_file() -> str:
    """
    Prompt the user to pick a preprocessed .ply (to continue from RANSAC).

    The dialog defaults to *_preprocessed.ply but any .ply is accepted.
    """
    return _pick_file(
        title="Select preprocessed .ply file",
        filetypes=_FILETYPES_PREPROCESSED,
        supported=_SUPPORTED_PREPROCESSED,
        input_prompt="Enter path to preprocessed .ply file",
    )
