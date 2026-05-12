from __future__ import annotations

import contextlib
import io
import os
import sys
import time
from dataclasses import dataclass, field
from typing import List, Optional

from rich.console import Console, Group
from rich.live import Live
from rich.text import Text

# Brand teal used throughout the pipeline UI — applied to the static bullet
# painted after a stage completes (see ``Reporter._paint_final``).
_TEAL = "#00E5CC"


class _PulseBullet:

    _BULLET_COLOR = "grey50"
    _FRAMES = [True, False]   # True = visible, False = blank
    _INTERVAL = 0.5           # seconds per frame → 1 s full blink cycle

    def __init__(self, text=""):
        self.text = text
        self._start: Optional[float] = None

    def __rich_console__(self, console, options):
        if self._start is None:
            self._start = time.time()
        idx = int((time.time() - self._start) / self._INTERVAL) % len(self._FRAMES)
        bullet = ("●", self._BULLET_COLOR) if self._FRAMES[idx] else (" ", "")
        yield Text.assemble(bullet, " ", self.text)


_console = Console(file=sys.__stdout__, highlight=False, soft_wrap=False)

_UI_MARKER = "\x1eUI\x1e"
_UI_PROGRESS = "\x1eUIP\x1e"


class _MarkerTap(io.TextIOBase):
    """Line-buffered stdout/stderr wrapper.

    Lines starting with the UI marker are stripped and surfaced as
    ``reporter.bullet(...)`` sub-bullets under the active stage. Every
    other line is written to the stage log file and never reaches the
    terminal. Used by ``Reporter.stage`` to keep the display calm while
    preserving a full diagnostic trail on disk.
    """

    def __init__(self, reporter: "Reporter", log_fh: Optional[io.TextIOBase]):
        self._reporter = reporter
        self._log = log_fh
        self._buffer = ""

    def writable(self) -> bool:
        return True

    def write(self, s: str) -> int:
        if not s:
            return 0
        self._buffer += s
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            self._emit(line)
        return len(s)

    def _emit(self, line: str) -> None:
        if line.startswith(_UI_MARKER):
            payload = line[len(_UI_MARKER):].rstrip()
            if payload:
                self._reporter.bullet(payload)
            return
        if line.startswith(_UI_PROGRESS):
            body = line[len(_UI_PROGRESS):].rstrip()
            parts = body.split("\x1f")
            if len(parts) == 4:
                key, label, cur_s, tot_s = parts
                try:
                    self._reporter.progress(key, label, int(cur_s), int(tot_s))
                except ValueError:
                    pass
            return
        if self._log is not None:
            self._log.write(line + "\n")

    def flush(self) -> None:
        if self._buffer:
            self._emit(self._buffer)
            self._buffer = ""
        if self._log is not None:
            try:
                self._log.flush()
            except Exception:
                pass


def _silence_open3d() -> None:
    """Lower Open3D's native logger to errors-only. Best-effort."""
    try:
        import open3d as o3d  # local import
        o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    except Exception:
        pass


@dataclass
class _StageState:
    name: str
    start: float
    bullets: List[Text] = field(default_factory=list)
    log_path: Optional[str] = None
    log_fh: Optional[io.TextIOBase] = None
    status: str = "running"
    error: Optional[str] = None
    # Map progress-key → index in ``bullets`` for in-place updates.
    progress_idx: dict = field(default_factory=dict)


class Reporter:
    def __init__(self, console: Console = _console) -> None:
        self.console = console
        self._stage: Optional[_StageState] = None
        self._live: Optional[Live] = None
        self._stdout_redirect = None
        self._stderr_redirect = None
        _silence_open3d()

    # ── top-level helpers (no stage active) ─────────────────────────

    def banner(self) -> None:
        """Print the Emit IT product banner at pipeline startup."""
        T = "#00E5CC"   # brand teal
        lines = [
            "",
            f"    [bold {T}]░░░░░░░░░░░░░░░░░░░░░░[/bold {T}]",
            "",
            f"        [bold {T}]E M I T - L A B[/bold {T}]",
            f"   [dim]3D Segmentation Pipeline[/dim]",
            "",
            f"    [bold {T}]░░░░░░░░░░░░░░░░░░░░░░[/bold {T}]",
            "",
        ]
        for line in lines:
            self.console.print(line, highlight=True)

    def header(self, title: str) -> None:
        self.console.print()
        self.console.rule(f"[bold]{title}[/bold]")

    def info(self, text: str) -> None:
        self.console.print(f"[dim]●[/dim] {text}")

    def success(self, text: str) -> None:
        self.console.print(f"[green]●[/green] {text}")

    def warn(self, text: str) -> None:
        self.console.print(f"[yellow]●[/yellow] {text}")

    def error(self, text: str) -> None:
        self.console.print(f"[red]●[/red] {text}")

    # ── stage context manager ───────────────────────────────────────

    @contextlib.contextmanager
    def stage(self, name: str, log_dir: Optional[str] = None,
              capture: bool = True):
        """Begin a stage block with spinner + captured stdout/stderr.

        Parameters
        ----------
        name : str
            Display name, e.g. ``"RANSAC"``.
        log_dir : str | None
            Directory to write the stage log into. Falls back to the
            current working directory when ``None``. The file is named
            ``<name-lower>.log``.
        capture : bool
            When ``True`` (default) stdout/stderr from the wrapped block
            is redirected to the log file. Set ``False`` for stages that
            use interactive prompts inline (don't wrap those).
        """
        if self._stage is not None:
            raise RuntimeError("Nested reporter.stage() is not supported")

        state = _StageState(name=name, start=time.time())

        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
            safe = "".join(
                c if c.isalnum() or c in "._-" else "_"
                for c in name.lower().replace(" ", "_")
            )
            state.log_path = os.path.join(log_dir, f"{safe}.log")
            state.log_fh = open(state.log_path, "w", encoding="utf-8",
                                buffering=1)

        self._stage = state

        spinner = _PulseBullet(text=self._spinner_text())
        live = Live(spinner, console=self.console, refresh_per_second=12,
                    transient=True)
        self._live = live
        live.start()

        if capture:
            tap = _MarkerTap(self, state.log_fh)
            self._stdout_redirect = contextlib.redirect_stdout(tap)
            self._stderr_redirect = contextlib.redirect_stderr(tap)
            self._stdout_redirect.__enter__()
            self._stderr_redirect.__enter__()

        # Proxy bound to this stage for ergonomic .bullet() calls.
        proxy = _StageProxy(self)

        try:
            yield proxy
            state.status = "ok"
        except BaseException as exc:   # noqa: BLE001 — re-raised below
            state.status = "fail"
            state.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            # Stop capture first so any finalizer prints go to the tty.
            if self._stderr_redirect is not None:
                self._stderr_redirect.__exit__(None, None, None)
                self._stderr_redirect = None
            if self._stdout_redirect is not None:
                self._stdout_redirect.__exit__(None, None, None)
                self._stdout_redirect = None

            live.stop()
            self._live = None

            # Permanent one-line header for the stage.
            self._paint_final(state)

            if state.log_fh is not None:
                state.log_fh.close()
                state.log_fh = None

            self._stage = None

    # ── bullets while a stage is active ─────────────────────────────

    def bullet(self, text: str) -> None:
        """Add a sub-bullet under the current stage."""
        if self._stage is None:
            # Outside a stage — just print dim.
            self.console.print(f"  [dim]└[/dim] {text}")
            return
        self._stage.bullets.append(Text.from_markup(f"  [dim]└[/dim] {text}"))
        self._refresh_spinner()

    # ── in-place progress bullet (for loops with a known total) ─────

    def progress(self, key: str, label: str, current: int, total: int) -> None:
        """Update (or create) an in-place progress bullet keyed by ``key``.

        Repeated calls with the same key replace the previous render, so a
        long loop produces one bar that animates rather than one bullet
        per iteration. Safe to call from inside a stage; a no-op outside.
        """
        state = self._stage
        if state is None:
            return
        total = max(1, int(total))
        current = max(0, min(int(current), total))
        frac = current / total
        bar_w = 20
        filled = int(round(frac * bar_w))
        bar = "█" * filled + "░" * (bar_w - filled)
        pct = int(round(frac * 100))
        text = Text.from_markup(
            f"  [dim]└[/dim] {label} "
            f"[cyan]{bar}[/cyan] [dim]{current}/{total} ({pct}%)[/dim]"
        )
        idx = state.progress_idx.get(key)
        if idx is not None and idx < len(state.bullets):
            state.bullets[idx] = text
        else:
            state.progress_idx[key] = len(state.bullets)
            state.bullets.append(text)
        self._refresh_spinner()

    # ── prompt helper — pauses Live so questionary can draw ─────────

    @contextlib.contextmanager
    def paused(self):
        """Temporarily stop the Live spinner so an interactive prompt
        (e.g. questionary) can own the terminal."""
        live = self._live
        if live is not None:
            live.stop()
        # Also lift stdout/stderr capture so prompts are visible.
        stderr_r = self._stderr_redirect
        stdout_r = self._stdout_redirect
        if stderr_r is not None:
            stderr_r.__exit__(None, None, None)
            self._stderr_redirect = None
        if stdout_r is not None:
            stdout_r.__exit__(None, None, None)
            self._stdout_redirect = None
        try:
            yield
        finally:
            # Re-attach capture if the stage is still alive.
            state = self._stage
            if state is not None:
                tap = _MarkerTap(self, state.log_fh)
                self._stdout_redirect = contextlib.redirect_stdout(tap)
                self._stderr_redirect = contextlib.redirect_stderr(tap)
                self._stdout_redirect.__enter__()
                self._stderr_redirect.__enter__()
            if live is not None and state is not None:
                # Rebuild a fresh Live — the old one is finished.
                spinner = _PulseBullet(text=self._spinner_text())
                new_live = Live(spinner, console=self.console,
                                refresh_per_second=12, transient=True)
                self._live = new_live
                new_live.start()

    def _spinner_text(self) -> Text:
        state = self._stage
        if state is None:
            return Text("")
        elapsed = time.time() - state.start
        header = Text.from_markup(
            f"[bold]{state.name}[/bold] [dim]({elapsed:.0f}s)[/dim]"
        )
        return header

    def _refresh_spinner(self) -> None:
        state = self._stage
        live = self._live
        if state is None or live is None:
            return
        spinner = _PulseBullet(text=self._spinner_text())
        group = Group(spinner, *state.bullets)
        live.update(group)

    def _paint_final(self, state: _StageState) -> None:
        elapsed = time.time() - state.start
        if state.status == "ok":
            marker = f"[{_TEAL}]●[/]"
            suffix = f"[dim]({elapsed:.1f}s)[/dim]"
        else:
            marker = "[red]●[/red]"
            suffix = f"[red]failed[/red] [dim]({elapsed:.1f}s)[/dim]"

        self.console.print(f"{marker} [bold]{state.name}[/bold] {suffix}")
        for b in state.bullets:
            self.console.print(b)
        if state.status != "ok" and state.error:
            self.console.print(f"  [dim]└[/dim] [red]{state.error}[/red]")
        # Only surface the log path when things went wrong — on success
        # the curated bullets are the whole story.
        if state.status != "ok" and state.log_path:
            self.console.print(
                f"  [dim]└ log: {state.log_path}[/dim]"
            )


@dataclass
class _StageProxy:
    """Small proxy returned by ``reporter.stage()`` so callers can write
    ``s.bullet(...)`` without reaching into the Reporter instance."""
    _reporter: Reporter

    def bullet(self, text: str) -> None:
        self._reporter.bullet(text)

    @contextlib.contextmanager
    def paused(self):
        with self._reporter.paused():
            yield


# Module-level singleton the orchestrator imports.
reporter = Reporter()
