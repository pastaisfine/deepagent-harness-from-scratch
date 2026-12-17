"""Pillar 3 (Part A) — Hybrid Storage Backends (`s4_backends.py`).

Wires `CompositeBackend` so Deep Agent file tools (`ls`, `read_file`, `write_file`,
`edit_file`, `glob`, `grep`) seamlessly split between:
  1. Ephemeral RAM Whiteboard (`StateBackend`) for `/scratch/...` and working notes
  2. Sandboxed Real Disk Folder (`FilesystemBackend`) for `/artifacts/...` outputs
"""

from __future__ import annotations

from pathlib import Path

from deepagents.backends import CompositeBackend, FilesystemBackend, StateBackend

from deepagent_harness.config import DEFAULT_ARTIFACTS_DIR


def build_hybrid_backend(artifacts_dir: Path | None = None) -> CompositeBackend:
    """Create the hybrid RAM + disk filesystem backend for `create_deep_agent`.

    Routing behavior:
    - `/artifacts/<filename>` -> writes real file `<artifacts_dir>/<filename>` on disk
      (with `virtual_mode=True` blocking `..` or `~` path escapes).
    - Everything else (e.g. `/scratch/notes.md`, offloaded large tool outputs) ->
      stored inside LangGraph's in-memory thread state (`StateBackend`), never
      touching your SSD and automatically cleaned up when the run exits.
    """
    target_dir = (artifacts_dir or DEFAULT_ARTIFACTS_DIR).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    return CompositeBackend(
        default=StateBackend(),
        routes={
            "/artifacts/": FilesystemBackend(
                root_dir=target_dir,
                virtual_mode=True,
            ),
        },
        # Keep middleware-offloaded logs on the RAM whiteboard ("/"), not on disk
        artifacts_root="/",
    )
