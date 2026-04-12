"""FileSystem tools: read, write, edit, and list files in the agent's workspace.

All operations are strictly scoped to workspace/files/ — the agent's sandbox.
Path traversal attempts are rejected before any I/O happens.

Four tools exposed to the LLM:
  read_file       → read a file's contents
  write_file      → create or overwrite a file
  edit_file       → targeted find-and-replace within a file (avoids full rewrites)
  list_directory  → list contents of a directory
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.agent.tools.base import Tool
from app.core.config import settings

_MAX_READ_CHARS = 10_000
_FILES_DIR = settings.WORKSPACE_DIR_PATH / "files"
_FILES_DIR.parent.mkdir(parents=True, exist_ok=True)


def _safe_path(rel_path: str) -> Path:
    """Resolve path under files/, raising ValueError on traversal."""
    base = _FILES_DIR.resolve()
    target = (base / rel_path).resolve()
    if not str(target).startswith(str(base)):
        raise ValueError(f"Path '{rel_path}' is outside the workspace files directory.")
    return target


class ReadFileTool(Tool):
    name = "read_file"
    description = (
        "Read the contents of a file in the workspace. "
        "Returns the file text, truncated at 10,000 characters."
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Relative path to the file within workspace/files/. "
                "Example: 'notes.txt' or 'projects/plan.md'",
            }
        },
        "required": ["path"],
    }

    async def execute(self, params: dict[str, Any]) -> str:
        try:
            target = _safe_path(params["path"])
            if not target.exists():
                return f"File not found: {params['path']}"
            if not target.is_file():
                return f"Not a file: {params['path']}"
            text = target.read_text(encoding="utf-8", errors="replace")
            if len(text) > _MAX_READ_CHARS:
                text = (
                    text[:_MAX_READ_CHARS]
                    + f"\n\n[Truncated — {len(text)} total chars]"
                )
            return text or "(empty file)"
        except ValueError as e:
            return f"Error: {e}"
        except Exception as e:
            return f"Failed to read: {e}"


class WriteFileTool(Tool):
    name = "write_file"
    description = (
        "Write text to a file in the workspace. "
        "Creates the file (and any parent directories) if it doesn't exist. "
        "Overwrites by default; set append=true to add to existing content."
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Relative path within workspace/files/.",
            },
            "content": {
                "type": "string",
                "description": "Text content to write.",
            },
            "append": {
                "type": "boolean",
                "description": "If true, append to existing content. Default: false (overwrite).",
            },
        },
        "required": ["path", "content"],
    }

    async def execute(self, params: dict[str, Any]) -> str:
        try:
            target = _safe_path(params["path"])
            target.parent.mkdir(parents=True, exist_ok=True)
            mode = "a" if params.get("append") else "w"
            target.open(mode, encoding="utf-8").write(params["content"])
            verb = "Appended to" if mode == "a" else "Wrote"
            return f"{verb} '{params['path']}' ({len(params['content'])} chars)."
        except ValueError as e:
            return f"Error: {e}"
        except Exception as e:
            return f"Failed to write: {e}"


class EditFileTool(Tool):
    name = "edit_file"
    description = (
        "Make a targeted edit to a file by replacing a specific string with another. "
        "The old_text must match exactly and appear exactly once in the file. "
        "Use this for surgical edits without rewriting the whole file."
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Relative path within workspace/files/.",
            },
            "old_text": {
                "type": "string",
                "description": "Exact text to find and replace. Must match exactly once.",
            },
            "new_text": {
                "type": "string",
                "description": "Replacement text. Use empty string to delete old_text.",
            },
        },
        "required": ["path", "old_text", "new_text"],
    }

    async def execute(self, params: dict[str, Any]) -> str:
        try:
            target = _safe_path(params["path"])
            if not target.exists():
                return f"File not found: {params['path']}"

            content = target.read_text(encoding="utf-8")
            old_text: str = params["old_text"]
            new_text: str = params["new_text"]

            count = content.count(old_text)
            if count == 0:
                return f"Text not found in '{params['path']}': {old_text[:60]!r}"
            if count > 1:
                return (
                    f"Text appears {count} times in '{params['path']}' — must be unique. "
                    "Make old_text more specific."
                )

            target.write_text(content.replace(old_text, new_text, 1), encoding="utf-8")
            return f"Edited '{params['path']}' — replaced {len(old_text)} chars with {len(new_text)} chars."
        except ValueError as e:
            return f"Error: {e}"
        except Exception as e:
            return f"Failed to edit: {e}"


class ListDirectoryTool(Tool):
    name = "list_directory"
    description = (
        "List files and subdirectories in the workspace. "
        "Shows the files/ directory by default; pass a subdirectory path to list it."
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Subdirectory to list relative to workspace/files/. "
                "Defaults to root of files/ if omitted.",
            }
        },
        "required": [],
    }

    async def execute(self, params: dict[str, Any]) -> str:
        try:
            rel = params.get("path") or "."
            target = _safe_path(rel)
            if not target.exists():
                return f"Directory not found: {rel}"
            if not target.is_dir():
                return f"Not a directory: {rel}"

            lines: list[str] = []
            for item in sorted(target.iterdir()):
                icon = "📁" if item.is_dir() else "📄"
                size = ""
                if item.is_file():
                    s = item.stat().st_size
                    size = f" ({s:,} bytes)" if s > 0 else " (empty)"
                lines.append(f"{icon} {item.name}{size}")

            return "\n".join(lines) if lines else "(empty directory)"
        except ValueError as e:
            return f"Error: {e}"
        except Exception as e:
            return f"Failed to list: {e}"
