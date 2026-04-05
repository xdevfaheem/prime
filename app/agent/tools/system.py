"""System tools: datetime, system info, open URL, run shell commands."""

from __future__ import annotations

import asyncio
import platform
import webbrowser
from datetime import datetime
from typing import Any

from app.agent.tools.base import Tool


class DateTimeTool(Tool):
    name = "get_datetime"
    description = "Get the current local date and time."
    parameters = {"type": "object", "properties": {}, "required": []}
    filler_phrase = None

    async def execute(self, params: dict[str, Any]) -> str:
        return datetime.now().strftime("%A, %B %d, %Y at %I:%M %p")


class SystemInfoTool(Tool):
    name = "get_system_info"
    description = (
        "Get information about the current machine: OS, CPU, RAM, disk usage, "
        "battery level, uptime."
    )
    parameters = {"type": "object", "properties": {}, "required": []}

    async def execute(self, params: dict[str, Any]) -> str:
        def _collect():
            import psutil

            cpu = psutil.cpu_percent(interval=0.5)
            ram = psutil.virtual_memory()
            disk = psutil.disk_usage("/")

            parts = [
                f"OS: {platform.system()} {platform.release()} ({platform.machine()})",
                f"CPU: {cpu}%",
                f"RAM: {ram.percent}% used ({ram.used // 1024**2} MB / {ram.total // 1024**2} MB)",
                f"Disk: {disk.percent}% used ({disk.free // 1024**3} GB free)",
            ]

            try:
                batt = psutil.sensors_battery()
                if batt:
                    charging = "charging" if batt.power_plugged else "on battery"
                    parts.append(f"Battery: {batt.percent:.0f}% ({charging})")
            except Exception:
                pass

            return "\n".join(parts)

        return await asyncio.to_thread(_collect)


class OpenURLTool(Tool):
    name = "open_url"
    description = "Open a URL in the default browser."
    parameters = {
        "type": "object",
        "properties": {"url": {"type": "string", "description": "The URL to open."}},
        "required": ["url"],
    }
    filler_phrase = None

    async def execute(self, params: dict[str, Any]) -> str:
        def _open_url(url: str):
            if not url.startswith(("http://", "https://")):
                url = "https://" + url
            webbrowser.open(url)
            return f"Opened {url} in browser."

        return await asyncio.to_thread(_open_url, params["url"])


class RunCommandTool(Tool):
    name = "run_command"
    description = (
        "Run a shell command on the user's machine and return its output. "
        "Use for system tasks, file operations, or running scripts. "
        "Only call this when the user explicitly asks to run a command."
    )
    parameters = {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "Shell command to execute.",
            },
            "timeout": {
                "type": "integer",
                "description": "Max seconds to wait (default 30).",
                "minimum": 1,
                "maximum": 120,
            },
        },
        "required": ["command"],
    }
    filler_phrase = "Running that now."

    async def execute(self, params: dict[str, Any]) -> str:
        command: str = params["command"]
        timeout: int = min(int(params.get("timeout") or 30), 120)
        try:
            proc = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            out = stdout.decode(errors="replace").strip()
            err = stderr.decode(errors="replace").strip()
            result = out
            if err:
                result += f"\nSTDERR: {err}" if result else err
            return (
                result[:2000]
                if result
                else f"Command exited with code {proc.returncode}."
            )
        except asyncio.TimeoutError:
            return f"Command timed out after {timeout}s."
        except Exception as e:
            return f"Command failed: {e}"
