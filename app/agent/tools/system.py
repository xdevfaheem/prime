from __future__ import annotations

import asyncio
import platform
from typing import Any

from app.agent.tools.base import Tool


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
