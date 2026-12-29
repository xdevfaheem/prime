import asyncio
import signal
import uuid
from typing import Any

from loguru import logger

from app.agent.tools.base import Tool

_MAX_OUTPUT_CHARS = 8000
_MAX_OUTPUT_LINES = 400
_DEFAULT_TIMEOUT = 30
_MAX_TIMEOUT = 120


class ShellTool(Tool):
    """
    A persistent bash subprocess, survives mutiple tool call.
    using sentinel marker (prime+hex+exitcode), so that we can find when the command output finishes.
    similar to codex/cc bash tool approach
    """

    name = "run_shell_command"
    description = (
        "Run a shell command on persistent bash subprocess and return its output. "
        "Shell state (cwd, exported env vars) persists across calls within "
        "the conversation, so `cd` then a later command works as expected. "
        "Runs directly on the host machine."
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
                "description": f"Max seconds to wait (default {_DEFAULT_TIMEOUT}, max {_MAX_TIMEOUT}).",
                "minimum": 1,
                "maximum": _MAX_TIMEOUT,
            },
        },
        "required": ["command"],
    }

    def __init__(self):
        self._proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()

    async def _ensure_started(self):
        if self._proc and self._proc.returncode is None:
            return

        self._proc = await asyncio.create_subprocess_exec(
            "bash",
            "--noprofile",
            "--norc",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        logger.info("[Shell]: Started persistent host shell session")

    async def run(self, command: str, timeout: int) -> tuple[str, int | None]:
        async with self._lock:
            await self._ensure_started()

            # newline before marker guards against commands missing a trailing newline
            marker = f"__PRIME_DONE_{uuid.uuid4().hex}__"
            payload = f'{command}\necho "{marker}:$?"\n'

            try:
                self._proc.stdin.write(payload.encode())
                await self._proc.stdin.drain()
            except (BrokenPipeError, ConnectionResetError):
                self._proc = None  # force respawn on next call
                return "Shell session died, reconnecting on next attempt.", None

            lines: list[str] = []
            exit_code: int | None = None
            try:
                async with asyncio.timeout(timeout):
                    while True:
                        raw = await self._proc.stdout.readline()
                        if not raw:  # process died
                            break
                        line = raw.decode(errors="replace").rstrip("\n")
                        if line.startswith(marker):
                            raw_code = line.rsplit(":", 1)[-1]
                            exit_code = int(raw_code) if raw_code.isdigit() else None
                            break
                        lines.append(line)
            except TimeoutError:
                # interrupt the running command without killing the shell/session state
                self._proc.send_signal(signal.SIGINT)
                lines.append(f"[Command timed out after {timeout}s, sent SIGINT]")
                try:
                    async with asyncio.timeout(2):
                        while raw := await self._proc.stdout.readline():
                            line = raw.decode(errors="replace").rstrip("\n")
                            if line.startswith(marker):
                                break
                except TimeoutError:
                    self._proc.kill()
                    await self._proc.wait()
                    self._proc = None
                    lines.append("[Shell killed after failing to stop; will respawn]")

            return "\n".join(lines), exit_code

    async def execute(self, params: dict[str, Any]) -> str:
        command: str = params["command"]
        timeout: int = min(int(params.get("timeout") or _DEFAULT_TIMEOUT), _MAX_TIMEOUT)

        try:
            output, code = await self.run(command, timeout)
        except Exception as e:
            return f"Command failed: {e}"

        output = self._truncate(output.strip())
        if code is None:
            return output or "Command timed out, no output."
        if code != 0:
            return f"{output}\n[exit code {code}]" if output else f"[exit code {code}]"
        return output or f"Command exited with code {code}."

    async def close(self):
        if self._proc and self._proc.returncode is None:
            self._proc.terminate()
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=5)
            except asyncio.TimeoutError:
                self._proc.kill()
        logger.info("[Shell]: Closed")

    def _truncate(self, text: str) -> str:
        lines = text.splitlines()
        truncated_lines = len(lines) > _MAX_OUTPUT_LINES
        if truncated_lines:
            lines = lines[-_MAX_OUTPUT_LINES:]
        text = "\n".join(lines)

        truncated_chars = len(text) > _MAX_OUTPUT_CHARS
        if truncated_chars:
            text = text[-_MAX_OUTPUT_CHARS:]

        if truncated_lines or truncated_chars:
            text = "[...output truncated, showing tail...]\n" + text
        return text
