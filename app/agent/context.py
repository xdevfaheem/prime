import asyncio
import getpass
import platform
import socket
import time as _time
from datetime import datetime
from typing import Any

from loguru import logger
from openai.types.chat.chat_completion_message import ChatCompletionMessage

from app.core.config import settings
from app.core.utils import _parse_frontmatter


class AgentContext:
    """Load session, skills, builds the system prompt, construct messages, injects runtime metadata."""

    def __init__(self):
        self.workspace = settings.WORKSPACE_DIR_PATH
        self.skills_dir = self.workspace / "skills"
        self.system_prompt: list[dict[str, Any]] = []  # global system instruction
        self.messages: list[dict[str, Any]] = []  # lifetime's conversation history

    async def load(self):
        self.system_prompt = [
            {
                "role": "system",
                "content": await asyncio.to_thread(self._build_system_prompt),
            }
        ]

    def _build_system_prompt(self) -> str:
        parts = []

        # agent files
        if bootstrap := self._load_bootstrap_files():
            parts.append(bootstrap)

        # agent skills
        if skills := self._load_skills_section():
            parts.append(skills)

        # sys info
        parts.append(self._get_system_identity())
        parts.append("Carefully read everything thoroughly")

        return "\n\n---\n\n".join(parts)

    def add_user_message(self, user_query: str):
        self.messages.append(
            {"role": "user", "content": self.inject_runtime_context(user_query)}
        )

    def add_assistant_message(self, message: ChatCompletionMessage):
        assistant_message: dict[str, Any] = {"role": "assistant"}

        if message.content:
            assistant_message["content"] = message.content

        if message.tool_calls:
            assistant_message["tool_calls"] = [
                tc.model_dump(exclude_none=True) for tc in message.tool_calls
            ]

        if getattr(message, "reasoning", None):
            # send details array only if reasoning string is present, else reasoning_details only have encrypted data...
            # https://openrouter.ai/docs/guides/best-practices/reasoning-tokens#preserving-reasoning
            if details := getattr(message, "reasoning_details", None):
                assistant_message["reasoning_details"] = details

        self.messages.append(assistant_message)

    def add_tool_result(self, tool_call_id: str, tool_name: str, result: str):
        self.messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": result,
            }
        )

    def interrupt(self):
        if not self.messages:
            return
        # Drop any incomplete tool-call chain after the last user message so history stays valid.
        last_user = max(
            (i for i, m in enumerate(self.messages) if m.get("role") == "user"),
            default=-1,
        )
        tail = self.messages[last_user + 1 :]
        if any(m.get("role") == "tool" or m.get("tool_calls") for m in tail):
            kept = [m for m in tail if m.get("role") == "assistant" and m.get("content")]
            del self.messages[last_user + 1 :]
            if kept:
                self.messages.append(
                    {"role": "assistant", "content": kept[-1]["content"]}
                )
        if self.messages and self.messages[-1].get("role") == "assistant":
            if self.messages[-1].get("content"):
                self.messages[-1]["content"] += " ... [Interrupted]"

    def get_messages(self) -> list[dict[str, Any]]:
        # can do better, summarize? compact? mem?
        window = self.messages[-settings.AGENT_MAX_MESSAGES :]
        # Never start the slice on an orphaned tool result.
        first_valid = next(
            (i for i, m in enumerate(window) if m.get("role") != "tool"),
            len(window),
        )
        return self.system_prompt + window[first_valid:]

    def inject_runtime_context(self, user_text: str) -> str:
        # maybe add more useful current/runtime context
        now = datetime.now().strftime("%A %B %d %Y, %I:%M %p")
        return f"[{now}]\n{user_text}"  # TODO: better formatting?

    def _get_system_identity(self) -> str:
        tz = _time.strftime("%Z") or "UTC"
        try:
            info = platform.freedesktop_os_release()
            os_name = info.get("PRETTY_NAME") or info.get("NAME") or f"{platform.system()} {platform.release()}"
        except OSError:
            os_name = f"{platform.system()} {platform.release()}"
        return f"""# System Information

OS: {os_name}
TimeZone: {tz}
Machine Arch: {platform.machine()}
Python: {platform.python_version()}
Host: {socket.gethostname()}
User: {getpass.getuser()}
Workspace Path: {settings.WORKSPACE_DIR_PATH}. This is where Bootstrap files, skills, all resides.
Scratch Path: {settings.WORKSPACE_DIR_PATH}/scratch. Use only for any files you create, generated code, downloads, package installation,
drafts, temp scripts, etc. strictly keep it all only here, don't touch workspace path.
"""

    def _load_bootstrap_files(self) -> str:
        """Load bootstrap files from workspace."""
        parts = []
        for filename in ["IDENTITY.md", "USER.md", "AGENTS.md"]:
            file_path = self.workspace / filename
            if file_path.exists():
                content = file_path.read_text(encoding="utf-8")
                parts.append(f"# {filename}\n\n{content}")
        return "\n\n".join(parts)

    def _load_skills_section(self) -> str:
        if not self.skills_dir.exists():
            return ""

        skills = []
        for item in sorted(self.skills_dir.iterdir()):
            if not item.is_dir():
                continue

            skill_md = item / "SKILL.md"
            if not skill_md.exists():
                logger.debug(f"[Skills]: Skipping '{item.name}' (no SKILL.md)")
                continue

            try:
                meta = _parse_frontmatter(skill_md.read_text(encoding="utf-8"))
            except Exception as e:
                logger.warning(f"[Skills]: Failed to read '{item.name}': {e}")
                continue

            name = str(meta.get("name") or item.name)
            description = str(meta.get("description") or "")
            if not description:
                logger.warning(
                    f"[Skills]: '{item.name}' has no description in frontmatter"
                )

            # https://agentskills.io/client-implementation/adding-skills-support#building-the-skill-catalog
            skills.append(f"""
  <skill>
   <name>{name}</name>
   <description>{description}</description>
   <location>{skill_md.resolve()}</location>
  </skill>""")

        if not skills:
            return ""

        logger.info(f"[Skills]: {len(skills)} skill(s) found.")
        skills_str = f"<available_skills>{'\n'.join(skills)}</available_skills>"
        return f"""# Skills

The following skills provide specialized instructions for specific tasks.
When a task matches a skill's description, use your file-read tool to load
the SKILL.md at the listed location before proceeding.
When a skill references relative paths, resolve them against the skill's
directory (the parent of SKILL.md) and use absolute paths in tool calls.

{skills_str}
"""
