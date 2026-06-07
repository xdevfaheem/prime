import getpass
import json
import os
import platform
import socket
import time as _time
from datetime import datetime
from pathlib import Path
from typing import Any

import json_repair
from loguru import logger

from app.agent.tools.memory import get_all_memory
from app.core.config import settings
from app.core.utils import _parse_frontmatter


class AgentContext:
    """Load session, skills, builds the system prompt, construct message for all roles, injects runtime metadata, etc"""

    BOOTSTRAP_FILES = ["AGENTS.md", "SOUL.md", "USER.md", "TOOLS.md", "IDENTITY.md"]

    def __init__(self, workspace: Path):
        self.workspace = workspace

        self.session_path = workspace / "sessions" / f"{settings.USER_ID}_session.jsonl"
        self.skills_dir = workspace / "skills"

        # global system prompt
        self.system_prompt = [
            {"role": "system", "content": self._build_system_prompt()}
        ]
        print(self.system_prompt[0]["content"])

        # initiate conversation history
        self.messages = []
        self.messages.extend(self._load_session())

    def _build_system_prompt(self) -> str:

        parts = []

        # sys info
        parts.append(self._get_system_identity())

        # agent files
        if bootstrap := self._load_bootstrap_files():
            parts.append(bootstrap)

        # agent skills
        if skills := self._load_skills_section():
            parts.append(skills)

        # memories about user
        if memories := get_all_memory():
            mem_block = (
                "## User Memory: What you already know about this user\n"
                + "\n".join(f"- {i + 1}. {m}" for i, m in enumerate(memories))
            )
            parts.append(mem_block)

        return "\n\n---\n\n".join(parts)

    def add_user_message(self, user_query: str):
        usr_msg = {"role": "user", "content": self.inject_runtime_context(user_query)}
        self.messages.append(usr_msg)
        self.append_to_session(usr_msg)

    def add_assistant_message(self, message: Any):
        assistant_message: dict[str, Any] = {"role": "assistant"}

        if message.content:
            assistant_message["content"] = message.content

        if message.tool_calls:
            tool_call_dict = []

            for tc in message.tool_calls:
                args = tc.function.arguments
                if isinstance(args, str):
                    args = json_repair.loads(args)

                tool_call_dict.append(
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": json.dumps(args, ensure_ascii=False),
                        },
                    }
                )
            assistant_message["tool_calls"] = tool_call_dict

        rc = getattr(message, "reasoning_content", None)
        if rc is not None:
            assistant_message["reasoning_content"] = rc

        # Don't save empty assistant messages — they poison subsequent API calls
        if not assistant_message.get("content") and not assistant_message.get(
            "tool_calls"
        ):
            return

        self.append_to_session(assistant_message)
        self.messages.append(assistant_message)

    def add_tool_result(self, tool_call_id: str, tool_name: str, result: str):
        tool_result_msg = {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "name": tool_name,
            "content": result,
        }
        self.append_to_session(tool_result_msg)
        self.messages.append(tool_result_msg)

    def interrupt(self):
        self.messages[-1]["content"] += " ... [Interrupted by user]"
        if self.messages[-1].get("tool_calls"):
            del self.messages[-1]["tool_calls"]

    def get_messages(self) -> list[dict]:
        # can do better, summarize? compact? mem?
        return self.system_prompt + self.messages[-settings.AGENT_MAX_MESSAGES :]

    def inject_runtime_context(self, user_text: str) -> str:
        # maybe add more usefull current/runtime context
        now = datetime.now().strftime("%A %B %d %Y, %I:%M %p")
        return f"[{now}]\n{user_text}"  # better formatting?

    def _get_system_identity(self):

        tz = _time.strftime("%Z") or "UTC"
        system = platform.system()

        return (
            "## System Information\n\n"
            f"TimeZone: {tz}\n"
            f"OS: {'macOS' if system == 'Darwin' else system}\n"
            f"Arch: {platform.machine()}\n"
            f"Python: {platform.python_version()}\n\n"
            f"Host: {socket.gethostname()}\n"
            f"User: {getpass.getuser()}\n"
            f"CWD: {os.getcwd()}"
        )

    def _load_bootstrap_files(self) -> str:
        """Load all bootstrap files from workspace."""
        parts = []

        for filename in self.BOOTSTRAP_FILES:
            file_path = self.workspace / filename
            if file_path.exists():
                content = file_path.read_text(encoding="utf-8")
                parts.append(f"## {filename}\n\n{content}")

        return "\n\n".join(parts) if parts else ""

    def _load_session(self) -> list[dict]:
        """Load conversation history"""
        if not self.session_path.exists():
            return []

        messages: list[dict] = []
        with self.session_path.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    messages.append(json.loads(line))
                except json.JSONDecodeError:
                    logger.warning("[Session]: Skipping corrupt line")

        # bound in-memory history; disk retains full history
        if len(messages) > settings.AGENT_MAX_MESSAGES:
            messages = messages[-settings.AGENT_MAX_MESSAGES :]

        logger.info(f"[Session]: Loaded {len(messages)} messages")
        return messages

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
            skills.append(
                f"Name: {name}\nDescription: {description}\nLocation: {skill_md.resolve()}\n"
            )

        if skills:
            logger.info(f"[Skills]: {len(skills)} skill(s) found.")
            return "\n".join(
                [
                    "## Available Skills",
                    "The following skills provide specialized instructions for specific tasks."
                    "When a task matches a skill's description, use your file-read tool to load the SKILL.md"
                    "at the listed location and carefully read it thoroughly before proceeding and follow the instruction properly"
                    "When a skill references relative paths, resolve them against the skill's"
                    "directory (the parent of SKILL.md) and use absolute paths in tool calls.",
                ]
                + skills
            )
        else:
            return ""

    def append_to_session(self, msg: dict) -> None:
        with self.session_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(msg) + "\n")
