import json
from datetime import datetime
from typing import Any

import json_repair

from app.agent.session import SessionManager
from app.agent.skills import SkillsLoader
from app.agent.tools.memory import get_all_memory
from app.core.config import settings


class AgentContext:
    """Builds the system prompt, construct message for all roles, injects runtime metadata, etc"""

    BOOTSTRAP_FILES = ["AGENTS.md", "SOUL.md", "USER.md", "TOOLS.md", "IDENTITY.md"]

    def __init__(self):
        self.workspace = settings.WORKSPACE_DIR_PATH
        self.messages: list[dict[str, Any]] = []

        session_dir = self.workspace / "sessions"
        session_dir.parent.mkdir(parents=True, exist_ok=True)
        session_file_path = session_dir / f"{settings.USER_ID}_session.jsonl"
        self.session = SessionManager(session_file_path)

        # Load skills
        skills_dir = self.workspace / "skills"
        skills_dir.parent.mkdir(parents=True, exist_ok=True)
        skills_loader = SkillsLoader(skills_dir)
        self._skills = skills_loader.load()
        self._skills_section = skills_loader.build_prompt_section(self._skills)

        # load system prompt
        user_memories = get_all_memory()
        system_prompt = self.build_system_prompt(user_memories)
        self.messages.append({"role": "system", "content": system_prompt})

        # restore conversation history from disk
        # history = self.session.load()
        # self.messages.extend(history)

    def build_system_prompt(self, memories: list[str] | None) -> str:
        parts = []

        # Core identity
        parts.append(self._get_runtime_identity())

        # Bootstrap files
        bootstrap = self._load_bootstrap_files()
        if bootstrap:
            parts.append(bootstrap)

        if self._skills_section:
            parts.append(self._skills_section)

        # memories about user
        if memories:
            mem_block = (
                "## User Memory: What you already know about this user\n"
                + "\n".join(f"- {i + 1}. {m}" for i, m in enumerate(memories))
            )
            parts.append(mem_block)

        return "\n\n---\n\n".join(parts)

    def add_user_message(self, user_query: str):
        usr_msg = {"role": "user", "content": self.inject_runtime_context(user_query)}
        self.session.append(usr_msg)
        self.messages.append(usr_msg)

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

        self.session.append(assistant_message)
        self.messages.append(assistant_message)

    def add_tool_result(self, tool_call_id: str, tool_name: str, result: str):
        tool_result_msg = {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "name": tool_name,
            "content": result,
        }
        self.session.append(tool_result_msg)
        self.messages.append(tool_result_msg)

    def interrupt(self):
        self.messages[-1]["content"] += " ... [Interrupted by user]"
        if self.messages[-1].get("tool_calls"):
            del self.messages[-1]["tool_calls"]

    def get_messages(self) -> list[dict]:
        system = self.messages[0]
        history = self.messages[1:]
        if len(history) > settings.AGENT_MAX_MESSAGES:
            history = history[-settings.AGENT_MAX_MESSAGES :]
        return [system, *history]

    def inject_runtime_context(self, user_text: str) -> str:
        # maybe add some anyore context
        now = datetime.now().strftime("%A %B %d %Y, %I:%M %p")
        return f"[{now}]\n{user_text}"

    def _get_runtime_identity(self):
        import getpass
        import os
        import platform
        import socket
        import time as _time
        from datetime import datetime

        now = datetime.now().strftime("%A %B %d %Y, %I:%M %p")
        tz = _time.strftime("%Z") or "UTC"
        system = platform.system()

        return (
            f"## Time\n{now} ({tz})\n\n"
            f"## Runtime\n"
            f"OS: {'macOS' if system == 'Darwin' else system}\n"
            f"Arch: {platform.machine()}\n"
            f"Python: {platform.python_version()}\n\n"
            f"## Machine\n"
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
