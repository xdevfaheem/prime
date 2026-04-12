"""SkillsLoader: discovers and surfaces skills to the agent.

A skill is a directory under workspace/skills/ containing a SKILL.md file.
The loader scans the directory and builds a system prompt section listing
available skills with their file paths.

The agent reads a SKILL.md lazily via the read_file tool when it decides
to use a skill, this keeps context clean regardless of how many skills
are installed.

Example skill layout:
  workspace/skills/
  ├── docx/
  │   └── SKILL.md    ← describes what this skill does and how to invoke it

Ref: https://agentskills.io/home
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from loguru import logger


@dataclass
class Skill:
    name: str
    path: Path  # path to SKILL.md
    available: bool  # False if dependencies are missing (checked by agent)
    description: str  # first non-empty line after # in SKILL.md (preview)


class SkillsLoader:
    def __init__(self, skills_dir: Path):
        self.skills_dir = skills_dir

    def load(self) -> list[Skill]:
        """Scan skills directory and return discovered skills."""
        skills: list[Skill] = []

        if not self.skills_dir.exists():
            return skills

        for item in sorted(self.skills_dir.iterdir()):
            if not item.is_dir():
                continue
            skill_md = item / "SKILL.md"
            if not skill_md.exists():
                logger.debug(f"[Skills]: Skipping {item.name} (no SKILL.md)")
                continue

            description = self._extract_description(skill_md)
            skills.append(
                Skill(
                    name=item.name,
                    path=skill_md,
                    available=True,
                    description=description,
                )
            )
            logger.debug(f"[Skills]: Loaded skill '{item.name}'")

        logger.info(f"[Skills]: {len(skills)} skill(s) found.")
        return skills

    def build_prompt_section(self, skills: list[Skill]) -> str:
        """Return a system prompt section listing available skills.

        The agent reads individual SKILL.md files via read_file when it
        wants to use a specific skill — this section is just the index.
        """
        if not skills:
            return ""

        lines = [
            "## Available Skills",
            "The following skills extend your capabilities.",
            "To use a skill, first read its SKILL.md using the read_file tool,",
            "then follow the instructions inside it.",
            "",
        ]
        for skill in skills:
            status = "" if skill.available else " (unavailable — missing dependencies)"
            desc = f" — {skill.description}" if skill.description else ""
            lines.append(f"- **{skill.name}**{desc}{status}")
            lines.append(f"  Path: {skill.path}")

        return "\n".join(lines)

    @staticmethod
    def _extract_description(skill_md: Path) -> str:
        """Extract a one-line description from the SKILL.md."""
        try:
            for line in skill_md.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    return line[:120]
                if line.startswith("## Description"):
                    continue  # next non-empty line will be the description
        except Exception:
            pass
        return ""
