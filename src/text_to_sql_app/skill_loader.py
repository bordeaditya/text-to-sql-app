from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, TypedDict


SKILLS_DIR = Path(__file__).with_name("skills")


class Skill(TypedDict, total=False):
    name: str
    description: str
    tables: List[str]
    columns: List[str]
    aliases: List[str]
    rules: List[str]
    examples: List[Dict[str, Any]]


def _matches_alias(text: str, alias: str) -> bool:
    pattern = r"\b" + re.escape(alias.lower()).replace(r"\ ", r"\s+") + r"\b"
    return bool(re.search(pattern, text.lower()))


@lru_cache(maxsize=1)
def load_skills() -> List[Skill]:
    skills: List[Skill] = []
    for path in sorted(SKILLS_DIR.glob("*.json")):
        with path.open(encoding="utf-8") as skill_file:
            skills.append(json.load(skill_file))
    return skills


def all_skill_aliases() -> List[str]:
    aliases: List[str] = []
    for skill in load_skills():
        aliases.extend(skill.get("aliases", []))
    return aliases


def aliases_for_skill(skill_name: str) -> List[str]:
    for skill in load_skills():
        if skill["name"] == skill_name:
            return skill.get("aliases", [])
    return []


def has_skill_terms(text: str, skill_name: str) -> bool:
    return any(_matches_alias(text, alias) for alias in aliases_for_skill(skill_name))


def skill_alias_alternation(skill_name: str) -> str:
    aliases = sorted(aliases_for_skill(skill_name), key=len, reverse=True)
    escaped = [re.escape(alias).replace(r"\-", r"[-\s]?").replace(r"\ ", r"\s+") for alias in aliases]
    return "(?:" + "|".join(escaped) + ")"


def retrieve_skills_for_question(question: str, *, always_include: List[str] | None = None) -> List[Skill]:
    selected_names = set(always_include or [])
    for skill in load_skills():
        if any(_matches_alias(question, alias) for alias in skill.get("aliases", [])):
            selected_names.add(skill["name"])

    return [skill for skill in load_skills() if skill["name"] in selected_names]


def render_skills_context(skills: List[Skill]) -> str:
    if not skills:
        return "No specialized skills matched. Use the base schema only."

    sections = ["Relevant SQL generation skills:"]
    for skill in skills:
        sections.append(f"\nSkill: {skill['name']}")
        sections.append(f"Description: {skill.get('description', '')}")
        sections.append(f"Tables: {', '.join(skill.get('tables', []))}")
        sections.append(f"Columns: {', '.join(skill.get('columns', []))}")
        sections.append(f"Aliases: {', '.join(skill.get('aliases', []))}")
        sections.append("Rules:")
        for rule in skill.get("rules", []):
            sections.append(f"- {rule}")
        examples = skill.get("examples", [])
        if examples:
            sections.append("Examples:")
            for example in examples:
                sections.append(f"- User: {example.get('user', '')}")
                if example.get("sql_fragment"):
                    sections.append(f"  SQL fragment: {example['sql_fragment']}")
                if "params" in example:
                    sections.append(f"  Params: {example['params']}")
    return "\n".join(sections)
