from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any


PROMPTS_DIR = Path(__file__).with_name("prompts")


@lru_cache(maxsize=None)
def load_prompt_template(prompt_name: str, part: str) -> str:
    path = PROMPTS_DIR / prompt_name / f"{part}.txt"
    return path.read_text(encoding="utf-8").strip()


def render_prompt(prompt_name: str, part: str, **values: Any) -> str:
    return load_prompt_template(prompt_name, part).format(**values).strip()
