from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import List, TypedDict


INTENTS_DIR = Path(__file__).with_name("intents")


class IntentDefinition(TypedDict, total=False):
    name: str
    description: str
    examples: List[str]


@lru_cache(maxsize=1)
def load_intents() -> List[IntentDefinition]:
    intents: List[IntentDefinition] = []
    for path in sorted(INTENTS_DIR.glob("*.json")):
        with path.open(encoding="utf-8") as intent_file:
            intents.extend(json.load(intent_file))
    return intents


def supported_intent_names() -> List[str]:
    return [intent["name"] for intent in load_intents()]


def is_supported_intent(intent_name: str) -> bool:
    return intent_name in set(supported_intent_names())


def render_intents_context() -> str:
    sections = []
    for intent in load_intents():
        line = f"- {intent['name']}: {intent.get('description', '')}"
        examples = intent.get("examples", [])
        if examples:
            line += f" Examples: {'; '.join(examples[:2])}"
        sections.append(line)
    return "\n".join(sections)
