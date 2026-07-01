from __future__ import annotations

from typing import List

from text_to_sql_app.skill_loader import all_skill_aliases, has_skill_terms, skill_alias_alternation


SKILL_BY_SEMANTIC_KEY = {
    "movie_title": "movie_identity",
    "movie_rating": "movie_rating",
    "movie_release_year": "movie_identity",
    "movie_genre": "movie_identity",
    "movie_box_office": "movie_box_office",
    "movie_budget": "movie_budget",
    "movie_release_details": "movie_release_details",
    "movie_runtime_reviews": "movie_runtime_reviews",
    "movie_social_metrics": "movie_social_metrics",
    "actor_name": "movie_people",
    "actor_birth_year": "movie_people",
    "actor_social_metrics": "movie_social_metrics",
    "cast_role": "movie_people",
    "studio_name": "movie_identity",
}


def all_aliases() -> List[str]:
    return all_skill_aliases()


def has_semantic_terms(text: str, semantic_key: str) -> bool:
    return has_skill_terms(text, SKILL_BY_SEMANTIC_KEY[semantic_key])


def alternation_for(semantic_key: str) -> str:
    return skill_alias_alternation(SKILL_BY_SEMANTIC_KEY[semantic_key])
