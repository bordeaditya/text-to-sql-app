"""Backward-compatible import path for the CrewAI V1 movie SQL crew."""
from __future__ import annotations

import sys

from text_to_sql_app.crews.movie_sql_v1 import movie_sql_crew as _movie_sql_crew

sys.modules[__name__] = _movie_sql_crew
