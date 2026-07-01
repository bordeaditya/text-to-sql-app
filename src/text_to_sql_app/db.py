from __future__ import annotations

import os
from functools import lru_cache
from typing import Dict, List, TypedDict

import psycopg
from psycopg.rows import dict_row

from text_to_sql_app.logging_config import get_logger


logger = get_logger(__name__)

TABLE_DESCRIPTIONS = {
    "movies": (
        "One row per movie with title, release date/year, color/B&W, genre, language, country, "
        "content rating, IMDb score, director, box office, budget, duration, reviews, and social metrics."
    ),
    "actors": "Actor master table with name, optional birth year, and Facebook-like count from the source workbook.",
    "movie_cast": "Bridge table connecting movies and actors with the role name.",
    "studios": "Production studios and their headquarters country.",
    "movie_studios": "Bridge table connecting movies to studios with production role.",
}

TABLES = ["movies", "actors", "movie_cast", "studios", "movie_studios"]


class EntityCatalog(TypedDict):
    directors: List[str]
    actors: List[str]
    movies: List[str]
    studios: List[str]
    genres: List[str]
    countries: List[str]


def get_connection_config() -> Dict[str, str]:
    config = {
        "host": os.getenv("PGHOST", "/tmp"),
        "port": os.getenv("PGPORT", "5433"),
        "dbname": os.getenv("PGDATABASE", "movies_demo"),
        "user": os.getenv("PGUSER", os.getenv("USER", "")),
    }
    logger.info(
        "db connection config host=%s port=%s dbname=%s user=%s",
        config["host"],
        config["port"],
        config["dbname"],
        config["user"],
    )
    return config


def create_connection() -> psycopg.Connection:
    config = get_connection_config()
    logger.info("db connecting dbname=%s host=%s port=%s", config["dbname"], config["host"], config["port"])
    return psycopg.connect(**config, row_factory=dict_row)


@lru_cache(maxsize=1)
def load_entity_catalog() -> EntityCatalog:
    logger.info("db load_entity_catalog start")
    with create_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT DISTINCT director FROM movies ORDER BY director")
            directors = [row["director"] for row in cur.fetchall()]

            cur.execute("SELECT name FROM actors ORDER BY name")
            actors = [row["name"] for row in cur.fetchall()]

            cur.execute("SELECT title FROM movies ORDER BY title")
            movies = [row["title"] for row in cur.fetchall()]

            cur.execute("SELECT name FROM studios ORDER BY name")
            studios = [row["name"] for row in cur.fetchall()]

            cur.execute("SELECT DISTINCT lower(genre) AS genre FROM movies ORDER BY lower(genre)")
            genres = [row["genre"] for row in cur.fetchall()]

            cur.execute(
                """
                SELECT EXISTS (
                    SELECT 1
                    FROM information_schema.columns
                    WHERE table_name = 'movies'
                      AND column_name = 'country'
                ) AS has_country
                """
            )
            has_movie_country = cur.fetchone()["has_country"]

            if has_movie_country:
                cur.execute(
                    """
                    SELECT country
                    FROM (
                        SELECT hq_country AS country FROM studios
                        UNION
                        SELECT country FROM movies WHERE country IS NOT NULL
                    ) source_countries
                    ORDER BY country
                    """
                )
                countries = [row["country"] for row in cur.fetchall()]
            else:
                cur.execute("SELECT DISTINCT hq_country FROM studios ORDER BY hq_country")
                countries = [row["hq_country"] for row in cur.fetchall()]

    catalog = {
        "directors": directors,
        "actors": actors,
        "movies": movies,
        "studios": studios,
        "genres": genres,
        "countries": countries,
    }
    logger.info(
        "db load_entity_catalog done directors=%s actors=%s movies=%s studios=%s genres=%s countries=%s",
        len(directors),
        len(actors),
        len(movies),
        len(studios),
        len(genres),
        len(countries),
    )
    return catalog


def clear_entity_catalog_cache() -> None:
    logger.info("db clear_entity_catalog_cache")
    load_entity_catalog.cache_clear()


def get_system_tables_summary() -> List[Dict[str, str]]:
    logger.info("db get_system_tables_summary start")
    summaries = []
    with create_connection() as conn:
        with conn.cursor() as cur:
            for table in TABLES:
                cur.execute(f"SELECT COUNT(*) AS total FROM {table}")
                row_count = cur.fetchone()["total"]
                summaries.append(
                    {
                        "table": table,
                        "rows": row_count,
                        "summary": TABLE_DESCRIPTIONS[table],
                    }
                )
    logger.info("db get_system_tables_summary done tables=%s", len(summaries))
    return summaries
