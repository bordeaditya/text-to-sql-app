from __future__ import annotations

import argparse
import json

from text_to_sql_app.app_workflow import run_text_to_sql, selected_framework_display_name
from text_to_sql_app.logging_config import get_logger


logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Movie text-to-SQL app.")
    parser.add_argument(
        "question",
        nargs="?",
        default="Show me top 3 highest rated movies",
        help="Natural language question to convert to SQL.",
    )
    args = parser.parse_args()

    framework_name = selected_framework_display_name()
    logger.info("cli start framework=%s question=%s", framework_name, args.question)
    result = run_text_to_sql(args.question)
    logger.info(
        "cli done intent=%s sql_source=%s rows=%s has_error=%s",
        result.get("intent"),
        result.get("sql_source", "unknown"),
        len(result.get("rows", [])),
        bool(result.get("error")),
    )
    print(f"Question: {args.question}")
    print(f"Framework: {framework_name}")
    print(f"Intent: {result.get('intent')}")
    print(f"SQL source: {result.get('sql_source', 'unknown')}")
    print(f"SQL: {result.get('sql')}")
    print(f"Answer: {result.get('answer')}")
    print("Rows:")
    print(json.dumps(result.get("rows", []), indent=2))


if __name__ == "__main__":
    main()
