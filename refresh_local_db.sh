#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Refresh the local movie PostgreSQL database from sql/postgres_seed.sql.

Usage:
  ./refresh_local_db.sh --yes

Optional environment overrides:
  PGHOST       default: /tmp
  PGPORT       default: 5433
  PGDATABASE   default: movies_demo
  PGUSER       default: current shell user

Examples:
  ./refresh_local_db.sh --yes
  PGPORT=5432 PGUSER=postgres ./refresh_local_db.sh --yes

Note:
  This reloads sql/postgres_seed.sql, which drops and recreates the movie tables.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ "${1:-}" != "--yes" ]]; then
  usage
  echo
  echo "Refusing to refresh without --yes because this recreates local movie tables." >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SEED_FILE="$SCRIPT_DIR/sql/postgres_seed.sql"

if [[ ! -f "$SEED_FILE" ]]; then
  echo "Seed file not found: $SEED_FILE" >&2
  exit 1
fi

if ! command -v psql >/dev/null 2>&1; then
  echo "psql is not installed or not on PATH." >&2
  exit 1
fi

if ! command -v createdb >/dev/null 2>&1; then
  echo "createdb is not installed or not on PATH." >&2
  exit 1
fi

export PGHOST="${PGHOST:-/tmp}"
export PGPORT="${PGPORT:-5433}"
export PGDATABASE="${PGDATABASE:-movies_demo}"
export PGUSER="${PGUSER:-${USER:-}}"

if [[ -z "$PGUSER" ]]; then
  echo "PGUSER is empty. Set PGUSER and try again." >&2
  exit 1
fi

echo "Refreshing local PostgreSQL database:"
echo "  host:     $PGHOST"
echo "  port:     $PGPORT"
echo "  database: $PGDATABASE"
echo "  user:     $PGUSER"
echo "  seed:     $SEED_FILE"
echo

if ! psql -d postgres -v ON_ERROR_STOP=1 -Atc "SELECT 1 FROM pg_database WHERE datname = '$PGDATABASE'" | grep -q 1; then
  echo "Database '$PGDATABASE' does not exist. Creating it..."
  createdb "$PGDATABASE"
fi

echo "Loading seed data..."
psql -d "$PGDATABASE" -v ON_ERROR_STOP=1 -f "$SEED_FILE"

echo
echo "Loaded row counts:"
psql -d "$PGDATABASE" -Atc "
SELECT 'movies', count(*) FROM movies
UNION ALL SELECT 'actors', count(*) FROM actors
UNION ALL SELECT 'studios', count(*) FROM studios
UNION ALL SELECT 'movie_cast', count(*) FROM movie_cast
UNION ALL SELECT 'movie_studios', count(*) FROM movie_studios
ORDER BY 1;
"

echo
echo "Local database refresh complete."
