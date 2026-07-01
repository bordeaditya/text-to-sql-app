# Text-to-SQL Movie App

A movie-domain Text-to-SQL project using **CrewAI** as the agent framework, **PostgreSQL** as the database, and a small **Google ADK** adapter for experimentation.

![CrewAI workflow](docs/crewai_workflow.svg)

## What This App Does

- Accepts a natural-language movie question from the Streamlit UI or CLI.
- Uses an intent agent, schema skills, and SQL generation prompts to produce safe PostgreSQL `SELECT` queries.
- Executes the SQL against the movie database.
- Uses the returned rows to produce a concise human-readable answer.
- Keeps lightweight per-thread memory for query history, feedback, preferred limits, and refinements.
- Keeps reference rows and generated SQL available in collapsible UI sections.

## Tech Stack

- `crewai` for agent/task role definitions and sequential CrewAI workflow modeling.
- `google-adk` for a starter Google ADK root agent adapter.
- `streamlit` for the UI.
- `psycopg` for PostgreSQL access.
- `pydantic` for strict LLM JSON response validation.
- `openai` and `anthropic` clients, with OpenRouter support through the OpenAI-compatible endpoint.
- `uv` for environment and dependency management.

## Local Setup

```bash
cd text-to-sql-app
uv sync
```

Optional local environment file:

```bash
cp .ev.example.py .ev.py
```

Agent framework settings:

```bash
export MOVIE_SQL_AGENT_FRAMEWORK=crewai_v2
export MOVIE_SQL_CREW_V2_USE_KNOWLEDGE=false
export GOOGLE_ADK_MODEL="gemini-2.0-flash"
```

Useful LLM settings:

```bash
export MOVIE_SQL_USE_LLM=auto
export LLM_PROVIDER=openrouter
export OPENROUTER_API_KEY="your-openrouter-key"
export OPENROUTER_MODEL="openai/gpt-oss-120b:free"
```

Switch the orchestration backend:

```bash
export MOVIE_SQL_AGENT_FRAMEWORK=crewai_v2   # default; CrewAI tasks with output_pydantic and guardrails
export MOVIE_SQL_AGENT_FRAMEWORK=crewai      # CrewAI V1, also accepts cewai
export MOVIE_SQL_AGENT_FRAMEWORK=google_adk  # Google ADK backend
```

For Anthropic through OpenRouter, set an OpenRouter model such as:

```bash
export OPENROUTER_MODEL="anthropic/claude-3.5-sonnet"
```

## Run The App

```bash
uv run streamlit run streamlit_app.py --server.port 8533
```

Open:

```text
http://localhost:8533
```

## Run The CLI

```bash
uv run movie-sql "Show me top 3 highest rated movies"
```

## Run Tests

```bash
uv run pytest
```

The tests force local fallback where needed and monkeypatch LLM clients for the LLM path, so they can validate SQL generation without spending API calls.

## Database

The app expects PostgreSQL-compatible movie tables:

- `movies`: title, release date/year, color/B&W, genre, language, country, content rating, IMDb score, director, box office, budget, duration, review count, and social metrics.
- `actors`: actor name, optional birth year, and source Facebook-like count.
- `movie_cast`: movie-to-actor roles.
- `studios`: studio name and headquarters country.
- `movie_studios`: movie-to-studio production roles.

Refresh the default local database:

```bash
./refresh_local_db.sh --yes
```

The script defaults to `PGHOST=/tmp`, `PGPORT=5433`, `PGDATABASE=movies_demo`, and the current shell user. It reloads `sql/postgres_seed.sql`, which drops and recreates the movie tables.

Or load seed data manually:

```bash
psql "$DATABASE_URL" -f sql/postgres_seed.sql
```

Or use individual PostgreSQL environment variables:

```bash
export PGHOST="localhost"
export PGPORT="5433"
export PGDATABASE="movies_demo"
export PGUSER="postgres"
export PGPASSWORD="your-password"
export PGSSLMODE="prefer"
```

## Project Layout

```text
text-to-sql-app/
  pyproject.toml
  README.md
  .gitignore
  .ev.example.py
  config/
    google_adk_agents.yaml
    google_adk_tasks.yaml
  docs/
    crewai_workflow.svg
  sql/
    postgres_seed.sql
  src/text_to_sql_app/
    crews/
      movie_sql_v1/
        movie_sql_crew.py   # CrewAI V1 Flow-backed Text-to-SQL crew
        config/
          agents.yaml       # V1 agent metadata
          tasks.yaml        # V1 task metadata
        tools/
          custom_tool.py    # CrewAI-style home for deterministic tools
      movie_sql_v2/
        movie_sql_crew.py   # CrewAI V2 native Crew/Task implementation
        config/
          agents.yaml       # V2 CrewAI Agent config
          tasks.yaml        # V2 CrewAI Task config
        tools/
          custom_tool.py    # CrewAI-style home for deterministic tools
    crew_workflow.py        # Backward-compatible V1 import wrapper
    crew_v2_workflow.py     # Backward-compatible V2 import wrapper
    google_adk_agent.py     # Google ADK starter root_agent
    agent_config.py         # Agent framework env settings
    config.py               # LLM provider/model settings
    env_config.py           # Shared .ev.py/env loading helpers
    db.py                   # PostgreSQL access and table summaries
    llm_client.py           # OpenRouter/OpenAI/Anthropic JSON client
    llm_schema.py           # Pydantic response contracts
    intent_loader.py        # Supported intent catalog loader
    skill_loader.py         # Movie-domain skill retrieval
    schema_semantics.py     # Semantic aliases for schema columns
    prompt_loader.py        # Prompt template rendering
    ui.py                   # Streamlit interface
    prompts/                # Intent, SQL, and answer prompt templates
    skills/                 # Movie-domain skill files
    intents/                # Supported intents
  tests/
    test_sql_generation.py
```

## How CrewAI Is Used

The CrewAI code is arranged in the CrewAI-recommended project shape under `src/text_to_sql_app/crews/`.

- `movie_sql_v1/movie_sql_crew.py` contains the V1 Flow-backed implementation.
- `movie_sql_v1/config/agents.yaml` and `movie_sql_v1/config/tasks.yaml` document the V1 agent/task roles.
- `movie_sql_v2/movie_sql_crew.py` contains the V2 native Crew/Agent/Task implementation.
- `movie_sql_v2/config/agents.yaml` and `movie_sql_v2/config/tasks.yaml` are loaded by the V2 runtime.
- `tools/custom_tool.py` exists in both V1 and V2 crew folders as the CrewAI-style home for deterministic tools. Today, SQL validation, PostgreSQL execution, and memory updates remain Python-controlled for safety.

This project uses **CrewAI Flow** as the real orchestration layer for the Text-to-SQL pipeline. The Flow owns state, branching, short-circuit behavior, memory updates, and the deterministic steps that should not spend LLM calls.

The Flow runs these steps end to end:

1. Validate the user input and movie-domain fit.
2. Classify intent with the **Movie intent analyst** agent/task when LLM mode is available.
3. Retrieve schema skills from local skill files without an LLM call.
4. Generate SQL with the **PostgreSQL query engineer** agent/task when LLM mode is available.
5. Validate SQL deterministically and block non-`SELECT` statements.
6. Execute PostgreSQL deterministically through `psycopg`.
7. Summarize rows with the **Movie data storyteller** agent/task when LLM mode is available.
8. Store query memory and feedback for the active thread.

Expected LLM usage for a normal successful query is three calls: intent classification, SQL generation, and answer summarization. Skill retrieval, SQL validation, database execution, and memory updates are Python-controlled Flow steps, not LLM calls.

The reason for this split is safety: CrewAI handles language reasoning, while deterministic Flow methods keep SQL execution, parameter binding, DB access, and fallback behavior predictable.

## CrewAI V2

![CrewAI V2 flow](docs/crewai_v2_flow.png)

Set `MOVIE_SQL_AGENT_FRAMEWORK=crewai_v2` to run the experimental CrewAI V2 backend. V2 keeps the same deterministic validation and PostgreSQL execution guardrails, but moves the LLM-heavy responsibilities into native CrewAI `Task` definitions using:

- `output_pydantic=MovieIntentResponse`
- `output_pydantic=MovieSQLResponse`
- `output_pydantic=MovieAnswerResponse`
- task `guardrail` callbacks
- agent `guardrail` callbacks
- Crew `before_kickoff_callbacks` and `after_kickoff_callbacks`
- Crew `memory=True` and `verbose=True`

CrewAI V2 agent definitions are configured in `src/text_to_sql_app/crews/movie_sql_v2/config/agents.yaml`. That file owns each V2 agent's CrewAI-facing metadata:

- `role`
- `goal`
- `backstory`
- `allow_delegation`
- `verbose`

CrewAI V2 task definitions are configured in `src/text_to_sql_app/crews/movie_sql_v2/config/tasks.yaml`. The runtime still builds dynamic task descriptions from the active question, schema, skills, memory, and rows, while the YAML owns static task settings:

- `expected_output`
- `output_pydantic`
- `guardrail`
- `guardrail_max_retries`

V2 can optionally attach CrewAI `StringKnowledgeSource` context for schema/skills/intents:

```bash
export MOVIE_SQL_CREW_V2_USE_KNOWLEDGE=true
```

This is disabled by default because CrewAI knowledge indexing may require a configured embedding provider. Without it, schema, skills, intents, and recent history are still included directly in task descriptions.

V2 builds a Crew with all three agents (`intent`, `sql`, and `answer`) for every LLM-heavy reasoning step. The runtime still executes SQL validation and PostgreSQL access in deterministic Python between SQL generation and answer generation, so generated SQL cannot bypass the safety checks.

## Google ADK

Set `MOVIE_SQL_AGENT_FRAMEWORK=google_adk` to run the app through the Google ADK backend. The ADK backend now follows the same representation style as CrewAI V2: one top-level agent team definition with a root coordinator and three specialized sub-agents.

- `movie_intent_analyst`
- `postgresql_query_engineer`
- `movie_data_storyteller`

ADK agent definitions are configured in `config/google_adk_agents.yaml`:

- `name`
- `description`
- `instruction`

ADK task/tool responsibilities are configured in `config/google_adk_tasks.yaml`:

- `owner`
- `tools`
- `expected_output`
- `guardrail`

Google ADK does not have a literal CrewAI `Crew` object, so the project models the equivalent as a single ADK root agent with sub-agents and a shared tool surface. The root coordinator owns the whole pipeline contract, while sub-agents own the LLM-heavy reasoning responsibilities: intent classification, SQL generation, and answer summarization.

The ADK backend exposes the pipeline as ADK `FunctionTool` tools:

- `route_action_tool`
- `validate_input_tool`
- `validate_domain_tool`
- `ingest_feedback_tool`
- `classify_intent_tool`
- `retrieve_schema_skills_tool`
- `generate_sql_tool`
- `validate_sql_tool`
- `execute_sql_tool`
- `store_query_memory_tool`
- `summarize_answer_tool`

The runtime executes those tools in a fixed safe order. This keeps the implementation ADK-native at the agent/tool boundary while preserving the same deterministic safety boundary as CrewAI V2: SQL is validated before execution, only `SELECT` statements are allowed, PostgreSQL execution stays inside guarded Python code, and memory is updated after query execution. The existing LLM client continues to handle provider/model choices consistently.

## Docker

Build locally:

```bash
docker build -t text-to-sql-app .
```

Run locally:

```bash
docker run --rm -p 8501:8501 \
  -e PGHOST="host.docker.internal" \
  -e PGPORT="5433" \
  -e PGDATABASE="movies_demo" \
  -e PGUSER="postgres" \
  -e PGPASSWORD="your-password" \
  -e PGSSLMODE="prefer" \
  -e MOVIE_SQL_USE_LLM="auto" \
  -e LLM_PROVIDER="openrouter" \
  -e OPENROUTER_API_KEY="your-openrouter-key" \
  -e OPENROUTER_MODEL="openai/gpt-oss-120b:free" \
  text-to-sql-app
```

## Secrets

Do not commit local credentials. The repo ignores local env files, certificates, virtualenvs, and deployment helper scripts that may contain account-specific details.
