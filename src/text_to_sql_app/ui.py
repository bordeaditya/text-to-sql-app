from __future__ import annotations

import html
import re

import streamlit as st

from text_to_sql_app.app_workflow import (
    get_memory_snapshot,
    reset_memory,
    run_text_to_sql,
    selected_framework_display_name,
)
from text_to_sql_app.db import get_system_tables_summary
from text_to_sql_app.logging_config import get_logger


logger = get_logger(__name__)


WORKFLOW_TEXT = """
Start
  -> Python Orchestrator
     -> Route query or feedback
     -> Validate input and movie domain
     -> Load thread memory and feedback
     -> Retrieve schema skills
  -> CrewAI V2 Crew
     -> Intent Agent with output_pydantic + guardrail
     -> SQL Agent with output_pydantic + SQL guardrail
     -> Answer Agent with output_pydantic + answer guardrail
  -> Python Guardrails
     -> SELECT-only SQL validation
     -> Parameter safety checks
  -> PostgreSQL Execution
  -> UI Answer + Generated SQL + Reference Rows
  -> App Thread Memory
  -> End

Important V2 behavior:
  CrewAI V2 agents do LLM reasoning only.
  Python steps handle routing, deterministic validation, SQL execution, and app memory.
  CrewAI memory is attached but deterministic/no-op to avoid hidden memory LLM calls.
  Invalid input, out-of-domain questions, or unsafe SQL short-circuit before database execution.
""".strip()

WORKFLOW_DOT = """
digraph {
    rankdir=TB;
    compound=true;
    graph [bgcolor="transparent", pad="0.10", nodesep="0.28", ranksep="0.42"];
    node [
        shape=box,
        style="rounded,filled",
        color="#94a3b8",
        fillcolor="#f8fafc",
        fontname="Helvetica",
        fontsize=11,
        margin="0.13,0.08"
    ];
    edge [
        color="#475569",
        fontname="Helvetica",
        fontsize=9,
        arrowsize=0.7,
        penwidth=1.15
    ];

    start [label="User\\nMessage", shape=oval, fillcolor="#ecfeff", color="#0891b2"];
    end [label="Chat UI\\nUpdated", shape=oval, fillcolor="#ecfeff", color="#0891b2"];

    subgraph cluster_python {
        label="Python Orchestrator";
        color="#0f766e";
        fontcolor="#0f766e";
        style="rounded,dashed";
        fillcolor="#f0fdfa";

        route [label="Route\\nquery / feedback", fillcolor="#ccfbf1", color="#0f766e"];
        validate [label="Validate\\ninput + domain", fillcolor="#f8fafc", color="#94a3b8"];
        app_memory_in [label="Load App\\nThread Memory", fillcolor="#fef3c7", color="#d97706"];
        skills [label="Retrieve\\nSchema Skills", fillcolor="#fff7ed", color="#f97316"];
    }

    subgraph cluster_crew {
        label="CrewAI V2 Crew";
        color="#4f46e5";
        fontcolor="#4338ca";
        style="rounded,filled";
        fillcolor="#eef2ff";

        intent [label="Intent Agent\\noutput_pydantic\\nintent guardrail", fillcolor="#e0e7ff", color="#6366f1"];
        sql_agent [label="SQL Agent\\noutput_pydantic\\nSQL guardrail", fillcolor="#dcfce7", color="#16a34a"];
        answer_agent [label="Answer Agent\\noutput_pydantic\\nanswer guardrail", fillcolor="#fae8ff", color="#c026d3"];
    }

    subgraph cluster_python_safety {
        label="Python Safety + Data";
        color="#b91c1c";
        fontcolor="#991b1b";
        style="rounded,dashed";

        sql_safety [label="SELECT-only\\nSQL Safety Check", fillcolor="#fef2f2", color="#ef4444"];
        postgres [label="Execute on\\nPostgreSQL", fillcolor="#dbeafe", color="#2563eb"];
        app_memory_out [label="Store Query +\\nFeedback Memory", fillcolor="#fef3c7", color="#d97706"];
    }

    crew_memory [label="CrewAI Memory\\nattached, deterministic/no-op\\n(no hidden memory LLM)", fillcolor="#f1f5f9", color="#64748b", shape=note];
    ui_artifacts [label="UI Artifacts\\nAnswer + SQL + Rows", fillcolor="#fff1f2", color="#e11d48"];
    blocked [label="Clarify / Safe Error", shape=oval, fillcolor="#fff7ed", color="#f97316"];

    start -> route;
    route -> validate;
    route -> app_memory_out [label="feedback"];
    validate -> app_memory_in;
    validate -> blocked [label="invalid / out of domain"];
    app_memory_in -> skills;
    skills -> intent [lhead=cluster_crew];
    intent -> sql_agent;
    sql_agent -> sql_safety [ltail=cluster_crew];
    sql_safety -> postgres [label="safe SELECT"];
    sql_safety -> blocked [label="unsafe"];
    postgres -> app_memory_out;
    app_memory_out -> answer_agent [lhead=cluster_crew];
    answer_agent -> ui_artifacts [ltail=cluster_crew];
    ui_artifacts -> end;
    blocked -> ui_artifacts;

    crew_memory -> intent [style=dotted, color="#64748b", label="attached"];
    crew_memory -> sql_agent [style=dotted, color="#64748b"];
    crew_memory -> answer_agent [style=dotted, color="#64748b"];
}
"""

SQL_KEYWORDS = {
    "SELECT",
    "FROM",
    "JOIN",
    "ON",
    "WHERE",
    "AND",
    "OR",
    "ORDER",
    "BY",
    "LIMIT",
    "AS",
    "ASC",
    "DESC",
    "BETWEEN",
    "LIKE",
    "COUNT",
    "LOWER",
}

SQL_TABLES = {"movies", "actors", "movie_cast", "studios", "movie_studios"}


def split_sql_csv(value: str) -> list[str]:
    items = []
    current = []
    depth = 0

    for char in value:
        if char == "(":
            depth += 1
        elif char == ")":
            depth = max(0, depth - 1)
        elif char == "," and depth == 0:
            item = "".join(current).strip()
            if item:
                items.append(item)
            current = []
            continue
        current.append(char)

    item = "".join(current).strip()
    if item:
        items.append(item)
    return items


def split_sql_conditions(value: str) -> list[tuple[str, str]]:
    tokens = re.split(r"\s+(AND|OR)\s+", value, flags=re.IGNORECASE)
    if not tokens:
        return []

    conditions: list[tuple[str, str]] = [("", tokens[0].strip())]
    pending_operator = ""
    between_needs_upper_bound = bool(re.search(r"\bBETWEEN\b", tokens[0], flags=re.IGNORECASE))

    for index in range(1, len(tokens), 2):
        operator = tokens[index].upper()
        chunk = tokens[index + 1].strip()
        if between_needs_upper_bound and operator == "AND":
            previous_operator, previous_condition = conditions[-1]
            conditions[-1] = (previous_operator, f"{previous_condition} AND {chunk}")
            between_needs_upper_bound = False
            continue

        pending_operator = operator
        conditions.append((pending_operator, chunk))
        between_needs_upper_bound = bool(re.search(r"\bBETWEEN\b", chunk, flags=re.IGNORECASE))

    return conditions


def format_sql(sql: str) -> str:
    compact = " ".join(sql.strip().split())
    if not compact:
        return ""

    compact = re.sub(r"\bORDER\s+BY\b", "\nORDER BY", compact, flags=re.IGNORECASE)
    compact = re.sub(r"\bFROM\b", "\nFROM", compact, flags=re.IGNORECASE)
    compact = re.sub(r"\b((?:LEFT|RIGHT|INNER|FULL|CROSS)\s+JOIN|JOIN)\b", r"\n\1", compact, flags=re.IGNORECASE)
    compact = re.sub(r"\bWHERE\b", "\nWHERE", compact, flags=re.IGNORECASE)
    compact = re.sub(r"\bLIMIT\b", "\nLIMIT", compact, flags=re.IGNORECASE)

    formatted_lines = []
    for raw_line in compact.splitlines():
        line = raw_line.strip()
        upper = line.upper()

        if upper.startswith("SELECT "):
            columns = split_sql_csv(line[7:])
            formatted_lines.append("SELECT")
            formatted_lines.extend(
                f"    {column}{',' if index < len(columns) - 1 else ''}"
                for index, column in enumerate(columns)
            )
        elif upper.startswith("JOIN ") or re.match(r"^(LEFT|RIGHT|INNER|FULL|CROSS)\s+JOIN\b", upper):
            join_parts = re.split(r"\s+ON\s+", line, maxsplit=1, flags=re.IGNORECASE)
            formatted_lines.append(join_parts[0])
            if len(join_parts) == 2:
                formatted_lines.append(f"    ON {join_parts[1]}")
        elif upper.startswith("WHERE "):
            conditions = split_sql_conditions(line[6:])
            formatted_lines.append("WHERE")
            for operator, condition in conditions:
                prefix = f"{operator} " if operator else ""
                formatted_lines.append(f"    {prefix}{condition}")
        elif upper.startswith("ORDER BY "):
            columns = split_sql_csv(line[9:])
            formatted_lines.append("ORDER BY")
            formatted_lines.extend(
                f"    {column}{',' if index < len(columns) - 1 else ''}"
                for index, column in enumerate(columns)
            )
        else:
            formatted_lines.append(line)

    return "\n".join(formatted_lines)


def highlight_sql(sql: str) -> str:
    parts = re.split(r"(\s+|[(),.=<>]+|%s|\d+(?:\.\d+)?)", sql)
    highlighted = []

    for part in parts:
        if not part:
            continue

        upper = part.upper()
        lower = part.lower()
        escaped = html.escape(part)

        if part.isspace():
            highlighted.append(part)
        elif upper in SQL_KEYWORDS:
            highlighted.append(f'<span class="sql-keyword">{escaped}</span>')
        elif lower in SQL_TABLES or any(lower.startswith(f"{table}.") for table in SQL_TABLES):
            highlighted.append(f'<span class="sql-table">{escaped}</span>')
        elif re.fullmatch(r"[.=<>]+|%s|\d+(?:\.\d+)?", part):
            highlighted.append(f'<span class="sql-condition">{escaped}</span>')
        else:
            highlighted.append(escaped)

    return "".join(highlighted)


def render_sql(sql: str) -> None:
    formatted_sql = format_sql(sql)
    st.html(f'<pre class="sql-panel"><code>{highlight_sql(formatted_sql)}</code></pre>')


def render_highlighted_answer(answer: str, highlights: list[str]) -> None:
    escaped_answer = html.escape(answer or "No answer available.")
    unique_highlights = []
    for highlight in highlights:
        highlight = str(highlight).strip()
        if highlight and highlight not in unique_highlights:
            unique_highlights.append(highlight)

    for highlight in sorted(unique_highlights, key=len, reverse=True):
        escaped_highlight = html.escape(highlight)
        pattern = re.compile(re.escape(escaped_highlight), flags=re.IGNORECASE)
        escaped_answer = pattern.sub(
            lambda match: f'<span class="answer-highlight">{match.group(0)}</span>',
            escaped_answer,
            count=1,
        )

    st.html(f'<div class="answer-card">{escaped_answer}</div>')


def initialize_chat_state() -> None:
    st.session_state.setdefault("chat_messages", [])
    st.session_state.setdefault("last_output", None)


def reset_chat(thread_id: str) -> None:
    logger.info("ui reset chat clicked thread_id=%s", thread_id)
    st.session_state["chat_messages"] = []
    st.session_state["last_output"] = None
    st.session_state.pop("memory_snapshot", None)
    reset_memory(thread_id)
    st.rerun()


def display_source(value: str | None) -> str:
    source = (value or "unknown").strip().lower()
    if source in {"llm", "crewai_v2_output_pydantic"}:
        return "LLM"
    if source in {"local_fallback", "python_code_fallback", "rule_based", "rules"}:
        return "Python code fallback"
    if source == "system":
        return "System response"
    return source.replace("_", " ").title()


def render_chat_messages() -> None:
    for message in st.session_state.get("chat_messages", []):
        role = message.get("role", "assistant")
        with st.chat_message(role):
            if role == "user":
                st.markdown(message.get("content", ""))
                continue

            output = message.get("output", {})
            st.caption(
                f"Intent: `{output.get('intent', 'unknown')}` | "
                f"SQL source: `{display_source(output.get('sql_source'))}` | "
                f"Answer source: `{display_source(output.get('answer_source'))}`"
            )
            render_highlighted_answer(output.get("answer", "No answer available."), output.get("answer_highlights", []))

            clarification_question = output.get("clarification_question", "")
            if clarification_question:
                st.markdown(
                    f"""
                    <div class="clarify-card">
                        <strong>Clarification needed:</strong> {html.escape(clarification_question)}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def render_latest_reference(output: dict) -> None:
    with st.expander("Generated SQL", expanded=False):
        st.caption(f"SQL source: `{display_source(output.get('sql_source'))}`")
        if output.get("sql"):
            render_sql(output["sql"])
        else:
            st.info("No SQL generated.")

    row_count = len(output.get("rows", []))
    with st.expander(f"Reference Rows ({row_count})", expanded=False):
        if output.get("error"):
            st.error(output["error"])
        elif output.get("rows"):
            st.table(output["rows"])
        else:
            st.info("No rows returned.")


@st.cache_data
def cached_system_tables_summary():
    logger.info("ui cached_system_tables_summary refresh")
    return get_system_tables_summary()


def render_sidebar(default_thread_id: str, framework_name: str) -> str:
    logger.info("ui render_sidebar default_thread_id=%s", default_thread_id)
    st.sidebar.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at 12% 12%, rgba(20, 184, 166, 0.24), transparent 24rem),
                radial-gradient(circle at 88% 4%, rgba(251, 191, 36, 0.22), transparent 22rem),
                linear-gradient(135deg, #f6f4ea 0%, #eef6f2 46%, #f8f1df 100%);
        }
        section[data-testid="stMain"] {
            background: transparent;
        }
        div[data-testid="stMainBlockContainer"] {
            background: rgba(255, 252, 242, 0.74);
            border: 1px solid rgba(120, 113, 108, 0.18);
            border-radius: 1.1rem;
            box-shadow: 0 22px 50px rgba(68, 64, 60, 0.10);
            margin-top: 1rem;
            padding: 2rem 2.2rem;
        }
        .hero-panel {
            background:
                radial-gradient(circle at 88% 18%, rgba(254, 243, 199, 0.34), transparent 13rem),
                radial-gradient(circle at 12% 92%, rgba(153, 246, 228, 0.20), transparent 16rem),
                linear-gradient(135deg, #123c3a 0%, #0f766e 54%, #92400e 100%);
            border: 1px solid rgba(255, 255, 255, 0.5);
            border-radius: 1.35rem;
            box-shadow: 0 24px 55px rgba(15, 118, 110, 0.23);
            color: #f8fafc;
            margin-bottom: 1.2rem;
            overflow: hidden;
            padding: 1.6rem 1.8rem;
            position: relative;
        }
        .hero-panel:before {
            background: rgba(255, 255, 255, 0.12);
            border-radius: 999px;
            content: "";
            height: 9rem;
            position: absolute;
            right: -3rem;
            top: -4.5rem;
            width: 9rem;
        }
        .hero-kicker {
            color: #fef3c7;
            font-size: 0.76rem;
            font-weight: 800;
            letter-spacing: 0.14em;
            margin-bottom: 0.35rem;
            text-transform: uppercase;
        }
        .hero-title {
            color: #ffffff;
            font-size: clamp(2rem, 4vw, 3.25rem);
            font-weight: 900;
            letter-spacing: -0.055em;
            line-height: 0.98;
            margin: 0;
        }
        .hero-copy {
            color: #ecfeff;
            font-size: 1rem;
            margin-top: 0.8rem;
            max-width: 46rem;
        }
        .query-tip {
            background: rgba(236, 253, 245, 0.86);
            border: 1px solid rgba(20, 184, 166, 0.24);
            border-radius: 0.85rem;
            color: #134e4a;
            font-style: italic;
            margin-bottom: 1rem;
            padding: 0.85rem 1rem;
        }
        .sql-panel {
            background:
                linear-gradient(135deg, rgba(28, 25, 23, 0.98), rgba(19, 78, 74, 0.96));
            border: 1px solid rgba(45, 212, 191, 0.34);
            border-radius: 1rem;
            box-shadow: 0 18px 45px rgba(15, 23, 42, 0.18);
            color: #ecfeff;
            font-size: 0.94rem;
            line-height: 1.6;
            overflow-x: auto;
            padding: 1rem 1.1rem;
            white-space: pre-wrap;
            word-break: break-word;
        }
        .sql-keyword {
            color: #5eead4;
            font-weight: 800;
        }
        .sql-table {
            color: #fde68a;
            font-weight: 700;
        }
        .sql-condition {
            color: #fb923c;
            font-weight: 750;
        }
        div[data-testid="stTextArea"] textarea:disabled {
            -webkit-text-fill-color: #172554;
            background:
                linear-gradient(135deg, rgba(239, 246, 255, 0.98), rgba(255, 247, 237, 0.92));
            border: 1px solid rgba(220, 38, 38, 0.22);
            border-radius: 0.95rem;
            box-shadow: 0 14px 32px rgba(15, 23, 42, 0.08);
            color: #172554;
            font-size: 1rem;
            line-height: 1.55;
            opacity: 1;
        }
        .answer-card {
            background:
                linear-gradient(180deg, rgba(255, 251, 235, 0.96), rgba(240, 253, 250, 0.96));
            border: 1px solid rgba(20, 83, 45, 0.14);
            border-left: 4px solid #0f766e;
            border-radius: 0.85rem;
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.06);
            color: #1e293b;
            font-size: 1.02rem;
            font-weight: 500;
            line-height: 1.64;
            margin-bottom: 0.75rem;
            padding: 1rem 1.1rem;
        }
        .answer-highlight {
            background: rgba(204, 251, 241, 0.58);
            border: 1px solid rgba(15, 118, 110, 0.22);
            border-radius: 0.32rem;
            color: #115e59;
            font-weight: 750;
            padding: 0.01rem 0.22rem;
        }
        .clarify-card {
            background: rgba(240, 253, 244, 0.74);
            border: 1px solid rgba(34, 197, 94, 0.2);
            border-radius: 0.85rem;
            color: #14532d;
            line-height: 1.5;
            margin: 0.35rem 0 0.9rem;
            padding: 0.85rem 1rem;
        }
        .clarify-card strong {
            color: #166534;
        }
        .refinement-panel {
            background: rgba(255, 255, 255, 0.66);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 0.85rem;
            box-shadow: 0 8px 22px rgba(15, 23, 42, 0.045);
            margin: -0.25rem 0 1rem;
            padding: 0.8rem 0.9rem;
        }
        .refinement-title {
            color: #334155;
            font-size: 0.86rem;
            font-weight: 800;
            margin-bottom: 0.15rem;
        }
        .refinement-copy {
            color: #64748b;
            font-size: 0.82rem;
            line-height: 1.35;
            margin-bottom: 0.55rem;
        }
        div[data-testid="stTable"] {
            background: #ffffff;
            border: 1px solid rgba(15, 23, 42, 0.14);
            border-radius: 0.95rem;
            box-shadow: 0 16px 35px rgba(15, 23, 42, 0.09);
            overflow: hidden;
            padding: 0.25rem;
        }
        div[data-testid="stTable"] table {
            background: #ffffff;
            color: #0f172a;
            border-collapse: collapse;
            width: 100%;
        }
        div[data-testid="stTable"] thead tr {
            background: linear-gradient(180deg, #eff6ff 0%, #dbeafe 100%);
        }
        div[data-testid="stTable"] th {
            color: #0f172a;
            font-weight: 850;
            border-bottom: 1px solid rgba(37, 99, 235, 0.22);
        }
        div[data-testid="stTable"] td {
            background: #ffffff;
            color: #1e293b;
            border-bottom: 1px solid rgba(148, 163, 184, 0.24);
        }
        div[data-testid="stTable"] tbody tr:nth-child(even) td {
            background: #f8fafc;
        }
        div[data-testid="stTable"] tbody tr:hover td {
            background: #fff7ed;
        }
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #f4f1e8 0%, #e6f4ef 54%, #fff7ed 100%);
        }
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] span {
            color: #1e293b;
        }
        .sidebar-kicker {
            color: #0f766e;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            margin-bottom: 0.15rem;
            text-transform: uppercase;
        }
        .sidebar-title {
            color: #0f172a;
            font-size: 1.28rem;
            font-weight: 800;
            line-height: 1.1;
            margin-bottom: 0.75rem;
        }
        .table-card {
            border: 1px solid rgba(15, 118, 110, 0.18);
            border-radius: 0.75rem;
            margin: 0.45rem 0;
            padding: 0.65rem 0.7rem;
            background: rgba(255, 251, 235, 0.78);
            box-shadow: 0 8px 20px rgba(15, 23, 42, 0.06);
        }
        .table-name {
            color: #0f172a;
            font-weight: 800;
        }
        .table-rows {
            color: #0f766e;
            font-size: 0.76rem;
            font-weight: 700;
        }
        .table-summary {
            color: #475569;
            font-size: 0.78rem;
            line-height: 1.35;
            margin-top: 0.25rem;
        }
        .memory-card {
            border-left: 3px solid #0f766e;
            background: rgba(255, 255, 255, 0.78);
            color: #1e293b;
            border-radius: 0.6rem;
            padding: 0.65rem;
            box-shadow: 0 8px 20px rgba(15, 23, 42, 0.06);
        }
        div[data-testid="stChatMessage"] {
            background: rgba(255, 251, 235, 0.58);
            border: 1px solid rgba(15, 118, 110, 0.12);
            border-radius: 1rem;
            box-shadow: 0 12px 28px rgba(68, 64, 60, 0.06);
            margin-bottom: 0.7rem;
            padding: 0.35rem;
        }
        div[data-testid="stChatInput"] textarea {
            background: rgba(255, 255, 255, 0.92);
            border: 1px solid rgba(15, 118, 110, 0.22);
        }
        </style>
        """
        + f"""
        <div class="sidebar-kicker">{framework_name} Lab</div>
        <div class="sidebar-title">Control Panel</div>
        """,
        unsafe_allow_html=True,
    )

    thread_id = st.sidebar.text_input("Memory Thread ID", value=default_thread_id)

    with st.sidebar.expander("Agent Workflow View", expanded=True):
        view_mode = st.radio("View mode", ["Diagram", "Steps"], horizontal=True, label_visibility="collapsed")
        if view_mode == "Diagram":
            st.graphviz_chart(WORKFLOW_DOT, width="stretch")
        else:
            st.code(WORKFLOW_TEXT, language="text")

    with st.sidebar.expander("System Tables", expanded=False):
        st.caption("Movie-domain tables available to the SQL generator.")
        for table in cached_system_tables_summary():
            st.markdown(
                f"""
                <div class="table-card">
                    <div class="table-name">{table['table']}</div>
                    <div class="table-rows">{table['rows']} rows</div>
                    <div class="table-summary">{table['summary']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with st.sidebar.expander("Memory State", expanded=False):
        if st.button("Refresh memory state"):
            logger.info("ui memory refresh clicked thread_id=%s", thread_id)
            st.session_state["memory_snapshot"] = get_memory_snapshot(thread_id)
        memory_snapshot = st.session_state.get("memory_snapshot")
        if memory_snapshot:
            st.markdown(
                f"""
                <div class="memory-card">
                    <strong>Thread</strong><br>{memory_snapshot['thread_id']}<br><br>
                    <strong>Preferred limit</strong>: {memory_snapshot['preferred_limit']}<br>
                    <strong>Past queries</strong>: {memory_snapshot['query_count']}<br>
                    <strong>Feedback entries</strong>: {memory_snapshot['feedback_count']}
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.caption("Click refresh to inspect the current thread memory.")

    return thread_id


def main() -> None:
    logger.info("ui main render start")
    framework_name = selected_framework_display_name()
    st.set_page_config(page_title=f"{framework_name} Text-to-SQL App", layout="wide")
    initialize_chat_state()

    thread_id = render_sidebar("default-user-1", framework_name)
    logger.info("ui thread selected thread_id=%s", thread_id)

    st.markdown(
        f"""
        <section class="hero-panel">
            <h1 class="hero-title">{framework_name}: Text To SQL</h1>
        </section>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="query-tip">
            Chat naturally with the movie database. Tip: Try 'Show me all actors', 'Show me top 3 highest rated movies',
            'Show cast of Inception', or 'All the movies and their actors,
            where movie rating is between 7 to 9'. Use Reset Chat to clear this conversation.
        </div>
        """,
        unsafe_allow_html=True,
    )

    reset_column, spacer_column = st.columns([1, 5])
    with reset_column:
        if st.button("Reset Chat", width="stretch"):
            reset_chat(thread_id)
    with spacer_column:
        st.caption("The chat context stays active for this thread until reset or app restart.")

    prompt = st.chat_input("Ask a movie database question...")
    if prompt:
        logger.info("ui chat prompt submitted thread_id=%s question=%s", thread_id, prompt)
        st.session_state["chat_messages"].append({"role": "user", "content": prompt})
        output = run_text_to_sql(prompt, thread_id=thread_id, action="query")
        output_dict = dict(output)
        st.session_state["last_output"] = output_dict
        st.session_state["chat_messages"].append({"role": "assistant", "output": output_dict})
        logger.info(
            "ui chat response completed thread_id=%s intent=%s sql_source=%s rows=%s has_error=%s",
            thread_id,
            output.get("intent", ""),
            output.get("sql_source", "none"),
            len(output.get("rows", [])),
            bool(output.get("error")),
        )
        st.rerun()

    if not st.session_state["chat_messages"]:
        with st.chat_message("assistant"):
            st.markdown("Ask me about movies, actors, studios, ratings, release years, or box office numbers.")

    render_chat_messages()

    output = st.session_state.get("last_output")
    if output:
        st.subheader("Latest Query Details")
        render_latest_reference(output)


if __name__ == "__main__":
    main()
