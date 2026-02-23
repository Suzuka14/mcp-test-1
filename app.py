"""
Natural Language MSSQL Query Assistant
Streamlit chat UI powered by Claude (Anthropic) + MCP tools.
Supports multiple MSSQL databases simultaneously — Claude queries whichever
database(s) are needed to answer each question.
"""

import asyncio
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic
import logging
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from db import configured_databases, get_all_schemas, test_connection

load_dotenv()

logging.basicConfig(
    stream=sys.stderr,
    level=logging.DEBUG,
    format="[APP] %(asctime)s %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ─── Config ────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NL SQL Query",
    page_icon="🗄️",
    layout="wide",
)

MODEL            = "claude-sonnet-4-6"
MAX_LOOP         = 10
MCP_SERVER       = str(Path(__file__).parent / "mcp_server.py")
MAX_SCHEMA_CHARS = 80_000   # ~20k tokens — keeps total system prompt well under 30k


# ─── MCP helpers ───────────────────────────────────────────────────────────────

def _run_async(coro):
    """Run an async coroutine from Streamlit's sync context via a dedicated thread."""
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(asyncio.run, coro)
        try:
            return future.result()
        except ExceptionGroup as eg:
            # Unwrap anyio TaskGroup exceptions to expose the real error
            raise eg.exceptions[0] from eg


def _mcp_params() -> StdioServerParameters:
    return StdioServerParameters(
        command=sys.executable,
        args=[MCP_SERVER],
        env=dict(os.environ),
    )


def _mcp_to_anthropic(tool) -> dict:
    schema = {k: v for k, v in (tool.inputSchema or {}).items()
              if k not in ("$schema", "title")}
    return {
        "name":         tool.name,
        "description":  tool.description or "",
        "input_schema": schema,
    }


def _parse_tool_result(tool_name: str, tool_input: dict, result_text: str) -> dict:
    """Convert an MCP tool result into display metadata for Streamlit."""
    conn   = tool_input.get("db_name", "")
    sql_db = tool_input.get("sql_database", "")
    db     = f"{conn}/{sql_db}" if sql_db else conn

    if tool_name == "execute_sql":
        try:
            data = json.loads(result_text)
        except (json.JSONDecodeError, ValueError):
            return {
                "tool":        "execute_sql",
                "ok":          False,
                "db_name":     db,
                "query":       tool_input.get("query", ""),
                "explanation": tool_input.get("explanation", "Query"),
                "error":       result_text,
            }
        if not data.get("ok"):
            return {
                "tool":        "execute_sql",
                "ok":          False,
                "db_name":     db,
                "query":       tool_input.get("query", ""),
                "explanation": tool_input.get("explanation", "Query"),
                "error":       data.get("error", "Unknown error"),
            }
        df = pd.DataFrame(data["rows"]) if data.get("rows") else pd.DataFrame()
        return {
            "tool":        "execute_sql",
            "ok":          True,
            "db_name":     db,
            "query":       tool_input.get("query", ""),
            "explanation": tool_input.get("explanation", "Query"),
            "df":          df,
            "row_count":   data.get("row_count", 0),
            "was_limited": data.get("was_limited", False),
        }

    if tool_name == "get_schema_info":
        return {
            "tool":       "get_schema_info",
            "db_name":    db,
            "table_name": tool_input.get("table_name", ""),
            "content":    result_text,
        }

    return {"tool": tool_name, "raw": result_text}


# ─── System prompt ─────────────────────────────────────────────────────────────

def _build_system_prompt(schemas: dict[str, dict[str, str]]) -> str:
    # schemas = {"DB1": {"SalesDB": "...", "HRDB": "..."}, "DB2": {...}}
    server_lines = []
    for conn, dbs in schemas.items():
        db_names = ", ".join(dbs.keys()) or "(none found)"
        server_lines.append(f"  - {conn}: {db_names}")
    server_list = "\n".join(server_lines)

    total = sum(len(dbs) for dbs in schemas.values())

    sections = []
    for conn, dbs in schemas.items():
        for sql_db, schema in dbs.items():
            sections.append(f"=== {conn} / {sql_db} ===\n{schema}")
    schema_text = "\n\n".join(sections)

    if len(schema_text) > MAX_SCHEMA_CHARS:
        schema_text = schema_text[:MAX_SCHEMA_CHARS] + (
            f"\n\n... (truncated — {len(sections)} databases loaded, "
            "call get_schema_info to inspect any specific table)"
        )

    return f"""You are an expert Microsoft SQL Server (T-SQL) data analyst for Sunmarke school's Student Information Management System (SIMS).

Domain knowledge:
- The databases contain student records: demographics, admissions, attendance, courses, enrollments, and grades.
- Each student has a unique student_id that links their records across all tables.
- Attendance marks are single characters: M (present), O (absent), B (late), / (half-day), etc.
- "Active students" means currently enrolled — look for a status or active flag column.
- Table and column names may be abbreviated (e.g. "std" = student, "att" = attendance, "enr" = enrollment).
  Read names carefully and use the foreign key relationships in the schema to understand how tables join.

You have access to {total} SQL database(s) across {len(schemas)} server connection(s):
{server_list}

Each execute_sql / get_schema_info call requires TWO parameters:
  - db_name:      the server connection label (e.g. "DB1")
  - sql_database: the SQL database name within that server (e.g. "SalesDB")

Rules:
- NEVER ask the user which database, table, or column to use. Always infer from the schema and domain knowledge above.
- If the right table is ambiguous, pick the most likely one and state your assumption.
- You can query across multiple databases and servers in one response.
- Always inspect the FK relationships shown in the schema to determine correct JOIN keys.
- Never use INSERT, UPDATE, DELETE, DROP, TRUNCATE, or any DML/DDL — SELECT only.
- If results might be large, add TOP N or appropriate WHERE filters.
- execute_sql returns JSON:
    {{"ok": true,  "columns": [...], "rows": [...], "row_count": N, "was_limited": bool}}
    {{"ok": false, "error": "..."}}
  Parse this and explain results clearly. Mention if was_limited is true.
- If a query fails, analyse the error and try a corrected version before giving up.
- Before writing a query, call get_schema_info for any table you need column details on.
  The summary below shows table names and relationships only — column names are NOT listed here.

DATABASE TABLES (table names, row counts, foreign key relationships):
(Call get_schema_info with db_name + sql_database + table_name to get column details before querying)
{schema_text}"""


# ─── Core query loop ───────────────────────────────────────────────────────────

def _count_tokens_approx(text: str) -> int:
    """Rough token estimate: ~4 chars per token."""
    return len(text) // 4


async def _async_run_query(
    user_input: str,
    anthropic_messages: list,
    schemas: dict[str, dict[str, str]],
) -> tuple[str, list[dict], list]:
    """Full Claude + MCP loop — one MCP subprocess per call, all DBs available."""
    system_prompt = _build_system_prompt(schemas)
    sys_tokens    = _count_tokens_approx(system_prompt)
    log.info("Starting query | system prompt ~%d tokens", sys_tokens)

    async with stdio_client(_mcp_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            mcp_tools = await session.list_tools()
            tools     = [_mcp_to_anthropic(t) for t in mcp_tools.tools]
            log.info("MCP session ready | tools available: %s", [t["name"] for t in tools])

            client   = anthropic.AsyncAnthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
            messages = list(anthropic_messages)
            messages.append({"role": "user", "content": user_input})
            steps: list[dict] = []
            final_text = ""

            for turn in range(MAX_LOOP):
                # Rough input token estimate
                input_tokens  = sys_tokens + _count_tokens_approx(str(messages))
                log.info("Turn %d | sending to Claude (~%d input tokens)", turn + 1, input_tokens)

                response = await client.messages.create(
                    model=MODEL,
                    max_tokens=8096,
                    system=system_prompt,
                    tools=tools,
                    messages=messages,
                )

                out_tokens = response.usage.output_tokens
                in_tokens  = response.usage.input_tokens
                log.info("Turn %d | Claude responded | input=%d output=%d tokens | stop=%s",
                         turn + 1, in_tokens, out_tokens, response.stop_reason)

                messages.append({"role": "assistant", "content": response.content})

                tool_uses = [b for b in response.content if b.type == "tool_use"]

                if not tool_uses:
                    text_blocks = [b for b in response.content if b.type == "text"]
                    final_text  = "\n".join(b.text for b in text_blocks)
                    log.info("Done — final answer ready (%d chars)", len(final_text))
                    break

                log.info("Turn %d | Claude wants %d tool call(s): %s",
                         turn + 1, len(tool_uses), [tu.name for tu in tool_uses])

                tool_results = []
                for tu in tool_uses:
                    tool_args   = tu.input or {}
                    log.info("  → calling MCP tool: %s(%s)", tu.name,
                             ", ".join(f"{k}={v!r}" for k, v in tool_args.items() if k != "query"))
                    mcp_result  = await session.call_tool(tu.name, tool_args)
                    result_text = "\n".join(
                        c.text for c in mcp_result.content if hasattr(c, "text")
                    )
                    log.info("  ← tool result: %d chars", len(result_text))
                    steps.append(_parse_tool_result(tu.name, tool_args, result_text))
                    tool_results.append({
                        "type":        "tool_result",
                        "tool_use_id": tu.id,
                        "content":     result_text,
                    })

                messages.append({"role": "user", "content": tool_results})

    return final_text, steps, messages


def run_query(
    user_input: str,
    anthropic_messages: list,
    schemas: dict[str, dict[str, str]],
) -> tuple[str, list[dict], list]:
    return _run_async(_async_run_query(user_input, anthropic_messages, schemas))


# ─── Rendering helpers ─────────────────────────────────────────────────────────

def render_steps(steps: list[dict], expanded: bool = False) -> None:
    for step in steps:
        if not step:
            continue
        tool   = step.get("tool")
        db_tag = f"[{step['db_name']}] " if step.get("db_name") else ""

        if tool == "execute_sql":
            if step.get("ok"):
                label = f"🔍 {db_tag}{step['explanation']}"
                with st.expander(label, expanded=expanded):
                    st.code(step["query"], language="sql")
                    df: pd.DataFrame = step["df"]
                    if not df.empty:
                        st.dataframe(df, use_container_width=True, hide_index=True)
                        suffix = " _(limited to 100 rows)_" if step.get("was_limited") else ""
                        n = step["row_count"]
                        st.caption(f"{n} row{'s' if n != 1 else ''} returned{suffix}")
                    else:
                        st.info("Query returned no rows.")
            else:
                with st.expander(f"❌ {db_tag}{step.get('explanation', 'Query failed')}", expanded=True):
                    st.code(step.get("query", ""), language="sql")
                    st.error(step.get("error", "Unknown error"))

        elif tool == "get_schema_info":
            table = step.get("table_name") or "all tables"
            with st.expander(f"📋 {db_tag}Schema: {table}", expanded=False):
                st.code(step.get("content", ""))

        else:
            with st.expander(f"🔧 {tool}", expanded=False):
                st.text(step.get("raw", ""))


# ─── Session state ─────────────────────────────────────────────────────────────

for _key, _default in [
    ("display_messages", []),
    ("claude_messages",  []),
    ("schemas",          {}),    # {db_name: {sql_db: schema_str}} — all DBs per server
    ("conn_status",      {}),    # {db_name: (ok: bool, msg: str)}
]:
    if _key not in st.session_state:
        st.session_state[_key] = _default


# ─── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("🗄️ Databases")

    available_dbs = configured_databases()

    if not available_dbs:
        st.warning("⚠️ No databases configured. Copy `.env.example` to `.env` and set DB1_SERVER etc.")
    else:
        # ── Connect All button ────────────────────────────────────────────────
        if st.button("Connect All", use_container_width=True, type="primary"):
            new_status  = {}
            new_schemas = {}
            for db in available_dbs:
                with st.spinner(f"Connecting to {db}…"):
                    ok, msg = test_connection(db_name=db)
                new_status[db] = (ok, msg)
                if ok:
                    with st.spinner(f"Discovering all databases on {db}…"):
                        new_schemas[db] = get_all_schemas(db_name=db)
            st.session_state.conn_status = new_status
            st.session_state.schemas     = new_schemas

        st.divider()

        # ── Per-DB status ─────────────────────────────────────────────────────
        for db in available_dbs:
            prefix  = db.upper()
            server  = os.getenv(f"{prefix}_SERVER", "—")
            encrypt = os.getenv(f"{prefix}_ENCRYPT", "Optional")

            status   = st.session_state.conn_status.get(db)
            db_schemas: dict = st.session_state.schemas.get(db, {})

            if status is None:
                icon = "⚪"
            elif status[0]:
                icon = "🟢"
            else:
                icon = "🔴"

            n_dbs = len(db_schemas)
            label = f"{icon} **{db}**" + (f" ({n_dbs} databases)" if n_dbs else "")
            with st.expander(label, expanded=(status is None)):
                st.caption(f"**Server:** `{server}`")
                st.caption(f"**Encrypt:** `{encrypt}`")

                if status and not status[0]:
                    st.error(status[1], icon="⚠️")

                col1, col2 = st.columns(2)
                with col1:
                    if st.button("Connect", key=f"conn_{db}", use_container_width=True):
                        with st.spinner(f"Connecting to {db}…"):
                            ok, msg = test_connection(db_name=db)
                        st.session_state.conn_status[db] = (ok, msg)
                        if ok:
                            with st.spinner("Discovering all databases…"):
                                st.session_state.schemas[db] = get_all_schemas(db_name=db)
                        else:
                            st.session_state.schemas.pop(db, None)
                        st.rerun()
                with col2:
                    if st.button("Refresh", key=f"schema_{db}", use_container_width=True):
                        if status and status[0]:
                            with st.spinner("Refreshing all schemas…"):
                                st.session_state.schemas[db] = get_all_schemas(db_name=db)
                            st.rerun()

                # Show each SQL database's schema in its own nested expander
                for sql_db, schema_str in db_schemas.items():
                    with st.expander(f"📂 {sql_db}", expanded=False):
                        st.code(schema_str)

        st.divider()

        if st.button("Clear Chat", use_container_width=True):
            st.session_state.display_messages = []
            st.session_state.claude_messages  = []
            st.rerun()


# ─── Main chat area ────────────────────────────────────────────────────────────

connected_dbs = list(st.session_state.schemas.keys())
total_sql_dbs = sum(len(v) for v in st.session_state.schemas.values())

st.title("Natural Language SQL Query")
if connected_dbs:
    parts = [f"{db} ({len(st.session_state.schemas[db])} DBs)" for db in connected_dbs]
    st.caption(f"Connected: **{', '.join(parts)}** — {total_sql_dbs} SQL databases indexed")
else:
    st.caption("No databases connected yet.")

if not connected_dbs:
    st.info("👈 Click **Connect All** in the sidebar (or connect individual databases) to get started.")
else:
    for msg in st.session_state.display_messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                render_steps(msg.get("steps", []), expanded=False)
                st.write(msg["content"])
            else:
                st.write(msg["content"])

    if prompt := st.chat_input("Ask about your data…"):
        with st.chat_message("user"):
            st.write(prompt)

        with st.chat_message("assistant"):
            status = st.status("Thinking…", expanded=True)
            with status:
                st.write("Connecting to MCP server and reading tools…")
            response_text, steps, new_claude_msgs = run_query(
                prompt,
                st.session_state.claude_messages,
                st.session_state.schemas,
            )
            # Show a compact debug summary in the status box
            system_prompt = _build_system_prompt(st.session_state.schemas)
            sys_tok = _count_tokens_approx(system_prompt)
            history_tok = _count_tokens_approx(str(new_claude_msgs))
            n_tools = len(steps)
            status.update(
                label=f"Done — {n_tools} tool call(s) | ~{sys_tok:,} system tokens | ~{history_tok:,} history tokens",
                state="complete",
                expanded=False,
            )
            render_steps(steps, expanded=True)
            st.write(response_text)

        st.session_state.display_messages.append({"role": "user", "content": prompt})
        st.session_state.display_messages.append(
            {"role": "assistant", "content": response_text, "steps": steps}
        )
        st.session_state.claude_messages = new_claude_msgs
