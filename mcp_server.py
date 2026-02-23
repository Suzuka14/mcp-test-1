"""
MCP server for MSSQL natural language querying.

Exposes two tools:
  - get_schema_info  : returns database schema as formatted text
  - execute_sql      : runs a SELECT query, returns JSON results

Both tools accept a db_name parameter so Claude can target any configured
database (DB1, DB2, …) in a single session.

Run standalone (stdio transport):
    python mcp_server.py
"""

import sys
from pathlib import Path

# Ensure the project directory is on sys.path so `db` can be imported
# regardless of the working directory when launched as a subprocess by app.py.
_PROJECT_DIR = str(Path(__file__).parent)
if _PROJECT_DIR not in sys.path:
    sys.path.insert(0, _PROJECT_DIR)

import json
import os
from datetime import date, datetime
from decimal import Decimal

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

from db import configured_databases, execute_sql_query, get_schema, list_databases

load_dotenv()

mcp = FastMCP("MSSQL Query Tools")

_AVAILABLE_DBS = configured_databases()


def _safe(v) -> object:
    """Convert non-JSON-serialisable DB values to safe Python primitives."""
    if v is None:
        return None
    if isinstance(v, (datetime, date)):
        return v.isoformat()
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, (int, float, str, bool)):
        return v
    return str(v)


def _validate_db(db_name: str) -> str | None:
    """Return an error string if db_name is not configured, else None."""
    if db_name not in _AVAILABLE_DBS:
        return (
            f"Unknown database '{db_name}'. "
            f"Available: {', '.join(_AVAILABLE_DBS) or 'none configured'}."
        )
    return None


@mcp.tool()
def list_server_databases(db_name: str) -> str:
    """
    List all user databases available on the server.
    Useful when the specific database name is unknown.

    Args:
        db_name: Named connection to use (e.g. "DB1" or "DB2") — connects to the
                 server and lists databases from there.
    """
    err = _validate_db(db_name)
    if err:
        return err
    dbs = list_databases(db_name=db_name)
    return "\n".join(dbs) if dbs else "No user databases found."


@mcp.tool()
def get_schema_info(db_name: str, sql_database: str = "", table_name: str = "") -> str:
    """
    Get the schema for a specific SQL database (tables, columns, data types, primary keys).

    Args:
        db_name:      Server connection to use (e.g. "DB1" or "DB2").
        sql_database: Name of the SQL database to inspect (e.g. "SalesDB"). Required.
        table_name:   Optional — specific table to inspect. Leave empty for all tables.
    """
    err = _validate_db(db_name)
    if err:
        return err
    return get_schema(
        table_name.strip() or None,
        db_name=db_name,
        database=sql_database or None,
    )


@mcp.tool()
def execute_sql(db_name: str, sql_database: str, query: str, explanation: str = "Query") -> str:
    """
    Execute a T-SQL SELECT query against a specific database on an MSSQL server.
    Results are capped at 100 rows. Only SELECT and WITH (CTE) queries are allowed.

    Returns JSON:
      {"ok": true,  "columns": [...], "rows": [...], "row_count": N, "was_limited": bool}
      {"ok": false, "error": "..."}

    Args:
        db_name:      Server connection to use (e.g. "DB1" or "DB2").
        sql_database: Name of the SQL database to query (e.g. "SalesDB"). Required.
        query:        T-SQL SELECT query to execute.
        explanation:  One-line description of what this query retrieves.
    """
    err = _validate_db(db_name)
    if err:
        return json.dumps({"ok": False, "error": err})

    result = execute_sql_query(query, db_name=db_name, database=sql_database or None)

    if "error" in result:
        return json.dumps({"ok": False, "error": result["error"]})

    safe_rows = [
        {k: _safe(v) for k, v in row.items()} for row in result["rows"]
    ]
    return json.dumps(
        {
            "ok":          True,
            "columns":     result["columns"],
            "rows":        safe_rows,
            "row_count":   result["row_count"],
            "was_limited": result["was_limited"],
        }
    )


if __name__ == "__main__":
    mcp.run()
