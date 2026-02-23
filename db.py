"""
MSSQL database utilities: connection, schema discovery, query execution.
Supports multiple named databases (DB1, DB2, …) configured via environment variables.
"""

import os
from datetime import datetime, date
from decimal import Decimal
from typing import Optional

import pyodbc

MAX_ROWS = 100


def _get_connection(db_name: str = "DB1", database: str = None) -> pyodbc.Connection:
    """
    Create an MSSQL connection for the given named database.
    Config is read from {DB_NAME}_* environment variables, e.g. DB1_SERVER.
    Pass `database` to override the {DB_NAME}_DATABASE env var for this connection.
    """
    prefix = db_name.upper()

    server   = os.getenv(f"{prefix}_SERVER")
    database = database or os.getenv(f"{prefix}_DATABASE") or None
    username = os.getenv(f"{prefix}_USERNAME")
    password = os.getenv(f"{prefix}_PASSWORD")
    driver   = os.getenv(f"{prefix}_DRIVER", "ODBC Driver 17 for SQL Server")
    encrypt  = os.getenv(f"{prefix}_ENCRYPT", "Optional")
    trust    = os.getenv(f"{prefix}_TRUST_SERVER_CERT", "yes")

    missing = [
        k for k, v in {
            f"{prefix}_SERVER":   server,
            f"{prefix}_USERNAME": username,
            f"{prefix}_PASSWORD": password,
        }.items()
        if not v
    ]
    if missing:
        raise ValueError(f"Missing environment variables: {', '.join(missing)}")

    conn_str = (
        f"DRIVER={{{driver}}};"
        f"SERVER={server};"
        + (f"DATABASE={database};" if database else "")
        + f"UID={username};"
        f"PWD={password};"
        f"Encrypt={encrypt};"
        f"TrustServerCertificate={trust};"
    )
    return pyodbc.connect(conn_str, timeout=15)


def configured_databases() -> list[str]:
    """Return names of all databases that have at least DB_SERVER configured."""
    dbs = []
    for key, val in os.environ.items():
        if key.endswith("_SERVER") and val:
            name = key[: -len("_SERVER")]  # e.g. "DB1"
            if name and name.isidentifier():
                dbs.append(name)
    return sorted(dbs)


def list_databases(db_name: str = "DB1") -> list[str]:
    """Return the names of all user databases on the server."""
    try:
        conn = _get_connection(db_name)
        cursor = conn.cursor()
        # HAS_DBACCESS filters to only databases this login can actually connect to,
        # avoiding permission errors when we later try to read each database's schema.
        cursor.execute(
            "SELECT name FROM sys.databases "
            "WHERE database_id > 4 AND state_desc = 'ONLINE' "
            "  AND HAS_DBACCESS(name) = 1 "
            "ORDER BY name"
        )
        dbs = [row[0] for row in cursor.fetchall()]
        conn.close()
        return dbs
    except Exception as e:
        return [f"Error: {e}"]


def test_connection(db_name: str = "DB1") -> tuple[bool, str]:
    """Test the database connection. Returns (success, message)."""
    try:
        conn = _get_connection(db_name)
        cursor = conn.cursor()
        cursor.execute("SELECT @@VERSION, DB_NAME()")
        version_str, db_label = cursor.fetchone()
        conn.close()
        short_version = version_str.split("\n")[0].strip()
        return True, f"Connected to '{db_label}' — {short_version}"
    except Exception as e:
        return False, str(e)


def get_schema(table_name: Optional[str] = None, db_name: str = "DB1", database: str = None) -> str:
    """
    Return the database schema as a formatted string suitable for the LLM.
    If table_name is given, return info for that table only.
    Pass `database` to connect to a specific SQL database on the server.
    """
    try:
        conn = _get_connection(db_name, database=database)
        cursor = conn.cursor()

        if table_name:
            cursor.execute(
                """
                SELECT
                    c.COLUMN_NAME,
                    c.DATA_TYPE,
                    c.CHARACTER_MAXIMUM_LENGTH,
                    c.IS_NULLABLE,
                    CASE WHEN pk.COLUMN_NAME IS NOT NULL THEN 'YES' ELSE 'NO' END AS IS_PK
                FROM INFORMATION_SCHEMA.COLUMNS c
                LEFT JOIN (
                    SELECT ku.TABLE_SCHEMA, ku.TABLE_NAME, ku.COLUMN_NAME
                    FROM INFORMATION_SCHEMA.TABLE_CONSTRAINTS tc
                    JOIN INFORMATION_SCHEMA.KEY_COLUMN_USAGE ku
                        ON tc.CONSTRAINT_NAME = ku.CONSTRAINT_NAME
                        AND tc.TABLE_SCHEMA = ku.TABLE_SCHEMA
                    WHERE tc.CONSTRAINT_TYPE = 'PRIMARY KEY'
                ) pk ON c.TABLE_SCHEMA = pk.TABLE_SCHEMA
                    AND c.TABLE_NAME = pk.TABLE_NAME
                    AND c.COLUMN_NAME = pk.COLUMN_NAME
                WHERE c.TABLE_NAME = ?
                ORDER BY c.ORDINAL_POSITION
                """,
                table_name,
            )
            rows = cursor.fetchall()
            conn.close()
            if not rows:
                return f"Table '{table_name}' not found."
            lines = [f"Table: {table_name}"]
            for col, dtype, max_len, nullable, is_pk in rows:
                type_str = f"{dtype}({max_len})" if max_len and max_len != -1 else dtype
                pk_tag   = " [PK]" if is_pk == "YES" else ""
                null_tag = "" if nullable == "YES" else " NOT NULL"
                lines.append(f"  - {col}: {type_str}{pk_tag}{null_tag}")
            return "\n".join(lines)

        # All tables with columns
        cursor.execute(
            """
            SELECT
                t.TABLE_SCHEMA,
                t.TABLE_NAME,
                c.COLUMN_NAME,
                c.DATA_TYPE,
                c.CHARACTER_MAXIMUM_LENGTH,
                c.IS_NULLABLE,
                CASE WHEN pk.COLUMN_NAME IS NOT NULL THEN 'YES' ELSE 'NO' END AS IS_PK
            FROM INFORMATION_SCHEMA.TABLES t
            JOIN INFORMATION_SCHEMA.COLUMNS c
                ON t.TABLE_NAME = c.TABLE_NAME AND t.TABLE_SCHEMA = c.TABLE_SCHEMA
            LEFT JOIN (
                SELECT ku.TABLE_SCHEMA, ku.TABLE_NAME, ku.COLUMN_NAME
                FROM INFORMATION_SCHEMA.TABLE_CONSTRAINTS tc
                JOIN INFORMATION_SCHEMA.KEY_COLUMN_USAGE ku
                    ON tc.CONSTRAINT_NAME = ku.CONSTRAINT_NAME
                    AND tc.TABLE_SCHEMA = ku.TABLE_SCHEMA
                WHERE tc.CONSTRAINT_TYPE = 'PRIMARY KEY'
            ) pk ON c.TABLE_SCHEMA = pk.TABLE_SCHEMA
                AND c.TABLE_NAME = pk.TABLE_NAME
                AND c.COLUMN_NAME = pk.COLUMN_NAME
            WHERE t.TABLE_TYPE = 'BASE TABLE'
            ORDER BY t.TABLE_SCHEMA, t.TABLE_NAME, c.ORDINAL_POSITION
            """
        )
        rows = cursor.fetchall()

        if not rows:
            conn.close()
            return "No base tables found in the database."

        # Row counts per table
        row_counts: dict[str, int] = {}
        try:
            cursor.execute(
                """
                SELECT s.name, t.name, SUM(p.rows)
                FROM sys.tables t
                JOIN sys.schemas s ON t.schema_id = s.schema_id
                JOIN sys.partitions p ON t.object_id = p.object_id
                WHERE p.index_id IN (0, 1)
                GROUP BY s.name, t.name
                """
            )
            for tbl_schema, tbl_name, cnt in cursor.fetchall():
                row_counts[f"{tbl_schema}.{tbl_name}"] = cnt or 0
        except Exception:
            pass  # row counts are best-effort

        # Foreign key relationships
        fk_lines: dict[str, list[str]] = {}
        try:
            cursor.execute(
                """
                SELECT
                    fk_s.name  AS fk_schema,
                    fk_t.name  AS fk_table,
                    fk_c.name  AS fk_col,
                    pk_s.name  AS pk_schema,
                    pk_t.name  AS pk_table,
                    pk_c.name  AS pk_col
                FROM sys.foreign_key_columns fkc
                JOIN sys.tables  fk_t ON fkc.parent_object_id     = fk_t.object_id
                JOIN sys.schemas fk_s ON fk_t.schema_id           = fk_s.schema_id
                JOIN sys.columns fk_c ON fkc.parent_object_id     = fk_c.object_id
                                     AND fkc.parent_column_id     = fk_c.column_id
                JOIN sys.tables  pk_t ON fkc.referenced_object_id = pk_t.object_id
                JOIN sys.schemas pk_s ON pk_t.schema_id           = pk_s.schema_id
                JOIN sys.columns pk_c ON fkc.referenced_object_id = pk_c.object_id
                                     AND fkc.referenced_column_id = pk_c.column_id
                ORDER BY fk_s.name, fk_t.name, fk_c.name
                """
            )
            for fk_s, fk_t, fk_c, pk_s, pk_t, pk_c in cursor.fetchall():
                key = f"{fk_s}.{fk_t}"
                fk_lines.setdefault(key, []).append(
                    f"  → FK: {fk_c} → {pk_s}.{pk_t}.{pk_c}"
                )
        except Exception:
            pass  # FK info is best-effort

        conn.close()

        tables: dict[str, list[str]] = {}
        for schema, table, col, dtype, max_len, nullable, is_pk in rows:
            key = f"{schema}.{table}"
            type_str = f"{dtype}({max_len})" if max_len and max_len != -1 else dtype
            pk_tag   = " [PK]" if is_pk == "YES" else ""
            null_tag = "" if nullable == "YES" else " NOT NULL"
            tables.setdefault(key, []).append(f"  - {col}: {type_str}{pk_tag}{null_tag}")

        lines = []
        for tbl, cols in tables.items():
            count = row_counts.get(tbl)
            count_tag = f" ({count:,} rows)" if count is not None else ""
            lines.append(f"\nTable: {tbl}{count_tag}")
            lines.extend(cols)
            lines.extend(fk_lines.get(tbl, []))
        return "\n".join(lines)

    except Exception as e:
        return f"Error fetching schema: {e}"


def get_table_summary(db_name: str = "DB1", database: str = None) -> str:
    """
    Return a compact table listing: names, row counts, and FK relationships.
    No column details — keeps token count small for LLM system prompts.
    Claude can call get_schema_info() on-demand for column details.
    """
    try:
        conn = _get_connection(db_name, database=database)
        cursor = conn.cursor()

        # Table names + row counts
        cursor.execute(
            """
            SELECT s.name, t.name, SUM(p.rows)
            FROM sys.tables t
            JOIN sys.schemas s ON t.schema_id = s.schema_id
            JOIN sys.partitions p ON t.object_id = p.object_id
            WHERE p.index_id IN (0, 1)
            GROUP BY s.name, t.name
            ORDER BY s.name, t.name
            """
        )
        tables: dict[str, int] = {}
        for tbl_schema, tbl_name, cnt in cursor.fetchall():
            tables[f"{tbl_schema}.{tbl_name}"] = cnt or 0

        if not tables:
            conn.close()
            return "No base tables found."

        # FK relationships
        fk_lines: dict[str, list[str]] = {}
        try:
            cursor.execute(
                """
                SELECT
                    fk_s.name, fk_t.name, fk_c.name,
                    pk_s.name, pk_t.name, pk_c.name
                FROM sys.foreign_key_columns fkc
                JOIN sys.tables  fk_t ON fkc.parent_object_id     = fk_t.object_id
                JOIN sys.schemas fk_s ON fk_t.schema_id           = fk_s.schema_id
                JOIN sys.columns fk_c ON fkc.parent_object_id     = fk_c.object_id
                                     AND fkc.parent_column_id     = fk_c.column_id
                JOIN sys.tables  pk_t ON fkc.referenced_object_id = pk_t.object_id
                JOIN sys.schemas pk_s ON pk_t.schema_id           = pk_s.schema_id
                JOIN sys.columns pk_c ON fkc.referenced_object_id = pk_c.object_id
                                     AND fkc.referenced_column_id = pk_c.column_id
                ORDER BY fk_s.name, fk_t.name
                """
            )
            for fk_s, fk_t, fk_c, pk_s, pk_t, pk_c in cursor.fetchall():
                key = f"{fk_s}.{fk_t}"
                fk_lines.setdefault(key, []).append(f"{fk_c}:{pk_s}.{pk_t}")
        except Exception:
            pass

        conn.close()

        lines = []
        for tbl, cnt in tables.items():
            fks = fk_lines.get(tbl, [])
            fk_part = " → " + ", ".join(fks) if fks else ""
            lines.append(f"{tbl}({cnt:,}){fk_part}")
        return "\n".join(lines)

    except Exception as e:
        return f"Error: {e}"


def get_all_schemas(db_name: str = "DB1") -> dict[str, str]:
    """
    Discover every accessible user database on the server and return a compact
    table summary (names, row counts, FKs — no column details) for each.
    Databases the user cannot read are silently skipped.
    Returns {sql_database_name: compact_summary_str}.
    """
    databases = list_databases(db_name=db_name)
    result: dict[str, str] = {}
    for sql_db in databases:
        if sql_db.startswith("Error"):
            continue
        try:
            summary = get_table_summary(db_name=db_name, database=sql_db)
            if summary and not summary.startswith("Error") and "No base tables found" not in summary:
                result[sql_db] = summary
        except Exception:
            # No access or other transient error — skip this database silently
            continue
    return result


def _fmt(v) -> str:
    """Format a DB value to a clean string for the Claude-visible table."""
    if v is None:
        return "NULL"
    if isinstance(v, (datetime, date)):
        return v.isoformat()
    if isinstance(v, Decimal):
        return str(float(v))
    return str(v)


def execute_sql_query(query: str, db_name: str = "DB1", database: str = None) -> dict:
    """
    Execute a SELECT/WITH query and return a result dict:
      columns     – list of column names
      rows        – list of row dicts (native Python types)
      row_count   – number of rows returned
      was_limited – True if results were capped at MAX_ROWS
      formatted   – markdown table string (for display)
      error       – error message string (only present on failure)
    Pass `database` to target a specific SQL database on the server.
    """
    normalized = query.strip().upper().lstrip("(")
    if not (normalized.startswith("SELECT") or normalized.startswith("WITH")):
        return {"error": "Only SELECT queries are allowed. DML and DDL are disabled."}

    try:
        conn = _get_connection(db_name, database=database)
        cursor = conn.cursor()
        cursor.execute(query)

        columns = [desc[0] for desc in cursor.description]
        raw_rows = cursor.fetchmany(MAX_ROWS + 1)
        conn.close()

        was_limited = len(raw_rows) > MAX_ROWS
        raw_rows = raw_rows[:MAX_ROWS]
        row_dicts = [dict(zip(columns, row)) for row in raw_rows]

        if not raw_rows:
            formatted = "Query returned no rows."
        else:
            header = "| " + " | ".join(columns) + " |"
            sep    = "| " + " | ".join("---" for _ in columns) + " |"
            data   = [
                "| " + " | ".join(_fmt(v) for v in row) + " |"
                for row in raw_rows
            ]
            suffix = (
                f"\n\n_(Showing first {MAX_ROWS} rows)_"
                if was_limited
                else f"\n\n_({len(raw_rows)} row{'s' if len(raw_rows) != 1 else ''} returned)_"
            )
            formatted = "\n".join([header, sep] + data) + suffix

        return {
            "columns":     columns,
            "rows":        row_dicts,
            "row_count":   len(raw_rows),
            "was_limited": was_limited,
            "formatted":   formatted,
        }

    except Exception as e:
        return {"error": str(e)}
