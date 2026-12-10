"""Database tooling for executing SQL queries against the consolidated DuckDB database.

All CTU Relational databases are consolidated into a single DuckDB file (hecks.duckdb)
with each original database as its own schema. Queries use schema.table syntax.

Example:
    >>> result = execute_query("SELECT * FROM financial.account LIMIT 10")
    >>> if result.is_success:
    ...     print(result.dataframe)
"""

from dataclasses import dataclass
from pathlib import Path

import duckdb
import polars as pl
import sqlglot
from sqlglot.errors import ParseError

# Path to the consolidated database file
DATABASE_PATH = Path(__file__).parent.parent / "hecks.duckdb"
DATABASE_ZIP_PATH = DATABASE_PATH.with_name("hecks.duckdb.zip")

_LFS_POINTER_PREFIX = b"version https://git-lfs"


class DatabaseNotReadyError(Exception):
    """Raised when hecks.duckdb is missing or cannot be opened."""


def check_database(
    database_path: Path = DATABASE_PATH,
    zip_path: Path = DATABASE_ZIP_PATH,
) -> int:
    """Confirm the database file is in place and opens.

    Returns:
        The number of schemas in the database.

    Raises:
        DatabaseNotReadyError: With the commands that fix the problem.
    """
    if not database_path.is_file():
        if zip_path.is_file():
            with open(zip_path, "rb") as f:
                is_lfs_pointer = f.read(len(_LFS_POINTER_PREFIX)) == _LFS_POINTER_PREFIX
            if is_lfs_pointer:
                raise DatabaseNotReadyError(
                    f"{zip_path.name} is a Git LFS pointer, not the real archive. "
                    "Git LFS was not installed when you cloned. Run:\n"
                    "  brew install git-lfs   # or see https://git-lfs.com\n"
                    "  git lfs install\n"
                    "  git lfs pull\n"
                    f"  unzip {zip_path.name}"
                )
            raise DatabaseNotReadyError(
                f"{database_path.name} is missing. Run:\n  unzip {zip_path.name}"
            )
        raise DatabaseNotReadyError(
            f"Neither {database_path.name} nor {zip_path.name} is in the repository root. "
            "Run `git lfs pull` and then `unzip hecks.duckdb.zip`."
        )

    try:
        conn = duckdb.connect(str(database_path), read_only=True)
    except duckdb.Error as e:
        raise DatabaseNotReadyError(
            f"{database_path.name} exists but DuckDB cannot open it ({e}). "
            f"Delete it and run `unzip {zip_path.name}` again."
        ) from e
    try:
        row = conn.execute(
            "SELECT COUNT(DISTINCT table_schema) FROM information_schema.tables "
            "WHERE table_schema NOT IN ('information_schema', 'pg_catalog')"
        ).fetchone()
    finally:
        conn.close()
    return int(row[0]) if row else 0

@dataclass
class QueryValidationResult:
    """Result of SQL query validation."""
    is_valid: bool
    error_message: str | None = None


def validate_query(query: str) -> QueryValidationResult:
    """Validate a SQL query string using SQLGlot.

    Args:
        query: (Potentially invalid) SQL query string.

    Returns:
        QueryValidationResult with is_valid=True if syntactically valid,
        False with error_message otherwise.
    """
    try:
        _ = sqlglot.parse_one(query, read="duckdb")
    except ParseError as e:
        return QueryValidationResult(is_valid=False, error_message=str(e))
    return QueryValidationResult(is_valid=True)


@dataclass
class QueryExecutionResult:
    """Result of executing a SQL query.

    Attributes:
        dataframe: The query results as a Polars DataFrame, or None if error.
        error_message: Error message if execution failed, None otherwise.
    """

    dataframe: pl.DataFrame | None
    error_message: str | None = None

    @property
    def is_success(self) -> bool:
        """Return True if the query executed successfully."""
        return self.error_message is None

    @property
    def is_empty(self) -> bool:
        """Return True if the query succeeded but returned no rows."""
        return self.is_success and self.dataframe is not None and self.dataframe.is_empty()


def execute_query(query: str) -> QueryExecutionResult:
    """Execute a SQL query against the consolidated database.

    Queries should use schema.table syntax (e.g., "SELECT * FROM financial.account").

    Args:
        query: SQL query string with schema-qualified table names.

    Returns:
        QueryExecutionResult containing either:
        - A Polars DataFrame with the query results (on success)
        - An error message describing what went wrong (on failure)

    Example:
        >>> result = execute_query("SELECT * FROM financial.account LIMIT 10")
        >>> if result.is_success:
        ...     print(result.dataframe)
        ... else:
        ...     print(f"Error: {result.error_message}")
    """
    try:
        conn = duckdb.connect(str(DATABASE_PATH), read_only=True)
    except duckdb.Error as e:
        return QueryExecutionResult(dataframe=None, error_message=f"DuckDB error: {e}")
    try:
        result = conn.execute(query)
        df = pl.DataFrame(result.fetch_arrow_table())
        return QueryExecutionResult(dataframe=df)
    except duckdb.Error as e:
        return QueryExecutionResult(dataframe=None, error_message=f"DuckDB error: {e}")
    except Exception as e:
        return QueryExecutionResult(dataframe=None, error_message=str(e))
    finally:
        conn.close()


# Helper functions for listing schemas and tables
# You can use these to make a tool if you like!

def list_schemas() -> list[str]:
    """List all available schemas (databases) in the consolidated database.

    Returns:
        Sorted list of schema names.
    """
    try:
        conn = duckdb.connect(str(DATABASE_PATH), read_only=True)
        result = conn.execute("""
            SELECT DISTINCT table_schema
            FROM information_schema.tables
            WHERE table_schema NOT IN ('information_schema', 'pg_catalog')
            ORDER BY table_schema
        """).fetchall()
        return [row[0] for row in result]
    except Exception:
        return []
    finally:
        conn.close()


def list_tables(schema_name: str) -> list[str] | None:
    """List all tables in a schema.

    Args:
        schema_name: Name of the schema (e.g., "financial").

    Returns:
        List of table names, or None if schema not found.
    """
    try:
        conn = duckdb.connect(str(DATABASE_PATH), read_only=True)
        result = conn.execute(
            """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = ? AND table_type = 'BASE TABLE'
            ORDER BY table_name
            """,
            [schema_name],
        ).fetchall()
        return [row[0] for row in result]
    except Exception:
        return []
    finally:
        conn.close()

def describe_table(schema_name: str, table_name: str) -> list[str]:
    """Describe a table's columns with their types.

    Args:
        schema_name: Name of the schema (e.g., "financial").
        table_name: Name of the table (e.g., "account").

    Returns:
        List of column descriptions in "name (TYPE)" format, or empty list if not found.
    """
    try:
        conn = duckdb.connect(str(DATABASE_PATH), read_only=True)
        # Use information_schema for reliable column lookup
        # (DESCRIBE doesn't support parameterized identifiers)
        result = conn.execute(
            """
            SELECT column_name, data_type, is_nullable
            FROM information_schema.columns
            WHERE table_schema = ? AND table_name = ?
            ORDER BY ordinal_position
            """,
            [schema_name, table_name],
        ).fetchall()
        # Format as "column_name (TYPE, nullable)" for clarity
        columns: list[str] = []
        for col_name, data_type, is_nullable in result:
            nullable_str = ", nullable" if is_nullable == "YES" else ""
            columns.append(f"{col_name} ({data_type}{nullable_str})")
        return columns
    except Exception:
        return []
    finally:
        conn.close()
