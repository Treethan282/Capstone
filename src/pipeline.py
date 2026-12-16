"""Entry point for the pipeline. Run it from the base of the repository:

    python src/pipeline.py

This is a starter: it only checks that the dataset can be opened.
Replace it with your own pipeline, and split the code into modules as you see fit.
"""
import argparse
import sqlite3
from pathlib import Path

DEFAULT_DB = Path("data/delivery.db")


def list_tables(db_path: Path) -> list[str]:
    """Open the SQLite database and return the names of its tables."""
    if not db_path.exists():
        raise SystemExit(f"Dataset not found at {db_path}. Put delivery.db there, and do not commit it.")
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name").fetchall()
    return [name for (name,) in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description="FAB capstone pipeline")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="path to delivery.db")
    args = parser.parse_args()

    tables = list_tables(args.db)
    print("Tables found:", ", ".join(tables))

    # TODO: your pipeline goes here.


if __name__ == "__main__":
    main()
