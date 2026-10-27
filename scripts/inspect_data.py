import sqlite3
from pathlib import Path

project_folder = Path(__file__).resolve().parent.parent
database_path = project_folder / "data" / "agent_skills_sample.db"

# Stop if the file is missing instead of creating an empty database.
if not database_path.is_file():
    raise FileNotFoundError(f"Database not found: {database_path}")

connection = sqlite3.connect(database_path)

try:
    tables = connection.execute("""
        SELECT name
        FROM sqlite_master
        WHERE type = 'table'
        ORDER BY name;
    """).fetchall()

    print("TABLES:")
    for (name,) in tables:
        print(name)

    print("\nARTIFACT COLUMNS:")
    for column in connection.execute("PRAGMA table_info(artifacts);"):
        print(column[1], column[2])

    print("\nBASIC COUNTS:")
    counts = connection.execute("""
        SELECT
            COUNT(*) AS file_occurrences,
            COUNT(DISTINCT file_sha) AS distinct_contents,
            COUNT(DISTINCT repo_full_name) AS repositories
        FROM artifacts;
    """).fetchone()

    print("File occurrences:", counts[0])
    print("Distinct skill contents:", counts[1])
    print("Repositories:", counts[2])

finally:
    connection.close()