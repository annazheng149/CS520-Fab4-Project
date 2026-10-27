import csv
import sqlite3
from pathlib import Path
from statistics import median

project_folder = Path(__file__).resolve().parent.parent
database_path = project_folder / "data" / "agent_skills_sample.db"
results_folder = project_folder / "results"

if not database_path.is_file():
    raise FileNotFoundError(f"Database not found: {database_path}")

results_folder.mkdir(exist_ok=True)

connection = sqlite3.connect(database_path)
connection.row_factory = sqlite3.Row

try:
    # Count distinct repositories for each identical skill content.
    # Take instruction length from its representative record.
    rows = connection.execute("""
        WITH reuse AS (
            SELECT
                file_sha,
                COUNT(DISTINCT repo_full_name) AS repository_count
            FROM artifacts
            GROUP BY file_sha
        )
        SELECT
            a.file_sha,
            a.name,
            a.body_chars,
            r.repository_count
        FROM artifacts AS a
        JOIN reuse AS r ON a.file_sha = r.file_sha
        WHERE a.dedup_primary = 1
          AND a.content IS NOT NULL
          AND a.body_chars IS NOT NULL
          AND a.body_chars > 0
        ORDER BY a.file_sha;
    """).fetchall()
finally:
    connection.close()

if not rows:
    raise ValueError("No records with usable instruction lengths were found.")

# Check that each distinct content appears only once.
hashes = [row["file_sha"] for row in rows]
if len(hashes) != len(set(hashes)):
    raise ValueError("Multiple representative rows found for the same content.")

# Save the data so teammates can inspect or graph it.
output_path = results_folder / "q1_length_reuse.csv"

with output_path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow([
        "file_sha",
        "name",
        "body_chars",
        "repository_count",
    ])

    for row in rows:
        writer.writerow([
            row["file_sha"],
            row["name"],
            row["body_chars"],
            row["repository_count"],
        ])

# Initial comparison: skills seen in one repository versus multiple.
single_repo = [
    row["body_chars"]
    for row in rows
    if row["repository_count"] == 1
]

multiple_repos = [
    row["body_chars"]
    for row in rows
    if row["repository_count"] > 1
]

print("Distinct skill contents analyzed:", len(rows))

for label, lengths in [
    ("Found in one repository", single_repo),
    ("Found in multiple repositories", multiple_repos),
]:
    print(f"\n{label}:")
    print("Number of distinct skill contents:", len(lengths))
    if lengths:
        print("Median instruction length:", median(lengths), "characters")
    else:
        print("Median instruction length: unavailable")

print("\nResults saved to:", output_path)