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
    
    # Validate the dataset before extracting Q1 results.
    validation = connection.execute("""
        WITH skill_checks AS (
            SELECT
                file_sha,
                COUNT(*) AS occurrence_count,
                SUM(CASE WHEN dedup_primary = 1 THEN 1 ELSE 0 END)
                    AS primary_count,
                COUNT(DISTINCT repo_full_name) AS repository_count
            FROM artifacts
            WHERE file_sha IS NOT NULL
            GROUP BY file_sha
        )
        SELECT
            COUNT(*) AS total_skills,
            SUM(CASE WHEN primary_count = 0 THEN 1 ELSE 0 END)
                AS missing_primary,
            SUM(CASE WHEN primary_count > 1 THEN 1 ELSE 0 END)
                AS multiple_primary,
            SUM(CASE WHEN repository_count = 0 THEN 1 ELSE 0 END)
                AS missing_repository
        FROM skill_checks;
    """).fetchone()

    print("DATA VALIDATION")
    print("Total distinct skill contents:", validation["total_skills"])
    print("Skills without a representative:",
          validation["missing_primary"])
    print("Skills with multiple representatives:",
          validation["multiple_primary"])
    print("Skills without a valid repository:",
          validation["missing_repository"])

    invalid_lengths = connection.execute("""
        SELECT COUNT(*)
        FROM artifacts
        WHERE dedup_primary = 1
          AND (
              content IS NULL
              OR body_chars IS NULL
              OR body_chars <= 0
          );
    """).fetchone()[0]

    print("Representative records with unusable lengths:",
          invalid_lengths)
    print()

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


# Validate the final Q1 dataset.
if any(row["file_sha"] is None for row in rows):
    raise ValueError("A skill has a missing file_sha.")

if any(row["repository_count"] < 1 for row in rows):
    raise ValueError("A skill has an invalid repository count.")

if any(row["body_chars"] <= 0 for row in rows):
    raise ValueError("A skill has an invalid instruction length.")

print("FINAL DATASET CHECKS")
print("Unique hashes:", len(set(hashes)))
print("Rows exported:", len(rows))
print("Minimum repository count:",
      min(row["repository_count"] for row in rows))
print("Maximum repository count:",
      max(row["repository_count"] for row in rows))
print("Minimum instruction length:",
      min(row["body_chars"] for row in rows))
print("Maximum instruction length:",
      max(row["body_chars"] for row in rows))
print("Final dataset validation passed.")
print()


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