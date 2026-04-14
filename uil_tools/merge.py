import csv
import json
from collections import defaultdict

from .paths import DEFAULT_OUTPUT_DIR as OUT_DIR
from .paths import RAW_DIR


INDIVIDUAL_FIELDS = [
    "subject",
    "year",
    "level",
    "name",
    "school",
    "conference",
    "district",
    "region",
    "score",
    "points",
    "advance",
    "biology",
    "chemistry",
    "physics",
]

TEAM_FIELDS = [
    "subject",
    "year",
    "level",
    "school",
    "conference",
    "district",
    "region",
    "score",
    "points",
    "advance",
    "prog",
]


def iter_json_files():
    if not RAW_DIR.exists():
        return
    for subject_dir in sorted(RAW_DIR.iterdir()):
        if not subject_dir.is_dir():
            continue
        for level_dir in sorted(subject_dir.iterdir()):
            if not level_dir.is_dir():
                continue
            for json_file in sorted(level_dir.glob("*.json")):
                yield json_file, subject_dir.name


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    indiv_rows = []
    team_rows = []
    summary = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: {"individuals": 0, "teams": 0})))
    files_read = 0
    files_empty = 0

    for json_file, subject_key in iter_json_files():
        try:
            data = json.loads(json_file.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"  [SKIP] {json_file}: {exc}")
            continue

        meta = data.get("metadata", {})
        subject = meta.get("subject", subject_key)
        year = meta.get("year", "?")
        level = meta.get("level", "?")
        files_read += 1

        individuals = data.get("individuals", [])
        teams = data.get("teams", [])

        if not individuals and not teams:
            files_empty += 1
            continue

        summary[subject][level][str(year)]["individuals"] += len(individuals)
        summary[subject][level][str(year)]["teams"] += len(teams)

        for ind in individuals:
            indiv_rows.append(
                {
                    "subject": subject,
                    "year": year,
                    "level": level,
                    "name": ind.get("name", ""),
                    "school": ind.get("school", ""),
                    "conference": ind.get("conference", ""),
                    "district": ind.get("district", ""),
                    "region": ind.get("region", ""),
                    "score": ind.get("score", ""),
                    "points": ind.get("points", ""),
                    "advance": ind.get("advance", ""),
                    "biology": ind.get("biology", ""),
                    "chemistry": ind.get("chemistry", ""),
                    "physics": ind.get("physics", ""),
                }
            )

        for team in teams:
            team_rows.append(
                {
                    "subject": subject,
                    "year": year,
                    "level": level,
                    "school": team.get("school", ""),
                    "conference": team.get("conference", ""),
                    "district": team.get("district", ""),
                    "region": team.get("region", ""),
                    "score": team.get("score", ""),
                    "points": team.get("points", ""),
                    "advance": team.get("advance", ""),
                    "prog": team.get("prog", ""),
                }
            )

    indiv_csv = OUT_DIR / "individuals.csv"
    with open(indiv_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=INDIVIDUAL_FIELDS)
        writer.writeheader()
        indiv_rows.sort(key=lambda r: (r["subject"], str(r["year"]), r["level"], -int(r["score"] or 0)))
        writer.writerows(indiv_rows)

    teams_csv = OUT_DIR / "teams.csv"
    with open(teams_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TEAM_FIELDS)
        writer.writeheader()
        team_rows.sort(key=lambda r: (r["subject"], str(r["year"]), r["level"], -int(r["score"] or 0)))
        writer.writerows(team_rows)

    summary_json = OUT_DIR / "summary.json"
    summary_json.write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    print(f"\nRead {files_read} JSON files ({files_empty} had no data).")
    print(f"  {len(indiv_rows):,} individual result rows  ->  {indiv_csv}")
    print(f"  {len(team_rows):,}  team result rows        ->  {teams_csv}")
    print(f"  Summary counts                             ->  {summary_json}")


if __name__ == "__main__":
    main()
