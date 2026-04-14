import argparse
import subprocess
import sys
import time
from datetime import datetime

from .paths import RAW_DIR, SCRAPER_BINARY

SUBJECTS = [
    ("accounting", "Accounting"),
    ("calculator", "Calculator"),
    ("cs", "Computer Science"),
    ("math", "Mathematics"),
    ("ns", "Number Sense"),
    ("science", "Science"),
    ("social_studies", "Social Studies"),
    ("spelling", "Spelling"),
]
FIRST_YEAR = 2004
CURRENT_YEAR = datetime.utcnow().year

LEVEL_CONFIG = {
    "state": ("--state", None),
    "region": ("--region", "0"),
    "district": ("--district", "0"),
}


def run(args, label):
    try:
        result = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=180,
        )
        if result.returncode != 0:
            print(f"  [FAIL] {label}  stderr: {result.stderr[:200]}")
            return False
        for line in result.stderr.strip().splitlines():
            if line.strip():
                print(f"  {line}")
        return True
    except subprocess.TimeoutExpired:
        print(f"  [TIMEOUT] {label}")
        return False
    except Exception as exc:
        print(f"  [ERROR] {label}: {exc}")
        return False


def scrape(
    subject_key,
    level_flag,
    level_value,
    year,
    out_path,
    conference="1-6",
    retries=3,
    force=False,
):
    if out_path.exists() and not force:
        return True, True

    if force and out_path.exists():
        out_path.unlink()

    args = [str(SCRAPER_BINARY), subject_key, level_flag]
    if level_value is not None:
        args.append(str(level_value))
    args += [
        "--year",
        str(year),
        "--conference",
        conference,
        "--individual-positions",
        "0",
        "--team-positions",
        "0",
        "--mute",
        "--output-json",
        str(out_path),
    ]
    label = f"{subject_key} {level_flag} {level_value or ''} {year}"
    for attempt in range(1, retries + 1):
        if run(args, f"{label} [attempt {attempt}/{retries}]") and out_path.exists():
            return True, False
        if attempt < retries:
            time.sleep(min(3.0, 0.4 * attempt))
    return False, False


def collect_level(
    subject_key,
    subject_dir,
    level,
    start_year,
    end_year,
    retries,
    force,
):
    level_flag, level_value = LEVEL_CONFIG[level]
    level_dir = subject_dir / level
    level_dir.mkdir(parents=True, exist_ok=True)

    stats = {
        "attempted": 0,
        "succeeded": 0,
        "skipped": 0,
        "failed": 0,
    }

    for year in range(start_year, end_year + 1):
        out = level_dir / f"{year}.json"
        stats["attempted"] += 1
        ok, skipped = scrape(
            subject_key,
            level_flag,
            level_value,
            year,
            out,
            retries=retries,
            force=force,
        )

        if skipped:
            stats["skipped"] += 1
        elif ok:
            stats["succeeded"] += 1
        else:
            stats["failed"] += 1

        time.sleep(0.3)

    return stats


def parse_args():
    subject_keys = [key for key, _ in SUBJECTS]

    parser = argparse.ArgumentParser(
        description="Collect UIL state/region/district data into data/raw",
    )
    parser.add_argument("--start-year", type=int, default=FIRST_YEAR)
    parser.add_argument("--end-year", type=int, default=CURRENT_YEAR)
    parser.add_argument(
        "--levels",
        nargs="+",
        choices=["state", "region", "district"],
        default=["state", "region", "district"],
        help="Which levels to collect",
    )
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-fetch existing JSON files",
    )
    parser.add_argument(
        "--subjects",
        nargs="+",
        choices=subject_keys,
        default=subject_keys,
        help="Subject keys to collect (default: all)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if not SCRAPER_BINARY.exists():
        print(f"Binary not found at {SCRAPER_BINARY}. Run: cargo build --release")
        sys.exit(1)

    if args.start_year < FIRST_YEAR:
        print(f"start-year must be >= {FIRST_YEAR}")
        sys.exit(1)
    if args.end_year > CURRENT_YEAR:
        print(f"end-year must be <= {CURRENT_YEAR}")
        sys.exit(1)
    if args.start_year > args.end_year:
        print("start-year must be <= end-year")
        sys.exit(1)
    if args.retries < 1:
        print("retries must be >= 1")
        sys.exit(1)

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    totals = {
        "attempted": 0,
        "succeeded": 0,
        "skipped": 0,
        "failed": 0,
    }

    selected_subjects = set(args.subjects)
    active_subjects = [
        (key, name)
        for key, name in SUBJECTS
        if key in selected_subjects
    ]

    total_subjects = len(active_subjects)
    for i, (key, name) in enumerate(active_subjects, 1):
        subject_dir = RAW_DIR / key
        print(f"\n{'=' * 60}")
        print(f"[{i}/{total_subjects}] {name}")
        print(f"{'=' * 60}")

        for level in args.levels:
            print(
                f"  {level.title()} results ({args.start_year}-{args.end_year})..."
            )
            stats = collect_level(
                key,
                subject_dir,
                level,
                args.start_year,
                args.end_year,
                args.retries,
                args.force,
            )
            for stat_name in totals:
                totals[stat_name] += stats[stat_name]
            print(
                "    "
                f"attempted={stats['attempted']} "
                f"succeeded={stats['succeeded']} "
                f"skipped={stats['skipped']} "
                f"failed={stats['failed']}"
            )

    print("\nCollection complete.")
    print(
        "Totals: "
        f"attempted={totals['attempted']} "
        f"succeeded={totals['succeeded']} "
        f"skipped={totals['skipped']} "
        f"failed={totals['failed']}"
    )
    print("Run python merge_data.py to produce CSVs.")


if __name__ == "__main__":
    main()
