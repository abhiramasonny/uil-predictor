import argparse
import csv
import json
from io import StringIO
from pathlib import Path

from .model import (
    annotate_event_z,
    build_history_index,
    collect_prior_presence,
    estimate_strength,
    load_model_weights,
    load_rows,
    make_candidates,
    run_simulation,
    write_ranked_csv,
    write_winners_csv,
)
from .paths import DEFAULT_OUTPUT_DIR, RAW_DIR


TERMINAL_PRINT_FORMATS = ("none", "table", "csv", "json", "js")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Monte Carlo predictor for UIL 2026 regional winners",
    )
    parser.add_argument("--year", type=int, default=2026, help="Target district qualifier year")
    parser.add_argument("--sims", type=int, default=10000, help="Monte Carlo iterations per event")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--top-n", type=int, default=10, help="How many rows per event to keep in CSV outputs")
    parser.add_argument(
        "--weights-file",
        type=Path,
        default=None,
        help="Optional JSON file with model weight overrides",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for prediction outputs",
    )
    parser.add_argument(
        "--terminal-format",
        choices=TERMINAL_PRINT_FORMATS,
        default="none",
        help="Also print predictions to terminal as table/csv/json (js is alias of json)",
    )
    parser.add_argument(
        "--terminal-top-n",
        type=int,
        default=None,
        help="Rows per event to print in terminal (defaults to --top-n)",
    )
    return parser.parse_args()


def collect_terminal_rows(events, event_type, top_n):
    rows = []
    for event in events:
        for row in event["predictions"][:top_n]:
            rows.append(
                {
                    "event_type": event_type,
                    "subject": event["subject"],
                    "conference": event["conference"],
                    "region": event["region"],
                    "field_size": event["field_size"],
                    "predicted_rank": row["predicted_rank"],
                    "name": row["name"],
                    "school": row["school"],
                    "win_probability": round(row["win_probability"], 6),
                    "top3_probability": round(row["top3_probability"], 6),
                    "expected_place": round(row["expected_place"], 6),
                    "district_score_2026": row["district_score_2026"],
                    "district": row["district"],
                    "advance": row["advance"],
                }
            )

    rows.sort(
        key=lambda row: (
            str(row["event_type"]),
            str(row["subject"]),
            int(row["conference"]),
            int(row["region"]),
            int(row["predicted_rank"]),
        )
    )
    return rows


def print_rows_as_table(rows):
    if not rows:
        print("(no rows)")
        return

    headers = [
        "event_type",
        "subject",
        "conference",
        "region",
        "predicted_rank",
        "name",
        "school",
        "win_probability",
        "top3_probability",
        "expected_place",
        "district_score_2026",
    ]

    display_rows = []
    for row in rows:
        display_rows.append(
            {
                "event_type": str(row["event_type"]),
                "subject": str(row["subject"]),
                "conference": str(row["conference"]),
                "region": str(row["region"]),
                "predicted_rank": str(row["predicted_rank"]),
                "name": str(row["name"]),
                "school": str(row["school"]),
                "win_probability": f"{float(row['win_probability']) * 100:.1f}%",
                "top3_probability": f"{float(row['top3_probability']) * 100:.1f}%",
                "expected_place": f"{float(row['expected_place']):.2f}",
                "district_score_2026": str(row["district_score_2026"]),
            }
        )

    widths = {
        h: max(len(h), max(len(r[h]) for r in display_rows))
        for h in headers
    }

    header_line = " | ".join(h.ljust(widths[h]) for h in headers)
    divider = "-+-".join("-" * widths[h] for h in headers)
    print(header_line)
    print(divider)
    for row in display_rows:
        print(" | ".join(row[h].ljust(widths[h]) for h in headers))


def print_terminal_output(
    individual_events,
    team_events,
    terminal_format,
    top_n,
):
    if terminal_format == "none":
        return

    rows = []
    rows.extend(collect_terminal_rows(individual_events, event_type="individuals", top_n=top_n))
    rows.extend(collect_terminal_rows(team_events, event_type="teams", top_n=top_n))

    if terminal_format == "table":
        print_rows_as_table(rows)
        return

    if terminal_format in {"json", "js"}:
        print(json.dumps(rows, indent=2))
        return

    if terminal_format == "csv":
        if not rows:
            print(
                "event_type,subject,conference,region,field_size,predicted_rank,name,school,win_probability,"
                "top3_probability,expected_place,district_score_2026,district,advance"
            )
            return

        buffer = StringIO()
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
        print(buffer.getvalue().rstrip("\n"))
        return

    raise ValueError(f"Unsupported terminal format: {terminal_format}")


def prepare_event_predictions(
    event_type,
    target_year,
    sims,
    seed,
    model_weights=None,
):
    district_rows = load_rows("district", event_type)
    region_rows = load_rows("region", event_type)

    annotate_event_z(district_rows, ["subject", "year", "conference", "district"], target_attr="z")
    annotate_event_z(district_rows, ["subject", "year", "conference"], target_attr="conf_z")
    annotate_event_z(region_rows, ["subject", "year", "conference", "region"], target_attr="z")

    region_history = build_history_index(region_rows, target_year=target_year)
    district_history = build_history_index(district_rows, target_year=target_year)
    prior_comp, prior_school = collect_prior_presence(region_rows, target_year=target_year)

    candidates_by_event = make_candidates(
        target_district_rows=district_rows,
        event_type=event_type,
        target_year=target_year,
    )

    participant_count = 0
    for event_candidates in candidates_by_event.values():
        for candidate in event_candidates:
            estimate_strength(
                candidate=candidate,
                target_year=target_year,
                region_history=region_history,
                district_history=district_history,
                prior_comp=prior_comp,
                prior_school=prior_school,
                model_weights=model_weights,
            )
        participant_count += len(event_candidates)

    events = run_simulation(candidates_by_event, sims=sims, seed=seed)
    return events, len(candidates_by_event), participant_count


def main():
    args = parse_args()

    if args.sims < 100:
        raise ValueError("--sims must be at least 100")
    if args.top_n < 1:
        raise ValueError("--top-n must be >= 1")
    if args.terminal_top_n is not None and args.terminal_top_n < 1:
        raise ValueError("--terminal-top-n must be >= 1")
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Raw data directory not found: {RAW_DIR}")

    model_weights = load_model_weights(args.weights_file)

    print("Loading data and building strength models...")

    individual_events, individual_event_count, individual_participants = prepare_event_predictions(
        event_type="individuals",
        target_year=args.year,
        sims=args.sims,
        seed=args.seed,
        model_weights=model_weights,
    )

    team_events, team_event_count, team_participants = prepare_event_predictions(
        event_type="teams",
        target_year=args.year,
        sims=args.sims,
        seed=args.seed + 1,
        model_weights=model_weights,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / f"regional_predictions_{args.year}.json"
    indiv_csv = args.output_dir / f"regional_predictions_{args.year}_individuals.csv"
    team_csv = args.output_dir / f"regional_predictions_{args.year}_teams.csv"
    winners_csv = args.output_dir / f"regional_predictions_{args.year}_winners.csv"

    payload = {
        "metadata": {
            "target_year": args.year,
            "simulations_per_event": args.sims,
            "seed": args.seed,
            "weights_file": "" if args.weights_file is None else str(args.weights_file),
            "weights": model_weights,
            "individual_event_count": individual_event_count,
            "team_event_count": team_event_count,
            "individual_participants": individual_participants,
            "team_participants": team_participants,
            "method": {
                "target_pool": "Rows in district target year where advance is non-null",
                "event_grouping": "subject x conference x region",
                "region_mapping": "district 1-8=>1, 9-16=>2, 17-24=>3, 25-32=>4",
                "features": [
                    "current conference-wide score z (primary)",
                    "current district z-score (secondary)",
                    "recency-weighted competitor regional performance",
                    "recency-weighted school regional performance",
                    "recency-weighted district performance",
                    "previous-year regional presence bonus",
                ],
            },
        },
        "individual_events": individual_events,
        "team_events": team_events,
    }

    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_ranked_csv(indiv_csv, individual_events, top_n=args.top_n, event_type="individuals")
    write_ranked_csv(team_csv, team_events, top_n=args.top_n, event_type="teams")
    write_winners_csv(winners_csv, individual_events, team_events)

    terminal_top_n = args.top_n if args.terminal_top_n is None else args.terminal_top_n
    print_terminal_output(
        individual_events=individual_events,
        team_events=team_events,
        terminal_format=args.terminal_format,
        top_n=terminal_top_n,
    )

    print("Done.")
    print(f"  Individual events simulated: {individual_event_count}")
    print(f"  Team events simulated:       {team_event_count}")
    print(f"  Individual participants:     {individual_participants}")
    print(f"  Team participants:           {team_participants}")
    print(f"  JSON output:                 {json_path}")
    print(f"  Individuals CSV:             {indiv_csv}")
    print(f"  Teams CSV:                   {team_csv}")
    print(f"  Winners CSV:                 {winners_csv}")


if __name__ == "__main__":
    main()
