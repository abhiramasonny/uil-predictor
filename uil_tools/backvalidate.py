import argparse
import csv
import json
import statistics
from pathlib import Path

from .model import (
    DEFAULT_MODEL_WEIGHTS,
    build_history_index,
    collect_prior_presence,
    estimate_strength,
    load_model_weights,
    load_rows,
    make_candidates,
    normalize_text,
    run_simulation,
)
from .paths import DEFAULT_OUTPUT_DIR, RAW_DIR


def available_years(
    district_rows,
    region_rows,
    min_history_years=0,
):
    district_years = {
        row.year
        for row in district_rows
        if row.score is not None and row.advance is not None and str(row.advance).strip() != ""
    }
    region_years = {row.year for row in region_rows if row.score is not None and row.region is not None}

    years = sorted(district_years.intersection(region_years))
    if not years:
        return []

    first = years[0] + min_history_years
    return [year for year in years if year >= first]


def build_actual_winner_map(region_rows, year, event_type):
    grouped = {}
    for row in region_rows:
        if row.year != year:
            continue
        if row.conference is None or row.region is None or row.score is None:
            continue

        key = (row.subject, row.conference, row.region)
        grouped.setdefault(key, []).append(row)

    winners = {}
    for key, rows in grouped.items():
        best_score = max(row.score for row in rows)
        best_rows = [row for row in rows if row.score == best_score]
        winner_keys = {row.comp_key for row in best_rows}

        if event_type == "individuals":
            winner_labels = [f"{row.name} ({row.school})" for row in best_rows]
        else:
            winner_labels = [row.school for row in best_rows]

        winners[key] = {
            "winner_keys": winner_keys,
            "winner_labels": winner_labels,
            "winning_score": best_score,
        }

    return winners


def prediction_comp_key(prediction_row, event_type):
    school = normalize_text(str(prediction_row.get("school") or ""))
    if event_type == "teams":
        return school
    name = normalize_text(str(prediction_row.get("name") or ""))
    return f"{name}|{school}"


def summarize(rows):
    if not rows:
        return {
            "events_scored": 0,
            "top1_accuracy": None,
            "top3_accuracy": None,
            "mean_winner_probability_mass": None,
            "mean_winner_rank": None,
            "median_winner_rank": None,
            "mean_predicted_winner_confidence": None,
        }

    n = len(rows)
    top1 = sum(1 for row in rows if row["top1_hit"]) / n
    top3 = sum(1 for row in rows if row["top3_hit"]) / n
    winner_mass = sum(float(row["winner_probability_mass"]) for row in rows) / n
    winner_rank_values = [int(row["winner_rank"]) for row in rows]
    mean_rank = sum(winner_rank_values) / n
    median_rank = float(statistics.median(winner_rank_values))
    pred_winner_conf = sum(float(row["predicted_winner_probability"]) for row in rows) / n

    return {
        "events_scored": n,
        "top1_accuracy": top1,
        "top3_accuracy": top3,
        "mean_winner_probability_mass": winner_mass,
        "mean_winner_rank": mean_rank,
        "median_winner_rank": median_rank,
        "mean_predicted_winner_confidence": pred_winner_conf,
    }


def predict_one_year(
    district_rows,
    region_rows,
    event_type,
    target_year,
    sims,
    seed,
    model_weights=None,
):
    region_history = build_history_index(region_rows, target_year=target_year)
    district_history = build_history_index(district_rows, target_year=target_year)
    prior_comp, prior_school = collect_prior_presence(region_rows, target_year=target_year)

    candidates_by_event = make_candidates(
        target_district_rows=district_rows,
        event_type=event_type,
        target_year=target_year,
    )

    participant_count = 0
    for candidates in candidates_by_event.values():
        for candidate in candidates:
            estimate_strength(
                candidate=candidate,
                target_year=target_year,
                region_history=region_history,
                district_history=district_history,
                prior_comp=prior_comp,
                prior_school=prior_school,
                model_weights=model_weights,
            )
        participant_count += len(candidates)

    events = run_simulation(candidates_by_event, sims=sims, seed=seed)
    return events, participant_count


def evaluate_one_year(
    year,
    event_type,
    predicted_events,
    winners_by_event,
):
    rows = []

    for event in predicted_events:
        key = (event["subject"], event["conference"], event["region"])
        if key not in winners_by_event:
            continue

        winner_info = winners_by_event[key]
        winner_keys = winner_info["winner_keys"]
        predictions = event["predictions"]
        if not predictions:
            continue

        pred_keys = [prediction_comp_key(pred, event_type) for pred in predictions]

        top1_hit = pred_keys[0] in winner_keys
        top3_hit = any(pred_key in winner_keys for pred_key in pred_keys[:3])

        winner_probability_mass = 0.0
        winner_rank = None
        for idx, (pred_key, pred) in enumerate(zip(pred_keys, predictions), start=1):
            if pred_key in winner_keys:
                winner_probability_mass += float(pred["win_probability"])
                if winner_rank is None:
                    winner_rank = idx

        if winner_rank is None:
            winner_rank = len(predictions) + 1

        predicted_winner = predictions[0]
        predicted_winner_name = (
            str(predicted_winner.get("name") or "")
            if event_type == "individuals"
            else str(predicted_winner.get("school") or "")
        )

        rows.append(
            {
                "year": year,
                "event_type": event_type,
                "subject": event["subject"],
                "conference": event["conference"],
                "region": event["region"],
                "field_size": event["field_size"],
                "predicted_winner": predicted_winner_name,
                "predicted_winner_school": str(predicted_winner.get("school") or ""),
                "predicted_winner_probability": float(predicted_winner["win_probability"]),
                "top1_hit": top1_hit,
                "top3_hit": top3_hit,
                "winner_probability_mass": winner_probability_mass,
                "winner_rank": winner_rank,
                "actual_winners": "; ".join(winner_info["winner_labels"]),
                "actual_winning_score": winner_info["winning_score"],
            }
        )

    return rows


def parse_args():
    parser = argparse.ArgumentParser(
        description="Back-validate the UIL regional Monte Carlo predictor",
    )
    parser.add_argument("--start-year", type=int, default=None, help="First year to evaluate")
    parser.add_argument("--end-year", type=int, default=None, help="Last year to evaluate")
    parser.add_argument("--sims", type=int, default=400, help="Monte Carlo iterations per event")
    parser.add_argument("--seed", type=int, default=1312, help="Random seed")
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
        help="Directory for output artifacts",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.sims < 100:
        raise ValueError("--sims must be at least 100")
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Raw data directory does not exist: {RAW_DIR}")

    model_weights = load_model_weights(args.weights_file)

    district_individuals = load_rows("district", "individuals")
    region_individuals = load_rows("region", "individuals")
    district_teams = load_rows("district", "teams")
    region_teams = load_rows("region", "teams")

    possible_years = sorted(
        set(available_years(district_individuals, region_individuals)).intersection(
            available_years(district_teams, region_teams)
        )
    )

    if not possible_years:
        raise RuntimeError("No overlapping historical years found for backtesting")

    start_year = args.start_year if args.start_year is not None else possible_years[0]
    end_year = args.end_year if args.end_year is not None else possible_years[-1]
    if start_year > end_year:
        raise ValueError("--start-year must be <= --end-year")

    eval_years = [year for year in possible_years if start_year <= year <= end_year]
    if not eval_years:
        raise RuntimeError("No valid years in the selected range")

    print(f"Backtesting years: {eval_years[0]}-{eval_years[-1]} ({len(eval_years)} years)")
    print(f"Simulations per event: {args.sims}")

    all_event_rows = []
    yearly_rows = []

    for year in eval_years:
        print(f"Evaluating {year}...")

        ind_pred_events, ind_participants = predict_one_year(
            district_rows=district_individuals,
            region_rows=region_individuals,
            event_type="individuals",
            target_year=year,
            sims=args.sims,
            seed=args.seed + (year * 2),
            model_weights=model_weights,
        )
        team_pred_events, team_participants = predict_one_year(
            district_rows=district_teams,
            region_rows=region_teams,
            event_type="teams",
            target_year=year,
            sims=args.sims,
            seed=args.seed + (year * 2) + 1,
            model_weights=model_weights,
        )

        ind_winners = build_actual_winner_map(region_individuals, year=year, event_type="individuals")
        team_winners = build_actual_winner_map(region_teams, year=year, event_type="teams")

        ind_rows = evaluate_one_year(
            year=year,
            event_type="individuals",
            predicted_events=ind_pred_events,
            winners_by_event=ind_winners,
        )
        team_rows = evaluate_one_year(
            year=year,
            event_type="teams",
            predicted_events=team_pred_events,
            winners_by_event=team_winners,
        )

        if ind_participants == 0 and team_participants == 0:
            continue

        all_event_rows.extend(ind_rows)
        all_event_rows.extend(team_rows)

        ind_summary = summarize(ind_rows)
        team_summary = summarize(team_rows)

        if ind_summary["events_scored"] > 0:
            yearly_rows.append(
                {
                    "year": year,
                    "event_type": "individuals",
                    "participants": ind_participants,
                    **ind_summary,
                }
            )
        if team_summary["events_scored"] > 0:
            yearly_rows.append(
                {
                    "year": year,
                    "event_type": "teams",
                    "participants": team_participants,
                    **team_summary,
                }
            )

    if not all_event_rows:
        raise RuntimeError(
            "No scored backtest events found. This usually means historical district rows lack advance labels "
            "for the requested year range."
        )

    scored_years = sorted({int(row["year"]) for row in yearly_rows})

    overall_individuals = summarize([row for row in all_event_rows if row["event_type"] == "individuals"])
    overall_teams = summarize([row for row in all_event_rows if row["event_type"] == "teams"])

    by_subject = {}
    for event_type in ("individuals", "teams"):
        subject_rows = {}
        for row in all_event_rows:
            if row["event_type"] != event_type:
                continue
            subject_rows.setdefault(row["subject"], []).append(row)

        summarized = []
        for subject, rows in sorted(subject_rows.items()):
            summary = summarize(rows)
            summarized.append({"subject": subject, **summary})
        by_subject[event_type] = summarized

    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary_json = args.output_dir / "regional_backtest_summary.json"
    yearly_csv = args.output_dir / "regional_backtest_yearly.csv"
    events_csv = args.output_dir / "regional_backtest_events.csv"

    summary_payload = {
        "metadata": {
            "requested_start_year": eval_years[0],
            "requested_end_year": eval_years[-1],
            "start_year": scored_years[0],
            "end_year": scored_years[-1],
            "years": scored_years,
            "simulations_per_event": args.sims,
            "seed": args.seed,
            "weights_file": "" if args.weights_file is None else str(args.weights_file),
            "weights": model_weights,
            "default_weights": DEFAULT_MODEL_WEIGHTS,
            "event_rows_scored": len(all_event_rows),
        },
        "overall": {
            "individuals": overall_individuals,
            "teams": overall_teams,
        },
        "by_year": yearly_rows,
        "by_subject": by_subject,
    }
    summary_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    with yearly_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "year",
                "event_type",
                "participants",
                "events_scored",
                "top1_accuracy",
                "top3_accuracy",
                "mean_winner_probability_mass",
                "mean_winner_rank",
                "median_winner_rank",
                "mean_predicted_winner_confidence",
            ],
        )
        writer.writeheader()
        for row in yearly_rows:
            writer.writerow(row)

    with events_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "year",
                "event_type",
                "subject",
                "conference",
                "region",
                "field_size",
                "predicted_winner",
                "predicted_winner_school",
                "predicted_winner_probability",
                "top1_hit",
                "top3_hit",
                "winner_probability_mass",
                "winner_rank",
                "actual_winners",
                "actual_winning_score",
            ],
        )
        writer.writeheader()
        for row in all_event_rows:
            writer.writerow(row)

    print("Backtest complete.")
    print(f"  Event-level rows scored:   {len(all_event_rows)}")
    print(f"  Summary JSON:              {summary_json}")
    print(f"  Yearly metrics CSV:        {yearly_csv}")
    print(f"  Event metrics CSV:         {events_csv}")


if __name__ == "__main__":
    main()
