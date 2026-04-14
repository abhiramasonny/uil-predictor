import argparse
import json
import random
from pathlib import Path

from .backvalidate import available_years, build_actual_winner_map
from .model import (
    DEFAULT_MODEL_WEIGHTS,
    annotate_event_z,
    build_history_index,
    collect_prior_presence,
    estimate_strength,
    load_rows,
    make_candidates,
)
from .paths import DEFAULT_OUTPUT_DIR


class YearEventCache:
    def __init__(
        self,
        year,
        event_type,
        candidates_by_event,
        winners_by_event,
        region_history,
        district_history,
        prior_comp,
        prior_school,
    ):
        self.year = year
        self.event_type = event_type
        self.candidates_by_event = candidates_by_event
        self.winners_by_event = winners_by_event
        self.region_history = region_history
        self.district_history = district_history
        self.prior_comp = prior_comp
        self.prior_school = prior_school


def parse_args():
    parser = argparse.ArgumentParser(description="Tune UIL regional model weights from historical data")
    parser.add_argument("--trials", type=int, default=120, help="Number of random search trials")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed for tuner")
    parser.add_argument("--start-year", type=int, default=None, help="First backtest year to include")
    parser.add_argument("--end-year", type=int, default=None, help="Last backtest year to include")
    parser.add_argument(
        "--output-file",
        type=Path,
        default=DEFAULT_OUTPUT_DIR / "optimized_weights.json",
        help="Where to write best weights JSON",
    )
    parser.add_argument(
        "--results-file",
        type=Path,
        default=DEFAULT_OUTPUT_DIR / "weight_tuning_results.json",
        help="Where to write full tuning leaderboard JSON",
    )
    return parser.parse_args()


def prepare_rows(event_type):
    district_rows = load_rows("district", event_type)
    region_rows = load_rows("region", event_type)

    annotate_event_z(district_rows, ["subject", "year", "conference", "district"], target_attr="z")
    annotate_event_z(district_rows, ["subject", "year", "conference"], target_attr="conf_z")
    annotate_event_z(region_rows, ["subject", "year", "conference", "region"], target_attr="z")

    return district_rows, region_rows


def build_caches(
    event_type,
    district_rows,
    region_rows,
    eval_years,
):
    caches = []

    for year in eval_years:
        region_history = build_history_index(region_rows, target_year=year)
        district_history = build_history_index(district_rows, target_year=year)
        prior_comp, prior_school = collect_prior_presence(region_rows, target_year=year)
        candidates_by_event = make_candidates(district_rows, event_type=event_type, target_year=year)
        winners_by_event = build_actual_winner_map(region_rows, year=year, event_type=event_type)

        caches.append(
            YearEventCache(
                year=year,
                event_type=event_type,
                candidates_by_event=candidates_by_event,
                winners_by_event=winners_by_event,
                region_history=region_history,
                district_history=district_history,
                prior_comp=prior_comp,
                prior_school=prior_school,
            )
        )

    return caches


def evaluate_weights(caches, weights):
    events = 0
    top1_hits = 0
    top3_hits = 0

    for cache in caches:
        for event_key, candidates in cache.candidates_by_event.items():
            winner_info = cache.winners_by_event.get(event_key)
            if winner_info is None:
                continue
            winner_keys = winner_info["winner_keys"]
            if not candidates:
                continue

            for candidate in candidates:
                estimate_strength(
                    candidate=candidate,
                    target_year=cache.year,
                    region_history=cache.region_history,
                    district_history=cache.district_history,
                    prior_comp=cache.prior_comp,
                    prior_school=cache.prior_school,
                    model_weights=weights,
                )

            ranked = sorted(candidates, key=lambda c: (-c.strength_mu, -c.district_score))
            events += 1
            if ranked[0].comp_key in winner_keys:
                top1_hits += 1
            if any(c.comp_key in winner_keys for c in ranked[:3]):
                top3_hits += 1

    top1 = (top1_hits / events) if events else 0.0
    top3 = (top3_hits / events) if events else 0.0
    objective = 0.7 * top1 + 0.3 * top3

    return {
        "events": events,
        "top1_accuracy": top1,
        "top3_accuracy": top3,
        "objective": objective,
    }


def sample_weights(rng):
    w = dict(DEFAULT_MODEL_WEIGHTS)

    w["w_conf_z"] = rng.uniform(0.50, 1.25)
    w["w_district_z"] = rng.uniform(0.00, 0.45)
    w["w_comp_region"] = rng.uniform(0.00, 0.18)
    w["w_comp_conf"] = rng.uniform(0.00, 0.11)
    w["w_school_region"] = rng.uniform(0.00, 0.14)
    w["w_school_conf"] = rng.uniform(0.00, 0.08)
    w["w_comp_region_dist"] = rng.uniform(0.00, 0.09)
    w["w_school_region_dist"] = rng.uniform(0.00, 0.06)
    w["bonus_prior_comp"] = rng.uniform(0.00, 0.03)
    w["bonus_prior_school"] = rng.uniform(0.00, 0.02)

    w["sigma_base"] = rng.uniform(0.78, 1.08)
    hist9 = rng.uniform(0.08, 0.22)
    hist5 = rng.uniform(0.04, min(0.17, hist9))
    hist2 = rng.uniform(0.01, min(0.10, hist5))
    w["sigma_hist9_delta"] = hist9
    w["sigma_hist5_delta"] = hist5
    w["sigma_hist2_delta"] = hist2
    w["sigma_sparse_delta"] = rng.uniform(0.03, 0.13)
    w["sigma_blend"] = rng.uniform(0.60, 0.92)

    return w


def choose_eval_years(
    ind_district_rows,
    ind_region_rows,
    team_district_rows,
    team_region_rows,
    start_year,
    end_year,
):
    years = sorted(
        set(available_years(ind_district_rows, ind_region_rows)).intersection(
            available_years(team_district_rows, team_region_rows)
        )
    )

    if not years:
        raise RuntimeError("No overlapping years with qualifier labels and region outcomes")

    lo = years[0] if start_year is None else start_year
    hi = years[-1] if end_year is None else end_year
    if lo > hi:
        raise ValueError("start-year must be <= end-year")

    eval_years = [year for year in years if lo <= year <= hi]
    if not eval_years:
        raise RuntimeError("No evaluation years in selected range")
    return eval_years


def main():
    args = parse_args()
    if args.trials < 2:
        raise ValueError("--trials must be >= 2")

    rng = random.Random(args.seed)

    print("Loading historical rows...")
    ind_district_rows, ind_region_rows = prepare_rows("individuals")
    team_district_rows, team_region_rows = prepare_rows("teams")

    eval_years = choose_eval_years(
        ind_district_rows,
        ind_region_rows,
        team_district_rows,
        team_region_rows,
        args.start_year,
        args.end_year,
    )

    print(f"Evaluation years: {eval_years[0]}-{eval_years[-1]} ({len(eval_years)} years)")
    print("Building event caches...")
    ind_caches = build_caches("individuals", ind_district_rows, ind_region_rows, eval_years)
    team_caches = build_caches("teams", team_district_rows, team_region_rows, eval_years)

    leaderboard = []

    for trial in range(args.trials):
        weights = dict(DEFAULT_MODEL_WEIGHTS) if trial == 0 else sample_weights(rng)

        ind_metrics = evaluate_weights(ind_caches, weights)
        team_metrics = evaluate_weights(team_caches, weights)

        overall_top1 = (ind_metrics["top1_accuracy"] + team_metrics["top1_accuracy"]) / 2.0
        overall_top3 = (ind_metrics["top3_accuracy"] + team_metrics["top3_accuracy"]) / 2.0
        objective = 0.7 * overall_top1 + 0.3 * overall_top3

        leaderboard.append(
            {
                "trial": trial,
                "objective": objective,
                "overall_top1": overall_top1,
                "overall_top3": overall_top3,
                "individuals": ind_metrics,
                "teams": team_metrics,
                "weights": weights,
            }
        )

        if trial % 10 == 0 or trial == args.trials - 1:
            print(
                f"Trial {trial + 1}/{args.trials}: objective={objective:.4f} "
                f"top1={overall_top1:.4f} top3={overall_top3:.4f}"
            )

    leaderboard.sort(key=lambda row: row["objective"], reverse=True)
    best = leaderboard[0]

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    args.results_file.parent.mkdir(parents=True, exist_ok=True)

    output_payload = {
        "metadata": {
            "seed": args.seed,
            "trials": args.trials,
            "start_year": eval_years[0],
            "end_year": eval_years[-1],
            "years": eval_years,
            "objective": "0.7 * top1 + 0.3 * top3 (averaged across individuals and teams)",
        },
        "best": {
            "objective": best["objective"],
            "overall_top1": best["overall_top1"],
            "overall_top3": best["overall_top3"],
            "individuals": best["individuals"],
            "teams": best["teams"],
            "weights": best["weights"],
        },
    }

    args.output_file.write_text(json.dumps(output_payload["best"]["weights"], indent=2), encoding="utf-8")
    args.results_file.write_text(json.dumps(output_payload | {"top_trials": leaderboard[:15]}, indent=2), encoding="utf-8")

    print("Weight tuning complete.")
    print(f"  Best objective: {best['objective']:.4f}")
    print(f"  Best overall top1/top3: {best['overall_top1']:.4f}/{best['overall_top3']:.4f}")
    print(f"  Best weights file: {args.output_file}")
    print(f"  Full tuning results: {args.results_file}")
    print("  Use with: python predict_regionals_2026.py --weights-file <file>")


if __name__ == "__main__":
    main()
