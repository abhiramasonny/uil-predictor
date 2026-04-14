import argparse
import csv
import json
import random
import re
from io import StringIO
from collections import defaultdict
from pathlib import Path

from .model import (
    annotate_event_z,
    district_to_region,
    load_model_weights,
    load_rows,
    normalize_text,
    weighted_mean,
    weighted_std,
)
from .paths import DEFAULT_OUTPUT_DIR, RAW_DIR


SUPPORTED_TARGET_LEVELS = ("region", "state")
TERMINAL_PRINT_FORMATS = ("none", "table", "csv", "json", "js")


class GenericHistoryIndex:
    def __init__(self, comp_group, comp_conf, school_group, school_conf):
        self.comp_group = comp_group
        self.comp_conf = comp_conf
        self.school_group = school_group
        self.school_conf = school_conf


class GenericCandidate:
    def __init__(
        self,
        event_type,
        target_level,
        subject,
        conference,
        target_group,
        source_group,
        school,
        school_key,
        name,
        comp_key,
        qualifier_score,
        qualifier_z,
        conference_z,
        advance,
        strength_mu=0.0,
        strength_sigma=1.0,
        history_count=0,
    ):
        self.event_type = event_type
        self.target_level = target_level
        self.subject = subject
        self.conference = conference
        self.target_group = target_group
        self.source_group = source_group
        self.school = school
        self.school_key = school_key
        self.name = name
        self.comp_key = comp_key
        self.qualifier_score = qualifier_score
        self.qualifier_z = qualifier_z
        self.conference_z = conference_z
        self.advance = advance
        self.strength_mu = strength_mu
        self.strength_sigma = strength_sigma
        self.history_count = history_count


def predecessor_level(target_level):
    if target_level == "region":
        return "district"
    if target_level == "state":
        return "region"
    raise ValueError(f"Unsupported target level: {target_level}")


def slugify(value):
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def target_group_for_level(row, level):
    if level == "region":
        if row.region is not None:
            return row.region
        return district_to_region(row.district)
    if level == "state":
        if row.conference is None:
            return None
        return 0
    return None


def source_group_for_level(row, level):
    if level == "district":
        return row.district
    if level == "region":
        if row.region is not None:
            return row.region
        return district_to_region(row.district)
    return None


def annotate_rows_for_level(rows, level):
    if level == "district":
        annotate_event_z(rows, ["subject", "year", "conference", "district"], target_attr="z")
        annotate_event_z(rows, ["subject", "year", "conference"], target_attr="conf_z")
    elif level == "region":
        annotate_event_z(rows, ["subject", "year", "conference", "region"], target_attr="z")
        annotate_event_z(rows, ["subject", "year", "conference"], target_attr="conf_z")
    elif level == "state":
        annotate_event_z(rows, ["subject", "year", "conference"], target_attr="z")
        annotate_event_z(rows, ["subject", "year", "conference"], target_attr="conf_z")
    else:
        raise ValueError(f"Unsupported level for z-scoring: {level}")


def build_generic_history_index(rows, target_year, level):
    comp_group = defaultdict(list)
    comp_conf = defaultdict(list)
    school_group = defaultdict(list)
    school_conf = defaultdict(list)

    for row in rows:
        if row.year >= target_year:
            continue
        if row.conference is None or row.score is None:
            continue

        group = target_group_for_level(row, level) if level in {"region", "state"} else source_group_for_level(row, level)
        if group is None:
            continue

        comp_group[(row.subject, row.conference, group, row.comp_key)].append((row.year, row.z))
        comp_conf[(row.subject, row.conference, row.comp_key)].append((row.year, row.z))
        school_group[(row.subject, row.conference, group, row.school_key)].append((row.year, row.z))
        school_conf[(row.subject, row.conference, row.school_key)].append((row.year, row.z))

    return GenericHistoryIndex(
        comp_group=comp_group,
        comp_conf=comp_conf,
        school_group=school_group,
        school_conf=school_conf,
    )


def collect_prior_presence(rows, target_year, target_level):
    prior_comp = set()
    prior_school = set()
    for row in rows:
        if row.year != target_year - 1:
            continue
        if row.conference is None:
            continue
        group = target_group_for_level(row, target_level)
        if group is None:
            continue

        prior_comp.add((row.subject, row.conference, group, row.comp_key))
        prior_school.add((row.subject, row.conference, group, row.school_key))
    return prior_comp, prior_school


def event_filter_match(
    row,
    target_level,
    subject_filter,
    conference_filter,
    region_filter,
):
    if subject_filter is not None and row.subject != subject_filter:
        return False
    if conference_filter is not None and row.conference != conference_filter:
        return False
    if target_level == "region" and region_filter is not None:
        group = target_group_for_level(row, target_level)
        if group != region_filter:
            return False
    return True


def select_qualifier_rows(
    source_rows,
    target_level,
    event_type,
    target_year,
    qualifier_mode,
    fallback_individual_qualifiers,
    fallback_team_qualifiers,
    subject_filter,
    conference_filter,
    region_filter,
):
    rows = []
    for row in source_rows:
        if row.year != target_year:
            continue
        if row.score is None or row.conference is None:
            continue
        if not event_filter_match(row, target_level, subject_filter, conference_filter, region_filter):
            continue

        src_group = source_group_for_level(row, predecessor_level(target_level))
        tgt_group = target_group_for_level(row, target_level)
        if src_group is None or tgt_group is None:
            continue
        rows.append(row)

    if not rows:
        return [], qualifier_mode, False

    has_advance = any(row.advance is not None and str(row.advance).strip() != "" for row in rows)

    if qualifier_mode == "advance":
        if not has_advance:
            raise RuntimeError(
                "No advance labels found for selected event/year. "
                "Use --qualifier-mode score (or auto) with fallback qualifier counts."
            )
        chosen = [row for row in rows if row.advance is not None and str(row.advance).strip() != ""]
        return chosen, "advance", has_advance

    if qualifier_mode == "auto" and has_advance:
        chosen = [row for row in rows if row.advance is not None and str(row.advance).strip() != ""]
        return chosen, "advance", has_advance

    qualifiers_per_source = (
        fallback_individual_qualifiers if event_type == "individuals" else fallback_team_qualifiers
    )
    if qualifiers_per_source < 1:
        raise ValueError("fallback qualifier counts must be >= 1")

    grouped = defaultdict(list)
    source_level = predecessor_level(target_level)
    for row in rows:
        src_group = source_group_for_level(row, source_level)
        if src_group is None:
            continue
        grouped[(row.subject, row.conference, src_group)].append(row)

    chosen = []
    for source_rows_group in grouped.values():
        ranked = sorted(
            source_rows_group,
            key=lambda r: (
                -(r.score or -1e9),
                normalize_text(r.name),
                normalize_text(r.school),
            ),
        )
        chosen.extend(ranked[:qualifiers_per_source])

    return chosen, "score", has_advance


def build_candidates(
    source_rows,
    target_level,
    event_type,
    target_year,
    qualifier_mode,
    fallback_individual_qualifiers,
    fallback_team_qualifiers,
    subject_filter,
    conference_filter,
    region_filter,
):
    chosen_rows, resolved_mode, had_advance_labels = select_qualifier_rows(
        source_rows=source_rows,
        target_level=target_level,
        event_type=event_type,
        target_year=target_year,
        qualifier_mode=qualifier_mode,
        fallback_individual_qualifiers=fallback_individual_qualifiers,
        fallback_team_qualifiers=fallback_team_qualifiers,
        subject_filter=subject_filter,
        conference_filter=conference_filter,
        region_filter=region_filter,
    )

    grouped = defaultdict(dict)
    source_level = predecessor_level(target_level)

    for row in chosen_rows:
        target_group = target_group_for_level(row, target_level)
        source_group = source_group_for_level(row, source_level)
        if target_group is None or source_group is None or row.score is None or row.conference is None:
            continue

        event_key = (row.subject, row.conference, target_group)
        existing = grouped[event_key].get(row.comp_key)
        if existing is not None and existing.qualifier_score >= row.score:
            continue

        grouped[event_key][row.comp_key] = GenericCandidate(
            event_type=event_type,
            target_level=target_level,
            subject=row.subject,
            conference=row.conference,
            target_group=target_group,
            source_group=source_group,
            school=row.school,
            school_key=row.school_key,
            name=row.name,
            comp_key=row.comp_key,
            qualifier_score=row.score,
            qualifier_z=row.z,
            conference_z=row.conf_z,
            advance=("" if row.advance is None else str(row.advance)),
        )

    return {key: list(value.values()) for key, value in grouped.items()}, resolved_mode, had_advance_labels


def estimate_strength_generic(
    candidate,
    target_year,
    target_history,
    source_history,
    prior_comp,
    prior_school,
    model_weights,
):
    w = model_weights

    subj = candidate.subject
    conf = candidate.conference
    tgt_group = candidate.target_group
    src_group = candidate.source_group
    comp_key = candidate.comp_key
    school_key = candidate.school_key

    comp_target_obs = target_history.comp_group.get((subj, conf, tgt_group, comp_key), [])
    comp_conf_obs = target_history.comp_conf.get((subj, conf, comp_key), [])
    school_target_obs = target_history.school_group.get((subj, conf, tgt_group, school_key), [])
    school_conf_obs = target_history.school_conf.get((subj, conf, school_key), [])

    comp_source_obs = source_history.comp_group.get((subj, conf, src_group, comp_key), [])
    school_source_obs = source_history.school_group.get((subj, conf, src_group, school_key), [])

    comp_target_mean = weighted_mean(comp_target_obs, target_year)
    comp_conf_mean = weighted_mean(comp_conf_obs, target_year)
    school_target_mean = weighted_mean(school_target_obs, target_year)
    school_conf_mean = weighted_mean(school_conf_obs, target_year)
    comp_source_mean = weighted_mean(comp_source_obs, target_year)
    school_source_mean = weighted_mean(school_source_obs, target_year)

    mu = w["w_conf_z"] * candidate.conference_z + w["w_district_z"] * candidate.qualifier_z

    history_count = 0

    if comp_target_mean is not None:
        mu += w["w_comp_region"] * comp_target_mean
        history_count += len(comp_target_obs)
    elif comp_conf_mean is not None:
        mu += w["w_comp_conf"] * comp_conf_mean
        history_count += len(comp_conf_obs)

    if school_target_mean is not None:
        mu += w["w_school_region"] * school_target_mean
        history_count += min(4, len(school_target_obs))
    elif school_conf_mean is not None:
        mu += w["w_school_conf"] * school_conf_mean
        history_count += min(3, len(school_conf_obs))

    if comp_source_mean is not None:
        mu += w["w_comp_region_dist"] * comp_source_mean
        history_count += min(3, len(comp_source_obs))

    if school_source_mean is not None:
        mu += w["w_school_region_dist"] * school_source_mean
        history_count += min(2, len(school_source_obs))

    if (subj, conf, tgt_group, comp_key) in prior_comp:
        mu += w["bonus_prior_comp"]
    elif (subj, conf, tgt_group, school_key) in prior_school:
        mu += w["bonus_prior_school"]

    comp_volatility = weighted_std(comp_target_obs or comp_conf_obs, target_year)

    sigma = w["sigma_base"]
    if history_count >= 9:
        sigma -= w["sigma_hist9_delta"]
    elif history_count >= 5:
        sigma -= w["sigma_hist5_delta"]
    elif history_count >= 2:
        sigma -= w["sigma_hist2_delta"]
    else:
        sigma += w["sigma_sparse_delta"]

    if comp_volatility is not None:
        blend = min(0.95, max(0.05, w["sigma_blend"]))
        sigma = blend * sigma + (1.0 - blend) * max(0.35, min(1.8, comp_volatility))

    candidate.strength_mu = mu
    candidate.strength_sigma = min(1.8, max(0.55, sigma))
    candidate.history_count = history_count


def simulate_event(candidates, sims, rng):
    if not candidates:
        return []

    n = len(candidates)
    wins = [0] * n
    top3 = [0] * n
    expected_place_sum = [0.0] * n

    for _ in range(sims):
        draws = []
        for i, cand in enumerate(candidates):
            sample = rng.gauss(cand.strength_mu, cand.strength_sigma)
            draws.append((sample, i))

        draws.sort(reverse=True, key=lambda item: item[0])
        wins[draws[0][1]] += 1

        for rank, (_, idx) in enumerate(draws, start=1):
            expected_place_sum[idx] += rank
            if rank <= 3:
                top3[idx] += 1

    predictions = []
    for i, cand in enumerate(candidates):
        predictions.append(
            {
                "name": cand.name,
                "school": cand.school,
                "target_group": cand.target_group,
                "source_group": cand.source_group,
                "advance": cand.advance,
                "qualifier_score": round(cand.qualifier_score, 3),
                "qualifier_z": round(cand.qualifier_z, 4),
                "conference_z": round(cand.conference_z, 4),
                "strength_mu": round(cand.strength_mu, 4),
                "strength_sigma": round(cand.strength_sigma, 4),
                "history_count": cand.history_count,
                "win_probability": wins[i] / sims,
                "top3_probability": top3[i] / sims,
                "expected_place": expected_place_sum[i] / sims,
            }
        )

    predictions.sort(
        key=lambda row: (
            row["expected_place"],
            -row["win_probability"],
            -row["qualifier_score"],
        )
    )

    for rank, row in enumerate(predictions, start=1):
        row["predicted_rank"] = rank

    return predictions


def run_simulation(
    candidates_by_event,
    sims,
    seed,
    target_level,
):
    rng = random.Random(seed)
    events = []

    for event_key in sorted(candidates_by_event, key=lambda k: (k[0], k[1], k[2])):
        subject, conference, target_group = event_key
        predictions = simulate_event(candidates_by_event[event_key], sims=sims, rng=rng)
        if not predictions:
            continue

        events.append(
            {
                "subject": subject,
                "conference": conference,
                "region": target_group if target_level == "region" else None,
                "field_size": len(candidates_by_event[event_key]),
                "predictions": predictions,
            }
        )

    return events


def write_ranked_csv(path, events, top_n, event_type, target_level):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "target_level",
                "event_type",
                "subject",
                "conference",
                "region",
                "field_size",
                "predicted_rank",
                "name",
                "school",
                "win_probability",
                "top3_probability",
                "expected_place",
                "qualifier_score",
                "qualifier_z",
                "conference_z",
                "source_group",
                "history_count",
                "advance",
            ],
        )
        writer.writeheader()

        for row in iter_ranked_rows(events, event_type=event_type, target_level=target_level, top_n=top_n):
            writer.writerow(row)


def iter_ranked_rows(
    events,
    event_type,
    target_level,
    top_n,
):
    for event in events:
        for row in event["predictions"][:top_n]:
            yield {
                "target_level": target_level,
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
                "qualifier_score": row["qualifier_score"],
                "qualifier_z": row["qualifier_z"],
                "conference_z": row["conference_z"],
                "source_group": row["source_group"],
                "history_count": row["history_count"],
                "advance": row["advance"],
            }


def collect_terminal_rows(
    all_events,
    event_types,
    target_level,
    top_n,
):
    rows = []
    for event_type in event_types:
        rows.extend(iter_ranked_rows(all_events[event_type], event_type=event_type, target_level=target_level, top_n=top_n))

    rows.sort(
        key=lambda row: (
            str(row["event_type"]),
            str(row["subject"]),
            int(row["conference"]),
            int(row["region"] or 0),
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
        "qualifier_score",
    ]

    display_rows = []
    for row in rows:
        display_rows.append(
            {
                "event_type": str(row["event_type"]),
                "subject": str(row["subject"]),
                "conference": str(row["conference"]),
                "region": "" if row["region"] is None else str(row["region"]),
                "predicted_rank": str(row["predicted_rank"]),
                "name": str(row["name"]),
                "school": str(row["school"]),
                "win_probability": f"{float(row['win_probability']) * 100:.1f}%",
                "top3_probability": f"{float(row['top3_probability']) * 100:.1f}%",
                "expected_place": f"{float(row['expected_place']):.2f}",
                "qualifier_score": str(row["qualifier_score"]),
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
    all_events,
    event_types,
    target_level,
    top_n,
    terminal_format,
):
    if terminal_format == "none":
        return

    rows = collect_terminal_rows(
        all_events=all_events,
        event_types=event_types,
        target_level=target_level,
        top_n=top_n,
    )

    if terminal_format == "table":
        print_rows_as_table(rows)
        return

    if terminal_format in {"json", "js"}:
        print(json.dumps(rows, indent=2))
        return

    if terminal_format == "csv":
        if not rows:
            print("target_level,event_type,subject,conference,region,field_size,predicted_rank,name,school,win_probability,top3_probability,expected_place,qualifier_score,qualifier_z,conference_z,source_group,history_count,advance")
            return

        buffer = StringIO()
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
        print(buffer.getvalue().rstrip("\n"))
        return

    raise ValueError(f"Unsupported terminal format: {terminal_format}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="General predictor for historical UIL region/state outcomes",
    )
    parser.add_argument("--target-level", choices=SUPPORTED_TARGET_LEVELS, required=True)
    parser.add_argument("--year", type=int, required=True, help="Prediction target year")
    parser.add_argument(
        "--event-type",
        choices=["individuals", "teams", "both"],
        default="both",
        help="Which event type to predict",
    )
    parser.add_argument("--subject", type=str, default=None, help="Optional exact subject filter (e.g., Mathematics)")
    parser.add_argument("--conference", type=int, default=None, help="Optional conference filter (1-6)")
    parser.add_argument("--region", type=int, default=None, help="Optional region filter (region target only)")
    parser.add_argument("--sims", type=int, default=5000, help="Monte Carlo iterations per event")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed")
    parser.add_argument("--top-n", type=int, default=10, help="Top N rows per event for CSV outputs")
    parser.add_argument(
        "--qualifier-mode",
        choices=["auto", "advance", "score"],
        default="auto",
        help="How to identify qualifiers from source level",
    )
    parser.add_argument(
        "--fallback-individual-qualifiers",
        type=int,
        default=3,
        help="When qualifier-mode uses score fallback: individuals kept per source event",
    )
    parser.add_argument(
        "--fallback-team-qualifiers",
        type=int,
        default=1,
        help="When qualifier-mode uses score fallback: teams kept per source event",
    )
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


def output_stem(args):
    parts = ["historical_prediction", args.target_level, str(args.year)]
    if args.subject:
        parts.append(f"subject-{slugify(args.subject)}")
    if args.conference is not None:
        parts.append(f"conf-{args.conference}")
    if args.region is not None:
        parts.append(f"region-{args.region}")
    return "_".join(parts)


def prepare_predictions_for_event_type(
    event_type,
    args,
    model_weights,
    seed,
):
    source_level = predecessor_level(args.target_level)
    source_rows = load_rows(source_level, event_type)
    target_rows = load_rows(args.target_level, event_type)

    annotate_rows_for_level(source_rows, source_level)
    annotate_rows_for_level(target_rows, args.target_level)

    target_history = build_generic_history_index(target_rows, target_year=args.year, level=args.target_level)
    source_history = build_generic_history_index(source_rows, target_year=args.year, level=source_level)
    prior_comp, prior_school = collect_prior_presence(target_rows, target_year=args.year, target_level=args.target_level)

    candidates_by_event, resolved_mode, had_advance = build_candidates(
        source_rows=source_rows,
        target_level=args.target_level,
        event_type=event_type,
        target_year=args.year,
        qualifier_mode=args.qualifier_mode,
        fallback_individual_qualifiers=args.fallback_individual_qualifiers,
        fallback_team_qualifiers=args.fallback_team_qualifiers,
        subject_filter=args.subject,
        conference_filter=args.conference,
        region_filter=args.region,
    )

    participant_count = 0
    for event_candidates in candidates_by_event.values():
        for candidate in event_candidates:
            estimate_strength_generic(
                candidate=candidate,
                target_year=args.year,
                target_history=target_history,
                source_history=source_history,
                prior_comp=prior_comp,
                prior_school=prior_school,
                model_weights=model_weights,
            )
        participant_count += len(event_candidates)

    events = run_simulation(
        candidates_by_event=candidates_by_event,
        sims=args.sims,
        seed=seed,
        target_level=args.target_level,
    )

    meta = {
        "event_type": event_type,
        "events_simulated": len(events),
        "participants": participant_count,
        "source_level": source_level,
        "qualifier_mode_requested": args.qualifier_mode,
        "qualifier_mode_used": resolved_mode,
        "source_had_advance_labels": had_advance,
    }
    return events, meta


def main():
    args = parse_args()

    if args.target_level == "state" and args.region is not None:
        raise ValueError("--region is only valid when --target-level region")
    if args.sims < 100:
        raise ValueError("--sims must be at least 100")
    if args.top_n < 1:
        raise ValueError("--top-n must be >= 1")
    if args.terminal_top_n is not None and args.terminal_top_n < 1:
        raise ValueError("--terminal-top-n must be >= 1")
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Raw data directory not found: {RAW_DIR}")

    model_weights = load_model_weights(args.weights_file)

    event_types = ["individuals", "teams"] if args.event_type == "both" else [args.event_type]

    all_events = {}
    event_metas = {}

    seed_base = args.seed
    for idx, event_type in enumerate(event_types):
        event_seed = seed_base + idx
        events, event_meta = prepare_predictions_for_event_type(
            event_type=event_type,
            args=args,
            model_weights=model_weights,
            seed=event_seed,
        )
        all_events[event_type] = events
        event_metas[event_type] = event_meta

    if all(not events for events in all_events.values()):
        raise RuntimeError(
            "No events were generated. Try relaxing filters, switching qualifier mode, "
            "or increasing fallback qualifiers for score mode."
        )

    stem = output_stem(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    json_path = args.output_dir / f"{stem}.json"
    csv_paths = {
        event_type: args.output_dir / f"{stem}_{event_type}.csv"
        for event_type in event_types
    }

    payload = {
        "metadata": {
            "target_level": args.target_level,
            "target_year": args.year,
            "subject_filter": "" if args.subject is None else args.subject,
            "conference_filter": args.conference,
            "region_filter": args.region,
            "simulations_per_event": args.sims,
            "seed": seed_base,
            "weights_file": "" if args.weights_file is None else str(args.weights_file),
            "weights": model_weights,
            "qualifier_mode": args.qualifier_mode,
            "fallback_individual_qualifiers": args.fallback_individual_qualifiers,
            "fallback_team_qualifiers": args.fallback_team_qualifiers,
            "event_meta": event_metas,
            "history_rule": "Only rows with year < target_year are used for history features",
        },
        "individual_events": all_events.get("individuals", []),
        "team_events": all_events.get("teams", []),
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    for event_type in event_types:
        write_ranked_csv(
            path=csv_paths[event_type],
            events=all_events[event_type],
            top_n=args.top_n,
            event_type=event_type,
            target_level=args.target_level,
        )

    terminal_top_n = args.top_n if args.terminal_top_n is None else args.terminal_top_n
    print_terminal_output(
        all_events=all_events,
        event_types=event_types,
        target_level=args.target_level,
        top_n=terminal_top_n,
        terminal_format=args.terminal_format,
    )

    print("Prediction complete.")
    print(f"  Output JSON: {json_path}")
    for event_type in event_types:
        print(f"  {event_type.title()} CSV: {csv_paths[event_type]}")
        print(
            "  "
            f"{event_type.title()} events/participants: "
            f"{event_metas[event_type]['events_simulated']}/{event_metas[event_type]['participants']} "
            f"(qualifier mode used: {event_metas[event_type]['qualifier_mode_used']})"
        )


if __name__ == "__main__":
    main()
