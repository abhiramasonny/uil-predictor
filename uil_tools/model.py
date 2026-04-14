import csv
import json
import math
import random
import re
from collections import defaultdict

from .paths import RAW_DIR

DEFAULT_MODEL_WEIGHTS = {
    "w_conf_z": 1.1047832675073685,
    "w_district_z": 0.09907684765337853,
    "w_comp_region": 0.12404899646009052,
    "w_comp_conf": 0.038340123545160754,
    "w_school_region": 0.11020575828116104,
    "w_school_conf": 0.03277599324680638,
    "w_comp_region_dist": 0.07229157770490417,
    "w_school_region_dist": 0.022897657251153378,
    "bonus_prior_comp": 0.00463135632313902,
    "bonus_prior_school": 0.014860587502504859,
    "sigma_base": 0.9770523917737092,
    "sigma_hist9_delta": 0.09786176502988772,
    "sigma_hist5_delta": 0.05548548631407253,
    "sigma_hist2_delta": 0.04800976828378397,
    "sigma_sparse_delta": 0.06200345580760825,
    "sigma_blend": 0.8691776343984176,
}

class ResultRow:
    def __init__(
        self,
        subject,
        year,
        conference,
        district,
        region,
        score,
        advance,
        school,
        school_key,
        name,
        comp_key,
        z=0.0,
        conf_z=0.0,
    ):
        self.subject = subject
        self.year = year
        self.conference = conference
        self.district = district
        self.region = region
        self.score = score
        self.advance = advance
        self.school = school
        self.school_key = school_key
        self.name = name
        self.comp_key = comp_key
        self.z = z
        self.conf_z = conf_z


class Candidate:
    def __init__(
        self,
        event_type,
        subject,
        conference,
        region,
        school,
        school_key,
        name,
        comp_key,
        district,
        district_score,
        district_z,
        conference_z,
        advance,
        strength_mu=0.0,
        strength_sigma=1.0,
        history_count=0,
    ):
        self.event_type = event_type
        self.subject = subject
        self.conference = conference
        self.region = region
        self.school = school
        self.school_key = school_key
        self.name = name
        self.comp_key = comp_key
        self.district = district
        self.district_score = district_score
        self.district_z = district_z
        self.conference_z = conference_z
        self.advance = advance
        self.strength_mu = strength_mu
        self.strength_sigma = strength_sigma
        self.history_count = history_count


class HistoryIndex:

    def __init__(self, comp_region, comp_conf, school_region, school_conf):
        self.comp_region = comp_region
        self.comp_conf = comp_conf
        self.school_region = school_region
        self.school_conf = school_conf


def load_model_weights(weights_file):
    weights = dict(DEFAULT_MODEL_WEIGHTS)
    if weights_file is None:
        return weights

    payload = json.loads(weights_file.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("weights file must contain a JSON object")

    for key, value in payload.items():
        if key not in weights:
            continue
        weights[key] = float(value)

    return weights


def normalize_text(value):
    lowered = value.lower().strip()
    simplified = re.sub(r"[^a-z0-9]+", " ", lowered)
    return re.sub(r"\s+", " ", simplified).strip()


def to_int(value):
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        return int(float(text))
    except ValueError:
        return None


def to_float(value):
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def district_to_region(district):
    if district is None:
        return None
    if 1 <= district <= 8:
        return 1
    if 9 <= district <= 16:
        return 2
    if 17 <= district <= 24:
        return 3
    if 25 <= district <= 32:
        return 4
    return None


def mean_std(values):
    if not values:
        return 0.0, 1.0
    mean = sum(values) / len(values)
    if len(values) < 2:
        return mean, 1.0
    variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    std = math.sqrt(variance)
    return mean, std if std > 1e-9 else 1.0


def recency_weight(year, target_year, half_life=4.0):
    age = max(0, target_year - year)
    return 0.5 ** (age / half_life)


def weighted_mean(points, target_year):
    if not points:
        return None
    weighted_sum = 0.0
    total_weight = 0.0
    for year, value in points:
        w = recency_weight(year, target_year)
        weighted_sum += w * value
        total_weight += w
    if total_weight <= 0.0:
        return None
    return weighted_sum / total_weight


def weighted_std(points, target_year):
    if len(points) < 2:
        return None
    mean = weighted_mean(points, target_year)
    if mean is None:
        return None
    weighted_var_sum = 0.0
    total_weight = 0.0
    for year, value in points:
        w = recency_weight(year, target_year)
        weighted_var_sum += w * ((value - mean) ** 2)
        total_weight += w
    if total_weight <= 0.0:
        return None
    std = math.sqrt(weighted_var_sum / total_weight)
    return std if std > 1e-9 else 0.35


def load_rows(level, event_type):
    rows = []
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Raw data directory does not exist: {RAW_DIR}")

    for subject_dir in sorted(RAW_DIR.iterdir()):
        if not subject_dir.is_dir():
            continue
        level_dir = subject_dir / level
        if not level_dir.is_dir():
            continue

        for json_file in sorted(level_dir.glob("*.json")):
            try:
                payload = json.loads(json_file.read_text(encoding="utf-8"))
            except Exception:
                continue

            metadata = payload.get("metadata", {})
            year = to_int(metadata.get("year"))
            if year is None:
                continue
            subject = str(metadata.get("subject") or subject_dir.name).strip()

            for item in payload.get(event_type, []):
                school = str(item.get("school") or "").strip()
                if not school:
                    continue
                school_key = normalize_text(school)
                if not school_key:
                    continue

                if event_type == "individuals":
                    name = str(item.get("name") or "").strip()
                    if not name:
                        continue
                    name_key = normalize_text(name)
                    if not name_key:
                        continue
                    comp_key = f"{name_key}|{school_key}"
                else:
                    name = ""
                    comp_key = school_key

                rows.append(
                    ResultRow(
                        subject=subject,
                        year=year,
                        conference=to_int(item.get("conference")),
                        district=to_int(item.get("district")),
                        region=to_int(item.get("region")),
                        score=to_float(item.get("score")),
                        advance=(str(item.get("advance")).strip() if item.get("advance") is not None else None),
                        school=school,
                        school_key=school_key,
                        name=name,
                        comp_key=comp_key,
                    )
                )

    return rows


def annotate_event_z(rows, group_fields, target_attr="z"):
    grouped_indices = defaultdict(list)

    for idx, row in enumerate(rows):
        if row.score is None:
            continue
        key = tuple(getattr(row, field) for field in group_fields)
        if any(value is None for value in key):
            continue
        grouped_indices[key].append(idx)

    for indices in grouped_indices.values():
        scores = [rows[i].score for i in indices if rows[i].score is not None]
        mean, std = mean_std(scores)
        for idx in indices:
            score = rows[idx].score
            if score is None:
                setattr(rows[idx], target_attr, 0.0)
            else:
                setattr(rows[idx], target_attr, (score - mean) / std)


def build_history_index(rows, target_year):
    comp_region = defaultdict(list)
    comp_conf = defaultdict(list)
    school_region = defaultdict(list)
    school_conf = defaultdict(list)

    for row in rows:
        if row.year >= target_year:
            continue
        if row.conference is None:
            continue
        if row.score is None:
            continue

        region = row.region if row.region is not None else district_to_region(row.district)
        if region is None:
            continue

        comp_region[(row.subject, row.conference, region, row.comp_key)].append((row.year, row.z))
        comp_conf[(row.subject, row.conference, row.comp_key)].append((row.year, row.z))
        school_region[(row.subject, row.conference, region, row.school_key)].append((row.year, row.z))
        school_conf[(row.subject, row.conference, row.school_key)].append((row.year, row.z))

    return HistoryIndex(
        comp_region=comp_region,
        comp_conf=comp_conf,
        school_region=school_region,
        school_conf=school_conf,
    )


def collect_prior_presence(region_rows, target_year):
    prior_comp = set()
    prior_school = set()
    for row in region_rows:
        if row.year != target_year - 1:
            continue
        if row.conference is None:
            continue
        if row.region is None:
            continue
        prior_comp.add((row.subject, row.conference, row.region, row.comp_key))
        prior_school.add((row.subject, row.conference, row.region, row.school_key))
    return prior_comp, prior_school


def make_candidates(target_district_rows, event_type, target_year):
    target_rows = [row for row in target_district_rows if row.year == target_year]
    annotate_event_z(target_rows, ["subject", "year", "conference", "district"], target_attr="z")
    annotate_event_z(target_rows, ["subject", "year", "conference"], target_attr="conf_z")

    grouped = defaultdict(dict)

    for row in target_rows:
        if row.advance is None or row.advance == "":
            continue
        if row.conference is None or row.district is None or row.score is None:
            continue

        region = district_to_region(row.district)
        if region is None:
            continue

        event_key = (row.subject, row.conference, region)
        existing = grouped[event_key].get(row.comp_key)
        if existing is not None and existing.district_score >= row.score:
            continue

        grouped[event_key][row.comp_key] = Candidate(
            event_type=event_type,
            subject=row.subject,
            conference=row.conference,
            region=region,
            school=row.school,
            school_key=row.school_key,
            name=row.name,
            comp_key=row.comp_key,
            district=row.district,
            district_score=row.score,
            district_z=row.z,
            conference_z=row.conf_z,
            advance=row.advance,
        )

    return {key: list(value.values()) for key, value in grouped.items()}


def estimate_strength(
    candidate,
    target_year,
    region_history,
    district_history,
    prior_comp,
    prior_school,
    model_weights=None,
):
    w = DEFAULT_MODEL_WEIGHTS if model_weights is None else model_weights

    subj = candidate.subject
    conf = candidate.conference
    reg = candidate.region
    comp = candidate.comp_key
    school = candidate.school_key

    comp_reg = region_history.comp_region.get((subj, conf, reg, comp), [])
    comp_conf = region_history.comp_conf.get((subj, conf, comp), [])
    school_reg = region_history.school_region.get((subj, conf, reg, school), [])
    school_conf = region_history.school_conf.get((subj, conf, school), [])

    comp_reg_dist = district_history.comp_region.get((subj, conf, reg, comp), [])
    school_reg_dist = district_history.school_region.get((subj, conf, reg, school), [])

    comp_reg_mu = weighted_mean(comp_reg, target_year)
    comp_conf_mu = weighted_mean(comp_conf, target_year)
    school_reg_mu = weighted_mean(school_reg, target_year)
    school_conf_mu = weighted_mean(school_conf, target_year)
    comp_reg_dist_mu = weighted_mean(comp_reg_dist, target_year)
    school_reg_dist_mu = weighted_mean(school_reg_dist, target_year)

    mu = (
        w["w_conf_z"] * candidate.conference_z
        + w["w_district_z"] * candidate.district_z
    )

    hist_n = 0

    if comp_reg_mu is not None:
        mu += w["w_comp_region"] * comp_reg_mu
        hist_n += len(comp_reg)
    elif comp_conf_mu is not None:
        mu += w["w_comp_conf"] * comp_conf_mu
        hist_n += len(comp_conf)

    if school_reg_mu is not None:
        mu += w["w_school_region"] * school_reg_mu
        hist_n += min(4, len(school_reg))
    elif school_conf_mu is not None:
        mu += w["w_school_conf"] * school_conf_mu
        hist_n += min(3, len(school_conf))

    if comp_reg_dist_mu is not None:
        mu += w["w_comp_region_dist"] * comp_reg_dist_mu
        hist_n += min(3, len(comp_reg_dist))

    if school_reg_dist_mu is not None:
        mu += w["w_school_region_dist"] * school_reg_dist_mu
        hist_n += min(2, len(school_reg_dist))

    if (subj, conf, reg, comp) in prior_comp:
        mu += w["bonus_prior_comp"]
    elif (subj, conf, reg, school) in prior_school:
        mu += w["bonus_prior_school"]

    vol = weighted_std(comp_reg or comp_conf, target_year)

    sigma = w["sigma_base"]
    if hist_n >= 9:
        sigma -= w["sigma_hist9_delta"]
    elif hist_n >= 5:
        sigma -= w["sigma_hist5_delta"]
    elif hist_n >= 2:
        sigma -= w["sigma_hist2_delta"]
    else:
        sigma += w["sigma_sparse_delta"]

    if vol is not None:
        blend = min(0.95, max(0.05, w["sigma_blend"]))
        sigma = blend * sigma + (1.0 - blend) * max(0.35, min(1.8, vol))

    candidate.strength_mu = mu
    candidate.strength_sigma = min(1.8, max(0.55, sigma))
    candidate.history_count = hist_n

def simulate_event(candidates, sims, rng):
    n = len(candidates)
    if n == 0:
        return []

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
                "district": cand.district,
                "advance": cand.advance,
                "district_score_2026": round(cand.district_score, 3),
                "district_z_2026": round(cand.district_z, 4),
                "conference_z_2026": round(cand.conference_z, 4),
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
            -row["win_probability"],
            row["expected_place"],
            -row["district_score_2026"],
        )
    )

    for rank, row in enumerate(predictions, start=1):
        row["predicted_rank"] = rank

    return predictions


def run_simulation(candidates_by_event, sims, seed):
    rng = random.Random(seed)
    events = []

    for event_key in sorted(candidates_by_event, key=lambda k: (k[0], k[1], k[2])):
        candidates = candidates_by_event[event_key]
        predictions = simulate_event(candidates, sims=sims, rng=rng)
        if not predictions:
            continue

        subject, conference, region = event_key
        events.append(
            {
                "subject": subject,
                "conference": conference,
                "region": region,
                "field_size": len(candidates),
                "predictions": predictions,
            }
        )

    return events


def write_ranked_csv(path, events, top_n, event_type):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "event_type",
                "subject",
                "conference",
                "region",
                "field_size",
                "predicted_rank",
                "name",
                "school",
                "district",
                "advance",
                "win_probability",
                "top3_probability",
                "expected_place",
                "district_score_2026",
                "district_z_2026",
                "conference_z_2026",
                "strength_mu",
                "strength_sigma",
                "history_count",
            ],
        )
        writer.writeheader()

        for event in events:
            predictions = event["predictions"]
            for row in predictions[:top_n]:
                writer.writerow(
                    {
                        "event_type": event_type,
                        "subject": event["subject"],
                        "conference": event["conference"],
                        "region": event["region"],
                        "field_size": event["field_size"],
                        "predicted_rank": row["predicted_rank"],
                        "name": row["name"],
                        "school": row["school"],
                        "district": row["district"],
                        "advance": row["advance"],
                        "win_probability": round(row["win_probability"], 6),
                        "top3_probability": round(row["top3_probability"], 6),
                        "expected_place": round(row["expected_place"], 6),
                        "district_score_2026": row["district_score_2026"],
                        "district_z_2026": row["district_z_2026"],
                        "conference_z_2026": row["conference_z_2026"],
                        "strength_mu": row["strength_mu"],
                        "strength_sigma": row["strength_sigma"],
                        "history_count": row["history_count"],
                    }
                )


def write_winners_csv(path, individual_events, team_events):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "event_type",
                "subject",
                "conference",
                "region",
                "winner_name",
                "winner_school",
                "winner_win_probability",
                "runner_up_name",
                "runner_up_school",
                "runner_up_win_probability",
                "field_size",
            ],
        )
        writer.writeheader()

        def emit(events, event_type):
            for event in events:
                preds = event["predictions"]
                if not preds:
                    continue
                winner = preds[0]
                runner_up = preds[1] if len(preds) > 1 else None
                writer.writerow(
                    {
                        "event_type": event_type,
                        "subject": event["subject"],
                        "conference": event["conference"],
                        "region": event["region"],
                        "winner_name": winner["name"],
                        "winner_school": winner["school"],
                        "winner_win_probability": round(winner["win_probability"], 6),
                        "runner_up_name": "" if runner_up is None else runner_up["name"],
                        "runner_up_school": "" if runner_up is None else runner_up["school"],
                        "runner_up_win_probability": ""
                        if runner_up is None
                        else round(runner_up["win_probability"], 6),
                        "field_size": event["field_size"],
                    }
                )

        emit(individual_events, "individuals")
        emit(team_events, "teams")
