#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


@dataclass
class ModelArtifacts:
    feature_names: List[str]
    coef: List[float]
    intercept: float
    weekly_rows: int
    feature_stats: Dict[str, Dict[str, float]]


def parse_date(value: str) -> Optional[date]:
    if not value:
        return None
    for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S.%fZ", "%Y-%m-%dT%H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).date()
    except ValueError:
        return None


def parse_datetime(value: str) -> Optional[datetime]:
    if not value:
        return None
    for fmt in (
        "%Y-%m-%dT%H:%M:%S.%fZ",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
    ):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).replace(tzinfo=None)
    except ValueError:
        return None


def parse_hhmm(value: str) -> Optional[time]:
    if not value:
        return None
    for fmt in ("%H:%M", "%H:%M:%S"):
        try:
            return datetime.strptime(value, fmt).time()
        except ValueError:
            continue
    return None


def safe_float(value: object, default: float = 0.0) -> float:
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if not s:
        return default
    out = []
    dot_used = False
    for ch in s:
        if ch.isdigit():
            out.append(ch)
        elif ch == "." and not dot_used:
            out.append(ch)
            dot_used = True
        elif ch == "-" and not out:
            out.append(ch)
    try:
        return float("".join(out))
    except ValueError:
        return default


def slug(s: str) -> str:
    x = re.sub(r"[^a-z0-9]+", "_", s.lower().strip())
    return x.strip("_") or "unknown"


def mean(values: List[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    arr = sorted(values)
    if len(arr) == 1:
        return arr[0]
    pos = (len(arr) - 1) * (p / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return arr[lo]
    frac = pos - lo
    return arr[lo] * (1 - frac) + arr[hi] * frac


def dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def solve_linear_system(a: List[List[float]], b: List[float]) -> List[float]:
    n = len(a)
    aug = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            raise ValueError("Singular matrix while fitting model")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]

        piv = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= piv

        for r in range(n):
            if r == col:
                continue
            f = aug[r][col]
            for j in range(col, n + 1):
                aug[r][j] -= f * aug[col][j]
    return [aug[i][n] for i in range(n)]


def choose_user_id(data: dict, explicit_user_id: Optional[str]) -> str:
    if explicit_user_id:
        return explicit_user_id
    wr = data.get("WeightReadings", {})
    if not isinstance(wr, dict) or not wr:
        raise ValueError("No WeightReadings found")
    return max(wr.keys(), key=lambda uid: len(wr.get(uid, {})))


def daterange(start: date, end: date) -> Iterable[date]:
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def collect_weight_by_date(data: dict, user_id: str) -> Dict[date, float]:
    grouped = defaultdict(list)
    for entry in (data.get("WeightReadings", {}).get(user_id, {}) or {}).values():
        d = parse_date(entry.get("date"))
        w = safe_float(entry.get("weight"), math.nan)
        if d and not math.isnan(w) and w > 0:
            grouped[d].append(w)
    return {d: mean(vals) for d, vals in grouped.items() if vals}


def get_top_foods(data: dict, user_id: str, limit: int = 120) -> List[str]:
    c = Counter()
    for entry in (data.get("consumed", {}).get(user_id, {}) or {}).values():
        for item in (entry.get("contents") or []):
            name = str(item.get("element", "")).strip().lower()
            if name:
                c[name] += 1
    return [k for k, _ in c.most_common(limit)]


def collect_daily_features(data: dict, user_id: str, top_foods: List[str]) -> Dict[date, Dict[str, float]]:
    daily = defaultdict(lambda: defaultdict(float))
    top_food_set = set(top_foods)

    # consumed + detailed food features
    for entry in (data.get("consumed", {}).get(user_id, {}) or {}).values():
        d = parse_date(entry.get("timestamp"))
        if not d:
            continue
        daily[d]["food_events"] += 1
        for item in (entry.get("contents") or []):
            cnt = safe_float(item.get("count"), 1.0)
            food = str(item.get("element", "")).strip().lower()
            unit = str(item.get("unit", "")).strip().lower()

            daily[d]["food_items"] += 1
            daily[d]["food_quantity"] += cnt

            if food in top_food_set:
                fk = f"food::{slug(food)}"
                daily[d][f"{fk}::count"] += 1
                daily[d][f"{fk}::qty"] += cnt

            if unit:
                uk = f"unit::{slug(unit)}::qty"
                daily[d][uk] += cnt

    # sport
    for entry in (data.get("sportSessions", {}).get(user_id, {}) or {}).values():
        d = parse_date(entry.get("date"))
        if not d:
            continue
        daily[d]["sport_sessions"] += 1

        start_t = parse_hhmm(entry.get("startTime", ""))
        end_t = parse_hhmm(entry.get("endTime", ""))
        if start_t and end_t:
            start_dt = datetime.combine(d, start_t)
            end_dt = datetime.combine(d, end_t)
            if end_dt < start_dt:
                end_dt += timedelta(days=1)
            daily[d]["sport_minutes"] += max(0.0, (end_dt - start_dt).total_seconds() / 60.0)

        measure = str(entry.get("measure", ""))
        if "km" in measure.lower():
            daily[d]["sport_km"] += safe_float(measure)

        stype = str(entry.get("type", "")).strip().lower()
        if stype:
            daily[d][f"sport_type::{slug(stype)}"] += 1

    # water
    for entry in (data.get("watering", {}).get(user_id, {}) or {}).values():
        d = parse_date(entry.get("timestamp"))
        if d:
            daily[d]["water_liters"] += safe_float(entry.get("quantity"), 0.0)

    # sleep
    for entry in (data.get("sleepCycles", {}).get(user_id, {}) or {}).values():
        sdt = parse_datetime(entry.get("startTime", ""))
        edt = parse_datetime(entry.get("endTime", ""))
        if not sdt or not edt or edt < sdt:
            continue
        d = sdt.date()
        hrs = (edt - sdt).total_seconds() / 3600.0
        daily[d]["sleep_hours"] += hrs
        daily[d]["sleep_cycles"] += 1

    # fasting
    f_list = []
    for entry in (data.get("fasting", {}).get(user_id, {}) or {}).values():
        d = parse_date(entry.get("date"))
        bt = parse_hhmm(entry.get("breakTime", ""))
        if d and bt:
            f_list.append(datetime.combine(d, bt))
    f_list.sort()
    for i in range(1, len(f_list)):
        prev_dt, cur_dt = f_list[i - 1], f_list[i]
        hrs = (cur_dt - prev_dt).total_seconds() / 3600.0
        if 6 <= hrs <= 40:
            daily[cur_dt.date()]["fasting_hours"] += hrs
            daily[cur_dt.date()]["fasting_events"] += 1

    return {d: dict(v) for d, v in daily.items()}


def build_weekly_rows(daily: Dict[date, Dict[str, float]], weight: Dict[date, float]) -> Tuple[List[dict], List[str]]:
    rows = []
    days = sorted(weight.keys())
    for i in range(len(days) - 1):
        s = days[i]
        e = days[i + 1]
        gap = (e - s).days
        if gap < 5 or gap > 9:
            continue
        agg = defaultdict(float)
        for d in daterange(s, e):
            for k, v in daily.get(d, {}).items():
                agg[k] += v
        rows.append(
            {
                "week_start": s,
                "week_end": e,
                "start_weight": weight[s],
                "end_weight": weight[e],
                "delta": weight[e] - weight[s],
                "features": dict(agg),
            }
        )

    # feature list from all rows
    all_features = sorted({k for r in rows for k in r["features"].keys()})
    return rows, all_features


def summarize_feature_stats(rows: List[dict], feature_names: List[str]) -> Dict[str, Dict[str, float]]:
    stats = {}
    for f in feature_names:
        vals = [float(r["features"].get(f, 0.0)) for r in rows]
        stats[f] = {
            "mean": mean(vals),
            "p10": percentile(vals, 10),
            "p50": percentile(vals, 50),
            "p90": percentile(vals, 90),
        }
    return stats


def fit_model(rows: List[dict], feature_names: List[str]) -> ModelArtifacts:
    if len(rows) < 8:
        raise ValueError(f"Need >= 8 weekly rows, got {len(rows)}")

    x = [[float(r["features"].get(f, 0.0)) for f in feature_names] for r in rows]
    y = [float(r["delta"]) for r in rows]

    x_aug = [[1.0] + row for row in x]
    dim = len(x_aug[0])
    xtx = [[0.0 for _ in range(dim)] for _ in range(dim)]
    xty = [0.0 for _ in range(dim)]

    for row, target in zip(x_aug, y):
        for i in range(dim):
            xty[i] += row[i] * target
            for j in range(dim):
                xtx[i][j] += row[i] * row[j]

    ridge = 0.5
    for i in range(1, dim):
        xtx[i][i] += ridge

    beta = solve_linear_system(xtx, xty)
    return ModelArtifacts(
        feature_names=feature_names,
        coef=beta[1:],
        intercept=beta[0],
        weekly_rows=len(rows),
        feature_stats=summarize_feature_stats(rows, feature_names),
    )


def recommend_weekly_targets(model: ModelArtifacts, current_weight: float, goal_weight: float, weeks_to_goal: int) -> Dict[str, float]:
    desired_delta = (goal_weight - current_weight) / max(1, weeks_to_goal)
    controllable = [
        "food_events",
        "food_items",
        "food_quantity",
        "sport_sessions",
        "sport_minutes",
        "sport_km",
        "water_liters",
        "sleep_hours",
        "sleep_cycles",
        "fasting_hours",
        "fasting_events",
    ]
    present = [f for f in controllable if f in model.feature_names]
    plan = {f: model.feature_stats[f]["p50"] for f in present}

    coef_map = {f: c for f, c in zip(model.feature_names, model.coef)}

    def pred(vals: Dict[str, float]) -> float:
        arr = [vals.get(f, 0.0) if f in vals else 0.0 for f in model.feature_names]
        return model.intercept + dot(model.coef, arr)

    for _ in range(80):
        p = pred(plan)
        gap = desired_delta - p
        if abs(gap) < 0.02:
            break
        for f in present:
            c = coef_map.get(f, 0.0)
            if abs(c) < 1e-8:
                continue
            direction = -1.0 if c > 0 else 1.0
            if gap > 0:
                direction *= -1.0
            lo = model.feature_stats[f]["p10"]
            hi = model.feature_stats[f]["p90"]
            step = max(0.05, 0.08 * (hi - lo))
            plan[f] = min(hi, max(lo, plan[f] + direction * step))

    plan["sleep_hours"] = min(max(plan.get("sleep_hours", 49.0), 49.0), 63.0)
    plan["sport_sessions"] = max(2.0, plan.get("sport_sessions", 2.0))
    plan["sport_minutes"] = max(90.0, plan.get("sport_minutes", 90.0))
    return plan


def choose_sport_types(data: dict, user_id: str, desired_sessions: int) -> List[str]:
    c = Counter()
    for entry in (data.get("sportSessions", {}).get(user_id, {}) or {}).values():
        t = str(entry.get("type", "")).strip()
        if not t:
            continue
        tl = t.lower()
        if "walk" in tl or "jogg" in tl:
            continue
        if tl in {"other", "none", "n/a"}:
            continue
        c[t] += 1
    if not c:
        return ["Cycling", "Strength Training", "HIIT"][: max(1, desired_sessions)]
    return [k for k, _ in c.most_common(max(1, desired_sessions))]


def extract_meal_patterns(data: dict, user_id: str) -> Tuple[Dict[str, Counter], Dict[str, float], Dict[str, str]]:
    meal_defs = data.get("scheduleMeals", {}).get(user_id, {}) or {}
    meal_map = {}
    meal_time = defaultdict(list)
    meal_label = {}
    for mid, v in meal_defs.items():
        label = str(v.get("meal", "Meal")).strip() or "Meal"
        meal_map[mid] = label
        meal_label[label] = label
        t = parse_hhmm(str(v.get("time", "")))
        if t:
            meal_time[label].append(t.hour + t.minute / 60.0)

    if not meal_label:
        meal_label = {"Breakfast": "Breakfast", "Lunch": "Lunch", "Dinner": "Dinner"}

    foods_by_meal = defaultdict(Counter)
    qty_by_food = defaultdict(list)

    for entry in (data.get("consumed", {}).get(user_id, {}) or {}).values():
        label = meal_map.get(entry.get("meal"), "Meal")
        ts = parse_datetime(entry.get("timestamp", ""))
        if ts and label == "Meal":
            h = ts.hour
            if h < 11:
                label = "Breakfast"
            elif h < 17:
                label = "Lunch"
            else:
                label = "Dinner"
        for item in (entry.get("contents") or []):
            f = str(item.get("element", "")).strip()
            if not f:
                continue
            foods_by_meal[label][f] += 1
            qty_by_food[f].append(safe_float(item.get("count"), 1.0))

    meal_time_text = {}
    for m in list(meal_label.keys()) + ["Breakfast", "Lunch", "Dinner"]:
        vals = meal_time.get(m, [])
        if vals:
            hh = int(round(mean(vals))) % 24
            meal_time_text[m] = f"{hh:02d}:00"
    meal_time_text.setdefault("Breakfast", "09:00")
    meal_time_text.setdefault("Lunch", "14:00")
    meal_time_text.setdefault("Dinner", "20:00")

    qty_median = {food: percentile(vals, 50) for food, vals in qty_by_food.items() if vals}
    return foods_by_meal, qty_median, meal_time_text


def generate_schedule(data: dict, user_id: str, model: ModelArtifacts, plan: Dict[str, float]) -> Dict[str, object]:
    coef_map = {f: c for f, c in zip(model.feature_names, model.coef)}
    foods_by_meal, qty_median, meal_times = extract_meal_patterns(data, user_id)

    sport_sessions = max(1, int(round(plan.get("sport_sessions", 3))))
    sport_minutes_total = plan.get("sport_minutes", 210.0)
    if sport_minutes_total < sport_sessions * 25:
        sport_minutes_total = sport_sessions * 35
    sleep_daily = plan.get("sleep_hours", 56.0) / 7.0

    chosen_sports = choose_sport_types(data, user_id, sport_sessions)
    canonical_days = [1, 3, 5, 6, 0, 2, 4]
    sport_days = canonical_days[:sport_sessions]

    def best_foods_for_meal(meal_name: str) -> List[Tuple[str, float]]:
        c = foods_by_meal.get(meal_name) or foods_by_meal.get("Meal") or Counter()
        avoid_tokens = {
            "popcorn",
            "chocolate",
            "cookie",
            "cookies",
            "coke",
            "chips",
            "cake",
            "cupcake",
            "tea",
            "coffee",
            "hot chocolate",
        }
        scored = []
        for food, freq in c.items():
            k = f"food::{slug(food.lower())}::qty"
            coef = coef_map.get(k, 0.0)
            # lower coef is better for weight loss
            score = (-coef * 100.0) + min(freq, 30) * 0.2
            fl = food.lower()
            if any(t in fl for t in avoid_tokens):
                score -= 1.4
            scored.append((food, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:6]

    meal_templates = {}
    for meal in ["Breakfast", "Lunch", "Dinner"]:
        picks = best_foods_for_meal(meal)
        if not picks:
            picks = [("Egg", 0.0), ("Rice", 0.0), ("Chicken Breast", 0.0)]
        items = []
        for food, _ in picks[:3]:
            q = qty_median.get(food, 1.0)
            items.append({"food": food, "quantity": round(q, 1)})
        meal_templates[meal] = {
            "time": meal_times.get(meal, {"Breakfast": "09:00", "Lunch": "14:00", "Dinner": "20:00"}[meal]),
            "items": items,
        }

    days = []
    per_sport_minutes = round(sport_minutes_total / max(1, sport_sessions), 1)
    for d in range(7):
        day = {
            "day": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][d],
            "meals": meal_templates,
            "sleep": {
                "start": "23:30",
                "end": (datetime(2000, 1, 1, 23, 30) + timedelta(hours=sleep_daily)).strftime("%H:%M"),
                "target_hours": round(sleep_daily, 2),
            },
            "sport": None,
        }
        if d in sport_days:
            sport_type = chosen_sports[d % len(chosen_sports)]
            day["sport"] = {"type": sport_type, "duration_minutes": per_sport_minutes, "time": "18:30"}
        days.append(day)

    return {
        "weekly_targets": {k: round(v, 2) for k, v in plan.items()},
        "schedule": days,
        "sport_rule": "Walking and jogging are excluded.",
    }


def merge_actual_with_plan(week_start: date, as_of: date, weekly_plan: Dict[str, float], actual_daily: Dict[date, Dict[str, float]], feature_names: List[str]) -> Dict[str, float]:
    elapsed = max(0, min(7, (as_of - week_start).days + 1))
    rem = 7 - elapsed
    out = {f: 0.0 for f in feature_names}

    for i in range(elapsed):
        d = week_start + timedelta(days=i)
        feats = actual_daily.get(d, {})
        for f in feature_names:
            out[f] += feats.get(f, 0.0)

    for f in feature_names:
        out[f] += (weekly_plan.get(f, 0.0) / 7.0) * rem
    return out


def load_actual_log(path: Optional[Path]) -> Dict[date, Dict[str, float]]:
    if not path:
        return {}
    obj = json.loads(path.read_text())
    out = {}
    for d_str, feats in obj.items():
        d = parse_date(d_str)
        if not d or not isinstance(feats, dict):
            continue
        out[d] = {k: safe_float(v) for k, v in feats.items()}
    return out


def predict_week_end_weight(model: ModelArtifacts, week_start_weight: float, weekly_features: Dict[str, float]) -> float:
    x = [weekly_features.get(f, 0.0) for f in model.feature_names]
    delta = model.intercept + dot(model.coef, x)
    return week_start_weight + delta


def top_food_effects(model: ModelArtifacts, top_n: int = 25) -> List[dict]:
    items = []
    for f, c in zip(model.feature_names, model.coef):
        if f.startswith("food::") and f.endswith("::qty"):
            name = f[len("food::") : -len("::qty")].replace("_", " ").title()
            items.append({"food": name, "coef": c, "effect": "decrease" if c < 0 else "increase"})
    items.sort(key=lambda x: abs(x["coef"]), reverse=True)
    return items[:top_n]


def print_report(user_id: str, model: ModelArtifacts, current_weight: float, goal_weight: float, weeks_to_goal: int, plan: Dict[str, float], schedule: Dict[str, object], predicted_end: Optional[float], week_start: Optional[date], as_of: Optional[date]) -> None:
    print("\n=== Smart Weight Effect Model ===")
    print(f"User: {user_id}")
    print(f"Weekly training rows: {model.weekly_rows}")
    print(f"Feature count (includes detailed food/unit/sport type): {len(model.feature_names)}")
    print(f"Current weight: {current_weight:.2f} kg")
    print(f"Goal weight: {goal_weight:.2f} kg in {weeks_to_goal} weeks")

    print("\nTop detailed food effects (qty feature):")
    for x in top_food_effects(model, 15):
        print(f"- {x['food']}: {x['coef']:+.4f} ({x['effect']} weekly weight)")

    print("\nWeekly targets:")
    for k, v in schedule["weekly_targets"].items():
        print(f"- {k}: {v:.2f}")

    print("\nGenerated weekly schedule:")
    for d in schedule["schedule"]:
        print(f"- {d['day']}")
        for meal_name in ["Breakfast", "Lunch", "Dinner"]:
            m = d["meals"][meal_name]
            foods = ", ".join([f"{i['food']} ({i['quantity']})" for i in m["items"]])
            print(f"  {meal_name} {m['time']}: {foods}")
        print(f"  Sleep: {d['sleep']['start']} -> {d['sleep']['end']} ({d['sleep']['target_hours']}h)")
        if d["sport"]:
            s = d["sport"]
            print(f"  Sport {s['time']}: {s['type']} ({s['duration_minutes']} min)")

    if predicted_end is not None and week_start and as_of:
        print("\nIn-week end prediction:")
        print(f"- Week start: {week_start.isoformat()}")
        print(f"- As of: {as_of.isoformat()}")
        print(f"- Predicted week-end weight: {predicted_end:.2f} kg")


def run_model(data_path: str, user_id: Optional[str], current_weight: Optional[float], goal_weight: float, weeks_to_goal: int, week_start: Optional[str], as_of: Optional[str], actual_log: Optional[str]) -> dict:
    data = json.loads(Path(data_path).read_text())
    uid = choose_user_id(data, user_id)

    top_foods = get_top_foods(data, uid, limit=120)
    daily = collect_daily_features(data, uid, top_foods)
    weight_by_date = collect_weight_by_date(data, uid)
    rows, feature_names = build_weekly_rows(daily, weight_by_date)
    model = fit_model(rows, feature_names)

    if current_weight is None:
        current_weight = weight_by_date[max(weight_by_date)]

    plan = recommend_weekly_targets(model, current_weight, goal_weight, weeks_to_goal)
    schedule = generate_schedule(data, uid, model, plan)

    predicted_end = None
    wstart = parse_date(week_start) if week_start else None
    asof = parse_date(as_of) if as_of else None
    if wstart and asof:
        actual_daily = load_actual_log(Path(actual_log)) if actual_log else {}
        merged = merge_actual_with_plan(wstart, asof, plan, actual_daily, model.feature_names)
        candidates = [w for d, w in weight_by_date.items() if wstart <= d <= wstart + timedelta(days=2)]
        ws_weight = mean(candidates) if candidates else current_weight
        predicted_end = predict_week_end_weight(model, ws_weight, merged)

    return {
        "user_id": uid,
        "weekly_rows": model.weekly_rows,
        "feature_count": len(model.feature_names),
        "intercept": model.intercept,
        "coefficients": {f: c for f, c in zip(model.feature_names, model.coef)},
        "top_food_effects": top_food_effects(model, 25),
        "recommended_weekly_targets": schedule["weekly_targets"],
        "generated_schedule": schedule["schedule"],
        "sport_rule": schedule["sport_rule"],
        "predicted_week_end_weight": predicted_end,
        "current_weight": current_weight,
        "goal_weight": goal_weight,
        "weeks_to_goal": weeks_to_goal,
        "week_start": wstart.isoformat() if wstart else None,
        "as_of": asof.isoformat() if asof else None,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Smart weekly weight planner")
    p.add_argument("--data", default="pdt.json")
    p.add_argument("--user-id", default=None)
    p.add_argument("--current-weight", type=float, default=None)
    p.add_argument("--goal-weight", type=float, required=True)
    p.add_argument("--weeks-to-goal", type=int, default=8)
    p.add_argument("--week-start", default=None)
    p.add_argument("--as-of", default=None)
    p.add_argument("--actual-log", default=None)
    p.add_argument("--json", action="store_true")
    args = p.parse_args()

    result = run_model(
        data_path=args.data,
        user_id=args.user_id,
        current_weight=args.current_weight,
        goal_weight=args.goal_weight,
        weeks_to_goal=args.weeks_to_goal,
        week_start=args.week_start,
        as_of=args.as_of,
        actual_log=args.actual_log,
    )

    if args.json:
        print(json.dumps(result, indent=2))
        return

    # for human-readable output, rebuild minimal model details
    data = json.loads(Path(args.data).read_text())
    uid = result["user_id"]
    top_foods = get_top_foods(data, uid, limit=120)
    daily = collect_daily_features(data, uid, top_foods)
    weight_by_date = collect_weight_by_date(data, uid)
    rows, feature_names = build_weekly_rows(daily, weight_by_date)
    model = fit_model(rows, feature_names)

    print_report(
        user_id=uid,
        model=model,
        current_weight=result["current_weight"],
        goal_weight=result["goal_weight"],
        weeks_to_goal=result["weeks_to_goal"],
        plan=result["recommended_weekly_targets"],
        schedule={"weekly_targets": result["recommended_weekly_targets"], "schedule": result["generated_schedule"]},
        predicted_end=result["predicted_week_end_weight"],
        week_start=parse_date(result["week_start"]) if result["week_start"] else None,
        as_of=parse_date(result["as_of"]) if result["as_of"] else None,
    )


if __name__ == "__main__":
    main()
