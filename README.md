# Smart Weight Planner

This system trains on your exported health dataset (`pdt.json` / `db.json`) and generates a weekly plan.

## What it models
- Weight start/end progression from historical weekly cadence
- Consumed food details at item level (`element`, `unit`, `count`)
- Sport sessions (type, duration, distance)
- Watering
- Sleep cycles
- Fasting

It includes detailed per-food/per-unit features from your logs, then estimates their relationship with weekly weight change.

## Rule applied
- Walking and jogging are excluded from generated sport recommendations.

## CLI usage

Generate recommendation + full schedule:
```bash
python3 smart_weight_system.py --data pdt.json --goal-weight 80 --weeks-to-goal 12
```

Get machine-readable JSON output:
```bash
python3 smart_weight_system.py --data pdt.json --goal-weight 80 --weeks-to-goal 12 --json
```

Set explicit current weight (otherwise latest reading is used):
```bash
python3 smart_weight_system.py --data pdt.json --goal-weight 80 --weeks-to-goal 12 --current-weight 84.4 --json
```

## Web UI

Run:
```bash
python3 web_app.py
```

Open:
- `http://127.0.0.1:8787`

From UI you can:
- set goal weight,
- set current weight (optional),
- set weeks to goal,
- choose data file path,
- generate 7-day meals/sleep/sport schedule.

## Files
- `smart_weight_system.py`: model + schedule generator
- `web_app.py`: lightweight no-dependency local web app
- `actual_log.sample.json`: optional input sample for in-week prediction mode
