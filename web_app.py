#!/usr/bin/env python3
from __future__ import annotations

import html
import json
import subprocess
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs


HOST = "127.0.0.1"
PORT = 8787


def run_engine(goal_weight: float, weeks_to_goal: int, data_path: str, current_weight: str | None) -> dict:
    cmd = [
        "python3",
        "smart_weight_system.py",
        "--data",
        data_path,
        "--goal-weight",
        str(goal_weight),
        "--weeks-to-goal",
        str(weeks_to_goal),
        "--json",
    ]
    if current_weight:
        cmd.extend(["--current-weight", current_weight])

    out = subprocess.check_output(cmd, text=True)
    return json.loads(out)


def render_page(result: dict | None = None, error: str | None = None, defaults: dict | None = None) -> str:
    defaults = defaults or {}
    goal = html.escape(defaults.get("goal_weight", "80"))
    weeks = html.escape(defaults.get("weeks_to_goal", "12"))
    current = html.escape(defaults.get("current_weight", ""))
    data_path = html.escape(defaults.get("data_path", "pdt.json"))

    result_html = ""
    if error:
        result_html += f"<div class='err'>{html.escape(error)}</div>"

    if result:
        top_food_rows = "".join(
            f"<tr><td>{html.escape(x['food'])}</td><td>{x['coef']:.4f}</td><td>{html.escape(x['effect'])}</td></tr>"
            for x in result.get("top_food_effects", [])[:12]
        )

        day_blocks = []
        for d in result.get("generated_schedule", []):
            meals_html = ""
            for meal in ["Breakfast", "Lunch", "Dinner"]:
                m = d["meals"][meal]
                foods = ", ".join([f"{i['food']} ({i['quantity']})" for i in m["items"]])
                meals_html += f"<li><b>{meal}</b> {m['time']}: {html.escape(foods)}</li>"

            sport = d.get("sport")
            sport_html = "No session"
            if sport:
                sport_html = f"{html.escape(sport['type'])} at {sport['time']} ({sport['duration_minutes']} min)"

            day_blocks.append(
                f"""
                <div class='day'>
                  <h4>{d['day']}</h4>
                  <ul>{meals_html}</ul>
                  <p><b>Sleep:</b> {d['sleep']['start']} -> {d['sleep']['end']} ({d['sleep']['target_hours']}h)</p>
                  <p><b>Sport:</b> {sport_html}</p>
                </div>
                """
            )

        targets = result.get("recommended_weekly_targets", {})
        targets_html = "".join([f"<li><b>{html.escape(k)}</b>: {v:.2f}</li>" for k, v in targets.items()])

        result_html += f"""
        <section>
          <h3>Model Summary</h3>
          <p>User: {html.escape(result['user_id'])}</p>
          <p>Current Weight: <b>{result['current_weight']:.2f} kg</b> | Goal: <b>{result['goal_weight']:.2f} kg</b> in {result['weeks_to_goal']} weeks</p>
          <p>Training weekly rows: {result['weekly_rows']} | Feature count: {result['feature_count']}</p>
          <p><b>Rule:</b> {html.escape(result.get('sport_rule', ''))}</p>
        </section>

        <section>
          <h3>Weekly Targets</h3>
          <ul>{targets_html}</ul>
        </section>

        <section>
          <h3>Top Food Effects (from your detailed logs)</h3>
          <table>
            <tr><th>Food</th><th>Coefficient</th><th>Weight Effect</th></tr>
            {top_food_rows}
          </table>
        </section>

        <section>
          <h3>Generated 7-Day Schedule</h3>
          <div class='grid'>
            {''.join(day_blocks)}
          </div>
        </section>
        """

    return f"""
<!doctype html>
<html>
<head>
  <meta charset='utf-8'/>
  <meta name='viewport' content='width=device-width, initial-scale=1'/>
  <title>Smart Weight Planner</title>
  <style>
    :root {{ --bg:#f5efe4; --card:#fffaf2; --ink:#1f2a37; --accent:#c35b2f; --ok:#0d8a5f; --err:#a81f31; }}
    body {{ font-family: Georgia, 'Times New Roman', serif; background: radial-gradient(circle at top right,#f9e6c8,var(--bg)); color:var(--ink); margin:0; }}
    .wrap {{ max-width:1050px; margin:24px auto; padding:0 16px 24px; }}
    .card {{ background:var(--card); border:1px solid #e6d9c4; border-radius:14px; padding:16px; margin-bottom:16px; box-shadow:0 6px 14px rgba(0,0,0,.06); }}
    h1,h3,h4 {{ margin:8px 0; }}
    form {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:12px; align-items:end; }}
    label {{ display:block; font-size:13px; margin-bottom:4px; }}
    input {{ width:100%; padding:10px; border:1px solid #c7b79f; border-radius:8px; background:white; }}
    button {{ background:var(--accent); color:white; border:none; border-radius:10px; padding:11px 14px; cursor:pointer; font-weight:700; }}
    table {{ width:100%; border-collapse:collapse; }}
    th,td {{ border-bottom:1px solid #e5d8c5; padding:8px; text-align:left; font-size:14px; }}
    .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(260px,1fr)); gap:10px; }}
    .day {{ border:1px solid #eadfcf; border-radius:10px; padding:10px; background:#fff; }}
    .err {{ color:white; background:var(--err); padding:10px; border-radius:8px; margin-bottom:12px; }}
    @media (max-width: 640px) {{ .wrap {{ margin:12px auto; }} }}
  </style>
</head>
<body>
  <div class='wrap'>
    <div class='card'>
      <h1>Smart Weight Planner</h1>
      <p>Set goal and generate weekly meal, sleep, and sport schedule (walking/jogging excluded).</p>
      <form method='post'>
        <div>
          <label>Goal Weight (kg)</label>
          <input name='goal_weight' value='{goal}' required/>
        </div>
        <div>
          <label>Current Weight (kg, optional)</label>
          <input name='current_weight' value='{current}' placeholder='defaults to latest reading'/>
        </div>
        <div>
          <label>Weeks To Goal</label>
          <input name='weeks_to_goal' value='{weeks}' required/>
        </div>
        <div>
          <label>Data Path</label>
          <input name='data_path' value='{data_path}' required/>
        </div>
        <div>
          <button type='submit'>Generate Plan</button>
        </div>
      </form>
    </div>

    <div class='card'>
      {result_html}
    </div>
  </div>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        page = render_page(defaults={"goal_weight": "80", "weeks_to_goal": "12", "data_path": "pdt.json"})
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(page.encode("utf-8"))

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8")
        form = {k: v[0] for k, v in parse_qs(body).items()}

        defaults = {
            "goal_weight": form.get("goal_weight", "80"),
            "weeks_to_goal": form.get("weeks_to_goal", "12"),
            "current_weight": form.get("current_weight", ""),
            "data_path": form.get("data_path", "pdt.json"),
        }

        try:
            result = run_engine(
                goal_weight=float(defaults["goal_weight"]),
                weeks_to_goal=int(defaults["weeks_to_goal"]),
                data_path=defaults["data_path"],
                current_weight=defaults["current_weight"] or None,
            )
            page = render_page(result=result, defaults=defaults)
        except Exception as e:
            page = render_page(error=str(e), defaults=defaults)

        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(page.encode("utf-8"))


def main() -> None:
    server = HTTPServer((HOST, PORT), Handler)
    print(f"Smart Weight Planner UI running on http://{HOST}:{PORT}")
    server.serve_forever()


if __name__ == "__main__":
    main()
