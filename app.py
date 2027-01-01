"""Drivora web UI - professional styling. Form -> launch check -> in-browser result card."""

import csv, os, re, json, datetime, subprocess, sys
from flask import Flask, request, render_template_string, redirect, url_for

app = Flask(__name__)
CSV_FILE = "results.csv"
RESULT_FILE = "latest_result.json"

HEAD = """
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
  :root{
    --bg:#0a0e14; --panel:#111722; --panel2:#0e131c; --border:#1e2733;
    --text:#e8edf4; --muted:#8793a5; --faint:#5b6677;
    --brand:#3b82f6; --brand2:#2dd4bf; --ok:#22c55e; --bad:#ef4444;
  }
  *{box-sizing:border-box}
  body{margin:0;min-height:100vh;font-family:'Inter',-apple-system,BlinkMacSystemFont,Helvetica,Arial,sans-serif;
       color:var(--text);display:flex;align-items:center;justify-content:center;padding:28px;-webkit-font-smoothing:antialiased;
       position:relative;overflow:hidden;
       background:
         radial-gradient(800px 420px at 12% -8%, rgba(45,212,191,.12), transparent 60%),
         radial-gradient(820px 480px at 92% 108%, rgba(59,130,246,.16), transparent 60%),
         linear-gradient(160deg,#0f1626 0%, #0a0e16 55%, #080a10 100%);}
  body::before{content:"";position:fixed;inset:0;z-index:0;pointer-events:none;
       background-image:linear-gradient(rgba(255,255,255,.035) 1px,transparent 1px),
                        linear-gradient(90deg,rgba(255,255,255,.035) 1px,transparent 1px);
       background-size:46px 46px;
       -webkit-mask-image:radial-gradient(circle at 50% 40%, #000 0%, transparent 72%);
       mask-image:radial-gradient(circle at 50% 40%, #000 0%, transparent 72%);}
  .wrap{position:relative;z-index:1}
  .wrap{width:100%;max-width:400px}
  .brandrow{display:flex;align-items:center;justify-content:center;gap:12px;margin-bottom:6px}
  .logo{width:38px;height:38px;display:flex;align-items:center;justify-content:center}
  h1{margin:0;font-size:25px;font-weight:700;letter-spacing:-.4px;color:var(--text)}
  .tag{text-align:center;color:var(--muted);margin:4px 0 30px;font-size:11px;letter-spacing:2.5px;text-transform:uppercase;font-weight:500}
  .card{background:var(--panel);border:1px solid var(--border);border-radius:16px;padding:28px 26px;
        box-shadow:0 1px 0 rgba(255,255,255,.03) inset, 0 20px 50px rgba(0,0,0,.45)}
  label{display:block;font-size:11px;color:var(--muted);margin:16px 0 7px;font-weight:600;letter-spacing:.6px;text-transform:uppercase}
  label:first-of-type{margin-top:0}
  input{width:100%;padding:13px 14px;border-radius:10px;border:1px solid var(--border);
        background:var(--panel2);color:var(--text);font-size:15px;font-family:inherit;outline:none;transition:border .15s,box-shadow .15s}
  input:focus{border-color:var(--brand);box-shadow:0 0 0 3px rgba(59,130,246,.18)}
  input::placeholder{color:var(--faint)}
  button,.btn{display:block;width:100%;margin-top:24px;padding:14px;border:0;border-radius:10px;cursor:pointer;text-align:center;text-decoration:none;
         font-size:15px;font-weight:600;letter-spacing:.2px;color:#fff;font-family:inherit;
         background:var(--brand);transition:background .15s,transform .05s}
  button:hover,.btn:hover{background:#2f6fe0}
  button:active,.btn:active{transform:translateY(1px)}
  .btn.secondary{background:transparent;border:1px solid var(--border);color:var(--text)}
  .btn.secondary:hover{background:var(--panel2)}
  .note{text-align:center;color:var(--faint);font-size:12px;margin-top:18px;line-height:1.5}
  .msg{padding:12px 14px;border-radius:10px;margin-bottom:20px;font-size:13.5px;line-height:1.5;border:1px solid}
  .msg.ok{background:rgba(45,212,191,.08);border-color:rgba(45,212,191,.35);color:#7fe3d4}
  .msg.err{background:rgba(239,68,68,.08);border-color:rgba(239,68,68,.35);color:#f3a0a0}
  .feats{display:flex;gap:7px;margin-top:22px;justify-content:center;flex-wrap:wrap}
  .chip{font-size:11px;color:var(--muted);background:var(--panel2);border:1px solid var(--border);padding:6px 11px;border-radius:7px;font-weight:500}
  .badge{display:flex;align-items:center;justify-content:center;width:64px;height:64px;border-radius:50%;margin:0 auto 16px}
  .badge.ok{background:rgba(34,197,94,.12);border:1px solid rgba(34,197,94,.4)}
  .badge.bad{background:rgba(239,68,68,.12);border:1px solid rgba(239,68,68,.4)}
  .verdict{text-align:center;font-size:22px;font-weight:700;letter-spacing:-.2px;margin:0 0 2px}
  .verdict.ok{color:var(--ok)} .verdict.bad{color:var(--bad)}
  .vsub{text-align:center;color:var(--muted);font-size:13px;margin-bottom:20px}
  .rows{border-top:1px solid var(--border);margin-top:4px}
  .row{display:flex;justify-content:space-between;gap:16px;padding:13px 2px;border-bottom:1px solid var(--border);font-size:13.5px}
  .row .k{color:var(--muted);font-weight:500;white-space:nowrap}
  .row .val{color:var(--text);font-weight:600;text-align:right}
  .spin{width:44px;height:44px;margin:6px auto 18px;border:3px solid var(--border);border-top-color:var(--brand);border-radius:50%;animation:sp .9s linear infinite}
  @keyframes sp{to{transform:rotate(360deg)}}
</style>
"""

SHIELD = """<svg class="logo" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
<path d="M12 2.5l7 2.6v5.2c0 4.3-2.9 8.3-7 9.7-4.1-1.4-7-5.4-7-9.7V5.1l7-2.6z"
fill="rgba(59,130,246,.14)" stroke="#3b82f6" stroke-width="1.5" stroke-linejoin="round"/>
<path d="M9 12l2.2 2.2L15.5 10" stroke="#2dd4bf" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>"""

CHECK = """<svg width="30" height="30" viewBox="0 0 24 24" fill="none"><path d="M5 12.5l4.5 4.5L19 7.5" stroke="#22c55e" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>"""
CROSS = """<svg width="28" height="28" viewBox="0 0 24 24" fill="none"><path d="M7 7l10 10M17 7L7 17" stroke="#ef4444" stroke-width="2.4" stroke-linecap="round"/></svg>"""


def shell(inner):
    return (
        "<!doctype html><html lang='en'><head><title>Drivora</title>"
        + HEAD
        + "</head><body><div class='wrap'>"
        + "<div class='brandrow'>"
        + SHIELD
        + "<h1>Drivora</h1></div>"
        + inner
        + "</div></body></html>"
    )


PAGE = shell("""
  <div class="tag">AI Driver Fitness Check</div>
  <div class="card">
    {% if msg %}<div class="msg {{'err' if err else 'ok'}}">{{msg}}</div>{% endif %}
    <form method="post" action="/start">
      <label>Full name</label><input name="name" placeholder="Enter your name" required>
      <label>Email</label><input name="email" type="email" placeholder="you@example.com" required>
      <button type="submit">Start check</button>
    </form>
    <div class="feats"><span class="chip">Alcohol</span><span class="chip">Drug category</span>
      <span class="chip">Drowsiness</span><span class="chip">Reaction game</span></div>
  </div>
  <div class="note">A camera window opens after you start. Sit still for 3 seconds to calibrate.</div>
""")

PROGRESS = (
    "<!doctype html><html lang='en'><head><title>Drivora</title><meta http-equiv='refresh' content='3'>"
    + HEAD
    + "</head><body><div class='wrap'><div class='brandrow'>"
    + SHIELD
    + "<h1>Drivora</h1></div>"
    + """
  <div class="tag">Check in progress</div>
  <div class="card">
    <div class="spin"></div>
    <div style="text-align:center;color:var(--muted);font-size:14px;line-height:1.6">
      Please look at the <b style="color:var(--text)">camera window</b>.<br>Sit still to calibrate, then complete the task.
    </div>
    <div class="note">This page updates automatically when the result is ready.</div>
  </div></div></body></html>"""
)

RESULT = shell(
    """
  <div class="tag">Result &middot; {{r.name}}</div>
  <div class="card">
    <div class="badge {{'ok' if ok else 'bad'}}">"""
    + "{{ check|safe if ok else cross|safe }}"
    + """</div>
    <div class="verdict {{'ok' if ok else 'bad'}}">{{r.verdict}}</div>
    <div class="vsub">{{'No impairment detected' if ok else 'Impairment detected'}}</div>
    <div class="rows">
      <div class="row"><span class="k">Detected</span><span class="val">{{r.detected}}</span></div>
      {% if r.possible %}<div class="row"><span class="k">Possible</span><span class="val">{{r.possible}}</span></div>{% endif %}
      {% if r.game and r.game != '-' %}<div class="row"><span class="k">Assessment</span><span class="val">{{r.game}}</span></div>{% endif %}
      <div class="row"><span class="k">Time</span><span class="val">{{r.time}}</span></div>
    </div>
    <a class="btn secondary" href="/">New check</a>
  </div>
  <div class="note">Record saved to results.csv</div>
"""
)


def valid_email(e):
    """Basic check that the text looks like an email address."""
    return bool(re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", (e or "").strip()))


@app.route("/")
def home():
    """Show the start form."""
    return render_template_string(PAGE, msg=None, err=False)


@app.route("/start", methods=["POST"])
def start():
    """Check the form, then start the camera check in a separate process."""
    name = request.form.get("name", "").strip()
    email = request.form.get("email", "").strip()
    if not name or not valid_email(email):
        return render_template_string(PAGE, msg="Please enter a name and a valid email address.", err=True)
    if os.path.exists(RESULT_FILE):
        os.remove(RESULT_FILE)
    subprocess.Popen([sys.executable, "runner.py", name, email])
    return redirect(url_for("result"))


@app.route("/result")
def result():
    """Show the result, or a progress page while the check is still running."""
    if os.path.exists(RESULT_FILE):
        with open(RESULT_FILE) as f:
            r = json.load(f)
        ok = r.get("verdict") == "OK TO DRIVE"
        return render_template_string(RESULT, r=r, ok=ok, check=CHECK, cross=CROSS)
    return render_template_string(PROGRESS)


if __name__ == "__main__":
    print("Drivora web UI running. Open http://127.0.0.1:5000 in your browser.")
    app.run(host="127.0.0.1", port=5000, debug=False)
