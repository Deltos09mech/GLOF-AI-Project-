import os, re, json, time, hmac, secrets, functools, datetime
import joblib, pandas as pd
from flask import Flask, jsonify, request, send_from_directory, session, redirect, render_template
from werkzeug.security import generate_password_hash, check_password_hash
from core import FEATURES, LABELS, risk_level, simulate, warn
import db

app = Flask(__name__, static_folder=None)
if not os.environ.get("SECRET_KEY"): print("WARNING: SECRET_KEY not set; sessions reset on restart. Set it in production.")
app.config.update(SECRET_KEY=os.environ.get("SECRET_KEY") or secrets.token_hex(32), SESSION_COOKIE_HTTPONLY=True,
                  SESSION_COOKIE_SAMESITE="Lax", SESSION_COOKIE_SECURE=bool(os.environ.get("RENDER")),
                  PERMANENT_SESSION_LIFETIME=datetime.timedelta(days=7))
try: db.init()
except Exception as e: print("DB init:", e)

model = joblib.load("models/glof_model.joblib")
lakes = pd.read_csv("data/lakes.csv"); settlements = pd.read_csv("data/settlements.csv")
metrics = json.load(open("models/metrics.json"))
def p_of(row): return float(model.predict_proba(pd.DataFrame([row])[FEATURES])[0, 1])
SIMS = {int(r.lake_id): simulate(r.to_dict(), settlements, p_of(r.to_dict())) for _, r in lakes.iterrows()}

# ---------- auth helpers ----------
now = lambda: datetime.datetime.utcnow().isoformat(timespec="seconds")
def csrf_token():
    if "csrf" not in session: session["csrf"] = secrets.token_hex(16)
    return session["csrf"]

@app.before_request
def csrf_check():
    if request.method == "POST":
        tok = request.form.get("csrf") or request.headers.get("X-CSRF-Token") or ""
        if not hmac.compare_digest(tok, session.get("csrf", "")): return jsonify(error="Session expired. Reload the page."), 400

def current_user():
    uid = session.get("uid")
    return db.run("SELECT * FROM users WHERE id=?", (uid,), fetch="one") if uid else None

def login_required(f):
    @functools.wraps(f)
    def w(*a, **k):
        u = current_user()
        if not u:
            session.pop("uid", None)
            if request.path.startswith("/api/"): return jsonify(error="login required"), 401
            return redirect("/login?next=" + request.path)
        return f(*a, **k)
    return w

FAILS = {}
def locked(key):
    t = time.time(); FAILS[key] = [x for x in FAILS.get(key, []) if t - x < 600]; return len(FAILS[key]) >= 5
safe_next = lambda n: n if n and n.startswith("/") and not n.startswith("//") else "/"
EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

@app.route("/login", methods=["GET", "POST"])
def login():
    nxt = safe_next(request.values.get("next"))
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower(); key = request.remote_addr + email
        if locked(key): return render_template("auth.html", mode="login", csrf=csrf_token(), next=nxt, error="Too many attempts. Try again in 10 minutes."), 429
        u = db.run("SELECT * FROM users WHERE email=?", (email,), fetch="one")
        if u and check_password_hash(u["password_hash"], request.form.get("password", "")):
            session.clear(); session.permanent = True; session["uid"] = u["id"]; csrf_token()
            db.run("UPDATE users SET last_login=? WHERE id=?", (now(), u["id"])); return redirect(nxt)
        FAILS.setdefault(key, []).append(time.time())
        return render_template("auth.html", mode="login", csrf=csrf_token(), next=nxt, error="Wrong email or password.", email=email), 401
    if current_user(): return redirect(nxt)
    return render_template("auth.html", mode="login", csrf=csrf_token(), next=nxt)

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        f = request.form; name, email = f.get("name", "").strip(), f.get("email", "").strip().lower()
        pw, phone = f.get("password", ""), f.get("phone", "").strip()[:20]
        err = ("Enter your name." if not name else "Enter a valid email." if not EMAIL.match(email) else
               "Password needs at least 8 characters." if len(pw) < 8 else "Passwords do not match." if pw != f.get("confirm") else
               "That email is already registered. Log in instead." if db.run("SELECT id FROM users WHERE email=?", (email,), fetch="one") else None)
        if err: return render_template("auth.html", mode="register", csrf=csrf_token(), error=err, name=name, email=email, phone=phone), 400
        uid = db.run("INSERT INTO users(name,email,password_hash,phone,created_at,last_login) VALUES(?,?,?,?,?,?)",
                     (name[:80], email, generate_password_hash(pw), phone, now(), now()), insert=True)
        session.clear(); session.permanent = True; session["uid"] = uid; csrf_token(); return redirect("/")
    return render_template("auth.html", mode="register", csrf=csrf_token())

@app.post("/logout")
def logout():
    session.clear(); return jsonify(ok=True)

# ---------- pages ----------
@app.get("/")
@login_required
def home(): return send_from_directory("static", "index.html")

@app.get("/3d")
@login_required
def view3d(): return send_from_directory("static", "flood3d.html")

# ---------- user API ----------
def history(uid):
    return db.run("SELECT lat,lon,status,top_lake,checked_at FROM location_checks WHERE user_id=? ORDER BY id DESC LIMIT 6", (uid,), fetch="all")

@app.get("/api/me")
@login_required
def api_me():
    u = current_user()
    return jsonify(name=u["name"], email=u["email"], phone=u["phone"] or "", home_lat=u["home_lat"], home_lon=u["home_lon"],
                   csrf=csrf_token(), history=history(u["id"]))

@app.get("/api/history")
@login_required
def api_history(): return jsonify(history(session["uid"]))

@app.post("/api/profile")
@login_required
def api_profile():
    d = request.get_json(force=True); name = str(d.get("name", "")).strip()[:80]
    try:
        lat = float(d["home_lat"]) if d.get("home_lat") not in (None, "") else None
        lon = float(d["home_lon"]) if d.get("home_lon") not in (None, "") else None
        assert lat is None or -90 <= lat <= 90; assert lon is None or -180 <= lon <= 180
    except Exception: return jsonify(error="Latitude must be -90..90 and longitude -180..180."), 400
    if not name: return jsonify(error="Name cannot be empty."), 400
    db.run("UPDATE users SET name=?, phone=?, home_lat=?, home_lon=? WHERE id=?", (name, str(d.get("phone", ""))[:20], lat, lon, session["uid"]))
    return jsonify(ok=True)

# ---------- GLOF API (login required) ----------
@app.get("/api/lakes")
@login_required
def api_lakes():
    out = []
    for _, r in lakes.iterrows():
        s = SIMS[int(r.lake_id)]; p = s["burst_probability"]
        out.append({**r.to_dict(), "risk": p, "level": risk_level(p), "peak_q": s["peak_discharge_m3s"],
                    "exposed": len(s["exposed"]), "pop_exposed": sum(e["pop"] for e in s["exposed"])})
    return jsonify(out)

@app.get("/api/simulate/<int:i>")
@login_required
def api_sim(i): return jsonify(SIMS[i]) if i in SIMS else (jsonify(error="unknown lake"), 404)

@app.post("/api/predict")
@login_required
def api_predict():
    d = request.get_json(force=True)
    try: row = {k: float(d[k]) for k in FEATURES}
    except Exception: return jsonify(error=f"Provide numeric fields: {FEATURES}"), 400
    p = p_of(row); return jsonify(probability=round(p, 4), level=risk_level(p))

@app.get("/api/warn")
@login_required
def api_warn():
    try: lat, lon = float(request.args["lat"]), float(request.args["lon"])
    except Exception: return jsonify(error="lat & lon required"), 400
    a = warn(lat, lon, list(SIMS.values())); status = "ALERT" if a and a[0]["score"] > .08 else "SAFE"
    db.run("INSERT INTO location_checks(user_id,lat,lon,status,top_lake,checked_at) VALUES(?,?,?,?,?,?)",
           (session["uid"], lat, lon, status, a[0]["lake"] if a else None, now()))
    return jsonify(lat=lat, lon=lon, status=status, alerts=a)

@app.get("/api/model")
@login_required
def api_model(): return jsonify(metrics=metrics, labels=LABELS)

if __name__ == "__main__":
    app.run(debug=False, port=int(os.environ.get("PORT", 5000)))
