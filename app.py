import json, joblib, pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from core import FEATURES, LABELS, risk_level, simulate, warn

app = Flask(__name__, static_folder="static")
model = joblib.load("models/glof_model.joblib")
lakes = pd.read_csv("data/lakes.csv"); settlements = pd.read_csv("data/settlements.csv")
metrics = json.load(open("models/metrics.json"))

def p_of(row): return float(model.predict_proba(pd.DataFrame([row])[FEATURES])[0, 1])
SIMS = {}
for _, r in lakes.iterrows():
    d = r.to_dict(); SIMS[int(r.lake_id)] = simulate(d, settlements, p_of(d))

@app.get("/")
def home(): return send_from_directory("static", "index.html")

@app.get("/3d")
def view3d(): return send_from_directory("static", "flood3d.html")

@app.get("/api/lakes")
def api_lakes():
    out = []
    for _, r in lakes.iterrows():
        s = SIMS[int(r.lake_id)]; p = s["burst_probability"]
        out.append({**r.to_dict(), "risk": p, "level": risk_level(p), "peak_q": s["peak_discharge_m3s"], "exposed": len(s["exposed"]), "pop_exposed": sum(e["pop"] for e in s["exposed"])})
    return jsonify(out)

@app.get("/api/simulate/<int:i>")
def api_sim(i): return jsonify(SIMS[i]) if i in SIMS else (jsonify(error="unknown lake"), 404)

@app.post("/api/predict")
def api_predict():
    d = request.get_json(force=True)
    try: row = {k: float(d[k]) for k in FEATURES}
    except Exception: return jsonify(error=f"Provide numeric fields: {FEATURES}"), 400
    p = p_of(row); return jsonify(probability=round(p, 4), level=risk_level(p))

@app.get("/api/warn")
def api_warn():
    try: lat, lon = float(request.args["lat"]), float(request.args["lon"])
    except Exception: return jsonify(error="lat & lon required"), 400
    a = warn(lat, lon, list(SIMS.values()))
    return jsonify(lat=lat, lon=lon, status="ALERT" if a and a[0]["score"] > .08 else "SAFE", alerts=a)

@app.get("/api/model")
def api_model(): return jsonify(metrics=metrics, labels=LABELS)

if __name__ == "__main__":
    app.run(debug=False, port=5000)
