"""Shared config, geo helpers, flood-path simulation (physics-based) and warning logic."""
import math, json
import numpy as np, pandas as pd

FEATURES = ["lake_area_ha", "area_growth_pct_5y", "elevation_m", "glacier_slope_deg",
            "dam_type", "freeboard_m", "temp_anomaly_c", "precip_mm_month",
            "glacier_area_km2", "seismic_pga"]
LABELS = {"lake_area_ha": "Lake area (ha)", "area_growth_pct_5y": "Area growth 5y (%)",
          "elevation_m": "Elevation (m)", "glacier_slope_deg": "Glacier slope (deg)",
          "dam_type": "Dam type (0 bedrock,1 ice,2 moraine)", "freeboard_m": "Dam freeboard (m)",
          "temp_anomaly_c": "Temp anomaly (C)", "precip_mm_month": "Monthly precip (mm)",
          "glacier_area_km2": "Parent glacier area (km2)", "seismic_pga": "Seismic PGA (g)"}

def haversine(a_lat, a_lon, b_lat, b_lon):
    R = 6371.0
    p1, p2 = math.radians(a_lat), math.radians(b_lat)
    dphi, dl = p2 - p1, math.radians(b_lon - a_lon)
    h = math.sin(dphi/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    return 2*R*math.asin(math.sqrt(h))

def risk_level(p):
    return "CRITICAL" if p >= .75 else "HIGH" if p >= .5 else "MODERATE" if p >= .25 else "LOW"

# ---------- flood-path simulation ----------
def peak_discharge(volume_m3):
    """Walder & Costa (1996) moraine-dam breach: Qmax = 0.0048 * V^0.896  (m3/s)."""
    return 0.0048 * volume_m3 ** 0.896

def lake_volume(area_ha):
    """Huggel et al. (2002) empirical area-volume relation: V = 0.104 * A^1.42 (A in m2 -> V in m3)."""
    return 0.104 * (area_ha * 1e4) ** 1.42

def build_path(lake, settlements, n_down=4, pts_per_leg=14, seed=0):
    """Route: lake -> lower-elevation settlements (nearest first) with meander, as a polyline."""
    rng = np.random.default_rng(seed)
    cand = settlements[settlements.elev_m < lake["elevation_m"]].copy()
    cand["d"] = [haversine(lake["lat"], lake["lon"], r.lat, r.lon) for r in cand.itertuples()]
    cand = cand[cand.d < 150].sort_values("d").head(n_down)
    # order by decreasing elevation so water flows downhill
    cand = cand.sort_values("elev_m", ascending=False)
    pts = [(lake["lat"], lake["lon"])]
    for r in cand.itertuples():
        a = pts[-1]
        for t in np.linspace(0, 1, pts_per_leg)[1:]:
            wob = math.sin(t*math.pi) * 0.012 * rng.uniform(-1, 1)
            pts.append((a[0] + (r.lat-a[0])*t + wob, a[1] + (r.lon-a[1])*t - wob))
    return pts, cand

def simulate(lake, settlements, p_burst):
    V = lake_volume(lake["lake_area_ha"])
    Q0 = peak_discharge(V)
    pts, cand = build_path(lake, settlements)
    cum = [0.0]
    for a, b in zip(pts[:-1], pts[1:]):
        cum.append(cum[-1] + haversine(*a, *b))
    L = 45.0  # attenuation length scale (km) for confined Himalayan valleys
    drop = lake["elevation_m"] - (cand.elev_m.min() if len(cand) else lake["elevation_m"]-500)
    slope = max(drop / max(cum[-1]*1000, 1), 0.005)
    v = float(np.clip(18*math.sqrt(slope*1.0), 2.5, 9.0))  # m/s wave celerity (empirical)
    path = [{"lat": p[0], "lon": p[1], "km": round(c, 2), "q": round(Q0*math.exp(-c/L)),
             "eta_min": round(c*1000/v/60, 1)} for p, c in zip(pts, cum)]
    exposed = []
    for r in cand.itertuples():
        best = min(range(len(pts)), key=lambda i: haversine(pts[i][0], pts[i][1], r.lat, r.lon))
        c = cum[best]; q = Q0*math.exp(-c/L)
        sev = "SEVERE" if q > 3000 else "MAJOR" if q > 1000 else "MINOR"
        exposed.append({"name": r.name, "lat": r.lat, "lon": r.lon, "pop": int(r.pop),
                        "distance_km": round(c, 1), "arrival_min": round(c*1000/v/60, 1),
                        "peak_q": round(q), "severity": sev})
    return {"lake": lake["name"], "volume_m3": round(V), "peak_discharge_m3s": round(Q0),
            "wave_speed_ms": round(v, 1), "burst_probability": round(p_burst, 3),
            "path": path, "exposed": exposed}

def warn(lat, lon, sims, radius_km=6.0):
    """Location-based early warning: is this point near any simulated flood path?"""
    alerts = []
    for s in sims:
        best = None
        for pt in s["path"]:
            d = haversine(lat, lon, pt["lat"], pt["lon"])
            if best is None or d < best[0]: best = (d, pt)
        d, pt = best
        if d <= radius_km:
            sev = s["burst_probability"] * (1 - d/radius_km)
            alerts.append({"lake": s["lake"], "distance_to_path_km": round(d, 2),
                           "eta_min": pt["eta_min"], "peak_q_here": pt["q"],
                           "burst_probability": s["burst_probability"],
                           "action": "EVACUATE to higher ground (>30 m above river)" if sev > .25 else
                                     "PREPARE: monitor alerts, move away from riverbanks" if sev > .08 else "AWARE: low immediate threat",
                           "score": round(sev, 3)})
    alerts.sort(key=lambda a: -a["score"])
    return alerts
