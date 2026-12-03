"""Builds data/training_data.csv (synthetic, physically-motivated) and data/lakes.csv, data/settlements.csv.
Replace with real inventories (ICIMOD, GAMDAM, Sentinel-2/Landsat via scripts/gee_extract.py) for production."""
import numpy as np, pandas as pd, os
rng = np.random.default_rng(42); os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def risk_logit(d):
    return (0.9*np.log1p(d.lake_area_ha)/3 + 0.045*d.area_growth_pct_5y + 0.55*(d.dam_type == 2) + 0.9*(d.dam_type == 1)
            - 0.35*d.freeboard_m/10 + 0.7*d.temp_anomaly_c + 0.004*d.precip_mm_month
            + 0.05*d.glacier_slope_deg + 0.15*d.glacier_area_km2/5 + 4.0*d.seismic_pga - 4.2)

n = 3000
df = pd.DataFrame({
  "lake_area_ha": rng.lognormal(3.3, 0.9, n).clip(2, 400),
  "area_growth_pct_5y": rng.normal(15, 20, n).clip(-10, 120),
  "elevation_m": rng.uniform(3500, 5600, n),
  "glacier_slope_deg": rng.uniform(5, 40, n),
  "dam_type": rng.choice([0, 1, 2], n, p=[.2, .15, .65]),
  "freeboard_m": rng.uniform(1, 60, n),
  "temp_anomaly_c": rng.normal(0.8, 0.5, n),
  "precip_mm_month": rng.uniform(10, 300, n),
  "glacier_area_km2": rng.lognormal(1.2, 0.9, n).clip(.3, 60),
  "seismic_pga": rng.uniform(0.02, 0.45, n)})
p = 1/(1+np.exp(-(2.2*(risk_logit(df) - 1.2) + rng.normal(0, .5, n))))
df["glof_event"] = (rng.random(n) < p).astype(int)
df.round(3).to_csv("data/training_data.csv", index=False)

lakes = [  # name, lat, lon  (approximate demo locations)
 ("South Lhonak Lake", 27.91, 88.18), ("Chorabari Lake", 30.78, 79.05), ("Kolahoi Glacier Lake", 34.17, 75.37),
 ("Gangabal Lake", 34.41, 75.04), ("Samudra Tapu Lake", 32.52, 77.65), ("Chandra Tal Basin", 32.48, 77.61),
 ("Suru Valley Lake", 34.10, 76.00), ("Parang La Lake", 32.30, 78.10), ("Machoi Glacier Lake", 34.28, 75.45),
 ("Dharamsura Lake", 32.60, 77.10)]
rows = []
for i, (nm, la, lo) in enumerate(lakes):
    r = {k: float(df[k].sample(1, random_state=i).iloc[0]) for k in df.columns if k != "glof_event"}
    r.update(lake_id=i, name=nm, lat=la, lon=lo); rows.append(r)
OVR = {0: dict(lake_area_ha=167, area_growth_pct_5y=60, elevation_m=5200, glacier_slope_deg=28, dam_type=2, freeboard_m=5, temp_anomaly_c=1.2, precip_mm_month=180, glacier_area_km2=20, seismic_pga=.3),
       1: dict(lake_area_ha=12, area_growth_pct_5y=5, elevation_m=3800, glacier_slope_deg=25, dam_type=2, freeboard_m=25, temp_anomaly_c=.9, precip_mm_month=200, glacier_area_km2=4, seismic_pga=.25)}  # illustrative values
for i, o in OVR.items(): rows[i].update(o)
pd.DataFrame(rows).round(3).to_csv("data/lakes.csv", index=False)

S = [("Chungthang",27.60,88.64,1790,2500),("Mangan",27.51,88.53,1100,4000),("Singtam",27.23,88.50,300,5000),("Rangpo",27.18,88.53,280,9000),
 ("Kedarnath",30.735,79.067,3583,3000),("Gaurikund",30.65,79.02,1980,2000),("Rudraprayag",30.28,78.98,895,11000),("Srinagar (UK)",30.22,78.78,560,36000),
 ("Pahalgam",34.02,75.32,2200,8000),("Sonamarg",34.30,75.29,2700,1500),("Srinagar (J&K)",34.08,74.80,1585,1200000),("Ganderbal",34.23,74.77,1580,25000),
 ("Kargil",34.56,76.13,2676,16000),("Leh",34.16,77.58,3500,30000),("Keylong",32.57,77.03,3080,1700),("Manali",32.24,77.19,2050,8000),("Kullu",31.96,77.11,1220,18000),
 ("Kaza",32.22,78.07,3800,2000),("Kishtwar",33.31,75.77,1638,20000),("Sumdo",32.10,78.55,3900,300)]
pd.DataFrame(S, columns=["name","lat","lon","elev_m","pop"]).to_csv("data/settlements.csv", index=False)
print("data written", df.glof_event.mean().round(3), "event rate")
