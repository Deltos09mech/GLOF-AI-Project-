# GLOF-AI: Glacier Outburst Flood Risk, Flood-Path Simulation & Early Warning

## Run (Windows/Mac/Linux, Python 3.9+)
    pip install -r requirements.txt
    python scripts/make_data.py      # builds data/*.csv
    python scripts/train_model.py    # trains & saves models/glof_model.joblib
    python app.py                    # open http://127.0.0.1:5000
(Trained model and data are already included, so `python app.py` works straight away.)

## What it does
1. **ML risk model**: LogReg / Random Forest / Gradient Boosting compared, best by test AUC saved (models/metrics.json).
2. **Flood-path simulation**: lake volume (Huggel 2002) -> peak discharge (Walder & Costa 1996) -> exponential attenuation along a downhill route -> wave arrival time per settlement.
3. **Location-based early warning**: click map / GPS -> nearby flood paths, ETA, peak flow, recommended action.
4. **3D flood view** (`/3d?lake=ID`): MapLibre GL with free AWS terrain tiles and Esri satellite imagery (no API key). Animated flood front over 3D mountains, camera-follow mode, towns turn red on arrival. Ribbon width = flow (not inundation depth; that needs a DEM + hydraulic model).
5. **Web dashboard**: Leaflet + OpenTopoMap, lake risk ranking, what-if predictor.

## IMPORTANT honesty notes
- Training data is **synthetic** (physically-motivated rules + noise), so metrics show the pipeline works, NOT real-world skill.
- Lake coordinates/settlements are approximate demo values; lake feature values are sampled placeholders.
- Flood route is a simplified geometric path, not hydraulic modelling (no DEM routing).
- Not for operational/safety use.

## Making it real
- Real lake area & growth: `scripts/gee_extract.py` (Sentinel-2 NDWI via Google Earth Engine; Landsat works the same way).
- Real inventories/labels: ICIMOD, GAMDAM, and historical GLOF event lists; fill `data/training_data.csv` with the same columns.
- Real flood routing: add SRTM/ALOS DEM and use D8 flow routing (pysheds / whitebox) or HEC-RAS / r.avaflow in `core.build_path`.
- Rainfall/temperature: ERA5; seismic: USGS hazard maps.
