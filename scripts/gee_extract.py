"""OPTIONAL: extract real lake-area time series from Sentinel-2 with Google Earth Engine.
pip install earthengine-api ; earthengine authenticate
Computes NDWI-based glacial lake area in two years -> area growth (%)."""
import ee
ee.Initialize()
def lake_area_ha(lat, lon, year, buf=3000):
    pt = ee.Geometry.Point([lon, lat]).buffer(buf)
    img = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(pt)
           .filterDate(f"{year}-07-01", f"{year}-10-15").filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20)).median())
    water = img.normalizedDifference(["B3", "B8"]).gt(0.2).selfMask()
    a = water.multiply(ee.Image.pixelArea()).reduceRegion(ee.Reducer.sum(), pt, 10, maxPixels=1e10)
    return ee.Number(a.get("nd")).divide(1e4).getInfo()
if __name__ == "__main__":
    a0, a1 = lake_area_ha(27.91, 88.18, 2019), lake_area_ha(27.91, 88.18, 2024)
    print("area ha", a0, a1, "growth %", 100*(a1-a0)/a0)
