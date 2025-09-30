
import pandas as pd
from datetime import datetime, timedelta
from meteostat import Hourly, Point

lat = 19.43
lon = -99.13
tz  = "America/Mexico_City"

end   = datetime.now()
start = end - timedelta(days=730)  

loc = Point(lat, lon)

df = Hourly(loc, start, end).fetch()

try:
    df = Hourly(loc, start, end).fetch(tz=tz)
except TypeError:
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df = df.tz_convert(tz)

df = df.reset_index().rename(columns={"time": "time"})

rename_map = {
    "temp": "temperature_2m",
    "rhum": "relativehumidity_2m",
    "pres": "pressure_msl",
    "wspd": "wind_speed_10m",
    "prcp": "precipitation"
}
df = df.rename(columns=rename_map)

if "wind_speed_10m" in df.columns:
    df["wind_speed_10m"] = df["wind_speed_10m"] / 3.6

cols = ["time", "temperature_2m", "relativehumidity_2m",
        "pressure_msl", "wind_speed_10m", "precipitation"]
df = df[[c for c in cols if c in df.columns]].copy()

df["time"] = pd.to_datetime(df["time"]).dt.tz_localize(None)

df = df.sort_values("time").reset_index(drop=True)

print(df.head())
print("Primer timestamp:", df["time"].min())
print("Último timestamp :", df["time"].max())

df.to_csv("cdmx_datos_horarios.csv", index=False)
print("Guardado -> cdmx_datos_horarios.csv")
