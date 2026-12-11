import pandas as pd
import pystac_client

CSV_PATH = "dataset/selected_300_unique.csv"

df = pd.read_csv(CSV_PATH)
row = df.iloc[0]

latitude = float(row["latitude"])
longitude = float(row["longitude"])
patch_id = row["patch_id"]

date_string = patch_id.split("_")[2]
date = f"{date_string[:4]}-{date_string[4:6]}-{date_string[6:8]}"

print("Patch ID :", patch_id)
print("Latitude :", latitude)
print("Longitude:", longitude)
print("Date     :", date)

print("\nConnecting to STAC...")

catalog = pystac_client.Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1"
)

print("Searching WITHOUT MGRS tile filter...")

search = catalog.search(
    collections=["sentinel-2-l2a"],
    intersects={
        "type": "Point",
        "coordinates": [longitude, latitude]
    },
    datetime=f"{date}T00:00:00Z/{date}T23:59:59Z"
)

items = list(search.items())

print("\nScenes found:", len(items))

for i, item in enumerate(items[:10], start=1):
    print("\nScene", i)
    print("ID:", item.id)
    print("Date:", item.datetime)
    print(
        "MGRS:",
        item.properties.get("s2:mgrs_tile")
    )
    print(
        "Cloud:",
        item.properties.get("eo:cloud_cover")
    )