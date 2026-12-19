"""Download image assets from Hugging Face's processed Memotion split endpoint."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen
import csv
import json
import time
import pickle
import os

ROOT = Path(__file__).parent
DATA = ROOT / "data"
OUT = DATA / "split_images"
OUT.mkdir(exist_ok=True)
SPLITS = {"train": 5592, "validation": 699, "test": 700}
BASE = "https://datasets-server.huggingface.co/rows?dataset=mteb%2FMMSoc_Memotion_corrected&config=default&split={split}&offset={offset}&length=100"

def get_json(url):
    req = Request(url, headers={"User-Agent": "memotion-course-project/1.0"})
    with urlopen(req, timeout=90) as response:
        return json.load(response)

records = []
cache_path = DATA / "rows_cache.pkl"
if cache_path.exists():
    with cache_path.open("rb") as cache_file:
        records = pickle.load(cache_file)
    print(f"Loaded cached metadata: {len(records)} rows", flush=True)
else:
    for split, total in SPLITS.items():
        for offset in range(0, total, 100):
            url = BASE.format(split=split, offset=offset)
            for attempt in range(8):
                try:
                    payload = get_json(url)
                    break
                except Exception:
                    if attempt == 7:
                        raise
                    time.sleep(min(30, 3 * (attempt + 1)))
            for entry in payload["rows"]:
                row = entry["row"]
                row["split_name"] = split
                row["row_idx"] = entry["row_idx"]
                records.append(row)
            with cache_path.open("wb") as cache_file:
                pickle.dump(records, cache_file)
        print(f"Fetched metadata: {split} ({total})", flush=True)

def download_image(row):
    url = row["image"].get("src")
    if not url:
        return row, "missing source"
    split, index = row["split_name"], row["row_idx"]
    dest = OUT / f"{split}_{index:05d}.jpg"
    if dest.exists() and dest.stat().st_size > 0:
        row["image_file"] = dest.name
        row.pop("image", None)
        row.pop("split", None)
        return row, "cached"
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urlopen(request, timeout=90) as response:
            data = response.read()
        if not data:
            return row, "empty image"
        dest.write_bytes(data)
        return row, "ok"
    except Exception as exc:
        return row, f"error: {exc}"

results = []
errors = []
with ThreadPoolExecutor(max_workers=12) as pool:
    futures = [pool.submit(download_image, row) for row in records]
    for future in as_completed(futures):
        row, status = future.result()
        if status == "ok" or status == "cached":
            row["image_file"] = f"{row['split_name']}_{row['row_idx']:05d}.jpg"
            row.pop("image", None)
            row.pop("split", None)
            results.append(row)
        else:
            errors.append((row.get("split_name"), row.get("row_idx"), status))
        if (len(results) + len(errors)) % 500 == 0:
            print(f"Images ready/processed: {len(results)}/{len(records)}", flush=True)

columns = ["split_name", "row_idx", "image_file", "text_ocr", "text_corrected", "humor", "sarcasm", "offensive", "motivational", "sentiment"]
target = DATA / "memotion_splits.csv"
with target.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()
    writer.writerows(sorted(results, key=lambda row: (row["split_name"], row["row_idx"])))
print(f"Saved {len(results)}/{len(records)} rows and images; {len(errors)} image failures")
for error in errors[:20]:
    print(error)
