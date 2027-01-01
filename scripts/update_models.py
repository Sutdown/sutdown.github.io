"""Refresh the Models dashboard from AA and Arena's style-controlled overall split."""
import json
import math
import re
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import pyarrow.parquet as parquet
import requests

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data/model_scores.json"
CATALOG = ROOT / "scripts/model_catalog.json"
AA = "https://artificialanalysis.ai/leaderboards/models"
ARENA = "https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset/resolve/main/text_style_control/latest-00000-of-00001.parquet"


def download(url):
    response = requests.get(url, timeout=(10, 45))
    response.raise_for_status()
    return response.content


def read_aa(html):
    chunks = re.findall(r'self\.__next_f\.push\(\[1,("(?:\\.|[^"\\])*")\]\)', html)
    payload = "".join(json.loads(chunk) for chunk in chunks)
    _, marker, data = payload.partition('"initialModels":')
    if not marker:
        raise ValueError("Missing AA model list")
    rows, _ = json.JSONDecoder().raw_decode(data)
    return rows


def valid_score(value):
    return isinstance(value, (int, float)) and math.isfinite(value) and value > 0


def rank_aa(rows):
    best = {}
    for row in rows:
        score = row.get("intelligenceIndex")
        if not valid_score(score):
            continue
        name = row["release"]["name"]
        if name not in best or score > best[name]["intelligenceIndex"]:
            best[name] = row
    ranked = sorted(best.items(), key=lambda pair: -pair[1]["intelligenceIndex"])
    return {name: dict(row, rank=i) for i, (name, row) in enumerate(ranked, 1)}


def rank_arena(rows):
    overall = [row for row in rows if row["category"] == "overall"]
    dates = {row["leaderboard_publish_date"] for row in overall}
    if len(dates) != 1 or len(overall) < 100:
        raise ValueError("Incomplete Arena snapshot")
    best = {}
    for row in sorted(overall, key=lambda record: record["rank"]):
        if not valid_score(row["rating"]):
            raise ValueError("Invalid Arena rating")
        # Only merge known reasoning settings. Preview and dated releases stay distinct.
        name = re.sub(r" \((?:max|xhigh|high|medium|low|minimal)\)$", "", row["model_name"], flags=re.I)
        best.setdefault(name, row)
    return best, dates.pop(), len(overall)


def snapshot(rows, arena_rows):
    aa = rank_aa(rows)
    arena, date, count = rank_arena(arena_rows)
    catalog = json.loads(CATALOG.read_text(encoding="utf8"))
    if len(aa.keys() & catalog.keys()) < 10 or len(arena.keys() & catalog.keys()) < 10:
        raise ValueError("Too few verified model matches")
    names = list(dict.fromkeys([*catalog, *list(aa)[:10], *list(arena)[:10]]))
    models = []
    for name in names:
        a, b = aa.get(name), arena.get(name)
        if not a and not b:
            continue
        info = catalog.get(name)
        if not info:
            vendor = a["modelCreatorName"] if a else b["organization"]
            info = dict(id=f"new{len(models)}", vendor=vendor, short=name, region="unknown",
                        traits=[], buy=AA if a else "https://arena.ai/leaderboard/text")
        model = dict(info, name=name, aa=None, cost=None, arena=None)
        details = []
        if a:
            score = a["intelligenceIndex"]
            cost = a.get("intelligenceIndexCostPerTask")
            model.update(aa=round(score), aaRank=a["rank"])
            if valid_score(cost):
                model["cost"] = round(cost, 2) if cost >= 0.1 else float(f"{cost:.4g}")
            details.append(f'AA · {a["shortName"]} {score:.2f} 分')
        if b:
            model.update(arena=round(b["rating"]), arRank=b["rank"])
            details.append(f'Arena · {b["model_name"]} {b["rating"]:.2f} 分（{int(b["vote_count"]):,} 票）')
        model["desc"] = "。".join(details) + "。"
        models.append(model)
    if sum(m["cost"] is not None for m in models) < 10:
        raise ValueError("Missing AA task costs")
    return dict(arenaDate=date, arenaCount=count, models=models)


def main():
    aa = read_aa(download(AA).decode("utf8"))
    arena = parquet.read_table(BytesIO(download(ARENA))).to_pylist()
    result = snapshot(aa, arena)
    previous = json.loads(OUTPUT.read_text(encoding="utf8")) if OUTPUT.exists() else {}
    previous.pop("updated", None)
    if previous and result["arenaDate"] < previous["arenaDate"]:
        raise ValueError("Arena snapshot is older than the saved data")
    if previous == result:
        print("Model scores unchanged")
        return
    result["updated"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    tmp = OUTPUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8", newline="\n")
    tmp.replace(OUTPUT)
    print(f'Updated {len(result["models"])} models')


if __name__ == "__main__":
    main()
