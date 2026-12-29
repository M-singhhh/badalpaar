#!/usr/bin/env python3
"""BadalPaar: rank soybean fields to visit when cloud hides the optical map.

  python badalpaar.py demo                      # simulated data, no accounts needed
  python badalpaar.py demo --cnn                # also score a 1D CNN (needs torch)
  python badalpaar.py export --fields f.geojson --start 2025-06-15 --end 2025-10-15 \
                             --project my-ee-project --out data.csv
  python badalpaar.py run --data data.csv --date 2025-09-04 --lang hi

CSV columns: field_id, village, sow_date, date, vv_db, vh_db, ndvi
(leave ndvi empty when the field was cloudy).
"""
import argparse
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold

FEATURES = ["vv_db", "vh_db", "vh_vv_db", "rvi", "days"]
MIN_PEERS = 5          # smallest group we are willing to compare against
FLOOR_THRESHOLD = 0.08  # never flag a gap smaller than this
SEQ_LEN = 4            # radar passes seen by the CNN


# ---------------------------------------------------------------- data
def prepare(df):
    """Add model features and the growth-stage group to the raw table."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["sow_date"] = pd.to_datetime(df["sow_date"])
    df = df.dropna(subset=["vv_db", "vh_db"])
    df["days"] = (df["date"] - df["sow_date"]).dt.days
    df = df[df["days"] >= 0]
    df["vh_vv_db"] = df["vh_db"] - df["vv_db"]
    vv, vh = 10 ** (df["vv_db"] / 10), 10 ** (df["vh_db"] / 10)
    df["rvi"] = 4 * vh / (vv + vh)  # dual-pol radar vegetation index
    df["sow_week"] = df["sow_date"].dt.to_period("W").astype(str)
    return df.sort_values(["field_id", "date"]).reset_index(drop=True)


def simulate(seed=7):
    """Two made-up seasons. This is NOT satellite data."""
    rng = np.random.default_rng(seed)
    rows = []
    for year in (2024, 2025):
        for i in range(96):
            sow = pd.Timestamp(year, 6, 18) + pd.Timedelta(days=7 * (i % 3))
            offset, soil = rng.normal(0, 0.025), rng.normal(0, 0.35)
            stressed = year == 2025 and i % 11 == 3
            for k in range(9):
                date = pd.Timestamp(year, 6, 24) + pd.Timedelta(days=12 * k)
                d = (date - sow).days
                ndvi = (0.17 + 0.62 / (1 + np.exp(-(d - 36) / 8))
                        - 0.45 / (1 + np.exp(-(d - 94) / 6)) + offset)
                if stressed:
                    ramp = (date - pd.Timestamp(year, 8, 5)).days / 18
                    ndvi -= 0.22 * min(1.0, max(0.0, ramp))
                cloudy = k in (2, 3, 4, 6)
                rows.append(dict(
                    field_id=f"F-{i + 1:03d}", village=f"V{i % 8 + 1}",
                    sow_date=sow, date=date,
                    vv_db=-13.5 + 4 * ndvi + soil + rng.normal(0, 0.45),
                    vh_db=-23 + 11 * ndvi + 0.6 * soil + rng.normal(0, 0.4),
                    ndvi=np.nan if cloudy else ndvi + rng.normal(0, 0.012)))
    return pd.DataFrame(rows)


def export_earth_engine(fields_path, start, end, project, out, orbit):
    """Field means from Sentinel-1 and Sentinel-2 through Google Earth Engine.

    fields_path: GeoJSON polygons with properties field_id, village, sow_date.
    """
    import json
    import ee

    ee.Initialize(project=project)
    with open(fields_path) as fh:
        fields = ee.FeatureCollection(json.load(fh))
    area = fields.geometry().bounds()

    # One orbit direction, so the viewing angle stays comparable.
    s1 = (ee.ImageCollection("COPERNICUS/S1_GRD_FLOAT")  # linear power
          .filterBounds(area).filterDate(start, end)
          .filter(ee.Filter.eq("instrumentMode", "IW"))
          .filter(ee.Filter.eq("orbitProperties_pass", orbit))
          .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
          .select(["VV", "VH"]))

    def ndvi(img):
        clear = img.select("cs_cdf").gte(0.6)
        return img.normalizedDifference(["B8", "B4"]).rename("ndvi").updateMask(clear)

    s2 = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
          .filterBounds(area)
          .linkCollection(ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"),
                          ["cs_cdf"])
          .map(ndvi))
    blank = ee.Image.constant(0).rename("ndvi").toFloat().updateMask(0)

    days = sorted(set(s1.aggregate_array("system:time_start")
                      .map(lambda t: ee.Date(t).format("YYYY-MM-dd")).getInfo()))
    rows = []
    for day in days:
        d = ee.Date(day)
        radar = s1.filterDate(d, d.advance(1, "day")).mean()
        optical = (s2.filterDate(d.advance(-3, "day"), d.advance(4, "day"))
                   .merge(ee.ImageCollection([blank])).median())
        stack = radar.addBands(optical).addBands(optical.mask().rename("clear"))
        stats = stack.reduceRegions(fields, ee.Reducer.mean(), scale=10).getInfo()
        for feat in stats["features"]:
            p = feat["properties"]
            if p.get("VV") is None or p.get("VH") is None:
                continue
            ok = p.get("clear", 0) >= 0.8 and p.get("ndvi") is not None
            rows.append(dict(
                field_id=p["field_id"], village=p["village"], sow_date=p["sow_date"],
                date=day,
                vv_db=10 * np.log10(p["VV"]),  # average first, then convert to dB
                vh_db=10 * np.log10(p["VH"]),
                ndvi=p["ndvi"] if ok else np.nan))
        print(f"  {day}: done", file=sys.stderr)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Wrote {len(rows)} rows to {out}")


# ---------------------------------------------------------------- models
def make_forest():
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=3,
                                 random_state=0, n_jobs=-1)


def forest_fit_predict(train, test):
    return make_forest().fit(train[FEATURES], train["ndvi"]).predict(test[FEATURES])


def linear_fit_predict(train, test):
    return LinearRegression().fit(train[FEATURES], train["ndvi"]).predict(test[FEATURES])


def sequences(df):
    """For each row: this pass and the previous ones of the same field."""
    out = np.zeros((len(df), len(FEATURES), SEQ_LEN), dtype="float32")
    values = df[FEATURES].to_numpy("float32")
    for idx in df.groupby(["field_id", "sow_date"]).indices.values():
        for pos, row in enumerate(idx):
            hist = idx[max(0, pos - SEQ_LEN + 1):pos + 1]
            hist = np.r_[np.repeat(hist[0], SEQ_LEN - len(hist)), hist]
            out[row] = values[hist].T
    return out


def make_cnn_fit_predict(table):
    """Small temporal (1D) CNN. It must beat the forest to earn a place."""
    import torch
    from torch import nn

    seq = sequences(table)

    def fit_predict(train, test):
        torch.manual_seed(0)
        x, xt = seq[train.index], seq[test.index]
        mean = x.mean(axis=(0, 2), keepdims=True)
        std = x.std(axis=(0, 2), keepdims=True) + 1e-6
        x = torch.tensor((x - mean) / std)
        xt = torch.tensor((xt - mean) / std)
        y = torch.tensor(train["ndvi"].to_numpy("float32"))
        net = nn.Sequential(
            nn.Conv1d(len(FEATURES), 16, 3, padding=1), nn.ReLU(),
            nn.Conv1d(16, 16, 3, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(16 * SEQ_LEN, 32), nn.ReLU(), nn.Linear(32, 1))
        opt = torch.optim.Adam(net.parameters(), lr=0.005, weight_decay=1e-4)
        for _ in range(60):
            for batch in torch.randperm(len(x)).split(64):
                opt.zero_grad()
                nn.functional.mse_loss(net(x[batch]).squeeze(1), y[batch]).backward()
                opt.step()
        with torch.no_grad():
            return net(xt).squeeze(1).numpy()

    return fit_predict


def evaluate(labelled, fit_predict):
    """Cross-validation that hides whole villages, not random rows."""
    key = "village" if labelled["village"].nunique() >= 5 else "field_id"
    pred = np.empty(len(labelled))
    splitter = GroupKFold(n_splits=5)
    for tr, te in splitter.split(labelled, groups=labelled[key]):
        pred[te] = fit_predict(labelled.iloc[tr], labelled.iloc[te])
    err = pred - labelled["ndvi"].to_numpy()
    r2 = 1 - np.sum(err ** 2) / np.sum((labelled["ndvi"] - labelled["ndvi"].mean()) ** 2)
    return dict(mae=np.abs(err).mean(), rmse=np.sqrt(np.mean(err ** 2)), r2=r2, held_out=key)


# ---------------------------------------------------------------- decision
def rank_fields(table, date, threshold):
    """Flag fields that are behind the median of fields sown in the same week."""
    past = table[table["date"] <= date]
    passes = sorted(past["date"].unique())[-2:]
    recent = past[past["date"].isin(passes)].copy()
    peers = recent.groupby(["date", "sow_week"])["estimate"]
    recent["gap"] = peers.transform("median") - recent["estimate"]
    recent.loc[peers.transform("count") < MIN_PEERS, "gap"] = np.nan

    now = recent[recent["date"] == passes[-1]].set_index("field_id")
    before = recent[recent["date"] == passes[0]].set_index("field_id")["gap"]
    now["repeat"] = (len(passes) == 2) & (before.reindex(now.index) >= threshold)
    flagged = now[now["gap"] >= threshold].copy()
    flagged["confidence"] = np.where(
        flagged["repeat"], "high",
        np.where(flagged["gap"] >= threshold + 0.06, "medium", "low"))
    flagged["score"] = flagged["gap"] * np.where(flagged["repeat"], 1.5, 1.0)
    return flagged.sort_values("score", ascending=False), passes[-1]


def note(row, lang):
    """Fixed wording. An LLM may rephrase this later but never changes the facts."""
    if lang == "hi":
        seen = ("लगातार दो रडार पास में पीछे है।" if row["repeat"]
                else "यह अंतर पहली बार दिखा है।")
        return (f"इसका स्कोर साथ बोए गए खेतों से {row['gap']:.2f} कम है। {seen} "
                "कारण पता नहीं है, खेत पर जाकर देखें।")
    seen = "Behind on two passes in a row." if row["repeat"] else "First pass showing this gap."
    return (f"Scoring {row['gap']:.2f} below fields sown the same week. {seen} "
            "Cause unknown, so check the field.")


def run(df, date, lang, threshold, use_cnn, out):
    table = prepare(df)
    date = pd.Timestamp(date)
    # Train only on what was known before the replayed date.
    labelled = table[(table["date"] < date) & table["ndvi"].notna()].reset_index(drop=True)
    if len(labelled) < 50 or labelled["field_id"].nunique() < 5:
        sys.exit("Need at least 50 clear-day rows from 5 or more fields before this date.")

    models = {"linear": linear_fit_predict, "random forest": forest_fit_predict}
    if use_cnn:
        everything = pd.concat([table, labelled]).drop_duplicates(
            ["field_id", "date"]).sort_values(["field_id", "date"]).reset_index(drop=True)
        cnn = make_cnn_fit_predict(everything)
        lookup = pd.Series(everything.index, index=pd.MultiIndex.from_frame(
            everything[["field_id", "date"]]))

        def cnn_on_labelled(train, test):
            def align(part):
                keys = pd.MultiIndex.from_frame(part[["field_id", "date"]])
                return part.set_axis(lookup.loc[keys].to_numpy())
            return cnn(align(train), align(test))

        models["1D CNN"] = cnn_on_labelled

    print(f"Clear-day rows used: {len(labelled)}")
    scores = {name: evaluate(labelled, fn) for name, fn in models.items()}
    for name, s in scores.items():
        print(f"  {name:14s} MAE {s['mae']:.3f}  RMSE {s['rmse']:.3f}  "
              f"R2 {s['r2']:.2f}  (held out by {s['held_out']})")

    if threshold is None:
        threshold = max(FLOOR_THRESHOLD, 2 * scores["random forest"]["mae"])
    table["estimate"] = make_forest().fit(
        labelled[FEATURES], labelled["ndvi"]).predict(table[FEATURES])

    ranked, used = rank_fields(table, date, threshold)
    print(f"\nRadar pass {pd.Timestamp(used):%d %b %Y}, flag if gap >= {threshold:.2f}")
    if ranked.empty:
        print("No field crosses the flag line.")
        return
    ranked["note"] = ranked.apply(note, axis=1, lang=lang)
    for n, (field, row) in enumerate(ranked.head(15).iterrows(), 1):
        print(f"{n:2d}. {field} [{row['confidence']}] {row['note']}")
    ranked[["village", "gap", "confidence", "note"]].to_csv(out, encoding="utf-8-sig")
    print(f"\nSaved {len(ranked)} flagged fields to {out}")


def main():
    ap = argparse.ArgumentParser(description="BadalPaar field visit ranking")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("demo", "run"):
        p = sub.add_parser(name)
        p.add_argument("--date", default="2025-09-04")
        p.add_argument("--lang", choices=["en", "hi"], default="en")
        p.add_argument("--threshold", type=float, help="default: 2 x model MAE, at least 0.08")
        p.add_argument("--cnn", action="store_true")
        p.add_argument("--out", default="visit_list.csv")
        if name == "run":
            p.add_argument("--data", required=True)
    e = sub.add_parser("export")
    e.add_argument("--fields", required=True)
    e.add_argument("--start", required=True)
    e.add_argument("--end", required=True)
    e.add_argument("--project", required=True)
    e.add_argument("--orbit", choices=["ASCENDING", "DESCENDING"], default="DESCENDING")
    e.add_argument("--out", default="data.csv")
    a = ap.parse_args()

    if a.cmd == "export":
        export_earth_engine(a.fields, a.start, a.end, a.project, a.out, a.orbit)
        return
    if a.cmd == "demo":
        print("SIMULATED DATA: these numbers say nothing about real fields.\n")
        df = simulate()
    else:
        df = pd.read_csv(a.data)
    run(df, a.date, a.lang, a.threshold, a.cnn, a.out)


if __name__ == "__main__":
    main()
