"""Rebuild the numerical rows in the paper from verified analysis summaries."""
import json
import math


def bounds(pair, multiplier=1000, digits=3):
    unit = 10 ** digits
    lo = math.floor(pair[0] * multiplier * unit) / unit
    hi = math.ceil(pair[1] * multiplier * unit) / unit
    return [lo, hi]


def reconstruct(root, out):
    def load(key):
        return json.loads((out / "analysis" / (key + ".json")).read_text(encoding="utf-8"))

    rows = {str(i): [] for i in range(1, 11) if i != 8}
    meta = load("ranking/meta")
    series = {r["b"]: r for r in load("ranking/summary")["norman"]}
    # Seconds refer to the historical benchmark, not the current machine.
    for b, method in [(0, "refined"), (32, "normal"), (32, "refined"), (64, "normal"),
                      (1024, "normal"), (1024, "bernstein"), (1024, "residual_normal"), (1024, "refined")]:
        record = series[b]
        full, first = record[method]
        seconds = meta["common"]
        if b:
            draws, direct, refined = record["costs"]
            seconds += draws
            seconds += direct if method in ("bernstein", "normal") else meta["moment"] + refined
        else:
            seconds += meta["moment"]
        rows["1"].append([b, full[0], first[0], full[1], round(seconds, 3)])

    def leaders(row):
        return "/".join(c for i, c in enumerate("GSF") if row["leaders"][str(i)])

    grid = load("calibration/grid")
    val = grid["validation"]
    for i, (raw, scaled, slopes) in enumerate(zip(grid["raw"]["rows"], val["rows"], val["scales"], strict=True), 1):
        assert raw["fold"] == scaled["fold"] == i
        rows["2"].append([i, *[round(x, 4) for x in slopes], leaders(raw), leaders(scaled),
                          math.floor(scaled["min_winner"] * 10000) / 10000])

    changes = {(r["group"], r["bank"], x["m"], r["draw"]): x["changes"]
               for r in load("split_anchor/summary")["summary"] if r["fold"] == 1 for x in r["results"]}
    for group in ("uniform", "lane"):
        for bank in ("raw", "calibrated"):
            rows["3"].append([changes[group, bank, size, draw] for size in (454, 909)
                              for draw in ("paired", "independent")])
    for r in sorted(load("calibration/adamson_grid_v3")["rows"], key=lambda x: (x["fold"], x["m"])):
        if r["m"] in (1516, 12131):
            rows["4"].append([r["m"], *bounds(r["raw"], 1, 4), *bounds(r["calibrated"], 1, 4)])

    for r in sorted(load("transfer/joint_report")["rows"], key=lambda r: r["m"]):
        if r["tag"] == "jurkat_0":
            a, z = r["lower"], r["four"]
            rows["5"].append([r["m"], *bounds([a[0][2], -a[2][0]]), {0: "MLP", 2: "Ridge"}[z["winner"]],
                              z["paired"]["n"], z["independent"]["n"]])
    for r in load("transfer/fresh_results"):
        rows["6"].append([r["m"], *bounds(r["reference_loss_difference"]), *bounds(r["split_loss_difference"])])

    mix = load("ranking/mixtures")
    tests = mix["norman_split_1"]["0.0"]
    for j, b in enumerate(mix["looks"]):
        if not b:
            continue
        r = series[b]
        other_splits = r["refined"][0][0] - r["refined"][1][0]
        assert other_splits == 4 * 456
        counts = [other_splits + tests[k]["terminal"][j] for k in ("maximum", "average", "arcsine")]
        assert counts[0] == r["refined"][0][0]
        rows["7"].append([b, r["normal"][0][0], r["residual_normal"][0][0], *counts,
                          sum(hi - lo + 1 for lo, hi in r["equivalent"])])

    panels = {(r["width"], r["fold"]): r for r in load("ranking/gridreport") if not r["calibrated"]}
    for width in sorted({k[0] for k in panels}):
        titles = []
        for j in range(1, 6):
            p = panels[width, j]
            runs = p["updated"]["runs"]
            titles.append("/".join("GSF"[m] if m >= 0 else f"{lo}--{hi}" for lo, hi, m in runs)
                          + ("*" if p["conditional"] else ""))
        first = panels[width, 1]
        rows["9"].append([width, *titles, first["updated"]["unresolved"], *bounds(first["gap909"])])

    def ranges(item):
        return ",".join(f"{name}{a}--{b}" for j, name in enumerate("GSF")
                        for a, b in item["leader"][str(j)])

    overlap = load("ranking/overlap")
    for group in ("full", "pair", "unique"):
        for left, right in zip(overlap["original"], overlap["calibrated"], strict=True):
            assert left["split"] == right["split"]
            if group == "pair" and left["split"] not in (1, 3):
                continue
            rows["10"].append([left["split"], left[group]["retained"], ranges(left[group]), ranges(right[group])])
    return rows


def compare(root, out):
    data = reconstruct(root, out)
    expected = json.loads((root / "paper_reference.json").read_text(encoding="utf-8"))
    if data.keys() != expected.keys():
        raise ValueError("Missing or unexpected paper table")
    counts = {}
    for key, rows in data.items():
        recorded = expected[key]
        if len(rows) != len(recorded):
            raise ValueError(f"Table {key} has a different row count")
        for number, (row, ref) in enumerate(zip(rows, recorded, strict=True), 1):
            if row != ref:
                raise ValueError(f"Table {key}, row {number}: found {row}, expected {ref}")
        counts[key] = {"rows": len(rows), "fields": sum(len(r) for r in rows)}
    report = {"basis": "See PAPER_MAP.md for coverage and units", "matched": counts, "computed": data}
    (out / "paper_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"PASS: {len(counts)} tables with {sum(r['fields'] for r in counts.values())} matched fields.")
