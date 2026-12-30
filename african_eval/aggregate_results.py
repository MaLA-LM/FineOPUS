#!/usr/bin/env python3
"""Collect mt_eval summary.tsv files into per-language tables.

Usage: aggregate_results.py <results_root>/<run_tag>
Writes results_<metric>.tsv (rows: direction, columns: system) for chrF++, BLEU,
COMET and, when score_extra.py has been run, AfriCOMET and SSA-COMET. The two translation
directions are averaged separately (MEAN eng->X, MEAN X->eng).
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

root = Path(sys.argv[1])
metrics = ("chrf", "bleu", "comet", "africomet", "ssacomet")
table = {m: defaultdict(dict) for m in metrics}
models = []
for summary in sorted(root.glob("*/summary.tsv")):
    model = summary.parent.name
    models.append(model)
    with summary.open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row.get("status") != "complete":
                continue
            key = f"{row['source']}->{row['target']}"
            for m in ("chrf", "bleu", "comet"):
                if row.get(m) not in (None, ""):
                    table[m][key][model] = float(row[m])
            for m in ("africomet", "ssacomet"):
                extra = (summary.parent / row["dataset"] / f"{row['source']}__to__{row['target']}"
                         / f"{m}.json")
                if extra.is_file():
                    table[m][key][model] = json.loads(extra.read_text(encoding="utf-8"))["system_score"]


def mean_row(label, keys, data, digits):
    cells = []
    for mod in models:
        vals = [data[k][mod] for k in keys if mod in data[k]]
        cells.append(f"{sum(vals) / len(vals):.{digits}f} (n={len(vals)})" if vals else "")
    return [label, *cells]


for m in metrics:
    data = table[m]
    if not data:
        continue
    digits = 4 if "comet" in m else 2
    to_x = sorted(k for k in data if k.startswith("eng_Latn->"))
    to_eng = sorted(k for k in data if not k.startswith("eng_Latn->"))
    out = root / f"results_{m}.tsv"
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["direction", *models])
        for keys, label in ((to_x, "MEAN eng->X"), (to_eng, "MEAN X->eng")):
            for key in keys:
                w.writerow([key, *[f"{data[key][mod]:.{digits}f}" if mod in data[key] else "" for mod in models]])
            w.writerow(mean_row(label, keys, data, digits))
    print("wrote", out)
