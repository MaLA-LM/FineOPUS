#!/usr/bin/env python3
"""Extra scoring on the predictions saved by mt_eval.py (no new generation).

    score_extra.py comet <results_root>/<run_tag> [--name africomet|ssacomet]
        Scores every <system>/<dataset>/<direction>/predictions.jsonl with an
        African-language COMET metric (AfriCOMET or SSA-COMET) and writes
        <name>.json (system score + sentence scores) next to it.

    score_extra.py bootstrap <results_root>/<run_tag> --baseline fineopus_stage6
        Paired bootstrap resampling of every other system against the baseline,
        per direction, for chrF++ and BLEU (sacrebleu) and for AfriCOMET / SSA-COMET
        when their json files exist. Writes significance.tsv and significance_summary.tsv.
"""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

COMET_MODELS = {
    "africomet": ("AfriCOMET", "masakhane/africomet-stl-1.1"),
    "ssacomet": ("SSA-COMET", "McGill-NLP/ssa-comet-mtl"),
}


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_comet(root: Path, name: str, model_name: str, batch_size: int, overwrite: bool) -> None:
    from comet import download_model, load_from_checkpoint

    model = load_from_checkpoint(download_model(model_name))
    for pred in sorted(root.glob("*/*/*/predictions.jsonl")):
        out = pred.with_name(f"{name}.json")
        if out.is_file() and not overwrite:
            continue
        rows = load(pred)
        samples = [{"src": r["source"], "mt": r["prediction"], "ref": r["reference"]} for r in rows]
        result = model.predict(samples, batch_size=batch_size, gpus=1)
        out.write_text(json.dumps({
            "model": model_name,
            "num_examples": len(rows),
            "system_score": float(result.system_score),
            "ids": [r["id"] for r in rows],
            "scores": [float(x) for x in result.scores],
        }), encoding="utf-8")
        print(f"{pred.parent.relative_to(root)}: {name}={float(result.system_score):.4f}", flush=True)


def paired_bootstrap_means(base: list[float], other: list[float], n: int, seed: int) -> float:
    """p-value for mean(other) != mean(base), same estimator as sacrebleu's paired bootstrap."""
    rng = random.Random(seed)
    size = len(base)
    observed = abs(sum(other) / size - sum(base) / size)
    deltas = []
    for _ in range(n):
        idx = [rng.randrange(size) for _ in range(size)]
        deltas.append(sum(other[i] - base[i] for i in idx) / size)
    centre = sum(deltas) / n
    return (sum(abs(d - centre) >= observed for d in deltas) + 1) / (n + 1)


def run_bootstrap(root: Path, baseline: str, n: int, seed: int, alpha: float) -> None:
    from sacrebleu.metrics import BLEU, CHRF
    from sacrebleu.significance import PairedTest

    systems = sorted(p.name for p in root.iterdir() if (p / "summary.tsv").is_file())
    if baseline not in systems:
        raise SystemExit(f"baseline {baseline!r} not found in {systems}")
    others = [s for s in systems if s != baseline]
    directions = sorted(
        d.relative_to(root / baseline) for d in (root / baseline).glob("*/*")
        if (d / "predictions.jsonl").is_file()
    )
    out_rows = []
    for d in directions:
        base_rows = load(root / baseline / d / "predictions.jsonl")
        ids = [r["id"] for r in base_rows]
        refs = [r["reference"] for r in base_rows]
        named = [(baseline, [r["prediction"] for r in base_rows])]
        for s in others:
            path = root / s / d / "predictions.jsonl"
            if not path.is_file():
                continue
            rows = load(path)
            if [r["id"] for r in rows] != ids:
                raise SystemExit(f"{s}/{d}: test rows differ from the baseline")
            named.append((s, [r["prediction"] for r in rows]))
        metrics = {
            "chrF++": CHRF(word_order=2, references=[refs]),
            "BLEU": BLEU(tokenize="flores200", references=[refs]),
        }
        random.seed(seed)  # sacrebleu resampling
        try:
            import numpy as np
            np.random.seed(seed)
        except ImportError:
            pass
        _, scores = PairedTest(named, metrics, references=None, test_type="bs", n_samples=n)()
        names = [name for name, _ in named]
        for metric, prefix in (("chrF++", "chrF"), ("BLEU", "BLEU")):
            # sacrebleu keys the results by its own metric name (e.g. "chrF2++")
            results = next(v for k, v in scores.items() if k.startswith(prefix))
            for name, res in zip(names[1:], results[1:]):
                out_rows.append([str(d).replace("\\", "/"), metric, name, f"{res.score:.4f}",
                                 f"{results[0].score:.4f}", f"{res.score - results[0].score:.4f}",
                                 f"{res.p_value:.4f}"])
        # learned metrics: sentence-level scores, paired bootstrap of the mean
        for key, (label, _) in COMET_MODELS.items():
            base_af = root / baseline / d / f"{key}.json"
            if not base_af.is_file():
                continue
            b = json.loads(base_af.read_text(encoding="utf-8"))
            for s in names[1:]:
                path = root / s / d / f"{key}.json"
                if not path.is_file():
                    continue
                o = json.loads(path.read_text(encoding="utf-8"))
                if o["ids"] != b["ids"]:
                    raise SystemExit(f"{s}/{d}: {label} rows differ from the baseline")
                p = paired_bootstrap_means(b["scores"], o["scores"], n, seed)
                out_rows.append([str(d).replace("\\", "/"), label, s, f"{o['system_score']:.4f}",
                                 f"{b['system_score']:.4f}", f"{o['system_score'] - b['system_score']:.4f}",
                                 f"{p:.4f}"])
        print("done", d, flush=True)

    header = ["direction", "metric", "system", "score", f"{baseline}_score", "delta_vs_baseline", "p_value"]
    with (root / "significance.tsv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(header)
        w.writerows(out_rows)

    # counts: in how many directions is the baseline significantly better / worse / tied
    tally = defaultdict(lambda: [0, 0, 0])
    for direction, metric, system, _, _, delta, p in out_rows:
        group = "eng->X" if "/eng_Latn__to__" in "/" + direction else "X->eng"
        slot = 2 if float(p) >= alpha else (0 if float(delta) < 0 else 1)
        tally[(metric, group, system)][slot] += 1
    with (root / "significance_summary.tsv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["metric", "group", "system", f"{baseline}_better", f"{baseline}_worse",
                    f"no_sig_diff(p>={alpha})"])
        for key in sorted(tally):
            w.writerow([*key, *tally[key]])
    print("wrote", root / "significance.tsv", "and significance_summary.tsv")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("comet")
    a.add_argument("root", type=Path)
    a.add_argument("--name", choices=sorted(COMET_MODELS), default="africomet")
    a.add_argument("--model", help="override the checkpoint for --name")
    a.add_argument("--batch-size", type=int, default=16)
    a.add_argument("--overwrite", action="store_true")
    b = sub.add_parser("bootstrap")
    b.add_argument("root", type=Path)
    b.add_argument("--baseline", default="fineopus_stage6")
    b.add_argument("--n", type=int, default=1000)
    b.add_argument("--seed", type=int, default=1234)
    b.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args()
    if args.cmd == "comet":
        run_comet(args.root, args.name, args.model or COMET_MODELS[args.name][1], args.batch_size, args.overwrite)
    else:
        run_bootstrap(args.root, args.baseline, args.n, args.seed, args.alpha)


if __name__ == "__main__":
    main()
