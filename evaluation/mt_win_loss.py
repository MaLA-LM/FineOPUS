"""Paired language win/loss summaries for FineOPUS training-data variants."""

from __future__ import annotations

import pandas as pd

from plot_mt_common import METRIC_COLUMNS


METRICS = list(METRIC_COLUMNS)
METRIC_LABELS = {"bleu": "spBLEU", "chrf": "chrF++", "comet": "COMET"}
TIE_TOLERANCE = 1e-12
SCOPE_COLUMNS = ["dataset", "direction"]
PAIR_COLUMNS = ["variant", "baseline", "dataset", "direction"]
RULES = [*METRIC_LABELS.values(), "Majority (2/3)", "All 3 metrics"]


def outcome(delta: pd.Series) -> pd.Series:
    result = pd.Series("Tie", index=delta.index)
    result.loc[delta > TIE_TOLERANCE] = "Win"
    result.loc[delta < -TIE_TOLERANCE] = "Loss"
    return result


def paired_language_scores(final_direction: pd.DataFrame) -> pd.DataFrame:
    """Use shared dataset/direction cells, preserving the existing macro order."""
    identity = ["variant", "language", "dataset", "direction"]
    if final_direction.duplicated(identity).any():
        raise ValueError("Win/loss requires one final score per variant/language/dataset/direction")
    if final_direction[METRICS].isna().any().any():
        raise ValueError("Win/loss requires nonmissing final metric scores")
    variants = sorted(final_direction["variant"].unique())
    candidates = [v for v in variants if v.startswith("FineOPUS")]
    baselines = [v for v in variants if not v.startswith("FineOPUS")]
    if not candidates or not baselines:
        raise ValueError("Win/loss requires FineOPUS variants and at least one external baseline")
    rows = []
    for variant in candidates:
        left = final_direction.loc[final_direction["variant"].eq(variant)]
        for baseline in baselines:
            right = final_direction.loc[final_direction["variant"].eq(baseline)]
            keys = ["language", "dataset", "direction"]
            common = left[keys + METRICS].merge(
                right[keys + METRICS], on=keys, suffixes=("_fineopus", "_baseline"),
                validate="one_to_one",
            )
            scores = [f"{m}_{side}" for side in ("fineopus", "baseline") for m in METRICS]
            # Every scope is explicit; a direction pair is never counted as two languages.
            for dataset in ["All datasets", *sorted(common["dataset"].unique())]:
                for direction in ["Both directions", *sorted(common["direction"].unique())]:
                    selected = common
                    if dataset != "All datasets":
                        selected = selected.loc[selected["dataset"].eq(dataset)]
                    if direction != "Both directions":
                        selected = selected.loc[selected["direction"].eq(direction)]
                    if selected.empty:
                        continue
                    # Equal weight for directions within a dataset, then for datasets.
                    by_dataset = selected.groupby(["language", "dataset"], sort=True)[scores].mean()
                    language = by_dataset.groupby("language", sort=True)[scores].mean().reset_index()
                    coverage = selected.groupby("language").agg(
                        num_shared_cells=("dataset", "size"),
                        num_shared_datasets=("dataset", "nunique"),
                        num_shared_directions=("direction", "nunique"),
                    ).reset_index()
                    language = language.merge(coverage, on="language", validate="one_to_one")
                    language["variant"] = variant
                    language["baseline"] = baseline
                    language["dataset"] = dataset
                    language["direction"] = direction
                    for metric in METRICS:
                        language[f"{metric}_delta"] = language[f"{metric}_fineopus"] - language[f"{metric}_baseline"]
                        language[f"{metric}_result"] = outcome(language[f"{metric}_delta"])
                    results = language[[f"{m}_result" for m in METRICS]]
                    wins, losses = results.eq("Win").sum(axis=1), results.eq("Loss").sum(axis=1)
                    language["majority_result"] = "Tie/mixed"
                    language.loc[wins >= 2, "majority_result"] = "Win"
                    language.loc[losses >= 2, "majority_result"] = "Loss"
                    language["all3_result"] = "Tie/mixed"
                    language.loc[wins == 3, "all3_result"] = "Win"
                    language.loc[losses == 3, "all3_result"] = "Loss"
                    rows.append(language)
    if not rows:
        raise ValueError("No shared language/dataset/direction cells for FineOPUS vs baselines")
    result = pd.concat(rows, ignore_index=True)
    return result[PAIR_COLUMNS + ["language"] + [c for c in result if c not in PAIR_COLUMNS + ["language"]]]


def long_outcomes(details: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for metric, label in METRIC_LABELS.items():
        frame = details[PAIR_COLUMNS + ["language", f"{metric}_result", f"{metric}_delta"]].rename(
            columns={f"{metric}_result": "result", f"{metric}_delta": "delta"}
        )
        frame["rule"] = label
        frames.append(frame)
    for column, label in [("majority_result", "Majority (2/3)"), ("all3_result", "All 3 metrics")]:
        frame = details[PAIR_COLUMNS + ["language", column]].rename(columns={column: "result"}).copy()
        frame["delta"] = float("nan")  # Metrics have different scales; never average raw metric deltas.
        frame["rule"] = label
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def summarize(outcomes: pd.DataFrame) -> pd.DataFrame:
    data = outcomes.assign(
        wins=outcomes["result"].eq("Win").astype(int),
        losses=outcomes["result"].eq("Loss").astype(int),
        ties_or_mixed=(~outcomes["result"].isin(["Win", "Loss"])).astype(int),
    )
    summary = data.groupby(PAIR_COLUMNS + ["rule"], sort=True).agg(
        num_languages=("language", "nunique"), wins=("wins", "sum"),
        ties_or_mixed=("ties_or_mixed", "sum"), losses=("losses", "sum"),
        mean_delta=("delta", "mean"), median_delta=("delta", "median"),
    ).reset_index()
    summary["win_rate"] = summary["wins"] / summary["num_languages"]
    summary["net_wins"] = summary["wins"] - summary["losses"]
    lists = data.groupby(PAIR_COLUMNS + ["rule", "result"])["language"].agg(lambda s: ", ".join(sorted(s)))
    for result, column in [("Win", "winning_languages"), ("Loss", "losing_languages")]:
        if result in lists.index.get_level_values("result"):
            summary = summary.merge(lists.xs(result, level="result").rename(column).reset_index(),
                                    on=PAIR_COLUMNS + ["rule"], how="left", validate="one_to_one")
        else:
            summary[column] = ""
        summary[column] = summary[column].fillna("")
    return summary.sort_values(["variant", "baseline", "dataset", "direction", "rule"], kind="stable").reset_index(drop=True)


def wins_against_all(outcomes: pd.DataFrame, baselines: list[str]) -> pd.DataFrame:
    """Count a language only when every external baseline has matched evidence."""
    rows = []
    for key, group in outcomes.groupby(["variant", *SCOPE_COLUMNS, "rule"], sort=True):
        pivot = group.pivot(index="language", columns="baseline", values="result").reindex(columns=baselines).dropna()
        winning = pivot.eq("Win").all(axis=1)
        any_win = pivot.eq("Win").any(axis=1)
        rows.append(dict(zip(["variant", *SCOPE_COLUMNS, "rule"], key),
                         baselines=", ".join(baselines), num_baselines=len(baselines),
                         num_languages=len(pivot), wins_vs_all=int(winning.sum()),
                         wins_vs_any=int(any_win.sum()),
                         win_rate_vs_all=float(winning.mean()) if len(pivot) else float("nan"),
                         winning_languages=", ".join(sorted(pivot.index[winning]))))
    return pd.DataFrame(rows)


def win_loss_tables(final_direction: pd.DataFrame) -> dict[str, pd.DataFrame]:
    details = paired_language_scores(final_direction)
    outcomes = long_outcomes(details)
    summary = summarize(outcomes)
    overall = summary["dataset"].eq("All datasets")
    both = summary["direction"].eq("Both directions")
    # Show all variants, baselines and rules for the overall and direction views.
    # Favorable rows sort first, but no comparison is hidden from the overview.
    highlights = summary.loc[overall].sort_values(
        ["win_rate", "wins", "variant", "baseline", "direction", "rule"],
        ascending=[False, False, True, True, True, True], kind="stable",
    ).reset_index(drop=True)
    highlights["statement"] = [
        f"{r.variant} beats {r.baseline} on {r.wins}/{r.num_languages} languages "
        f"({r.win_rate:.1%}); {r.direction}; {r.rule}."
        for r in highlights.itertuples()
    ]
    leading = ["variant", "baseline", "direction", "rule", "wins", "ties_or_mixed",
               "losses", "num_languages", "win_rate", "statement"]
    highlights = highlights[leading + [c for c in highlights if c not in leading]]
    return {
        "WinHighlights": highlights,
        "WinLossOverall": summary.loc[overall & both].reset_index(drop=True),
        "WinLossByDirection": summary.loc[overall & ~both].reset_index(drop=True),
        "WinLossByDataset": summary.loc[~overall & both].reset_index(drop=True),
        "WinLossByDatasetDir": summary.loc[~overall & ~both].reset_index(drop=True),
        "WinsAgainstAll": wins_against_all(outcomes, sorted(details["baseline"].unique())),
        "WinLossDetails": details,
    }
