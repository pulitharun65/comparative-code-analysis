"""Statistical comparison of the three sources across every numeric metric.

Design choices:

* Non-parametric throughout (small, non-normal samples): Kruskal-Wallis as the
  omnibus test, pairwise Mann-Whitney U with Bonferroni correction, and Cliff's
  delta for effect size. Shapiro-Wilk is reported per group as a normality
  *diagnostic*, not as a gate.
* The static-metric tests treat **one observation per (task, source)**: a source
  sampled k times (the LLM arm) is first collapsed to its per-task median
  (``utils.collapse_samples``) so every source is compared on equal footing
  (e.g. 30 vs 30 vs 30) without the k-fold weighting / non-independence that
  pooling all samples would introduce. The full per-sample frame is kept only for
  the functional ``pass@k`` estimator and the per-sample pass-rate, which are the
  measures that legitimately consume every sample.
* Every test is wrapped so degenerate input (identical values, n < 3) yields a
  sensible, JSON-serialisable record instead of crashing the pipeline.
* Functional correctness is binary, so it gets pass-rate summaries and a
  chi-square test of independence rather than the numeric machinery.
"""
from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import stats
from tabulate import tabulate

import config
from src import utils
from src.correctness import pass_at_k


# --------------------------------------------------------------------------- #
# Functional pass@k (Chen et al. 2021)
# --------------------------------------------------------------------------- #
def pass_at_k_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Per-source pass@k averaged over tasks, for every k in ``config.PASS_AT_K``.

    For each (source, task) with n samples of which c pass, the unbiased
    estimator ``pass@k = 1 - C(n-c, k)/C(n, k)`` is computed (skipping k > n) and
    averaged across tasks. Single-sample sources report pass@1 only (pass@5 is
    N/A because k > n). This is what makes the estimator *real* for the LLM arm,
    where n = ``config.SAMPLES_PER_SOURCE['llm']`` > 1.
    """
    out: dict[str, Any] = {}
    for source in config.SOURCES:
        sub = df[df["source"] == source]
        n_samples = config.SAMPLES_PER_SOURCE.get(source, 1)
        record: dict[str, Any] = {"n_samples": n_samples,
                                  "tasks": int(sub["task_id"].nunique())}
        for k in config.PASS_AT_K:
            estimates = []
            for _, vals in sub.groupby("task_id")["functional_pass"]:
                n = len(vals)
                c = int(vals.astype(bool).sum())
                if k <= n:
                    estimates.append(pass_at_k(n, c, k))
            record[f"k{k}"] = (round(sum(estimates) / len(estimates), 4)
                               if estimates else None)
        out[source] = record
    return out


# --------------------------------------------------------------------------- #
# Effect size
# --------------------------------------------------------------------------- #
def cliffs_delta(x: list[float], y: list[float]) -> tuple[float, str]:
    """Return (delta, magnitude) for Cliff's delta of *x* vs *y*.

    delta = (#(x>y) - #(x<y)) / (nx * ny), in [-1, 1]. Positive means *x* tends
    to exceed *y*. Magnitude bands follow Romano et al. (2006).
    """
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return 0.0, "negligible"
    greater = sum(1 for a in x for b in y if a > b)
    lesser = sum(1 for a in x for b in y if a < b)
    delta = (greater - lesser) / (nx * ny)
    magnitude = "large"
    for threshold, name in config.CLIFF_THRESHOLDS:
        if abs(delta) < threshold:
            magnitude = name
            break
    return round(delta, 3), magnitude


def _safe(fn: Callable, *args) -> tuple[Any, Any] | tuple[None, None]:
    """Call a scipy test, returning (stat, p) or (None, None) on failure/NaN.

    Degenerate input (identical values, n too small) can make scipy either raise
    or return NaN; both collapse to (None, None) so downstream JSON stays valid.
    """
    try:
        result = fn(*args)
        stat, pvalue = float(result[0]), float(result[1])
        if math.isnan(stat) or math.isnan(pvalue):
            return None, None
        return stat, pvalue
    except Exception:  # noqa: BLE001 - degenerate input is expected sometimes
        return None, None


def _group_arrays(df: pd.DataFrame, metric: str) -> dict[str, list[float]]:
    """Return {source: [non-null metric values across tasks]} for *metric*."""
    arrays: dict[str, list[float]] = {}
    for source in config.SOURCES:
        series = df.loc[df["source"] == source, metric]
        values = [float(v) for v in series.tolist() if pd.notna(v)]
        arrays[source] = values
    return arrays


def _describe(values: list[float]) -> dict[str, Any]:
    """Summary stats + Shapiro-Wilk for one group."""
    record: dict[str, Any] = {
        "n": len(values),
        "median": round(float(np.median(values)), 3) if values else None,
        "mean": round(float(np.mean(values)), 3) if values else None,
        "std": round(float(np.std(values, ddof=1)), 3) if len(values) > 1 else 0.0,
        "min": round(float(np.min(values)), 3) if values else None,
        "max": round(float(np.max(values)), 3) if values else None,
        "shapiro_W": None,
        "shapiro_p": None,
        "normal": None,
    }
    if len(values) >= 3 and len(set(values)) > 1:
        w, p = _safe(stats.shapiro, values)
        if w is not None:
            record["shapiro_W"] = round(w, 3)
            record["shapiro_p"] = round(p, 3)
            record["normal"] = bool(p > config.ALPHA)
    return record


def _direction(delta: float, a: str, b: str) -> str:
    """Human arrow for a pairwise comparison from Cliff's delta sign."""
    if delta > 0:
        return f"{a} > {b}"
    if delta < 0:
        return f"{a} < {b}"
    return f"{a} ~ {b}"


def analyse_metric(df: pd.DataFrame, metric: str) -> dict[str, Any]:
    """Full statistical record for a single numeric metric."""
    label, orientation = config.NUMERIC_METRICS[metric]
    arrays = _group_arrays(df, metric)

    groups = {src: _describe(vals) for src, vals in arrays.items()}

    # Omnibus Kruskal-Wallis across the three groups.
    non_empty = [vals for vals in arrays.values() if vals]
    kruskal: dict[str, Any] = {"H": None, "p": None, "significant": None}
    if len(non_empty) == len(config.SOURCES) and all(len(v) >= 1 for v in non_empty):
        h, p = _safe(stats.kruskal, *non_empty)
        kruskal = {
            "H": round(h, 3) if h is not None else None,
            "p": round(p, 4) if p is not None else None,
            "significant": bool(p < config.ALPHA) if p is not None else None,
        }

    # Pairwise Mann-Whitney U + Bonferroni + Cliff's delta.
    pairwise: dict[str, Any] = {}
    for a, b in config.PAIRS:
        xa, xb = arrays[a], arrays[b]
        u, p_raw = (None, None)
        if xa and xb:
            u, p_raw = _safe(
                lambda p, q: stats.mannwhitneyu(p, q, alternative="two-sided"), xa, xb
            )
        p_adj = min(1.0, p_raw * config.BONFERRONI_FACTOR) if p_raw is not None else None
        delta, magnitude = cliffs_delta(xa, xb)
        pairwise[f"{a}_vs_{b}"] = {
            "U": round(u, 3) if u is not None else None,
            "p_raw": round(p_raw, 4) if p_raw is not None else None,
            "p_adj": round(p_adj, 4) if p_adj is not None else None,
            "significant": bool(p_adj < config.ALPHA) if p_adj is not None else None,
            "cliffs_delta": delta,
            "magnitude": magnitude,
            "direction": _direction(delta, a, b),
        }

    return {
        "label": label,
        "orientation": orientation,
        "groups": groups,
        "kruskal": kruskal,
        "pairwise": pairwise,
    }


def analyse_functional(df: pd.DataFrame) -> dict[str, Any]:
    """Pass-rate summaries (overall + by difficulty) and a chi-square test."""
    overall_rate: dict[str, float] = {}
    overall_counts: dict[str, dict[str, int]] = {}
    for source in config.SOURCES:
        sub = df[df["source"] == source]
        passes = int(sub["functional_pass"].sum())
        total = int(len(sub))
        overall_counts[source] = {"pass": passes, "total": total}
        overall_rate[source] = round(passes / total, 3) if total else None

    by_difficulty: dict[str, dict[str, Any]] = {}
    for difficulty in config.DIFFICULTIES:
        per_source: dict[str, Any] = {}
        for source in config.SOURCES:
            sub = df[(df["source"] == source) & (df["difficulty"] == difficulty)]
            total = int(len(sub))
            passes = int(sub["functional_pass"].sum())
            per_source[source] = {
                "pass": passes,
                "total": total,
                "rate": round(passes / total, 3) if total else None,
            }
        by_difficulty[difficulty] = per_source

    # Chi-square across sources: rows = source, columns = [pass, fail].
    table = []
    for source in config.SOURCES:
        passes = overall_counts[source]["pass"]
        fails = overall_counts[source]["total"] - passes
        table.append([passes, fails])
    chi2: dict[str, Any] = {"chi2": None, "p": None, "dof": None,
                            "significant": None, "low_expected_count": None, "note": ""}
    arr = np.array(table)
    # Only run when there is variation in both margins (else chi2 is undefined).
    if arr.sum() > 0 and arr.shape == (len(config.SOURCES), 2) and \
            arr.sum(axis=0).min() > 0 and arr.sum(axis=1).min() >= 0 and \
            len({tuple(r) for r in table}) > 1:
        try:
            stat, p, dof, expected = stats.chi2_contingency(arr)
            low = bool((expected < 5).any())
            chi2 = {
                "chi2": round(float(stat), 3),
                "p": round(float(p), 4),
                "dof": int(dof),
                "significant": bool(p < config.ALPHA),
                "low_expected_count": low,
                "note": "Some expected counts < 5; chi-square is approximate."
                        if low else "",
            }
        except Exception as exc:  # noqa: BLE001
            chi2["note"] = f"chi-square not computed: {exc!r}"
    else:
        chi2["note"] = "chi-square not computed (degenerate contingency table)."

    return {
        "pass_rate_overall": overall_rate,
        "pass_counts_overall": overall_counts,
        "pass_rate_by_difficulty": by_difficulty,
        "chi2": chi2,
    }


def run_statistics(df: pd.DataFrame) -> dict[str, Any]:
    """Compute the full statistics structure and write stats.json + stats.md."""
    log = utils.get_logger()
    metrics_present = [m for m in config.NUMERIC_METRICS if m in df.columns]
    # Static-metric tests run on one observation per (task, source): collapse each
    # source's samples to their per-task median so the k-sample LLM arm is not
    # over-weighted relative to the single-sample arms (see utils.collapse_samples).
    # The full, per-sample frame is kept for pass@k and the per-sample pass-rate.
    metric_df = utils.collapse_samples(df, metrics_present)
    metric_results = {m: analyse_metric(metric_df, m) for m in metrics_present}
    functional = analyse_functional(df)

    stats_blob = {
        "n_tasks": int(df["task_id"].nunique()),
        "n_rows": int(len(df)),
        "n_metric_obs_per_source": {
            s: int((metric_df["source"] == s).sum()) for s in config.SOURCES
        },
        "sources": list(config.SOURCES),
        "samples_per_source": dict(config.SAMPLES_PER_SOURCE),
        "alpha": config.ALPHA,
        "bonferroni_factor": config.BONFERRONI_FACTOR,
        "metrics": metric_results,
        "functional": functional,
        "pass_at_k": pass_at_k_summary(df),
    }

    utils.ensure_output_dirs()
    utils.write_json(config.STATS_JSON, stats_blob)
    _write_stats_md(stats_blob)
    log.info("Wrote %s and %s", config.STATS_JSON, config.STATS_MD)
    return stats_blob


def _fmt(value: Any) -> str:
    """Format a stat value for a Markdown table, using 'N/A' for missing."""
    if value is None:
        return "N/A"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _write_stats_md(blob: dict[str, Any]) -> None:
    """Render human-readable Markdown tables from the stats structure."""
    samples = blob.get("samples_per_source", {})
    sample_note = ", ".join(f"{s}={samples.get(s, 1)}" for s in config.SOURCES)
    obs = blob.get("n_metric_obs_per_source", {})
    obs_note = ", ".join(f"{s}={obs.get(s, '?')}" for s in config.SOURCES)
    lines: list[str] = [
        "# Tharun Project — Statistical Results",
        "",
        f"Tasks analysed: **{blob['n_tasks']}**  |  "
        f"Rows (task x source x sample): **{blob.get('n_rows', '?')}**  |  "
        f"alpha = {blob['alpha']}  |  "
        f"Bonferroni factor = {blob['bonferroni_factor']}",
        "",
        f"Samples per source per task: {sample_note}.",
        "",
        "**Static-metric tests use one observation per (task, source)** — each "
        "source's per-task median across its samples — so every source is weighted "
        f"equally (observations per source: {obs_note}). This removes the k-fold "
        "weighting and non-independence that pooling the LLM arm's samples would "
        "introduce. The functional pass-rate, chi-square and `pass@k` (sections 3-4) "
        "instead use every generated sample, so the LLM arm's denominator there is "
        "k x tasks.",
        "",
        "## 1. Per-metric medians and Kruskal-Wallis omnibus test",
        "",
    ]

    header = ["Metric", "median(beginner)", "median(llm)", "median(expert)",
              "KW H", "KW p", "sig"]
    rows = []
    for rec in blob["metrics"].values():
        g = rec["groups"]
        rows.append([
            rec["label"],
            _fmt(g["beginner"]["median"]),
            _fmt(g["llm"]["median"]),
            _fmt(g["expert"]["median"]),
            _fmt(rec["kruskal"]["H"]),
            _fmt(rec["kruskal"]["p"]),
            _fmt(rec["kruskal"]["significant"]),
        ])
    lines += [tabulate(rows, headers=header, tablefmt="github"), ""]

    lines += ["## 2. Pairwise Mann-Whitney U (Bonferroni-adjusted) + Cliff's delta", ""]
    header2 = ["Metric", "Pair", "U", "p (adj)", "sig", "Cliff d", "magnitude", "direction"]
    rows2 = []
    for rec in blob["metrics"].values():
        for pair, pr in rec["pairwise"].items():
            rows2.append([
                rec["label"], pair.replace("_vs_", " vs "),
                _fmt(pr["U"]), _fmt(pr["p_adj"]), _fmt(pr["significant"]),
                _fmt(pr["cliffs_delta"]), pr["magnitude"], pr["direction"],
            ])
    lines += [tabulate(rows2, headers=header2, tablefmt="github"), ""]

    func = blob["functional"]
    lines += [
        "## 3. Functional correctness",
        "",
        "_Pass rate and the chi-square below are computed per generated sample, so "
        "the LLM arm's total is k x tasks (one row per sample); the per-task `pass@k` "
        "estimator in section 4 is the multi-sample summary that aggregates those k "
        "samples back to one figure per task._",
        "",
        "### Overall pass rate",
        "",
    ]
    header3 = ["Source", "Passed", "Total", "Pass rate"]
    rows3 = [[s, func["pass_counts_overall"][s]["pass"],
              func["pass_counts_overall"][s]["total"], _fmt(func["pass_rate_overall"][s])]
             for s in config.SOURCES]
    lines += [tabulate(rows3, headers=header3, tablefmt="github"), ""]

    lines += ["### Pass rate by difficulty", ""]
    header4 = ["Difficulty"] + [f"{s} (pass/total)" for s in config.SOURCES]
    rows4 = []
    for difficulty in config.DIFFICULTIES:
        row = [difficulty]
        for source in config.SOURCES:
            cell = func["pass_rate_by_difficulty"][difficulty][source]
            row.append(f"{cell['pass']}/{cell['total']} ({_fmt(cell['rate'])})")
        rows4.append(row)
    lines += [tabulate(rows4, headers=header4, tablefmt="github"), ""]

    chi = func["chi2"]
    lines += [
        "### Chi-square test of independence (source x pass/fail)",
        "",
        f"- chi2 = {_fmt(chi['chi2'])}, dof = {_fmt(chi['dof'])}, "
        f"p = {_fmt(chi['p'])}, significant = {_fmt(chi['significant'])}",
    ]
    if chi["note"]:
        lines.append(f"- Note: {chi['note']}")
    lines.append("")

    # pass@k --------------------------------------------------------------- #
    pak = blob.get("pass_at_k", {})
    if pak:
        lines += ["## 4. Functional pass@k (Chen et al. 2021)", ""]
        header5 = ["Source", "Samples/task"] + [f"pass@{k}" for k in config.PASS_AT_K]
        rows5 = []
        for source in config.SOURCES:
            rec = pak.get(source, {})
            row = [source, rec.get("n_samples", 1)]
            for k in config.PASS_AT_K:
                row.append(_fmt(rec.get(f"k{k}")))
            rows5.append(row)
        lines += [tabulate(rows5, headers=header5, tablefmt="github"), ""]
        lines += [
            "_pass@k is averaged over tasks; it is only defined for k <= the "
            "number of samples, so single-sample sources show N/A beyond pass@1. "
            "The LLM arm is sampled multiple times, so its pass@k is a genuine "
            "multi-sample estimate rather than pass@1._",
            "",
        ]

    with open(config.STATS_MD, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
