"""Data drift, prediction drift and live quality of the served model.

Population Stability Index for a binned variable with reference shares e_i and
current shares a_i (a small epsilon avoids log(0)):

    PSI = sum_i (a_i - e_i) * ln(a_i / e_i)

Rule of thumb: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 large shift.
A chi-square test checks whether the label counts of the current window fit
the reference shares; a two-sample Kolmogorov-Smirnov test compares abstract
lengths. Because arXiv labels arrive together with the papers, the report
also measures the champion's real macro-F1 on the newest papers.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import stats

from paper_triage.config import Config, MonitoringConfig
from paper_triage.evaluate import evaluate
from paper_triage.models.bundle import Predictor

TOKEN = re.compile(r"[a-z][a-z0-9\-]+")
EPS = 1e-6


def psi(expected: NDArray[np.float64], actual: NDArray[np.float64]) -> float:
    e = np.clip(expected / expected.sum(), EPS, None)
    a = np.clip(actual / actual.sum(), EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def categorical_psi(ref: pd.Series, cur: pd.Series) -> float:
    cats = sorted(set(ref) | set(cur))
    e = np.array([(ref == c).sum() for c in cats], dtype=float)
    a = np.array([(cur == c).sum() for c in cats], dtype=float)
    return psi(e, a)


def numeric_psi(ref: NDArray[np.float64], cur: NDArray[np.float64], bins: int = 10) -> float:
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e, _ = np.histogram(ref, edges)
    a, _ = np.histogram(cur, edges)
    return psi(e.astype(float), a.astype(float))


def oov_rate(ref_texts: list[str], cur_texts: list[str], vocab_size: int = 30_000) -> float:
    """Share of current tokens that are not among the reference's most frequent words."""
    counts: Counter[str] = Counter()
    for t in ref_texts:
        counts.update(TOKEN.findall(t.lower()))
    vocab = {w for w, _ in counts.most_common(vocab_size)}
    total = unknown = 0
    for t in cur_texts:
        tokens = TOKEN.findall(t.lower())
        total += len(tokens)
        unknown += sum(1 for w in tokens if w not in vocab)
    return unknown / total if total else 0.0


def level(value: float, mc: MonitoringConfig) -> str:
    if value >= mc.psi_alert:
        return "alert"
    if value >= mc.psi_warn:
        return "warn"
    return "ok"


@dataclass
class DriftReport:
    created_at: str
    reference: dict[str, object]
    current: dict[str, object]
    checks: dict[str, dict[str, object]] = field(default_factory=dict)
    status: str = "ok"

    def as_dict(self) -> dict[str, object]:
        return {
            "created_at": self.created_at,
            "reference": self.reference,
            "current": self.current,
            "checks": self.checks,
            "status": self.status,
        }


def build_report(
    ref: pd.DataFrame,
    cur: pd.DataFrame,
    predictor: Predictor,
    model_meta: dict[str, object],
    mc: MonitoringConfig,
) -> DriftReport:
    report = DriftReport(
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        reference={
            "rows": len(ref),
            "from": str(ref["created"].min().date()),
            "to": str(ref["created"].max().date()),
        },
        current={
            "rows": len(cur),
            "from": str(cur["created"].min().date()),
            "to": str(cur["created"].max().date()),
        },
    )
    labels = predictor.labels

    # 1. Label (prior) shift: are the topics of new papers distributed differently?
    label_psi = categorical_psi(ref["label"], cur["label"])
    ref_share = ref["label"].value_counts(normalize=True).reindex(labels, fill_value=0)
    observed = cur["label"].value_counts().reindex(labels, fill_value=0).to_numpy(float)
    expected = np.clip(ref_share.to_numpy(float), EPS, None)
    expected = expected / expected.sum() * observed.sum()
    chi2 = stats.chisquare(observed, expected)
    report.checks["label_shift"] = {
        "psi": label_psi,
        "level": level(label_psi, mc),
        "chi2": float(chi2.statistic),
        "p_value": float(chi2.pvalue),
    }

    # 2. Input drift: abstract length and vocabulary.
    ref_len = ref["text"].str.len().to_numpy(dtype=np.float64)
    cur_len = cur["text"].str.len().to_numpy(dtype=np.float64)
    ks = stats.ks_2samp(ref_len, cur_len)
    len_psi = numeric_psi(ref_len, cur_len)  # type: ignore[arg-type]
    report.checks["text_length"] = {
        "psi": len_psi,
        "level": level(len_psi, mc),
        "ks_statistic": float(ks.statistic),
        "p_value": float(ks.pvalue),
        "ref_median": float(np.median(ref_len)),
        "cur_median": float(np.median(cur_len)),
    }
    sample = ref["text"].sample(min(len(ref), 20_000), random_state=0).tolist()
    report.checks["vocabulary"] = {
        "oov_rate_reference_holdout": oov_rate(
            sample[: len(sample) // 2], sample[len(sample) // 2 :]
        ),
        "oov_rate_current": oov_rate(sample, cur["text"].tolist()),
    }

    # 3. Prediction drift and live quality (labels are known for new papers).
    texts = cur["text"].tolist()
    proba = np.concatenate(
        [predictor.predict_proba(texts[i : i + 256]) for i in range(0, len(texts), 256)]
    )
    pred = pd.Series([labels[i] for i in proba.argmax(axis=1)])
    pred_psi = categorical_psi(ref["label"], pred)
    report.checks["prediction_shift"] = {
        "psi": pred_psi,
        "level": level(pred_psi, mc),
        "mean_confidence": float(proba.max(axis=1).mean()),
    }
    known = cur["label"].isin(labels).to_numpy()
    index = {label: i for i, label in enumerate(labels)}
    y = np.array([index[x] for x in cur.loc[known, "label"]])
    live = evaluate(y, proba[known], labels, n_boot=300).metrics
    val_metrics = model_meta.get("val_metrics", {})
    ref_f1 = float(val_metrics.get("macro_f1", np.nan)) if isinstance(val_metrics, dict) else np.nan
    drop = ref_f1 - live["macro_f1"]
    report.checks["live_quality"] = {
        "macro_f1": live["macro_f1"],
        "macro_f1_ci": [live["macro_f1_ci_low"], live["macro_f1_ci_high"]],
        "accuracy": live["accuracy"],
        "validation_macro_f1_at_training": ref_f1,
        "drop": drop,
        "level": "alert" if drop > mc.f1_drop_alert else "ok",
    }

    levels = [str(c.get("level", "ok")) for c in report.checks.values()]
    report.status = "alert" if "alert" in levels else "warn" if "warn" in levels else "ok"
    return report


def write_report(report: DriftReport, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = report.created_at[:10]
    path = out_dir / f"drift-{stamp}.json"
    path.write_text(json.dumps(report.as_dict(), indent=2) + "\n")
    lines = [
        f"# Monitoring report {stamp}: {report.status.upper()}",
        "",
        f"Reference: {report.reference}  ",
        f"Current: {report.current}",
        "",
        "| check | values |",
        "|---|---|",
    ]
    for name, values in report.checks.items():
        shown = ", ".join(
            f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in values.items()
        )
        lines.append(f"| {name} | {shown} |")
    (out_dir / f"drift-{stamp}.md").write_text("\n".join(lines) + "\n")
    # Prometheus text format, e.g. for node_exporter's textfile collector.
    prom = [
        f'paper_triage_drift_psi{{check="{name}"}} {values["psi"]:.6f}'
        for name, values in report.checks.items()
        if "psi" in values
    ]
    prom.append(f"paper_triage_live_macro_f1 {report.checks['live_quality']['macro_f1']:.6f}")
    (out_dir / "drift.prom").write_text("\n".join(prom) + "\n")
    return path


def run_monitoring(cfg: Config, predictor: Predictor, model_meta: dict[str, object]) -> DriftReport:
    from paper_triage.data.dataset import load_dataset

    frame, _ = load_dataset(cfg)
    ref = frame[frame["split"] == "train"]
    cur = frame[frame["split"] == "test"]
    report = build_report(ref, cur, predictor, model_meta, cfg.monitoring)
    write_report(report, cfg.artifacts_dir / "monitoring")
    return report
