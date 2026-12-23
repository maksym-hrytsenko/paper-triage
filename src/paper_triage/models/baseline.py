"""Baseline: TF-IDF features + multinomial logistic regression.

TF-IDF weight of term t in document d (scikit-learn, smooth_idf=True):
    tf(t, d) = 1 + log(count(t, d))                   (sublinear_tf=True)
    idf(t)   = log((1 + N) / (1 + df(t))) + 1
    x_{d,t}  = tf(t, d) * idf(t), then each row is scaled to unit L2 norm.

Softmax regression: p(y = k | x) = exp(w_k . x + b_k) / sum_j exp(w_j . x + b_j),
trained by minimising sum_i CE_i + (alpha / 2) * ||W||^2 (L2 regularisation;
scikit-learn >= 1.10 uses alpha = 1 / C).
"""

from __future__ import annotations

from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from paper_triage.config import BaselineConfig
from paper_triage.models.bundle import SklearnPredictor


def make_pipeline(cfg: BaselineConfig) -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, cfg.ngram_max),
                    min_df=cfg.min_df,
                    max_features=cfg.max_features,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    alpha=cfg.alpha,
                    class_weight=cfg.class_weight,
                    max_iter=cfg.max_iter,
                    solver="lbfgs",
                ),
            ),
        ]
    )


def train_baseline(
    texts: list[str], y: list[int], labels: list[str], cfg: BaselineConfig
) -> SklearnPredictor:
    pipeline = make_pipeline(cfg)
    pipeline.fit(texts, y)
    return SklearnPredictor(pipeline, labels)


def save_baseline(predictor: SklearnPredictor, bundle: Path) -> None:
    bundle.mkdir(parents=True, exist_ok=True)
    joblib.dump(predictor.pipeline, bundle / "model.joblib", compress=3)
