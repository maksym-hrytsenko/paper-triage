"""LoRA trainer: interrupt by time budget, then resume to the end (tiny model, CPU)."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("peft")

from paper_triage.config import NightlyConfig, TransformerConfig
from paper_triage.nightly.guard import Guard

pytestmark = [pytest.mark.deep, pytest.mark.network]


class StopAfter(Guard):
    def __init__(self, n: int) -> None:
        super().__init__(NightlyConfig(check_every_s=10_000), max_minutes=60)
        self.calls = 0
        self.n = n

    def should_stop(self) -> str | None:
        self.calls += 1
        return "test stop" if self.calls == self.n else None


def test_interrupt_and_resume(tmp_path: Path) -> None:
    from paper_triage.models.transformer import LoraTrainer

    cfg = TransformerConfig(
        pretrained="google/bert_uncased_L-2_H-128_A-2",
        max_length=32,
        batch_size=4,
        grad_accum=1,
        epochs=2,
        checkpoint_every_steps=1000,
        eval_every_steps=0,
        device="cpu",
    )
    texts = ["robot arm grasping"] * 8 + ["image pixel segmentation"] * 8
    y = [0] * 8 + [1] * 8
    ckpt = tmp_path / "ckpt"
    first = LoraTrainer(cfg, ["cs.RO", "cs.CV"], ckpt).train(texts, y, StopAfter(3))
    assert first.status == "interrupted" and first.steps == 3
    second = LoraTrainer(cfg, ["cs.RO", "cs.CV"], ckpt).train(texts, y, StopAfter(10_000))
    assert second.status == "finished"
    assert second.steps == second.total_steps == 8  # 16 texts / 4 per batch * 2 epochs
