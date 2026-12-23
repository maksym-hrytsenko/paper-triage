"""Fine-tune a small pretrained transformer with LoRA, resumable and time-boxed.

LoRA (Hu et al., 2021): a frozen weight matrix W (d x k) gets a trainable
low-rank update, h = W x + (alpha / r) * B A x, with A (r x k), B (d x r),
r << min(d, k). Only A, B and the classification head are trained, so the
optimizer state is small and a 110M-parameter model fits on a 16 GB laptop.

Training loop: mini-batch AdamW with linear warm-up and linear decay,
gradient accumulation, gradient clipping, cross-entropy loss. Every
`checkpoint_every_steps` optimizer steps (and whenever the Guard asks to stop)
the adapter, optimizer, scheduler, RNG state and position in the epoch are
saved; the next run with the same dataset and config continues from there.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from paper_triage.config import TransformerConfig
from paper_triage.nightly.guard import Guard

log = logging.getLogger(__name__)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(name)


class TextDataset(Dataset[tuple[str, int]]):
    def __init__(self, texts: list[str], labels: list[int]) -> None:
        self.texts = texts
        self.labels = labels

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, i: int) -> tuple[str, int]:
        return self.texts[i], self.labels[i]


@dataclass
class TrainOutcome:
    status: str  # "finished" | "interrupted"
    reason: str | None
    steps: int
    total_steps: int
    epochs_done: float
    seconds: float
    history: list[dict[str, float]] = field(default_factory=list)


def run_key(cfg: TransformerConfig, dataset_sha: str, labels: list[str]) -> str:
    """Checkpoints are reused only for the same data, classes and hyper-parameters."""
    payload = json.dumps(
        {"cfg": cfg.model_dump(), "data": dataset_sha, "labels": labels}, sort_keys=True
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


class LoraTrainer:
    def __init__(
        self,
        cfg: TransformerConfig,
        labels: list[str],
        checkpoint_dir: Path,
        seed: int = 42,
    ) -> None:
        self.cfg = cfg
        self.labels = labels
        self.ckpt = checkpoint_dir
        self.seed = seed
        self.device = pick_device(cfg.device)
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.pretrained)
        base = AutoModelForSequenceClassification.from_pretrained(
            cfg.pretrained,
            num_labels=len(labels),
            id2label=dict(enumerate(labels)),
            label2id={label: i for i, label in enumerate(labels)},
            use_safetensors=True,  # never fall back to pickled .bin weights
        )
        lora = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=cfg.lora_target_modules,
        )
        self.model = get_peft_model(base, lora).to(self.device)
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        self.param_counts = {"trainable": trainable, "total": total}
        log.info(
            "parameters: %d trainable of %d (%.2f%%)", trainable, total, 100 * trainable / total
        )

    # -- batching -------------------------------------------------------------
    def _collate(self, batch: list[tuple[str, int]]) -> dict[str, torch.Tensor]:
        texts, ys = zip(*batch, strict=True)
        enc = self.tokenizer(
            list(texts),
            truncation=True,
            max_length=self.cfg.max_length,
            padding=True,
            return_tensors="pt",
        )
        enc["labels"] = torch.tensor(ys, dtype=torch.long)
        return dict(enc)

    # -- checkpoints ----------------------------------------------------------
    def _save_checkpoint(
        self,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        state: dict[str, object],
    ) -> None:
        tmp = self.ckpt.with_name(self.ckpt.name + ".tmp")
        tmp.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(tmp / "adapter"))
        torch.save(
            {
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "numpy_rng": np.random.get_state(),
                "python_rng": random.getstate(),
            },
            tmp / "trainer.pt",
        )
        (tmp / "state.json").write_text(json.dumps(state, indent=2))
        # Swap folders so an interruption during saving never corrupts the last checkpoint.
        old = self.ckpt.with_name(self.ckpt.name + ".old")
        if self.ckpt.exists():
            self.ckpt.rename(old)
        tmp.rename(self.ckpt)
        if old.exists():
            import shutil

            shutil.rmtree(old)
        log.info("checkpoint saved at step %s", state["step"])

    def _load_checkpoint(
        self,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
    ) -> dict[str, object] | None:
        if not (self.ckpt / "state.json").exists():
            return None
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        weights = load_file(str(self.ckpt / "adapter" / "adapter_model.safetensors"))
        set_peft_model_state_dict(self.model, weights)
        blob = torch.load(self.ckpt / "trainer.pt", weights_only=False)
        optimizer.load_state_dict(blob["optimizer"])
        scheduler.load_state_dict(blob["scheduler"])
        torch.set_rng_state(blob["torch_rng"])
        np.random.set_state(blob["numpy_rng"])
        random.setstate(blob["python_rng"])
        state: dict[str, object] = json.loads((self.ckpt / "state.json").read_text())
        log.info("resumed from checkpoint at step %s", state["step"])
        return state

    # -- training -------------------------------------------------------------
    def train(
        self,
        texts: list[str],
        y: list[int],
        guard: Guard,
        val: tuple[list[str], list[int]] | None = None,
    ) -> TrainOutcome:
        cfg = self.cfg
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        random.seed(self.seed)

        steps_per_epoch = math.ceil(len(texts) / (cfg.batch_size * cfg.grad_accum))
        total_steps = steps_per_epoch * cfg.epochs
        params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        warmup = max(1, int(cfg.warmup_ratio * total_steps))

        def lr_lambda(step: int) -> float:
            if step < warmup:
                return (step + 1) / warmup
            return max(0.0, (total_steps - step) / max(1, total_steps - warmup))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        state = self._load_checkpoint(optimizer, scheduler) or {
            "step": 0,
            "epoch": 0,
            "batch_in_epoch": 0,
            "history": [],
            "seconds": 0.0,
        }
        step = int(state["step"])  # type: ignore[call-overload]
        epoch = int(state["epoch"])  # type: ignore[call-overload]
        skip_batches = int(state["batch_in_epoch"])  # type: ignore[call-overload]
        history: list[dict[str, float]] = list(state["history"])  # type: ignore[call-overload]
        spent = float(state["seconds"])  # type: ignore[arg-type]
        weights = None
        if cfg.class_weight == "balanced":
            counts = np.bincount(np.asarray(y), minlength=len(self.labels)).astype(np.float64)
            balanced = len(y) / (len(self.labels) * np.clip(counts, 1, None))
            weights = torch.tensor(balanced, dtype=torch.float32, device=self.device)
        loss_fn = nn.CrossEntropyLoss(weight=weights)
        started = time.monotonic()
        self.model.train()

        def snapshot(batch_in_epoch: int) -> dict[str, object]:
            return {
                "step": step,
                "epoch": epoch,
                "batch_in_epoch": batch_in_epoch,
                "history": history,
                "seconds": spent + (time.monotonic() - started),
            }

        while epoch < cfg.epochs:
            # The shuffle order depends only on (seed, epoch), so a resumed run
            # sees exactly the batches it has not seen yet.
            gen = torch.Generator().manual_seed(self.seed + epoch)
            loader = DataLoader(
                TextDataset(texts, y),
                batch_size=cfg.batch_size,
                shuffle=True,
                generator=gen,
                collate_fn=self._collate,
            )
            running, seen = 0.0, 0
            for b, cpu_batch in enumerate(loader):
                if b < skip_batches:
                    continue
                batch = {k: v.to(self.device) for k, v in cpu_batch.items()}
                labels = batch.pop("labels")
                logits = self.model(**batch).logits
                loss = loss_fn(logits, labels) / cfg.grad_accum
                loss.backward()  # back-propagation: d loss / d theta for every trainable theta
                running += float(loss.item()) * cfg.grad_accum
                seen += 1
                if (b + 1) % cfg.grad_accum != 0:
                    continue
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % 50 == 0:
                    history.append(
                        {
                            "step": step,
                            "train_loss": running / seen,
                            "lr": float(scheduler.get_last_lr()[0]),
                        }
                    )
                    log.info("step %d/%d loss %.4f", step, total_steps, running / seen)
                    running, seen = 0.0, 0
                if val is not None and cfg.eval_every_steps and step % cfg.eval_every_steps == 0:
                    vloss = self.eval_loss(*val)
                    history.append({"step": step, "val_loss": vloss})
                    self.model.train()
                if step % cfg.checkpoint_every_steps == 0:
                    self._save_checkpoint(optimizer, scheduler, snapshot(b + 1))
                reason = guard.should_stop()
                if reason:
                    self._save_checkpoint(optimizer, scheduler, snapshot(b + 1))
                    return TrainOutcome(
                        "interrupted",
                        reason,
                        step,
                        total_steps,
                        epoch + (b + 1) / len(loader),
                        float(snapshot(b + 1)["seconds"]),  # type: ignore[arg-type]
                        history,
                    )
            epoch += 1
            skip_batches = 0
            self._save_checkpoint(optimizer, scheduler, snapshot(0))

        return TrainOutcome(
            "finished",
            None,
            step,
            total_steps,
            float(epoch),
            float(snapshot(0)["seconds"]),  # type: ignore[arg-type]
            history,  # type: ignore[arg-type]
        )

    @torch.no_grad()
    def predict_proba(self, texts: list[str], batch_size: int = 64) -> NDArray[np.float64]:
        self.model.eval()
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tokenizer(
                texts[i : i + batch_size],
                truncation=True,
                max_length=self.cfg.max_length,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            out.append(torch.softmax(self.model(**enc).logits.float(), dim=-1).cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    def eval_loss(self, texts: list[str], y: list[int]) -> float:
        proba = self.predict_proba(texts)
        return float(-np.mean(np.log(np.clip(proba[np.arange(len(y)), y], 1e-12, 1.0))))

    def export(self, out_dir: Path) -> None:
        """Merge LoRA into the base weights and save a plain transformers model."""
        merged = self.model.merge_and_unload() if isinstance(self.model, PeftModel) else self.model
        merged.save_pretrained(str(out_dir), safe_serialization=True)  # type: ignore[operator]
        self.tokenizer.save_pretrained(out_dir)


class TransformerPredictor:
    kind = "transformer"

    def __init__(
        self,
        model: nn.Module,
        tokenizer: object,
        labels: list[str],
        max_length: int,
        device: str = "auto",
    ) -> None:
        self.device = pick_device(device)
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer
        self.labels = labels
        self.max_length = max_length

    @classmethod
    def from_dir(
        cls, path: Path, labels: list[str], max_length: int = 256, device: str = "auto"
    ) -> TransformerPredictor:
        model = AutoModelForSequenceClassification.from_pretrained(path, use_safetensors=True)
        tokenizer = AutoTokenizer.from_pretrained(path)
        return cls(model, tokenizer, labels, max_length, device)

    @torch.no_grad()
    def predict_proba(self, texts: list[str]) -> NDArray[np.float64]:
        enc = self.tokenizer(  # type: ignore[operator]
            texts, truncation=True, max_length=self.max_length, padding=True, return_tensors="pt"
        ).to(self.device)
        logits = self.model(**enc).logits
        return torch.softmax(logits.float(), dim=-1).cpu().numpy().astype(np.float64)
