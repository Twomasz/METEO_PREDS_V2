"""Wspólna pętla treningowa sieci: early stopping, wznawianie, historia, szacowanie czasu."""

from __future__ import annotations

import csv
import json
import math
import os
import time
from abc import ABC, abstractmethod
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from config import CORE_VARS, REPORT_UNITS, SELECTION_HORIZONS_HOURS, Profile

GRAD_CLIP = 1.0
LR_FINAL_FRACTION = 0.05


def pick_device(name: str = 'auto') -> torch.device:
    if name != 'auto':
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def autocast(device: torch.device):
    """bfloat16 na kartach, które mają go sprzętowo (L4, A100). Na T4 zostaje float32."""
    if device.type == 'cuda' and torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.autocast('cuda', dtype=torch.bfloat16)
    return nullcontext()


def sync(device: torch.device) -> None:
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elif device.type == 'mps':
        torch.mps.synchronize()


def write_json(path: Path, payload: Any) -> None:
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(tmp, path)


def save_torch(path: Path, payload: Any) -> None:
    tmp = path.with_name(path.name + '.tmp')
    torch.save(payload, tmp)
    os.replace(tmp, path)


def write_history(path: Path, rows: list[dict]) -> None:
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def val_columns(per_var: np.ndarray) -> dict[str, float]:
    """RMSE walidacyjne na 5 miastach -> kolumny `val_city_rmse_{var}_{h}h`."""
    return {
        f'val_city_rmse_{var}_{h}h_{REPORT_UNITS[var][0].replace("/", "")}': float(per_var[i, v])
        for i, h in enumerate(SELECTION_HORIZONS_HOURS) for v, var in enumerate(CORE_VARS)
    }


class NeuralTrainer(ABC):
    """To, czym różnią się LSTM i GNN; całą resztę robi `fit()`."""

    model: nn.Module
    device: torch.device
    batch_size: int
    lr: float
    weight_decay: float
    # Ile próbek naraz trzyma w pamięci autograd. Gradient jest akumulowany do pełnego
    # batcha, więc wartość zmienia tylko zużycie pamięci i czas, nie wynik.
    micro_batch: int | None = None
    use_amp: bool = True

    @abstractmethod
    def train_loss(self, starts: torch.Tensor, epoch: int, rng: np.random.Generator
                   ) -> tuple[torch.Tensor, torch.Tensor]:
        """(strata do optymalizacji, strata pierwszego kroku / porównawcza)."""

    @abstractmethod
    def validate(self, starts: np.ndarray) -> dict[str, float]:
        """Musi zawierać `val_loss` i `val_score`."""

    @abstractmethod
    def predict(self, starts: np.ndarray) -> np.ndarray:
        """(S, H, C, V) w jednostkach raportu dla HORIZONS_HOURS."""

    def epoch_info(self, epoch: int) -> dict[str, float]:
        return {}

    def make_optimizer(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)

    def train_batch(self, optimizer, batch: np.ndarray, epoch: int, rng) -> tuple:
        optimizer.zero_grad(set_to_none=True)
        totals = torch.zeros(2, device=self.device)
        for part in torch.from_numpy(batch).to(self.device).split(self.micro_batch or len(batch)):
            weight = len(part) / len(batch)
            with autocast(self.device) if self.use_amp else nullcontext():
                loss, first = self.train_loss(part, epoch, rng)
            (loss * weight).backward()
            totals += torch.stack([loss.detach(), first.detach()]).float() * weight
        nn.utils.clip_grad_norm_(self.model.parameters(), GRAD_CLIP)
        optimizer.step()
        return totals[0], totals[1]


def epoch_samples(starts: np.ndarray, profile: Profile, rng: np.random.Generator) -> np.ndarray:
    n = min(len(starts), profile.samples_per_epoch or len(starts))
    return rng.permutation(starts)[:n]


def fit(
    trainer: NeuralTrainer,
    starts: dict[str, np.ndarray],
    profile: Profile,
    seed: int,
    run_dir: Path,
) -> dict[str, Any]:
    """Trenuje i zostawia w `trainer.model` wagi z najlepszej epoki.

    Stan po każdej epoce trafia do `last.pt`, więc zerwana sesja wznawia się od następnej.
    Losowość epoki zależy tylko od (seed, epoka), dzięki czemu wznowienie jej nie zmienia.
    """
    last_path, best_path = run_dir / 'last.pt', run_dir / 'best.pt'
    optimizer = trainer.make_optimizer()
    state = {'epoch': 0, 'best_score': math.inf, 'best_epoch': 0, 'history': []}
    if last_path.exists():
        saved = torch.load(last_path, map_location=trainer.device, weights_only=True)
        trainer.model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        state = saved['state']
        print(f'  wznawiam po epoce {state["epoch"]}')

    for epoch in range(state['epoch'] + 1, profile.epochs + 1):
        if state['best_epoch'] and epoch - 1 - state['best_epoch'] >= profile.patience:
            print(f'  early stopping po epoce {epoch - 1}')
            break
        progress = (epoch - 1) / max(profile.epochs - 1, 1)
        lr = trainer.lr * (LR_FINAL_FRACTION + (1 - LR_FINAL_FRACTION)
                           * 0.5 * (1 + math.cos(math.pi * progress)))
        for group in optimizer.param_groups:
            group['lr'] = lr

        t0 = time.perf_counter()
        rng = np.random.default_rng([seed, epoch])
        order = epoch_samples(starts['train'], profile, rng)
        trainer.model.train()
        total, first_total = torch.zeros(2, device=trainer.device), 0
        for i in range(0, len(order), trainer.batch_size):
            batch = order[i:i + trainer.batch_size]
            losses = trainer.train_batch(optimizer, batch, epoch, rng)
            total += torch.stack(losses).float() * len(batch)
        train_loss, first_total = (total / len(order)).tolist()
        if not math.isfinite(train_loss):
            raise RuntimeError(f'Strata przestała być skończona w epoce {epoch}. Zmniejsz lr.')
        t_train = time.perf_counter() - t0

        trainer.model.eval()
        val = trainer.validate(starts['val'])
        row = {
            'epoch': epoch, 'seconds': round(time.perf_counter() - t0, 2),
            'train_seconds': round(t_train, 2), 'lr': lr, **trainer.epoch_info(epoch),
            'train_loss': train_loss, 'train_loss_step1': first_total, **val,
        }
        state['history'].append(row)
        state['epoch'] = epoch
        marker = ''
        if val['val_score'] < state['best_score']:
            state['best_score'], state['best_epoch'] = val['val_score'], epoch
            save_torch(best_path, trainer.model.state_dict())
            marker = ' *'
        save_torch(last_path, {
            'model': trainer.model.state_dict(), 'optimizer': optimizer.state_dict(),
            'state': state})
        write_history(run_dir / 'history.csv', state['history'])
        print(f'  epoka {epoch:3d}/{profile.epochs} | {row["seconds"]:6.1f}s | '
              f'train {train_loss:.4f} | val {val["val_loss"]:.4f} | '
              f'score {val["val_score"]:.4f}{marker}', flush=True)

    if not best_path.exists():
        raise RuntimeError('Żadna epoka nie dała skończonego wyniku walidacji.')
    trainer.model.load_state_dict(
        torch.load(best_path, map_location=trainer.device, weights_only=True))
    trainer.model.eval()
    return {
        'best_epoch': state['best_epoch'], 'epochs_run': state['epoch'],
        'best_val_score': state['best_score'],
        'train_minutes': sum(r['seconds'] for r in state['history']) / 60,
        'parameters': sum(p.numel() for p in trainer.model.parameters()),
    }


def estimate_seconds(
    trainer: NeuralTrainer, starts: dict[str, np.ndarray], profile: Profile,
    n_batches: int = 20, n_warmup: int = 5,
) -> dict[str, float]:
    """Mierzy kilkadziesiąt batchy i przelicza je na cały bieg (bez early stoppingu)."""
    rng = np.random.default_rng(0)
    optimizer = trainer.make_optimizer()
    late_epoch = profile.epochs  # po ewentualnej rozgrzewce lambdy, czyli pełny koszt
    size = min(trainer.batch_size, len(starts['train']))
    trainer.model.train()
    if trainer.device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    for i in range(n_warmup + n_batches):
        if i == n_warmup:
            sync(trainer.device)
            t0 = time.perf_counter()
        batch = rng.choice(starts['train'], size, replace=False)
        trainer.train_batch(optimizer, batch, late_epoch, rng)
    sync(trainer.device)
    per_sample = (time.perf_counter() - t0) / (n_batches * size)

    def timed(fn, pool):
        probe = pool[:min(len(pool), 128)]
        t = time.perf_counter()
        fn(probe)
        return (time.perf_counter() - t) / len(probe) * len(pool)

    trainer.model.eval()
    per_epoch = min(len(starts['train']), profile.samples_per_epoch or len(starts['train']))
    val = timed(trainer.validate, starts['val'])
    out = {
        'epoch_s': per_sample * per_epoch + val,
        'eval_s': timed(trainer.predict, starts['eval']),
    }
    out['total_s'] = out['epoch_s'] * profile.epochs + out['eval_s']
    if trainer.device.type == 'cuda':
        out['peak_gb'] = torch.cuda.max_memory_allocated() / 1e9
    return out
