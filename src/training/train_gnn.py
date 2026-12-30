"""Trening GNN: strata jednokrokowa albo wielokrokowa (T_n + lambda * T_{n+1})."""

from __future__ import annotations

import numpy as np
import torch

from config import (
    HORIZONS_HOURS,
    SELECTION_HORIZONS_HOURS,
    GNNConfig,
    hours_to_steps,
)
from src.evaluation.metrics import from_normalized, selection_score
from src.models.gnn import ResidualGNN, rollout
from src.pipeline.adapters.gnn import GNNDatasetAdapter
from src.pipeline.core import ERA5DataCore
from src.training.common import NeuralTrainer, autocast, val_columns

EVAL_BATCH = 32
# Rollout z hidden=64 zajmuje ok. 0.5 GB na próbkę; poza CUDA zakładamy laptop z 16 GB.
LAPTOP_MICRO_BATCH = 4


class GNNTrainer(NeuralTrainer):
    def __init__(self, core: ERA5DataCore, cfg: GNNConfig, seed: int, device: torch.device,
                 micro_batch: int | None = None) -> None:
        if cfg.rollout_steps < 1:
            raise ValueError('rollout_steps musi być >= 1.')
        if cfg.rollout_steps > hours_to_steps(max(HORIZONS_HOURS), core.step_hours):
            raise ValueError('rollout_steps wykracza poza najdłuższy horyzont okna.')
        self.core, self.cfg, self.device = core, cfg, device
        self.batch_size, self.lr, self.weight_decay = cfg.batch_size, cfg.lr, cfg.weight_decay
        self.micro_batch = micro_batch or (None if device.type == 'cuda' else LAPTOP_MICRO_BATCH)
        self.data = GNNDatasetAdapter(core, cfg, device)
        torch.manual_seed(seed)
        self.model = ResidualGNN(
            self.data.static, self.data.edge_index, self.data.edge_attr,
            self.data.delta_scale(core.step_hours), cfg.hidden, cfg.layers,
        ).to(device)

    def lam(self, epoch: int) -> float:
        if self.cfg.rollout_steps == 1 or epoch <= self.cfg.lam_warmup_epochs:
            return 0.0
        return self.cfg.lam

    def epoch_info(self, epoch: int) -> dict[str, float]:
        return {'lambda': self.lam(epoch)}

    def _step_loss(self, pred: torch.Tensor, starts: torch.Tensor, step: int) -> torch.Tensor:
        """MSE na pełnej siatce w jednostkach typowego przyrostu jednego kroku."""
        err = (pred - self.data.target(starts, step)) / self.model.delta_scale
        return err.square().mean()

    def train_loss(self, starts, epoch, rng):
        lam = self.lam(epoch)
        steps = self.cfg.rollout_steps if lam > 0 else 1
        clocks = [self.data.clock(starts, k) for k in range(steps)]
        losses = [
            self._step_loss(pred, starts, k)
            for k, pred in enumerate(rollout(self.model, *self.data.inputs(starts), clocks), 1)
        ]
        return losses[0] + lam * sum(losses[1:]), losses[0]

    @torch.no_grad()
    def _rollout_cities(
        self, starts: np.ndarray, horizons: tuple[int, ...], loss_steps: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Autoregresja do najdalszego horyzontu. Zwraca miasta (S, H, C, V) i straty siatki."""
        keep = [hours_to_steps(h, self.core.step_hours) for h in horizons]
        chunks, losses = [], torch.zeros(max(loss_steps, 1), device=self.device)
        for i in range(0, len(starts), EVAL_BATCH):
            t = torch.from_numpy(starts[i:i + EVAL_BATCH]).to(self.device)
            clocks = [self.data.clock(t, k) for k in range(max(keep))]
            found = {}
            with autocast(self.device):
                for k, pred in enumerate(rollout(self.model, *self.data.inputs(t), clocks), 1):
                    if k in keep:
                        found[k] = pred.index_select(1, self.data.city_nodes)
                    if k <= loss_steps:
                        losses[k - 1] += self._step_loss(pred, t, k) * len(t)
            chunks.append(torch.stack([found[k] for k in keep], dim=1).float().cpu().numpy())
        return (from_normalized(self.core, np.concatenate(chunks)),
                (losses / len(starts)).cpu().numpy())

    def validate(self, starts):
        pred, losses = self._rollout_cities(starts, SELECTION_HORIZONS_HOURS, loss_steps=2)
        score, per_var = selection_score(self.core, starts, pred, SELECTION_HORIZONS_HOURS)
        return {'val_loss': float(losses[0]), 'val_loss_step2': float(losses[1]),
                'val_score': score, **val_columns(per_var)}

    def predict(self, starts):
        return self._rollout_cities(starts, HORIZONS_HOURS)[0]
