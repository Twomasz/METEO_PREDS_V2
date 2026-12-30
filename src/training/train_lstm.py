"""Trening węzłowego LSTM na 5 miastach i losowych węzłach siatki."""

from __future__ import annotations

import numpy as np
import torch

from config import HORIZONS_HOURS, SELECTION_HORIZONS_HOURS, LSTMConfig
from src.evaluation.metrics import from_scaled_delta, selection_score
from src.models.lstm import NodeLSTM
from src.pipeline.adapters.lstm import LSTMDatasetAdapter
from src.pipeline.core import ERA5DataCore
from src.training.common import NeuralTrainer, val_columns

EVAL_BATCH = 512


class LSTMTrainer(NeuralTrainer):
    use_amp = False  # model jest lekki, a wsparcie bfloat16 w nn.LSTM zależy od backendu

    def __init__(self, core: ERA5DataCore, cfg: LSTMConfig, seed: int, device: torch.device
                 ) -> None:
        self.core, self.cfg, self.device = core, cfg, device
        self.batch_size, self.lr, self.weight_decay = cfg.batch_size, cfg.lr, cfg.weight_decay
        self.data = LSTMDatasetAdapter(core, device)
        self.other_nodes = np.setdiff1d(np.arange(core.num_grid_points), core.city_nodes)
        torch.manual_seed(seed)
        self.model = NodeLSTM(
            self.data.n_features, len(HORIZONS_HOURS), len(core.variables),
            cfg.hidden, cfg.layers,
        ).to(device)

    def train_loss(self, starts, epoch, rng):
        extra = rng.choice(self.other_nodes, self.cfg.random_nodes, replace=False)
        nodes = torch.cat([self.data.city_nodes, torch.from_numpy(extra).to(self.device)])
        err = self.model(self.data.inputs(starts, nodes)) - self.data.targets(starts, nodes)
        return err.square().mean(), err[:, 0].square().mean()

    @torch.no_grad()
    def _predict_scaled(self, starts: np.ndarray) -> tuple[np.ndarray, float]:
        """Przyrosty (S, H, C, V) i średnia strata na miastach."""
        nodes, chunks, loss = self.data.city_nodes, [], 0.0
        for i in range(0, len(starts), EVAL_BATCH):
            t = torch.from_numpy(starts[i:i + EVAL_BATCH]).to(self.device)
            out = self.model(self.data.inputs(t, nodes))
            loss += float((out - self.data.targets(t, nodes)).square().mean()) * len(t)
            out = out.reshape(len(t), len(nodes), *out.shape[1:]).permute(0, 2, 1, 3)
            chunks.append(out.cpu().numpy())
        return np.concatenate(chunks), loss / len(starts)

    def validate(self, starts):
        delta, loss = self._predict_scaled(starts)
        sel = [HORIZONS_HOURS.index(h) for h in SELECTION_HORIZONS_HOURS]
        pred = from_scaled_delta(self.core, starts, delta[:, sel], SELECTION_HORIZONS_HOURS)
        score, per_var = selection_score(self.core, starts, pred, SELECTION_HORIZONS_HOURS)
        return {'val_loss': loss, 'val_score': score, **val_columns(per_var)}

    def predict(self, starts):
        return from_scaled_delta(self.core, starts, self._predict_scaled(starts)[0])
