import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from config import (
    HORIZONS_HOURS, PROFILES, SELECTION_HORIZONS_HOURS, GNNConfig, LSTMConfig, XGBConfig,
    hours_to_steps,
)
from src.evaluation.metrics import (
    city_truth, diurnal_persistence, evaluate, from_normalized, from_scaled_delta, persistence,
    selection_score,
)
from src.models.gnn import rollout
from src.pipeline.adapters.gnn import GNNDatasetAdapter
from src.pipeline.adapters.lstm import LSTMDatasetAdapter
from src.pipeline.adapters.xgboost import XGBoostDatasetAdapter
from src.pipeline.graph import build_grid_graph, haversine_km
from src.pipeline.windows import split_starts
from src.training import common
from src.training.train_gnn import GNNTrainer
from src.training.train_lstm import LSTMTrainer
from src.training.train_xgboost import XGBoostTrainer

CPU = torch.device('cpu')
SMALL = GNNConfig(graph_mode='8', hidden=8, layers=2, batch_size=4)
PROFILE = replace(PROFILES['smoke'], max_samples=8, num_boost_round=3)


@pytest.fixture(scope='module')
def starts(core):
    return split_starts(core, PROFILE)


# --- ewaluacja ---
def test_persistence_baselines_use_correct_times(core, starts):
    s = starts['eval']
    p, d = persistence(core, s), diurnal_persistence(core, s)
    factor = np.array([1, 0.01, 1, 1])
    for h, hours in enumerate(HORIZONS_HOURS):
        np.testing.assert_allclose(p[:, h], core.states[s][:, core.city_nodes] * factor)
        same_hour = core.times[s] + np.timedelta64(hours - 24, 'h')
        idx = np.searchsorted(core.times, same_hour)
        assert (core.times[idx] == same_hour).all() and (idx <= s).all()
        np.testing.assert_allclose(d[:, h], core.states[idx][:, core.city_nodes] * factor)


def test_evaluate_perfect_and_persistence(core, starts):
    s = starts['eval']
    assert all(r['rmse'] == 0 and r['skill_vs_persistence'] == 1
               for r in evaluate(core, s, city_truth(core, s)))
    rows = evaluate(core, s, persistence(core, s))
    assert all(abs(r['skill_vs_persistence']) < 1e-12 for r in rows)
    assert len(rows) == 6 * 4 * len(HORIZONS_HOURS)
    msl = next(r for r in rows if r['var'] == 'msl')
    assert msl['unit'] == 'hPa' and msl['rmse'] < 50  # w Pa byłoby 100x więcej
    with pytest.raises(ValueError):
        evaluate(core, s, persistence(core, s)[:, :2])


def test_both_prediction_routes_recover_truth(core, starts):
    s = starts['eval']
    truth = city_truth(core, s)
    k = [hours_to_steps(h, core.step_hours) for h in HORIZONS_HOURS]
    z = np.stack([core.normalized[s + i][:, core.city_nodes] for i in k], axis=1)
    np.testing.assert_allclose(from_normalized(core, z), truth, rtol=1e-4, atol=1e-3)
    xgb = XGBoostDatasetAdapter(core)
    delta = np.stack([np.stack([xgb.target(s, v, h) for v in core.variables], -1)
                      for h in HORIZONS_HOURS], 1)
    np.testing.assert_allclose(from_scaled_delta(core, s, delta), truth, rtol=1e-4, atol=1e-3)


# --- graf ---
def test_graph_geometry(core):
    ei, ea = build_grid_graph(core.latitudes, core.longitudes, '8')
    assert ei.shape == (2, 24432) and ea.shape == (24432, 3)
    pairs = set(map(tuple, ei.T))
    assert len(pairs) == ei.shape[1] and all((v, u) in pairs for u, v in pairs)
    lat, lon = core.node_coords.T
    longest = haversine_km(lat[ei[0]], lon[ei[0]], lat[ei[1]], lon[ei[1]]).max()
    # węzeł 0 to róg NW: sąsiad 1 leży na wschód, sąsiad 85 na południe
    east = ea[(ei[0] == 0) & (ei[1] == 1)][0] * longest
    south = ea[(ei[0] == 0) & (ei[1] == 85)][0] * longest
    np.testing.assert_allclose(east, [15.5, 0, 15.5], atol=0.1)
    np.testing.assert_allclose(south, [27.8, -27.8, 0], atol=0.1)
    np.testing.assert_allclose(np.hypot(ea[:, 1], ea[:, 2]), ea[:, 0], atol=1e-3)


def test_graph_modes(core):
    args = (core.latitudes, core.longitudes)
    assert build_grid_graph(*args, 'none')[0].shape == (2, 0)
    n8 = build_grid_graph(*args, '8')[0].shape[1]
    multi = build_grid_graph(*args, 'multiscale')[0]
    assert multi.shape[1] > n8 and len(set(map(tuple, multi.T))) == multi.shape[1]
    ei, _ = build_grid_graph(*args, 'radius', radius_km=60)
    lat, lon = core.node_coords.T
    assert haversine_km(lat[ei[0]], lon[ei[0]], lat[ei[1]], lon[ei[1]]).max() <= 60
    assert (ei[0] != ei[1]).all()
    with pytest.raises(ValueError):
        build_grid_graph(*args, 'xyz')


# --- adaptery ---
def test_adapters_are_aligned_in_time(core, starts):
    s = torch.from_numpy(starts['train'])
    gnn = GNNDatasetAdapter(core, SMALL, CPU)
    prev, curr = gnn.inputs(s)
    t = starts['train'][2]
    np.testing.assert_array_equal(prev[2], core.normalized[t - 1])
    np.testing.assert_array_equal(curr[2], core.normalized[t])
    np.testing.assert_array_equal(gnn.target(s, 2)[2], core.normalized[t + 2])

    lstm = LSTMDatasetAdapter(core, CPU)
    nodes = torch.tensor([10, 500, 7])
    x, y = lstm.inputs(s, nodes), lstm.targets(s, nodes)
    length = 24 // core.step_hours + 1
    assert x.shape == (len(s) * 3, length, lstm.n_features)
    row = 2 * 3 + 1  # start nr 2, węzeł 500
    np.testing.assert_array_equal(x[row, :, :4], core.normalized[t - length + 1:t + 1, 500])
    k = hours_to_steps(12, core.step_hours)
    want = (core.normalized[t + k, 500] - core.normalized[t, 500]) / core.scalers.delta_scale(12)
    np.testing.assert_allclose(y[row, 2], want, rtol=1e-3, atol=1e-4)

    xgb = XGBoostDatasetAdapter(core)
    feats = xgb.features(starts['train'])
    names = xgb.feature_names()
    assert feats.shape[1] == len(names)
    p = core.city_points[0]
    col = names.index(f'msl_{p.grid_lat:.2f}_{p.grid_lon:.2f}')
    assert feats[2, col] == core.normalized[t, core.city_nodes[0], 1]
    lag = names.index('d24h_krakow_msl')
    want = feats[2, col] - core.normalized[t - 24 // core.step_hours, core.city_nodes[0], 1]
    assert feats[2, lag] == pytest.approx(want)


# --- modele ---
@pytest.mark.parametrize('mode', ['8', 'multiscale', 'none'])
def test_untrained_gnn_is_exactly_persistence(core, starts, mode):
    trainer = GNNTrainer(core, replace(SMALL, graph_mode=mode), 0, CPU)
    pred = trainer.predict(starts['eval'])
    np.testing.assert_allclose(pred, persistence(core, starts['eval']), rtol=1e-5, atol=1e-3)


def test_message_passing_direction_and_reach(core):
    """Po L warstwach węzeł reaguje na zmianę dokładnie w promieniu L oczek."""
    trainer = GNNTrainer(core, SMALL, 0, CPU)
    torch.nn.init.normal_(trainer.model.decoder[-1].weight)
    t = torch.tensor([10])
    prev, curr = trainer.data.inputs(t)
    changed = curr.clone()
    node = 18 * 85 + 40
    changed[0, node] += 1.0
    with torch.no_grad():
        diff = (trainer.model(prev, changed, trainer.data.clock(t)) - changed
                - trainer.model(prev, curr, trainer.data.clock(t)) + curr)
    hit = (diff[0].abs().sum(-1) > 1e-6).reshape(37, 85).nonzero()
    dist = (hit - torch.tensor([18, 40])).abs().max(1).values
    assert dist.max() == SMALL.layers


def test_second_step_sends_gradient_through_first(core, starts):
    trainer = GNNTrainer(core, SMALL, 0, CPU)
    torch.nn.init.normal_(trainer.model.decoder[-1].weight, std=0.1)
    t = torch.from_numpy(starts['train'][:2])
    clocks = [trainer.data.clock(t, k) for k in range(2)]
    first, second = rollout(trainer.model, *trainer.data.inputs(t), clocks)
    grad = torch.autograd.grad(second.sum(), first)[0]
    assert grad.abs().sum() > 0


def test_lambda_schedule_and_loss(core, starts):
    cfg = replace(SMALL, rollout_steps=2, lam=0.5, lam_warmup_epochs=3)
    trainer = GNNTrainer(core, cfg, 0, CPU)
    assert [trainer.lam(e) for e in (1, 3, 4)] == [0.0, 0.0, 0.5]
    t = torch.from_numpy(starts['train'][:4])
    with torch.no_grad():
        warm, first = trainer.train_loss(t, 1, None)
        full, _ = trainer.train_loss(t, 4, None)
        x = trainer.data.states  # model bez treningu = persistence
        step2 = (((x[t] - x[t + 2]) / trainer.model.delta_scale) ** 2).mean()
    assert warm == first
    assert float(full) == pytest.approx(float(first + 0.5 * step2), rel=1e-4)


def test_fit_improves_and_resume_matches_uninterrupted(core, starts, tmp_path):
    profile = replace(PROFILE, epochs=4, patience=10)
    cfg = replace(SMALL, rollout_steps=2, lam=1.0, lam_warmup_epochs=1, lr=5e-3)

    def run(path, epochs_first=None):
        path.mkdir()
        if epochs_first:  # przerwanie po epoce: ta sama krzywa lr, więc tniemy pętlę wyjątkiem
            trainer = GNNTrainer(core, cfg, 1, CPU)
            original = trainer.validate
            calls = []

            def interrupted(s):
                if len(calls) == epochs_first:
                    raise KeyboardInterrupt
                calls.append(1)
                return original(s)
            trainer.validate = interrupted
            with pytest.raises(KeyboardInterrupt):
                common.fit(trainer, starts, profile, 1, path)
        trainer = GNNTrainer(core, cfg, 1, CPU)
        info = common.fit(trainer, starts, profile, 1, path)
        return trainer.predict(starts['eval']), info

    full, info = run(tmp_path / 'a')
    resumed, info2 = run(tmp_path / 'b', epochs_first=2)
    np.testing.assert_allclose(full, resumed, rtol=1e-5, atol=1e-3)
    assert info['best_epoch'] == info2['best_epoch']
    lines = (tmp_path / 'a' / 'history.csv').read_text().splitlines()
    assert len(lines) == 5 and 'val_city_rmse_msl_6h_hPa' in lines[0]


def test_micro_batches_do_not_change_the_update(core, starts):
    cfg, weights = replace(SMALL, rollout_steps=2, lam=1.0, batch_size=7), []
    for micro in (7, 3):
        trainer = GNNTrainer(core, cfg, 0, CPU, micro_batch=micro)
        optimizer = trainer.make_optimizer()
        for _ in range(3):
            trainer.train_batch(optimizer, starts['train'][:7], 1, None)
        weights.append(torch.cat([p.detach().ravel() for p in trainer.model.parameters()]))
    torch.testing.assert_close(*weights, rtol=1e-3, atol=1e-5)


def test_gnn_actually_learns(core, starts):
    """Na kilku próbkach strata musi spaść wyraźnie poniżej poziomu persistence."""
    trainer = GNNTrainer(core, replace(SMALL, hidden=16, lr=1e-2), 0, CPU)
    optimizer, batch = trainer.make_optimizer(), starts['train'][:4]
    losses = [float(trainer.train_batch(optimizer, batch, 1, None)[0]) for _ in range(60)]
    assert losses[-1] < 0.5 * losses[0]


def test_selection_score_near_one_for_persistence(core, starts):
    s = starts['train']
    pred = persistence(core, s, SELECTION_HORIZONS_HOURS)
    score, per_var = selection_score(core, s, pred, SELECTION_HORIZONS_HOURS)
    assert 0.6 < score < 1.4 and per_var.shape == (2, 4)


def test_lstm_untrained_is_persistence_and_trains(core, starts, tmp_path):
    trainer = LSTMTrainer(core, LSTMConfig(hidden=16, layers=1, batch_size=4), 0, CPU)
    np.testing.assert_allclose(
        trainer.predict(starts['eval']), persistence(core, starts['eval']), rtol=1e-6)
    info = common.fit(trainer, starts, replace(PROFILE, epochs=3), 0, tmp_path)
    assert np.isfinite(info['best_val_score'])


def test_xgboost_fit_resume_predict(core, starts, tmp_path):
    first = XGBoostTrainer(core, XGBConfig(max_depth=2), 0)
    first.fit(starts, PROFILE, tmp_path)
    pred = first.predict(starts['eval'])
    assert len(evaluate(core, starts['eval'], pred)) == 96
    (tmp_path / 'models' / 'u10_6h.ubj').unlink()
    again = XGBoostTrainer(core, XGBConfig(max_depth=2), 0)
    again.fit(starts, PROFILE, tmp_path)
    np.testing.assert_allclose(again.predict(starts['eval']), pred, rtol=1e-5)
    header = (tmp_path / 'history.csv').read_text().splitlines()[0]
    assert json.dumps(header) == json.dumps('var,horizon_h,round,train_rmse,val_rmse')
