"""Wspólny punkt wejścia wszystkich eksperymentów.

    python -m src.run_experiment --profile smoke
    python -m src.run_experiment --profile thesis --suite benchmark --estimate
    python -m src.run_experiment --profile thesis --suite benchmark
    python -m src.run_experiment --profile dev --models gnn:1step --lr 5e-4 --hidden 128

Każdy bieg ma katalog `{profil}_{krok}h_{model}_{wariant}_seed{seed}`. Ukończone biegi są
pomijane, a przerwane wznawiane, więc po zerwaniu sesji wystarczy powtórzyć polecenie.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from config import (
    DATASETS,
    GNN_VARIANTS,
    HORIZONS_HOURS,
    PROFILES,
    REPORT_UNITS,
    STEP_HOURS,
    SUITES,
    LSTMConfig,
    Profile,
    XGBConfig,
    resolve_environment,
)
from src.evaluation.metrics import city_truth, diurnal_persistence, evaluate, persistence
from src.pipeline.core import ERA5DataCore
from src.pipeline.windows import split_starts
from src.training.common import estimate_seconds, fit, pick_device, write_json
from src.training.train_gnn import GNNTrainer
from src.training.train_lstm import LSTMTrainer
from src.training.train_xgboost import XGBoostTrainer

BASELINES = {'last': persistence, 'diurnal': diurnal_persistence}
# argument CLI -> pole konfiguracji modelu
OVERRIDES = {'lr': 'lr', 'hidden': 'hidden', 'layers': 'layers', 'batch_size': 'batch_size',
             'graph': 'graph_mode', 'rollout_steps': 'rollout_steps', 'lam': 'lam'}


@dataclass(frozen=True)
class Run:
    model: str
    variant: str
    seed: int | None
    cfg: Any = None

    def name(self, profile: Profile, step_hours: int) -> str:
        seed = '' if self.seed is None else f'_seed{self.seed}'
        return f'{profile.name}_{step_hours}h_{self.model}_{self.variant}{seed}'


def _apply_overrides(cfg, overrides: dict[str, Any]) -> tuple[Any, str]:
    """Podmienia pola, które dany model ma; dopisek trafia do nazwy biegu."""
    used = {k: v for k, v in overrides.items() if hasattr(cfg, OVERRIDES[k])}
    tag = ''.join(f'_{k.replace("_", "")}{v:g}' if isinstance(v, (int, float))
                  else f'_{k}{v}' for k, v in used.items())
    return replace(cfg, **{OVERRIDES[k]: v for k, v in used.items()}), tag


def plan_runs(items, profile: Profile, seeds, overrides: dict[str, Any]) -> list[Run]:
    runs: list[Run] = []
    for item in items:
        model, _, variant = item.partition(':')
        if model == 'persistence':
            runs += [Run(model, name, None) for name in BASELINES]
        elif model == 'xgboost':  # jeden seed: bieg jest długi, a losowość niewielka
            runs.append(Run(model, 'direct', seeds[0], XGBConfig()))
        elif model == 'lstm':
            cfg, tag = _apply_overrides(LSTMConfig(), overrides)
            runs += [Run(model, 'node' + tag, s, cfg) for s in seeds]
        elif model == 'gnn':
            variant = variant or '1step'
            if variant not in GNN_VARIANTS:
                raise SystemExit(f'Nieznany wariant GNN {variant!r}: {sorted(GNN_VARIANTS)}')
            cfg, tag = _apply_overrides(GNN_VARIANTS[variant], overrides)
            if cfg.rollout_steps > 1 and cfg.lam_warmup_epochs >= profile.epochs:
                raise SystemExit(
                    f'{variant}: rozgrzewka ({cfg.lam_warmup_epochs} epok) trwa cały trening '
                    f'({profile.epochs}), więc bieg byłby identyczny z 1step.')
            runs += [Run(model, variant + tag, s, cfg) for s in seeds]
        else:
            raise SystemExit(f'Nieznany model {model!r}: persistence, xgboost, lstm, gnn[:wariant]')
    return list(dict.fromkeys(runs))


def make_trainer(run: Run, core: ERA5DataCore, device: torch.device, micro_batch=None):
    if run.model == 'xgboost':
        return XGBoostTrainer(core, run.cfg, run.seed)
    if run.model == 'lstm':
        return LSTMTrainer(core, run.cfg, run.seed, device)
    return GNNTrainer(core, run.cfg, run.seed, device, micro_batch)


def _prepare_run_dir(run_dir: Path, signature: dict, force: bool) -> bool:
    """Zwraca True, gdy bieg jest już ukończony z identyczną konfiguracją."""
    config_path = run_dir / 'config.json'
    if force:
        shutil.rmtree(run_dir, ignore_errors=True)
    if config_path.exists():
        if json.loads(config_path.read_text(encoding='utf-8')) != signature:
            raise SystemExit(
                f'{run_dir} powstał z inną konfiguracją. Użyj --force, aby go nadpisać, '
                'albo --tag, aby zapisać nowy bieg obok.'
            )
        return (run_dir / 'metrics.json').exists()
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(config_path, signature)
    return False


def execute(run: Run, core, starts, profile: Profile, run_dir: Path, device, signature,
            micro_batch=None) -> None:
    info: dict[str, Any] = {}
    if run.model == 'persistence':
        pred = BASELINES[run.variant](core, starts['eval'])
    else:
        trainer = make_trainer(run, core, device, micro_batch)
        if run.model == 'xgboost':
            info = trainer.fit(starts, profile, run_dir)
        else:
            info = fit(trainer, starts, profile, run.seed, run_dir)
        pred = trainer.predict(starts['eval'])

    rows = evaluate(core, starts['eval'], pred)
    np.savez_compressed(
        run_dir / 'predictions.npz',
        pred=pred.astype('float32'),
        truth=city_truth(core, starts['eval']).astype('float32'),
        start_time=core.times[starts['eval']],
        horizons_h=np.array(HORIZONS_HOURS),
        cities=np.array([p.key for p in core.city_points]),
        variables=np.array(core.variables),
    )
    # metrics.json na samym końcu: jego obecność oznacza ukończony bieg.
    write_json(run_dir / 'metrics.json', {
        'profile': profile.name, 'model': run.model, 'variant': run.variant, 'seed': run.seed,
        'step_hours': core.step_hours, 'dataset': core.spec.name,
        'eval_split': profile.eval_split, 'n_eval_starts': len(starts['eval']),
        'units': {v: REPORT_UNITS[v][0] for v in core.variables},
        'training': info, 'config': signature, 'metrics': rows,
    })
    (run_dir / 'last.pt').unlink(missing_ok=True)

    brief = ' | '.join(
        f'{r["var"]} {r["rmse"]:.2f} {r["unit"]} ({r["skill_vs_persistence"]:+.0%})'
        for r in rows if r['city'] == 'all' and r['horizon_h'] == HORIZONS_HOURS[0])
    print(f'  RMSE +{HORIZONS_HOURS[0]}h (skill vs persistence): {brief}')


def print_estimate(runs: list[Run], core, starts, profile: Profile, device,
                   micro_batch=None) -> None:
    """Mierzy każdą konfigurację raz i mnoży przez liczbę seedów."""
    print(f'\nSzacowanie na {device} (górna granica: bez early stoppingu)')
    total = 0.0
    groups: dict[tuple, list[Run]] = {}
    for run in runs:
        if run.model != 'persistence':
            groups.setdefault((run.model, run.variant), []).append(run)
    for (model, variant), group in groups.items():
        trainer = make_trainer(group[0], core, device, micro_batch)
        est = (trainer.estimate(starts, profile) if model == 'xgboost'
               else estimate_seconds(trainer, starts, profile))
        subtotal = est['total_s'] * len(group)
        total += subtotal
        extra = f' | epoka {est["epoch_s"]:.0f}s' if 'epoch_s' in est else ''
        extra += f' | pamięć GPU {est["peak_gb"]:.1f} GB' if 'peak_gb' in est else ''
        print(f'  {model}:{variant:24s} {len(group)} x {est["total_s"] / 60:6.1f} min '
              f'= {subtotal / 3600:5.2f} h{extra}', flush=True)
        del trainer
        gc.collect()
    print(f'  RAZEM: {total / 3600:.2f} h')


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--profile', required=True, choices=sorted(PROFILES))
    p.add_argument('--suite', choices=sorted(SUITES), help='zestaw biegów (domyślnie smoke/benchmark)')
    p.add_argument('--models', nargs='+', help='np. persistence xgboost lstm gnn:1step')
    p.add_argument('--env', choices=['auto', 'local', 'colab'])
    p.add_argument('--dataset', choices=sorted(DATASETS))
    p.add_argument('--step-hours', type=int, default=STEP_HOURS)
    p.add_argument('--device', default='auto')
    p.add_argument('--seeds', type=int, nargs='+')
    p.add_argument('--epochs', type=int)
    p.add_argument('--samples-per-epoch', type=int)
    p.add_argument('--tag', default='', help='dopisek do nazwy biegu')
    p.add_argument('--force', action='store_true', help='nadpisz istniejące biegi')
    p.add_argument('--estimate', action='store_true', help='tylko oszacuj czas')
    p.add_argument('--lr', type=float)
    p.add_argument('--hidden', type=int)
    p.add_argument('--layers', type=int)
    p.add_argument('--batch-size', type=int)
    p.add_argument('--micro-batch', type=int,
                   help='GNN: próbek naraz w pamięci (akumulacja gradientu, wynik bez zmian)')
    p.add_argument('--graph', help='tryb grafu dla wszystkich wariantów GNN')
    p.add_argument('--rollout-steps', type=int)
    p.add_argument('--lam', type=float)
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    env = resolve_environment(args.env)
    profile = PROFILES[args.profile]
    changes = {k: v for k, v in (('epochs', args.epochs),
                                 ('samples_per_epoch', args.samples_per_epoch)) if v is not None}
    profile = replace(profile, **changes)
    spec = DATASETS[args.dataset or env.default_dataset]
    device = pick_device(args.device)
    seeds = tuple(args.seeds or profile.seeds)
    items = args.models or SUITES[args.suite or ('smoke' if profile.name == 'smoke' else 'benchmark')]
    overrides = {k: getattr(args, k) for k in OVERRIDES if getattr(args, k) is not None}
    runs = plan_runs(items, profile, seeds, overrides)
    if args.tag:
        runs = [replace(r, variant=f'{r.variant}_{args.tag}') if r.model != 'persistence' else r
                for r in runs]

    print(f'Środowisko {env.mode} | profil {profile.name} | zbiór {spec.name} | '
          f'krok {args.step_hours}h | {device}')
    t0 = time.perf_counter()
    core = ERA5DataCore.from_environment(env, spec, args.step_hours)
    starts = split_starts(core, profile)
    print(f'Dane w {time.perf_counter() - t0:.1f}s | stany {core.states.shape} | starty: '
          + ', '.join(f'{k}={len(v)}' for k, v in starts.items()))

    if args.estimate:
        print_estimate(runs, core, starts, profile, device, args.micro_batch)
        return

    for i, run in enumerate(runs, start=1):
        name = run.name(profile, core.step_hours)
        run_dir = env.results_dir / name
        signature = json.loads(json.dumps({  # przez JSON, żeby krotki porównywały się jak listy
            'profile': asdict(profile), 'dataset': asdict(spec), 'step_hours': core.step_hours,
            'model': run.model, 'variant': run.variant, 'seed': run.seed,
            'model_config': asdict(run.cfg) if run.cfg else None,
        }))
        print(f'\n[{i}/{len(runs)}] {name}', flush=True)
        if _prepare_run_dir(run_dir, signature, args.force):
            print('  ukończony wcześniej, pomijam')
            continue
        execute(run, core, starts, profile, run_dir, device, signature, args.micro_batch)
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    print(f'\nWyniki: {env.results_dir}')


if __name__ == '__main__':
    main()
