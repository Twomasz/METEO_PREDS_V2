"""Zbiera ukończone biegi do tabel (CSV, Markdown, LaTeX) i wykresów.

    python -m src.summarize --profile thesis
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from config import CORE_VARS, REPORT_UNITS, STEP_HOURS, resolve_environment


def load_runs(results_dir: Path, profile: str, step_hours: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics, histories = [], []
    for path in sorted(results_dir.glob('*/metrics.json')):
        run = json.loads(path.read_text(encoding='utf-8'))
        if run['profile'] != profile or run['step_hours'] != step_hours:
            continue
        label = f'{run["model"]}:{run["variant"]}'
        ids = {'run': label, 'seed': run['seed'], 'dataset': run['dataset'],
               'eval_split': run['eval_split'], 'n_eval_starts': run['n_eval_starts']}
        metrics.append(pd.DataFrame(run['metrics']).assign(**ids))
        history = path.with_name('history.csv')
        if history.exists() and run['model'] in ('lstm', 'gnn'):
            histories.append(pd.read_csv(history).assign(run=label, seed=run['seed']))
    if not metrics:
        raise SystemExit(f'Brak ukończonych biegów {profile}/{step_hours}h w {results_dir}.')
    table = pd.concat(metrics, ignore_index=True)
    for key in ('dataset', 'eval_split', 'n_eval_starts'):
        if table[key].nunique() > 1:
            raise SystemExit(f'Biegi nieporównywalne: różne {key}: {table[key].unique()}.')
    return table, pd.concat(histories, ignore_index=True) if histories else pd.DataFrame()


def aggregate(table: pd.DataFrame) -> pd.DataFrame:
    """Średnia i odchylenie po seedach. Dla jednego biegu std jest puste."""
    values = ['rmse', 'mae', 'bias', 'skill_vs_persistence', 'skill_vs_diurnal']
    agg = table.groupby(['run', 'city', 'var', 'unit', 'horizon_h'])[values].agg(['mean', 'std'])
    agg.columns = [f'{a}_{b}' for a, b in agg.columns]
    counts = table.groupby(['run', 'city', 'var', 'unit', 'horizon_h']).size().rename('n_runs')
    return agg.join(counts).reset_index()


def rmse_table(agg: pd.DataFrame, plus_minus: str) -> pd.DataFrame:
    """Wiersze = modele, kolumny = zmienna i horyzont, komórki = średnia ± std."""
    part = agg[agg.city == 'all'].copy()
    part['cell'] = [
        f'{m:.2f}' if pd.isna(s) else f'{m:.2f}{plus_minus}{s:.2f}'
        for m, s in zip(part.rmse_mean, part.rmse_std)
    ]
    wide = part.pivot(index='run', columns=['var', 'horizon_h'], values='cell')
    horizons = sorted(part.horizon_h.unique())
    wide = wide[[(v, h) for v in CORE_VARS for h in horizons]]
    order = part.groupby('run').skill_vs_persistence_mean.mean().sort_values().index
    return wide.loc[order]


def to_markdown(wide: pd.DataFrame) -> str:
    head = ['model'] + [f'{v} +{h}h [{REPORT_UNITS[v][0]}]' for v, h in wide.columns]
    lines = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    lines += ['| ' + ' | '.join([str(i), *row]) + ' |' for i, row in zip(wide.index, wide.values)]
    return '\n'.join(lines) + '\n'


def to_latex(wide: pd.DataFrame) -> str:
    """Jedna tabela na zmienną, inaczej 16 kolumn nie mieści się na stronie."""
    out = []
    for var in CORE_VARS:
        sub = wide[var]
        head = ' & '.join(['Model'] + [f'+{h}\\,h' for h in sub.columns])
        rows = [' & '.join([str(i).replace('_', '\\_'), *(f'${c}$' for c in r)]) + r' \\'
                for i, r in zip(sub.index, sub.values)]
        out += [f'% {var} [{REPORT_UNITS[var][0]}]',
                f'\\begin{{tabular}}{{l{"r" * sub.shape[1]}}}', r'\hline', head + r' \\', r'\hline',
                *rows, r'\hline', r'\end{tabular}', '']
    return '\n'.join(out)


def _grid(title: str):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    fig.suptitle(title)
    return fig, axes.ravel()


def plot_horizons(agg: pd.DataFrame, path: Path) -> None:
    fig, axes = _grid('RMSE na 5 miastach w funkcji horyzontu')
    for ax, var in zip(axes, CORE_VARS):
        for run, g in agg[(agg.city == 'all') & (agg['var'] == var)].groupby('run'):
            g = g.sort_values('horizon_h')
            style = '--' if run.startswith('persistence') else '-'
            ax.errorbar(g.horizon_h, g.rmse_mean, yerr=g.rmse_std.fillna(0), marker='o', ms=4,
                        capsize=2, ls=style, label=run)
        ax.set(title=var, xlabel='horyzont [h]', ylabel=f'RMSE [{REPORT_UNITS[var][0]}]',
               xticks=sorted(agg.horizon_h.unique()), ylim=(0, None))
        ax.grid(alpha=0.3)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncols=3)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_history(history: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for run, g in history.groupby('run'):
        for ax, col in zip(axes, ('train_loss_step1', 'val_score')):
            stats = g.groupby('epoch')[col].agg(['mean', 'min', 'max'])
            line, = ax.plot(stats.index, stats['mean'], label=run)
            ax.fill_between(stats.index, stats['min'], stats['max'], alpha=0.15,
                            color=line.get_color())
    axes[0].set(title='Strata treningowa pierwszego kroku', xlabel='epoka', yscale='log')
    axes[1].set(title='Walidacja: znormalizowane RMSE 5 miast (+3h, +6h)', xlabel='epoka')
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncols=3)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--profile', default='thesis')
    p.add_argument('--step-hours', type=int, default=STEP_HOURS)
    p.add_argument('--env', choices=['auto', 'local', 'colab'])
    args = p.parse_args()
    results = resolve_environment(args.env).results_dir
    out = results / f'summary_{args.profile}_{args.step_hours}h'
    out.mkdir(parents=True, exist_ok=True)

    table, history = load_runs(results, args.profile, args.step_hours)
    agg = aggregate(table)
    agg.to_csv(out / 'metrics_all.csv', index=False)
    markdown = to_markdown(rmse_table(agg, ' ± '))
    (out / 'rmse.md').write_text(markdown, encoding='utf-8')
    (out / 'rmse.tex').write_text(to_latex(rmse_table(agg, r' \pm ')), encoding='utf-8')
    plot_horizons(agg, out / 'rmse_vs_horizon.png')
    if len(history):
        history.to_csv(out / 'history_all.csv', index=False)
        plot_history(history, out / 'convergence.png')
    print(markdown)
    print(f'Zapisano w {out}')


if __name__ == '__main__':
    main()
