"""Pełny zbiór 2018-2022 na Google Drive. Uruchamiany raz, na sesji CPU w Colabie.

    python -m scripts.download_full_drive

Transfer z GCP: ok. 163 GB przy kroku 3h (ok. 489 GB przy 1h). Na Drive trafiają części
miesięczne, skalery i jedno archiwum .tar. Po zerwaniu sesji uruchom to samo polecenie:
gotowe miesiące zostaną pominięte.
"""

import argparse

from config import DATASETS, STEP_HOURS, resolve_environment
from src.pipeline.download import build_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--step-hours', type=int, default=STEP_HOURS)
    parser.add_argument('--force', action='store_true', help='pobierz wszystko od nowa')
    parser.add_argument('--env', default=None, choices=['auto', 'local', 'colab'])
    args = parser.parse_args()
    env = resolve_environment(args.env)
    if env.mode == 'colab' and not env.storage_dir.parents[1].exists():
        raise SystemExit(
            f'Brak {env.storage_dir.parents[1]}. Zamontuj Drive i utwórz ten katalog '
            '(albo ustaw MASTERS_DRIVE_DIR).'
        )
    build_dataset(env, DATASETS['core_4var'], args.step_hours, force=args.force)


if __name__ == '__main__':
    main()
