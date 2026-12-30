"""Lokalny mikro-wycinek (3 x 10 dni) do profilu smoke.

    python -m scripts.download_local_sample

Przy kroku 3h przez łącze przechodzi ok. 2.7 GB, na dysku zostaje kilkanaście MB:
źródło przechowuje cały glob w jednym obiekcie, a my wycinamy z niego 37 x 85 punktów.
"""

import argparse

from config import DATASETS, STEP_HOURS, resolve_environment
from src.pipeline.download import build_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--step-hours', type=int, default=STEP_HOURS)
    parser.add_argument('--force', action='store_true', help='pobierz wszystko od nowa')
    args = parser.parse_args()
    build_dataset(
        resolve_environment('local'), DATASETS['sample'], args.step_hours, force=args.force,
    )


if __name__ == '__main__':
    main()
