"""Evaluate the trained ensemble on SurGen."""
import sys
from pathlib import Path

from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate import _evaluate_cohort


def main() -> None:
    config = OmegaConf.load("configs/default.yaml")
    _evaluate_cohort("surgen", config, Path(config.output_dir))


if __name__ == "__main__":
    main()

