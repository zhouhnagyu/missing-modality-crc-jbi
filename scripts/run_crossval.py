"""Run 5-fold cross-validation on the training cohort."""
import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train import train_fold

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    config = OmegaConf.load(args.config)
    train_cohort = str(config.data.cohorts.train)
    results = []
    for fold in range(int(config.data.cv_folds)):
        logger.info("Running fold %d", fold)
        metrics = train_fold(fold, config)
        metrics["fold"] = fold
        results.append(metrics)

    df = pd.DataFrame(results)
    output_dir = Path("evaluation/results")
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / f"{train_cohort}_crossval.csv", index=False)
    summary = df.mean(numeric_only=True).to_dict()
    (output_dir / f"{train_cohort}_crossval_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

