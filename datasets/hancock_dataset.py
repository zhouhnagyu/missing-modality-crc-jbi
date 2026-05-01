from pathlib import Path

from .base_dataset import MultimodalCRCDataset


class HancockDataset(MultimodalCRCDataset):
    """Hancock cohort dataset. Modalities: path, rna, clin."""

    def __init__(self, data_dir: Path, sample_ids: list[str] | None = None) -> None:
        super().__init__(
            cohort="hancock",
            data_dir=data_dir,
            modalities=["path", "rna", "clin"],
            sample_ids=sample_ids,
        )

