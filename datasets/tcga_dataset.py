from pathlib import Path

from .base_dataset import MultimodalCRCDataset


class TCGADataset(MultimodalCRCDataset):
    """TCGA-COAD/READ cohort dataset. Modalities: path, rna, clin."""

    def __init__(self, data_dir: Path, sample_ids: list[str] | None = None) -> None:
        super().__init__(
            cohort="tcga",
            data_dir=data_dir,
            modalities=["path", "rna", "clin"],
            sample_ids=sample_ids,
        )

