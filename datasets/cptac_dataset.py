from pathlib import Path

from .base_dataset import MultimodalCRCDataset


class CPTACDataset(MultimodalCRCDataset):
    """CPTAC-CRC cohort dataset. Modalities: path, rna, prot, clin."""

    def __init__(self, data_dir: Path, sample_ids: list[str] | None = None) -> None:
        super().__init__(
            cohort="cptac",
            data_dir=data_dir,
            modalities=["path", "rna", "prot", "clin"],
            sample_ids=sample_ids,
        )

