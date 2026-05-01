from pathlib import Path

from .base_dataset import MultimodalCRCDataset


class SurGenDataset(MultimodalCRCDataset):
    """SurGen cohort dataset.

    SurGen is treated as an external CRC cohort centered on WSI-linked
    survival and biomarker labels. Clinical features are optional and can be
    added later in the processed payload without changing the dataset wrapper.
    """

    def __init__(self, data_dir: Path, sample_ids: list[str] | None = None) -> None:
        super().__init__(
            cohort="surgen",
            data_dir=data_dir,
            modalities=["path"],
            sample_ids=sample_ids,
        )

