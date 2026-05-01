import torch


class MissingMaskGenerator:
    """Generate modality availability masks for training.

    Strategies:
        'full': all modalities available
        'random': drop each modality independently with probability drop_rate
        'structured': sample from clinically realistic missing patterns
        'curriculum': start full, gradually increase missing rate

    Never drops ALL modalities; at least one always remains.

    Args:
        strategy: Masking strategy name
        num_modalities: Number of modalities (4)
        drop_rate: Drop probability for 'random' strategy
        warmup_epochs: Full-modality warmup for 'curriculum'
        max_drop_rate: Maximum drop rate for 'curriculum'
    """

    STRUCTURED_PATTERNS = [
        ([1, 0, 0, 1], 0.30),  # path + clin
        ([1, 1, 0, 1], 0.25),  # path + rna + clin
        ([1, 1, 1, 1], 0.20),  # full
        ([1, 0, 0, 0], 0.15),  # path only
        ([0, 1, 0, 1], 0.10),  # rna + clin
    ]

    def __init__(self, strategy: str = "structured", num_modalities: int = 4,
                 drop_rate: float = 0.3, warmup_epochs: int = 5,
                 max_drop_rate: float = 0.7) -> None:
        if strategy not in {"full", "random", "structured", "curriculum"}:
            raise ValueError(f"Unsupported mask strategy: {strategy}")
        self.strategy = strategy
        self.num_modalities = num_modalities
        self.drop_rate = drop_rate
        self.warmup_epochs = warmup_epochs
        self.max_drop_rate = max_drop_rate

    def __call__(self, batch_size: int, epoch: int = 0) -> torch.Tensor:
        """Generate mask of shape (batch_size, num_modalities)."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        if self.strategy == "full":
            return torch.ones(batch_size, self.num_modalities, dtype=torch.float32)

        if self.strategy == "structured":
            patterns = torch.tensor(
                [pattern for pattern, _ in self.STRUCTURED_PATTERNS],
                dtype=torch.float32,
            )
            weights = torch.tensor(
                [weight for _, weight in self.STRUCTURED_PATTERNS],
                dtype=torch.float32,
            )
            indices = torch.multinomial(weights, batch_size, replacement=True)
            return patterns[indices]

        drop_rate = self.drop_rate
        if self.strategy == "curriculum":
            if epoch < self.warmup_epochs:
                return torch.ones(batch_size, self.num_modalities, dtype=torch.float32)
            progress = max(epoch - self.warmup_epochs + 1, 0)
            horizon = max(self.warmup_epochs, 1)
            drop_rate = min(self.max_drop_rate, self.max_drop_rate * progress / horizon)

        mask = (torch.rand(batch_size, self.num_modalities) > drop_rate).float()
        empty_rows = mask.sum(dim=1) == 0
        if empty_rows.any():
            rescue = torch.randint(
                low=0,
                high=self.num_modalities,
                size=(int(empty_rows.sum().item()),),
            )
            mask[empty_rows] = 0.0
            mask[empty_rows, rescue] = 1.0
        return mask

