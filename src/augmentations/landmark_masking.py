import torch


class LandmarkMasking:
    """Mask the same x/y landmark pairs throughout a single video."""

    def __init__(self, percentage, generator=None):
        if not 0 <= percentage <= 100:
            raise ValueError("Landmark masking percentage must be between 0 and 100")
        self.percentage = percentage
        self.generator = generator

    def __call__(self, tensor):
        num_landmarks = tensor.size(1)
        num_to_mask = int(num_landmarks * self.percentage / 100 + 0.5)
        if num_to_mask == 0:
            return tensor

        indices = torch.randperm(num_landmarks, generator=self.generator)[:num_to_mask]
        masked = tensor.clone()
        masked[:, indices, :] = 0
        return masked
