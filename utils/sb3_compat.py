"""
Compatibility patches for Stable-Baselines3 contrib components.
"""

import torch as th
from sb3_contrib.common.maskable.distributions import MaskableCategorical, MaybeMasks
from torch.distributions.utils import logits_to_probs


_MASKABLE_CATEGORICAL_SIMPLEX_PATCH_APPLIED = False


def is_maskable_categorical_simplex_patch_applied() -> bool:
    """Return whether the local MaskableCategorical Simplex patch is active."""
    return bool(
        getattr(
            MaskableCategorical.apply_masking,
            "_building_sunlight_simplex_patch",
            False,
        )
    )


def apply_maskable_categorical_simplex_patch() -> bool:
    """Patch sb3-contrib masking to avoid stale cached probs on reinitialization."""
    global _MASKABLE_CATEGORICAL_SIMPLEX_PATCH_APPLIED

    if _MASKABLE_CATEGORICAL_SIMPLEX_PATCH_APPLIED:
        return False
    if is_maskable_categorical_simplex_patch_applied():
        _MASKABLE_CATEGORICAL_SIMPLEX_PATCH_APPLIED = True
        return False

    def _patched_apply_masking(
        self: MaskableCategorical,
        masks: MaybeMasks,
    ) -> None:
        if masks is not None:
            device = self.logits.device
            self.masks = th.as_tensor(masks, dtype=th.bool, device=device).reshape(
                self.logits.shape
            )
            huge_neg = th.tensor(-1e8, dtype=self.logits.dtype, device=device)
            logits = th.where(self.masks, self._original_logits, huge_neg)
        else:
            self.masks = None
            logits = self._original_logits

        # Torch's Categorical may reuse a stale cached `probs` tensor when the
        # distribution is reinitialized in-place. Clear it before rebuilding so
        # very large masked action spaces remain numerically valid.
        self.__dict__.pop("probs", None)
        super(MaskableCategorical, self).__init__(logits=logits)
        self.probs = logits_to_probs(self.logits)

    setattr(
        _patched_apply_masking,
        "_building_sunlight_simplex_patch",
        True,
    )
    MaskableCategorical.apply_masking = _patched_apply_masking
    _MASKABLE_CATEGORICAL_SIMPLEX_PATCH_APPLIED = True
    return True


def ensure_maskable_categorical_simplex_patch() -> None:
    """Apply the local patch and fail fast if the training process is unprotected."""
    apply_maskable_categorical_simplex_patch()
    if not is_maskable_categorical_simplex_patch_applied():
        raise RuntimeError(
            "MaskableCategorical Simplex patch is not active; aborting before "
            "running long MaskablePPO jobs without the compatibility fix."
        )


__all__ = [
    "apply_maskable_categorical_simplex_patch",
    "ensure_maskable_categorical_simplex_patch",
    "is_maskable_categorical_simplex_patch_applied",
]
