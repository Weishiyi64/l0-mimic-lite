"""Training semantics for the three published L0 V5 experiment variants.

Task configs select the variant explicitly: the default flat task selects
"original". Library callers without a variant keep the corrected AMP fallback.
Changing a historical variant changes the experiment it is meant to reproduce.
"""

from dataclasses import dataclass
from typing import Literal

AmpVariant = Literal["original", "c2", "c2_amp_fixed"]


@dataclass(frozen=True)
class AmpTrainingSemantics:
    normalize_initial_observations: bool
    pre_reset_transitions: bool
    policy_minibatch_normalization: bool
    export_leaves_actor_in_eval: bool


_VARIANTS = {
    "original": AmpTrainingSemantics(
        normalize_initial_observations=False, pre_reset_transitions=False,
        policy_minibatch_normalization=True, export_leaves_actor_in_eval=True,
    ),
    "c2": AmpTrainingSemantics(
        normalize_initial_observations=True, pre_reset_transitions=False,
        policy_minibatch_normalization=True, export_leaves_actor_in_eval=False,
    ),
    "c2_amp_fixed": AmpTrainingSemantics(
        normalize_initial_observations=True, pre_reset_transitions=True,
        policy_minibatch_normalization=False, export_leaves_actor_in_eval=False,
    ),
}


def amp_training_semantics(variant: str = "c2_amp_fixed") -> AmpTrainingSemantics:
    try:
        return _VARIANTS[variant]
    except KeyError:
        raise ValueError(f"Unknown AMP variant {variant!r}; expected one of {tuple(_VARIANTS)}") from None
