"""Aionoscope-FSM: Deterministic timed stochastic automaton benchmark for event-stream SSL.

Zero external dependencies beyond NumPy and Python stdlib.
"""

from .generator import (
    ARCHETYPES,
    HELD_OUT_COMBOS,
    NUM_ATTRS,
    NUM_ROLES,
    RECOVERY_MODES,
    TARGETS,
    TIMING_TIERS,
    VOCAB_SIZE,
    AionoscopeFSMDataset,
    CounterfactualPair,
    EventEpisode,
    LatentState,
    build_dataset,
    canonicalize_roles,
    make_vocab_permutation,
    observe_multi_observer_view,
    repermute_dataset_vocab,
    simulate_episode,
    verify_counterfactual_hashes,
)
from .verbalizer import (
    SEEN_STYLES,
    UNSEEN_STYLES,
    extract_fsm_slots,
    score_slot_extraction,
    verbalize_counterfactual,
    verbalize_state,
)

__all__ = [
    "ARCHETYPES",
    "HELD_OUT_COMBOS",
    "NUM_ATTRS",
    "NUM_ROLES",
    "RECOVERY_MODES",
    "SEEN_STYLES",
    "TARGETS",
    "TIMING_TIERS",
    "UNSEEN_STYLES",
    "VOCAB_SIZE",
    "AionoscopeFSMDataset",
    "CounterfactualPair",
    "EventEpisode",
    "LatentState",
    "build_dataset",
    "canonicalize_roles",
    "extract_fsm_slots",
    "make_vocab_permutation",
    "observe_multi_observer_view",
    "repermute_dataset_vocab",
    "score_slot_extraction",
    "simulate_episode",
    "verbalize_counterfactual",
    "verbalize_state",
    "verify_counterfactual_hashes",
]
