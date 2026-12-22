"""Unit tests for aionoscope-fsm determinism, split isolation, and counterfactual invariants."""

from __future__ import annotations

import numpy as np

from aionoscope_fsm import (
    ARCHETYPES,
    HELD_OUT_COMBOS,
    VOCAB_SIZE,
    build_dataset,
    extract_fsm_slots,
    repermute_dataset_vocab,
    score_slot_extraction,
    verbalize_state,
    verify_counterfactual_hashes,
)


def _small_dataset(seed: int = 42):
    return build_dataset(
        seed=seed,
        n_u_events=80,
        n_u_text=40,
        n_align=40,
        n_val=20,
        n_test_per_arch=4,
        n_cf_per_suite=10,
        n_comp_per_combo=1,
        n_qa=20,
    )


def test_deterministic_generation_and_counterfactual_hashes() -> None:
    ds1 = _small_dataset(seed=42)
    ds2 = _small_dataset(seed=42)

    assert len(ds1.u_events_a) == 80
    assert len(ds1.p_test_core) == 4 * len(ARCHETYPES)
    assert np.array_equal(ds1.u_events_a[0].event_ids, ds2.u_events_a[0].event_ids)
    assert np.allclose(ds1.u_events_a[0].dt_ms, ds2.u_events_a[0].dt_ms)

    for pairs in (ds1.cf_unigram, ds1.cf_bigram, ds1.cf_dt_shape):
        assert len(pairs) > 0
        verify_counterfactual_hashes(pairs)


def test_held_out_compositional_isolation() -> None:
    ds = _small_dataset(seed=7)

    for ep in ds.u_events_a + ds.p_align + ds.p_val + ds.p_test_core:
        combo = (ARCHETYPES.index(ep.state.archetype), ep.state.timing_tier, ep.state.recovery_mode)
        assert combo not in HELD_OUT_COMBOS

    for ep in ds.p_test_comp:
        combo = (ARCHETYPES.index(ep.state.archetype), ep.state.timing_tier, ep.state.recovery_mode)
        assert combo in HELD_OUT_COMBOS


def test_vocab_repermutation_and_verbalizer_roundtrip() -> None:
    ds = _small_dataset(seed=13)
    ds_b = repermute_dataset_vocab(ds, perm_b_seed=999)
    assert ds_b.vocab_perm.shape == (VOCAB_SIZE,)
    assert not np.array_equal(ds.vocab_perm, ds_b.vocab_perm)
    assert np.allclose(ds.u_events_a[0].dt_ms, ds_b.u_events_a[0].dt_ms)

    state = ds.p_test_core[0].state
    text = verbalize_state(state, style="protocol_eng", variant_idx=0)
    slots = extract_fsm_slots(text)
    assert slots["archetype"] == state.archetype
    scores = score_slot_extraction(text, state)
    assert scores["archetype_acc"] == 1.0
    assert scores["composite_slot_f1"] > 0.5
