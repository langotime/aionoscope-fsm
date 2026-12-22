"""Deterministic timed stochastic protocol/observability automaton generator (Aionoscope-FSM).

Design invariants enforced mechanically:
  1. Strictly ``saw_text: false`` event representation: opaque integer IDs ``k in [0, 23]``
     mapped through an external random bijection ``pi`` (never exposed as strings), continuous
     inter-event durations ``dt_ms > 0``, 3 telemetry attributes ``a in R^3`` decoupled from
     ``dt_ms`` (no latency proxy), and canonical first-appearance local entity roles
     ``r in {0, 1, 2, 3}``. No oracle phase marker ``g_i``.
  2. Balanced episode lengths ``L in [18, 26]`` across all 10 archetypes via label-blind
     ambient monitoring events (count independent of elapsed time).
  3. Uniform ``cause_masked`` framing: every archetype (including nominal completion) ends
     with randomized post-incident neutral monitoring ticks and a single uniform ``ep_end``
     token so ``Length-Only`` and ``Last-3-Events`` leak probes stay near chance.
  4. Three hash-verified, physically valid counterfactual suites (coupled observation noise,
     SHA-256 verified AFTER role canonicalization and preprocessing):
       - ``order_unigram_matched``: identical multiset of complete ``(k, dt, a, r)`` tuples.
       - ``order_bigram_matched``: identical tuple multiset AND identical 1st-order
         ``(k_t, k_{t+1})`` bigram transition counts (Eulerian/de Bruijn valid traces).
       - ``dt_shape_only``: bitwise-identical ``(k, a, r)`` sequences, identical length,
         identical total duration, AND identical sorted ``dt_ms`` multiset, differing only
         in interval placement.
  5. Three label-blind / oracle view families:
       - ``multi_obs`` (PRIMARY, strictly label-blind): two observations of one execution
         with uniform random 15% event thinning + independent ``dt``/attribute jitter.
       - ``single_view``: crops of one execution only.
       - ``indep_real`` (ORACLE-VIEW CEILING): two independently simulated executions of the
         exact same latent state ``z``.
  6. 30 held-out compositional ``(archetype, timing_tier, recovery_mode)`` combinations
     physically excluded from all training, alignment, and validation partitions.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace

import numpy as np

VOCAB_SIZE = 24
NUM_ATTRS = 3
NUM_ROLES = 4

# Internal canonical event-type slots before external random permutation pi.
# 0..2: ambient/monitoring events (label-blind prelude/postlude)
# 3..18: protocol/system procedural events
# 19..22: raw terminal outcome codes (all collapsed to 23 = ep_end when cause_masked=True)
# 23: uniform neutral ep_end marker
EV_AMB_0, EV_AMB_1, EV_AMB_2 = 0, 1, 2
EV_INIT = 3
EV_AUTH = 4
EV_MEAS = 5
EV_PREP = 6
EV_EXEC = 7
EV_SYNC = 8
EV_RETRY = 9
EV_BACKOFF = 10
EV_SWITCH_A = 11
EV_SWITCH_B = 12
EV_WAIT = 13
EV_ESCALATE = 14
EV_BRANCH_OK = 15
EV_ROLLBACK = 16
EV_QUEUE = 17
EV_FALLBACK = 18
EV_TERM_OK = 19
EV_TERM_FAIL = 20
EV_TERM_DROP = 21
EV_TERM_ABORT = 22
EV_EP_END = 23

ARCHETYPES: tuple[str, ...] = (
    "clean_straight_through",
    "retry_backoff_recovery",
    "retry_storm_exhaustion",
    "ping_pong_oscillation",
    "silent_timeout_hang",
    "missing_transition_no_ho",
    "downstream_slowdown_cascade",
    "partial_branch_rollback",
    "burst_contention_recovery",
    "premature_early_fallback",
)

TIMING_TIERS: tuple[str, ...] = ("low", "moderate", "severe")
RECOVERY_MODES: tuple[str, ...] = ("recovered", "degraded_persist", "aborted")
TARGETS: tuple[int, ...] = (1, 2)  # ENT1 or ENT2

# Exactly 30 held-out compositional (archetype_idx, timing_tier, recovery_mode) combinations:
# 3 per archetype, balanced across all timing tiers and recovery modes (10 each).
HELD_OUT_COMBOS: frozenset[tuple[int, str, str]] = frozenset(
    (arch_idx, TIMING_TIERS[(arch_idx + k) % 3], RECOVERY_MODES[(arch_idx + 2 * k) % 3])
    for arch_idx in range(len(ARCHETYPES))
    for k in range(3)
)


@dataclass(frozen=True)
class LatentState:
    """Rich procedural latent state z (continuous + discrete factors)."""

    episode_id: str
    archetype_idx: int
    archetype: str
    timing_tier: str  # "low" | "moderate" | "severe"
    recovery_mode: str  # "recovered" | "degraded_persist" | "aborted"
    retry_count: int  # 1..5
    target_entity: int  # 1 (ENT1) or 2 (ENT2)
    severity_scalar: float  # continuous in [0.0, 1.0]
    margin_db: float  # continuous signal/headroom margin in [-15.0, +15.0]
    load_frac: float  # continuous queue/resource load in [0.05, 0.98]
    canonical_key: str  # deduplication key across splits


@dataclass
class EventEpisode:
    """Canonical opaque timed event stream (zero lexical strings)."""

    episode_id: str
    event_ids: np.ndarray  # (L,) int64 in [0, VOCAB_SIZE-1]
    dt_ms: np.ndarray  # (L,) float32 > 0
    attrs: np.ndarray  # (L, 3) float32 [serving_margin, peer_margin, resource_load]
    roles: np.ndarray  # (L,) int64 in [0, NUM_ROLES-1] (first-appearance canonicalized)
    state: LatentState | None = None
    cause_masked: bool = True

    @property
    def length(self) -> int:
        return int(len(self.event_ids))


@dataclass
class CounterfactualPair:
    """Exact paired counterfactual test item with verified shortcut hashes."""

    pair_id: str
    suite: str  # "order_unigram_matched" | "order_bigram_matched" | "dt_shape_only"
    motif_family: str
    ep_a: EventEpisode
    ep_b: EventEpisode
    label_a: str
    label_b: str
    caption_a_seen: str
    caption_b_seen: str
    caption_a_unseen: str
    caption_b_unseen: str
    hash_a: str
    hash_b: str


@dataclass
class AionoscopeFSMDataset:
    """Complete split-isolated timed-FSM dataset container."""

    vocab_perm: np.ndarray  # (VOCAB_SIZE,) int64 permutation pi
    u_events_a: list[EventEpisode]  # primary observer View A (16k)
    u_events_b_obs: list[EventEpisode]  # label-blind View B of same execution (16k)
    u_events_b_indep: list[EventEpisode]  # oracle independent realization of same z (16k)
    u_text_states: list[LatentState]  # independent pure-text latent states (16k)
    p_align: list[EventEpisode]  # paired alignment pool (2,048)
    p_val: list[EventEpisode]  # paired validation pool (512)
    p_test_core: list[EventEpisode]  # untouched test core (1,500)
    p_test_core_visible: list[EventEpisode]  # cause_visible ablation of p_test_core
    p_test_core_view_b: list[EventEpisode]  # View B of p_test_core for Self-Oracle mNN
    p_test_comp: list[EventEpisode]  # 30-combo compositional holdout (480)
    cf_unigram: list[CounterfactualPair]  # 250 pairs
    cf_bigram: list[CounterfactualPair]  # 250 pairs
    cf_dt_shape: list[CounterfactualPair]  # 250 pairs
    qa_core: list[EventEpisode]  # separate generator-QA split for leak probes (600)


def make_vocab_permutation(perm_seed: int) -> np.ndarray:
    """Deterministic bijection pi: {0..V-1} -> {0..V-1} stored strictly outside encoders."""
    rng = np.random.default_rng(int(perm_seed))
    return rng.permutation(VOCAB_SIZE).astype(np.int64)


def canonicalize_roles(raw_roles: np.ndarray) -> np.ndarray:
    """Map arbitrary local entity IDs to canonical order-of-first-appearance {0,1,2,3}."""
    mapping: dict[int, int] = {}
    out = np.empty_like(raw_roles, dtype=np.int64)
    next_id = 0
    for i, r in enumerate(raw_roles.tolist()):
        r_int = int(r)
        if r_int not in mapping:
            mapping[r_int] = min(next_id, NUM_ROLES - 1)
            next_id += 1
        out[i] = mapping[r_int]
    return out


def _apply_perm_and_canonicalize(
    ep_id: str,
    raw_k: list[int],
    raw_dt: list[float],
    raw_a: list[list[float]],
    raw_r: list[int],
    vocab_perm: np.ndarray,
    state: LatentState | None,
    *,
    cause_masked: bool,
) -> EventEpisode:
    k_arr = np.asarray(raw_k, dtype=np.int64)
    if cause_masked:
        # Uniformly mask ALL terminal outcome codes (including clean complete) to EV_EP_END
        term_mask = (k_arr >= EV_TERM_OK) & (k_arr <= EV_TERM_ABORT)
        k_arr = np.where(term_mask, EV_EP_END, k_arr)
    perm_k = vocab_perm[k_arr]
    dt_arr = np.maximum(np.asarray(raw_dt, dtype=np.float32), 1.0)
    a_arr = np.asarray(raw_a, dtype=np.float32)
    r_arr = canonicalize_roles(np.asarray(raw_r, dtype=np.int64))
    return EventEpisode(
        episode_id=ep_id,
        event_ids=perm_k,
        dt_ms=dt_arr,
        attrs=a_arr,
        roles=r_arr,
        state=state,
        cause_masked=cause_masked,
    )


def sample_latent_state(
    rng: np.random.Generator,
    episode_id: str,
    *,
    archetype_idx: int | None = None,
    allow_held_out: bool = False,
    only_held_out: bool = False,
    forced_combo: tuple[int, str, str] | None = None,
) -> LatentState:
    """Sample a continuous+discrete procedural latent state z respecting compositional splits."""
    if forced_combo is not None:
        a_idx, t_tier, r_mode = forced_combo
    else:
        for _ in range(256):
            a_idx = int(archetype_idx) if archetype_idx is not None else int(rng.integers(0, len(ARCHETYPES)))
            t_tier = TIMING_TIERS[int(rng.integers(0, len(TIMING_TIERS)))]
            r_mode = RECOVERY_MODES[int(rng.integers(0, len(RECOVERY_MODES)))]
            in_ho = (a_idx, t_tier, r_mode) in HELD_OUT_COMBOS
            if only_held_out and in_ho:
                break
            if not only_held_out and (allow_held_out or not in_ho):
                break
        else:
            raise RuntimeError("Failed to sample latent state under compositional constraints")

    target_entity = int(TARGETS[int(rng.integers(0, len(TARGETS)))])
    retry_count = int(rng.integers(1, 6))  # 1..5
    tier_lo = {"low": 0.05, "moderate": 0.38, "severe": 0.72}[t_tier]
    tier_hi = {"low": 0.34, "moderate": 0.68, "severe": 0.98}[t_tier]
    severity = float(rng.uniform(tier_lo, tier_hi))
    margin_db = float(np.round(rng.uniform(-12.0, 12.0), 2))
    load_frac = float(np.round(rng.uniform(0.10, 0.95), 3))

    # Quantized canonical key for cross-split collision checks
    canon = (
        f"{ARCHETYPES[a_idx]}|{t_tier}|{r_mode}|r{retry_count}|e{target_entity}|"
        f"s{int(round(severity * 20))}|m{int(round(margin_db))}|l{int(round(load_frac * 20))}"
    )
    return LatentState(
        episode_id=episode_id,
        archetype_idx=a_idx,
        archetype=ARCHETYPES[a_idx],
        timing_tier=t_tier,
        recovery_mode=r_mode,
        retry_count=retry_count,
        target_entity=target_entity,
        severity_scalar=severity,
        margin_db=margin_db,
        load_frac=load_frac,
        canonical_key=canon,
    )


def _timing_scale(timing_tier: str, severity: float) -> float:
    base = {"low": 0.7, "moderate": 1.6, "severe": 3.4}[timing_tier]
    return base * (0.85 + 0.3 * severity)


def _simulate_core_motif(
    state: LatentState, rng: np.random.Generator
) -> tuple[list[int], list[float], list[list[float]], list[int]]:
    """Simulate a valid core automaton trajectory (length ~7..11) for state z.

    Note: Attributes a = [serving_margin, peer_margin, resource_load] are strictly
    decoupled from dt_ms (no latency-ratio attribute!).
    """
    t_scale = _timing_scale(state.timing_tier, state.severity_scalar)
    tgt = state.target_entity  # 1 or 2
    alt = 2 if tgt == 1 else 1
    n_rep = min(max(state.retry_count, 1), 4)
    a_base_s = float(np.clip(0.65 - 0.35 * state.severity_scalar + rng.normal(0, 0.06), 0.05, 0.95))
    a_base_p = float(np.clip(0.55 + 0.25 * (state.margin_db / 12.0) + rng.normal(0, 0.06), 0.05, 0.95))
    a_base_l = float(np.clip(0.35 + 0.45 * state.load_frac + rng.normal(0, 0.05), 0.05, 0.98))

    ks: list[int] = []
    dts: list[float] = []
    attrs: list[list[float]] = []
    roles: list[int] = []

    def add(ev: int, dt: float, s: float, p: float, ld: float, r: int) -> None:
        ks.append(ev)
        dts.append(float(max(2.0, dt * rng.uniform(0.85, 1.15))))
        attrs.append(
            [
                float(np.clip(s + rng.normal(0, 0.04), 0.0, 1.0)),
                float(np.clip(p + rng.normal(0, 0.04), 0.0, 1.0)),
                float(np.clip(ld + rng.normal(0, 0.04), 0.0, 1.0)),
            ]
        )
        roles.append(r)

    arch = state.archetype
    realized_cnt = n_rep
    if arch == "clean_straight_through":
        realized_cnt = 0
        add(EV_INIT, 25.0 * t_scale, a_base_s + 0.15, a_base_p, a_base_l * 0.6, 0)
        add(EV_AUTH, 30.0 * t_scale, a_base_s + 0.15, a_base_p, a_base_l * 0.6, 3)
        add(EV_MEAS, 35.0 * t_scale, a_base_s + 0.12, a_base_p + 0.05, a_base_l * 0.6, 0)
        add(EV_PREP, 30.0 * t_scale, a_base_s + 0.12, a_base_p + 0.10, a_base_l * 0.6, tgt)
        add(EV_EXEC, 40.0 * t_scale, a_base_s + 0.15, a_base_p + 0.15, a_base_l * 0.55, tgt)
        add(EV_SYNC, 35.0 * t_scale, a_base_s + 0.18, a_base_p + 0.15, a_base_l * 0.5, tgt)

    elif arch == "retry_backoff_recovery":
        realized_cnt = n_rep
        add(EV_INIT, 30.0, a_base_s, a_base_p, a_base_l, 0)
        add(EV_PREP, 45.0, a_base_s - 0.05, a_base_p, a_base_l + 0.1, tgt)
        for step in range(realized_cnt):
            # Exponentially growing backoff intervals
            dt_step = (35.0 * (2.6 ** step)) * t_scale
            add(EV_RETRY, dt_step, a_base_s - 0.08, a_base_p, a_base_l + 0.12, tgt)
            add(EV_BACKOFF, 25.0 * (1.8 ** step), a_base_s - 0.04, a_base_p, a_base_l + 0.05, 0)
        add(EV_EXEC, 50.0, a_base_s + 0.10, a_base_p + 0.08, a_base_l * 0.7, tgt)

    elif arch == "retry_storm_exhaustion":
        realized_cnt = n_rep + 2
        add(EV_INIT, 25.0, a_base_s - 0.10, a_base_p, a_base_l + 0.15, 0)
        for _ in range(realized_cnt):
            # Rapid constant-interval retry burst (amplification)
            add(EV_RETRY, 14.0 * max(0.6, t_scale * 0.4), a_base_s - 0.15, a_base_p - 0.1, a_base_l + 0.28, tgt)
        add(EV_ESCALATE, 30.0, a_base_s - 0.2, a_base_p - 0.15, min(0.98, a_base_l + 0.35), 3)

    elif arch == "ping_pong_oscillation":
        realized_cnt = n_rep + 1
        add(EV_MEAS, 40.0, 0.48, 0.50, a_base_l, 0)
        for step in range(realized_cnt):
            cur = tgt if step % 2 == 0 else alt
            add(EV_SWITCH_A if step % 2 == 0 else EV_SWITCH_B, 65.0 * t_scale, 0.45, 0.48, a_base_l + 0.08, cur)
        add(EV_SYNC, 80.0 * t_scale, 0.46, 0.47, a_base_l + 0.05, tgt)

    elif arch == "silent_timeout_hang":
        realized_cnt = 2
        add(EV_INIT, 30.0, a_base_s, a_base_p, a_base_l, 0)
        add(EV_AUTH, 35.0, a_base_s, a_base_p, a_base_l, 3)
        add(EV_PREP, 40.0, a_base_s - 0.05, a_base_p, a_base_l, tgt)
        # Prolonged silent wait (1,800..6,500 ms) with no error event
        add(EV_WAIT, 1600.0 * t_scale, a_base_s - 0.05, a_base_p, a_base_l, tgt)
        add(EV_WAIT, 1200.0 * t_scale, a_base_s - 0.08, a_base_p, a_base_l, 0)
        add(EV_ESCALATE, 60.0, a_base_s - 0.10, a_base_p, a_base_l, 3)

    elif arch == "missing_transition_no_ho":
        realized_cnt = n_rep + 1
        # Strong peer margin > serving margin repeated, NO EV_PREP ever fired!
        for step in range(realized_cnt):
            s_val = max(0.08, 0.36 - 0.07 * step)
            p_val = min(0.95, 0.72 + 0.05 * step)
            add(EV_MEAS, 90.0 * t_scale, s_val, p_val, a_base_l, 0)
        add(EV_WAIT, 420.0 * t_scale, 0.10, 0.85, a_base_l, 0)
        add(EV_INIT, 180.0 * t_scale, 0.72, 0.75, a_base_l, tgt)
        add(EV_SYNC, 45.0, 0.76, 0.78, a_base_l * 0.8, tgt)

    elif arch == "downstream_slowdown_cascade":
        realized_cnt = n_rep + 1
        add(EV_INIT, 25.0, a_base_s, a_base_p, a_base_l, 0)
        add(EV_BRANCH_OK, 30.0, a_base_s, a_base_p + 0.1, a_base_l * 0.6, alt)
        for step in range(realized_cnt):
            # Progressive latency inflation concentrated strictly on tgt
            add(EV_QUEUE, (140.0 * (step + 1)) * t_scale, a_base_s, a_base_p - 0.12, min(0.98, a_base_l + 0.1 * (step + 1)), tgt)
        add(EV_BRANCH_OK, 35.0, a_base_s, a_base_p + 0.08, a_base_l * 0.6, alt)

    elif arch == "partial_branch_rollback":
        realized_cnt = 1
        add(EV_INIT, 25.0, a_base_s, a_base_p, a_base_l, 0)
        add(EV_PREP, 35.0, a_base_s, a_base_p + 0.1, a_base_l, alt)
        add(EV_BRANCH_OK, 40.0, a_base_s, a_base_p + 0.12, a_base_l, alt)
        add(EV_PREP, 45.0, a_base_s - 0.05, a_base_p - 0.1, a_base_l + 0.15, tgt)
        add(EV_ESCALATE, 180.0 * t_scale, a_base_s - 0.1, a_base_p - 0.15, a_base_l + 0.2, tgt)
        add(EV_ROLLBACK, 90.0 * t_scale, a_base_s - 0.05, a_base_p, a_base_l + 0.1, alt)
        add(EV_SYNC, 50.0, a_base_s, a_base_p, a_base_l * 0.8, 0)

    elif arch == "burst_contention_recovery":
        realized_cnt = n_rep + 1
        add(EV_INIT, 20.0, a_base_s, a_base_p, a_base_l, 0)
        for step in range(realized_cnt):
            add(EV_QUEUE, 18.0 * t_scale, a_base_s, a_base_p, min(0.99, 0.72 + 0.06 * step), tgt)
        add(EV_BACKOFF, 260.0 * t_scale, a_base_s, a_base_p, 0.55, tgt)
        add(EV_EXEC, 70.0 * t_scale, a_base_s + 0.05, a_base_p + 0.05, 0.38, tgt)
        add(EV_SYNC, 40.0, a_base_s + 0.10, a_base_p + 0.08, 0.30, 0)

    elif arch == "premature_early_fallback":
        realized_cnt = 1
        # Adequate serving margin (>0.65) yet aggressive fallback fires early!
        add(EV_MEAS, 35.0 * t_scale, 0.78, 0.62, a_base_l * 0.7, 0)
        add(EV_MEAS, 35.0 * t_scale, 0.76, 0.64, a_base_l * 0.7, 0)
        add(EV_FALLBACK, 28.0 * t_scale, 0.75, 0.65, a_base_l * 0.7, tgt)
        add(EV_EXEC, 40.0 * t_scale, 0.72, 0.68, a_base_l * 0.75, tgt)
        add(EV_SYNC, 45.0 * t_scale, 0.70, 0.68, a_base_l * 0.7, tgt)
    else:
        raise ValueError(f"Unknown archetype: {arch}")

    # Sync realized retry/loop count cleanly via state update handled by caller if needed
    # (kept deterministic by storing realized_cnt in return tuple below? Wait: return ks, dts, attrs, roles)

    # Recovery-mode modulation strictly inside the core motif (before postlude!)
    if state.recovery_mode == "recovered":
        add(EV_SYNC, 45.0, a_base_s + 0.12, a_base_p + 0.10, a_base_l * 0.65, 0)
        term_ev = EV_TERM_OK
    elif state.recovery_mode == "degraded_persist":
        add(EV_QUEUE, 110.0 * t_scale, a_base_s - 0.10, a_base_p - 0.05, min(0.95, a_base_l + 0.18), tgt)
        term_ev = EV_TERM_FAIL
    else:  # aborted
        add(EV_ESCALATE, 130.0 * t_scale, a_base_s - 0.18, a_base_p - 0.10, min(0.98, a_base_l + 0.22), 3)
        term_ev = EV_TERM_ABORT if arch != "silent_timeout_hang" else EV_TERM_DROP

    # Append raw terminal event (uniformly masked to EV_EP_END when cause_masked=True)
    add(term_ev, 55.0, a_base_s, a_base_p, a_base_l, 0)
    return ks, dts, attrs, roles, realized_cnt


def simulate_episode(
    state: LatentState,
    vocab_perm: np.ndarray,
    rng: np.random.Generator,
    *,
    cause_masked: bool = True,
    target_len: int | None = None,
) -> tuple[EventEpisode, tuple[list[int], list[float], list[list[float]], list[int]]]:
    """Simulate a length-balanced episode with neutral prelude + randomized motif + neutral postlude.

    Returns both the packaged EventEpisode and raw pre-permutation arrays so View B
    (same-execution multi-observer) can apply strictly label-blind uniform random thinning
    and independent observation jitter.
    """
    core_k, core_dt, core_a, core_r, realized_cnt = _simulate_core_motif(state, rng)
    state_synced = replace(state, retry_count=realized_cnt)
    # Fixed balanced length distribution L in [18, 26], strictly independent of archetype!
    desired_len = int(target_len) if target_len is not None else int(rng.integers(18, 27))
    # Guarantee at least 3 prelude + 4 neutral postlude events so Last-3-Events leak is near chance
    min_pad = 7
    if len(core_k) + min_pad > desired_len:
        desired_len = len(core_k) + min_pad
    total_pad = desired_len - len(core_k)
    n_post = int(rng.integers(4, max(5, min(8, total_pad - 2))))
    n_pre = total_pad - n_post

    # Neutral ambient prelude introduces canonical roles 0, 1, 2 cleanly & identically across archetypes
    pre_k: list[int] = []
    pre_dt: list[float] = []
    pre_a: list[list[float]] = []
    pre_r: list[int] = []
    amb_pool = (EV_AMB_0, EV_AMB_1, EV_AMB_2)
    for idx in range(n_pre):
        pre_k.append(amb_pool[int(rng.integers(0, 3))])
        pre_dt.append(float(rng.uniform(35.0, 95.0)))
        pre_a.append([float(rng.uniform(0.45, 0.70)), float(rng.uniform(0.45, 0.70)), float(rng.uniform(0.25, 0.55))])
        pre_r.append(idx if idx < 3 else int(rng.integers(0, 3)))

    # Neutral ambient postlude (statistically identical across all archetypes -> eliminates Last-3 leak!)
    post_k: list[int] = []
    post_dt: list[float] = []
    post_a: list[list[float]] = []
    post_r: list[int] = []
    for _ in range(n_post - 1):
        post_k.append(amb_pool[int(rng.integers(0, 3))])
        post_dt.append(float(rng.uniform(40.0, 100.0)))
        post_a.append([float(rng.uniform(0.45, 0.70)), float(rng.uniform(0.45, 0.70)), float(rng.uniform(0.25, 0.55))])
        post_r.append(int(rng.integers(0, 3)))
    # Uniform end-of-window neutral boundary tick
    post_k.append(EV_EP_END)
    post_dt.append(float(rng.uniform(45.0, 85.0)))
    post_a.append([float(rng.uniform(0.45, 0.70)), float(rng.uniform(0.45, 0.70)), float(rng.uniform(0.25, 0.55))])
    post_r.append(0)

    # Note: raw terminal event in core_k is masked before combining if cause_masked=True
    raw_k = pre_k + core_k + post_k
    raw_dt = pre_dt + core_dt + post_dt
    raw_a = pre_a + core_a + post_a
    raw_r = pre_r + core_r + post_r

    ep = _apply_perm_and_canonicalize(
        state_synced.episode_id, raw_k, raw_dt, raw_a, raw_r, vocab_perm, state_synced, cause_masked=cause_masked
    )
    return ep, (raw_k, raw_dt, raw_a, raw_r)


def observe_multi_observer_view(
    raw_tuple: tuple[list[int], list[float], list[list[float]], list[int]],
    ep_id: str,
    state: LatentState,
    vocab_perm: np.ndarray,
    rng: np.random.Generator,
    *,
    thin_prob: float = 0.15,
    dt_jitter_std: float = 0.10,
    attr_noise_std: float = 0.05,
    cause_masked: bool = True,
) -> EventEpisode:
    """Strictly label-blind secondary observer view of the same execution.

    Applies uniform random thinning (independent of event semantics/criticality!) while
    preserving accumulated elapsed time across dropped events + independent jitter.
    """
    raw_k, raw_dt, raw_a, raw_r = raw_tuple
    n = len(raw_k)
    keep_mask = rng.random(n) >= thin_prob
    # Always keep first 3 prelude role-anchor events and final boundary tick
    keep_mask[: min(3, n)] = True
    keep_mask[-1] = True
    if int(keep_mask.sum()) < 8:
        keep_mask[: min(8, n)] = True

    obs_k: list[int] = []
    obs_dt: list[float] = []
    obs_a: list[list[float]] = []
    obs_r: list[int] = []
    carry_dt = 0.0
    for i in range(n):
        carry_dt += raw_dt[i]
        if keep_mask[i]:
            obs_k.append(raw_k[i])
            jitter = float(np.exp(rng.normal(0.0, dt_jitter_std)))
            obs_dt.append(max(1.0, carry_dt * jitter))
            carry_dt = 0.0
            a_noisy = [float(np.clip(v + rng.normal(0.0, attr_noise_std), 0.0, 1.0)) for v in raw_a[i]]
            obs_a.append(a_noisy)
            obs_r.append(raw_r[i])

    return _apply_perm_and_canonicalize(
        ep_id, obs_k, obs_dt, obs_a, obs_r, vocab_perm, state, cause_masked=cause_masked
    )


def _tuple_multiset_hash(ep: EventEpisode) -> str:
    """SHA-256 of canonical exact array bytes sorted over (k, dt_ms, attrs, r) tuples + length."""
    order = sorted(
        range(ep.length),
        key=lambda i: (
            int(ep.event_ids[i]),
            float(ep.dt_ms[i]),
            float(ep.attrs[i, 0]),
            float(ep.attrs[i, 1]),
            float(ep.attrs[i, 2]),
            int(ep.roles[i]),
        ),
    )
    h = hashlib.sha256()
    h.update(int(ep.length).to_bytes(4, "little"))
    h.update(np.ascontiguousarray(ep.event_ids[order], dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(ep.dt_ms[order], dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(ep.attrs[order], dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(ep.roles[order], dtype=np.int64).tobytes())
    return h.hexdigest()


def _bigram_and_tuple_hash(ep: EventEpisode) -> str:
    """SHA-256 of canonical tuple multiset bytes AND exact 1st-order (k_t, k_{t+1}) bigrams."""
    base_h = _tuple_multiset_hash(ep)
    bigrams = sorted((int(ep.event_ids[i]), int(ep.event_ids[i + 1])) for i in range(ep.length - 1))
    h = hashlib.sha256()
    h.update(base_h.encode("ascii"))
    h.update(int(ep.event_ids[0]).to_bytes(4, "little"))
    h.update(int(ep.event_ids[-1]).to_bytes(4, "little"))
    for a, b in bigrams:
        h.update(int(a).to_bytes(4, "little") + int(b).to_bytes(4, "little"))
    return h.hexdigest()


def _dt_shape_hash(ep: EventEpisode) -> str:
    """SHA-256 of canonical exact array bytes of (k, a, r) sequences + sorted dt_ms multiset."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(ep.event_ids, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(ep.roles, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(ep.attrs, dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(np.sort(ep.dt_ms.astype(np.float32)), dtype=np.float32).tobytes())
    return h.hexdigest()


def verify_counterfactual_hashes(pairs: list[CounterfactualPair]) -> None:
    """Fail-closed SHA-256 verification of counterfactual isolation invariants AFTER preprocessing."""
    for p in pairs:
        if p.suite == "order_unigram_matched":
            ha, hb = _tuple_multiset_hash(p.ep_a), _tuple_multiset_hash(p.ep_b)
        elif p.suite == "order_bigram_matched":
            ha, hb = _bigram_and_tuple_hash(p.ep_a), _bigram_and_tuple_hash(p.ep_b)
        elif p.suite == "dt_shape_only":
            ha, hb = _dt_shape_hash(p.ep_a), _dt_shape_hash(p.ep_b)
        else:
            raise ValueError(f"Unknown counterfactual suite: {p.suite}")
        if ha != hb or ha != p.hash_a or hb != p.hash_b:
            raise AssertionError(
                f"Counterfactual hash invariant VIOLATED for {p.pair_id} ({p.suite}): {ha} vs {hb}"
            )
        # Ensure the two members are NOT identical sequences
        if (
            np.array_equal(p.ep_a.event_ids, p.ep_b.event_ids)
            and np.allclose(p.ep_a.dt_ms, p.ep_b.dt_ms, atol=1e-4)
            and np.allclose(p.ep_a.attrs, p.ep_b.attrs, atol=1e-4)
            and np.array_equal(p.ep_a.roles, p.ep_b.roles)
        ):
            raise AssertionError(f"Degenerate identical counterfactual pair: {p.pair_id}")


def _simulate_expected_realized_count(state: LatentState) -> int:
    """Deterministic realized cycle count matching _simulate_core_motif for text-only states."""
    n_rep = min(max(state.retry_count, 1), 4)
    arch = state.archetype
    if arch == "clean_straight_through":
        return 0
    if arch == "retry_backoff_recovery":
        return n_rep
    if arch == "retry_storm_exhaustion":
        return n_rep + 2
    if arch in ("ping_pong_oscillation", "missing_transition_no_ho", "downstream_slowdown_cascade", "burst_contention_recovery"):
        return n_rep + 1
    if arch == "silent_timeout_hang":
        return 2
    if arch in ("partial_branch_rollback", "premature_early_fallback"):
        return 1
    raise ValueError(f"Unknown archetype: {arch}")


def _build_counterfactual_suites(
    vocab_perm: np.ndarray,
    seed: int,
    n_per_suite: int = 250,
) -> tuple[list[CounterfactualPair], list[CounterfactualPair], list[CounterfactualPair]]:
    """Generate 3 strictly hash-verified counterfactual suites (250 pairs each)."""
    from .verbalizer import verbalize_counterfactual

    rng = np.random.default_rng(seed)

    def make_prelude(n_pre: int = 4, *, role_perm: list[int] | None = None) -> tuple[list[int], list[float], list[list[float]], list[int]]:
        ks = [EV_AMB_0, EV_AMB_1, EV_AMB_2, EV_INIT][:n_pre]
        dts = [round(float(rng.uniform(40.0, 80.0)), 3) for _ in range(n_pre)]
        attrs = [[round(float(rng.uniform(0.5, 0.7)), 4) for _ in range(3)] for _ in range(n_pre)]
        roles = (role_perm if role_perm is not None else [0, 1, 2, 3])[:n_pre]
        return ks, dts, attrs, roles

    def make_postlude(n_post: int = 4) -> tuple[list[int], list[float], list[list[float]], list[int]]:
        ks = [EV_AMB_0, EV_AMB_1, EV_AMB_2, EV_EP_END][:n_post]
        dts = [round(float(rng.uniform(45.0, 85.0)), 3) for _ in range(n_post)]
        attrs = [[round(float(rng.uniform(0.5, 0.7)), 4) for _ in range(3)] for _ in range(n_post)]
        roles = [0, 0, 1, 0][:n_post]
        return ks, dts, attrs, roles

    # 1. order_unigram_matched: swap two valid procedural blocks P and Q with identical tuple multisets
    cf_unigram: list[CounterfactualPair] = []
    unigram_motifs = [
        ("degrade_vs_stable", "degradation_before_stable", "stable_before_degradation"),
        ("retry_vs_transfer", "retry_before_transfer", "transfer_before_retry"),
        ("queue_vs_probe", "congestion_before_probe", "probe_before_congestion"),
        ("fallback_vs_sync", "fallback_before_sync", "sync_before_fallback"),
    ]
    for i in range(n_per_suite):
        m_name, lbl_a, lbl_b = unigram_motifs[i % len(unigram_motifs)]
        pre = make_prelude(4)
        post = make_postlude(4)
        tgt = 1 if (i % 2 == 0) else 2
        alt = 2 if tgt == 1 else 1
        # Block P: stressful/recovery sub-procedure (5 events)
        p_k = [EV_MEAS, EV_RETRY, EV_BACKOFF, EV_QUEUE, EV_ESCALATE]
        p_dt = [round(float(rng.uniform(60.0, 260.0)), 3) for _ in range(5)]
        p_a = [[round(float(rng.uniform(0.15, 0.40)), 4), round(float(rng.uniform(0.65, 0.90)), 4), round(float(rng.uniform(0.70, 0.95)), 4)] for _ in range(5)]
        p_r = [tgt, tgt, 0, tgt, 3]
        # Block Q: nominal sub-procedure (5 events)
        q_k = [EV_AUTH, EV_PREP, EV_BRANCH_OK, EV_EXEC, EV_SYNC]
        q_dt = [round(float(rng.uniform(20.0, 55.0)), 3) for _ in range(5)]
        q_a = [[round(float(rng.uniform(0.70, 0.92)), 4), round(float(rng.uniform(0.60, 0.85)), 4), round(float(rng.uniform(0.15, 0.40)), 4)] for _ in range(5)]
        q_r = [3, alt, alt, alt, 0]

        ep_a = _apply_perm_and_canonicalize(
            f"cf_uni_{i:04d}_a",
            pre[0] + p_k + q_k + post[0],
            pre[1] + p_dt + q_dt + post[1],
            pre[2] + p_a + q_a + post[2],
            pre[3] + p_r + q_r + post[3],
            vocab_perm,
            None,
            cause_masked=True,
        )
        ep_b = _apply_perm_and_canonicalize(
            f"cf_uni_{i:04d}_b",
            pre[0] + q_k + p_k + post[0],
            pre[1] + q_dt + p_dt + post[1],
            pre[2] + q_a + p_a + post[2],
            pre[3] + q_r + p_r + post[3],
            vocab_perm,
            None,
            cause_masked=True,
        )
        ha, hb = _tuple_multiset_hash(ep_a), _tuple_multiset_hash(ep_b)
        ca_s, cb_s, ca_u, cb_u = verbalize_counterfactual("order_unigram_matched", m_name, lbl_a, lbl_b, tgt, i)
        cf_unigram.append(
            CounterfactualPair(
                pair_id=f"cf_uni_{i:04d}",
                suite="order_unigram_matched",
                motif_family=m_name,
                ep_a=ep_a,
                ep_b=ep_b,
                label_a=lbl_a,
                label_b=lbl_b,
                caption_a_seen=ca_s,
                caption_b_seen=cb_s,
                caption_a_unseen=ca_u,
                caption_b_unseen=cb_u,
                hash_a=ha,
                hash_b=hb,
            )
        )

    # 2. order_bigram_matched: valid Eulerian/de Bruijn paths with IDENTICAL tuple multisets
    #    AND IDENTICAL 1st-order (k_t, k_{t+1}) bigram transition counts!
    #    Core structure anchored at S -> A ... C -> S:
    #      Path A: [S, A, B, A, B, C, A, C, S]  (early ABAB oscillation -> late escalation AC)
    #      Path B: [S, A, C, A, B, A, B, C, S]  (early escalation AC -> late ABAB oscillation)
    #    Check bigrams:
    #      A: (S,A):1, (A,B):2, (B,A):1, (B,C):1, (C,A):1, (A,C):1, (C,S):1
    #      B: (S,A):1, (A,C):1, (C,A):1, (A,B):2, (B,A):1, (B,C):1, (C,S):1 -> EXACT MATCH!
    cf_bigram: list[CounterfactualPair] = []
    bigram_templates = [
        (
            "oscillation_vs_escalation",
            "early_oscillation_then_escalation",
            "early_escalation_then_oscillation",
            (EV_SYNC, EV_SWITCH_A, EV_SWITCH_B, EV_ESCALATE),
        ),
        (
            "retry_loop_vs_rollback",
            "early_retry_loop_then_rollback",
            "early_rollback_then_retry_loop",
            (EV_PREP, EV_RETRY, EV_BACKOFF, EV_ROLLBACK),
        ),
        (
            "queue_burst_vs_fallback",
            "early_queue_cycle_then_fallback",
            "early_fallback_then_queue_cycle",
            (EV_MEAS, EV_QUEUE, EV_WAIT, EV_FALLBACK),
        ),
        (
            "probe_cycle_vs_branch",
            "early_probe_cycle_then_branch",
            "early_branch_then_probe_cycle",
            (EV_INIT, EV_MEAS, EV_PREP, EV_BRANCH_OK),
        ),
    ]
    for i in range(n_per_suite):
        m_name, lbl_a, lbl_b, (ev_s, ev_a, ev_b, ev_c) = bigram_templates[i % len(bigram_templates)]
        # Vary prelude and postlude lengths independently so no fixed index marks the motif!
        # Keep pre_len >= 4 so roles 0, 1, 2, 3 are already canonicalized before the swapped block!
        pre_len = int(rng.integers(4, 7))
        post_len = int(rng.integers(3, 6))
        # Use [0, 1, 2, 3, ...] in prelude so roles {0,1,2,3} are already seen in canonical order
        ks_pre = [EV_AMB_0, EV_AMB_1, EV_AMB_2, EV_INIT, EV_AMB_0, EV_AMB_1][:pre_len]
        dts_pre = [round(float(rng.uniform(40.0, 80.0)), 3) for _ in range(pre_len)]
        atts_pre = [[round(float(rng.uniform(0.5, 0.7)), 4) for _ in range(3)] for _ in range(pre_len)]
        roles_pre = [0, 1, 2, 3, 0, 1][:pre_len]
        pre = (ks_pre, dts_pre, atts_pre, roles_pre)
        post = make_postlude(min(4, post_len))
        tgt = 1 if (i % 2 == 0) else 2

        # Build valid Eulerian/de Bruijn tokens over (k, dt, a, r) with diverse offsets & valid paths
        def tok(ev: int, role: int) -> tuple[int, float, list[float], int]:
            dt = round(float(rng.uniform(40.0, 220.0)), 3)
            at = [round(float(rng.uniform(0.25, 0.80)), 4) for _ in range(3)]
            return (ev, dt, at, role)

        # Assign ALL motif tokens (A, B, C) strictly to the target entity role `tgt` while
        # boundary anchors (S) keep role `0`. Consequently:
        #   1) ep_a.roles == ep_b.roles BITWISE at every single position 0..L-1 (exact 50.0%
        #      for ANY role-only, role-pos-sum, lag, or per-motif-family role classifier!).
        #   2) Caption entity ENT{tgt} matches 100% of motif tokens in both A and B (0 mismatches!).
        #   3) Only the 2nd-order event-ID walk order ([S,A,B,A,C,A,B,C,S] vs [S,A,C,A,B,A,B,C,S])
        #      differs while matching tuple multisets and 1st-order k-bigrams identically.
        t_s1 = tok(ev_s, 0)
        t_a1, t_a2, t_a3 = tok(ev_a, tgt), tok(ev_a, tgt), tok(ev_a, tgt)
        t_b1, t_b2 = tok(ev_b, tgt), tok(ev_b, tgt)
        t_c1, t_c2 = tok(ev_c, tgt), tok(ev_c, tgt)
        t_s2 = tok(ev_s, 0)
        seq_a = [t_s1, t_a1, t_b1, t_a2, t_c1, t_a3, t_b2, t_c2, t_s2]
        seq_b = [t_s1, t_a3, t_c1, t_a1, t_b1, t_a2, t_b2, t_c2, t_s2]
        extra_pad_pre = int(rng.integers(0, 4))
        pad_ks = [EV_AMB_0 for _ in range(extra_pad_pre)]
        pad_dts = [round(float(rng.uniform(35.0, 75.0)), 3) for _ in range(extra_pad_pre)]
        pad_as = [[round(float(rng.uniform(0.45, 0.7)), 4) for _ in range(3)] for _ in range(extra_pad_pre)]
        pad_rs = [0 for _ in range(extra_pad_pre)]

        ep_a = _apply_perm_and_canonicalize(
            f"cf_big_{i:04d}_a",
            pad_ks + pre[0] + [t[0] for t in seq_a] + post[0],
            pad_dts + pre[1] + [t[1] for t in seq_a] + post[1],
            pad_as + pre[2] + [t[2] for t in seq_a] + post[2],
            pad_rs + pre[3] + [t[3] for t in seq_a] + post[3],
            vocab_perm,
            None,
            cause_masked=True,
        )
        ep_b = _apply_perm_and_canonicalize(
            f"cf_big_{i:04d}_b",
            pad_ks + pre[0] + [t[0] for t in seq_b] + post[0],
            pad_dts + pre[1] + [t[1] for t in seq_b] + post[1],
            pad_as + pre[2] + [t[2] for t in seq_b] + post[2],
            pad_rs + pre[3] + [t[3] for t in seq_b] + post[3],
            vocab_perm,
            None,
            cause_masked=True,
        )
        ha, hb = _bigram_and_tuple_hash(ep_a), _bigram_and_tuple_hash(ep_b)
        ca_s, cb_s, ca_u, cb_u = verbalize_counterfactual("order_bigram_matched", m_name, lbl_a, lbl_b, tgt, i)
        cf_bigram.append(
            CounterfactualPair(
                pair_id=f"cf_big_{i:04d}",
                suite="order_bigram_matched",
                motif_family=m_name,
                ep_a=ep_a,
                ep_b=ep_b,
                label_a=lbl_a,
                label_b=lbl_b,
                caption_a_seen=ca_s,
                caption_b_seen=cb_s,
                caption_a_unseen=ca_u,
                caption_b_unseen=cb_u,
                hash_a=ha,
                hash_b=hb,
            )
        )

    # 3. dt_shape_only: BITWISE-IDENTICAL (k, a, r) sequences, identical length, identical total
    #    duration, AND identical sorted dt_ms multiset — differing ONLY in interval arrangement!
    cf_dt_shape: list[CounterfactualPair] = []
    dt_motifs = [
        ("backoff_vs_front_stall", "increasing_exponential_backoff", "front_loaded_initial_stall"),
        ("early_vs_late_spike", "early_stall_then_rapid_drain", "rapid_start_then_late_stall"),
        ("middle_vs_edge_stall", "mid_procedure_transient_stall", "split_boundary_delays"),
    ]
    for i in range(n_per_suite):
        m_name, lbl_a, lbl_b = dt_motifs[i % len(dt_motifs)]
        pre = make_prelude(4)
        post = make_postlude(4)
        tgt = 1 if (i % 2 == 0) else 2
        core_k = [EV_PREP, EV_RETRY, EV_RETRY, EV_RETRY, EV_RETRY, EV_RETRY, EV_EXEC, EV_SYNC]
        core_r = [tgt, tgt, tgt, tgt, tgt, tgt, tgt, 0]
        core_a = [[round(float(rng.uniform(0.35, 0.75)), 4) for _ in range(3)] for _ in range(8)]

        scale = float(rng.uniform(0.75, 1.45))
        base_dts = [round(v * scale, 3) for v in (18.0, 32.0, 68.0, 155.0, 360.0, 820.0, 1650.0, 2400.0)]
        if m_name == "backoff_vs_front_stall":
            dt_a = list(base_dts)  # strictly increasing backoff
            dt_b = list(reversed(base_dts))  # front-loaded stall -> rapid recovery
        elif m_name == "early_vs_late_spike":
            dt_a = [base_dts[7], base_dts[6], base_dts[0], base_dts[1], base_dts[2], base_dts[3], base_dts[4], base_dts[5]]
            dt_b = [base_dts[0], base_dts[1], base_dts[2], base_dts[3], base_dts[4], base_dts[5], base_dts[6], base_dts[7]]
        else:
            dt_a = [base_dts[0], base_dts[1], base_dts[6], base_dts[7], base_dts[5], base_dts[4], base_dts[2], base_dts[3]]
            dt_b = [base_dts[7], base_dts[5], base_dts[0], base_dts[1], base_dts[2], base_dts[3], base_dts[4], base_dts[6]]

        ep_a = _apply_perm_and_canonicalize(
            f"cf_dts_{i:04d}_a",
            pre[0] + core_k + post[0],
            pre[1] + dt_a + post[1],
            pre[2] + core_a + post[2],
            pre[3] + core_r + post[3],
            vocab_perm,
            None,
            cause_masked=True,
        )
        ep_b = _apply_perm_and_canonicalize(
            f"cf_dts_{i:04d}_b",
            pre[0] + core_k + post[0],
            pre[1] + dt_b + post[1],
            pre[2] + core_a + post[2],
            pre[3] + core_r + post[3],
            vocab_perm,
            None,
            cause_masked=True,
        )
        ha, hb = _dt_shape_hash(ep_a), _dt_shape_hash(ep_b)
        ca_s, cb_s, ca_u, cb_u = verbalize_counterfactual("dt_shape_only", m_name, lbl_a, lbl_b, tgt, i)
        cf_dt_shape.append(
            CounterfactualPair(
                pair_id=f"cf_dts_{i:04d}",
                suite="dt_shape_only",
                motif_family=m_name,
                ep_a=ep_a,
                ep_b=ep_b,
                label_a=lbl_a,
                label_b=lbl_b,
                caption_a_seen=ca_s,
                caption_b_seen=cb_s,
                caption_a_unseen=ca_u,
                caption_b_unseen=cb_u,
                hash_a=ha,
                hash_b=hb,
            )
        )

    verify_counterfactual_hashes(cf_unigram)
    verify_counterfactual_hashes(cf_bigram)
    verify_counterfactual_hashes(cf_dt_shape)
    return cf_unigram, cf_bigram, cf_dt_shape


def _sample_unique_state(
    rng_s: np.random.Generator,
    ep_id: str,
    seen_canonical_keys: set[str],
    *,
    archetype_idx: int | None = None,
    allow_held_out: bool = False,
    forced_combo: tuple[int, str, str] | None = None,
    apply_expected_count: bool = False,
) -> LatentState:
    for _ in range(16):
        st_cand = sample_latent_state(
            rng_s,
            ep_id,
            archetype_idx=archetype_idx,
            allow_held_out=allow_held_out,
            forced_combo=forced_combo,
        )
        # Canonical deduplication key MUST use realized retry_count so simulated & text-only states deduplicate cleanly
        real_cnt = _simulate_expected_realized_count(st_cand)
        eff_st = replace(st_cand, retry_count=real_cnt) if apply_expected_count else st_cand
        canon_real = (
            f"{eff_st.archetype}|{eff_st.timing_tier}|{eff_st.recovery_mode}|r{real_cnt}|"
            f"e{eff_st.target_entity}|s{int(round(eff_st.severity_scalar * 20))}|"
            f"m{int(round(eff_st.margin_db))}|l{int(round(eff_st.load_frac * 20))}"
        )
        eff_st = replace(eff_st, canonical_key=canon_real)
        if canon_real not in seen_canonical_keys:
            seen_canonical_keys.add(canon_real)
            return eff_st
    seen_canonical_keys.add(canon_real)
    return eff_st


def build_dataset(
    *,
    seed: int = 42,
    perm_seed: int = 101,
    n_u_events: int = 16_000,
    n_u_text: int = 16_000,
    n_align: int = 2_048,
    n_val: int = 512,
    n_test_per_arch: int = 150,
    n_cf_per_suite: int = 250,
    n_comp_per_combo: int = 16,
    n_qa: int = 600,
) -> AionoscopeFSMDataset:
    """Build all strictly isolated train/val/test and counterfactual partitions."""
    vocab_perm = make_vocab_permutation(perm_seed)
    rng_u_ev = np.random.default_rng(seed * 100 + 1)
    rng_u_tx = np.random.default_rng(seed * 100 + 2)
    rng_align = np.random.default_rng(seed * 100 + 3)
    rng_val = np.random.default_rng(seed * 100 + 4)
    rng_test = np.random.default_rng(seed * 100 + 5)
    rng_comp = np.random.default_rng(seed * 100 + 6)
    rng_qa = np.random.default_rng(seed * 100 + 7)

    seen_canonical_keys: set[str] = set()

    # 1. Sample and simulate evaluation & pretraining cohorts FIRST so changing n_u_text never shifts eval cohorts!
    p_align: list[EventEpisode] = []
    align_order = rng_align.permutation(n_align)
    for pos in range(n_align):
        a_pick = int(align_order[pos] % len(ARCHETYPES))
        st = _sample_unique_state(rng_align, f"aln_{pos:05d}", seen_canonical_keys, archetype_idx=a_pick, apply_expected_count=False)
        ep, _ = simulate_episode(st, vocab_perm, rng_align, cause_masked=True)
        p_align.append(ep)

    p_val: list[EventEpisode] = []
    val_order = rng_val.permutation(n_val)
    for pos in range(n_val):
        a_pick = int(val_order[pos] % len(ARCHETYPES))
        st = _sample_unique_state(rng_val, f"val_{pos:05d}", seen_canonical_keys, archetype_idx=a_pick, apply_expected_count=False)
        ep, _ = simulate_episode(st, vocab_perm, rng_val, cause_masked=True)
        p_val.append(ep)

    p_test_core: list[EventEpisode] = []
    p_test_core_visible: list[EventEpisode] = []
    p_test_core_view_b: list[EventEpisode] = []
    idx_t = 0
    for a_idx in range(len(ARCHETYPES)):
        for _ in range(n_test_per_arch):
            st = _sample_unique_state(rng_test, f"tst_{idx_t:05d}", seen_canonical_keys, archetype_idx=a_idx, apply_expected_count=False)
            ep_m, raw_m = simulate_episode(st, vocab_perm, rng_test, cause_masked=True)
            ep_v = _apply_perm_and_canonicalize(
                f"tst_{idx_t:05d}_vis",
                raw_m[0], raw_m[1], raw_m[2], raw_m[3],
                vocab_perm, ep_m.state, cause_masked=False,
            )
            ep_vb = observe_multi_observer_view(raw_m, f"tst_{idx_t:05d}_vb", ep_m.state, vocab_perm, rng_test, cause_masked=True)
            p_test_core.append(ep_m)
            p_test_core_visible.append(ep_v)
            p_test_core_view_b.append(ep_vb)
            idx_t += 1

    p_test_comp: list[EventEpisode] = []
    c_idx = 0
    for combo in sorted(HELD_OUT_COMBOS):
        for _ in range(n_comp_per_combo):
            st = _sample_unique_state(rng_comp, f"cmp_{c_idx:05d}", seen_canonical_keys, forced_combo=combo, apply_expected_count=False)
            ep, _ = simulate_episode(st, vocab_perm, rng_comp, cause_masked=True)
            p_test_comp.append(ep)
            c_idx += 1

    qa_core: list[EventEpisode] = []
    for i in range(n_qa):
        st = _sample_unique_state(rng_qa, f"qa_{i:05d}", seen_canonical_keys, archetype_idx=i % len(ARCHETYPES), apply_expected_count=False)
        ep, _ = simulate_episode(st, vocab_perm, rng_qa, cause_masked=True)
        qa_core.append(ep)

    # 2. Unlabeled dual-view event pretraining corpus (raw sampled retry_count passed identically to View A & oracle View B!)
    u_events_a: list[EventEpisode] = []
    u_events_b_obs: list[EventEpisode] = []
    u_events_b_indep: list[EventEpisode] = []
    for i in range(n_u_events):
        st_raw = _sample_unique_state(rng_u_ev, f"uev_{i:06d}", seen_canonical_keys, archetype_idx=i % len(ARCHETYPES), apply_expected_count=False)
        ep_a, raw_a = simulate_episode(st_raw, vocab_perm, rng_u_ev, cause_masked=True)
        ep_b_obs = observe_multi_observer_view(raw_a, f"uev_{i:06d}_obs", ep_a.state, vocab_perm, rng_u_ev, cause_masked=True)
        ep_b_ind, _ = simulate_episode(st_raw, vocab_perm, rng_u_ev, cause_masked=True)
        assert ep_a.state == ep_b_ind.state, "Oracle views must share identical LatentState"
        u_events_a.append(ep_a)
        u_events_b_obs.append(ep_b_obs)
        u_events_b_indep.append(ep_b_ind)

    # 3. Independent pure-text pretraining latent states (apply expected realized count ONCE to match verbalizer!)
    u_text_states = [
        _sample_unique_state(
            rng_u_tx,
            f"utx_{i:06d}",
            seen_canonical_keys,
            archetype_idx=int(rng_u_tx.integers(0, len(ARCHETYPES))),
            apply_expected_count=True,
        )
        for i in range(n_u_text)
    ]

    # 4. Hash-verified Counterfactual Suites
    cf_uni, cf_big, cf_dts = _build_counterfactual_suites(vocab_perm, seed=seed * 100 + 8, n_per_suite=n_cf_per_suite)

    return AionoscopeFSMDataset(
        vocab_perm=vocab_perm,
        u_events_a=u_events_a,
        u_events_b_obs=u_events_b_obs,
        u_events_b_indep=u_events_b_indep,
        u_text_states=u_text_states,
        p_align=p_align,
        p_val=p_val,
        p_test_core=p_test_core,
        p_test_core_visible=p_test_core_visible,
        p_test_core_view_b=p_test_core_view_b,
        p_test_comp=p_test_comp,
        cf_unigram=cf_uni,
        cf_bigram=cf_big,
        cf_dt_shape=cf_dts,
        qa_core=qa_core,
    )


def repermute_dataset_vocab(ds: AionoscopeFSMDataset, perm_b_seed: int) -> AionoscopeFSMDataset:
    """Apply a fresh vocabulary permutation pi_B to the EXACT SAME latent cohort as ds (zero cohort shift)."""
    inv_perm_a = np.argsort(ds.vocab_perm)
    perm_b = make_vocab_permutation(perm_b_seed)

    def _re_encode(eps: list[EventEpisode]) -> list[EventEpisode]:
        out: list[EventEpisode] = []
        for ep in eps:
            raw_k = inv_perm_a[ep.event_ids]
            out.append(
                EventEpisode(
                    episode_id=ep.episode_id,
                    event_ids=perm_b[raw_k],
                    dt_ms=ep.dt_ms.copy(),
                    attrs=ep.attrs.copy(),
                    roles=ep.roles.copy(),
                    state=ep.state,
                    cause_masked=ep.cause_masked,
                )
            )
        return out

    def _re_cf(pairs: list[CounterfactualPair]) -> list[CounterfactualPair]:
        out_p: list[CounterfactualPair] = []
        for p in pairs:
            ep_a = _re_encode([p.ep_a])[0]
            ep_b = _re_encode([p.ep_b])[0]
            if p.suite == "order_unigram_matched":
                ha, hb = _tuple_multiset_hash(ep_a), _tuple_multiset_hash(ep_b)
            elif p.suite == "order_bigram_matched":
                ha, hb = _bigram_and_tuple_hash(ep_a), _bigram_and_tuple_hash(ep_b)
            else:
                ha, hb = _dt_shape_hash(ep_a), _dt_shape_hash(ep_b)
            out_p.append(replace(p, ep_a=ep_a, ep_b=ep_b, hash_a=ha, hash_b=hb))
        return out_p

    return AionoscopeFSMDataset(
        vocab_perm=perm_b,
        u_events_a=_re_encode(ds.u_events_a),
        u_events_b_obs=_re_encode(ds.u_events_b_obs),
        u_events_b_indep=_re_encode(ds.u_events_b_indep),
        u_text_states=ds.u_text_states,
        p_align=_re_encode(ds.p_align),
        p_val=_re_encode(ds.p_val),
        p_test_core=_re_encode(ds.p_test_core),
        p_test_core_visible=_re_encode(ds.p_test_core_visible),
        p_test_core_view_b=_re_encode(ds.p_test_core_view_b),
        p_test_comp=_re_encode(ds.p_test_comp),
        cf_unigram=_re_cf(ds.cf_unigram),
        cf_bigram=_re_cf(ds.cf_bigram),
        cf_dt_shape=_re_cf(ds.cf_dt_shape),
        qa_core=_re_encode(ds.qa_core),
    )
