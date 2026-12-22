"""Diverse multi-style natural-language verbalizer & deterministic slot extractor for Aionoscope-FSM.

Zero rigid ``key=value`` templates:
  - 4 seen operational styles (``noc_concise``, ``protocol_eng``, ``sre_triage``, ``impact_brief``)
    with varied clause ordering, phrasing, and operational tone.
  - 2 held-out unseen styles:
      * ``unseen_a``: structural/syntactic rewrite over shared domain WordPiece vocabulary
        (fair test for from-scratch Text-JEPA).
      * ``unseen_b``: lexically varied analyst prose (tests warm-started Text-JEPA & BGE).
  - Clean ASCII entity pointers (``ENT0``, ``ENT1``, ``ENT2``) that round-trip cleanly with
    zero ``[UNK]`` tokens in both ``bert-base-uncased`` and ``Qwen3-4B-Base``.
"""

from __future__ import annotations

import re
from typing import Any

from .generator import LatentState

SEEN_STYLES: tuple[str, ...] = ("noc_concise", "protocol_eng", "sre_triage", "impact_brief")
UNSEEN_STYLES: tuple[str, ...] = ("unseen_a", "unseen_b")

_ARCH_PHRASES: dict[str, dict[str, list[str]]] = {
    "clean_straight_through": {
        "noc_concise": [
            "nominal straight-through execution toward {ent} with smooth handshake",
            "clean uninterrupted procedure on {ent} progressing directly through setup",
        ],
        "protocol_eng": [
            "the state machine advanced cleanly from initiation through preparation and synchronization on {ent}",
            "standard progression occurred across initialization, measurement, and direct transfer onto {ent}",
        ],
        "sre_triage": [
            "healthy baseline trace targeting {ent} with zero retry loops or stall indicators",
            "baseline nominal transaction toward {ent} showing steady progression and no anomalies",
        ],
        "impact_brief": [
            "service remained stable during a direct, uneventful transition to {ent}",
            "ordinary traffic handling with {ent} completed smoothly without user disruption",
        ],
        "unseen_a": [
            "moving directly across initialization and execution, {ent} handled a clean straight-through procedure",
        ],
        "unseen_b": [
            "without detours or retries, traffic flowed smoothly along the nominal path into {ent}",
        ],
    },
    "retry_backoff_recovery": {
        "noc_concise": [
            "transient fault on {ent} followed by {cnt} exponentially spaced backoff retries",
            "paced backoff retry sequence ({cnt} attempts) toward {ent} with widening intervals",
        ],
        "protocol_eng": [
            "after initial rejection at {ent}, the initiator executed {cnt} retries with exponentially increasing backoff pauses",
            "repeated preparation attempts toward {ent} ({cnt} cycles) showed progressively longer backoff intervals before progressing",
        ],
        "sre_triage": [
            "controlled retry-with-backoff episode on {ent} spanning {cnt} widening attempts",
            "intermittent transient contention at {ent} triggered {cnt} backoff-paced retries",
        ],
        "impact_brief": [
            "brief delay while {cnt} progressively spaced retry attempts worked around a transient hiccup on {ent}",
            "temporary slowdown toward {ent} as {cnt} exponentially backed-off retries negotiated execution",
        ],
        "unseen_a": [
            "spanning {cnt} widening backoff intervals, repeated retries toward {ent} navigated a transient fault",
        ],
        "unseen_b": [
            "gradually lengthening gaps separated {cnt} cautious reattempts aimed at {ent} after a brief snag",
        ],
    },
    "retry_storm_exhaustion": {
        "noc_concise": [
            "rapid fixed-interval retry storm hammering {ent} across {cnt} tight bursts",
            "aggressive retry amplification burst on {ent} ({cnt} rapid attempts) driving escalation",
        ],
        "protocol_eng": [
            "the initiator fired {cnt} tightly packed retries toward {ent} without backoff, escalating under load",
            "unthrottled retry storm against {ent} repeated at short constant intervals ({cnt} cycles) before escalating",
        ],
        "sre_triage": [
            "positive-feedback retry storm hitting {ent} with {cnt} back-to-back tight retries and high load",
            "tight-loop retry exhaustion targeting {ent} ({cnt} bursts) causing control-plane saturation",
        ],
        "impact_brief": [
            "severe flood of {cnt} rapid retries toward {ent} overloaded the path and triggered escalation",
            "runaway retry storm targeting {ent} ({cnt} fast loops) starved capacity without backoff",
        ],
        "unseen_a": [
            "without backoff pacing, {cnt} rapid fixed-interval retry bursts saturated {ent} and escalated",
        ],
        "unseen_b": [
            "relentless rapid-fire reattempts ({cnt} tight cycles) hammered {ent} until escalation fired",
        ],
    },
    "ping_pong_oscillation": {
        "noc_concise": [
            "ping-pong oscillation bouncing {cnt} times between {ent} and {alt}",
            "unstable alternating handoff loop ({cnt} switches) flapping between {ent} and {alt}",
        ],
        "protocol_eng": [
            "repeated bidirectional state transitions alternated {cnt} times between {ent} and {alt} under marginal dominance",
            "the session oscillated back and forth between {ent} and {alt} across {cnt} ping-pong switch cycles",
        ],
        "sre_triage": [
            "flapping ping-pong regime between {ent} and {alt} with {cnt} rapid alternating switches",
            "unstable mobility oscillation bouncing {cnt} cycles between {ent} and {alt}",
        ],
        "impact_brief": [
            "jittery connectivity as traffic bounced repeatedly ({cnt} times) between {ent} and {alt}",
            "frequent back-and-forth switching ({cnt} oscillations) between {ent} and {alt} destabilized the link",
        ],
        "unseen_a": [
            "bouncing repeatedly across {cnt} alternating switches, control flapped between {ent} and {alt}",
        ],
        "unseen_b": [
            "traffic seesawed {cnt} times back and forth between {ent} and {alt} with no stable anchor",
        ],
    },
    "silent_timeout_hang": {
        "noc_concise": [
            "silent timeout hang stalling on {ent} with prolonged inactivity gap",
            "unresponsive silent stall at {ent} showing multi-second quiet wait before escalation",
        ],
        "protocol_eng": [
            "after normal preparation toward {ent}, the transaction entered a prolonged silent wait with no intermediate error before escalating",
            "extended silent timeout hang occurred while awaiting response from {ent} across multi-second idle gaps",
        ],
        "sre_triage": [
            "black-hole silent timeout stall on {ent} marked by long dead air and zero retry traffic",
            "hanging session on {ent} stuck in silent wait until timeout escalation triggered",
        ],
        "impact_brief": [
            "frozen connection waiting silently on {ent} across a long multi-second stall",
            "prolonged unresponsive hang toward {ent} halted progress without explicit error signals",
        ],
        "unseen_a": [
            "following normal setup, prolonged silent inactivity stalled progress on {ent} until timeout escalation",
        ],
        "unseen_b": [
            "dead silence hung over the session waiting on {ent} for seconds before an eventual timeout trigger",
        ],
    },
    "missing_transition_no_ho": {
        "noc_concise": [
            "missing transition no-handover fault: {cnt} strong measurements toward {ent} with no preparation",
            "absent preparation transition despite {cnt} strong peer triggers favoring {ent}, followed by re-init",
        ],
        "protocol_eng": [
            "despite {cnt} consecutive measurement reports showing strong margin toward {ent}, no preparation command fired before link loss and re-establishment on {ent}",
            "missing neighbor transition on {ent}: {cnt} qualifying trigger reports received zero preparation response, forcing silent drop and fresh setup",
        ],
        "sre_triage": [
            "no-handover configuration gap toward {ent}: {cnt} strong measurements ignored until link loss forced re-init",
            "missing mobility transition to {ent} after {cnt} repeated qualifying reports without preparation",
        ],
        "impact_brief": [
            "connection suffered avoidable drop after {cnt} strong signals toward {ent} failed to trigger a handover",
            "uninitiated transfer toward {ent} despite {cnt} clear trigger reports caused link loss and reconnection",
        ],
        "unseen_a": [
            "although {cnt} strong measurement triggers favored {ent}, preparation never fired and link loss forced re-establishment",
        ],
        "unseen_b": [
            "repeated qualifying reports ({cnt}) pointed clearly to {ent}, yet no handoff command arrived before dropout",
        ],
    },
    "downstream_slowdown_cascade": {
        "noc_concise": [
            "downstream slowdown cascade building latency across {cnt} queued steps on {ent} while {alt} stayed fast",
            "localized downstream congestion on {ent} ({cnt} progressively slower calls) with healthy parallel branch {alt}",
        ],
        "protocol_eng": [
            "latency inflated progressively across {cnt} sequential queue stages on downstream node {ent}, whereas parallel branch {alt} remained nominal",
            "cascading downstream slowdown concentrated on {ent} ({cnt} lengthening queue steps) while {alt} completed cleanly",
        ],
        "sre_triage": [
            "critical-path downstream bottleneck isolated to {ent} over {cnt} escalating queue intervals; {alt} unaffected",
            "progressive downstream queueing slowdown on {ent} ({cnt} worsening steps) with {alt} healthy",
        ],
        "impact_brief": [
            "end-to-end response stretched as downstream dependency {ent} slowed steadily across {cnt} steps while {alt} stayed normal",
            "rising latency driven strictly by downstream saturation on {ent} ({cnt} queuing phases), sparing {alt}",
        ],
        "unseen_a": [
            "while parallel branch {alt} remained healthy, progressive queueing slowdown accumulated across {cnt} steps on {ent}",
        ],
        "unseen_b": [
            "sluggishness snowballed over {cnt} queued calls inside downstream node {ent} even as {alt} ran normally",
        ],
    },
    "partial_branch_rollback": {
        "noc_concise": [
            "partial branch commit on {alt} rolled back after fault escalation on {ent}",
            "split-branch failure on {ent} forcing compensating rollback of committed work on {alt}",
        ],
        "protocol_eng": [
            "after branch {alt} completed preparation and committed cleanly, peer branch {ent} escalated and triggered a compensating rollback on {alt}",
            "partial multi-branch execution succeeded on {alt} then failed on {ent}, invoking rollback synchronization",
        ],
        "sre_triage": [
            "partial commit rollback: {alt} succeeded initially before {ent} failed and forced rollback undo",
            "distributed branch mismatch where {ent} escalation rolled back prior progress on {alt}",
        ],
        "impact_brief": [
            "transaction was undone via rollback on {alt} after the companion step on {ent} failed",
            "work already completed on {alt} had to be reversed when {ent} hit an unrecoverable step",
        ],
        "unseen_a": [
            "after {alt} committed cleanly, escalation on companion branch {ent} triggered a compensating rollback",
        ],
        "unseen_b": [
            "an error inside {ent} forced the workflow to unwind and roll back earlier progress saved on {alt}",
        ],
    },
    "burst_contention_recovery": {
        "noc_concise": [
            "short burst contention spike ({cnt} queued hits) on {ent} followed by backoff drain",
            "transient queue burst on {ent} ({cnt} rapid contention steps) draining cleanly after pause",
        ],
        "protocol_eng": [
            "a sudden burst of {cnt} high-load contention events hit {ent}, followed by a controlled drain pause and resumed execution",
            "bursty queueing saturation on {ent} across {cnt} compressed arrivals subsided after backoff drain",
        ],
        "sre_triage": [
            "microburst queue contention on {ent} ({cnt} tight spikes) clearing after a brief drain interval",
            "short-lived contention burst at {ent} spanning {cnt} crowded queue events before draining",
        ],
        "impact_brief": [
            "momentary congestion spike ({cnt} queue bursts) on {ent} cleared smoothly once traffic drained",
            "brief queuing surge at {ent} ({cnt} burst intervals) eased after a short pause",
        ],
        "unseen_a": [
            "following {cnt} tightly compressed contention spikes on {ent}, a drain pause restored throughput",
        ],
        "unseen_b": [
            "a sudden squall of {cnt} crowded queue hits battered {ent} briefly before draining away",
        ],
    },
    "premature_early_fallback": {
        "noc_concise": [
            "premature early fallback onto {ent} triggered despite strong healthy serving margin",
            "overly aggressive fallback switch to {ent} while primary signal quality remained high",
        ],
        "protocol_eng": [
            "although serving quality remained well above nominal floor, an aggressive threshold forced premature fallback execution onto {ent}",
            "early fallback transition diverted traffic to {ent} despite adequate serving margin and low load",
        ],
        "sre_triage": [
            "misconfigured premature fallback pushing a healthy session onto {ent} unnecessarily",
            "aggressive early fallback to {ent} firing while serving signal margin was still strong",
        ],
        "impact_brief": [
            "traffic was unnecessarily offloaded to fallback peer {ent} even though primary quality was healthy",
            "premature downgrade onto {ent} occurred despite strong primary signal conditions",
        ],
        "unseen_a": [
            "despite healthy serving signal quality, an overly aggressive threshold triggered premature fallback to {ent}",
        ],
        "unseen_b": [
            "traffic jumped early onto fallback target {ent} even though the primary link still looked strong",
        ],
    },
}

_TIMING_PHRASES: dict[str, list[str]] = {
    "low": [
        "low timing severity",
        "mild timing pressure and modest intervals",
        "low latency severity",
        "minimal delay impact",
        "low timing severity overall",
        "modest pace with minor lag",
        "light pacing overhead",
        "brief sub-threshold interval slack",
    ],
    "moderate": [
        "moderate timing severity",
        "moderate timing stretch and noticeable delay",
        "moderate latency severity",
        "noticeable delay impact",
        "moderate timing stretch overall",
        "noticeable slowdown in pacing",
        "elevated interval stretch",
        "clear moderate queuing lag",
    ],
    "severe": [
        "severe timing severity",
        "severe timing degradation and heavy latency inflation",
        "severe latency severity",
        "heavy delay impact",
        "severe timing degradation overall",
        "heavy sluggishness across intervals",
        "extreme timing degradation",
        "pronounced severe interval inflation",
    ],
}

_RECOVERY_PHRASES: dict[str, list[str]] = {
    "recovered": [
        "ending in full recovery",
        "with the session reaching synchronized recovery",
        "outcome: recovered cleanly",
        "service recovered cleanly afterward",
        "ultimately concluding in full recovery",
        "before settling back into healthy operation",
        "reaching full operational recovery",
        "returning to recovered baseline health",
    ],
    "degraded_persist": [
        "leaving persistent degradation",
        "with degraded queue pressure persisting through the window",
        "outcome: degraded state persisted",
        "elevated degradation persisted afterward",
        "ultimately leaving degraded persistence",
        "while sluggishness lingered onward",
        "remaining in persistent degraded state",
        "with lingering degraded load afterward",
    ],
    "aborted": [
        "ending in an aborted drop",
        "terminating in escalation and unrecovered abort",
        "outcome: aborted without recovery",
        "the session aborted without recovering",
        "ultimately concluding in an aborted termination",
        "and finally broke off without recovering",
        "culminating in an unrecovered abort",
        "closing with an aborted session termination",
    ],
}


def _cap_first(text: str) -> str:
    return (text[0].upper() + text[1:]) if text else text


def verbalize_state(state: LatentState, style: str, variant_idx: int = 0) -> str:
    """Render a richly varied natural-language caption for latent state z in the requested style.

    Incorporates continuous operational telemetry descriptors (load band, serving headroom) so
    512-item alignment pools have >95% unique surface strings without encoding raw class numbers.
    """
    ent = f"ENT{state.target_entity}"
    alt = f"ENT{2 if state.target_entity == 1 else 1}"
    templates = _ARCH_PHRASES[state.archetype][style]
    core = templates[variant_idx % len(templates)].format(
        ent=ent, alt=alt, cnt=state.retry_count
    )
    style_idx = (list(SEEN_STYLES) + list(UNSEEN_STYLES)).index(style)
    t_pool = _TIMING_PHRASES[state.timing_tier]
    r_pool = _RECOVERY_PHRASES[state.recovery_mode]
    # Select timing & recovery phrases orthogonally across variant_idx to break rigid n-gram coupling
    t_str = t_pool[(style_idx + variant_idx) % len(t_pool)]
    r_str = r_pool[(style_idx + (variant_idx // 2)) % len(r_pool)]

    load_desc = (
        "under heavy queue load"
        if state.load_frac >= 0.72
        else ("under moderate load" if state.load_frac >= 0.42 else "under light resource load")
    )
    margin_desc = (
        "with positive primary margin"
        if state.margin_db >= 2.0
        else ("with tight balanced margin" if state.margin_db >= -3.0 else "with weak negative margin")
    )
    ctx_clauses = [
        f"{load_desc} and {margin_desc}",
        f"{margin_desc}, {load_desc}",
        f"operating {load_desc}",
        f"observed {margin_desc}",
    ]
    ctx = ctx_clauses[(variant_idx + int(round(abs(state.margin_db)))) % len(ctx_clauses)]

    if style == "noc_concise":
        return f"{_cap_first(core)} ({ctx}); {t_str}, {r_str}."
    if style == "protocol_eng":
        return f"{_cap_first(core)} {ctx}, exhibiting {t_str} and {r_str}."
    if style == "sre_triage":
        return f"{_cap_first(core)} [{t_str}; {ctx}]; {r_str}."
    if style == "impact_brief":
        return f"{_cap_first(core)} {ctx} with {t_str}; {r_str}."
    if style == "unseen_a":
        return f"Under {t_str} and {ctx}, {core}, {r_str}."
    if style == "unseen_b":
        return f"Observed {t_str} ({ctx}): {core}, {r_str}."
    raise ValueError(f"Unknown style: {style}")


def verbalize_all_seen_views(state: LatentState) -> list[str]:
    """Return 4 distinct seen-style natural-language views for Text-JEPA training."""
    # Vary template variant deterministically from episode_id hash
    h = sum(ord(c) for c in state.episode_id)
    return [verbalize_state(state, st, variant_idx=(h + i)) for i, st in enumerate(SEEN_STYLES)]


def verbalize_counterfactual(
    suite: str, motif_family: str, label_a: str, label_b: str, target_entity: int, idx: int
) -> tuple[str, str, str, str]:
    """Return (caption_a_seen, caption_b_seen, caption_a_unseen, caption_b_unseen) for counterfactuals."""
    ent = f"ENT{target_entity}"
    alt = f"ENT{2 if target_entity == 1 else 1}"
    if suite == "order_unigram_matched":
        map_text = {
            "degradation_before_stable": (
                f"Stressful retry and congestion on {ent} occurred first, before nominal transfer on {alt}.",
                f"First {ent} endured congestion and retries, and only afterward did {alt} execute a clean transfer.",
            ),
            "stable_before_degradation": (
                f"Nominal transfer on {alt} succeeded first, before late retry and congestion hit {ent}.",
                f"First {alt} executed a clean transfer, and only afterward did {ent} endure congestion and retries.",
            ),
            "retry_before_transfer": (
                f"Retry escalation on {ent} preceded the clean synchronization path on {alt}.",
                f"Prior to clean synchronization on {alt}, {ent} went through retry escalation.",
            ),
            "transfer_before_retry": (
                f"Clean synchronization on {alt} preceded the late retry escalation on {ent}.",
                f"Prior to late retry escalation on {ent}, {alt} completed clean synchronization.",
            ),
            "congestion_before_probe": (
                f"Queue congestion on {ent} happened earlier, followed by nominal probing on {alt}.",
                f"Early queue congestion struck {ent} before nominal probing ran on {alt}.",
            ),
            "probe_before_congestion": (
                f"Nominal probing on {alt} happened earlier, followed by late queue congestion on {ent}.",
                f"Early nominal probing ran on {alt} before late queue congestion struck {ent}.",
            ),
            "fallback_before_sync": (
                f"Escalated fault handling on {ent} came before healthy synchronization on {alt}.",
                f"Before healthy synchronization on {alt}, escalated fault handling ran on {ent}.",
            ),
            "sync_before_fallback": (
                f"Healthy synchronization on {alt} came before late fault escalation on {ent}.",
                f"Before late fault escalation on {ent}, healthy synchronization ran on {alt}.",
            ),
        }
        ca_s, ca_u = map_text[label_a]
        cb_s, cb_u = map_text[label_b]
        return ca_s, cb_s, ca_u, cb_u

    if suite == "order_bigram_matched":
        map_big = {
            "early_oscillation_then_escalation": (
                f"Early ping-pong switch oscillation on {ent} preceded late escalation.",
                f"First {ent} oscillated in an early ping-pong switch loop, followed afterward by escalation.",
            ),
            "early_escalation_then_oscillation": (
                f"Early escalation on {ent} fired first, followed afterward by late ping-pong switch oscillation.",
                f"First an early escalation fired on {ent}, and only later did it oscillate in a ping-pong loop.",
            ),
            "early_retry_loop_then_rollback": (
                f"Early retry-backoff cycling on {ent} occurred before late rollback compensation.",
                f"First {ent} looped through retries and backoff, and afterward rollback compensation triggered.",
            ),
            "early_rollback_then_retry_loop": (
                f"Early rollback compensation occurred first, before late retry-backoff cycling on {ent}.",
                f"First rollback compensation triggered, and afterward {ent} looped through retries and backoff.",
            ),
            "early_queue_cycle_then_fallback": (
                f"Early queue-wait cycling on {ent} preceded the late fallback switch.",
                f"First {ent} cycled through queueing and waiting, followed later by a fallback switch.",
            ),
            "early_fallback_then_queue_cycle": (
                f"Early fallback switching occurred first, followed later by queue-wait cycling on {ent}.",
                f"First a fallback switch fired, and afterward {ent} cycled through queueing and waiting.",
            ),
            "early_probe_cycle_then_branch": (
                f"Early measurement-prep cycling on {ent} preceded the late branch confirmation.",
                f"First {ent} cycled through measurements and preparation, followed later by branch confirmation.",
            ),
            "early_branch_then_probe_cycle": (
                f"Early branch confirmation occurred first, followed later by measurement-prep cycling on {ent}.",
                f"First branch confirmation completed, and afterward {ent} cycled through measurements and preparation.",
            ),
        }
        ca_s, ca_u = map_big[label_a]
        cb_s, cb_u = map_big[label_b]
        return ca_s, cb_s, ca_u, cb_u

    if suite == "dt_shape_only":
        map_dt = {
            "increasing_exponential_backoff": (
                f"Retry intervals on {ent} widened exponentially from rapid initial attempts to long final backoff pauses.",
                f"Pacing on {ent} started fast and stretched progressively into wide exponential backoff gaps.",
            ),
            "front_loaded_initial_stall": (
                f"A long initial stall hit {ent} up front, followed by progressively faster rapid-fire retry recovery.",
                f"Pacing on {ent} opened with heavy front-loaded delay and accelerated into rapid short intervals.",
            ),
            "early_stall_then_rapid_drain": (
                f"An early prolonged stall on {ent} gave way to a steady fast drain across subsequent steps.",
                f"Heavy initial waiting on {ent} cleared quickly into rapid consecutive transitions.",
            ),
            "rapid_start_then_late_stall": (
                f"Rapid initial progress on {ent} slowed sharply into a prolonged late stall.",
                f"Fast early transitions on {ent} deteriorated into heavy late waiting.",
            ),
            "mid_procedure_transient_stall": (
                f"Fast start and finish on {ent} bracketed a transient mid-procedure stall.",
                f"Delay on {ent} concentrated strictly in the middle of the procedure between quick boundaries.",
            ),
            "split_boundary_delays": (
                f"Delays on {ent} concentrated at the beginning and end around a fast middle burst.",
                f"A rapid mid-procedure burst on {ent} sat between slow opening and closing transitions.",
            ),
        }
        ca_s, ca_u = map_dt[label_a]
        cb_s, cb_u = map_dt[label_b]
        return ca_s, cb_s, ca_u, cb_u

    raise ValueError(f"Unknown counterfactual suite: {suite}")


# Deterministic slot extractor (validated >= 0.98 P/R in unit tests before Level-2 eval)
_ARCH_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("retry_storm_exhaustion", re.compile(r"retry storm|retry amplification|unthrottled retry|runaway retry|tight-loop retry|rapid-fire reattempts|tightly packed retries|without backoff|rapid retries", re.I)),
    ("burst_contention_recovery", re.compile(r"burst contention|queue burst|microburst|contention burst|queuing surge|crowded queue|contention spikes|bursty queueing|congestion spike|high-load contention", re.I)),
    ("retry_backoff_recovery", re.compile(r"backoff retr|backoff paus|backoff interval|backoff-paced|retry-with-backoff|widening (?:backoff )?intervals|exponentially (?:spaced|increasing|backed-off)|lengthening gaps|progressively spaced retry|widening attempts", re.I)),
    ("ping_pong_oscillation", re.compile(r"ping-pong|oscillat|alternat(?:ed|ing) (?:\d+ times|handoff|switch)|flapping|bounced repeatedly|seesawed|back-and-forth", re.I)),
    ("silent_timeout_hang", re.compile(r"silent timeout|silent stall|silent wait|dead air|dead silence|prolonged silent|unresponsive hang|frozen connection", re.I)),
    ("missing_transition_no_ho", re.compile(r"missing transition|no-handover|absent preparation|no preparation|preparation never fired|missing neighbor|missing mobility|failed to trigger a handover|uninitiated transfer|no handoff command", re.I)),
    ("downstream_slowdown_cascade", re.compile(r"downstream slowdown|downstream congestion|downstream bottleneck|downstream dependency|downstream saturation|downstream node|progressive queueing slowdown|downstream queueing", re.I)),
    ("partial_branch_rollback", re.compile(r"roll(?:ed)? back|rollback|unwind|reversed when", re.I)),
    ("premature_early_fallback", re.compile(r"premature (?:early )?fallback|aggressive (?:early )?fallback|early fallback|unnecessarily offloaded|premature downgrade|jumped early onto fallback|fallback execution", re.I)),
    ("clean_straight_through", re.compile(r"straight-through|clean uninterrupted|advanced cleanly|standard progression|healthy baseline|baseline nominal|uneventful transition|completed smoothly|nominal path", re.I)),
]

_TIMING_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("severe", re.compile(r"severe (?:timing|latency|interval)|heavy (?:delay|latency|sluggishness)|extreme timing", re.I)),
    ("moderate", re.compile(r"moderate (?:timing|latency|queuing)|noticeable (?:delay|slowdown)|elevated interval stretch", re.I)),
    ("low", re.compile(r"low (?:timing|latency)|mild timing|minimal delay|minor lag|modest pace|light pacing|sub-threshold interval", re.I)),
]

_RECOVERY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("aborted", re.compile(r"abort|without recover|broke off", re.I)),
    ("degraded_persist", re.compile(r"degrad(?:ed|ation) (?:queue pressure |state |load )?persist|persistent degradation|persistent degraded|degraded persistence|lingered onward|lingering degraded", re.I)),
    ("recovered", re.compile(r"full recovery|full operational recovery|recovered cleanly|recovered baseline|synchronized recovery|healthy operation", re.I)),
]

_ENT_RE = re.compile(r"\bENT(\d+)\b", re.I)

# Role-sensitive entity order cues for multi-entity archetypes
_ROLE_ARCHS = frozenset({"ping_pong_oscillation", "downstream_slowdown_cascade", "partial_branch_rollback"})


def extract_fsm_slots(text: str) -> dict[str, Any]:
    """Deterministically extract structured factual slots from an FSM caption."""
    arch = None
    for name, pat in _ARCH_PATTERNS:
        if pat.search(text):
            arch = name
            break

    timing = None
    for name, pat in _TIMING_PATTERNS:
        if pat.search(text):
            timing = name
            break

    recovery = None
    for name, pat in _RECOVERY_PATTERNS:
        if pat.search(text):
            recovery = name
            break

    ents = [int(m.group(1)) for m in _ENT_RE.finditer(text)]
    primary_ent = ents[0] if ents else None
    unique_ents = sorted(set(ents))

    # Determine role-assigned primary target entity vs healthy/rolled-back alternate entity
    role_target_ent = primary_ent
    role_alt_ent = None
    if arch in ("downstream_slowdown_cascade", "partial_branch_rollback") and len(unique_ents) >= 2:
        m_fault_ent = re.search(
            r"(?:downstream (?:node|dependency|congestion|slowdown|saturation|bottleneck|queueing)[^.]{0,55}?\bENT(\d+)\b|"
            r"(?:fault escalation|split-branch failure|error inside|companion step|companion branch|peer branch)\s+(?:on\s+|in\s+|inside\s+)?ENT(\d+)\b|"
            r"(?:failed|failure|escalated)\s+on\s+ENT(\d+)\b|"
            r"\bENT(\d+)\b\s+(?:slowed steadily|ran slowly|escalated|escalation|failed|hit an unrecoverable|was\s+at\s+fault|suffered\s+a\s+fault))",
            text,
            re.I,
        )
        m_ok_ent = re.search(
            r"(?:while\s+(?:parallel\s+branch\s+)?ENT(\d+)\s+(?:remained|stayed|completed|committed|succeeded|ran\s+normally|was\s+(?:fast|normal|healthy|nominal|unaffected))|"
            r"(?:commit|saved|completed|succeeded|stayed\s+(?:fast|normal|healthy)|rolled back|rollback(?:\s+of\s+committed\s+work)?|sparing)\s+(?:on\s+)?ENT(\d+)|"
            r"(?:parallel\s+branch|prior\s+progress\s+on)\s+ENT(\d+)\b|"
            r"ENT(\d+)\s+(?:remained|stayed|completed|committed|succeeded|was\s+successful|ran normally|unaffected|healthy))",
            text,
            re.I,
        )
        if m_fault_ent:
            role_target_ent = int(next(g for g in m_fault_ent.groups() if g is not None))
        if m_ok_ent:
            role_alt_ent = int(next(g for g in m_ok_ent.groups() if g is not None))
        if m_fault_ent and role_alt_ent is None and len(unique_ents) == 2:
            other = [e for e in unique_ents if e != role_target_ent]
            role_alt_ent = other[0] if other else None
        elif m_ok_ent and not m_fault_ent and len(unique_ents) == 2:
            other = [e for e in unique_ents if e != role_alt_ent]
            role_target_ent = other[0] if other else role_target_ent
        elif not m_fault_ent and not m_ok_ent:
            # Fail closed instead of guessing first-mention when 2-entity roles are ambiguous
            role_target_ent = None
            role_alt_ent = None

    return {
        "archetype": arch,
        "timing_tier": timing,
        "recovery_mode": recovery,
        "primary_entity": role_target_ent,
        "alt_entity": role_alt_ent,
        "entities": unique_ents,
    }


def score_slot_extraction(pred_text: str, state: LatentState) -> dict[str, float]:
    """Compute factual slot accuracy, composite F1, and hallucinated-entity rate."""
    slots = extract_fsm_slots(pred_text)
    arch_ok = float(slots["archetype"] == state.archetype)
    timing_ok = float(slots["timing_tier"] == state.timing_tier)
    rec_ok = float(slots["recovery_mode"] == state.recovery_mode)

    expected_alt = 2 if state.target_entity == 1 else 1
    if state.archetype in ("downstream_slowdown_cascade", "partial_branch_rollback"):
        # Require BOTH entities present and target/alt roles disambiguated & not swapped
        ent_present = float(
            state.target_entity in slots["entities"]
            and expected_alt in slots["entities"]
            and slots["primary_entity"] == state.target_entity
            and slots["alt_entity"] == expected_alt
        )
        allowed_ents = {state.target_entity, expected_alt}
    elif state.archetype == "ping_pong_oscillation":
        ent_present = float(
            state.target_entity in slots["entities"] and expected_alt in slots["entities"]
        )
        allowed_ents = {state.target_entity, expected_alt}
    else:
        # Single-target archetype: target entity must be mentioned and match primary_entity
        ent_present = float(
            state.target_entity in slots["entities"]
            and slots["primary_entity"] == state.target_entity
        )
        allowed_ents = {state.target_entity}

    hallucinated = float(any(e not in allowed_ents for e in slots["entities"]))
    omitted_ent = float(len(slots["entities"]) == 0)

    # Strict composite F1: false/hallucinated/swapped entities reduce precision!
    n_correct = arch_ok + timing_ok + rec_ok + (ent_present * (1.0 - hallucinated))
    n_pred = (
        float(slots["archetype"] is not None)
        + float(slots["timing_tier"] is not None)
        + float(slots["recovery_mode"] is not None)
        + float(len(slots["entities"]) > 0 or hallucinated > 0)
    )
    prec = n_correct / n_pred if n_pred > 0 else 0.0
    rec = n_correct / 4.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "archetype_acc": arch_ok,
        "timing_acc": timing_ok,
        "recovery_acc": rec_ok,
        "entity_recall": ent_present * (1.0 - hallucinated),
        "slot_precision": prec,
        "slot_recall": rec,
        "composite_slot_f1": f1,
        "hallucinated_entity": hallucinated,
        "omitted_entity": omitted_ent,
    }
