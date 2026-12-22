# Aionoscope-FSM

Deterministic timed stochastic automaton generator for benchmarking discrete event-stream self-supervised learning (SSL), compositional generalization, and counterfactual sensitivity — part of the [Aionoscope](https://github.com/langotime/aionoscope) family.

Zero external dependencies beyond **NumPy** and the Python standard library.

## Design Invariants

1. **Opaque non-textual event streams:** Every episode is a variable-length sequence ($L \in [18, 26]$) of opaque integer event IDs $k \in \{0, \dots, 23\}$ passed through an external random bijection $\pi$ (never exposed as strings), continuous inter-event intervals `dt_ms > 0`, 3 decoupled telemetry attributes $a \in \mathbb{R}^3$, and first-appearance canonicalized local entity roles $r \in \{0, 1, 2, 3\}$.
2. **Leak-resistant framing:** Episode lengths are balanced across all 10 behavioral archetypes via label-blind ambient ticks, and terminal outcomes are collapsed into a uniform `ep_end` marker (`cause_masked=True`) so length-only and last-events shortcut probes stay near chance.
3. **30 held-out compositional combinations:** 30 `(archetype, timing_tier, recovery_mode)` combinations are physically excluded from all training, alignment, and validation partitions to test out-of-combination generalization.
4. **Hash-verified counterfactual suites:**
   - `order_unigram_matched`: identical multiset of complete `(k, dt, a, r)` tuples.
   - `order_bigram_matched`: identical tuple multiset **and** identical 1st-order `(k_t, k_{t+1})` bigram transitions.
   - `dt_shape_only`: bitwise-identical `(k, a, r)` sequences, length, total duration, and sorted `dt_ms` multiset, differing only in interval placement.
5. **Label-blind multi-observer views:** Primary SSL views (`multi_obs`) generate noisy observer streams of the same underlying execution via random 15% event thinning and independent timing/attribute jitter.
6. **Multi-style natural-language verbalizer:** Optional verbalizer across 4 seen operational styles (`noc_concise`, `protocol_eng`, `sre_triage`, `impact_brief`) and 2 held-out unseen styles (`unseen_a`, `unseen_b`), plus deterministic slot extraction.

## Installation

```bash
pip install git+https://github.com/langotime/aionoscope-fsm.git
```

## Quick Start

```python
from aionoscope_fsm import build_dataset, verify_counterfactual_hashes

ds = build_dataset(
    seed=42,
    n_u_events=2000,
    n_u_text=1000,
    n_align=400,
    n_val=200,
    n_test_per_arch=40,
    n_cf_per_suite=50,
    n_comp_per_combo=4,
    n_qa=100,
)

# Verify bit-exact counterfactual invariants
for name, pairs in [
    ("unigram", ds.cf_unigram),
    ("bigram", ds.cf_bigram),
    ("dt_shape", ds.cf_dt_shape),
]:
    verify_counterfactual_hashes(pairs)
    print(f"{name}: {len(pairs)} verified pairs")

ep = ds.u_events_a[0]
print("Archetype:", ep.state.archetype, "Length:", len(ep.event_ids))
```

## Related Repositories

- [langotime/aionoscope](https://github.com/langotime/aionoscope) — PyTorch-native continuous time-series generator with Process → View separation.
- [langotime/stable-ssl-losses](https://github.com/langotime/stable-ssl-losses) — Practical anti-collapse SSL losses and cross-domain benchmarks using `aionoscope-fsm`.

## License

MIT License.
