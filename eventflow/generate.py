"""Generative event-sequence analysis.

A next-event model is also a generator: sample from its predicted distribution,
append the sample to the history, and repeat. This module rolls a trained model
forward from held-out prefixes and measures how much the generated
continuations look like the real ones.

Ten measures are computed, covering five aspects of sequence quality. Those
marked [order] are sensitive to event *ordering*, which matters: a generator can
match event frequencies perfectly while producing nonsense orderings, and such
a model must not be called a good sequence generator.

    marginal      JS divergence between unigram event distributions
    sequential    JS divergence between bigram and trigram distributions   [order]
    longer-range  JS divergence between run-length distributions           [order]
                  JS divergence between pairs of events ten steps apart
    diversity     unique 4-gram ratio, duplicate rate, and the share of
                  generated 5-grams found in the training sequences
                  (memorisation check)
    temporal      KS distance between inter-arrival distributions and
                  between burst-length distributions                       [order]

Every statistic that depends on how much text it is computed from (the n-gram
divergences and the unique n-gram ratio) is computed on a generated corpus the
size of the real one, so a difference is a difference between the generator and
the data and not between a large sample and a small one.

Run with:  PYTHONPATH=. python3 -m eventflow.generate
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass

import numpy as np

from . import config as C
from . import data as D
from .models.neural import PAD_GAP, PAD_SEV, NeuralConfig, NeuralModel

N_PREFIX = 300
N_SAMPLES = 20
N_STEPS = 50
PREFIX_CUT = 90


# ---------------------------------------------------------------- metrics --
def _normalise(counter: Counter, keys: list) -> np.ndarray:
    total = sum(counter.values())
    if total == 0:
        return np.full(len(keys), 1.0 / max(len(keys), 1))
    return np.array([counter.get(k, 0) for k in keys], float) / total


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence in bits; 0 identical, 1 maximally different."""
    p = np.clip(p, 1e-12, None)
    p /= p.sum()
    q = np.clip(q, 1e-12, None)
    q /= q.sum()
    m = 0.5 * (p + q)

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        return float((a * (np.log2(a) - np.log2(b))).sum())

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def ngram_counter(sequences: list[np.ndarray], n: int) -> Counter:
    c: Counter = Counter()
    for s in sequences:
        if len(s) >= n:
            for i in range(len(s) - n + 1):
                c[tuple(s[i : i + n])] += 1
    return c


def ngram_js(real: list[np.ndarray], gen: list[np.ndarray], n: int,
             *, match_size: bool = True, seed: int = 0) -> float:
    """JS divergence between the n-gram distributions of two corpora.

    With 20 generated continuations per prefix the generated corpus is twenty
    times larger than the real one. Estimation noise on the smaller side then
    inflates the divergence, which would make every model look worse than it is.
    `match_size` subsamples the generated corpus to the size of the real one so
    both distributions are estimated from the same amount of evidence.
    """
    if match_size and len(gen) > len(real):
        rng = np.random.default_rng(seed)
        gen = [gen[i] for i in rng.choice(len(gen), len(real), replace=False)]
    cr, cg = ngram_counter(real, n), ngram_counter(gen, n)
    keys = sorted(set(cr) | set(cg))
    return js_divergence(_normalise(cr, keys), _normalise(cg, keys))


def lag_pair_counter(sequences: list[np.ndarray], lag: int) -> Counter:
    """Counts of (event at t, event at t + lag) pairs."""
    c: Counter = Counter()
    for s in sequences:
        for a, b in zip(s[:-lag], s[lag:]):
            c[(int(a), int(b))] += 1
    return c


def lag_pair_js(real: list[np.ndarray], gen: list[np.ndarray], lag: int = 10,
                *, match_size: bool = True, seed: int = 0) -> float:
    """JS divergence between the distributions of pairs of events `lag` apart.

    A longer-range companion to the bigram divergence: it asks whether what
    happens ten steps later relates to what happens now the way it does in the
    real continuations.
    """
    if match_size and len(gen) > len(real):
        rng = np.random.default_rng(seed)
        gen = [gen[i] for i in rng.choice(len(gen), len(real), replace=False)]
    cr, cg = lag_pair_counter(real, lag), lag_pair_counter(gen, lag)
    keys = sorted(set(cr) | set(cg))
    return js_divergence(_normalise(cr, keys), _normalise(cg, keys))


def run_lengths(sequences: list[np.ndarray]) -> Counter:
    """Distribution of repeat-run lengths, capped at 10+."""
    c: Counter = Counter()
    for s in sequences:
        if len(s) == 0:
            continue
        length = 1
        for a, b in zip(s[:-1], s[1:]):
            if a == b:
                length += 1
            else:
                c[min(length, 10)] += 1
                length = 1
        c[min(length, 10)] += 1
    return c


def run_length_js(real: list[np.ndarray], gen: list[np.ndarray]) -> float:
    cr, cg = run_lengths(real), run_lengths(gen)
    keys = list(range(1, 11))
    return js_divergence(_normalise(cr, keys), _normalise(cg, keys))


def unique_ngram_ratio(sequences: list[np.ndarray], n: int = 4) -> float:
    """Distinct n-grams divided by all n-grams in a corpus.

    The ratio falls as the corpus grows, because common n-grams repeat, so two
    corpora can only be compared at the same size: see `matched_unique_ratio`.
    """
    c = ngram_counter(sequences, n)
    total = sum(c.values())
    return len(c) / total if total else 0.0


def matched_unique_ratio(events: np.ndarray, n: int = 4) -> float:
    """Unique n-gram ratio of a rollout set at the size of the real corpus.

    `events` has shape (n_prefix, n_samples, n_steps). The real corpus holds one
    continuation per prefix, so the ratio is computed on one sampled
    continuation per prefix, once for each sample index, and averaged. Pooling
    all the samples instead would make any generator look less diverse than the
    data simply because it has n_samples times as many n-grams.
    """
    ratios = [unique_ngram_ratio(list(events[:, j]), n) for j in range(events.shape[1])]
    return float(np.mean(ratios))


def duplicate_rate(sequences: list[np.ndarray]) -> float:
    """Fraction of generated continuations that are exact copies of another."""
    seen = Counter(tuple(s) for s in sequences)
    repeated = sum(v - 1 for v in seen.values() if v > 1)
    return repeated / len(sequences) if sequences else 0.0


def ks_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov statistic."""
    a, b = np.sort(np.asarray(a)), np.sort(np.asarray(b))
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    grid = np.concatenate([a, b])
    ca = np.searchsorted(a, grid, "right") / len(a)
    cb = np.searchsorted(b, grid, "right") / len(b)
    return float(np.abs(ca - cb).max())


def nearest_neighbour_overlap(
    gen: list[np.ndarray], reference: list[np.ndarray], n: int = 5, sample: int = 2000, seed: int = 0
) -> float:
    """Share of generated 5-grams that also occur somewhere in the training set.

    A value close to 1 together with a low unique-n-gram ratio is the signature
    of memorisation; a high value alone only means the model learned the common
    local patterns, which is what it should do.
    """
    rng = np.random.default_rng(seed)
    ref = set(ngram_counter(reference, n))
    picks = rng.choice(len(gen), min(sample, len(gen)), replace=False)
    hit = total = 0
    for i in picks:
        s = gen[i]
        for j in range(max(0, len(s) - n + 1)):
            total += 1
            hit += tuple(s[j : j + n]) in ref
    return hit / total if total else float("nan")


def burst_lengths(events: list[np.ndarray]) -> np.ndarray:
    """Length of each maximal run, as a flat array (order-sensitive statistic)."""
    out = []
    for s in events:
        if len(s) == 0:
            continue
        length = 1
        for a, b in zip(s[:-1], s[1:]):
            if a == b:
                length += 1
            else:
                out.append(length)
                length = 1
        out.append(length)
    return np.array(out, float)


# ------------------------------------------------------------- the driver --
@dataclass
class RolloutSet:
    name: str
    events: np.ndarray          # (n_prefix, n_samples, n_steps)
    gaps: np.ndarray | None     # same shape, in time units

    def flat(self) -> list[np.ndarray]:
        return [row for block in self.events for row in block]


def sample_gaps_in_buckets(buckets: np.ndarray, edges: np.ndarray, rng) -> np.ndarray:
    """Turn generated bucket ids into continuous times.

    Taking the bucket midpoint would collapse every generated gap onto one of
    16 values, which puts a floor under the KS statistic no matter how good the
    generator is. Drawing uniformly inside the bucket keeps the comparison with
    the real, continuous gaps honest; the model only ever claimed bucket-level
    resolution, and this is the most neutral way to spend what it did not say.
    """
    lo = edges[:-1][np.clip(buckets, 0, len(edges) - 2)]
    hi = edges[1:][np.clip(buckets, 0, len(edges) - 2)]
    return lo + rng.random(buckets.shape) * (hi - lo)


def build_prefixes(dataset, seqs: np.ndarray, model: NeuralModel, cut: int = PREFIX_CUT,
                   rng=None, vary_cut: bool = True):
    """Prefix dictionaries plus the real continuation of each prefix.

    When `vary_cut` is set the cut point is drawn per sequence from the test
    prefix range rather than fixed, so the rollouts describe the same regime the
    predictive task is scored on.
    """
    prefixes, real_events, real_gaps = [], [], []
    rng = rng or np.random.default_rng(C.RANDOM_STATE)
    for s in seqs:
        start, end = dataset.starts[s], dataset.ends[s]
        length = end - start
        if length < cut + N_STEPS:
            continue
        if vary_cut:
            cut_s = int(rng.integers(cut, min(length - N_STEPS, 250) + 1))
        else:
            cut_s = cut
        sl = slice(start, start + cut_s)
        gap = dataset.gap[sl]
        bucket = np.where(
            np.isnan(gap), PAD_GAP, np.digitize(np.nan_to_num(gap), model.gap_edges_)
        ).astype(np.int64)
        mu, sd = model.log_gap_stats_
        lg = np.where(np.isnan(gap), 0.0, (np.log(np.clip(gap, 1e-3, None)) - mu) / sd)
        prefixes.append({
            "events": dataset.events[sl],
            "gap_bucket": bucket,
            "log_gap": lg.astype(np.float32),
            "severity": np.full(cut_s, PAD_SEV, np.int64),
        })
        real_events.append(dataset.events[start + cut_s : start + cut_s + N_STEPS])
        real_gaps.append(dataset.gap[start + cut_s : start + cut_s + N_STEPS])
    return prefixes, real_events, real_gaps


def diagnose(
    real_events: list[np.ndarray],
    rollout: RolloutSet,
    real_gaps: list[np.ndarray] | None,
    train_sequences: list[np.ndarray],
) -> dict:
    gen = rollout.flat()
    out = {
        "decoding": rollout.name,
        # marginal behaviour
        "js_unigram": round(ngram_js(real_events, gen, 1), 5),
        # sequential structure (order-sensitive)
        "js_bigram": round(ngram_js(real_events, gen, 2), 5),
        "js_trigram": round(ngram_js(real_events, gen, 3), 5),
        # longer-range structure
        "js_run_length": round(run_length_js(real_events, gen), 5),
        "js_lag10_pairs": round(lag_pair_js(real_events, gen, 10), 5),
        # diversity and memorisation, at the size of the real corpus
        "unique_4gram_ratio_gen": round(matched_unique_ratio(rollout.events, 4), 5),
        "unique_4gram_ratio_real": round(unique_ngram_ratio(real_events, 4), 5),
        "duplicate_rate": round(duplicate_rate(gen), 5),
        "train_5gram_overlap_gen": round(nearest_neighbour_overlap(gen, train_sequences), 5),
        "train_5gram_overlap_real": round(nearest_neighbour_overlap(real_events, train_sequences), 5),
        "mean_distinct_events": round(float(np.mean([len(set(s.tolist())) for s in gen])), 3),
    }
    if real_gaps is not None and rollout.gaps is not None:
        real_flat = np.concatenate([g[~np.isnan(g)] for g in real_gaps])
        gen_flat = rollout.gaps.reshape(-1)
        gen_flat = gen_flat[np.isfinite(gen_flat)]
        out["ks_inter_arrival"] = round(ks_distance(real_flat, gen_flat), 5)
        out["mean_gap_real"] = round(float(real_flat.mean()), 4)
        out["mean_gap_gen"] = round(float(gen_flat.mean()), 4)
        out["ks_burst_length"] = round(
            ks_distance(burst_lengths(real_events), burst_lengths(gen)), 5
        )
    return out


def main() -> None:
    dataset = D.load_train()
    fit, inner, val = D.holdout_split(dataset.n_seq)
    print(f"training the generator on {fit.sum()} sequences")

    # The generator models event identity and the next time gap jointly, and
    # takes no severity input: severity of a generated event is not available
    # at rollout time, so feeding it would create a train/generate mismatch.
    sel = json.loads((C.RESULTS_CSV.parent / "selected_config.json").read_text())
    cfg = NeuralConfig(**{**sel["gru"], "use_time": True, "use_severity": False,
                          "predict_gap": True, "max_epochs": 40})
    model = NeuralModel(cfg).fit(dataset, fit, inner, verbose=True)
    print(f"generator inner log loss {model.best_inner_:.4f} at epoch {model.best_epoch_}")

    # Random selection, not the first N by sequence id. Sequences shorter than
    # cut + N_STEPS cannot supply a real continuation to compare against and are
    # necessarily excluded; the share dropped is reported so the bias is visible.
    rng = np.random.default_rng(C.RANDOM_STATE)
    val_seqs = np.flatnonzero(val)
    eligible = val_seqs[(dataset.lengths[val_seqs] >= PREFIX_CUT + N_STEPS)]
    print(f"{len(eligible)}/{len(val_seqs)} validation sequences are long enough "
          f"({100 * len(eligible) / len(val_seqs):.1f}%)")
    chosen = rng.choice(eligible, min(N_PREFIX, len(eligible)), replace=False)
    prefixes, real_events, real_gaps = build_prefixes(dataset, chosen, model, rng=rng)
    cut_lengths = np.array([len(p["events"]) for p in prefixes])
    print(f"{len(prefixes)} held-out prefixes, lengths {cut_lengths.min()}-{cut_lengths.max()}, "
          f"{N_SAMPLES} continuations of {N_STEPS} steps each")

    # every sequence the generator was trained on, for the memorisation check
    train_sequences = [
        dataset.events[dataset.starts[s] : dataset.ends[s]] for s in np.flatnonzero(fit)
    ]

    edges = None
    settings = [
        ("ancestral (T=1.0)", dict(temperature=1.0)),
        ("temperature 0.7", dict(temperature=0.7)),
        ("temperature 1.3", dict(temperature=1.3)),
        ("top-k = 3", dict(top_k=3)),
        ("greedy", dict(greedy=True)),
    ]
    rows = []
    for name, kw in settings:
        out = model.generate(prefixes, N_STEPS, N_SAMPLES, seed=C.RANDOM_STATE, **kw)
        edges = out.get("bucket_edges", edges)
        gaps = None
        if "gap_buckets" in out:
            gaps = sample_gaps_in_buckets(
                out["gap_buckets"], edges, np.random.default_rng(C.RANDOM_STATE)
            )
        roll = RolloutSet(name, out["events"], gaps)
        row = diagnose(real_events, roll, real_gaps if gaps is not None else None, train_sequences)
        rows.append(row)
        print(f"  {name:20s} JS1 {row['js_unigram']:.4f}  JS2 {row['js_bigram']:.4f}  "
              f"JS3 {row['js_trigram']:.4f}  runlen {row['js_run_length']:.4f}  "
              f"lag10 {row['js_lag10_pairs']:.4f}  "
              f"uniq4 {row['unique_4gram_ratio_gen']:.3f}  dup {row['duplicate_rate']:.3f}",
              flush=True)
        if name == "ancestral (T=1.0)":
            np.save(C.ARTIFACT_DIR / "rollout_events.npy", out["events"])
            np.save(C.ARTIFACT_DIR / "rollout_real.npy", np.array(real_events))

    # ------------------------------------------------------------- control --
    # The real continuations with their events shuffled. Its unigram statistics
    # are exact by construction, so any diagnostic that calls this corpus a good
    # generator is measuring event frequencies and not sequence structure. This
    # is the control that earns the right to call the other diagnostics
    # order-sensitive, measured on the real data rather than argued for.
    shuf_rng = np.random.default_rng(C.RANDOM_STATE + 1)
    n_shuf = 5
    shuf_events = np.stack([
        np.stack([shuf_rng.permutation(r) for _ in range(n_shuf)]) for r in real_events
    ])
    shuf_gaps = None
    if real_gaps is not None:
        shuf_gaps = np.stack([
            np.stack([shuf_rng.permutation(g) for _ in range(n_shuf)]) for g in real_gaps
        ])
    control = RolloutSet("control: shuffled real", shuf_events, shuf_gaps)
    row = diagnose(real_events, control, real_gaps, train_sequences)
    rows.append(row)
    print(f"  {control.name:20s} JS1 {row['js_unigram']:.4f}  JS2 {row['js_bigram']:.4f}  "
          f"JS3 {row['js_trigram']:.4f}  runlen {row['js_run_length']:.4f}  "
          f"lag10 {row['js_lag10_pairs']:.4f}  "
          f"uniq4 {row['unique_4gram_ratio_gen']:.3f}  dup {row['duplicate_rate']:.3f}")

    import pandas as pd
    table = pd.DataFrame(rows)
    C.RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(C.RESULTS_CSV.parent / "generation_diagnostics.csv", index=False)
    print("\n" + table.to_string(index=False))

    # a few representative rollouts next to the real continuation
    examples = []
    out = model.generate(prefixes[:3], N_STEPS, 3, seed=1)
    for i in range(3):
        examples.append({
            "prefix_tail": [C.EVENT_CLASSES[e] for e in prefixes[i]["events"][-8:]],
            "real": [C.EVENT_CLASSES[e] for e in real_events[i][:20]],
            "generated": [[C.EVENT_CLASSES[e] for e in out["events"][i, j, :20]] for j in range(3)],
        })
    (C.RESULTS_CSV.parent / "generation_examples.json").write_text(json.dumps(examples, indent=2))
    print("\nwrote experiments/generation_diagnostics.csv")


if __name__ == "__main__":
    C.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    main()
