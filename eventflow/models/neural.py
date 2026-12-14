"""Deep sequence models: recurrent, attention-based and convolutional.

All are trained the same way -- next-event prediction at every position of
every training sequence, teacher forced -- so the only thing that differs
between them is how the prefix is summarised:

* `gru` / `lstm` compress the prefix into a fixed-size recurrent state;
* `transformer`  attends over the whole prefix, selecting what to look at.
                 Position enters either as a learned absolute embedding added
                 to the input, or as a rotation of the queries and keys
                 (`pos_encoding="rotary"`), which makes attention depend on
                 how far apart two events are rather than on where they sit;
* `tcn`          stacks dilated causal convolutions, so each output sees a
                 fixed window of the past that doubles with every block.

All can optionally take the inter-event gap and the severity as extra inputs,
and can optionally carry a second head that predicts the next gap bucket, which
is what the generative analysis uses to roll out event *and* time.

Every parameter is trained from scratch on the project training data. There are
no pretrained weights or embeddings anywhere in this file.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import config as C
from ..data import SequenceData

PAD_EVENT = C.N_CLASSES          # embedding row used for padding / "before start"
PAD_GAP = C.N_GAP_BUCKETS + 1    # gap bucket id for "no previous gap" / padding
PAD_SEV = C.N_SEVERITY           # severity id for padding


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@dataclass
class NeuralConfig:
    kind: str = "gru"                 # "gru" | "lstm" | "transformer" | "tcn"
    d_model: int = 256
    n_layers: int = 2
    n_heads: int = 4
    emb_dim: int = 64
    dropout: float = 0.15
    ff_mult: int = 4
    kernel_size: int = 3              # tcn: taps per convolution
    pos_encoding: str = "learned"     # transformer: "learned" | "rotary"
    # "torch" is nn.TransformerEncoder. "own" is the block defined in this file,
    # which rotary positions need because the rotation happens inside attention.
    # Running "own" with learned positions is the control for that swap.
    attention_impl: str = "torch"

    use_time: bool = True             # gap bucket + normalised log gap
    use_severity: bool = True
    predict_gap: bool = False         # second head, needed for timed generation
    gap_loss_weight: float = 0.3

    max_context: int | None = None    # truncate the visible prefix (ablation A1)

    lr: float = 3e-3
    weight_decay: float = 0.01
    batch_size: int = 64
    max_epochs: int = 40
    patience: int = 7
    grad_clip: float = 1.0
    label_smoothing: float = 0.0      # left at 0: it inflates log loss directly

    loss_min_pos: int = 0             # weight/mask early positions out of the loss
    seed: int = C.RANDOM_STATE
    device: str = "auto"

    def to_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------- tensor prep --
class Tensors:
    """Padded, sequence-major tensors plus the mapping back to flat rows."""

    def __init__(self, data: SequenceData, gap_edges: np.ndarray, log_gap_stats: tuple[float, float]):
        n_seq, M = data.n_seq, int(data.lengths.max())
        self.n_seq, self.max_len = n_seq, M

        def pad(values: np.ndarray, fill) -> np.ndarray:
            out = np.full((n_seq, M), fill, values.dtype)
            for i, (s, e) in enumerate(zip(data.starts, data.ends)):
                out[i, : e - s] = values[s:e]
            return out

        self.events = torch.from_numpy(pad(data.events, PAD_EVENT))
        self.mask = torch.from_numpy(pad(np.ones(data.n_rows, np.int64), 0).astype(bool))

        bucket = np.where(
            np.isnan(data.gap), PAD_GAP, np.digitize(np.nan_to_num(data.gap), gap_edges)
        ).astype(np.int64)
        self.gap_bucket = torch.from_numpy(pad(bucket, PAD_GAP))

        mu, sd = log_gap_stats
        lg = np.where(np.isnan(data.gap), 0.0, (np.log(np.clip(data.gap, 1e-3, None)) - mu) / sd)
        self.log_gap = torch.from_numpy(pad(lg, 0.0)).float()

        self.severity = torch.from_numpy(pad(data.severity, PAD_SEV))

        # flat row index -> (sequence, position), for gathering predictions
        self.row_of = np.full((n_seq, M), -1, np.int64)
        for i, (s, e) in enumerate(zip(data.starts, data.ends)):
            self.row_of[i, : e - s] = np.arange(s, e)

    def targets(self, events: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Next event at each position; -100 where there is no observed next event."""
        y = torch.roll(events, -1, 1).clone()
        y[:, -1] = -100
        nxt = torch.roll(mask, -1, 1).clone()
        nxt[:, -1] = False
        return torch.where(nxt, y, torch.full_like(y, -100))


def fit_gap_stats(data: SequenceData, train_rows: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
    """Quantile edges and log-gap mean/std, fitted on training rows only."""
    g = data.gap[train_rows]
    g = g[~np.isnan(g)]
    edges = np.quantile(g, np.linspace(0, 1, C.N_GAP_BUCKETS + 1)[1:-1])
    lg = np.log(np.clip(g, 1e-3, None))
    return edges, (float(lg.mean()), float(lg.std()))


# ------------------------------------------------------------- the blocks ---
class CausalConvBlock(nn.Module):
    """Two dilated causal convolutions around a residual connection.

    Causality comes from the padding: each convolution is padded on the left
    only, by exactly its reach, so the output at step t is a function of steps
    <= t. Normalisation is per position (LayerNorm), never across the batch or
    along time, so it cannot carry information backwards either.
    """

    def __init__(self, d: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.norm1 = nn.LayerNorm(d)
        self.conv1 = nn.Conv1d(d, d, kernel_size, dilation=dilation)
        self.norm2 = nn.LayerNorm(d)
        self.conv2 = nn.Conv1d(d, d, kernel_size, dilation=dilation)
        self.drop = nn.Dropout(dropout)

    def _conv(self, conv: nn.Conv1d, h: torch.Tensor) -> torch.Tensor:
        x = F.pad(h.transpose(1, 2), (self.pad, 0))      # (B, d, pad + T)
        return conv(x).transpose(1, 2)                   # (B, T, d)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        x = self.drop(F.gelu(self._conv(self.conv1, self.norm1(h))))
        x = self.drop(F.gelu(self._conv(self.conv2, self.norm2(x))))
        return h + x


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate consecutive pairs of features by a position-dependent angle.

    `x` is (..., T, d) with d even; `cos` and `sin` are (T, d / 2). After
    rotating both queries and keys this way, their dot product depends on the
    two positions only through their difference.
    """
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), -1).flatten(-2)


class AttentionBlock(nn.Module):
    """Pre-norm self-attention block, written out so positions can be rotary.

    Same layout as `nn.TransformerEncoderLayer(norm_first=True)`: attention and
    a GELU feed-forward layer, each behind a LayerNorm and a residual.
    """

    def __init__(self, d: int, n_heads: int, ff_mult: int, dropout: float):
        super().__init__()
        if d % n_heads or (d // n_heads) % 2:
            raise ValueError("d_model / n_heads must be an even integer")
        self.n_heads = n_heads
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(
            nn.Linear(d, ff_mult * d), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ff_mult * d, d),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, blocked: torch.Tensor, rot=None) -> torch.Tensor:
        B, T, d = h.shape
        qkv = self.qkv(self.norm1(h)).view(B, T, 3, self.n_heads, d // self.n_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)             # each (B, heads, T, d_head)
        if rot is not None:
            q, k = rotate(q, *rot), rotate(k, *rot)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
        att = att.masked_fill(blocked, float("-inf")).softmax(-1)
        x = (self.drop(att) @ v).transpose(1, 2).reshape(B, T, d)
        h = h + self.drop(self.proj(x))
        return h + self.drop(self.ff(self.norm2(h)))


# -------------------------------------------------------------- the module --
class EventSequenceNet(nn.Module):
    def __init__(self, cfg: NeuralConfig):
        super().__init__()
        self.cfg = cfg
        d_in = cfg.emb_dim
        self.event_emb = nn.Embedding(C.N_CLASSES + 1, cfg.emb_dim)
        if cfg.use_time:
            self.gap_emb = nn.Embedding(C.N_GAP_BUCKETS + 2, 16)
            self.loggap_proj = nn.Linear(1, 8)
            d_in += 24
        if cfg.use_severity:
            self.sev_emb = nn.Embedding(C.N_SEVERITY + 1, 8)
            d_in += 8

        if cfg.kind in ("gru", "lstm"):
            rnn = nn.GRU if cfg.kind == "gru" else nn.LSTM
            self.body = rnn(
                d_in,
                cfg.d_model,
                cfg.n_layers,
                batch_first=True,
                dropout=cfg.dropout if cfg.n_layers > 1 else 0.0,
            )
        elif cfg.kind == "tcn":
            # Dilations 1, 2, 4, ...: with two convolutions per block the reach
            # is 1 + 2 (k - 1) (2^n_layers - 1) steps, 253 for the defaults
            # used in the ablation (k = 3, six blocks) -- the whole history.
            self.in_proj = nn.Linear(d_in, cfg.d_model)
            self.body = nn.ModuleList(
                CausalConvBlock(cfg.d_model, cfg.kernel_size, 2 ** i, cfg.dropout)
                for i in range(cfg.n_layers)
            )
            self.final_norm = nn.LayerNorm(cfg.d_model)
        elif cfg.kind == "transformer" and (
            cfg.pos_encoding == "rotary" or cfg.attention_impl == "own"
        ):
            if cfg.pos_encoding not in ("learned", "rotary"):
                raise ValueError(f"unknown pos_encoding {cfg.pos_encoding!r}")
            self.in_proj = nn.Linear(d_in, cfg.d_model)
            if cfg.pos_encoding == "learned":
                self.pos_emb = nn.Embedding(512, cfg.d_model)
            else:
                d_head = cfg.d_model // cfg.n_heads
                self.register_buffer(
                    "rot_freq",
                    1.0 / (10000 ** (torch.arange(0, d_head, 2).float() / d_head)),
                    persistent=False,
                )
            self.body = nn.ModuleList(
                AttentionBlock(cfg.d_model, cfg.n_heads, cfg.ff_mult, cfg.dropout)
                for _ in range(cfg.n_layers)
            )
            self.final_norm = nn.LayerNorm(cfg.d_model)
        elif cfg.kind == "transformer":
            if cfg.pos_encoding != "learned" or cfg.attention_impl != "torch":
                raise ValueError("unknown pos_encoding / attention_impl")
            self.in_proj = nn.Linear(d_in, cfg.d_model)
            # One vector per absolute index. The longest training history has
            # 250 events and its last event has no target, so index 249 never
            # receives a gradient: a 250-event test prefix is predicted from an
            # untrained position vector. This is a weakness of learned absolute
            # positions that the rotary encoding does not have, and the member
            # that uses them carries no weight in the submitted blend.
            self.pos_emb = nn.Embedding(512, cfg.d_model)
            layer = nn.TransformerEncoderLayer(
                cfg.d_model,
                cfg.n_heads,
                cfg.ff_mult * cfg.d_model,
                cfg.dropout,
                batch_first=True,
                norm_first=True,
                activation="gelu",
            )
            self.body = nn.TransformerEncoder(layer, cfg.n_layers)
            self.final_norm = nn.LayerNorm(cfg.d_model)
        else:
            raise ValueError(f"unknown kind {cfg.kind!r}")

        self.drop = nn.Dropout(cfg.dropout)
        self.head = nn.Linear(cfg.d_model, C.N_CLASSES)
        self.gap_head = nn.Linear(cfg.d_model, C.N_GAP_BUCKETS + 1) if cfg.predict_gap else None

    def _inputs(self, events, gap_bucket, log_gap, severity):
        h = [self.event_emb(events)]
        if self.cfg.use_time:
            h.append(self.gap_emb(gap_bucket))
            h.append(self.loggap_proj(log_gap.unsqueeze(-1)))
        if self.cfg.use_severity:
            h.append(self.sev_emb(severity))
        return torch.cat(h, -1)

    def forward(self, events, gap_bucket, log_gap, severity, state=None):
        h = self._inputs(events, gap_bucket, log_gap, severity)
        if self.cfg.kind in ("gru", "lstm"):
            h, state = self.body(h, state)
            out = self.head(self.drop(h))
            gap_out = self.gap_head(self.drop(h)) if self.gap_head is not None else None
            return out, gap_out, state

        if self.cfg.kind == "tcn":
            h = self.in_proj(h)
            for block in self.body:
                h = block(h)
            h = self.final_norm(h)
            out = self.head(self.drop(h))
            gap_out = self.gap_head(self.drop(h)) if self.gap_head is not None else None
            return out, gap_out, None

        T = events.shape[1]
        steps = torch.arange(T, device=events.device)
        h = self.in_proj(h)
        if self.cfg.pos_encoding == "learned":
            h = h + self.pos_emb(steps)
        causal = torch.triu(torch.ones(T, T, device=events.device, dtype=torch.bool), 1)
        if self.cfg.max_context is not None:
            # also forbid attending further back than `max_context` steps
            idx = torch.arange(T, device=events.device)
            too_old = (idx[None, :] < idx[:, None] - self.cfg.max_context)
            causal = causal | too_old
        if isinstance(self.body, nn.ModuleList):
            rot = None
            if self.cfg.pos_encoding == "rotary":
                angle = steps[:, None].float() * self.rot_freq[None, :]
                rot = (angle.cos(), angle.sin())
            for block in self.body:
                h = block(h, causal, rot)
            h = self.final_norm(h)
        else:
            h = self.final_norm(self.body(h, mask=causal))
        out = self.head(self.drop(h))
        gap_out = self.gap_head(self.drop(h)) if self.gap_head is not None else None
        return out, gap_out, None


# ------------------------------------------------------------- the wrapper --
class NeuralModel:
    """Fit / predict / generate interface matching the other models."""

    def __init__(self, cfg: NeuralConfig | None = None, **kwargs):
        self.cfg = cfg or NeuralConfig(**kwargs)
        self.device = pick_device(self.cfg.device)
        self.net: EventSequenceNet | None = None
        self.gap_edges_: np.ndarray | None = None
        self.log_gap_stats_: tuple[float, float] | None = None
        self.history_: list[dict] = []

    # -- internals ---------------------------------------------------------
    def _prepare(self, data: SequenceData, train_rows: np.ndarray) -> Tensors:
        # Always refit: caching these on the instance would carry one fold's
        # quantile edges into the next if a model were ever refitted in place.
        self.gap_edges_, self.log_gap_stats_ = fit_gap_stats(data, train_rows)
        return Tensors(data, self.gap_edges_, self.log_gap_stats_)

    def _batch(self, T: Tensors, seqs: np.ndarray):
        idx = torch.from_numpy(seqs)
        return (
            T.events[idx].to(self.device),
            T.gap_bucket[idx].to(self.device),
            T.log_gap[idx].to(self.device),
            T.severity[idx].to(self.device),
            T.mask[idx].to(self.device),
        )

    def _loss_targets(self, T: Tensors, events, mask, min_pos: int):
        y = T.targets(events.cpu(), mask.cpu()).to(self.device)
        if min_pos > 0:
            y[:, : max(0, min_pos - 1)] = -100
        return y

    # -- fit ----------------------------------------------------------------
    def fit(
        self,
        data: SequenceData,
        fit_seqs: np.ndarray,
        inner_seqs: np.ndarray,
        *,
        verbose: bool = True,
    ) -> "NeuralModel":
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        rng = np.random.default_rng(cfg.seed)

        train_rows = np.flatnonzero(fit_seqs[data.seq_index])
        T = self._prepare(data, train_rows)
        self._tensors = T
        self._tensors_for = data

        self.net = EventSequenceNet(cfg).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), cfg.lr, weight_decay=cfg.weight_decay)

        fit_idx = np.flatnonzero(fit_seqs)
        steps_per_epoch = math.ceil(len(fit_idx) / cfg.batch_size)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, cfg.lr, total_steps=cfg.max_epochs * steps_per_epoch, pct_start=0.15
        )

        best = (float("inf"), None, -1)
        for epoch in range(cfg.max_epochs):
            self.net.train()
            order = rng.permutation(fit_idx)
            total = 0.0
            for i in range(0, len(order), cfg.batch_size):
                seqs = order[i : i + cfg.batch_size]
                ev, gb, lg, sv, mk = self._batch(T, seqs)
                y = self._loss_targets(T, ev, mk, cfg.loss_min_pos)
                logits, gap_logits, _ = self.net(ev, gb, lg, sv)
                loss = F.cross_entropy(
                    logits.reshape(-1, C.N_CLASSES),
                    y.reshape(-1),
                    ignore_index=-100,
                    label_smoothing=cfg.label_smoothing,
                )
                if gap_logits is not None:
                    gy = torch.roll(gb, -1, 1).clone()
                    gy[:, -1] = -100
                    nxt = torch.roll(mk, -1, 1).clone()
                    nxt[:, -1] = False
                    gy = torch.where(nxt, gy, torch.full_like(gy, -100))
                    gy = torch.where(gy == PAD_GAP, torch.full_like(gy, -100), gy)
                    loss = loss + cfg.gap_loss_weight * F.cross_entropy(
                        gap_logits.reshape(-1, C.N_GAP_BUCKETS + 1),
                        gy.reshape(-1),
                        ignore_index=-100,
                    )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), cfg.grad_clip)
                opt.step()
                sched.step()
                total += loss.detach().item() * len(seqs)

            val = self._score_sequences(T, np.flatnonzero(inner_seqs), data)
            self.history_.append({"epoch": epoch, "train_loss": total / len(order), "inner_log_loss": val})
            if verbose:
                print(f"    epoch {epoch:3d}  train {total/len(order):.4f}  inner {val:.4f}", flush=True)
            if val < best[0] - 1e-4:
                best = (val, {k: v.detach().clone() for k, v in self.net.state_dict().items()}, epoch)
            if epoch - best[2] >= cfg.patience:
                break

        if best[1] is not None:
            self.net.load_state_dict(best[1])
        self.best_epoch_ = best[2]
        self.best_inner_ = best[0]
        return self

    # -- predict -------------------------------------------------------------
    @torch.no_grad()
    def _forward_all(self, T: Tensors, seqs: np.ndarray) -> np.ndarray:
        """Log-probabilities for every position of the given sequences."""
        self.net.eval()
        out = []
        for i in range(0, len(seqs), 128):
            batch = seqs[i : i + 128]
            ev, gb, lg, sv, _ = self._batch(T, batch)
            logits, _, _ = self.net(ev, gb, lg, sv)
            out.append(torch.log_softmax(logits.float(), -1).cpu().numpy())
        return np.concatenate(out, 0)

    def _score_sequences(self, T: Tensors, seqs: np.ndarray, data: SequenceData) -> float:
        """Log loss on the evaluation positions of the given sequences."""
        logp = self._forward_all(T, seqs)
        rows = T.row_of[seqs]
        total, count = 0.0, 0
        for j, s in enumerate(seqs):
            r = rows[j]
            valid = (r >= 0)
            r_valid = r[valid]
            keep = (data.target[r_valid] >= 0) & (data.pos[r_valid] + 1 >= C.MIN_EVAL_POS)
            if not keep.any():
                continue
            picked = np.flatnonzero(valid)[keep]
            total += -logp[j, picked, data.target[r_valid[keep]]].sum()
            count += int(keep.sum())
        return total / max(count, 1)

    def predict_proba(self, data: SequenceData, rows: np.ndarray) -> np.ndarray:
        # The cache must be keyed on the dataset *object*, not on its shape: two
        # different datasets with the same number of sequences would otherwise
        # silently reuse the wrong padded tensors and return plausible but wrong
        # probabilities. Holding the reference also prevents id() reuse.
        T = getattr(self, "_tensors", None)
        if T is None or getattr(self, "_tensors_for", None) is not data:
            T = Tensors(data, self.gap_edges_, self.log_gap_stats_)
            self._tensors = T
            self._tensors_for = data
        seqs = np.unique(data.seq_index[rows])
        logp = self._forward_all(T, seqs)
        slot = {s: i for i, s in enumerate(seqs)}
        out = np.empty((len(rows), C.N_CLASSES))
        for i, r in enumerate(rows):
            out[i] = logp[slot[data.seq_index[r]], data.pos[r]]
        return np.exp(out)

    # -- generation ----------------------------------------------------------
    @torch.no_grad()
    def generate(
        self,
        prefixes: list[dict],
        n_steps: int,
        n_samples: int,
        *,
        temperature: float = 1.0,
        top_k: int | None = None,
        greedy: bool = False,
        seed: int = 0,
    ) -> dict:
        """Roll the model forward autoregressively from each prefix.

        `prefixes` is a list of dicts with keys 'events', 'gap_bucket',
        'log_gap', 'severity' (1-D arrays).

        Prefixes of different lengths are processed in separate batches. Padding
        them into one batch would be wrong: the model is trained on right-padded
        sequences, so pad tokens placed *before* a prefix would shift every
        learned position and, for the recurrent models, run the hidden state
        through padding before the real history. Grouping by length avoids
        padding altogether.

        Returns dict with 'events' (n_prefix, n_samples, n_steps) and, when the
        model has a gap head, 'gap_buckets' of the same shape.
        """
        lengths = np.array([len(p["events"]) for p in prefixes])
        if len(np.unique(lengths)) > 1:
            out_events = np.zeros((len(prefixes), n_samples, n_steps), np.int64)
            out_gaps = np.zeros((len(prefixes), n_samples, n_steps), np.int64)
            edges = None
            for L in np.unique(lengths):
                idx = np.flatnonzero(lengths == L)
                part = self.generate(
                    [prefixes[i] for i in idx], n_steps, n_samples,
                    temperature=temperature, top_k=top_k, greedy=greedy, seed=seed + int(L),
                )
                out_events[idx] = part["events"]
                if "gap_buckets" in part:
                    out_gaps[idx] = part["gap_buckets"]
                    edges = part["bucket_edges"]
            result = {"events": out_events}
            if edges is not None:
                result["gap_buckets"] = out_gaps
                result["bucket_edges"] = edges
            return result

        self.net.eval()
        g = torch.Generator(device="cpu").manual_seed(seed)
        n_prefix = len(prefixes)
        max_len = int(lengths[0])

        def stack(key, pad_value, dtype):
            out = np.full((n_prefix, max_len), pad_value, dtype)
            for i, p in enumerate(prefixes):
                out[i, : len(p[key])] = p[key]
            return torch.from_numpy(out)

        ev = stack("events", PAD_EVENT, np.int64).repeat_interleave(n_samples, 0).to(self.device)
        gb = stack("gap_bucket", PAD_GAP, np.int64).repeat_interleave(n_samples, 0).to(self.device)
        lg = stack("log_gap", 0.0, np.float32).repeat_interleave(n_samples, 0).to(self.device)
        sv = stack("severity", PAD_SEV, np.int64).repeat_interleave(n_samples, 0).to(self.device)

        gen_e = np.zeros((n_prefix * n_samples, n_steps), np.int64)
        gen_g = np.zeros((n_prefix * n_samples, n_steps), np.int64)

        mu, sd = self.log_gap_stats_
        # representative log-gap for each bucket, used to feed the sampled gap back in
        edges = np.r_[0.05, self.gap_edges_, 7.5]
        bucket_mid = np.log(np.clip((edges[:-1] + edges[1:]) / 2, 1e-3, None))

        state = None
        for step in range(n_steps):
            if self.cfg.kind in ("gru", "lstm") and step > 0:
                logits, gap_logits, state = self.net(
                    ev[:, -1:], gb[:, -1:], lg[:, -1:], sv[:, -1:], state
                )
            else:
                logits, gap_logits, state = self.net(ev, gb, lg, sv)
                if self.cfg.kind == "transformer":
                    state = None
            z = logits[:, -1].float() / max(temperature, 1e-6)
            if top_k is not None:
                kth = z.topk(top_k, dim=-1).values[:, -1:]
                z = z.masked_fill(z < kth, float("-inf"))
            p = torch.softmax(z, -1).cpu()
            nxt = p.argmax(-1) if greedy else torch.multinomial(p, 1, generator=g).squeeze(-1)
            gen_e[:, step] = nxt.numpy()

            if gap_logits is not None:
                zg = gap_logits[:, -1].float() / max(temperature, 1e-6)
                pg = torch.softmax(zg, -1).cpu()
                nb = pg.argmax(-1) if greedy else torch.multinomial(pg, 1, generator=g).squeeze(-1)
                nb = nb.clamp(max=C.N_GAP_BUCKETS - 1)
                gen_g[:, step] = nb.numpy()
                new_lg = torch.from_numpy(
                    ((bucket_mid[np.clip(nb.numpy(), 0, len(bucket_mid) - 1)] - mu) / sd).astype(np.float32)
                )
            else:
                nb = torch.full_like(nxt, PAD_GAP)
                new_lg = torch.zeros(len(nxt), dtype=torch.float32)

            ev = torch.cat([ev, nxt.unsqueeze(1).to(self.device)], 1)
            gb = torch.cat([gb, nb.unsqueeze(1).to(self.device)], 1)
            lg = torch.cat([lg, new_lg.unsqueeze(1).to(self.device)], 1)
            # severity of a generated event is unknown; feed the padding id
            sv = torch.cat([sv, torch.full_like(nxt.unsqueeze(1), PAD_SEV).to(self.device)], 1)

        out = {"events": gen_e.reshape(n_prefix, n_samples, n_steps)}
        if self.cfg.predict_gap:
            out["gap_buckets"] = gen_g.reshape(n_prefix, n_samples, n_steps)
            out["bucket_edges"] = edges
        return out
