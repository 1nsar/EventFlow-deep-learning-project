"""Two architectures the first comparison left out.

The architecture ablation compared a GRU, an LSTM and a Transformer with
learned absolute positions. That leaves two questions open:

* Would convolutions do? A stack of dilated causal convolutions sees the whole
  history through a fixed window instead of a recurrent state or attention.
* Did the Transformer lose because of how it is told about order? Limiting its
  attention to the last 32 steps helped, which suggests that absolute positions
  over a long prefix are part of the problem. Rotary positions make attention a
  function of the distance between two events, which tests that directly.

Rotary positions need an attention block written by hand, so the same block is
also run with learned positions: that row is the control, and it should land
where the library Transformer does.

Every run uses the split, seed and training budget of the existing
architecture rows. The convolutional network has no earlier tuning, so its
learning rate is picked from two values on the early-stopping split, never on
the validation sequences. Before anything is trained, each new network is
checked on both backends: an LSTM row in this project was once wrong because
of the Metal backend, not the architecture.

    PYTHONPATH=. python3 scripts/course_architectures.py

Writes `experiments/course_architectures.json` and appends to the results log.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eventflow import config as C                                   # noqa: E402
from eventflow import data as D                                     # noqa: E402
from eventflow.experiment import log_result, run_experiment         # noqa: E402
from eventflow.models.neural import (                               # noqa: E402
    EventSequenceNet, NeuralConfig, NeuralModel, pick_device,
)

TRF = dict(kind="transformer", d_model=192, n_layers=4, lr=1.2e-3, max_epochs=60)
TCN = dict(kind="tcn", d_model=128, n_layers=6)


def backend_gap(cfg: NeuralConfig) -> dict:
    """Largest difference between CPU and the training device, for one batch.

    Compares the logits and the gradient of the loss with identical weights.
    """
    device = pick_device(cfg.device)
    torch.manual_seed(0)
    cpu_net = EventSequenceNet(cfg).train(False)
    g = torch.Generator().manual_seed(0)
    n, T = 8, 120
    batch = (
        torch.randint(0, C.N_CLASSES, (n, T), generator=g),
        torch.randint(0, C.N_GAP_BUCKETS, (n, T), generator=g),
        torch.randn(n, T, generator=g),
        torch.randint(0, C.N_SEVERITY, (n, T), generator=g),
    )
    y = torch.randint(0, C.N_CLASSES, (n, T), generator=g)

    def run(net, dev):
        net = net.to(dev)
        net.zero_grad()
        logits = net(*[b.to(dev) for b in batch])[0]
        F.cross_entropy(logits.reshape(-1, C.N_CLASSES), y.reshape(-1).to(dev)).backward()
        grads = torch.cat([p.grad.detach().cpu().flatten() for p in net.parameters()
                           if p.grad is not None])
        return logits.detach().cpu(), grads

    out_cpu, grad_cpu = run(cpu_net, "cpu")
    other = EventSequenceNet(cfg).train(False)
    other.load_state_dict(cpu_net.state_dict())
    out_dev, grad_dev = run(other, device)
    return {
        "device": str(device),
        "max_logit_gap": float((out_cpu - out_dev).abs().max()),
        "max_grad_gap": float((grad_cpu - grad_dev).abs().max()),
        "grad_scale": float(grad_cpu.abs().max()),
    }


def main() -> None:
    dataset = D.load_train()
    fit, inner, val = D.holdout_split(dataset.n_seq)
    report: dict = {"backend": {}, "runs": []}

    print("[backend] CPU against the training device, same weights, one batch")
    for tag, kw in [("tcn", TCN), ("transformer_own", {**TRF, "attention_impl": "own"}),
                    ("transformer_rope", {**TRF, "pos_encoding": "rotary"})]:
        gap = backend_gap(NeuralConfig(**kw))
        report["backend"][tag] = gap
        print(f"  {tag:18s} logits {gap['max_logit_gap']:.2e}   "
              f"gradients {gap['max_grad_gap']:.2e} (largest {gap['grad_scale']:.2e})"
              f"   on {gap['device']}", flush=True)
        if gap["max_logit_gap"] > 1e-3 or gap["max_grad_gap"] > 1e-3 * max(1.0, gap["grad_scale"]):
            raise SystemExit(f"{tag}: the backends disagree; train this one with device='cpu'")

    def run(name: str, kw: dict, *, seed: int = C.RANDOM_STATE, record: bool = True,
            note: dict | None = None):
        model = NeuralModel(NeuralConfig(**kw, seed=seed))
        res = run_experiment(name, model, dataset, fit, inner, val, seed=seed,
                             config={"ablation": "A6", **kw, **(note or {})},
                             record=record)
        row = {
            "name": name, "seed": seed, "config": kw,
            "params": int(sum(p.numel() for p in model.net.parameters())),
            "inner": round(float(model.best_inner_), 5),
            "best_epoch": int(model.best_epoch_),
            "val": res.log_loss, "accuracy": res.accuracy,
            "top3": res.top3_accuracy, "fit_seconds": res.fit_seconds,
        }
        report["runs"].append(row)
        return res, row

    print("\n[tcn] learning rate, chosen on the early-stopping split")
    trials = []
    for lr in (3e-3, 1.2e-3):
        res, row = run(f"A6_tcn_lr{lr:g}", {**TCN, "lr": lr}, record=False)
        trials.append((row["inner"], lr, res))
    _, tcn_lr, res = min(trials, key=lambda t: t[0])
    res.name = "A6_arch_tcn"
    log_result(res)
    report["tcn_lr"] = tcn_lr
    print(f"  chosen: lr {tcn_lr:g}")

    print("\n[transformer] the hand-written block, then rotary positions")
    run("A6_arch_transformer_own", {**TRF, "attention_impl": "own"})
    run("A6_arch_transformer_rope", {**TRF, "pos_encoding": "rotary"})
    run("A6_arch_transformer_rope_ctx32",
        {**TRF, "pos_encoding": "rotary", "max_context": 31})

    print("\n[second seed] how far one run can be trusted")
    run("A6s_arch_tcn_s7", {**TCN, "lr": tcn_lr}, seed=7)
    run("A6s_arch_transformer_rope_s7", {**TRF, "pos_encoding": "rotary"}, seed=7)

    out = ROOT / "experiments" / "course_architectures.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out.relative_to(ROOT)}")
    print(f"{'run':34s} {'params':>9s} {'inner':>8s} {'val':>8s} {'acc':>7s}")
    for r in report["runs"]:
        print(f"{r['name']:34s} {r['params']:9,d} {r['inner']:8.4f} "
              f"{r['val']:8.4f} {r['accuracy']:7.4f}")


if __name__ == "__main__":
    main()
