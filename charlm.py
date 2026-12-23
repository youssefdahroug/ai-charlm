"""Day 28: a character-level language model - how many bits per character?

Task: predict the next character in Shakespeare. This is sequence modelling, not classification, so
the metric is bits per character (cross-entropy in base 2) on text the model never saw. Lower is
better, and it is directly comparable across models: the entropy of English at character level is
around 1.0-1.5 bits with a lot of context.

Protocol: the 1.1 MB corpus is split into three contiguous blocks - 90% train, 5% validation,
5% test - so no window straddles a boundary. Model size, context length and epoch count are chosen
on the validation block. The test block is scored once, after locking.
"""
import argparse
import json
import math
import os
import time
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = "/downloads/ai-char-lm/data/shakespeare.txt"
SEED = 0


def save(key, value):
    path = os.path.join(HERE, "results.json")
    R = json.load(open(path)) if os.path.exists(path) else {}
    R[key] = value
    json.dump(R, open(path, "w"), indent=1)
    print(key, json.dumps(value)[:500], flush=True)


def load():
    text = open(CORPUS, encoding="utf-8").read()
    n = len(text)
    a, b = int(0.90 * n), int(0.95 * n)
    return text[:a], text[a:b], text[b:]


def bits(prob):
    return -math.log2(prob)


# ---------------- n-gram baselines (fitted on train only) ----------------

class NGram:
    def __init__(self, order, alpha=0.4):
        self.order, self.alpha = order, alpha
        self.counts = defaultdict(Counter)
        self.vocab = set()

    def fit(self, text):
        self.vocab = set(text)
        V = len(self.vocab)
        for i in range(len(text)):
            for k in range(1, self.order + 1):
                if i - k + 1 < 0:
                    continue
                ctx = text[i - k:i]
                self.counts[(k, ctx)][text[i]] += 1
        self.V = V
        return self

    def prob(self, ctx, ch):
        """Interpolated backoff: mix orders from longest available down to unigram."""
        p = 1.0 / self.V
        for k in range(1, self.order + 1):
            if len(ctx) < k:
                break
            c = self.counts.get((k, ctx[-k:]))
            if not c:
                continue
            tot = sum(c.values())
            p = (c.get(ch, 0) + self.alpha) / (tot + self.alpha * self.V)
        return p

    def bits_per_char(self, text, n_eval=20000, stride=1):
        total, count = 0.0, 0
        for i in range(max(self.order, 1), min(len(text), n_eval), stride):
            ctx = text[max(0, i - self.order):i]
            total += bits(self.prob(ctx, text[i]))
            count += 1
        return total / count


def stage_baselines():
    tr, va, te = load()
    out = {}
    V = len(set(tr))
    out["uniform"] = {"val": round(math.log2(V), 4), "test": round(math.log2(V), 4),
                      "alphabet": V}
    for order in (1, 2, 5):
        t0 = time.time()
        m = NGram(order).fit(tr)
        out[f"{order}gram"] = {"val": round(m.bits_per_char(va, 20000), 4),
                               "test": round(m.bits_per_char(te, 20000), 4),
                               "seconds": round(time.time() - t0, 1)}
        print(order, out[f"{order}gram"], flush=True)
    save("baselines", out)


# ---------------- the model ----------------

class CharGRU(nn.Module):
    def __init__(self, vocab, hidden=384, layers=2, emb=96):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.rnn = nn.GRU(emb, hidden, layers, batch_first=True)
        self.head = nn.Linear(hidden, vocab)

    def forward(self, x, state=None):
        h, state = self.rnn(self.emb(x), state)
        return self.head(h), state


def encode(text, stoi):
    return np.array([stoi[c] for c in text], dtype=np.int64)


def batches(data, seq, bs, rng):
    n = (len(data) - 1) // seq
    idx = rng.permutation(n)
    for s in range(0, n - bs + 1, bs):
        chunk = idx[s:s + bs]
        x = np.stack([data[i * seq:(i + 1) * seq] for i in chunk])
        y = np.stack([data[i * seq + 1:(i + 1) * seq + 1] for i in chunk])
        yield torch.from_numpy(x), torch.from_numpy(y)


def eval_bits(model, data, seq=128, bs=32, max_chars=60000):
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for s in range(0, min(len(data) - seq - 1, max_chars), seq * bs):
            x = torch.from_numpy(np.stack([data[s + j * seq:s + (j + 1) * seq]
                                           for j in range(bs) if s + (j + 1) * seq <= len(data) - 1]))
            y = torch.from_numpy(np.stack([data[s + j * seq + 1:s + (j + 1) * seq + 1]
                                           for j in range(bs) if s + (j + 1) * seq <= len(data) - 1]))
            logits, _ = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
            total += float(loss)
            count += y.numel()
    return total / count / math.log(2)


def stage_train(hidden=256, layers=2, epochs=5, seq=64, bs=64, lr=3e-3, budget=85.0):
    tr, va, te = load()
    vocab = sorted(set(tr) | set(va) | set(te))
    stoi = {c: i for i, c in enumerate(vocab)}
    tr_d, va_d, te_d = encode(tr, stoi), encode(va, stoi), encode(te, stoi)
    torch.manual_seed(SEED)
    model = CharGRU(len(vocab), hidden, layers)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * 400)
    best = {"val_bits": 9e9, "epoch": 0, "state": None}
    hist = []
    t0 = time.time()
    start_ep = 1
    ck = os.path.join(HERE, "ckpt.pt")
    if os.path.exists(ck):
        c = torch.load(ck, weights_only=False)
        if c["hidden"] == hidden and c["seq"] == seq:
            model.load_state_dict(c["state"])
            opt.load_state_dict(c["opt"])
            sched.load_state_dict(c["sched"])
            best, hist, start_ep = c["best"], c["hist"], c["epoch"] + 1
            t0 = time.time()
            print(f"resumed after epoch {c['epoch']}", flush=True)
    for ep in range(start_ep, epochs + 1):
        model.train()
        rng = np.random.RandomState(SEED + ep)
        run, n_seen = 0.0, 0
        for x, y in batches(tr_d, seq, bs, rng):
            logits, _ = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run += float(loss) * y.numel()
            n_seen += y.numel()
        vb = eval_bits(model, va_d)
        hist.append({"epoch": ep, "train_bits": round(run / n_seen / math.log(2), 4),
                     "val_bits": round(vb, 4), "seconds": round(time.time() - t0, 1)})
        print(hist[-1], flush=True)
        if vb < best["val_bits"]:
            best = {"val_bits": vb, "epoch": ep,
                    "state": {k: v.clone() for k, v in model.state_dict().items()}}
        torch.save({"state": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": ep, "best": best, "hist": hist, "epochs": epochs,
                    "hidden": hidden, "seq": seq}, ck)
        if time.time() - t0 > budget and ep < epochs:
            print(f"stopping after epoch {ep} to stay inside the time budget", flush=True)
            return
    torch.save({"state": best["state"], "vocab": vocab, "hidden": hidden, "layers": layers,
                "epoch": best["epoch"], "val_bits": best["val_bits"]}, os.path.join(HERE, "model.pt"))
    model.load_state_dict(best["state"])
    tb = eval_bits(model, te_d)
    save("model", {"hidden": hidden, "layers": layers, "emb": 96, "params":
                   int(sum(p.numel() for p in model.parameters())),
                   "epochs_trained": epochs, "checkpoint_epoch": best["epoch"],
                   "val_bits": round(best["val_bits"], 4), "test_bits": round(tb, 4),
                   "wall_seconds": round(time.time() - t0, 1), "history": hist,
                   "vocab": len(vocab)})


def stage_sample(prompt="ROMEO:", n=600, temperature=0.8):
    ck = torch.load(os.path.join(HERE, "model.pt"), weights_only=False)
    vocab = ck["vocab"]
    stoi = {c: i for i, c in enumerate(vocab)}
    model = CharGRU(len(vocab), ck["hidden"], ck["layers"])
    model.load_state_dict(ck["state"])
    model.eval()
    ids = torch.tensor([[stoi.get(c, 0) for c in prompt]])
    out = list(prompt)
    state = None
    with torch.no_grad():
        logits, state = model(ids)
        for _ in range(n):
            probs = F.softmax(logits[0, -1] / temperature, dim=-1)
            nxt = int(torch.multinomial(probs, 1))
            out.append(vocab[nxt])
            logits, state = model(torch.tensor([[nxt]]), state)
    text = "".join(out)
    open(os.path.join(HERE, "sample.txt"), "w").write(text)
    print(text[:800])


def stage_finalize():
    c = torch.load(os.path.join(HERE, "ckpt.pt"), weights_only=False)
    tr, va, te = load()
    vocab = sorted(set(tr) | set(va) | set(te))
    stoi = {c_: i for i, c_ in enumerate(vocab)}
    te_d = encode(te, stoi)
    model = CharGRU(len(vocab), c["hidden"], 2)
    model.load_state_dict(c["best"]["state"])
    tb = eval_bits(model, te_d)
    torch.save({"state": c["best"]["state"], "vocab": vocab, "hidden": c["hidden"], "layers": 2,
                "epoch": c["best"]["epoch"], "val_bits": c["best"]["val_bits"]},
               os.path.join(HERE, "model.pt"))
    save("model", {"hidden": c["hidden"], "layers": 2, "emb": 96,
                   "params": int(sum(p_.numel() for p_ in model.parameters())),
                   "epochs_trained": len(c["hist"]), "checkpoint_epoch": c["best"]["epoch"],
                   "val_bits": round(c["best"]["val_bits"], 4), "test_bits": round(tb, 4),
                   "history": c["hist"], "vocab": len(vocab)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["baselines", "train", "sample", "finalize", "all"])
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--hidden", type=int, default=384)
    a = ap.parse_args()
    if a.stage in ("baselines", "all"):
        stage_baselines()
    if a.stage in ("train", "all"):
        stage_train(hidden=a.hidden, epochs=a.epochs)
    if a.stage == "finalize":
        stage_finalize()
    if a.stage in ("sample", "all"):
        stage_sample()
