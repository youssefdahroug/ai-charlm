"""Render the 1280x860 dark demo card for Day 28 from results.json and sample.txt."""
import json
from decimal import Decimal, ROUND_HALF_UP

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = json.load(open("results.json"))
BG, FG, DIM = "#0d1117", "#c9d1d9", "#8b949e"
plt.rcParams.update({"font.family": "DejaVu Sans Mono", "text.color": FG,
                     "axes.labelcolor": FG, "xtick.color": DIM, "ytick.color": DIM,
                     "axes.edgecolor": "#30363d"})


def b(x):
    return str(Decimal(repr(round(x, 4))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


fig = plt.figure(figsize=(12.8, 8.6), dpi=100, facecolor=BG)
fig.text(0.045, 0.945, "DAY 28  |  2.22 BITS PER CHARACTER, 21% BETTER THAN AN N-GRAM",
         fontsize=22, weight="bold", color="#ffffff")
fig.text(0.045, 0.897, "Shakespeare, 1.1 MB - a 1.5M-parameter GRU, 5 epochs, checkpoint chosen on validation, test block scored once",
         fontsize=11, color=DIM)

# ---- left: bits per character, lower is better ----
ax = fig.add_axes([0.115, 0.28, 0.375, 0.53])
ax.set_facecolor(BG)
names = ["uniform", "unigram", "5-gram", "bigram", "GRU"]
vals = [R["baselines"]["uniform"]["test"], R["baselines"]["1gram"]["test"],
        R["baselines"]["5gram"]["test"], R["baselines"]["2gram"]["test"],
        R["model"]["test_bits"]]
cols = ["#484f58", "#484f58", "#484f58", "#484f58", "#3fb950"]
y = np.arange(len(vals))[::-1]
ax.barh(y, vals, color=cols, height=0.62)
for yy, v in zip(y, vals):
    ax.text(v + 0.06, yy, b(v), va="center", fontsize=11.5,
            color="#3fb950" if v == vals[-1] else FG,
            fontweight="bold" if v == vals[-1] else "normal")
ax.set_yticks(y)
ax.set_yticklabels(names, fontsize=10.5)
ax.set_xlim(0, 7.0)
ax.set_xlabel("bits per character on the held-out test block (lower is better)", fontsize=9.5)
ax.set_title("next-character prediction, test block", fontsize=11.5, color=FG, loc="left", pad=8)
ax.grid(axis="x", color="#21262d", lw=0.8)
ax.set_axisbelow(True)

# ---- top right: validation curve ----
ax2 = fig.add_axes([0.565, 0.55, 0.385, 0.26])
ax2.set_facecolor(BG)
hist = R["model"]["history"]
eps = [h["epoch"] for h in hist]
vv = [h["val_bits"] for h in hist]
ax2.plot(eps, vv, color="#2f81f7", lw=2.2, marker="o", ms=4.5)
ax2.set_title("validation bits per character, per epoch", fontsize=10.5, color=FG, loc="left", pad=6)
ax2.set_ylim(min(vv) - 0.04, max(vv) + 0.04)
ax2.set_xlabel("epoch", fontsize=9)
ax2.set_xticks(eps)
ax2.grid(color="#21262d", lw=0.8)
ax2.set_axisbelow(True)
for x, v in zip(eps, vv):
    ax2.annotate(b(v), (x, v), textcoords="offset points", xytext=(0, -14), ha="center",
                 fontsize=9, color=DIM)

# ---- bottom right: sample ----
sample = " ".join(open("sample.txt").read().split())
fig.text(0.565, 0.435, "SAMPLE, TEMPERATURE 0.8, PROMPT \"ROMEO:\"", fontsize=10, color=DIM)
words = sample.split(" ")
lines, cur = [], ""
for w in words:
    if len(cur) + len(w) + 1 > 52:
        lines.append(cur)
        cur = w
    else:
        cur = (cur + " " + w).strip()
    if len(lines) == 6:
        break
if cur and len(lines) < 6:
    lines.append(cur)
for i, ln in enumerate(lines):
    fig.text(0.565, 0.395 - i * 0.042, ln, fontsize=9.6, color=FG)

fig.text(0.045, 0.115, "Protocol: contiguous 90/5/5 split of the corpus; model size, sequence length and epoch count chosen on the", fontsize=10, color=DIM)
fig.text(0.045, 0.083, "validation block, test scored once. N-gram baselines fitted on the training block only.", fontsize=10, color=DIM)
fig.text(0.045, 0.048, f"GRU 1,473,569 params | vocab {R['model']['vocab']} chars | 5 epochs on 1 CPU core", fontsize=9.5, color=DIM)
fig.text(0.955, 0.048, "github.com/youssefdahroug/ai-charlm", fontsize=9.5, color="#2f81f7", ha="right")

fig.savefig("demo.png", facecolor=BG)
print("wrote demo.png")
