"""Charts for the final TrustUQA report and deck from combined 300-question results."""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RES = Path(os.environ.get("TRUSTUQA_OUT_DIR", HERE / "results"))
OUT = Path(os.environ.get("TRUSTUQA_FIG_DIR", HERE / "figures"))
OUT.mkdir(parents=True, exist_ok=True)
S = json.loads((RES / "summary_combined300.json").read_text(encoding="utf-8"))

plt.rcParams["font.family"] = "Microsoft YaHei"
plt.rcParams["axes.unicode_minus"] = False

DS = ["WTQ", "WebQSP", "MetaQA", "CronQuestion"]
LABELS = ["WTQ\n（表格）", "WebQSP\n（知识图谱）", "MetaQA\n（知识图谱）", "CronQuestion\n（时序图谱）"]
METHODS = ["LLM-Direct", "RAG-Balanced", "TrustUQA-LLM"]
COLORS = ["#B8B2A2", "#4D6A89", "#D9553D"]

# ---- chart 1: accuracy grouped bars
fig, ax = plt.subplots(figsize=(9.2, 4.2), dpi=220)
x = np.arange(len(DS))
w = 0.25
for i, m in enumerate(METHODS):
    vals = [100 * S["datasets"][ds][m]["correct_rate"] for ds in DS]
    bars = ax.bar(x + (i - 1) * w, vals, w, label=m, color=COLORS[i], edgecolor="none", zorder=3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.1f}", ha="center", va="bottom",
                fontsize=8.2, color="#222222")
ax.set_xticks(x)
ax.set_xticklabels(LABELS, fontsize=9)
ax.set_ylabel("正确率 / 命中率 (%)", fontsize=9.5)
ax.set_ylim(0, 108)
ax.grid(axis="y", color="#DDD9CF", linewidth=0.7, zorder=0)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
for spine in ["left", "bottom"]:
    ax.spines[spine].set_color("#9B978C")
ax.tick_params(axis="y", labelsize=8.5, colors="#444444")
ax.tick_params(axis="x", length=0, colors="#333333")
ax.legend(ncol=3, frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0.0, 1.12))
ax.set_title("300 题合并结果：各数据集正确率（每数据集 n=75）", fontsize=11, loc="left", pad=16, color="#1F2933")
fig.tight_layout()
fig.savefig(OUT / "combined_accuracy.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---- chart 2: cost & overall accuracy
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), dpi=220, gridspec_kw={"width_ratios": [1.15, 1]})
ax = axes[0]
vals = [S["methods"][m]["avg_tokens_per_q"] for m in METHODS]
bars = ax.barh(METHODS[::-1], vals[::-1], color=COLORS[::-1], height=0.58, zorder=3)
for b, v in zip(bars, vals[::-1]):
    ax.text(v + 70, b.get_y() + b.get_height() / 2, f"{v:,.0f}", va="center", fontsize=9, color="#222222")
ax.set_xlim(0, 3900)
ax.set_xlabel("平均 tokens / 题", fontsize=9)
ax.grid(axis="x", color="#DDD9CF", linewidth=0.7, zorder=0)
for spine in ["top", "right", "left"]:
    ax.spines[spine].set_visible(False)
ax.spines["bottom"].set_color("#9B978C")
ax.tick_params(labelsize=8.5, length=0, colors="#333333")
ax.set_title("每题平均 LLM 调用成本（tokens）", fontsize=10.5, loc="left", color="#1F2933")

ax = axes[1]
acc = [100 * S["methods"][m]["correct_rate"] for m in METHODS]
ci = [100 * (S["methods"][m]["hit_ci95"][1] - S["methods"][m]["hit_ci95"][0]) / 2 for m in METHODS]
bars = ax.bar(METHODS, acc, color=COLORS, width=0.55, zorder=3)
ax.errorbar(range(3), acc, yerr=ci, fmt="none", ecolor="#333333", elinewidth=1, capsize=3, zorder=4)
for i, (b, v) in enumerate(zip(bars, acc)):
    ax.text(i, min(v + ci[i] + 2, 99), f"{v:.1f}%", ha="center", va="bottom", fontsize=9, color="#222222")
ax.set_ylim(0, 105)
ax.set_ylabel("总体正确率 (%)", fontsize=9)
ax.grid(axis="y", color="#DDD9CF", linewidth=0.7, zorder=0)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
for spine in ["left", "bottom"]:
    ax.spines[spine].set_color("#9B978C")
ax.tick_params(axis="both", labelsize=8, colors="#333333")
ax.tick_params(axis="x", length=0)
ax.set_title("总体正确率（n=300，误差线为 95% CI）", fontsize=10.5, loc="left", color="#1F2933")
fig.tight_layout(w_pad=2.0)
fig.savefig(OUT / "combined_cost.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---- chart 3 (for deck): round consistency
fig, ax = plt.subplots(figsize=(5.6, 3.6), dpi=220)
x = np.arange(3)
w = 0.36
r1 = [100 * S["by_round"]["pilot25"]["methods"][m]["correct_rate"] for m in METHODS]
r2 = [100 * S["by_round"]["pilot50"]["methods"][m]["correct_rate"] for m in METHODS]
b1 = ax.bar(x - w / 2, r1, w, label="第一轮 n=100", color="#C9C5B9", zorder=3)
b2 = ax.bar(x + w / 2, r2, w, label="第二轮 n=200", color="#D9553D", zorder=3)
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}", ha="center",
                va="bottom", fontsize=7.5, color="#222222")
ax.set_xticks(x)
ax.set_xticklabels(METHODS, fontsize=8)
ax.set_ylim(0, 100)
ax.set_ylabel("总体正确率 (%)", fontsize=8.5)
ax.grid(axis="y", color="#DDD9CF", linewidth=0.6, zorder=0)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
for spine in ["left", "bottom"]:
    ax.spines[spine].set_color("#9B978C")
ax.tick_params(labelsize=8, colors="#333333", length=0)
ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "round_consistency.png", bbox_inches="tight", facecolor="white")
plt.close(fig)
print("charts saved to", OUT)
