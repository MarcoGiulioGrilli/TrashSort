"""TrashSort - Milestone 2: descriptive and inferential analysis of the DoE results."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"; FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
Y = "val_macro_f1"

df = pd.read_csv(RES / "results.csv")
df["lr"] = df["lr"].map(lambda v: f"{v:.0e}".replace("e-0", "e-"))
df["layers"] = df["layers"].astype(str); df["batch"] = df["batch"].astype(str); df["block"] = df["block"].astype(str)
FACT = [f for f in ["lr", "layers", "batch"] if df[f].nunique() > 1]
df["combo"] = "LR " + df["lr"] + " / L " + df["layers"] + " / B " + df["batch"]
out = {}

# ---- raw data table: treatment x block
raw = df.pivot_table(index=["treatment", "lr", "layers", "batch"], columns="block", values=Y).round(4)
raw.to_csv(RES / "raw_table.csv"); out["raw"] = raw.reset_index().to_dict(orient="records")

# ---- descriptive statistics
desc_t = df.groupby(["treatment", "lr", "layers", "batch"])[Y].agg(["mean", "var", "std", "min", "max"])
desc_t.to_csv(RES / "descriptive_treatments.csv")
desc_f = {f: df.groupby(f)[Y].agg(["mean", "var", "std", "min", "max", "count"]) for f in FACT + ["block"]}
for f, d in desc_f.items(): d.to_csv(RES / f"descriptive_{f}.csv")
out["desc_treatments"] = desc_t.reset_index().to_dict(orient="records")
out["desc_factors"] = {f: d.reset_index().to_dict(orient="records") for f, d in desc_f.items()}

# ---- boxplots, one per factor
labels = {"lr": "Learning rate (fine-tuning)", "layers": "Fine-tuned layers", "batch": "Batch size"}
for f in FACT:
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    lv = sorted(df[f].unique(), key=lambda s: float(s))
    ax.boxplot([df.loc[df[f] == l, Y] for l in lv], tick_labels=lv, widths=0.5,
               medianprops=dict(color="#1f5f8b", lw=2), flierprops=dict(marker="o", ms=4))
    ax.set_xlabel(labels[f]); ax.set_ylabel("Validation macro F1"); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / f"box_{f}.png", dpi=200); plt.close(fig)
fig, ax = plt.subplots(figsize=(9.5, 3.8))
order = desc_t.reset_index().sort_values("treatment")
ax.boxplot([df.loc[df.treatment == t, Y] for t in order.treatment], tick_labels=[f"T{t}" for t in order.treatment],
           widths=0.5, medianprops=dict(color="#1f5f8b", lw=2))
ax.set_xlabel("Treatment"); ax.set_ylabel("Validation macro F1"); ax.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(FIG / "box_treatments.png", dpi=200); plt.close(fig)

# ---- one scatter plot per factor (every run, jittered, with the level mean)
rng = np.random.default_rng(0)
for f in FACT:
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    lv = sorted(df[f].unique(), key=lambda s: float(s))
    for i, l in enumerate(lv):
        v = df.loc[df[f] == l, Y]
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=22, color="#1f5f8b", alpha=0.75)
        ax.plot([i - 0.25, i + 0.25], [v.mean(), v.mean()], color="#c0392b", lw=2)
    ax.set_xticks(range(len(lv)), lv); ax.set_xlabel(labels[f]); ax.set_ylabel("Validation macro F1"); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / f"scatter_{f}.png", dpi=200); plt.close(fig)

# ---- one boxplot including all factors
fig, ax = plt.subplots(figsize=(8.5, 3.9))
data, ticks, pos, x = [], [], [], 0
for f in FACT:
    for l in sorted(df[f].unique(), key=lambda s: float(s)):
        data.append(df.loc[df[f] == l, Y]); ticks.append(f"{l}"); pos.append(x); x += 1
    x += 0.8
ax.boxplot(data, positions=pos, widths=0.55, medianprops=dict(color="#1f5f8b", lw=2), flierprops=dict(marker="o", ms=4))
ax.set_xticks(pos, ticks); ax.set_ylabel("Validation macro F1"); ax.grid(axis="y", alpha=.3)
start = 0
for f in FACT:
    n = df[f].nunique(); mid = (pos[start] + pos[start + n - 1]) / 2
    ax.text(mid, -0.16, labels[f], transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=10)
    start += n
fig.tight_layout(); fig.savefig(FIG / "box_all_factors.png", dpi=200); plt.close(fig)

# ---- GLM: factorial with blocks
formula = f"{Y} ~ " + " * ".join(f"C({f}, Sum)" for f in FACT) + " + C(block, Sum)"
model = smf.ols(formula, data=df).fit()
anova = sm.stats.anova_lm(model, typ=3)
anova["partial_eta_sq"] = anova["sum_sq"] / (anova["sum_sq"] + anova.loc["Residual", "sum_sq"])
anova.loc["Residual", "partial_eta_sq"] = np.nan
anova.index = [i.replace(", Sum)", "").replace("C(", "") for i in anova.index]
anova = anova.drop(index="Intercept")
anova.round(5).to_csv(RES / "anova.csv")
out["anova"] = anova.reset_index().rename(columns={"index": "term"}).to_dict(orient="records")
out["model"] = {"r2": model.rsquared, "adj_r2": model.rsquared_adj, "F": model.fvalue, "p": model.f_pvalue,
                "df_model": model.df_model, "df_resid": model.df_resid}

# ---- model validation
resid = model.resid
sh = stats.shapiro(resid); ks = stats.kstest((resid - resid.mean()) / resid.std(ddof=1), "norm")
groups = [g[Y].values for _, g in df.groupby("treatment")]
lev_mean = stats.levene(*groups, center="mean"); lev_med = stats.levene(*groups, center="median")
out["validation"] = {"shapiro_W": sh.statistic, "shapiro_p": sh.pvalue, "ks_p": ks.pvalue,
                     "levene_mean_F": lev_mean.statistic, "levene_mean_p": lev_mean.pvalue,
                     "levene_median_F": lev_med.statistic, "levene_median_p": lev_med.pvalue}
fig, ax = plt.subplots(figsize=(4.6, 4))
(osm, osr), (slope, inter, r) = stats.probplot(resid, dist="norm")
ax.scatter(osm, osr, s=18, color="#1f5f8b"); ax.plot(osm, slope * np.array(osm) + inter, color="#c0392b", lw=1.5)
ax.set_xlabel("Theoretical quantiles (normal)"); ax.set_ylabel("Ordered residuals"); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(FIG / "normal_probability_plot.png", dpi=200); plt.close(fig)
fig, ax = plt.subplots(figsize=(4.6, 4))
ax.scatter(model.fittedvalues, resid, s=18, color="#1f5f8b"); ax.axhline(0, color="#c0392b", lw=1)
ax.set_xlabel("Fitted values"); ax.set_ylabel("Residuals"); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(FIG / "residuals_vs_fitted.png", dpi=200); plt.close(fig)

# ---- main effects and interaction plots
fig, axes = plt.subplots(1, len(FACT), figsize=(3.4 * len(FACT), 3.3), sharey=True)
for ax, f in zip(axes, FACT):
    m = df.groupby(f)[Y].mean(); m = m.loc[sorted(m.index, key=float)]
    ax.plot(m.index, m.values, "o-", color="#1f5f8b"); ax.set_xlabel(labels[f]); ax.grid(alpha=.3)
axes[0].set_ylabel("Mean validation macro F1")
fig.tight_layout(); fig.savefig(FIG / "main_effects.png", dpi=200); plt.close(fig)
from itertools import combinations
pairs = list(combinations(FACT, 2))
fig, axes = plt.subplots(1, len(pairs), figsize=(5.5 * len(pairs), 3.8), sharey=True, squeeze=False)
for ax, (a, b) in zip(axes[0], pairs):
    m = df.groupby([a, b])[Y].mean().unstack()
    m = m.loc[sorted(m.index, key=float), sorted(m.columns, key=float)]
    for c in m.columns: ax.plot(m.index, m[c], "o-", label=f"{labels[b].split(' (')[0]} = {c}")
    ax.set_xlabel(labels[a]); ax.grid(alpha=.3); ax.legend(fontsize=7)
axes[0][0].set_ylabel("Mean validation macro F1")
fig.tight_layout(); fig.savefig(FIG / "interactions.png", dpi=200); plt.close(fig)

# ---- best combination
tuk = pairwise_tukeyhsd(df[Y], df["combo"], alpha=0.05)
tk = pd.DataFrame(tuk.summary().data[1:], columns=tuk.summary().data[0])
tk.to_csv(RES / "tukey_combinations.csv", index=False)
best = desc_t.reset_index().sort_values("mean", ascending=False)
out["ranking"] = best.to_dict(orient="records")
bc = "LR {lr} / L {layers} / B {batch}".format(**best.iloc[0].to_dict())
sub = tk[(tk.group1 == bc) | (tk.group2 == bc)]
out["tukey_best"] = {"best": bc, "not_different_from": sorted(
    set(sub.loc[~sub.reject, "group1"]).union(sub.loc[~sub.reject, "group2"]) - {bc})}

# ---- robustness checks for the significant factor(s)
sig = [r["term"] for r in out["anova"] if r["term"] in FACT and r["PR(>F)"] < 0.05]
out["kruskal"] = {}; out["tukey_factor"] = {}
for f in sig:
    kw = stats.kruskal(*[g[Y].values for _, g in df.groupby(f)])
    out["kruskal"][f] = {"H": kw.statistic, "p": kw.pvalue}
    tf = pairwise_tukeyhsd(df[Y], df[f], alpha=0.05)
    out["tukey_factor"][f] = [dict(zip(tf.summary().data[0], row)) for row in tf.summary().data[1:]]

# ---- estimated marginal means with 95% CI (SPSS-style profile plot)
if FACT == ["lr", "layers"]:
    t95 = stats.t.ppf(0.975, model.df_resid); n_cell = int(df.groupby(["lr", "layers"]).size().min())
    hw = t95 * np.sqrt(model.mse_resid / n_cell)
    emm = df.groupby(["lr", "layers"])[Y].mean().unstack()
    emm = emm.loc[sorted(emm.index, key=float), sorted(emm.columns, key=float)]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    xs = np.arange(len(emm.columns)); off = {lv: (i - 1) * 0.06 for i, lv in enumerate(emm.index)}
    for lv in emm.index:
        ax.errorbar(xs + off[lv], emm.loc[lv].values, yerr=hw, marker="o", capsize=5, lw=1.6, label=f"LR = {lv}")
    ax.set_xticks(xs, emm.columns); ax.set_xlabel(labels["layers"]); ax.set_ylabel("Estimated marginal mean (val. macro F1)")
    ax.grid(axis="y", alpha=.3); ax.legend(title="Learning rate", fontsize=8, title_fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.text(0.99, -0.2, "Error bars: 95% CI", transform=ax.transAxes, ha="right", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "emm_ci.png", dpi=200); plt.close(fig)
    out["emm"] = {"half_width": hw, "t": t95, "mse": model.mse_resid, "df": model.df_resid,
                  "cells": [{"lr": a, "layers": b, "mean": emm.loc[a, b]} for a in emm.index for b in emm.columns]}
json.dump(out, open(RES / "analysis.json", "w"), indent=2, default=float)
print(anova.round(4)); print(out["model"]); print(out["validation"]); print(best.head(8)); print(out["tukey_best"])
