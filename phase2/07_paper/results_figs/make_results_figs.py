"""Results figures for v14. Every value is read from a results file (paths below)."""
import csv, json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); P2 = os.path.dirname(os.path.dirname(H))
A3 = f"{P2}/03_experiments/results"; EXD = f"{P2}/07_paper/analysis_extra"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
C_B, C_D, C_H, GREY = "#B4532F", "#1E4A85", "#5E6A76", "#9AA3AC"
NAMES = {"nfcorpus":"NFCorpus","scifact":"SciFact","fiqa":"FiQA","scidocs":"SciDocs","arguana":"ArguAna",
         "trec-covid":"TREC-COVID","quora":"Quora","webis-touche2020":"Touché-2020"}

# ---- Fig R1: per-collection nDCG@10, BM25 / BGE-b / Hybrid(BGE-b)  [A3/w7_effect_sizes.csv]
rows = list(csv.DictReader(open(f"{A3}/w7_effect_sizes.csv")))
bm, de, hy = {}, {}, {}
for r in rows:
    if r["dataset"] in NAMES:
        if r["comparison"] == "BGE-b - BM25": de[r["dataset"]] = float(r["mean_a"]); bm[r["dataset"]] = float(r["mean_b"])
        if r["comparison"] == "H(BGE-b) - BM25": hy[r["dataset"]] = float(r["mean_a"])
ds = list(NAMES)
fig, ax = plt.subplots(figsize=(7.0, 2.8)); w = 0.27
for i, (v, c, lab) in enumerate([(bm, C_B, "BM25"), (de, C_D, "BGE-b (dense)"), (hy, C_H, "Hybrid 50/50 (BM25 + BGE-b)")]):
    ax.bar([j + (i-1)*w for j in range(8)], [v[d] for d in ds], w, color=c, label=lab)
ax.set_xticks(range(8)); ax.set_xticklabels([NAMES[d] for d in ds])
ax.set_ylabel("nDCG@10"); ax.set_ylim(0, 1); ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=8)
mb, md, mh = (sum(v[d] for d in ds)/8 for v in (bm, de, hy))
ax.set_title(f"Macro average: BM25 {mb:.3f} · BGE-b {md:.3f} · Hybrid {mh:.3f}", fontsize=9, loc="left")
fig.tight_layout(); fig.savefig(f"{H}/fig_r1_baselines.png", dpi=300); plt.close(fig)

# ---- Fig R2: router minus always-hybrid, 18 configurations, selected variant [A3/w1_router_macro.csv]
rr = [r for r in csv.DictReader(open(f"{A3}/w1_router_macro.csv")) if r["variant"] == "selected"]
def lab(c):
    t, enc, *rest = c.split("_"); enc = {"bge":"BGE-s","bgebase":"BGE-b","minilm":"MiniLM"}[enc]
    s = "Tier " + t + ", " + enc
    if "bm25lodo" in c: s += ", tuned BM25"
    if "pct" in c: s += ", percentile-scaled"
    if c.endswith("k5"): s += " (5 coll.)"
    return s
rr.sort(key=lambda r: float(r["router_minus_H"]))
fig, ax = plt.subplots(figsize=(5.2, 4.6))
y = range(len(rr)); d = [float(r["router_minus_H"]) for r in rr]
ax.axvline(0, color="black", lw=0.8); ax.axvspan(0.005, 0.012, color="#E4EFE6", zorder=0)
ax.text(0.0055, len(rr)-0.4, "pass\nzone\n(≥ +0.005)", fontsize=7, va="top", color="#2F6B3A")
ax.hlines(list(y), 0, d, color=GREY, lw=1); ax.plot(d, list(y), "o", color=C_D, ms=4)
ax.set_yticks(list(y)); ax.set_yticklabels([lab(r["config"]) for r in rr], fontsize=7)
ax.set_xlabel("Router − always-hybrid (macro nDCG@10)"); ax.set_xlim(-0.018, 0.012); ax.set_xticks([-0.015,-0.010,-0.005,0,0.005,0.010]); ax.tick_params(axis="x", labelsize=7)
ax.set_title(f"{sum(x >= 0.005 for x in d)} of {len(d)} routers pass", fontsize=9, loc="left")
fig.tight_layout(); fig.savefig(f"{H}/fig_r2_routers.png", dpi=300); plt.close(fig)

# ---- Fig R3: every attempt to beat the 50/50 hybrid, with 95% bootstrap CIs
ex2 = json.load(open(f"{EXD}/extra_numbers_v2.json")); ex1 = json.load(open(f"{EXD}/extra_numbers.json"))
p2 = json.load(open(f"{EXD}/p2_rest_v2.json")); af = json.load(open(f"{P2}/05_alpha_fewshot/results.json"))
items = [
 ("Router, unseen collections\n(BGE-b, Tier A)", ex2["router"]["A_bgebase_std_k8/selected"]["all"], "planned"),
 ("P1 per-query weight\n(MiniLM)", ex2["P1_e1_ridge_minilm"]["all"], "planned"),
 ("P2 weight from re-ranker\nlabels (MiniLM)", p2["minilm"]["five"], "planned"),
 ("P3 cross-encoder re-rank\nof hybrid (MiniLM)", ex1["P3_ce_hybrid"], "planned"),
 ("P4 router trained in-domain (BGE-s)\nties best fixed system", ex2["P4_A_bge_std_k8_router_H"]["all"], "planned"),
 ("Weight tuned per collection,\n20 labels (BGE-b)", {"delta": af["bgebase/k20"]["macro"], "lo": af["bgebase/k20"]["lo"], "hi": af["bgebase/k20"]["hi"]}, "added"),
]
fig, ax = plt.subplots(figsize=(5.2, 3.6))
for i, (n, v, kind) in enumerate(items[::-1]):
    c = "#8A2E2E" if kind == "added" else (C_D if v["lo"] > 0 else GREY)
    ax.plot([v["lo"], v["hi"]], [i, i], color=c, lw=1.6); ax.plot(v["delta"], i, "s" if kind=="added" else "o", color=c, ms=5)
    ax.text(v["delta"], i + 0.12, f"{v['delta']:+.3f}".replace("-","−"), ha="center", va="bottom", fontsize=7, color=c)
ax.axvline(0, color="black", lw=0.8)
ax.set_yticks(range(len(items))); ax.set_yticklabels([n for n, _, _ in items[::-1]], fontsize=7)
ax.set_xlabel("Change vs. 50/50 hybrid (macro nDCG@10)\n95% bootstrap CI"); ax.set_xlim(-0.065, 0.045)
ax.text(0.01, -0.30, "■ additional analysis, not planned in advance  ·  blue/red = 95% CI above 0", transform=ax.transAxes, ha="left", fontsize=6.5, color="#333333")
fig.tight_layout(); fig.savefig(f"{H}/fig_r3_attempts.png", dpi=300); plt.close(fig)
print("router passes:", sum(x >= 0.005 for x in d), len(d), "min/max", min(d), max(d))
for n, v, k in items: print(n.replace("\n"," "), round(v["delta"],4), round(v["lo"],4), round(v["hi"],4))
print("macro", mb, md, mh)
