"""Статистичний аналіз результатів і побудова рисунків.
Запуск із кореня репозиторію: python3 src/analyze.py --dir results
Читає res_A.jsonl, res_B.jsonl, res_short.jsonl і записує в ту саму теку
numbers2.json, fig1_share.png і fig2_gap.png."""
import json
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ONLINE = ["First-Fit", "Best-Fit", "Scoring", "Hybrid"]
LABEL = {"First-Fit": "First-Fit", "Best-Fit": "Best-Fit", "Scoring": "Scoring",
         "Hybrid": "Комбінований", "Flex": "Еталон Flex", "Offline-OPT": "Офлайн-оптимум"}
COLORS = {"First-Fit": "#257de0", "Best-Fit": "#f47230", "Scoring": "#00b894",
          "Hybrid": "#f2a600", "Offline-OPT": "#222222", "Flex": "#7a7a7a"}
MARKS = {"First-Fit": "o", "Best-Fit": "s", "Scoring": "^", "Hybrid": "D", "Offline-OPT": "x"}
PAIRS = [("Best-Fit", "First-Fit"), ("Scoring", "Best-Fit"), ("Scoring", "First-Fit"),
         ("Hybrid", "Scoring"), ("Hybrid", "First-Fit")]


def load(p):
    df = pd.DataFrame([json.loads(l) for l in open(p)])
    df["share"] = df.served / df.guests * 100
    df["gap"] = (df.opt - df.served) / df.opt * 100
    return df


def ci(x):
    x = np.asarray(x, float)
    if len(x) < 2 or np.all(x == x[0]):
        return float(x.mean()), 0.0
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(h)


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(1, run)
    return adj


def pairs_table(df, keys):
    rows = []
    for key, g in df.groupby(keys):
        piv = g.pivot(index="seed", columns="alg", values="share")
        for a, b in PAIRS:
            d = (piv[a] - piv[b]).values
            m, h = ci(d)
            pv = 1.0 if np.all(d == 0) else stats.wilcoxon(piv[a], piv[b], zero_method="pratt").pvalue
            rows.append(dict(zip(keys, key if isinstance(key, tuple) else (key,)),
                             a=a, b=b, diff=m, lo=m - h, hi=m + h,
                             wins=int((d > 0).sum()), losses=int((d < 0).sum()), p=pv))
    t = pd.DataFrame(rows); t["p_holm"] = holm(t.p)
    return t


def main():
    A = load("res_A.jsonl")
    out = {"n_runs": int(A.groupby(["hall", "profile"]).seed.nunique().min()),
           "opt_proven": float(A[A.alg == "Offline-OPT"].proven.mean())}
    # агрегати
    agg = {}
    for (h, p, a), g in A.groupby(["hall", "profile", "alg"]):
        r = {}
        for m in ["share", "gap"]:
            r[m], r[m + "_ci"] = ci(g[m])
        if a in ONLINE:
            r["ar"] = ci(g.accepted / g.n * 100)[0]
            r["util"] = ci(g.util * 100)[0]
            r["fr"] = ci(g.frag_rej)[0]
            r["t_mean"] = float(g.t_mean.mean())
            r["t_p95_mean"] = float(g.t_p95.mean())
            r["t_p95_max"] = float(g.t_p95.max())
            r["t_max"] = float(g.t_max.max())
            r["zone"] = float(g.zone_ok.mean() * 100)
            r["n"] = float(g.n.mean())
        if a == "Hybrid":
            r["calls"] = float(g.repairs.mean())
            r["calls_share"] = float((g.repairs / g.n).mean() * 100)
            tot = g.repairs.sum()
            r["ok_pct"] = float(g.rep_ok.sum() / tot * 100) if tot else 0
            r["inf_pct"] = float(g.rep_infeasible.sum() / tot * 100) if tot else 0
            r["to_pct"] = float(g.rep_timeout.sum() / tot * 100) if tot else 0
            r["ok_day"] = float(g.rep_ok.mean())
            r["moves"] = float(g.moves.mean())
        if a == "Flex":
            r["flex_to"] = int(g.flex_timeouts.sum())
        agg[f"{h}|{p}|{a}"] = r
    out["agg"] = agg
    # розклад відхилення: Δ = Δ_adm + Δ_alloc
    dec = {}
    for (h, p), g in A.groupby(["hall", "profile"]):
        piv = g.pivot(index="seed", columns="alg", values="served")
        opt = piv["Offline-OPT"]
        d = {"adm": ci((opt - piv["Flex"]) / opt * 100)}
        for a in ONLINE:
            d[a] = ci((piv["Flex"] - piv[a]) / opt * 100)
            d[a + "_share_of_gap"] = float(((opt - piv["Flex"]) / (opt - piv[a])).replace([np.inf], np.nan).mean() * 100)
        d["hyb_eq_flex"] = int((piv["Hybrid"] == piv["Flex"]).sum())
        dec[f"{h}|{p}"] = d
    out["dec"] = dec
    T = pairs_table(A, ["hall", "profile"])
    out["pairs"] = T.to_dict("records")
    out["pairs_n"] = len(T)
    # чутливість
    import os
    for name, path in [(n_, p_) for n_, p_ in [("B", "res_B.jsonl"), ("short", "res_short.jsonl")] if os.path.exists(p_) and sum(1 for _ in open(p_)) >= 360]:
        S = load(path)
        s = {}
        for (h, a), g in S.groupby(["hall", "alg"]):
            s[f"{h}|{a}"] = dict(zip(["share", "share_ci"], ci(g.share))) | dict(zip(["gap", "gap_ci"], ci(g.gap)))
            if a == "Hybrid":
                s[f"{h}|{a}"]["t_p95_max"] = float(g.t_p95.max())
                s[f"{h}|{a}"]["t_max"] = float(g.t_max.max())
                s[f"{h}|{a}"]["n"] = float(g.n.mean())
        for (h), g in S.groupby("hall"):
            piv = g.pivot(index="seed", columns="alg", values="served")
            opt = piv["Offline-OPT"]
            s[f"{h}|adm"] = ci((opt - piv["Flex"]) / opt * 100)
            s[f"{h}|alloc_hyb"] = ci((piv["Flex"] - piv["Hybrid"]) / opt * 100)
        s["pairs"] = pairs_table(S, ["hall"]).to_dict("records")
        out[name] = s
    json.dump(out, open("numbers2.json", "w"), ensure_ascii=False, indent=1, default=float)

    # ---------- Рисунок 1 ----------
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    for ax, h in zip(axs, "SML"):
        for a in ONLINE + ["Offline-OPT"]:
            xs, ys, es = [], [], []
            for p in ["0.6", "0.9", "1.2"]:
                r = agg[f"{h}|{p}|{a}"]; xs.append(float(p)); ys.append(r["share"]); es.append(r["share_ci"])
            ax.errorbar(xs, ys, yerr=es, color=COLORS[a], marker=MARKS[a],
                        lw=1.2 if a == "Offline-OPT" else 2, ls="--" if a == "Offline-OPT" else "-",
                        ms=5, capsize=2, label=LABEL[a])
        ax.set_title(f"Зал {h}", fontsize=9)
        ax.set_xticks([0.6, 0.9, 1.2]); ax.set_xticklabels(["0,6", "0,9", "1,2"]); ax.set_xlabel("ρ")
        ax.grid(axis="y", color="#dddddd", lw=0.6); ax.set_axisbelow(True)
        for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
    axs[0].set_ylabel("Обслужені гості, %")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig("fig1_share.png", dpi=300); plt.close(fig)

    # ---------- Рисунок 2: розклад відхилення ----------
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
    wbar = 0.2
    for ax, p in zip(axs, ["0.6", "0.9", "1.2"]):
        for k, a in enumerate(ONLINE):
            xs = np.arange(3) + (k - 1.5) * wbar
            adm = [dec[f"{h}|{p}"]["adm"][0] for h in "SML"]
            alloc = [dec[f"{h}|{p}"][a][0] for h in "SML"]
            ax.bar(xs, adm, wbar * 0.9, color="#c9c9c9", edgecolor="white", lw=0.5,
                   label="Незнання майбутніх заявок" if k == 0 else None)
            ax.bar(xs, alloc, wbar * 0.9, bottom=adm, color=COLORS[a], edgecolor="white", lw=0.5,
                   label=LABEL[a])
        ax.set_xticks(range(3)); ax.set_xticklabels(list("SML"))
        ax.set_title(f"ρ = {p.replace('.', ',')}", fontsize=9)
        ax.grid(axis="y", color="#dddddd", lw=0.6); ax.set_axisbelow(True)
        for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
    axs[0].set_ylabel("Відхилення від оптимуму Δ, %")
    h_, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=5, frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig("fig2_gap.png", dpi=300); plt.close(fig)
    print("ok")


if __name__ == "__main__":
    import argparse, os
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results", help="тека з файлами res_*.jsonl")
    os.chdir(ap.parse_args().dir)
    main()
