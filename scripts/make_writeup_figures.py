"""Redraw the write-up figures.

Figures 1, 2 and 4 use values printed by the executed notebooks in ../notebooks (V20: RC1 shift decomposition, RC5;
V21: PROBE tables); each value block names its source. Figure 3 reads the soundscape notebook's CSV outputs.

    python make_writeup_figures.py [--soundscape-dir PATH]   # PATH holds soundscape_hourly.csv, soundscape_station_summary.csv
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures"; OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight", "axes.titlelocation": "left"})
FOCAL, OTHER, ORACLE = "#1b6ca8", "#b0b0b0", "#6e6e6e"
BINS = ["0", "(0,.05]", "(.05,.15]", "(.15,.3]", "(.3,.5]", "(.5,.7]", "(.7,1]"]
X = np.arange(len(BINS))

def fig1():
    # V20 notebook, cell 'RC1 shift decomposition' (C_phys_post column): gap and 95% (site,day)-block bootstrap CI
    gaps = [("New hull group", 0.0025, -0.0039, 0.0087), ("Never-trained gen.", 0.0235, 0.0167, 0.0304),
            ("Station | unseen gen.", 0.0307, 0.0189, 0.0410), ("Unseen gen. family", 0.0395, 0.0301, 0.0493),
            ("New station", 0.0431, 0.0339, 0.0518)]
    # V20 notebook, 'RC5 selected rule on transfer rows by true-share bin'
    rmse = [0.1023, 0.0960, 0.0918, 0.1123, 0.1668, 0.2414, 0.3184]
    bias = [0.0566, 0.0534, 0.0261, -0.0179, -0.0813, -0.1355, -0.2330]
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.9, 2.4), gridspec_kw=dict(width_ratios=[1.0, 1.15], wspace=0.45))
    for i, (_, v, lo, hi) in enumerate(gaps):
        a.plot([lo, hi], [i, i], color=FOCAL, lw=1.2); a.plot(v, i, "o", color=FOCAL, ms=4)
    a.axvline(0, color="0.6", lw=0.7, zorder=0); a.set_yticks(range(len(gaps))); a.set_yticklabels([g[0] for g in gaps])
    a.set_xlabel("RMSE increase (95% CI)"); a.set_title("a  Hull identity costs nothing"); a.set_xlim(-0.01, 0.06)
    b.plot(X, rmse, "o-", color=FOCAL, ms=3.5, label="RMSE"); b.plot(X, bias, "s--", color="#c0504d", ms=3.5, label="Mean bias")
    b.axhline(0, color="0.6", lw=0.7); b.set_xticks(X); b.set_xticklabels(BINS, rotation=35, ha="right")
    b.set_xlabel("True share bin"); b.set_ylabel("Error"); b.set_title("b  Large shares are under-predicted"); b.legend(loc="upper left")
    fig.savefig(OUT / "fig1_validation.png"); plt.close(fig)

def fig2():
    # V21 notebook, 'PROBE RMSE by true-share bin': rows C_pi0, E1_cell_local_e10, E2_coh_t2
    c_bin = [0.1082, 0.1103, 0.1104, 0.1226, 0.1639, 0.2319, 0.2960]
    e1_bin = [0.0000, 0.0131, 0.0399, 0.0758, 0.1253, 0.1701, 0.2380]
    e2_bin = [0.4975, 0.4816, 0.4238, 0.3447, 0.2848, 0.2914, 0.3894]
    # V21 notebook, 'PROBE mean predicted share on REAL unmodified held-out windows': rows C_pi0, E2_coh_t2
    st = ["1 Richards Bay", "2 Durban", "3 Cape Recife", "4 Bird Island", "5 St Croix Island", "6 Riy Banks", "7 St Francis",
          "9 Fish Hoek", "10 Sea Point", "13 Saldanha Bay"]
    c0 = [0.082, 0.113, 0.002, 0.008, 0.087, 0.004, 0.148, 0.095, 0.012, 0.028]
    e0 = [0.381, 0.150, 0.945, 0.322, 0.106, 0.978, 0.596, 0.121, 0.200, 0.259]
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.9, 2.55), gridspec_kw=dict(wspace=0.62))
    h1, = a.plot(X, e2_bin, "s-", color=OTHER, ms=3.5, label="Blind decomposition (E2)")
    h2, = a.plot(X, c_bin, "o-", color=FOCAL, ms=3.5, lw=1.4, label="Learned model C")
    h3, = a.plot(X, e1_bin, "^--", color=ORACLE, ms=3.5, label="Oracle support (E1)")
    a.set_xticks(X); a.set_xticklabels(BINS, rotation=35, ha="right"); a.set_xlabel("True share bin"); a.set_ylabel("RMSE")
    a.set_title("a  Only an oracle beats C")
    o = np.argsort(c0); yy = np.arange(len(st))
    for i, j in enumerate(o):
        b.plot([c0[j], e0[j]], [i, i], color="0.88", lw=0.8, zorder=1)
    b.scatter(np.array(e0)[o], yy, marker="s", s=14, color=OTHER, zorder=3); b.scatter(np.array(c0)[o], yy, s=14, color=FOCAL, zorder=4)
    b.set_yticks(yy); b.set_yticklabels(np.array(st)[o]); b.set_xlabel("Mean predicted share (truth 0)"); b.set_title("b  Real unmodified windows")
    fig.legend(handles=[h2, h3, h1], loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3)
    fig.savefig(OUT / "fig2_decomposition.png"); plt.close(fig)

def fig4():
    # sd(y) = 0.209 from historical constant submissions (write-up Appendix A; audit only)
    sd = 0.209; r = np.linspace(0, 1, 2001)
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    ax.plot(r, 1 - sd * np.sqrt(1 - r ** 2), color=FOCAL, lw=1.4)
    for px, py, lab, t in [(0.0, 1 - sd, "best constant  0.791", (0.04, 0.83)),
                           (0.467, 1 - sd * np.sqrt(1 - 0.467 ** 2), "V6 + LB calibration  0.815", (0.18, 0.88)),
                           (np.sqrt(1 - (0.005 / sd) ** 2), 0.995, "top public score  0.995", (0.42, 0.975))]:
        ax.plot(px, py, "o", color="#333333", ms=3.5); ax.annotate(lab, (px, py), t, fontsize=7, arrowprops=dict(arrowstyle="-", lw=0.6))
    ax.set_xlabel("Correlation of prediction with test target"); ax.set_ylabel("Best attainable score")
    ax.set_ylim(0.775, 1.008); fig.savefig(OUT / "fig4_ceiling.png"); plt.close(fig)

def fig3(d):
    """(a) hourly ship-band level by station; (b) transient index vs mean predicted share on real unmodified windows."""
    import pandas as pd
    H = pd.read_csv(d / "soundscape_hourly.csv"); S = pd.read_csv(d / "soundscape_station_summary.csv")
    S["key"] = S.site.str.split().str[0].astype(int)
    # V21 notebook, 'PROBE mean predicted share on REAL unmodified held-out windows': rows C_pi0 and E2_coh_t2
    c0 = {1: 0.082, 10: 0.012, 13: 0.028, 2: 0.113, 3: 0.002, 4: 0.008, 5: 0.087, 6: 0.004, 7: 0.148, 9: 0.095}
    e2 = {1: 0.381, 10: 0.200, 13: 0.259, 2: 0.150, 3: 0.945, 4: 0.322, 5: 0.106, 6: 0.978, 7: 0.596, 9: 0.121}
    site_of = dict(zip(S.key, S.site))
    keep = [k for k in sorted(S.key) if H[(H.band == "ship") & (H.site == site_of[k])].rel_db.notna().any()]
    M = np.array([H[(H.band == "ship") & (H.site == site_of[k])].sort_values("hour").rel_db.to_numpy() for k in keep])
    fig = plt.figure(figsize=(5.2, 2.6)); gs = fig.add_gridspec(1, 2, width_ratios=[1.3, 1.0], wspace=0.5)
    a = fig.add_subplot(gs[0, 0]); b = fig.add_subplot(gs[0, 1])
    cm = matplotlib.colormaps["RdBu_r"].copy(); cm.set_bad("0.92")
    im = a.imshow(np.ma.masked_invalid(M), aspect="auto", cmap=cm, vmin=-6, vmax=6, interpolation="nearest")
    a.set_yticks(range(len(keep))); a.set_yticklabels([site_of[k] for k in keep]); a.set_xticks(range(0, 24, 6))
    a.set_xlabel("Hour of day (UTC+2)"); a.set_title("a  Ship-band level by hour")
    cb = fig.colorbar(im, ax=a, orientation="horizontal", fraction=0.07, pad=0.30, aspect=30); cb.set_label("dB re station median (63-200 Hz)")
    x = S.transient_frac.to_numpy(); yE = S.key.map(e2).to_numpy(); yC = S.key.map(c0).to_numpy()
    hE = b.scatter(x, yE, marker="s", s=16, color=OTHER, label="Blind decomposition (E2)")
    hC = b.scatter(x, yC, marker="o", s=16, color=FOCAL, label="Learned model C")
    for xi, yi, k in zip(x, yE, S.key):
        b.annotate(str(k), (xi, yi), xytext=(3, 3), textcoords="offset points", fontsize=7, color="0.35")
    b.set_xlabel("Transient index (share of windows)"); b.set_ylabel("Predicted share (truth 0)")
    b.set_title("b  Transients drive blind false share")
    b.legend(handles=[hE, hC], loc="upper center", bbox_to_anchor=(0.35, -0.3))
    fig.savefig(OUT / "fig3_soundscape.png"); plt.close(fig)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--soundscape-dir", type=Path, default=None); args = ap.parse_args()
    fig1(); fig2(); fig4()
    if args.soundscape_dir is not None:
        fig3(args.soundscape_dir)
    print("figures written to", OUT)
