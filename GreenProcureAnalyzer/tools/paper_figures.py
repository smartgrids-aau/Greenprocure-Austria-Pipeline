"""Build the manuscript's figures and the numbers behind its tables.

Six figures, each a pair of panels, one per municipality. Within a panel,
colour carries only the consumables/investment-goods distinction; bars are also
hatched for greyscale printing. Sizes suit one manuscript column at 300 dpi.
Also prints the numbers behind the manuscript tables.

Usage:
    cd GreenProcureAnalyzer
    python tools/paper_figures.py                     # writes to Output/paper_figures
    python tools/paper_figures.py --out <directory>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from GreenProcureAnalyzer.config import CONFIG
    from GreenProcureAnalyzer.pipeline.abc import _A_BOUNDARY, _B_BOUNDARY
else:
    from ..config import CONFIG
    from ..pipeline.abc import _A_BOUNDARY, _B_BOUNDARY

BLUE = "#2a78d6"
ORANGE = "#eb6834"
INK = "#1a1a19"
MUTED = "#6b6b68"
GRID = "#e3e2df"
# Sequential blue ramp, steps 100 -> 700 of the reference palette.
SEQ = LinearSegmentedColormap.from_list(
    "seqblue", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])

MUNIS = [("MunicipalityA_2018_2022", "MunA", "Municipality A"),
         ("MunicipalityB_2018_2022", "MunB", "Municipality B")]

# The ledger and the CPV labels are German; the manuscript is English. Only the
# categories that reach a figure need a translation, and anything unmapped falls
# back to its CPV label.
EN = {
    "Flockungsmittel": "Flocculants",
    "Bolzen und Schrauben": "Bolts and screws",
    "Wasserzähler": "Water meters",
    "Aluminium": "Aluminium",
    "Eisen": "Cast iron",
    "Gedruckte Bücher, Broschüren und Faltblätter": "Printed books and brochures",
    "Gedruckte Bücher": "Printed books",
    "Müllsäcke und -beutel aus Polyethylen": "Polyethylene bin liners",
    "Körnungen, Splitt, Steinmehl, Kiesel, Kies": "Crushed stone and grit",
    "Pflanzen": "Plants and potting soil",
    "Toilettenpapier": "Toilet paper",
    "Hydroxide als anorganische Grundchemikalien": "Inorganic hydroxides",
    "Auftausalz": "De-icing salt",
    "Register, Rechnungsbücher, Ordner, Formulare": "Ledgers, binders and forms",
    "Batterien": "Batteries",
    "Weihnachtskarten": "Greeting cards",
    "Gedruckte Noten": "Printed sheet music",
    "Ketten": "Chains",
    "Abfallsammelbehälter": "Waste containers",
    "Schläuche": "Hoses",
    "Leuchtdioden": "Light-emitting diodes",
    "Sammelbehälter": "Collection containers",
    "Zufahrtsrampen": "Access ramps",
    "Schutz- und Sicherheitskleidung": "Protective clothing",
    "Rohrleitungen, Rohrleitungssysteme, Leitungen, Ummantelungen, Rohre und zugehörige Artikel": "Pipelines and piping",
    "Rohrleitungen, Rohrleitungssysteme, Le": "Pipelines and piping",
    "Straßenschilder": "Road signs",
    "Straßenmarkierungsfarbe": "Road-marking materials",
    "Schneemarkierungsstangen": "Snow poles",
    "Polyaluminiumchlorid": "Polyaluminium chloride",
    "Eisenchlorid": "Iron(II) chloride",
    "Zierpflanzen, -gräser, -moose oder -flechten": "Ornamental plants",
    "Schutzkleidung": "Protective clothing",
    "Stickstoffdünger": "Nitrogen fertiliser",
    "Geländeabsicherungseinrichtungen": "Site safety barriers",
    "Rohre": "Pipes",
    "Konvexe Sicherheitsspiegel": "Convex safety mirrors",
    "Kalender": "Calendars",
    "Reinigungsmittel": "Cleaning agents",
    "Möbel": "Furniture",
    "Hosen": "Trousers",
}


def en(label: str, width: int = 28) -> str:
    """English name for a CPV label, shortened on a word boundary.

    Matched on a prefix, because the exported labels are sometimes truncated
    ("Register, Rechnungsbücher, Ordner, For"), and an exact-key lookup then
    silently falls through to the German first word.
    """
    raw = str(label).strip()
    text = EN.get(raw)
    if text is None:
        # Prefix match only for labels truncated by the export (>= 18 chars);
        # short keys such as "Eisen" must not capture "Eisenchlorid".
        for k, v in EN.items():
            if (len(raw) >= 18 and k.startswith(raw)) or (len(k) >= 18 and raw.startswith(k)):
                text = v
                break
    if text is None:
        text = raw
        for sep in (",", " und ", " sowie "):
            if sep in text:
                text = text.split(sep)[0]
                break
    if len(text) > width:
        cut = text[:width].rsplit(" ", 1)[0]
        text = (cut if len(cut) > width * 0.6 else text[:width]).rstrip(",") + "."
    return text

plt.rcParams.update({
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "grid.color": GRID,
    "grid.linewidth": 0.6,
})


def out_dir(cfg) -> Path:
    return cfg.resolve(cfg.output_dir)


def load(cfg, muni: str, name: str) -> pd.DataFrame:
    p = out_dir(cfg) / muni / name
    return pd.read_excel(p) if p.exists() else pd.DataFrame()


def tracks(cfg, muni: str, pre: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(consumables, investment goods) emission tables, labelled by track."""
    c = load(cfg, muni, f"{pre}_ABC_CO2.xlsx")
    k = load(cfg, muni, f"{pre}_ABC_CO2_capital.xlsx")
    c["track"] = "Consumables"
    k["track"] = "Investment goods"
    return c, k


def emission_abc_xyz(cfg, muni: str, pre: str) -> pd.DataFrame:
    """Consumable categories with an emission estimate: ABC_CO2 class + XYZ class."""
    c = load(cfg, muni, f"{pre}_ABC_CO2.xlsx")
    x = load(cfg, muni, f"{pre}_XYZ.xlsx")
    return c[["cpv_code", "ABC_CO2"]].merge(x[["cpv_code", "XYZ"]],
                                            on="cpv_code", how="left")


def _finish(ax, xlabel="", ylabel="", title="", grid_axis="y"):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    if grid_axis:
        ax.grid(axis=grid_axis, zorder=0)
        ax.set_axisbelow(True)


# --- figure 1: expenditure distribution -------------------------------------
def fig_expenditure_distribution(cfg, out: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5))
    for ax, (muni, pre, label) in zip(axes, MUNIS):
        cf = json.load(open(cfg.resolve(cfg.dataset_dir) / f"{label.replace(' ', '')}.json",
                            encoding="utf-8"))
        cost = cf["columns"]["Cost"]
        tx = load(cfg, muni, f"{pre}_transactions_with_cpv.xlsx")
        v = pd.to_numeric(tx[cost], errors="coerce")
        v = v[v > 0]
        bins = np.logspace(np.log10(max(v.min(), 0.01)), np.log10(v.max()), 36)
        ax.hist(v, bins=bins, color=BLUE, edgecolor="white", linewidth=0.4)
        ax.set_xscale("log")
        med = float(v.median())
        ax.axvline(med, color=ORANGE, linewidth=1.4, linestyle="--")
        ax.annotate(f"median EUR {med:,.0f}", xy=(med, ax.get_ylim()[1] * 0.92),
                    xytext=(6, 0), textcoords="offset points", color=ORANGE, fontsize=7)
        _finish(ax, "Line expenditure (EUR, log scale)", "Purchase lines", label)
    name = "fig_expenditure_distribution.png"
    fig.savefig(out / name)
    plt.close(fig)
    return name


# --- figure 2: shares by track ----------------------------------------------
def fig_shares_by_track(cfg, out: Path) -> str:
    rows = []
    for muni, pre, label in MUNIS:
        c, k = tracks(cfg, muni, pre)
        rows.append({
            "muni": label,
            "spend_cons": c["total_value"].sum(), "spend_cap": k["total_value"].sum(),
            "co2_cons": c["total_co2_kg"].sum(), "co2_cap": k["total_co2_kg"].sum(),
        })
    d = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.3))
    for ax, (a, b, title) in zip(axes, [("spend_cons", "spend_cap", "Expenditure"),
                                        ("co2_cons", "co2_cap", "Estimated emissions")]):
        tot = d[a] + d[b]
        left = 100 * d[a] / tot
        right = 100 * d[b] / tot
        y = np.arange(len(d))
        ax.barh(y, left, color=BLUE, height=0.55, label="Consumables",
                edgecolor="white", linewidth=1.2)
        ax.barh(y, right, left=left, color=ORANGE, height=0.55, hatch="//",
                label="Investment goods", edgecolor="white", linewidth=1.2)
        for yi, (l, r) in enumerate(zip(left, right)):
            ax.text(l / 2, yi, f"{l:.0f}%", ha="center", va="center",
                    color="white", fontsize=7)
            ax.text(l + r / 2, yi, f"{r:.0f}%", ha="center", va="center",
                    color="white", fontsize=7)
        ax.set_yticks(y, d["muni"] if ax is axes[0] else [""] * len(d))  # one set of labels only
        ax.set_xlim(0, 100)
        _finish(ax, "Share of total (%)", "", title, grid_axis="x")
    axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(1.1, -0.28), ncol=2)
    name = "fig_shares_by_track.png"
    fig.savefig(out / name)
    plt.close(fig)
    return name


# --- figure 3: ABC Pareto ----------------------------------------------------
def fig_abc_pareto(cfg, out: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
    for ax, (muni, pre, label) in zip(axes, MUNIS):
        c, k = tracks(cfg, muni, pre)
        both = pd.concat([c, k], ignore_index=True)
        s = both.sort_values("total_co2_kg", ascending=False)["total_co2_kg"]
        cum = 100 * s.cumsum() / s.sum()
        x = 100 * np.arange(1, len(s) + 1) / len(s)
        ax.plot(x, cum, color=BLUE, linewidth=2)
        # ABC classes are cut on the cumulative emission share (pipeline/abc.py),
        # so the class boundaries are horizontal lines at 50 % and 80.9 %.
        for frac in (100 * _A_BOUNDARY, 100 * _B_BOUNDARY):
            ax.axhline(frac, color=MUTED, linewidth=0.8, linestyle=":")
        for mid, txt in ((25, "class A"), (65.5, "class B"), (90.5, "class C")):
            ax.annotate(txt, xy=(98, mid), ha="right", va="center",
                        color=MUTED, fontsize=7)
        n80 = int(np.searchsorted(cum.values, 80) + 1)
        ax.annotate(f"80 % of emissions\nfrom {n80} of {len(s)} categories",
                    xy=(100 * n80 / len(s), 80), xytext=(14, -26),
                    textcoords="offset points", fontsize=7, color=ORANGE,
                    arrowprops=dict(arrowstyle="-", color=ORANGE, linewidth=0.8))
        ax.set_ylim(0, 102)
        _finish(ax, "Categories, ranked by emissions (%)",
                "Cumulative emissions (%)" if ax is axes[0] else "", label)
    name = "fig_abc_pareto.png"
    fig.savefig(out / name)
    plt.close(fig)
    return name


# --- figure 4: top categories ------------------------------------------------
def fig_top_categories(cfg, out: Path, top: int = 10) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))
    fig.subplots_adjust(wspace=0.75, bottom=0.26)
    for ax, (muni, pre, label) in zip(axes, MUNIS):
        c, k = tracks(cfg, muni, pre)
        both = pd.concat([c, k], ignore_index=True).sort_values(
            "total_co2_kg", ascending=False).head(top).iloc[::-1]
        y = np.arange(len(both))
        colours = [BLUE if t == "Consumables" else ORANGE for t in both["track"]]
        hatches = ["" if t == "Consumables" else "//" for t in both["track"]]
        bars = ax.barh(y, both["total_co2_kg"] / 1000, color=colours, height=0.62,
                       edgecolor="white", linewidth=0.8)
        for bar, h in zip(bars, hatches):
            bar.set_hatch(h)
        labels = [en(s) for s in both["cpv_label"]]
        ax.set_yticks(y, labels, fontsize=7)
        for yi, v in zip(y, both["total_co2_kg"] / 1000):
            ax.text(v, yi, f" {v:,.1f}", va="center", fontsize=7, color=INK)
        ax.set_xlim(0, float((both["total_co2_kg"] / 1000).max()) * 1.18)
        _finish(ax, "Estimated emissions (t CO$_2$e)", "", label, grid_axis="x")
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=BLUE),
               plt.Rectangle((0, 0), 1, 1, facecolor=ORANGE, hatch="//")]
    fig.legend(handles, ["Consumables", "Investment goods"], frameon=False,
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    name = "fig_top_categories.png"
    fig.savefig(out / name)
    plt.close(fig)
    return name


# --- figure 5: ABC x XYZ heatmap --------------------------------------------
def fig_abc_xyz(cfg, out: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6))
    for ax, (muni, pre, label) in zip(axes, MUNIS):
        # Emission classes (ABC_CO2) joined with procurement regularity (XYZ).
        # ABC_XYZ.xlsx holds the *spend*-based ABC and must not be used here.
        d = emission_abc_xyz(cfg, muni, pre)
        abc_col = "ABC_CO2"
        grid = (d.pivot_table(index=abc_col, columns="XYZ", values="cpv_code",
                              aggfunc="count", fill_value=0)
                .reindex(index=list("ABC"), columns=list("XYZ"), fill_value=0))
        im = ax.imshow(grid.values, cmap=SEQ, aspect="auto")
        ax.set_xticks(range(3), grid.columns)
        ax.set_yticks(range(3), grid.index)
        vmax = grid.values.max() or 1
        for i in range(3):
            for j in range(3):
                v = int(grid.values[i, j])
                ax.text(j, i, str(v), ha="center", va="center", fontsize=8,
                        color="white" if v > 0.55 * vmax else INK)
        ax.set_title(label, loc="left")
        ax.set_xlabel("Procurement regularity")
        if ax is axes[0]:
            ax.set_ylabel("Emissions class")
        ax.grid(False)
        fig.colorbar(im, ax=ax, shrink=0.85, label="Categories")
    name = "fig_abc_xyz_heatmap.png"
    fig.savefig(out / name)
    plt.close(fig)
    return name


# --- figure 5b: spend class x emission class ---------------------------------
def fig_spend_emission(cfg, out: Path) -> str:
    """Expenditure ABC class against emission ABC class, consumables track.

    Cells off the diagonal are the interesting ones: spend class C with
    emission class A or B marks cheap purchases with a large footprint.
    """
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6))
    for ax, (muni, pre, label) in zip(axes, MUNIS):
        spend = load(cfg, muni, f"{pre}_ABC_spend.xlsx")[["cpv_code", "ABC"]]
        co2 = load(cfg, muni, f"{pre}_ABC_CO2.xlsx")[["cpv_code", "ABC_CO2"]]
        d = co2.merge(spend, on="cpv_code", how="left")
        grid = (d.pivot_table(index="ABC_CO2", columns="ABC", values="cpv_code",
                              aggfunc="count", fill_value=0)
                .reindex(index=list("ABC"), columns=list("ABC"), fill_value=0))
        im = ax.imshow(grid.values, cmap=SEQ, aspect="auto")
        ax.set_xticks(range(3), grid.columns)
        ax.set_yticks(range(3), grid.index)
        vmax = grid.values.max() or 1
        for i in range(3):
            for j in range(3):
                v = int(grid.values[i, j])
                ax.text(j, i, str(v), ha="center", va="center", fontsize=8,
                        color="white" if v > 0.55 * vmax else INK)
        ax.set_title(label, loc="left")
        ax.set_xlabel("Expenditure class")
        if ax is axes[0]:
            ax.set_ylabel("Emissions class")
        ax.grid(False)
        fig.colorbar(im, ax=ax, shrink=0.85, label="Categories")
        # categories with low spend but high emissions, for the manuscript text
        hot = d[(d["ABC"] == "C") & d["ABC_CO2"].isin(["A", "B"])]["cpv_code"].tolist()
        print(f"  {label}: spend C / emissions A-B: {hot}")
    name = "fig_spend_emission_heatmap.png"
    fig.savefig(out / name)
    plt.close(fig)
    return name


# --- figure 6: expenditure against emissions --------------------------------
def fig_intensity(cfg, out: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9))
    for ax, (muni, pre, label) in zip(axes, MUNIS):
        c, k = tracks(cfg, muni, pre)
        both = pd.concat([c, k], ignore_index=True)
        both = both[(both["total_value"] > 0) & (both["total_co2_kg"] > 0)]
        for track, colour, marker in (("Consumables", BLUE, "o"),
                                      ("Investment goods", ORANGE, "^")):
            s = both[both["track"] == track]
            ax.scatter(s["total_value"], s["total_co2_kg"], s=14, color=colour,
                       marker=marker, linewidths=0.4, edgecolors="white",
                       label=track, alpha=0.85)
        ax.set_xscale("log")
        ax.set_yscale("log")
        # labels of the three largest emitters: left of the point, stacked so they do not overlap
        ax.autoscale_view()
        fig.canvas.draw()
        pt = fig.dpi / 72
        last = None
        for _, r in both.nlargest(3, "total_co2_kg").iterrows():
            xd, yd = ax.transData.transform((r["total_value"], r["total_co2_kg"]))
            ty = yd if last is None else min(yd, last - 9 * pt)
            last = ty
            ax.annotate(en(r["cpv_label"], 20), xy=(r["total_value"], r["total_co2_kg"]),
                        xytext=(-12, (ty - yd) / pt), textcoords="offset points", ha="right", va="center",
                        fontsize=6.5, color=INK,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
                        arrowprops=dict(arrowstyle="-", lw=0.5, color=MUTED, shrinkA=0, shrinkB=2))
        _finish(ax, "Expenditure (EUR, log scale)",
                "Emissions (kg CO$_2$e, log scale)" if ax is axes[0] else "", label,
                grid_axis="both")
    axes[0].legend(frameon=False, fontsize=7, loc="lower right")
    fig.subplots_adjust(wspace=0.3)
    name = "fig_intensity_scatter.png"
    fig.savefig(out / name)
    plt.close(fig)
    return name


# --- table numbers -----------------------------------------------------------
def table_numbers(cfg) -> None:
    print()
    print("=" * 70)
    print("TABLE NUMBERS")
    print("=" * 70)
    for muni, pre, label in MUNIS:
        cf = json.load(open(cfg.resolve(cfg.dataset_dir) / f"{label.replace(' ', '')}.json",
                            encoding="utf-8"))
        cost = cf["columns"]["Cost"]
        tx = load(cfg, muni, f"{pre}_transactions_with_cpv.xlsx")
        tx["v"] = pd.to_numeric(tx[cost], errors="coerce")
        c, k = tracks(cfg, muni, pre)
        print(f"\n{label}")
        print(f"  ledger lines           {tx['split_parent'].nunique():>10,}")
        print(f"  rows after splitting   {len(tx):>10,}")
        print(f"  total expenditure EUR  {tx['v'].sum():>10,.0f}")
        print(f"  consumables  categories {len(c):>4}  EUR {c['total_value'].sum():>10,.0f}"
              f"  {c['total_co2_kg'].sum():>10,.0f} kg  coverage {c['co2_coverage_eur_pct'].iloc[0]} %")
        print(f"  investment   categories {len(k):>4}  EUR {k['total_value'].sum():>10,.0f}"
              f"  {k['total_co2_kg'].sum():>10,.0f} kg  coverage {k['co2_coverage_eur_pct'].iloc[0]} %")
        for track, df in (("consumables", c), ("investment goods", k)):
            print(f"  -- top 8 {track} by emissions")
            for _, r in df.nlargest(8, "total_co2_kg").iterrows():
                print(f"     {r['cpv_code']:<13} {str(r['cpv_label'])[:38]:<38} "
                      f"{r['total_value']:>10,.0f} {r['total_co2_kg']:>10,.0f}")
        abc = emission_abc_xyz(cfg, muni, pre)
        g = abc.groupby("ABC_CO2").agg(categories=("cpv_code", "count"))
        print(f"  -- emissions class distribution (consumables): {g['categories'].to_dict()}")
        spend = load(cfg, muni, f"{pre}_ABC_spend.xlsx")
        if not spend.empty:
            g = spend.groupby("ABC").agg(categories=("cpv_code", "count"))
            print(f"  -- spend class distribution (consumables):     {g['categories'].to_dict()}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the manuscript figures")
    ap.add_argument("--out", default=None, help="output directory")
    args = ap.parse_args()
    cfg = CONFIG
    out = Path(args.out) if args.out else out_dir(cfg) / "paper_figures"
    out.mkdir(parents=True, exist_ok=True)

    made = [
        fig_expenditure_distribution(cfg, out),
        fig_shares_by_track(cfg, out),
        fig_abc_pareto(cfg, out),
        fig_top_categories(cfg, out),
        fig_abc_xyz(cfg, out),
        fig_spend_emission(cfg, out),
        fig_intensity(cfg, out),
    ]
    for n in made:
        print(f"  wrote {out / n}")
    table_numbers(cfg)
    return 0


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    raise SystemExit(main())
