"""Plot the target-specific paired contrast and discovery-seed uncertainty."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np


STYLES = {
    "one_step": ("Next-landmark action table", "#005C8B", "o", -.22),
    "planned": ("Multi-step planner", "#BA591C", "s", 0.),
    "distilled": ("Original actor trained to imitate", "#466431", "^", .22),
}


def plot(rows, output):
    selected = {(r["policy"], int(r["target"])): r for r in rows
                if r["histories"] == "seed_disjoint" and r["target"] != "all"}
    if set(selected) != {(p,g) for p in (*STYLES, "blind") for g in range(16)}:
        raise ValueError("Expected all four policies and sixteen targets on the seed-disjoint panel")
    if any(float(selected["blind",g][k]) != 0 for g in range(16) for k in ("first_lower","first_upper")):
        raise ValueError("Blind control differs from the plotted zero reference")
    font = Path(font_manager.findfont("DejaVu Sans", fallback_to_default=False))
    if font.suffix.lower() not in (".ttf",".otf"):
        raise ValueError("Scalable font required")
    plt.rcParams.update({"font.family":font_manager.FontProperties(fname=font).get_name(),
                         "font.size":14, "svg.fonttype":"none"})
    fig, ax = plt.subplots(figsize=(8, 8.8))
    fig.subplots_adjust(left=.16, right=.96, bottom=.21, top=.90)
    ax.axvline(0, color="#55585A", lw=1.25, linestyle=(0,(3,2)), zorder=1)
    for g in range(0,16,2):
        ax.axhspan(g-.49, g+.49, color="#f1f3f4", zorder=0)
    handles = []
    intervals = []
    for p, (label, color, marker, dy) in STYLES.items():
        for g in range(16):
            r = selected[p,g]
            x, upper = (100*float(r[k]) for k in ("first_lower","first_upper"))
            y = g+dy
            if r["seed95_lower"] and r["seed95_upper"]:
                lo, hi = (100*float(r[k]) for k in ("seed95_lower","seed95_upper"))
                ax.plot((lo,hi), (y,y), color=color, alpha=.78, linewidth=1.55, zorder=2)
                intervals += [lo,hi]
            if upper-x > 1e-8:
                ax.plot((x,upper),(y,y),color=color,linestyle="-",marker="|",ms=6.5,lw=3.2,zorder=3)
            else:
                ax.plot(x,y,color=color,marker=marker,ms=6.3,zorder=3)
            intervals += [x,upper]
        handles.append(Line2D([],[],ls="-",color=color,marker=marker, label=label))
    lim = max(5, 5*np.ceil(max(map(abs,intervals))/5))
    ax.set(xlim=(-lim-1,lim+1), ylim=(15.6,-.6), yticks=range(16),
           yticklabels=[str(g) for g in range(16)], xlabel="Requested-before-rival advantage (percentage points)",
           ylabel="Requested DG landmark")
    ax.spines[["top","right"]].set_visible(False)
    ax.set_title("Does the request change which landmark comes first?",fontsize=17,pad=14)
    handles.append(Line2D([],[],color="#55585A",ls="--",label="Goal-blind reference"))
    fig.legend(handles=handles,ncol=2,loc="lower center",bbox_to_anchor=(.52,.014),
               frameon=False,fontsize=12.5,columnspacing=1.0)
    fig.savefig(output/"independent_steering.svg",bbox_inches="tight")
    fig.savefig(output/"independent_steering.png",dpi=235,bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with args.csv.open() as stream:
        plot(list(csv.DictReader(stream)), args.output)
