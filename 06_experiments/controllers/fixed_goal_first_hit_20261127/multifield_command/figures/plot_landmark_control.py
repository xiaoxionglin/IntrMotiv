"""Render both native readouts and their shared control against the same starts."""
import argparse
import csv
from collections import defaultdict
from itertools import chain
import json
import math
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

from hpc_runs.first_hit_control.aggregate_evaluation import file_hash, validate_completed_aggregate
from hpc_runs.first_hit_control.plot_evaluation import _runtime, _save


def unpack(path):
    report = json.loads(path.read_text())
    if report["schema"] == "intrmotiv/partial-established-shard-description/v1":
        sources = report["included_sources"]
        outcomes = {p: report["policies"][p]["outcomes"] for p in report["policies"]}
        first = {}
        table = path.parent / "per_goal.csv"
        if file_hash(table) != report["output_sha256"]["per_goal.csv"]:
            raise ValueError("Per-goal table differs from the native report")
        for row in csv.DictReader(table.open()):
            first[row["policy"], int(row["goal"])] = (
                float(row["FIRST_lower"]), float(row["FIRST_upper"]), int(row["FIRST_pairs"]))
    else:
        validate_completed_aggregate(report)
        sources = sorted(chain.from_iterable(report["source_partition"]))
        outcomes = report["outcomes"]
        first = {(p, int(g)): (r["mean_lower_bound"], r["mean_upper_bound"], r["declared_comparisons"])
                 for p, series in report["competing_target_FIRST"].items() for g, r in series["per_goal"].items()}
    result = {}
    for p, series in outcomes.items():
        result[p] = []
        for g in range(16):
            r = series["per_goal"][str(g)]
            result[p].append(dict(goal=g, arrival=[r["success_lower_bound_declared"], r["success_upper_bound_declared"]],
                            first=list(first[p,g][:2]), pairs=first[p,g][2], n=r["declared_nontrivial_own_rows"],
                            censored=r["censored_nontrivial_own_rows"], missing=r["missing_nontrivial_own_rows"]))
    return sources, result, report["identities"]["source_checkpoint_sha256"]


def render(original, stationary, output):
    sources, base, checkpoint = unpack(original)
    src_other, new, cp_other = unpack(stationary)
    if checkpoint != cp_other or src_other != sources or new["source"] != base["source"]:
        raise ValueError("Expected identical donor, starts and shared control data")
    if list(sources) != list(range(len(sources))):
        raise ValueError("This layout describes consecutive source partitions starting at zero")
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    data = {"PPO": base["source"], "Deadline": base["first_hit"], "Stationary": new["first_hit"]}
    plt,font = _runtime()
    if font.suffix.lower() not in (".ttf",".otf"):
        raise ValueError("Expected a scalable font")
    fig, axes = plt.subplots(2, 1, figsize=(10, 13.8))
    fig.subplots_adjust(left=.165, right=.965, bottom=.14, top=.83, hspace=.58)
    fig.text(.025,.963, f"DMLab · starting landmarks 0–{sources[-1]}", weight="bold", va="top")
    styles = [("#444444","o"),("#0072B2","s"),("#CC5500","^")]
    handles = [Line2D([],[],linestyle="none",marker=m,markersize=11,color=c,label=k)
               for k,(c,m) in zip(data,styles)]
    fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.015,.925),frameon=False,ncol=3,
               borderaxespad=0,handletextpad=.2,columnspacing=.55,handlelength=.7)
    for i,(ax,metric,title) in enumerate(zip(axes,("arrival","first"),
            ("a   Requested landmark reached","b   Command effect on arrival order"))):
        ax.set_title(title, loc="left", pad=16)
        for j,(name,rows) in enumerate(data.items()):
            low,high=100*np.array([r[metric] for r in rows],float).T
            xs=np.arange(16)+(.24*(j-1))
            color,mark=styles[j]
            ax.vlines(xs,low,high,color=color,lw=3)
            ax.scatter(xs,low,marker=mark,s=92,color=color,zorder=4)
            ind=high>low
            if ind.any():
                ax.scatter(xs[ind],high[ind],marker=mark,s=92,facecolor="white",edgecolor=color,zorder=4)
        ax.set_xlim(-.65,15.65)
        ax.set_xticks(range(16))
        ax.tick_params(axis="x",length=0,labelbottom=True,labelrotation=60)
        ax.grid(axis="y", color="#e0e0e0", linewidth=1)
        for sp in ["top","right"]:ax.spines[sp].set_visible(False)
    axes[0].set(ylim=(-4,104),yticks=[0,25,50,75,100],ylabel="Arrival (%)")
    extent=max(abs(v*100) for rows in data.values() for r in rows for v in r["first"])
    tick=max(1,math.ceil(extent/2))
    axes[1].set(ylim=(-2.2*tick,2.2*tick),yticks=[-2*tick,-tick,0,tick,2*tick],
                ylabel="FIRST (pp)",xlabel="Requested DG landmark")
    axes[1].axhline(0,color="#444444",lw=1.5)
    paths=_save(fig,output,"landmark_control",plt)
    counts=defaultdict(list)
    for r in data["PPO"]:counts[(r["n"],r["pairs"])].append(str(r["goal"]))
    cap = [f"Starting landmarks 0–{sources[-1]}, three matched histories each, one donor and a 256-decision deadline.",
           "PPO = frozen original readout; Deadline = fitted finite-horizon readout; Stationary = fitted original action head.",
           "Panel a shows first requested-winner arrival per declared noninitial start. Panel b shows the matched change in the probability of reaching the requested landmark before a competitor when the command switches from that competitor to the requested landmark, in percentage points. Both targets are absent initially. Each eligible ordered comparison receives equal weight. Positive values favor the requested order.",
           "Filled markers show lower identification bounds. Open upper markers appear only when missing or censored events leave an interval. The figure describes this donor and start panel.",
           *[f"Landmarks {', '.join(gs)}: {n} noninitial trials and {p} ordered comparisons per landmark and policy." for (n,p),gs in counts.items()]]
    (output/"caption.md").write_text("\n\n".join(cap)+"\n")
    info=dict(schema="intrmotiv/native-arrival-first-figure/v1",checkpoint=checkpoint,sources=sources,
              input_sha256={str(p):file_hash(p) for p in (original,stationary)}, per_policy=data,
              typography=dict(font=str(font),font_sha256=file_hash(font),minimum_points=30,display_width=1000),
              script_sha256=file_hash(__file__), outputs={p.name:file_hash(p) for p in [*paths,output/"caption.md"]})
    (output/"mapping.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("original","stationary","output"):parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    render(args.original,args.stationary,args.output)
