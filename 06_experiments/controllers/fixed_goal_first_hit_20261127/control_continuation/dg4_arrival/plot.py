"""Empirical cumulative DG4 arrivals from the two native start panels, including all misses."""
import argparse
import gzip
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

HERE=Path(__file__).resolve().parent
LABELS=dict(planned="Original planner",blind="Goal-blind",single="One changed action",strict="Strict gains only",
            ties="Tied entries only",direct="DG4 one-step choices",distilled="DG4 decoder")
COLORS=dict(planned="#116977",blind="#495358")
STYLES=dict(planned="-",blind="--")


def plot(option):
    font=font_manager.findfont("DejaVu Sans",fallback_to_default=False)
    if Path(font).suffix.lower() not in (".otf",".ttf"):
        raise ValueError("A scalable plot font is required")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":14,"axes.spines.top":False,
                         "axes.spines.right":False,"svg.fonttype":"none"})
    fig,axes=plt.subplots(1,2,figsize=(10.2,4.7),sharey=True)
    threshold=np.arange(257)
    handles={}
    for ax,archive,n,policies,title in [
        (axes[0],HERE.parent/"native/independent_resets/outcomes.json.gz",60,["blind","planned",option],"Original 60 starts"),
        (axes[1],HERE/"outcomes.json.gz",120,["blind","planned",option],"Fresh 120 starts")]:
        with gzip.open(archive,"rt") as f:blocks=json.load(f)
        if n==60:
            with gzip.open(HERE/"revisit.json.gz","rt") as f:
                for block,rows in json.load(f).items():
                    blocks[block].extend(rows)
        for policy in policies:
            rows=[r for group in blocks.values() for r in group
                  if r["source"]!=4 and r["policy"]==policy and r["command"]==4]
            if len(rows)!=n or any(not r["issued"] or (r["times"][4] is None and r["censored"]) for r in rows):
                raise ValueError("Incomplete outcome cannot be graphed as a deadline miss")
            arrival=np.array([r["times"][4] if r["times"][4] is not None else np.inf for r in rows])
            y=100*np.mean(arrival[:,None]<=threshold,axis=0)
            line,=ax.step(threshold,y,where="post",linewidth=2.2,color=COLORS.get(policy,"#B44C13"),
                         ls=STYLES.get(policy,"-."),label=LABELS[policy])
            handles[policy]=line
        ax.set(xlim=(0,256),ylim=(0,100),xlabel="Decisions since the request",xticks=[0,64,128,192,256],title=title)
        ax.grid(axis="y",color="#dddddd",linewidth=.7)
    axes[0].set_ylabel("Starts reaching DG4 (%)")
    fig.legend(handles=list(handles.values()),loc="lower center",ncol=3,frameon=False)
    fig.subplots_adjust(left=.10,right=.98,bottom=.29,top=.89,wspace=.15)
    for ext in ("svg","png"):
        fig.savefig(HERE/f"arrival_by_decision.{ext}",dpi=300)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("option",choices=[k for k in LABELS if k not in ("planned","blind")])
    plot(p.parse_args().option)
