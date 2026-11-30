"""Readable two-policy FIRST plot from a receipt-verified native figure mapping."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from hpc_runs.first_hit_control.aggregate_evaluation import file_hash
from hpc_runs.first_hit_control.plot_evaluation import _runtime, _save


def render(cohort_dir, output):
    mapping_path = cohort_dir/'figures/mapping.json'
    receipt = json.loads((cohort_dir/'retrieval.json').read_text())
    if receipt['outputs']['figures/mapping.json']['sha256'] != file_hash(mapping_path):
        raise ValueError('Native plot mapping does not match the retrieved package')
    candidate = {'original':'Finite horizon','stationary':'Discounted'}[receipt['cohort']]
    mapping = json.loads(mapping_path.read_text())
    plt,font = _runtime()
    fig, ax = plt.subplots(figsize=(10,12))
    fig.subplots_adjust(left=.155,right=.96,bottom=.19,top=.835)
    maximum = max(abs(v)*100 for row in mapping['per_goal'] for v in row['FIRST'])
    tick = max(1,math.ceil(maximum/2))
    ax.set_xlim(-2.2*tick,2.2*tick)
    ax.set_xticks(np.arange(-2,3)*tick)
    ax.axvline(0,color='#888888',lw=1.4)
    ax.grid(axis='x',color='#e0e0e0',lw=1)
    for policy,label,color,marker,offset in [('source','Original PPO','#0072B2','o',-.14),
                                             ('first_hit',candidate,'#D55E00','s',.14)]:
        rows=sorted((r for r in mapping['per_goal'] if r['policy']==policy),key=lambda r:r['goal'])
        if [r['goal'] for r in rows] != list(range(16)) or any(r['FIRST_declared']!=630 for r in rows):
            raise ValueError('This figure expects all 16 goals and 630 matched comparisons per goal')
        y=np.arange(16)+offset
        lows,highs=np.asarray([r['FIRST'] for r in rows]).T*100
        ax.hlines(y,lows,highs,color=color,linewidth=3)
        ax.scatter(lows,y,marker=marker,color=color,s=95,label=label,zorder=3)
        open_end=highs>lows
        ax.scatter(highs[open_end],y[open_end],marker=marker,facecolor='white',edgecolor=color,s=95,zorder=3)
    ax.set(ylim=(15.55,-.55),yticks=np.arange(16),ylabel='Requested DG landmark',xlabel='FIRST (percentage points)')
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(axis='y',length=0)
    fig.text(.05,.965,'Command-dependent ordering',weight='bold',va='top')
    ax.legend(loc='lower left',bbox_to_anchor=(-.02,1.01),ncol=2,frameon=False,handlelength=.7,columnspacing=1.15)
    fig.text(.05,.055,'630 matched comparisons per goal',va='bottom')
    output.mkdir(parents=True,exist_ok=False)
    files=_save(fig,output,'per_goal_first',plt)
    record=dict(source_mapping_sha256=file_hash(mapping_path),script_sha256=file_hash(__file__),font_sha256=file_hash(font),
                source_receipt_sha256=file_hash(cohort_dir/'retrieval.json'),cohort=receipt['cohort'],
                change='Plot certified FIRST identification bounds in percentage points on a closer horizontal scale. '
                       'Symmetric zero-centered axis. Original/native figures stay immutable.',
                outputs={p.name:file_hash(p) for p in files})
    (output/'mapping.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cohort',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    render(args.cohort,args.output)
