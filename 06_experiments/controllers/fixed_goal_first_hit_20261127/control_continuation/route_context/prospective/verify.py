"""Audit every preregistered seed/depth/command and score matched fresh-start panels."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np


SEEDS = range(72500, 72516)
GOALS = range(16)
HORIZON = 256
ATLAS_SHA = "a7848b1e8ed0cd526bd87c90d41f348af4008c7f1a8074a51801756df2dc3eb7"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scheduler(root, tasks):
    files = {root/"start_jobs"/f"{seed}.json":[str(root/"start.sh"),str(seed)] for seed in SEEDS}
    files.update({root/"jobs"/f"{name}.json":[str(root/script),*map(str,args)]
                  for name,script,args,_ in tasks if name != "physical"})
    ids = []
    for path, tail in files.items():
        row = read(path)
        if (row["command"][-len(tail):] != tail or not str(row["job"]).isdigit()
                or f"--chdir={root}" not in row["command"]):
            raise ValueError(f"Incorrect job registration at {path}")
        ids.append(str(row["job"]))
    if len(set(ids)) != len(ids):
        raise ValueError("Repeated acquisition or rollout job ID")
    for attempt in range(13):
        status = subprocess.check_output(["sacct","-X","-n","-P","-j",",".join(ids),
                                         "-o","JobIDRaw,State,ExitCode,Elapsed"],text=True).splitlines()
        if ({s.split("|")[0] for s in status} == set(ids) and
                all(s.split("|")[1:3] == ["COMPLETED","0:0"] for s in status)):
            return dict(jobs={str(p.relative_to(root)):digest(p) for p in files}, sacct=status)
        if attempt < 12:
            time.sleep(5)
    raise ValueError("Native acquisition/rollout scheduler receipts incomplete: " + str(status))


def verified_panel(root, mode, b, start, release, start_sha, atlas, *, goal_sources=None):
    """Verify one command sweep, optionally borrowing (root, release) for named goals."""
    from hpc_runs.first_hit_control.physical_crossings import pack_path, pair_score

    rows, fields, blind, inputs, initial = [], {}, [], {}, None
    blind_mode = mode in ("blind","contextblind")
    for g in GOALS:
        trial_root, trial_release = (goal_sources or {}).get(g, (root, release))
        folder = trial_root/mode/"results"/f"{b}_route_{g}"
        names = ["compact.json","trajectory.json"] if start["attained"] else ["compact.json"]
        files = {f:digest(folder/f) for f in names}
        receipt = read(folder/"receipt.json")
        if receipt != dict(binding=[trial_release,start_sha,b,mode,g],files=files):
            raise ValueError(f"Trial binding or outputs differ at {folder}")
        inputs[g] = digest(folder/"receipt.json")
        row = read(folder/"compact.json")
        if ((row["block"],row["policy"],row["command"],row["seed"]) != (b,mode,g,start["seed"])
                or row["source"] != start["source"] or row["issued"] != start["attained"]):
            raise ValueError(f"Wrong trial identity, source or issuance at {folder}")
        rows.append(row)
        if not row["issued"]:
            if (row["elapsed"] != 0 or row["times"] != [None]*16 or not row["censored"] or
                    row["missing_reason"] != "prefix_terminated" or (folder/"trajectory.json").exists()):
                raise ValueError(f"Invalid unavailable-start accounting at {folder}")
            continue
        path = read(folder/"trajectory.json")
        trace, actions = path["trajectory"], path["executed_actions"]
        winners = [s["winner"][0] if s["winner"] else 16 for s in trace]
        times = [winners.index(i) if i in winners else None for i in GOALS]
        if (not path["exact_start_verified"] or not path["issued"] or
                (path["command"],path["target"],path["horizon"],path["prefix_seed"],path["source"]) !=
                (g,g,HORIZON,row["seed"],row["source"]) or path["prefix_actions"] != start["planned_prefix"] or
                trace[0]["position"] != start["position"] or trace[0]["rotation"] != start["rotation"] or
                row["elapsed"] != len(actions) or path["elapsed"] != len(actions) or row["elapsed"] > HORIZON or
                row["times"] != times or path["hit_time"] != times[g] or path["censored"] != row["censored"] or
                row["censored"] != (path["physical_done"] and times[g] is None)):
            raise ValueError(f"Observed native outcomes differ at {folder}")
        if (times[g] is not None and times[g] != len(actions)) or (
                times[g] is None and not row["censored"] and len(actions) != HORIZON):
            raise ValueError(f"Invalid stopping condition at {folder}")
        field = pack_path(path,atlas)  # checks sensory winner, terminal transition, pose and DG/action alignment
        fields[g] = field
        origin = (trace[0]["position"],trace[0]["rotation"],trace[0]["dg"],trace[0]["winner"])
        if initial is None:
            initial = origin
        elif origin != initial:
            raise ValueError(f"Goals received different physical/sensory origins on block {b}")
        if blind_mode:
            blind.append((actions,[(s["position"],s["rotation"],s["winner"],s["dg"]) for s in trace]))
        row.update(mapped_entry=min(field["visits"][g].values(),default=None),
                   unknown=field["unmapped"]+field["outside"], distinct=len(set(winners)-{16}),
                   edges=sorted({(a,c) for a,c in zip(winners,winners[1:]) if a!=c}))
    if blind:
        actions, poses = max(blind, key=lambda x:(len(x[0]),len(x[1])))
        if any(a != actions[:len(a)] or p != poses[:len(p)] for a,p in blind):
            raise ValueError(f"Blind path depends on nominal command on block {b}")
    for row in rows:
        goal = row["command"]
        rivals = set(GOALS) - {goal, start["source"]}
        if goal != start["source"] and start["attained"]:
            comparisons = [pair_score(fields[goal],fields[r],goal,r) for r in rivals]
            row["field_order"] = [float(np.mean([c[k] for c in comparisons]))
                                  for k in ("lower","upper")]
            row["field_order_observed"] = float(np.mean([c["mean_observed"] for c in comparisons]))
    return rows, inputs, initial


def summarize(records, modes):
    from paired_scores import aggregate, metrics

    def aggregate_or_empty(items):
        return aggregate(items) if items else {"requests":0}

    outputs = {}
    for depth in (0,16):
        by_seed, summaries = {}, {}
        for mode in modes:
            all_items, attributable, strata = [], defaultdict(list), {}
            seed_sums = []
            initial = unresolved = missing = silent = 0
            seeds = []
            for seed in SEEDS:
                panel = [r for r in records if r["seed"]==seed and r["policy"]==mode and r["depth"]==depth]
                if len(panel)!=16 or {r["command"] for r in panel}!=set(GOALS):
                    raise ValueError("Missing or repeated assigned command")
                if len({r["issued"] for r in panel})!=1 or len({r["source"] for r in panel})!=1:
                    raise ValueError("Start availability or winner differs across nominal commands")
                if panel[0]["issued"]:
                    initial += int(panel[0]["source"] in GOALS)
                    silent += int(panel[0]["source"] == 16)
                    items = metrics(panel,HORIZON)
                    all_items.extend(items)
                    vals = np.array([[x["hit"],x["hit"] or x["uncertain"],*x["order"]]
                                     for x in items],dtype=float)
                    unresolved += sum(x["uncertain"] for x in items)
                    for x in items:
                        attributable[x["goal"]].append(x)
                    strata[seed] = aggregate_or_empty(items)
                    seeds.append(seed)
                else:
                    missing += 16
                    vals = np.tile([0.,1.,-1.,1.],(16,1))
                    strata[seed] = {"unissued":16}
                # First set conditions on grounded noninitial commands. The second retains
                # all unknown opportunities from a prefix that ended before the command.
                sums = np.r_[len(vals),vals.sum(axis=0)]
                seed_sums.append(np.stack([sums if panel[0]["issued"] else np.zeros(5),sums]))
            by_seed[mode] = np.stack(seed_sums)
            applicable = [r for r in records if r["policy"]==mode and r["depth"]==depth
                          and r["issued"] and r["source"]!=r["command"]]
            fields = np.array([r["field_order"] for r in applicable])
            arrived = sum(x["hit"] for x in all_items) + initial
            registered = 16*len(SEEDS)
            summaries[mode] = dict(registered=registered,unissued=missing,
                                   observed_arrivals_including_initial=arrived,
                                   arrival_bounds_all_registered=[arrived/registered,(arrived+unresolved+missing)/registered],
                                   issued_noninitial=len(all_items),initially_satisfied=initial,
                                   silent_starts=silent,grounded_seeds=seeds,censored_nonarrivals=unresolved,
                                   grounded_noninitial=aggregate_or_empty(all_items),
                                   by_seed=strata,by_goal={g:aggregate_or_empty(attributable[g]) for g in GOALS},
                                   field_order_bounds=fields.mean(0).tolist() if applicable else None,
                                   field_order_observed=float(np.mean([r["field_order_observed"] for r in applicable]))
                                   if applicable else None)
        outputs[depth] = dict(policies=summaries,seed_cluster=bootstrap(by_seed))
    return outputs


def bootstrap(sums, draws=10000, seed=261218):
    """Paired reset resampling. Envelopes include partial identification and sampling."""
    rng = np.random.default_rng(seed)
    n = len(next(iter(sums.values())))
    picks = rng.integers(n,size=(draws,n))
    pairs = [("ordered","blind")]
    if "context" in sums:
        pairs += [("context","contextblind"),("context","ordered"),("contextblind","blind")]
    def intervals(point, sampling):
        out = {}
        for j,k in ((0,"arrival"),(2,"order")):
            out[k] = dict(bounds=point[j:j+2].tolist() if point is not None else None,
                          percentile_95=[float(np.quantile(sampling[:,j],.025)),
                                         float(np.quantile(sampling[:,j+1],.975))] if len(sampling) else None)
        return out
    results = {}
    for i,scope in enumerate(("issued_noninitial","all_potential_noninitial")):
        def score(totals):
            total = totals.sum(0)
            samples = totals[picks].sum(1)
            valid = samples[:,0]>0
            return intervals(total[1:]/total[0] if total[0] else None,
                             samples[valid,1:]/samples[valid,:1])
        estimates = {m:score(s[:,i,:]) for m,s in sums.items()}
        for a,b in pairs:
            s,t = sums[a][:,i,:],sums[b][:,i,:]
            if not np.array_equal(s[:,0],t[:,0]):
                raise ValueError("Unpaired seed denominators")
            col = np.column_stack((s[:,0],s[:,1]-t[:,2],s[:,2]-t[:,1],s[:,3]-t[:,4],s[:,4]-t[:,3]))
            estimates[a+"_minus_"+b] = score(col)
        results[scope] = estimates
    return dict(unit="seed",n=n,draws=draws,random_seed=seed,estimates=results)


def run(root):
    import starts
    import register
    from hpc_runs.first_hit_control.physical_crossings import Atlas
    from hpc_runs.first_hit_control.trace_analysis import load_field

    root=Path(root)
    release=digest(root/"release.sha256")
    modes=register.modes(root)
    audit=root.parent/"full_analysis_recovery_release_20261130/field_reuse_audit.json"
    atlas_path=Path(read(audit)["artifacts"]["common_panel_fields"]["path"])
    if digest(atlas_path)!=ATLAS_SHA:
        raise ValueError("Wrong independent physical atlas")
    atlas=Atlas(load_field(audit,atlas_path,16))
    inputs, records, coverage = {}, [], {}
    for block in range(32):
        entry,start = starts.read_start(root,block)
        depth=0 if block<16 else 16
        actual=SEEDS[block%16]
        if ((start["seed"],start["depth"],start["block"])!=(actual,depth,block)
                or start["attained"]!=(entry is not None)):
            raise ValueError("Prospective seed/depth or grounding status differs")
        start_sha=digest(root/f"block_{block:02}/starts/receipt.json")
        inputs[block]={"start":start_sha,"trials":{}}
        origin=None
        observed=set()
        for mode in modes:
            rows,hashes,initial=verified_panel(root,mode,block,start,release,start_sha,atlas)
            if origin is not None and origin!=initial:
                raise ValueError("Controllers received different starts")
            origin=initial
            inputs[block]["trials"][mode]=hashes
            for row in rows:
                row["depth"]=depth
                observed.update(g for g,t in enumerate(row["times"]) if t is not None)
                records.append(row)
        coverage[block]=dict(seed=actual,depth=depth,attained=start["attained"],source=start["source"],
                             signature_sha256=start["signature_sha256"], position=start["position"],
                             rotation=start["rotation"],
                             witnessed=sorted(observed),unassessed=sorted(set(GOALS)-observed))
    return dict(release=release,acquisition_release=digest(root/"starts.sha256"),panel_sha256=digest(root/"panel.json"),
                atlas_sha256=ATLAS_SHA,atlas_audit_sha256=digest(audit),receipts=inputs,coverage=coverage,
                records=records,scores=summarize(records,modes),accounting=scheduler(root,register.tasks(root)))


if __name__=="__main__":
    print(json.dumps(run(Path(__file__).resolve().parent),separators=(",",":"),allow_nan=False))
