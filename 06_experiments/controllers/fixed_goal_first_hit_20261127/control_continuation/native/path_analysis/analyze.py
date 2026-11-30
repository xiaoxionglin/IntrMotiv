"""Summarize authenticated completed native paths without running an actor or simulator."""
import argparse
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from hpc_runs.first_hit_control.trace_analysis import file_hash, load_field, summarize_trace
from hpc_runs.intrmotiv_study.spatial_contract import spatial_rate_maps

HERE=Path(__file__).resolve().parent
GOALS=range(16)
PILOT={(0,0),(8,0)}
TABLE="action_model_native_20261130_r1"
STUDENT="action_model_distilled_native_20261130_r1"
FULL="action_model_distilled_full_20261130_r1"
POLICIES={"table":("blind","one_step","planned"),"student":("distilled",)}
WEIGHTS={"table":"9e25f7c150185670c192aea629daee8b0226944dd69d236af926e86604581db0",
         "student":"8554fd46fdf3354d57b6d00ff10482d874ad19e6e52f6dd8297a9a943e39f32c"}
CONFIG="a18da40ae1fbbd428e8c61c8cefcb79827fd66fa3d1f8646ba7201369df563fd"
CHECKPOINT="f35464c7e058df3ac51b676d5560470aa3cddd3c57f02ed1c0012a5fbcfaed38"


def read(path):
    return json.loads(path.read_text())


def reader():
    file=HERE/"packet_reader.py"
    if not file.exists():
        file=HERE.parents[1]/"physical_audit/score.py"
    spec=importlib.util.spec_from_file_location("canonical_physical_packet_reader",file)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def known_start(row,start):
    if start is None:
        if row["issued"] or not row["missing"]:
            raise ValueError("Issued a command from an undiscovered start")
        return None
    if (not row["issued"] or not row["exact_start_verified"] or row["missing"] or row["prefix_seed"]!=start["seed"]
            or row["prefix_actions"]!=start["prefix"] or row["repeat"]!=start["repeat"] or row["source"]!=start["source"]):
        raise ValueError("Wrong seed or recurrent/action history for command")
    initial=row["trajectory"][0]
    sig=start["signature"]
    if any(not np.array_equal(np.ravel(sig[key]),initial[tag]) for key,tag
           in (("__position","position"),("__rotation","rotation"))):
        raise ValueError("Start pose differs from sealed signature")
    return initial["dg"]


def describe(row,field):
    """Canonical transition/movement summaries plus exact XY displacement and map occupancy."""
    item,pose,_,winner,edges=summarize_trace(row,16,field)
    _,bins,inside=spatial_rate_maps(pose,np.zeros((len(pose),1)),field["bounds"],19)
    labels=np.where(winner.any(axis=1),winner.argmax(axis=1),16)
    visits=np.bincount(labels,minlength=17)
    xy=pose[:,:2]
    item.update(timeout=bool(row["timeout"]),observed_xy_excursion=float(np.linalg.norm(xy-xy[0],axis=1).max()),
                observed_net_xy=float(np.linalg.norm(xy[-1]-xy[0])),translated=bool(np.any(xy!=xy[0])),
                rotated=bool(np.any((pose[:,2]-pose[0,2]+180)%360-180!=0)),
                visited_bins=int((bins>0).sum()),outside_samples=int((~inside).sum()),
                single_action=len(set(row["executed_actions"]))==1)
    if item["timeout"] and (row["hit"] or row["physical_done"] or row["elapsed"]!=row["horizon"]):
        raise ValueError("Timeout does not have a complete observed deadline")
    return item,edges,bins,visits


class Accumulator:
    def __init__(self):
        self.edges=np.zeros((17,17),dtype=int)
        self.occupancy=np.zeros((19,19),dtype=int)
        self.winner_samples=np.zeros(17,dtype=int)
        self.matrices={n:np.zeros((16,16),dtype=int) for n in
                       ("declared","issued","own_hits","any_witness","another_command_witness","no_witness","unissued")}
        self.rows=[]
        self.histories=0
        self.initial=0

    def history(self,source,paths):
        if set(paths)!=set(GOALS):
            raise ValueError("Missing declared command in history")
        self.histories+=1
        self.initial+=int(paths[source] is not None)
        # Exact initial commands are retained in counts, excluded from behavioral exposure and witnesses.
        eligible=[g for g in GOALS if g!=source]
        for g in eligible:
            self.matrices["declared"][source,g]+=1
            desc=paths[g]
            if desc is None:
                self.matrices["unissued"][source,g]+=1
                continue
            item,edges,occupancy,visits=desc
            self.matrices["issued"][source,g]+=1
            self.matrices["own_hits"][source,g]+=int(item["hit"])
            other=any(paths[c] is not None and paths[c][3][g]>0 for c in eligible if c!=g)
            self.matrices["another_command_witness"][source,g]+=int(other)
            self.matrices["any_witness"][source,g]+=int(item["hit"] or other)
            self.matrices["no_witness"][source,g]+=int(not item["hit"] and not other)
            self.edges+=edges
            self.occupancy+=occupancy
            self.winner_samples+=visits
            self.rows.append(item)

    def summarize(self):
        edges,counts=self.edges,self.winner_samples
        known=edges[:16,:16]
        unique=known.copy()
        np.fill_diagonal(unique,0)
        observed_pairs=int(edges.sum())
        field_unknown=sum(r["half_peak_footprint_unknown_samples"] for r in self.rows)
        in_bounds=int(self.occupancy.sum())
        def quantile(values):
            return np.quantile(values,[.25,.5,.75]).tolist() if values else None
        def motion(rows):
            return dict(paths=len(rows),any_xy=sum(r["translated"] for r in rows),
                        yaw_without_xy=sum(not r["translated"] and r["rotated"] for r in rows),
                        unchanged_xy_and_yaw=sum(not r["translated"] and not r["rotated"] for r in rows),
                        single_action=sum(r["single_action"] for r in rows),
                        one_visited_bin_no_outside=sum(r["visited_bins"]==1 and not r["outside_samples"] for r in rows),
                        path_length_quartiles=quantile([r["observed_contiguous_path_length"] for r in rows]),
                        max_xy_excursion_quartiles=quantile([r["observed_xy_excursion"] for r in rows]),
                        net_xy_displacement_quartiles=quantile([r["observed_net_xy"] for r in rows]),
                        visited_bins_quartiles=quantile([r["visited_bins"] for r in rows]),
                        distinct_winners_quartiles=quantile([r["observed_distinct_winners"] for r in rows]))
        field_hits=[r for r in self.rows if r["hit"]]
        report=dict(histories=self.histories,issued_initial=self.initial,noninitial_declared=int(self.matrices["declared"].sum()),
                    noninitial_issued=len(self.rows),hits=len(field_hits),timeouts=sum(r["timeout"] for r in self.rows),
                    censored=sum(r["censored"] for r in self.rows),observed_samples=int(counts.sum()),
                    observed_adjacent_pairs=observed_pairs,active_identities=int((counts[:16]>0).sum()),
                    silent_samples=int(counts[16]),non_silent_ordered_distinct_edges=int((unique>0).sum()),
                    non_silent_distinct_edge_traversals=int(unique.sum()),non_silent_self_traversals=int(known.trace()),
                    winner_to_silent=int(edges[:16,16].sum()),silent_to_winner=int(edges[16,:16].sum()),
                    silent_to_silent=int(edges[16,16]),stationary_step_pairs=sum(r["observed_stationary_step_pairs"] for r in self.rows),
                    large_relocations=sum(r["relocation_step_pairs"] for r in self.rows),
                    bins_visited=int((self.occupancy>0).sum()),in_bounds_samples=in_bounds,
                    outside_samples=int(counts.sum()-in_bounds),field_unknown_samples=field_unknown,
                    hit_endpoint_in_command_field=sum(r["half_peak_footprint_last_observed"] is True for r in field_hits),
                    hit_endpoint_outside_command_field=sum(r["half_peak_footprint_last_observed"] is False for r in field_hits),
                    hit_endpoint_field_unknown=sum(r["half_peak_footprint_last_observed"] is None for r in field_hits),
                    no_witness=int(self.matrices["no_witness"].sum()),any_witness=int(self.matrices["any_witness"].sum()),
                    another_command_witness=int(self.matrices["another_command_witness"].sum()),
                    motion_by_outcome={k:motion([r for r in self.rows if r[k]]) for k in ("hit","timeout","censored")})
        if (sum(report[k] for k in ("hits","timeouts","censored"))!=len(self.rows)
                or sum(report[k] for k in ("non_silent_distinct_edge_traversals","non_silent_self_traversals","winner_to_silent",
                                           "silent_to_winner","silent_to_silent"))!=observed_pairs):
            raise ValueError("Incomplete path or transition denominator")
        arrays=dict(observed_winner_pairs=self.edges,occupancy_yx=self.occupancy,winner_samples=self.winner_samples,**self.matrices)
        return report,arrays


def analyze(base,audit_path,field_path,phase,cohort,family,output):
    m=reader()
    table=base/TABLE
    start_sha=file_hash(table/"starts/receipt.json")
    start_file=table/"starts/starts.pt"
    m.verify_packet(table/"starts",[file_hash(table/"files.sha256")],"starts.pt")
    if (file_hash(table/"policy.npz")!=WEIGHTS["table"] or read(table/"report.json")["checkpoint_sha256"]!=CHECKPOINT
            or file_hash(table/"files.sha256")!="178e63c4daa5928cf019b56ab6c9832d6487b8d1c056259ec5aafee2e6b8b576"):
        raise ValueError("Donor table or checkpoint disagrees")
    field=load_field(audit_path,field_path,16)
    audit=read(audit_path)
    if (not audit["all_recorded_checks_passed"] or audit["artifacts"]["checkpoint"]["sha256"]!=CHECKPOINT
            or audit["artifacts"]["source_config"]["sha256"]!=CONFIG):
        raise ValueError("Field donor is not the original C05 checkpoint/configuration")
    all_starts=torch.load(start_file,weights_only=True,map_location="cpu")
    if phase=="pilot" and cohort!="fresh":
        raise ValueError("The pilot exists only on fresh starts")
    starts=all_starts[cohort]
    histories=sorted(PILOT) if phase=="pilot" else [(s,r) for s in GOALS for r in range(3)]
    screen={all_starts["fresh"][s][r]["seed"] for s,r in PILOT}
    modes=["all","pilot_seed_disjoint"] if phase=="full" and cohort=="fresh" else ["all"]
    policies=POLICIES[family]
    pools={(p,k):Accumulator() for p in policies for k in modes}
    hashlist=hashlib.sha256()
    for s,r in histories:
        start=starts[s][r] if r<len(starts[s]) else None
        initial=None
        for p in policies:
            root=table if family=="table" else base/(STUDENT if cohort=="fresh" and (s,r) in PILOT else FULL)
            paths={}
            for goal in GOALS:
                row,sha=m.read_command(root,[start_sha,WEIGHTS[family]],(cohort,s,r,p,goal))
                hashlist.update(sha.encode())
                dg=known_start(row,start)
                if dg is not None:
                    if initial is None:
                        initial=dg
                    if initial!=dg:
                        raise ValueError("Initial processed DG changes between commands or policies")
                paths[goal]=describe(row,field) if row["issued"] else None
            pools[p,"all"].history(s,paths)
            if "pilot_seed_disjoint" in modes and start is not None and start["seed"] not in screen:
                pools[p,"pilot_seed_disjoint"].history(s,paths)
    summary,arrays={},{}
    for (p,m),acc in pools.items():
        item,values=acc.summarize()
        summary.setdefault(m,{})[p]=item
        arrays.update({f"{m}__{p}__{n}":v for n,v in values.items()})
    result=dict(schema="intrmotiv/native-observed-paths/v1",phase=phase,cohort=cohort,family=family,
                field_sha256=file_hash(field_path),field_audit_sha256=file_hash(audit_path),bounds=vars(field["bounds"]),
                starts_sha256=start_sha,policy_sha256=WEIGHTS[family],packet_receipt_aggregate=hashlist.hexdigest(),
                retained_pilot_seeds=sorted(screen),trajectory_analysis_sha256=file_hash(Path(inspect.getfile(summarize_trace))),
                summary=summary)
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as temp:
        folder=Path(temp)/"report"
        folder.mkdir()
        np.savez_compressed(folder/"counts.npz",**arrays)
        result["counts_sha256"]=file_hash(folder/"counts.npz")
        (folder/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        folder.rename(output)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("base","audit","atlas","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--cohort",choices=("original","fresh"),required=True)
    p.add_argument("--phase",choices=("full","pilot"),required=True)
    p.add_argument("--family",choices=POLICIES,required=True)
    a=p.parse_args()
    analyze(a.base,a.audit,a.atlas,a.phase,a.cohort,a.family,a.output)
