"""Use current accounting to bind the fit and disjoint frozen command evaluations."""
import argparse,json,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
TRAIN=HERE.parent/"landmark_evidence_20261201_r1"
def run(live):
    ids=[json.loads(p.read_bytes())["job"] for p in (TRAIN/"jobs").glob("*.json")]
    if len(ids)!=32:raise ValueError("Incomplete collection registration")
    s=subprocess.check_output(["sacct","-X","-n","-P","-j",",".join(ids),"-o","JobIDRaw,State"],text=True)
    state=dict(line.split("|")[:2] for line in s.splitlines())
    if set(state)!=set(ids) or set(state.values())-{"PENDING","COMPLETED","COMPLETING","RUNNING"}:raise ValueError(state)
    pending=[i for i in ids if state[i]!="COMPLETED"]
    pilot=("dense",32,[4])
    jobs=[("fit",),pilot]
    for b in [*range(32,48),48,53,58,63]:
        for kind in (("dense",) if b<48 else ("dense","clipped")):
            gs=[g for g in range(16) if (kind,b,[g])!=pilot]
            size=8 if b<48 else 4
            jobs.extend((kind,b,gs[i:i+size]) for i in range(0,len(gs),size))
    assert len({(k,b,g) for k,b,gs in jobs[1:] for g in gs})==sum(len(gs) for k,b,gs in jobs[1:])==384
    receipts=[]
    for j,item in enumerate(jobs):
        deps=pending if j==0 else receipts[:1] if j==1 else receipts[1:2]
        cmd=["sbatch","--parsable","--partition=cpu","--constraint=milan","--exclude=n3507","--ntasks=1",
             "--cpus-per-task=2","--mem=12G","--time=01:00:00",f"--chdir={HERE}",f"--output={HERE}/slurm/%j.out",
             f"--error={HERE}/slurm/%j.err",f"--job-name=dg_read_{j}"]
        if deps:cmd+=["--dependency=afterok:"+":".join(deps),"--kill-on-invalid-dep=yes"]
        cmd += [str(HERE/"readout.sh")]+(["fit"] if j==0 else [item[0],str(item[1]),*map(str,item[2])])
        if live:
            p=HERE/"jobs"/f"{j}.json"
            if not p.exists():
                job=subprocess.check_output(cmd,text=True).strip().split(";")[0]
                if not job.isdigit():raise ValueError("Invalid job")
                p.write_text(json.dumps(dict(job=job,command=cmd)))
            rec=json.loads(p.read_bytes())
            # Expired fit dependencies may be omitted on a later idempotent invocation.
            if [x for x in rec["command"] if not x.startswith("--dependency") and not x.startswith("--kill-on")]!=[x for x in cmd if not x.startswith("--dependency") and not x.startswith("--kill-on")]:
                raise ValueError("Changed registration")
            receipts.append(rec["job"])
            print(rec["job"])
        else:
            print(json.dumps(cmd))
            receipts.append("REVIEW"+str(j))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--submit",action="store_true")
    run(p.parse_args().submit)
