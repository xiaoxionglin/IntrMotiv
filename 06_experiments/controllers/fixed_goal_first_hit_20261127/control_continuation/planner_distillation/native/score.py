"""Score the student's 32 bound trajectories against the previously executed controls."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
TABLE = HERE.parent / "action_model_native_20261130_r1"
V2 = HERE.parent / "action_model_score_20261130_v2"


def run():
    for release in (HERE,TABLE,V2):
        subprocess.run(["sha256sum","-c","--quiet","files.sha256"],cwd=release,check=True)
    sys.path[:0]=[str(V2),str(TABLE)]
    from metrics_v2 import GOALS, POLICIES, classify_routes, cohort_report, competing_first_records, packets

    histories=[(0,0),(8,0)]
    index,seeds,blind=packets(TABLE,"fresh",histories)
    with TemporaryDirectory(dir=HERE) as directory:
        # v2 authenticates the weight archive at this conventional path by raw digest only.
        # The .pt and its scientific manifest retain their exact names in the permanent release.
        view=Path(directory)
        (view / "policy.npz").symlink_to(HERE / "decoder_and_final_layer.pt")
        (view / "starts").symlink_to(TABLE / "starts")
        (view / "packets").symlink_to(HERE / "packets")
        rows,student_seeds,_=packets(view,"fresh",histories,policies=("distilled",))
    if seeds!=student_seeds:
        raise ValueError("Student histories differ from the sealed pilot controls")
    index.update(rows)
    policies=("distilled", *POLICIES)
    reach,order=classify_routes(index,histories,GOALS,policies)
    records={p:competing_first_records(index,p,[0,8],GOALS,1,256) for p in policies}
    results=cohort_report(histories,index,blind,records,reach,order,policies=policies,seeds=seeds)
    complete=all(v["issued"]==v["requests"] for v in results["policies"].values())
    qualified=complete and all(results["blind"].values()) and results["policies"]["blind"]["first_bounds"]==[0.,0.]
    report=dict(qualified=qualified,output=results,weights_sha256=hashlib.sha256((HERE/"decoder_and_final_layer.pt").read_bytes()).hexdigest(),
                controls=str(TABLE),new_commands=32,student_positive_matched_mean=qualified and results["policies"]["distilled"]["first_bounds"][0]>0)
    out=HERE/"student_pilot.json"
    text=json.dumps(report,indent=2,allow_nan=False)+"\n"
    if out.exists() and out.read_text()!=text:
        raise ValueError("Existing analysis differs")
    temp=out.with_suffix(".tmp")
    temp.write_text(text)
    temp.replace(out)


if __name__=="__main__":
    run()
