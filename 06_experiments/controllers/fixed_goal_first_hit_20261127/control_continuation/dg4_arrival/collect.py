"""Export the certified compact command rows and Slurm receipts after the native study."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile

HERE=Path.cwd()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def export():
    blocks={}
    starts={}
    scientifically_signed=sha(HERE/"release.sha256")
    ablations_signed=sha(HERE/"tie.sha256")
    for b in range(120):
        p=HERE/f"group_{b//64}"/f"block_{b%64:02}"
        seal=p/"fresh_start/receipt.json"
        start=read(seal)
        if start["files"]!={"start.pt":sha(seal.with_name("start.pt"))}:
            raise ValueError("Invalid discovery artifact")
        rows=read(p/"complete.json")+read(p/"tie.json")
        for r in rows:
            dest=p/"results"/f"{r['policy']}_{r['command']}"
            rec=read(dest/"receipt.json")
            manifest=ablations_signed if r["policy"] in ("strict","ties") else scientifically_signed
            binding=[manifest,sha(p/"policy.npz"),b,r["source"],sha(seal),r["policy"],r["command"]]
            if rec["binding"]!=binding or rec["files"]["compact.json"]!=sha(dest/"compact.json") or r!=read(dest/"compact.json"):
                raise ValueError("Unbound or mismatched compact outcomes")
        if start["binding"]!=[scientifically_signed,sha(p/"policy.npz"),b,rows[0]["source"]]:
            raise ValueError("Wrong discovery binding")
        blocks[b]=rows
        starts[b]=dict(scans=start["scans"],receipt_sha256=sha(seal))
    revisits={}
    old=HERE.parent/"independent_planner_64_20261130_r1"
    for b in range(64):
        if b%16==4:continue
        work=HERE/"same_starts"/f"block_{b:02}"
        revisit=read(work/"revisit.json")
        if len(revisit)!=5:raise ValueError("Incomplete diagnostic replays")
        for r in revisit:
            dest=work/"results"/r["policy"]
            rec=read(dest/"receipt.json")
            prior=old/f"block_{b:02}"/"starts/receipt.json"
            expected=[sha(HERE/"revisit.sha256"),sha(work/"policy.npz"),
                      "8554fd46fdf3354d57b6d00ff10482d874ad19e6e52f6dd8297a9a943e39f32c",
                      sha(prior),b,r["policy"],4]
            if rec["binding"]!=expected or rec["files"]["compact.json"]!=sha(dest/"compact.json") or r!=read(dest/"compact.json"):
                raise ValueError("Mismatched original-start replay")
        revisits[b]=revisit
    jobs=sorted([read(p)["job"] for k in ("jobs","tie_jobs","revisit_jobs") for p in (HERE/k).glob("*.json")]
                +[read(HERE/"path_job.json")["job"]])
    accounting=subprocess.check_output(["sacct","-X","--noheader","-P","-j",",".join(jobs),"-o","JobIDRaw,State,ExitCode,Elapsed,NodeList"],text=True).splitlines()
    if len(accounting)!=len(jobs) or any(row.split("|")[1:3]!=["COMPLETED","0:0"] for row in accounting):
        raise ValueError("Jobs not all complete")
    encoded=json.dumps(blocks,separators=(",",":")).encode()
    files={"outcomes.json.gz":gzip.compress(encoded,mtime=0),"paths_new.json.gz":(HERE/"paths_new.json.gz").read_bytes(),
           "paths_old.json.gz":(HERE/"paths_old.json.gz").read_bytes()}
    files["revisit.json.gz"]=gzip.compress(json.dumps(revisits,separators=(",",":")).encode(),mtime=0)
    receipt=dict(directory=str(HERE),starts=starts,accounting=accounting,
                 original_review=sha(HERE/"review.jsonl"),tie_review=sha(HERE/"tie_review.jsonl"),
                 model_release=scientifically_signed,ablation_release=ablations_signed,
                 field_release=sha(HERE/"path_analysis.sha256"),
                 output_hashes={k:hashlib.sha256(v).hexdigest() for k,v in files.items()})
    files["completion.json"]=(json.dumps(receipt,indent=2)+"\n").encode()
    with tarfile.open(fileobj=sys.stdout.buffer,mode="w|") as archive:
        for name,value in files.items():
            entry=tarfile.TarInfo(name)
            entry.size=len(value)
            archive.addfile(entry,io.BytesIO(value))


if __name__=="__main__":
    export()
