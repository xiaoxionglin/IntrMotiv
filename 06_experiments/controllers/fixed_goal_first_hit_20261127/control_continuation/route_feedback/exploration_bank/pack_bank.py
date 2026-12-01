"""Pack authenticated reward-free tapes into the existing frozen C05 feature space."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

ROWS = ("features","state","action","next_winner","terminal")
ORIGINAL = "38a253d046e3fe6c10c38a4c4b3a6ae2bab43093ebed93eaf4b66bf2a00c9230"
TAPE_RELEASE = "4084810346e52c6ec3ba8a7ec844383412e11aa2809ad53d0f5659a8ad052c82"
TAPE_LIST = "d82ad3a6290c8f082efc75f22f3bbdb9d7f169eedef3246e42c260315c3bf2d6"


def tape_rows(old, packet):
    actions, state, winner = (packet[k] for k in ("actions","state","winner"))
    n = len(actions)
    logits = packet["post"]
    sensors = packet["sensor"]
    if (n < 1 or packet["unknown_terminal"] or logits.shape!=(n+1,16) or
            sensors.shape!=(n+1,int(old["stop"]-old["start"])) or
            not np.isfinite(logits).all() or not np.isfinite(sensors).all() or
            not np.all((actions>=0)&(actions<5)) or not np.all((state>=0)&(state<289))):
        raise ValueError("Invalid observed native tape")
    detected = np.where(logits.max(axis=1)>0,logits.argmax(axis=1),16)
    if not np.array_equal(detected,winner) or not np.array_equal(state//17,winner):
        raise ValueError("Stored winner and post-threshold DG/trace code disagree")
    features = (sensors[:-1,old["active"]].astype(float)-old["center"])/old["scale"]
    # terminal marks the final observed transition, including its observed winner.
    values = (features,state[:-1],actions,winner[1:],np.arange(n)==n-1)
    return {k:x.astype(old[k].dtype,copy=False) for k,x in zip(ROWS,values)}


def append_tapes(old, tapes, retained):
    if not 0 < retained <= len(old["action"]):
        raise ValueError("Invalid number of retained original rows")
    result = dict(old)
    for k in ROWS:
        prefix = old[k][:retained]
        if k=="terminal":
            prefix=prefix.copy()
            prefix[-1]=True
        result[k]=np.concatenate([prefix,*(p[k] for p in tapes)])
    return result


def describe(rows):
    entered = rows["next_winner"] != rows["state"] // 17
    return dict(entry_counts=np.bincount(rows["next_winner"][entered],minlength=17).tolist(),
                rows=len(rows["action"]),boundaries=int(rows["terminal"].sum()),
                next_winner_counts=np.bincount(rows["next_winner"],minlength=17).tolist())


def pack(original, calibration, out):
    from fit import digest, load_tapes

    if digest(original)!=ORIGINAL or digest(calibration/"release.sha256")!=TAPE_RELEASE:
        raise ValueError("Unexpected original library or calibration release")
    packets, hashes = load_tapes(calibration)
    if (hashlib.sha256("\n".join(hashes).encode()).hexdigest()!=TAPE_LIST or
            len(packets)!=64 or any(len(p["actions"])!=256 for p in packets)):
        raise ValueError("Exploration tapes differ from the 64 published calibration packets")
    with np.load(original) as data:
        old=dict(data)
    if int(old["start"])!=1136 or int(old["stop"])!=1149 or len(old["state"])!=66700:
        raise ValueError("Unknown observation layout")
    extra=[tape_rows(old,p) for p in packets]
    n=sum(len(p["action"]) for p in extra)
    samples=dict(original=describe(old),tapes=describe({k:np.concatenate([p[k] for p in extra]) for k in ROWS}))
    report=dict(original_sha256=ORIGINAL,calibration_release_sha256=TAPE_RELEASE,tape_sha256=hashes,
                samples=samples,outputs={})
    out.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        stage=Path(tmp)
        for name,keep in (("replacement",len(old["action"])-n),("augmented",len(old["action"]))):
            bank=append_tapes(old,extra,keep)
            f=stage/f"{name}.npz"
            np.savez_compressed(f,**bank)
            report["outputs"][name]=dict(sha256=digest(f),retained_original_rows=keep,**describe(bank))
        (stage/"bank.json").write_text(json.dumps(report,indent=2)+"\n")
        # A partial output set can be completed using the same immutable inputs.
        for f in stage.iterdir():
            if (out/f.name).exists() and digest(f)!=digest(out/f.name):
                raise ValueError(f"Different bank already exists at {out/f.name}")
        for name in ("replacement.npz","augmented.npz","bank.json"):
            (stage/name).replace(out/name)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("original",type=Path)
    parser.add_argument("calibration",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    report=pack(args.original,args.calibration.resolve(),args.out)
    print(json.dumps({k:v["next_winner_counts"][4] for k,v in {**report["samples"],**report["outputs"]}.items()}))
