"""Fit once to certified goal-blind tapes; expose the same sensory transform when acting."""
import hashlib
import json
from pathlib import Path
import numpy as np
from partition import assign,fit_cells,fit_values,scaling

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def observation(z,sensor,state,model):
    return np.concatenate(((z-model["visual_mean"])/model["visual_scale"],
                           (sensor-model["sensor_mean"])/model["sensor_scale"],
                           np.eye(17)[state%17]),axis=-1)

def load_tapes(root):
    base=root.parent
    signature=digest(root/"release.sha256")
    packets=[]
    hashes=[]
    for b in range(32,48):
        start=digest(base/"independent_planner_64_20261130_r1"/f"block_{b:02}"/"starts/receipt.json")
        for t in range(4):
            path=root/"tapes"/f"{b}_{t}"
            seal=json.loads((path/"receipt.json").read_text())
            sha=digest(path/"tape.npz")
            if seal!=dict(binding=[signature,start,b,t],files={"tape.npz":sha}):
                raise ValueError("Calibration hash or start binding differs")
            with np.load(path/"tape.npz") as archive:d=dict(archive)
            if len(d["actions"])+1!=len(d["key"]):raise ValueError("Incomplete origin/successor arrays")
            d.update(block=b,tape=t)
            packets.append(d)
            hashes.append(sha)
    return packets,hashes

def run(root,out):
    packets,hashes=load_tapes(root)
    def before(k):return np.concatenate([p[k][:-1] for p in packets])
    def after(k):return np.concatenate([p[k][1:] for p in packets])
    weights=[]
    for p in packets:
        a=p["actions"]
        probability=np.full(len(a),.2)
        if p["tape"]%2:probability[1:]=.05+.75*(a[1:]==a[:-1])
        weights.extend(.2/probability)
    actions=np.concatenate([p["actions"] for p in packets])
    records={}
    for name,key in (("dense","logits"),("clipped","post")):
        visual=before(key)
        sensor=before("sensor")
        mean,scale=scaling(visual)
        sm,ss=scaling(sensor)
        model=dict(visual_mean=mean,visual_scale=scale,sensor_mean=sm,sensor_scale=ss)
        features=observation(visual,sensor,before("state"),model)
        future=observation(after(key),after("sensor"),after("state"),model)
        current=before("winner")
        centers,labels=fit_cells(features,current,16)
        state=assign(features,current,centers,labels)
        following=assign(future,after("winner"),centers,labels)
        q=fit_values(state,actions,following,np.array(weights),labels,16,5)
        path=out/f"{name}.npz"
        np.savez_compressed(path,centers=centers,labels=labels,policy=q.argmax(axis=1),**model)
        records[name]=dict(cells=len(centers),hash=digest(path))
    cover={}
    for b in range(32,48):
        bank=[p for p in packets if p["block"]==b]
        reachable=set(np.concatenate([p["winner"] for p in bank]).tolist())-{16}
        cover[b]=dict(missing=sorted(set(range(16))-reachable),decisions=sum(len(p["actions"]) for p in bank))
    record=dict(tapes=hashes,models=records,coverage=cover,unknown_terminal_steps=sum(int(p["unknown_terminal"]) for p in packets),
                observed_transitions=len(actions),input_sha256=digest(root/"release.sha256"))
    (out/"models.json").write_text(json.dumps(record,indent=2)+"\n")
    print(record["models"],sum(len(r["missing"]) for r in cover.values()))

if __name__=="__main__":
    import sys
    run(Path(sys.argv[1]),Path(sys.argv[2]))
