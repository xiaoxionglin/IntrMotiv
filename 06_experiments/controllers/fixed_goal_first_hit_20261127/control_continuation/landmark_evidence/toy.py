"""A subthreshold cue distinguishes approaches while the frozen target set stays fixed."""
import json
import numpy as np
from partition import assign,fit_cells,fit_values

def run():
    # Three choices at one fork. Two exits reach distinct DGs. One action loops
    # at the junction. The hidden approach exchanges the two exit actions.
    rows=[]
    for _ in range(128):
        for c in (0,1):
            for a in range(3):
                outcome=(a^c)+1 if a<2 else 0
                rows.append((0,c,a,outcome))
                if outcome:rows.append((outcome,c,a,0))
    x=np.asarray(rows)
    results={}
    for dense in (False,True):
        def features(w,ctx):
            # Explicitly keep all nonwinning channels below the example threshold.
            f=np.where(np.eye(3)[w]>0,2.,-2.)
            f[:,2]+=np.where((w==0)&(ctx==1),1.,0.)
            return f if dense else np.maximum(0,f)
        z=features(x[:,0],x[:,1]);zz=features(x[:,3],x[:,1])
        centers,labels=fit_cells(z,x[:,0],3)
        s=assign(z,x[:,0],centers,labels)
        n=assign(zz,x[:,3],centers,labels)
        # Winner 2 is a genuine goal here; pad an unused silent category.
        q=fit_values(s,x[:,2],n,np.ones(len(x)),labels,3,3)
        hit=0
        for c in (0,1):
            cell=assign(features(np.array([0]),np.array([c])),np.array([0]),centers,labels)[0]
            for g in (1,2):
                a=int(q[cell,:,g].argmax())
                hit+=a<2 and 1+(a^c)==g
        results["prethreshold" if dense else "rectified"]=hit
    assert results=={"rectified":2,"prethreshold":4}
    return results

if __name__=="__main__":print(json.dumps(run(),indent=2))
