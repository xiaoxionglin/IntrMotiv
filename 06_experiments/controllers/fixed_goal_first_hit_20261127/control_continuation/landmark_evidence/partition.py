"""Winner-preserving sensory cells with empirical action-conditioned first-arrival values."""
import numpy as np
from scipy.spatial.distance import cdist

def scaling(x):
    scale=x.std(axis=0)
    active=scale>1e-8
    return x.mean(axis=0),np.where(active,scale*np.sqrt(max(1,active.sum())),np.inf)


def assign(features,winners,centers,labels):
    codes=np.empty(len(features),int)
    for w in np.unique(winners):
        indices=np.flatnonzero(winners==w)
        group=np.flatnonzero(labels==w)
        if not len(group):raise ValueError(f"No training cell for winner {w}")
        codes[indices]=group[cdist(features[indices],centers[group],"sqeuclidean").argmin(axis=1)]
    return codes


def fit_cells(features,winners,goals,seed=143):
    rng=np.random.default_rng(seed)
    centers=[]
    labels=[]
    for w in range(goals+1):
        examples=features[winners==w]
        if len(examples)==0:
            centers.append(np.zeros(features.shape[1]))
            labels.append(w)
            continue
        count=min(8,max(1,len(examples)//25))
        pool=[examples[rng.integers(len(examples))]]
        distance=np.full(len(examples),np.inf)
        for _ in range(1,count):
            distance=np.minimum(distance,np.square(examples-pool[-1]).sum(1))
            if distance.sum()==0:break
            pool.append(examples[rng.choice(len(examples),p=distance/distance.sum())])
        centroids=np.stack(pool)
        for _ in range(30):
            group=cdist(examples,centroids,"sqeuclidean").argmin(axis=1)
            updated=np.stack([examples[group==i].mean(0) if np.any(group==i) else c
                              for i,c in enumerate(centroids)])
            if np.allclose(updated,centroids,rtol=0,atol=1e-7):break
            centroids=updated
        centers.extend(centroids)
        labels.extend([w]*len(centroids))
    return np.array(centers),np.array(labels)


def fit_values(state,action,successor,weight,labels,goals,actions):
    n=len(labels)
    counts=np.zeros((n,actions,n))
    np.add.at(counts,(state,action,successor),weight)
    global_counts=counts.sum(axis=0)
    winner_counts=np.zeros((goals+1,actions,n))
    np.add.at(winner_counts,labels,counts)
    # Back off to other approaches with the same winner for one effective observation.
    baseline=winner_counts[labels]
    baseline=np.where(baseline.sum(2,keepdims=True)>0,baseline,global_counts[None])
    if baseline.sum(2).min()==0:raise ValueError("Missing action")
    smooth=counts+baseline/baseline.sum(2,keepdims=True)
    kernel=smooth/smooth.sum(2,keepdims=True)
    hit=labels[:,None]==np.arange(goals)
    v=np.zeros((n,goals))
    for _ in range(3000):
        q=(kernel.reshape(-1,n) @ (hit+.99*(~hit)*v)).reshape(n,actions,goals)
        updated=q.max(axis=1)
        if np.max(np.abs(updated-v))<1e-10:break
        v=updated
    else:raise ValueError("No convergence")
    return q
