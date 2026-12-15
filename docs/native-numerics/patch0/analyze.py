from pathlib import Path
import json
import numpy as np
from scipy.stats import spearmanr, kendalltau

def analyze(path):
    out=[]; pairs=[]
    for i in range(2):
        with np.load(path / f'emittance-objective-replay-{i}.npz') as data:
            a,b=data['joint'].ravel(),data['independent'].ravel()
            assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
            pairs.append((a,b))
            out.append(dict(n=len(a),spearman=float(spearmanr(a,b).statistic),kendall=float(kendalltau(a,b).statistic),top5=len(set(np.argsort(a)[:5])&set(np.argsort(b)[:5])),joint_winner=int(a.argmin()),independent_winner=int(b.argmin())))
    a,b=pairs[0]; c,d=pairs[1]; j=c<=a; k=d<=b
    return dict(rankings=out,paired_comparison=dict(joint=int(j.sum()),independent=int(k.sum()),disagree=int((j!=k).sum()),n=len(j)))

if __name__=='__main__':
    import sys
    print(json.dumps(analyze(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'evidence'),indent=2))
