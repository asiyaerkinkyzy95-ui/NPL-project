"""Reanalysis of saved predictions; no new training or test-label model selection."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from train import OUT

def macro(y,p):
    vals=[]
    for c in (False,True):
        tp=((y==c)&(p==c)).sum(axis=-1)
        den=(y==c).sum(axis=-1)+(p==c).sum(axis=-1)
        vals.append(np.divide(2*tp,den,out=np.zeros_like(tp,dtype=float),where=den!=0))
    return (vals[0]+vals[1])/2

def paired(prefix=None,n=2000):
    prefix=prefix or ('final' if (OUT/'final_metrics.csv').exists() else 'cpu_extended')
    d=pd.read_csv(OUT/f'{prefix}_test_predictions.csv')
    sel=json.loads((OUT/f'{prefix}_selection.json').read_text())['chosen']
    y=d.label.eq('OFF').to_numpy()
    rng=np.random.default_rng(2026)
    ix=np.concatenate([rng.choice(np.flatnonzero(y==c),size=(n,(y==c).sum()),replace=True) for c in (False,True)],axis=1)
    pairs=[('SafeChat adaptive gate','Fixed learned blend'),('Fixed learned blend','Equal mean'),('Neural learned blend','Neural mean'),('Fixed learned blend',sel)]
    rows=[]
    for a,b in pairs:
        p=d[a+' pred'].eq('OFF').to_numpy();q=d[b+' pred'].eq('OFF').to_numpy()
        delta=macro(y,p)-macro(y,q)
        ds=macro(y[ix],p[ix])-macro(y[ix],q[ix])
        low,hi=np.percentile(ds,[2.5,97.5])
        rows.append(dict(first=a,second=b,delta_pp=100*delta,ci_low_pp=100*low,ci_high_pp=100*hi,paired_resamples=n))
    result=pd.DataFrame(rows);result.to_csv(OUT/f'{prefix}_paired_bootstrap.csv',index=False)
    print(result.to_string(index=False))
    return result
if __name__=='__main__':paired()
