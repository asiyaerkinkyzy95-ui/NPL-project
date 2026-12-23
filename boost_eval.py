"""Evaluate an additional OLID experiment with unchanged, disjoint validation roles.
Only complete training runs are used. This is a follow-up, not a blind test.
"""
from pathlib import Path
import json, zipfile
import numpy as np
import pandas as pd
from scipy.special import logit, expit
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, precision_recall_fscore_support

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
REF=0.832

def align(df,ref):
    assert df.id.is_unique and ref.id.is_unique
    assert set(df.id)==set(ref.id)
    d=df.set_index('id').loc[ref.id].reset_index()
    assert d.label.tolist()==ref.label.tolist()
    return d

def threshold(y,p):
    grid=np.arange(.25,.751,.025)
    return float(max(grid,key=lambda t:(f1_score(y,p>=t,average='macro',zero_division=0),-abs(t-.5))))

def fit_simplex(P,y):
    def loss(w):
        p=np.clip(P@w,1e-6,1-1e-6)
        # balanced log-loss, with mild regularization toward equal family weighting
        weights=np.where(y==1,.5/y.mean(),.5/(1-y.mean()))
        return -np.mean(weights*(y*np.log(p)+(1-y)*np.log(1-p))) + .02*np.sum((w-1/P.shape[1])**2)
    x=np.ones(P.shape[1])/P.shape[1]
    res=minimize(loss,x,method='SLSQP',bounds=[(0,1)]*len(x),
                 constraints=[{'type':'eq','fun':lambda w:w.sum()-1}])
    return res.x if res.success else x

def run():
    V=pd.read_csv(OUT/'validation_roles.csv')
    T=pd.read_csv(OUT/'official_test_ids.csv')
    assert len(V)==1978 and len(T)==860
    y=(V.label=='OFF').astype(int).to_numpy()
    yt=(T.label=='OFF').astype(int).to_numpy()
    g=V.role.eq('gate_fit').to_numpy()
    s=V.role.eq('model_selection').to_numpy()
    ck=V.role.eq('checkpoint').to_numpy()
    assert (int(g.sum()),int(s.sum()),int(ck.sum()))==(988,594,396)
    assert np.all(g.astype(int)+s.astype(int)+ck.astype(int)==1)
    candidates={}
    families={}
    runs=[]
    for cfg in sorted((OUT/'neural_scores').glob('*_config.json')):
        tag=cfg.name.replace('_config.json','')
        vp=cfg.with_name(tag+'_val.csv');tp=cfg.with_name(tag+'_test.csv')
        hp=cfg.with_name(tag+'_training.csv')
        if not (vp.exists() and tp.exists() and hp.exists()):continue
        c=json.loads(cfg.read_text())
        a=align(pd.read_csv(vp),V);b=align(pd.read_csv(tp),T)
        cols=[i for i in a if i.endswith(' score')]
        assert len(cols)==1 and cols[0] in b
        p,q=a[cols[0]].to_numpy(),b[cols[0]].to_numpy()
        assert np.isfinite(p).all() and np.isfinite(q).all() and p.min()>=0 and p.max()<=1 and q.min()>=0 and q.max()<=1
        name=cols[0][:-6]
        candidates[name]=(p,q)
        families.setdefault(c['name'],[]).append((p,q))
        runs.append(dict(tag=tag,name=name,checkpoint=c['checkpoint'],seed=c['seed'],best_epoch=c['best_checkpoint_epoch']))
    assert len(runs)>=3,'Missing the recorded three training runs'
    familyviews={}
    for name,pairs in sorted(families.items()):
        p=np.mean([x[0] for x in pairs],axis=0);q=np.mean([x[1] for x in pairs],axis=0)
        familyviews[name]=(p,q)
        if len(pairs)>1:candidates[name+' seed mean']=(p,q)
    P=np.column_stack([x[0] for x in familyviews.values()])
    Q=np.column_stack([x[1] for x in familyviews.values()])
    candidates['Equal family probability ensemble']=(P.mean(1),Q.mean(1))
    LP=logit(P.clip(1e-5,1-1e-5));LQ=logit(Q.clip(1e-5,1-1e-5))
    candidates['Equal family logit ensemble']=(expit(LP.mean(1)),expit(LQ.mean(1)))
    w=fit_simplex(P[g],y[g])
    candidates['Regularized family mixture']=(P@w,Q@w)
    lr=LogisticRegression(C=.1,class_weight='balanced',max_iter=500,random_state=42)
    lr.fit(LP[g],y[g])
    candidates['Regularized logit stacking']=(lr.predict_proba(LP)[:,1],lr.predict_proba(LQ)[:,1])
    rows=[];ths={}
    for name,(p,q) in candidates.items():
        ths[name]=threshold(y[s],p[s])
        rows.append(dict(model=name,selection_macro_f1=f1_score(y[s],p[s]>=ths[name],average='macro'),threshold=ths[name]))
    # The selection is recorded before test metrics are computed.
    chosen=max(rows,key=lambda r:r['selection_macro_f1'])['model']
    selection=dict(chosen=chosen,roles={'gate_fit':int(g.sum()),'model_selection':int(s.sum()),'checkpoint':int(ck.sum())},
        family_weights=dict(zip(familyviews,w.tolist())),stacking_coefficients=dict(zip(familyviews,lr.coef_[0].tolist())),
        stacking_intercept=float(lr.intercept_[0]),thresholds=ths,completed_runs=runs,
        limitation='Official test had already been inspected in earlier experiments. This is a follow-up, not a fresh blind evaluation. Historical 83.20% is not a verified contemporary SOTA.')
    (OUT/'boost_selection.json').write_text(json.dumps(selection,indent=2))
    preds=T.copy();valpred=V.copy()
    for row in rows:
        name=row['model'];p,q=candidates[name];yp=q>=ths[name]
        row.update(test_macro_f1=f1_score(yt,yp,average='macro'),test_accuracy=accuracy_score(yt,yp),
            off_f1=f1_score(yt,yp,zero_division=0),historical_gap_pp=(f1_score(yt,yp,average='macro')-REF)*100)
        preds[name+' score']=q;preds[name+' prediction']=np.where(yp,'OFF','NOT');valpred[name+' score']=p
    m=pd.DataFrame(rows).sort_values('selection_macro_f1',ascending=False)
    m.to_csv(OUT/'boost_metrics.csv',index=False)
    preds.to_csv(OUT/'boost_test_predictions.csv',index=False)
    valpred.to_csv(OUT/'boost_validation_predictions.csv',index=False)
    # Paired bootstrap against the previous validation-selected system.
    old='Jigsaw RoBERTa adapted (seed 42)'
    if old in candidates:
        newp=candidates[chosen][1]>=ths[chosen];oldp=candidates[old][1]>=ths[old]
        rng=np.random.default_rng(42)
        ix0=np.flatnonzero(yt==0);ix1=np.flatnonzero(yt==1);boot=[]
        for _ in range(1000):
            idx=np.r_[rng.choice(ix0,len(ix0),replace=True),rng.choice(ix1,len(ix1),replace=True)]
            boot.append((f1_score(yt[idx],newp[idx],average='macro')-f1_score(yt[idx],oldp[idx],average='macro'))*100)
        (OUT/'boost_bootstrap.json').write_text(json.dumps(dict(chosen=chosen,reference=old,
             delta_pp=float((f1_score(yt,newp,average='macro')-f1_score(yt,oldp,average='macro'))*100),
             paired_ci95_pp=np.percentile(boot,[2.5,97.5]).tolist()),indent=2))
    print('Validation-selected:',chosen)
    print(m.to_string(index=False))
    print('Historical ensemble reference (not global SOTA): 83.20% macro-F1')
    return m

def export():
    dest=ROOT/'SafeChat_Boost_Results.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for name in ['boost_eval.py','neural.py','train.py','adaptive.py','boost_run_log.json']:
            p=ROOT/name
            if p.exists():z.write(p,p.name)
        for p in sorted(OUT.glob('*')):
            if p.is_file() and (p.name.startswith('boost_') or p.name in ['validation_roles.csv','official_test_ids.csv','fit_ids.csv','validation_ids.csv','source_hashes.json']):
                z.write(p,p.relative_to(ROOT))
        for p in sorted((OUT/'neural_scores').glob('*')):
            if p.is_file():z.write(p,p.relative_to(ROOT))
    return dest

if __name__=='__main__':
    run()
    print(export())
