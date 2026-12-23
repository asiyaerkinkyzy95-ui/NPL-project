"""Input-conditioned mixture of experts, with disjoint calibration and selection."""
import json, time
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score,confusion_matrix,classification_report
from sklearn.model_selection import train_test_split
from train import ROOT,OUT,SEED,read_data,metrics,choose_threshold,style
def split_validation(val):
    y=(val.label=='OFF').astype(int).to_numpy()
    ix=np.arange(len(val))
    remaining,ck=train_test_split(ix,test_size=.2,stratify=y,random_state=SEED+11)
    gate,sel=train_test_split(remaining,test_size=.375,stratify=y[remaining],random_state=SEED+12)
    return gate,sel,ck
def fit_gate(X,P,y,l2=.025):
    # Feature-conditioned softmax gate. Penalize input-dependent parameters to limit overfitting.
    n,d=X.shape;m=P.shape[1]
    weight=np.where(y==1,.5/y.mean(),.5/(1-y.mean()))
    def loss_grad(flat):
        W=flat.reshape(d,m);G=softmax(X@W,axis=1)
        p=np.clip((G*P).sum(1),1e-6,1-1e-6)
        loss=-(weight*(y*np.log(p)+(1-y)*np.log(1-p))).mean()+.5*l2*(W[1:]**2).sum()+.0005*(W[0]**2).sum()
        dz=(weight*(p-y)/(p*(1-p)))[:,None]*G*(P-p[:,None])
        grad=X.T@dz/n;grad[1:]+=l2*W[1:];grad[0]+=.001*W[0]
        return loss,grad.ravel()
    res=minimize(loss_grad,np.zeros(d*m),jac=True,method='L-BFGS-B',options={'maxiter':300})
    if not res.success:print('Gate optimizer:',res.message,flush=True)
    return res.x.reshape(d,m)
def gate_score(X,P,W):
    g=softmax(X@W,axis=1)
    return (g*P).sum(1),g
def run(include_neural=True):
    fit,val,te=read_data();y=(val.label=='OFF').astype(int).to_numpy();yt=(te.label=='OFF').astype(int).to_numpy()
    gate,sel,ck=split_validation(val)
    pd.DataFrame({'id':val.id,'label':val.label,'role':np.select([np.isin(np.arange(len(val)),gate),np.isin(np.arange(len(val)),sel)],['gate_fit','model_selection'],default='checkpoint')}).to_csv(OUT/'validation_roles.csv',index=False)
    v=pd.read_csv(OUT/'validation_scores.csv');t=pd.read_csv(OUT/'test_predictions.csv')
    assert v.id.tolist()==val.id.tolist() and t.id.tolist()==te.id.tolist()
    names=['NB-ratio + style + LR','Word+Char + SVM']
    def add(vf,tf):
        nonlocal v,t,names
        if not vf.exists() or not tf.exists():return
        a=pd.read_csv(vf);b=pd.read_csv(tf)
        assert a.id.tolist()==val.id.tolist() and b.id.tolist()==te.id.tolist()
        new=[c for c in a.columns if c.endswith(' score')]
        assert set(new).issubset(b.columns)
        for c in new:
            v[c]=a[c];t[c]=b[c];names.append(c[:-6])
    add(OUT/'transfer_val.csv',OUT/'transfer_test.csv')
    add(OUT/'onnx_val.csv',OUT/'onnx_test.csv')
    for k in ('unitary','roberta'):add(OUT/f'onnx_{k}_val.csv',OUT/f'onnx_{k}_test.csv')
    if include_neural:
        for a in sorted((OUT/'neural_scores').glob('*_val.csv')):add(a,a.with_name(a.name.replace('_val.csv','_test.csv')))
    assert len(names)==len(set(names))
    cols=[n+' score' for n in names];P=v[cols].to_numpy();Q=t[cols].to_numpy()
    assert np.isfinite(P).all() and np.isfinite(Q).all()
    # Gate gets style and expert confidence, not labels or identities.
    sx=np.c_[style(val.tweet),np.abs(P-.5)*2]
    st=np.c_[style(te.tweet),np.abs(Q-.5)*2]
    norm=StandardScaler().fit(sx[gate]);X=np.c_[np.ones(len(P)),norm.transform(sx).clip(-5,5)];Z=np.c_[np.ones(len(Q)),norm.transform(st).clip(-5,5)]
    candidates={n:(P[:,i],Q[:,i]) for i,n in enumerate(names)}
    candidates['Equal mean']=(P.mean(1),Q.mean(1))
    b0=fit_gate(X[gate,:1],P[gate],y[gate])
    fixedv,fg=gate_score(X[:,:1],P,b0);fixedt,_=gate_score(Z[:,:1],Q,b0)
    candidates['Fixed learned blend']=(fixedv,fixedt)
    W=fit_gate(X[gate],P[gate],y[gate])
    av,gv=gate_score(X,P,W);at,gt=gate_score(Z,Q,W)
    candidates['SafeChat adaptive gate']=(av,at)
    neural_ix=[i for i,n in enumerate(names) if '(seed ' in n or 'Jigsaw ONNX' in n or 'INT8' in n]
    if len(neural_ix)>=2:
        PN,QN=P[:,neural_ix],Q[:,neural_ix]
        candidates['Neural mean']=(PN.mean(1),QN.mean(1))
        BN=fit_gate(X[gate,:1],PN[gate],y[gate])
        nv,_=gate_score(X[:,:1],PN,BN);nt,_=gate_score(Z[:,:1],QN,BN)
        candidates['Neural learned blend']=(nv,nt)
    # A softmax gate is an ablation of the fixed blend (input-dependent vs intercept-only).
    # Hyperparameters are fixed and selection uses only the disjoint holdout.
    rows=[];thresholds={}
    for n,(a,b) in candidates.items():
        th=choose_threshold(y[sel],a[sel]);thresholds[n]=th
        rows.append(metrics(n,'selection',y[sel],a[sel],th))
    selected=max(rows,key=lambda r:r['macro_f1'])['model']
    # Final evaluation ONLY after the validation choice is fixed.
    for n,(a,b) in candidates.items():
        th=thresholds[n];rows.append(metrics(n,'test',yt,b,th))
        t[n+' score']=b;t[n+' pred']=np.where(b>=th,'OFF','NOT')
    result=pd.DataFrame(rows)
    prefix='final' if include_neural and any('(seed ' in n for n in names) else 'cpu_extended'
    (OUT/(prefix+'_selection.json')).write_text(json.dumps({'chosen':selected,'experts':names,'gate_fit_n':len(gate),'selection_n':len(sel),'checkpoint_n':len(ck),'thresholds':thresholds,'fixed_weights':dict(zip(names,fg[0].tolist())),'mean_test_adaptive_weights':dict(zip(names,gt.mean(0).tolist())),'gate_coefficients':W.tolist(),'scaler_mean':norm.mean_.tolist(),'scaler_scale':norm.scale_.tolist(),'seed':SEED},indent=2))
    result.to_csv(OUT/(prefix+'_metrics.csv'),index=False)
    t[['id','label']+[c for n in candidates for c in [n+' score',n+' pred']]].to_csv(OUT/(prefix+'_test_predictions.csv'),index=False)
    gw=pd.DataFrame(gt,columns=names);gw.insert(0,'id',te.id);gw.to_csv(OUT/(prefix+'_gate_weights.csv'),index=False)
    pp=candidates[selected][1]>=thresholds[selected]
    cm=confusion_matrix(yt,pp);pd.DataFrame(cm,index=['NOT','OFF'],columns=['NOT','OFF']).to_csv(OUT/(prefix+'_confusion.csv'))
    pd.DataFrame(classification_report(yt,pp,target_names=['NOT','OFF'],output_dict=True,zero_division=0)).T.to_csv(OUT/(prefix+'_class_report.csv'))
    er=te[['id','label']].copy();er['prediction']=np.where(pp,'OFF','NOT');er['score']=candidates[selected][1]
    er['word_count']=te.tweet.str.split().str.len();er['mentions']=te.tweet.str.contains('@USER',regex=False);er['overlap']=te.key.isin(set(fit.key));er['error']=er.label!=er.prediction
    er[er.error].to_csv(OUT/(prefix+'_errors.csv'),index=False)
    masks={'all':np.ones(len(te),dtype=bool),'unseen normalized text':~er.overlap,'short (<=10 words)':er.word_count<=10,'long (>10 words)':er.word_count>10,'mentions':er.mentions,'no mentions':~er.mentions}
    slices=[]
    for label,mask in masks.items():
        mask=np.asarray(mask);slices.append({'slice':label,'n':int(mask.sum()),'macro_f1':f1_score(yt[mask],pp[mask],average='macro',zero_division=0)})
    pd.DataFrame(slices).to_csv(OUT/(prefix+'_slices.csv'),index=False)
    rng=np.random.default_rng(42);boots=[]
    for i in range(1000):
        ix=np.concatenate([rng.choice(np.where(yt==l)[0],size=(yt==l).sum(),replace=True) for l in [0,1]])
        boots.append(f1_score(yt[ix],pp[ix],average='macro',zero_division=0))
    (OUT/(prefix+'_bootstrap.json')).write_text(json.dumps({'model':selected,'ci95':list(np.percentile(boots,[2.5,97.5]))},indent=2))
    print('Chosen by selection:',selected,flush=True);print(result[['model','split','macro_f1','accuracy']].to_string(index=False),flush=True)
    return prefix
if __name__=='__main__':run()
