from pathlib import Path
import argparse, hashlib, html, json, re, time, urllib.request
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.decomposition import TruncatedSVD
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, f1_score,
                             confusion_matrix, roc_auc_score, classification_report)
from scipy.special import expit
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data/source'; OUT=ROOT/'results'
BASE='https://raw.githubusercontent.com/OceanSnape/OLID/master/'
FILES=['olid-training-v1.0.tsv','testset-levela.tsv','labels-levela.csv']
SEED=42
def download():
    DATA.mkdir(parents=True,exist_ok=True); OUT.mkdir(exist_ok=True)
    for name in FILES:
        if not (DATA/name).exists(): urllib.request.urlretrieve(BASE+name,DATA/name)
    (OUT/'source_hashes.json').write_text(json.dumps({n:hashlib.sha256((DATA/n).read_bytes()).hexdigest() for n in FILES},indent=2))
def clean(s):
    s=html.unescape(str(s))
    s=re.sub(r'@USER\b',' usermention ',s,flags=re.I)
    s=re.sub(r'https?://\S+|\bURL\b',' urltoken ',s,flags=re.I)
    return ' '.join(s.lower().split())
def normalize_chars(s):
    s=clean(s)
    s=re.sub(r'(\w)\1{2,}',r'\1\1',s)
    return s
def style(xs):
    rows=[]
    for raw in xs:
        s=html.unescape(str(raw)); n=max(len(s),1); ws=s.split()
        rows.append([np.log1p(len(ws)),np.log1p(n),sum(c.isupper() for c in s)/n,
            sum(c.isdigit() for c in s)/n,np.log1p(s.count('!')),np.log1p(s.count('?')),
            np.log1p(s.count('#')),np.log1p(s.count('@USER')),np.log1p(s.count('URL')),
            np.log1p(len(re.findall(r'(\w)\1{2,}',s,re.I))),sum(not c.isalnum() and not c.isspace() for c in s)/n,
            np.log1p(sum(t.isupper() and len(t)>1 for t in ws))])
    return np.asarray(rows)
def read_data():
    download()
    tr=pd.read_csv(DATA/FILES[0],sep='\t').rename(columns={'subtask_a':'label'})
    te=pd.read_csv(DATA/FILES[1],sep='\t').merge(pd.read_csv(DATA/FILES[2],header=None,names=['id','label']),on='id',validate='one_to_one')
    tr=tr[['id','tweet','label']]; te=te[['id','tweet','label']]
    assert len(tr)==13240 and len(te)==860
    assert not set(tr.id)&set(te.id)
    tr['key']=tr.tweet.map(clean); te['key']=te.tweet.map(clean)
    # Do not split copies of normalized tweets across fit and validation. Keep official test unchanged.
    # Training duplicates are collapsed, contradictory annotations are discarded.
    conflict=tr.groupby('key').label.nunique(); bad=set(conflict[conflict>1].index)
    dedup=tr[~tr.key.isin(bad)].drop_duplicates('key')
    fit,val=train_test_split(dedup,test_size=.15,random_state=SEED,stratify=dedup.label)
    d={'official_train':tr,'fit':fit,'validation':val,'official_test':te}
    counts=[]
    for split,frame in d.items():
        counts.append(dict(split=split,total=len(frame),NOT=int((frame.label=='NOT').sum()),
                           OFF=int((frame.label=='OFF').sum()),mean_words=round(frame.tweet.str.split().str.len().mean(),2),
                           normalized_duplicates=int(frame.key.duplicated().sum())))
    pd.DataFrame(counts).to_csv(OUT/'data_audit.csv',index=False)
    audit=dict(train_conflicting_keys=len(bad),train_removed=len(tr)-len(dedup),test_rows_seen_in_official_train=int(te.key.isin(set(tr.key)).sum()),test_rows_seen_in_fit=int(te.key.isin(set(fit.key)).sum()))
    (OUT/'audit_notes.json').write_text(json.dumps(audit,indent=2))
    for name in ('fit','validation','official_test'):
        d[name][['id','label']].to_csv(OUT/(name+'_ids.csv'),index=False)
    return fit.reset_index(drop=True),val.reset_index(drop=True),te.reset_index(drop=True)
def get_word(): return TfidfVectorizer(preprocessor=clean,token_pattern=r"(?u)\b\w+\b|[!?]+|[^\w\s]",ngram_range=(1,2),min_df=2,max_features=85000,sublinear_tf=True,dtype=np.float64)
def get_char(): return TfidfVectorizer(preprocessor=normalize_chars,analyzer='char_wb',ngram_range=(3,5),min_df=3,max_features=125000,sublinear_tf=True,dtype=np.float64)
def ratio(X,y):
    b=X.sign()
    p=(np.ravel(b[y==1].sum(axis=0))+1)/(int((y==1).sum())+1)
    q=(np.ravel(b[y==0].sum(axis=0))+1)/(int((y==0).sum())+1)
    return np.log(p/q)
def metrics(name, split,y,score,threshold,seconds=0):
    pp=(score>=threshold).astype(int); p,r,f,_=precision_recall_fscore_support(y,pp,average='macro',zero_division=0)
    return dict(model=name,split=split,accuracy=accuracy_score(y,pp),macro_precision=p,macro_recall=r,macro_f1=f,
                off_f1=f1_score(y,pp,zero_division=0),roc_auc=roc_auc_score(y,score) if len(set(y))==2 else np.nan,
                threshold=threshold,fit_seconds=seconds)
def choose_threshold(y,s):
    # Select threshold on the validation split only.
    ts=np.arange(.25,.751,.025)
    return float(max(ts,key=lambda t:(f1_score(y,s>=t,average='macro'),-abs(t-.5))))
def train():
    fit,val,te=read_data(); frames={'fit':fit,'validation':val,'test':te}
    y={k:(v.label=='OFF').astype(int).to_numpy() for k,v in frames.items()}
    texts={k:v.tweet.to_list() for k,v in frames.items()}
    print('Data audit:\n',pd.read_csv(OUT/'data_audit.csv').to_string(index=False),flush=True)
    t=time.perf_counter(); w=get_word(); c=get_char(); w.fit(texts['fit']); c.fit(texts['fit'])
    W={k:w.transform(v) for k,v in texts.items()}; C={k:c.transform(v) for k,v in texts.items()}
    scaler=StandardScaler(); scaler.fit(style(texts['fit'])); S={k:sparse.csr_matrix(scaler.transform(style(v))) for k,v in texts.items()}
    print('Word/char features',W['fit'].shape,C['fit'].shape,'seconds',round(time.perf_counter()-t,1),flush=True)
    A={k:sparse.hstack([W[k],C[k]],format='csr') for k in frames}
    rw=ratio(W['fit'],y['fit']); rc=ratio(C['fit'],y['fit'])
    H={k:sparse.hstack([W[k].multiply(rw),C[k].multiply(rc),.10*S[k]],format='csr') for k in frames}
    models={}; probs={}; durations={}; thresholds={}; metrics_rows=[]
    def run(name,model,X):
        t=time.perf_counter(); model.fit(X['fit'],y['fit']); dur=time.perf_counter()-t
        pred={k:(model.predict_proba(X[k])[:,1] if hasattr(model,'predict_proba') else expit(model.decision_function(X[k]))) for k in ['validation','test']}
        th=choose_threshold(y['validation'],pred['validation']) if name!='Majority' else .5
        models[name]=model; probs[name]=pred; durations[name]=dur; thresholds[name]=th
        print(name,'validation macro F1',round(f1_score(y['validation'],pred['validation']>=th,average='macro'),4),'fit seconds',round(dur,1),flush=True)
    run('Majority',DummyClassifier(strategy='most_frequent'),W)
    run('Word TF-IDF + NB',ComplementNB(alpha=.5),W)
    run('Word TF-IDF + LR',LogisticRegression(C=4,max_iter=500,random_state=SEED),W)
    run('Char TF-IDF + SVM',LinearSVC(C=1,random_state=SEED),C)
    run('Word+Char + SVM',LinearSVC(C=1,random_state=SEED),A)
    run('NB-ratio + style + LR',LogisticRegression(C=4,max_iter=500,random_state=SEED),H)
    # A compact nonlinear neural baseline on a low-rank document representation.
    t=time.perf_counter()
    svd=TruncatedSVD(n_components=96,n_iter=5,random_state=SEED)
    svd.fit(A['fit']); norm=StandardScaler(); norm.fit(svd.transform(A['fit']))
    D={k:norm.transform(svd.transform(v)) for k,v in A.items()}
    prep=time.perf_counter()-t
    run('SVD + MLP',MLPClassifier(hidden_layer_sizes=(64,24),alpha=.01,max_iter=30,early_stopping=True,random_state=SEED,batch_size=128),D)
    durations['SVD + MLP']+=prep
    # Proposed fusion: blend a discriminative char+word model and supervised log-ratio model.
    # Only validation labels are used to select mixture weight and threshold.
    n1,n2='Word+Char + SVM','NB-ratio + style + LR'
    options=[]
    for weight in np.linspace(0,1,11):
        q=weight*probs[n1]['validation']+(1-weight)*probs[n2]['validation']
        th=choose_threshold(y['validation'],q)
        options.append((f1_score(y['validation'],q>=th,average='macro'),float(weight),th))
    perf,alpha,th=max(options,key=lambda x:(x[0],-abs(x[1]-.5),-abs(x[2]-.5)))
    name='SafeChat fusion'
    probs[name]={k:alpha*probs[n1][k]+(1-alpha)*probs[n2][k] for k in ['validation','test']}
    durations[name]=durations[n1]+durations[n2]; thresholds[name]=th
    pd.DataFrame(options,columns=['validation_macro_f1','svm_weight','threshold']).to_csv(OUT/'fusion_search.csv',index=False)
    selected=max(probs,key=lambda n:f1_score(y['validation'],probs[n]['validation']>=thresholds[n],average='macro'))
    config={'selected_by_validation':selected,'svm_weight':alpha,'fusion_threshold':th,'thresholds':thresholds,
        'seed':SEED,'protocol':'official test unchanged; validation-only model, mixture and threshold selection'}
    (OUT/'selection.json').write_text(json.dumps(config,indent=2))
    # Fixed test evaluation. No test label feedback goes into any model setting.
    for n,pr in probs.items():
        for k in ['validation','test']:
            metrics_rows.append(metrics(n,k,y[k],pr[k],thresholds[n],durations[n]))
    pd.DataFrame(metrics_rows).to_csv(OUT/'metrics.csv',index=False)
    pred=te[['id','label']].copy()
    for n,pr in probs.items():
        pred[n+' score']=pr['test']; pred[n+' pred']=np.where(pr['test']>=thresholds[n],'OFF','NOT')
    pred.to_csv(OUT/'test_predictions.csv',index=False)
    valpred=val[['id','label']].copy()
    for n,pr in probs.items(): valpred[n+' score']=pr['validation']
    valpred.to_csv(OUT/'validation_scores.csv',index=False)
    sel=probs[selected]['test']>=thresholds[selected]; cm=confusion_matrix(y['test'],sel)
    pd.DataFrame(cm,index=['NOT','OFF'],columns=['NOT','OFF']).to_csv(OUT/'confusion_matrix.csv')
    pd.DataFrame(classification_report(y['test'],sel,target_names=['NOT','OFF'],output_dict=True,zero_division=0)).T.to_csv(OUT/'class_report.csv')
    er=te[['id','label']].copy(); er['prediction']=np.where(sel,'OFF','NOT'); er['score']=probs[selected]['test']
    er['contains_mention']=te.tweet.str.contains('@USER',regex=False); er['word_count']=te.tweet.str.split().str.len()
    er['seen_in_fit']=te.key.isin(set(fit.key)); er['error']=er.label!=er.prediction
    er[er.error].sort_values('score').to_csv(OUT/'errors.csv',index=False)
    rows=[]
    for group,mask in {'all':np.ones(len(te),dtype=bool),'unseen_text':~er.seen_in_fit,'short <= 10 words':er.word_count<=10,'long > 10 words':er.word_count>10,'contains mention':er.contains_mention,'no mention':~er.contains_mention}.items():
        mask=np.asarray(mask); rows.append(dict(group=group,n=int(mask.sum()),macro_f1=f1_score(y['test'][mask],sel[mask],average='macro',zero_division=0),accuracy=accuracy_score(y['test'][mask],sel[mask])))
    pd.DataFrame(rows).to_csv(OUT/'slice_analysis.csv',index=False)
    # Stratified test bootstrap for a descriptive uncertainty interval; not a SOTA significance test.
    rng=np.random.default_rng(SEED); vals=[]
    for _ in range(1000):
        ix=np.concatenate([rng.choice(np.where(y['test']==l)[0],size=(y['test']==l).sum(),replace=True) for l in [0,1]])
        vals.append(f1_score(y['test'][ix],sel[ix],average='macro',zero_division=0))
    (OUT/'bootstrap.json').write_text(json.dumps(dict(model=selected,macro_f1_95_ci=list(np.percentile(vals,[2.5,97.5]))),indent=2))
    # Pickle only trusted local artifacts from this run.
    joblib.dump(dict(word=w,char=c,scaler=scaler,word_ratio=rw,char_ratio=rc,svd=svd,norm=norm,models=models,config=config),OUT/'safechat_models.joblib',compress=3)
    print(pd.DataFrame(metrics_rows).query("split == 'test'")[['model','macro_f1','accuracy']].to_string(index=False),flush=True)
    print('Validation-selected:',selected,flush=True)
if __name__=='__main__':train()
