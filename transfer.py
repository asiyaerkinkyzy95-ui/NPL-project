"""Transfer from independently annotated Davidson tweets. No test labels in fitting."""
import hashlib,html,json,re,time,urllib.request
import numpy as np,pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from train import ROOT,DATA,OUT,SEED,read_data,style,ratio
URL='https://raw.githubusercontent.com/t-davidson/hate-speech-and-offensive-language/master/data/labeled_data.csv'
def normalized(s):
    s=html.unescape(str(s))
    s=re.sub(r'https?://\S+|\bURL\b',' urltoken ',s,flags=re.I)
    s=re.sub(r'@\w+',' usermention ',s,flags=re.I)
    s=re.sub(r'^\s*RT\s+','',s,flags=re.I)
    return ' '.join(s.lower().split())
def char(s):return re.sub(r'(\w)\1{2,}',r'\1\1',normalized(s))
def key(s):return re.sub(r'[^a-z0-9]','',normalized(s).replace('usermention','').replace('urltoken',''))
def main():
    t=time.perf_counter()
    fit,val,te=read_data(); src=DATA/'davidson.csv'
    if not src.exists():urllib.request.urlretrieve(URL,src)
    ext=pd.read_csv(src)
    assert len(ext)==24783
    ext['label']=np.where(ext['class']==2,'NOT','OFF')
    ext['normalized_key']=ext.tweet.map(key)
    n0=len(ext); bad=set(ext.groupby('normalized_key').label.nunique().loc[lambda s:s>1].index)
    ext=ext[(~ext.normalized_key.isin(bad))&(ext.normalized_key!='')].drop_duplicates('normalized_key')
    # Exclude exact normalized-text overlap with all OLID partitions (no external training/test duplicates).
    # Test TEXT is used solely for overlap protection, never labels or feature fitting.
    protected=set(pd.concat([fit,val,te]).tweet.map(key))
    pre=len(ext); ext=ext[~ext.normalized_key.isin(protected)].reset_index(drop=True)
    info={'source':URL,'sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'original_rows':n0,
        'removed_duplicates_conflicts_empty':n0-pre,'removed_overlap_with_olid':pre-len(ext),'used_external_rows':len(ext),
        'external_counts':{str(k):int(v) for k,v in ext.label.value_counts().items()},'label_mapping':{'hate speech':1,'offensive language':1,'neither':0}}
    (OUT/'external_audit.json').write_text(json.dumps(info,indent=2))
    print('External audit:',info,flush=True)
    text=ext.tweet.tolist()+fit.tweet.tolist()
    y=np.r_[(ext.label=='OFF').astype(int),(fit.label=='OFF').astype(int)]
    n=len(ext); yt=y[n:]; ye=y[:n]
    w=TfidfVectorizer(preprocessor=normalized,token_pattern=r"(?u)\b\w+\b|[!?]+|[^\w\s]",ngram_range=(1,2),min_df=2,max_features=90000,sublinear_tf=True,dtype=np.float64)
    c=TfidfVectorizer(preprocessor=char,analyzer='char_wb',ngram_range=(3,5),min_df=3,max_features=115000,sublinear_tf=True,dtype=np.float64)
    w.fit(text);c.fit(text)
    Xw=w.transform(text);Xc=c.transform(text)
    vw=w.transform(val.tweet);vc=c.transform(val.tweet);tw=w.transform(te.tweet);tc=c.transform(te.tweet)
    # Transfer-specific class associations, computed separately in each source.
    re_w=ratio(Xw[:n],ye);re_c=ratio(Xc[:n],ye)
    rt_w=ratio(Xw[n:],yt);rt_c=ratio(Xc[n:],yt)
    def extfeat(a,b):return sparse.hstack([a.multiply(re_w),b.multiply(re_c)],format='csr')
    def jointfeat(a,b):return sparse.hstack([a,b,a.multiply(rt_w),b.multiply(rt_c),a.multiply(re_w),b.multiply(re_c)],format='csr')
    scoresv=val[['id','label']].copy();scorest=te[['id','label']].copy()
    m=LogisticRegression(C=2,max_iter=250,random_state=SEED)
    # Balance external prior, preserve within-class distinctions.
    ew=np.where(ye==1,.5/ye.mean(),.5/(1-ye.mean()))
    m.fit(extfeat(Xw[:n],Xc[:n]),ye,sample_weight=ew)
    scoresv['Davidson transfer score']=m.predict_proba(extfeat(vw,vc))[:,1]
    scorest['Davidson transfer score']=m.predict_proba(extfeat(tw,tc))[:,1]
    # A source-weighted joint model: use lower weight for external labels and match target prior.
    # Keep the total source contribution at half of the target sample count.
    ew=np.where(ye==1,yt.mean()/ye.mean(),(1-yt.mean())/(1-ye.mean()))
    ew=ew*len(fit)/(2*ew.sum())
    sw=np.r_[ew,np.ones(len(fit))]
    m=LogisticRegression(C=2,max_iter=300,random_state=SEED)
    m.fit(jointfeat(Xw,Xc),y,sample_weight=sw)
    scoresv['Joint domain-weighted score']=m.predict_proba(jointfeat(vw,vc))[:,1]
    scorest['Joint domain-weighted score']=m.predict_proba(jointfeat(tw,tc))[:,1]
    scoresv.to_csv(OUT/'transfer_val.csv',index=False);scorest.to_csv(OUT/'transfer_test.csv',index=False)
    print('External transfer and joint scores saved in',round(time.perf_counter()-t,1),'seconds',flush=True)
if __name__=='__main__':main()
