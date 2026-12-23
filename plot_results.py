"""Generate the experiment figures from saved metrics and training logs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score
from verify_boost import main as verify
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
FIG=ROOT/'figures'
FIG.mkdir(exist_ok=True)
def main():
    m=verify()
    selected=json.loads((OUT/'boost_selection.json').read_text())['chosen']
    best=m.loc[m.test_macro_f1.idxmax(),'model']
    m=m.sort_values('test_macro_f1')
    colors=['#146c75' if k==selected else '#e27837' if k==best else '#a1b9c3' for k in m.model]
    fig,ax=plt.subplots(figsize=(8.4,5.4))
    ax.barh(m.model,m.test_macro_f1*100,color=colors)
    ax.axvline(83.2,color='#a44122',ls='--',lw=1.4,label='Historical reference 83.20%')
    ax.axvline(82.5366,color='#526d80',ls=':',lw=1.2,label='Prior observed best 82.54%')
    for i,x in enumerate(m.test_macro_f1*100):ax.text(x+.12,i,f'{x:.2f}',va='center',fontsize=8)
    ax.set_xlim(0,91);ax.set_xlabel('Official test macro-F1 (%)')
    ax.spines[['top','right']].set_visible(False);ax.legend(loc='upper center',bbox_to_anchor=(.5,-.13),ncol=2,fontsize=8,frameon=False)
    fig.tight_layout();fig.savefig(FIG/'boost_comparison.png',dpi=200);plt.close(fig)
    logs=[]
    for p in sorted((OUT/'neural_scores').glob('*_training.csv')):
        tag=p.name.replace('_training.csv','');c=json.loads(p.with_name(tag+'_config.json').read_text());d=pd.read_csv(p)
        logs.append((c,d))
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    palette=plt.get_cmap('tab10')
    families=sorted(set(c['name'] for c,_ in logs))
    for c,d in logs:
        color=palette(families.index(c['name']));style='-' if c['seed']==42 else '--';label=c['name']+' / '+str(c['seed'])
        axes[0].plot(d.epoch,d.loss,ls=style,marker='o',color=color,label=label,ms=3)
        axes[1].plot(d.epoch,100*d.checkpoint_macro_f1,ls=style,marker='o',color=color,label=label,ms=3)
    for ax in axes:ax.set_xticks([1,2,3]);ax.set_xlabel('Epoch');ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Training loss');axes[1].set_ylabel('Checkpoint macro-F1 (%)')
    h,l=axes[1].get_legend_handles_labels();fig.legend(h,l,loc='lower center',ncol=2,fontsize=7.8,frameon=False)
    fig.tight_layout(rect=[0,.23,1,1]);fig.savefig(FIG/'boost_training.png',dpi=200);plt.close(fig)
    seeds=[]
    for family in families:
        q=m[m.model.isin([f'{family} (seed 42)',f'{family} (seed 43)'])]
        if len(q)==2:
            a=float(q.loc[q.model.str.contains('42'),'test_macro_f1'].iloc[0])*100
            b=float(q.loc[q.model.str.contains('43'),'test_macro_f1'].iloc[0])*100
            seeds.append(dict(family=family,seed42_f1=a,seed43_f1=b,mean_f1=(a+b)/2,sample_sd_pp=float(np.std([a,b],ddof=1))))
    pd.DataFrame(seeds).to_csv(OUT/'boost_seed_stability.csv',index=False)
    # Paired descriptive comparison of the two observed maxima, not a selection criterion.
    a=pd.read_csv(OUT/'boost_test_predictions.csv')
    b=pd.read_csv(OUT/'final_test_predictions.csv')
    assert a[['id','label']].equals(b[['id','label']])
    y=a.label.to_numpy();p=a[best+' prediction'].to_numpy();q=b['Fixed learned blend pred'].to_numpy()
    rng=np.random.default_rng(42);idxs=[np.flatnonzero(y==k) for k in ['NOT','OFF']];diff=[]
    for _ in range(2000):
        i=np.concatenate([rng.choice(x,len(x),replace=True) for x in idxs])
        diff.append(100*(f1_score(y[i],p[i],average='macro')-f1_score(y[i],q[i],average='macro')))
    out={'first':best,'second':'Fixed learned blend (prior)','delta_pp':100*(f1_score(y,p,average='macro')-f1_score(y,q,average='macro')),'ci95_pp':np.percentile(diff,[2.5,97.5]).tolist(),'interpretation':'Descriptive post-test comparison; not a selection criterion.'}
    (OUT/'boost_vs_prior_bootstrap.json').write_text(json.dumps(out,indent=2))
    print(out)
if __name__=='__main__':main()
