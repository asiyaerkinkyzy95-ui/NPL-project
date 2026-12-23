"""Resumable-by-model supervised fine tuning. Requires a Colab GPU.
Each run uses OLID fit only; checkpoint selection uses the dedicated checkpoint subset.
No tuning uses the official test labels. Predictions are evaluated by adaptive.py.
"""
import argparse,gc,json,random,time,re
from pathlib import Path
import numpy as np,pandas as pd
import torch
from torch.utils.data import Dataset,DataLoader
from transformers import AutoTokenizer,AutoModelForSequenceClassification,DataCollatorWithPadding,get_linear_schedule_with_warmup
from sklearn.metrics import f1_score
from train import ROOT,OUT,SEED,read_data,choose_threshold
from adaptive import split_validation
SPECS={
 'timelms':dict(name='TimeLMs 2022 base',checkpoint='cardiffnlp/twitter-roberta-base-2022-154m',epochs=3,lr=2e-5,batch=16,accum=2,length=96),
 'bertweet':dict(name='BERTweet base',checkpoint='vinai/bertweet-base',epochs=3,lr=2e-5,batch=16,accum=2,length=96),
 'jigsaw':dict(name='Jigsaw RoBERTa adapted',checkpoint='s-nlp/roberta_toxicity_classifier',epochs=3,lr=1e-5,batch=16,accum=2,length=96),
 'large':dict(name='TimeLMs 2022 large',checkpoint='cardiffnlp/twitter-roberta-large-2022-154m',epochs=2,lr=1e-5,batch=4,accum=8,length=96)
}
SPECS["modernbert"] = dict(name="ModernBERT-base", checkpoint="answerdotai/ModernBERT-base", epochs=3, lr=2e-5, batch=8, accum=4, length=96)


SPECS['deberta'] = dict(name='DeBERTa-v3-base',checkpoint='microsoft/deberta-v3-base',epochs=3,lr=2e-5,batch=8,accum=4,length=96)
SPECS['modernlarge'] = dict(name='ModernBERT-large',checkpoint='answerdotai/ModernBERT-large',epochs=2,lr=1e-5,batch=4,accum=8,length=96)

def train_one(key,seed=42,force=False,batch_override=None):
    if not torch.cuda.is_available():raise RuntimeError('Connect a GPU: Runtime > Change runtime type > T4 GPU.')
    if key not in SPECS:raise ValueError(key)
    spec=SPECS[key].copy();tag=f'{key}_{seed}';name=f"{spec['name']} (seed {seed})"
    score_dir=OUT/'neural_scores';score_dir.mkdir(exist_ok=True)
    vpath=score_dir/f'{tag}_val.csv';tpath=score_dir/f'{tag}_test.csv'
    logpath=score_dir/f'{tag}_training.csv';configpath=score_dir/f'{tag}_config.json'
    if not force and vpath.exists() and tpath.exists() and configpath.exists():
        print('Already completed, skipping',name,flush=True);return
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32=True
    fit,val,te=read_data();g,s,ck=split_validation(val)
    b=int(batch_override or spec['batch']);accum=max(1,int(round(spec['batch']*spec['accum']/b)))
    device=torch.device('cuda')
    # Start from a base language model, except the separately documented Jigsaw toxicity checkpoint.
    kwargs={'normalization':True,'use_fast':False} if key=='bertweet' else ({'use_fast':False} if key=='deberta' else {})
    tk=AutoTokenizer.from_pretrained(spec['checkpoint'],**kwargs)
    model=AutoModelForSequenceClassification.from_pretrained(spec['checkpoint'],num_labels=2).to(device)
    if key in ('large','modernlarge'):model.gradient_checkpointing_enable()
    pad=DataCollatorWithPadding(tk,pad_to_multiple_of=8,return_tensors='pt')
    def norm(t):
        t=str(t)
        if key=='bertweet':return re.sub(r'\bURL\b','HTTPURL',t)
        return re.sub(r'\bURL\b','http',t.replace('@USER','@user'))
    class Tw(Dataset):
        def __init__(self,frame):
            self.e=tk([norm(t) for t in frame.tweet],truncation=True,max_length=spec['length'],padding=False)
            self.y=(frame.label=='OFF').astype(int).tolist()
        def __len__(self):return len(self.y)
        def __getitem__(self,i):return {**{k:v[i] for k,v in self.e.items()},'labels':self.y[i]}
    dataset={k:Tw(df) for k,df in [('fit',fit),('checkpoint',val.iloc[ck]),('val',val),('test',te)]}
    loaders={k:DataLoader(d,batch_size=(b if k=='fit' else min(b*2,32)),shuffle=k=='fit',collate_fn=pad,num_workers=0,pin_memory=True) for k,d in dataset.items()}
    def inference(which):
        model.eval();out=[]
        with torch.inference_mode():
            for batch in loaders[which]:
                batch.pop('labels');batch={k:v.to(device,non_blocking=True) for k,v in batch.items()}
                with torch.autocast('cuda',dtype=torch.float16):logits=model(**batch).logits.float()
                out.extend(logits.softmax(-1)[:,1].cpu().tolist())
        return np.asarray(out)
    opt=torch.optim.AdamW(model.parameters(),lr=spec['lr'],weight_decay=.01)
    num_steps=spec['epochs']*int(np.ceil(len(loaders['fit'])/accum))
    scheduler=get_linear_schedule_with_warmup(opt,max(1,int(.08*num_steps)),num_steps)
    scaler=torch.amp.GradScaler('cuda')
    # Mild class balancing and smoothing, fixed in advance for all experts.
    pri=np.bincount(dataset['fit'].y,minlength=2)/len(dataset['fit'])
    cw=torch.tensor((.5/pri)**.5,dtype=torch.float32,device=device)
    lossfn=torch.nn.CrossEntropyLoss(weight=cw,label_smoothing=.02)
    yck=(val.iloc[ck].label=='OFF').astype(int).to_numpy()
    best=-1.;best_dir=ROOT/'checkpoints'/tag;best_dir.mkdir(parents=True,exist_ok=True)
    history=[];start=time.perf_counter()
    print(f'{name}: GPU={torch.cuda.get_device_name(0)} batch={b} accumulation={accum} epochs={spec["epochs"]}',flush=True)
    for ep in range(spec['epochs']):
        model.train(); opt.zero_grad(set_to_none=True);total=0.
        for j,bt in enumerate(loaders['fit'],1):
            bt={k:v.to(device,non_blocking=True) for k,v in bt.items()};labels=bt.pop('labels')
            with torch.autocast('cuda',dtype=torch.float16):
                logits=model(**bt).logits
                loss=lossfn(logits.float(),labels)
            # Correct scaling for shortened final accumulation group.
            group=min(accum,len(loaders['fit'])-((j-1)//accum)*accum)
            scaler.scale(loss/group).backward()
            if j%accum==0 or j==len(loaders['fit']):
                scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                old=scaler.get_scale();scaler.step(opt);scaler.update()
                if scaler.get_scale()>=old:scheduler.step()
                opt.zero_grad(set_to_none=True)
            total+=float(loss.detach())
            if j%40==0 or j==len(loaders['fit']):
                print(f'{name}: epoch {ep+1}/{spec["epochs"]}, batch {j}/{len(loaders["fit"])}, loss={total/j:.4f}',flush=True)
        pc=inference('checkpoint');tc=choose_threshold(yck,pc);f=f1_score(yck,pc>=tc,average='macro')
        history.append({'epoch':ep+1,'loss':total/len(loaders['fit']),'checkpoint_macro_f1':f,'checkpoint_threshold':tc,'elapsed_seconds':round(time.perf_counter()-start,1)})
        pd.DataFrame(history).to_csv(logpath,index=False)
        print(f'{name}: checkpoint F1={f:.4f}',flush=True)
        if f>best:
            best=f;model.save_pretrained(best_dir,safe_serialization=True);tk.save_pretrained(best_dir)
    # Free optimizer states before loading the best checkpoint (important on T4).
    del opt,scheduler,scaler,model;gc.collect();torch.cuda.empty_cache()
    model=AutoModelForSequenceClassification.from_pretrained(best_dir).to(device)
    pv=inference('val');pt=inference('test')
    # Store scores, not claims of achieved test performance; final model choice happens later.
    v=val[['id','label']].copy();t=te[['id','label']].copy()
    v[name+' score']=pv;t[name+' score']=pt
    v.to_csv(vpath,index=False);t.to_csv(tpath,index=False)
    spec.update({'seed':seed,'effective_batch':b*accum,'elapsed_seconds':time.perf_counter()-start,'best_checkpoint_macro_f1':best,
        'best_checkpoint_epoch':int(max(history,key=lambda x:x['checkpoint_macro_f1'])['epoch']),'training_set':'OLID fit only',
        'checkpoint_type':'external Jigsaw toxicity classifier' if key=='jigsaw' else 'masked-language-model pretrained checkpoint'})
    configpath.write_text(json.dumps(spec,indent=2))
    print('Completed:',name,'saved scores and checkpoint',flush=True)
    del model,dataset,loaders;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('model',choices=SPECS);ap.add_argument('--seed',type=int,default=42);ap.add_argument('--batch',type=int,default=None);ap.add_argument('--force',action='store_true');a=ap.parse_args()
    train_one(a.model,a.seed,a.force,a.batch)
