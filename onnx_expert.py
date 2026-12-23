"""Independent Jigsaw-trained multi-label DistilBERT, evaluated through INT8 ONNX on CPU."""
import hashlib,json,re,time,urllib.request
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from train import ROOT,OUT,read_data
from adaptive import split_validation
MODEL='bsgcasa/toxic-talking-detector'
REV='32f69a5db7da2431468c59b6582f0493a210892a'
def run():
    import onnxruntime as ort
    from tokenizers import Tokenizer
    t0=time.perf_counter()
    d=ROOT/'onnx_prior';d.mkdir(exist_ok=True)
    for f in ['model_int8.onnx','tokenizer.json','label_order.json','README.md']:
        if not (d/f).exists():
            print('Download',f,flush=True)
            urllib.request.urlretrieve(f'https://huggingface.co/{MODEL}/resolve/{REV}/{f}',d/f)
    labels=json.loads((d/'label_order.json').read_text());assert 'toxicity' in labels
    tok=Tokenizer.from_file(str(d/'tokenizer.json'))
    tok.enable_truncation(max_length=128);tok.enable_padding(length=128,pad_id=0,pad_token='[PAD]')
    opt=ort.SessionOptions();opt.intra_op_num_threads=6;opt.inter_op_num_threads=1
    model=ort.InferenceSession(str(d/'model_int8.onnx'),sess_options=opt,providers=['CPUExecutionProvider'])
    columns=[x.name for x in model.get_inputs()]
    print('ONNX inputs:',[(x.name,x.shape,x.type) for x in model.get_inputs()],flush=True)
    _,val,te=read_data();gate,sel,ck=split_validation(val)
    def infer(frame):
        arr=[]
        for i in range(0,len(frame),32):
            batch=[str(x).replace('@USER','@user').replace('URL','http') for x in frame.tweet.iloc[i:i+32]]
            enc=tok.encode_batch(batch)
            src={'input_ids':np.array([e.ids for e in enc],dtype=np.int64),'attention_mask':np.array([e.attention_mask for e in enc],dtype=np.int64),'token_type_ids':np.array([e.type_ids for e in enc],dtype=np.int64)}
            z=model.run(None,{n:src[n] for n in columns})[0]
            assert z.shape==(len(batch),len(labels)),z.shape
            arr.append(z)
            if i%320==0: print('ONNX inference',i,'/',len(frame),flush=True)
        return np.concatenate(arr)
    a=infer(val);b=infer(te);p=expit(a);q=expit(b)
    # Raw toxicity probability plus learned multi-label feature mapping. The mapper uses
    # only the checkpoint subset, independent from gate-fit and model-selection subsets.
    y=(val.label=='OFF').astype(int).to_numpy()
    norm=StandardScaler().fit(a[ck]);m=LogisticRegression(C=1,random_state=42).fit(norm.transform(a[ck]),y[ck])
    v=val[['id','label']].copy();t=te[['id','label']].copy()
    v['Jigsaw ONNX toxicity score']=p[:,labels.index('toxicity')];t['Jigsaw ONNX toxicity score']=q[:,labels.index('toxicity')]
    v['Jigsaw ONNX mapped score']=m.predict_proba(norm.transform(a))[:,1];t['Jigsaw ONNX mapped score']=m.predict_proba(norm.transform(b))[:,1]
    v.to_csv(OUT/'onnx_val.csv',index=False);t.to_csv(OUT/'onnx_test.csv',index=False)
    (OUT/'onnx_source.json').write_text(json.dumps({'model':MODEL,'revision':REV,'sha256':hashlib.sha256((d/'model_int8.onnx').read_bytes()).hexdigest(),'source_training':'Jigsaw Civil Comments (~319K; model card self-report)','mapped_features':labels,'mapping_fit_count':len(ck),'elapsed_seconds':time.perf_counter()-t0},indent=2))
    print('ONNX scores saved in',round(time.perf_counter()-t0,1),'seconds',flush=True)
if __name__=='__main__':run()
