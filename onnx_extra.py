"""Two independently released Jigsaw toxicity encoders, frozen inference on CPU."""
from pathlib import Path
import json,hashlib,time,urllib.request
import numpy as np,pandas as pd
from scipy.special import expit,softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from train import ROOT,OUT,read_data
from adaptive import split_validation
MODELS={
 'unitary':('Xenova/toxic-bert','65cbc2607cb7fad64f98d1e8a5a3d1f8577895fd','Detoxify INT8'),
 'roberta':('onnx-community/roberta_toxicity_classifier-ONNX','4fc2487e1a2092f3067c4021927239c0e19648e6','Jigsaw RoBERTa INT8')
}
def run(key):
    import onnxruntime as ort
    from tokenizers import Tokenizer
    mid,rev,name=MODELS[key];vfile=OUT/f'onnx_{key}_val.csv';tfile=OUT/f'onnx_{key}_test.csv';meta=OUT/f'onnx_{key}_source.json'
    if vfile.exists() and tfile.exists() and meta.exists():
        print('Already completed',name,flush=True);return
    st=time.perf_counter();d=ROOT/'onnx_more'/key;d.mkdir(parents=True,exist_ok=True)
    for fname in ['config.json','tokenizer.json','onnx/model_quantized.onnx']:
        dest=d/Path(fname).name
        if not dest.exists():
            print('Download',mid,fname,flush=True)
            urllib.request.urlretrieve(f'https://huggingface.co/{mid}/resolve/{rev}/{fname}',dest)
    config=json.loads((d/'config.json').read_text())
    labels=[config['id2label'][str(i)].lower() for i in range(len(config['id2label']))]
    print(name,'labels',labels,flush=True)
    tok=Tokenizer.from_file(str(d/'tokenizer.json'));padid=config.get('pad_token_id',0)
    padtok=tok.id_to_token(padid)
    tok.enable_truncation(max_length=96);tok.enable_padding(length=96,pad_id=padid,pad_token=padtok)
    opt=ort.SessionOptions();opt.intra_op_num_threads=6;opt.inter_op_num_threads=1
    session=ort.InferenceSession(str(d/'model_quantized.onnx'),sess_options=opt,providers=['CPUExecutionProvider'])
    inputs=[x.name for x in session.get_inputs()]
    print('ONNX inputs:',inputs,flush=True)
    _,val,te=read_data();_,_,ck=split_validation(val)
    def infer(frame):
        rows=[]
        for i in range(0,len(frame),32):
            enc=tok.encode_batch([str(s).replace('@USER','@user').replace('URL','http') for s in frame.tweet.iloc[i:i+32]])
            src={'input_ids':np.asarray([e.ids for e in enc],dtype=np.int64),'attention_mask':np.asarray([e.attention_mask for e in enc],dtype=np.int64),'token_type_ids':np.asarray([e.type_ids for e in enc],dtype=np.int64)}
            z=session.run(None,{k:src[k] for k in inputs})[0]
            assert z.shape==(len(enc),len(labels)),z.shape
            rows.append(z)
            if i%320==0:print(name,'inference',i,'/',len(frame),flush=True)
        return np.concatenate(rows)
    a=infer(val);b=infer(te)
    if key=='unitary':
        positive=labels.index('toxic') if 'toxic' in labels else labels.index('toxicity')
        p=expit(a)[:,positive];q=expit(b)[:,positive]
    else:
        positive=labels.index('toxic') if 'toxic' in labels else labels.index('toxicity')
        p=softmax(a,axis=1)[:,positive];q=softmax(b,axis=1)[:,positive]
    # Fit a label mapping from external logits on the designated checkpoint partition.
    v=val[['id','label']].copy();t=te[['id','label']].copy()
    v[name+' raw score']=p;t[name+' raw score']=q
    sc=StandardScaler().fit(a[ck]);y=(val.label=='OFF').astype(int).to_numpy()
    lr=LogisticRegression(C=1,random_state=42).fit(sc.transform(a[ck]),y[ck])
    v[name+' mapped score']=lr.predict_proba(sc.transform(a))[:,1];t[name+' mapped score']=lr.predict_proba(sc.transform(b))[:,1]
    v.to_csv(vfile,index=False);t.to_csv(tfile,index=False)
    meta.write_text(json.dumps({'model':mid,'revision':rev,'original_model':'unitary/toxic-bert' if key=='unitary' else 's-nlp/roberta_toxicity_classifier','model_labels':labels,'positive_index':positive,'mapping_fit_count':len(ck),'elapsed_seconds':time.perf_counter()-st,'sha256':hashlib.sha256((d/'model_quantized.onnx').read_bytes()).hexdigest()},indent=2))
    print('Completed',name,flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('model',choices=MODELS);run(p.parse_args().model)
