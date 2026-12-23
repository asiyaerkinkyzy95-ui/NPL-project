"""Verify the extension from saved model scores, without training or web access."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score,accuracy_score
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
def main():
    m=pd.read_csv(OUT/'boost_metrics.csv')
    t=pd.read_csv(OUT/'boost_test_predictions.csv')
    v=pd.read_csv(OUT/'boost_validation_predictions.csv')
    roles=pd.read_csv(OUT/'validation_roles.csv')
    cfg=json.loads((OUT/'boost_selection.json').read_text())
    assert len(t)==860 and t.id.is_unique
    assert len(v)==1978 and v.id.is_unique
    assert v[['id','label','role']].equals(roles)
    assert t[['id','label']].equals(pd.read_csv(OUT/'official_test_ids.csv'))
    s=v.role=='model_selection'
    for r in m.itertuples():
        score=t[r.model+' score']
        pred=np.where(score>=r.threshold,'OFF','NOT')
        assert np.array_equal(pred,t[r.model+' prediction'])
        assert abs(f1_score(t.label,pred,average='macro')-r.test_macro_f1)<1e-9
        assert abs(accuracy_score(t.label,pred)-r.test_accuracy)<1e-9
        assert abs(f1_score(t.label,pred,pos_label='OFF')-r.off_f1)<1e-9
        pv=np.where(v.loc[s,r.model+' score']>=r.threshold,'OFF','NOT')
        assert abs(f1_score(v.loc[s,'label'],pv,average='macro')-r.selection_macro_f1)<1e-9
    assert m.loc[m.selection_macro_f1.idxmax(),'model']==cfg['chosen']
    for run in cfg['completed_runs']:
        tag=run['tag'];name=run['name']
        for split,frame in [('val',v),('test',t)]:
            raw=pd.read_csv(OUT/'neural_scores'/f'{tag}_{split}.csv')
            assert raw[['id','label']].equals(frame[['id','label']])
            assert np.allclose(raw[name+' score'],frame[name+' score'],atol=1e-12,rtol=0)
    print(f'Verified {len(m)} configurations, {len(cfg["completed_runs"])} completed training runs and {len(t)} official test predictions each.')
    return m
if __name__=='__main__':main()
