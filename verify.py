"""Check saved numeric outputs against stored predictions, without training or downloading."""
import json
import pandas as pd,numpy as np
from sklearn.metrics import f1_score,accuracy_score
from train import OUT
def verify(prefix=None):
    prefix=prefix or ('final' if (OUT/'final_metrics.csv').exists() else 'cpu_extended')
    m=pd.read_csv(OUT/f'{prefix}_metrics.csv');m=m[m.split=='test']
    p=pd.read_csv(OUT/f'{prefix}_test_predictions.csv')
    assert len(p)==860 and p.id.is_unique
    sel=json.loads((OUT/f'{prefix}_selection.json').read_text())
    validation=pd.read_csv(OUT/f'{prefix}_metrics.csv').query("split=='selection'")
    assert validation.loc[validation.macro_f1.idxmax(),'model']==sel['chosen']
    for r in m.itertuples():
        pred=p[r.model+' pred']; score=p[r.model+' score']
        assert np.array_equal(np.where(score>=sel['thresholds'][r.model],'OFF','NOT'),pred)
        assert abs(f1_score(p.label,pred,average='macro')-r.macro_f1)<1e-9
        assert abs(accuracy_score(p.label,pred)-r.accuracy)<1e-9
    print('Verified:',len(m),'models, 860 official test rows; selected:',sel['chosen'])
    return True
if __name__=='__main__':verify()
