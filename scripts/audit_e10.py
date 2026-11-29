"""CPU audit of archived E10 features, decisions and matching summaries; no detector inference."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / 'results/E10'

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def load(n):
    return pd.read_csv(E / n)

def main():
    protocol_path = ROOT / 'configs/E09_frozen_protocol.json'
    p = json.loads(protocol_path.read_text())
    expected = '8da6c1390882f2559037eb6ad4eaf7a70062bc5553de6d4900adf6945b9cd758'
    assert sha(protocol_path) == sha(E / 'frozen_protocol.json') == expected
    inputs = {'calibrator_parameters.json':'E06', 'verification_features.csv':'E09',
              'predictions_with_uncertainty.csv':'E07','virtual_observations.csv':'E08'}
    for f, folder in inputs.items():
        assert sha(ROOT/'results'/folder/f) == p['source_hashes'][f], f
    print('PASS: frozen protocol and four archived source hashes (weights not included).')
    assert p['test_threshold_optimization'] is False
    f = load('test_verification_features.csv').set_index('candidate_id')
    s = load('test_verification_scores.csv').set_index('candidate_id').loc[f.index]
    d = load('test_adaptive_verification_predictions.csv').set_index('candidate_id').loc[f.index]
    assert f.index.is_unique and len(f)==1527
    assert np.array_equal(f.index, s.index) and np.array_equal(f.index, d.index)
    sigmoid = lambda x: 1/(1+np.exp(-x))
    eps = p['logit_epsilon']
    logit = lambda v: np.log(np.clip(v,eps,1-eps)/(1-np.clip(v,eps,1-eps)))
    pred = load('test_calibrated_predictions.csv').set_index('candidate_id')
    assert pred.index.is_unique and len(pred)==49578
    cal = sigmoid(p['calibrator']['a']*logit(pred.confidence)+p['calibrator']['b'])
    assert np.allclose(cal, pred.calibrated, atol=1e-10, rtol=0)
    low, high = p['tau_low'], p['tau_high']
    decision = lambda x: np.select([x >= high,x < low],['accepted','rejected'],default='uncertain')
    initial = np.select([cal>=high,cal<low],['accepted','rejected'],default='verify')
    assert np.array_equal(initial,pred.initial_decision)
    assert set(pred.index[pred.initial_decision=='verify'])==set(f.index)
    assert np.allclose(f.s0,logit(f.confidence),atol=1e-10,rtol=0)
    for side in (960,640):
        assert np.allclose(f[f's{side}'],np.where(f[f'matched_{side}']==1,logit(f[f'view_confidence_{side}']),0),atol=1e-10,rtol=0)
    scores = {}
    for name, cfg in p['verification_models'].items():
        scores[name] = sigmoid(f[cfg['features']].to_numpy()@np.array(cfg['coefficients'])+cfg['intercept'])
        assert np.allclose(scores[name],s[f'{name}_score'],atol=1e-10,rtol=0),name
    a1,a2 = f.view_available_960.eq(1), f.view_available_640.eq(1)
    need = a1 & (scores['M1']>=low)&(scores['M1']<high)
    missing = ~a1 | (need & ~a2)
    final = np.where(missing,np.nan,np.where(need,scores['M2'],scores['M1']))
    av = np.where(missing,'uncertain',decision(final))
    assert np.allclose(final,d.p_final,equal_nan=True,atol=1e-10,rtol=0)
    assert np.array_equal(av,d.decision) and np.array_equal(need.astype(int),d.need_second_view)
    assert np.array_equal(1+need.astype(int),d.additional_views)
    assert np.array_equal(a1.astype(int)+(need & a2).astype(int),d.available_views_used)
    assert pd.Series(av).value_counts().to_dict()=={'uncertain':1238,'rejected':214,'accepted':75}
    assert int(d.additional_views.sum())==2833
    print('PASS: 49,578 calibrated predictions; 1,527 verification candidates; M0–M2 scores and all AV decisions; 2,833 planned views.')
    high_ids=set(pred.index[pred.initial_decision=='accepted']); assert len(high_ids)==324
    av_ids=set(f.index[av=='accepted'])
    ranked=pred[pred.initial_decision=='verify'].reset_index().sort_values(['confidence','candidate_id'],ascending=[False,True])
    decisions={'M0_No_view':decision(scores['M0']), 'M1_One_view':np.where(a1,decision(scores['M1']),'uncertain'), 'M2_Two_views':np.where(a1&a2,decision(scores['M2']),'uncertain')}
    selected={'B1_Raw_016':set(pred.index[pred.confidence>=p['raw_baseline_threshold']]),'B2_Calibrated_022':set(pred.index[pred.calibrated>=p['calibrated_baseline_threshold']]),'B3_Calibrated_065':high_ids,'B4_Equal_acceptance':high_ids|set(ranked.head(len(av_ids)).candidate_id),'AV_Adaptive':high_ids|av_ids}
    selected.update({name:high_ids|set(f.index[val=='accepted']) for name,val in decisions.items()})
    matched=load('test_matched_predictions.csv'); per=load('test_per_image_metrics.csv'); summary=load('test_method_comparison.csv').set_index('Method')
    for name, ids in selected.items():
        m=matched[matched.Method==name]; a=per[per.Method==name]; row=summary.loc[name]
        assert m.candidate_id.is_unique and set(m.candidate_id)==ids
        assert len(a)==287 and a.GT.sum()==1331
        tp=int(m.correct.sum());fp=len(m)-tp;fn=int(a.GT.sum())-tp
        assert (tp,fp,fn)==(int(a.TP.sum()),int(a.FP.sum()),int(a.FN.sum()))==(row.TP,row.FP,row.FN)
        assert len(m)==row.Accepted
        assert np.allclose([tp/(tp+fp),tp/(tp+fn),2*tp/(2*tp+fp+fn)],[row.Precision,row.Recall,row.F1],atol=1e-10,rtol=0)
        assert (m.loc[m.correct==1,'matched_iou']>=p['evaluation_match_iou']).all()
    print('PASS: selection IDs and archived matching-derived metrics for all eight methods.')
    row=summary.loc['AV_Adaptive']
    print(f'AV: TP={int(row.TP)}, FP={int(row.FP)}, FN={int(row.FN)}, F1={row.F1:.6f}; planned-view reduction={(1-2833/3054)*100:.2f}%')
    print('LIMITATION: no fresh inference, full independent ground-truth rematching, or weight verification.')

if __name__=='__main__': main()
