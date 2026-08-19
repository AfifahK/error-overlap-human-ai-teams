import numpy as np
from sklearn.metrics import accuracy_score


def compute_metrics(mp, hp, y):
    mw = (mp != y)
    hw = (hp != y)
    ma = accuracy_score(y, mp)
    ha = accuracy_score(y, hp)
    inter = np.sum(mw & hw)
    union = np.sum(mw | hw)
    overlap = inter / max(union, 1)
    oracle = np.mean((~mw) | (~hw))
    gap = min(1-ma, 1-ha) - (1-oracle)
    hadv = np.mean(~hw[mw]) if mw.sum() > 0 else 0.0
    madv = np.mean(~mw[hw]) if hw.sum() > 0 else 0.0
    return dict(model_acc=ma, human_acc=ha, error_overlap=overlap,
                oracle_acc=oracle, comp_gap=gap,
                human_adv=hadv, model_adv=madv)
