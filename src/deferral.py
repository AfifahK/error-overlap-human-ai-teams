import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.exceptions import ConvergenceWarning


def thresh_defer(probs, mpreds, hpreds, y):
    conf = np.max(probs, axis=1)
    taus = np.linspace(0.50, 0.995, 100)
    rows = []
    for tau in taus:
        mask = conf >= tau
        cov = mask.mean()
        if cov < 0.02 or cov > 0.98:
            continue
        team = np.where(mask, mpreds, hpreds)
        rows.append(dict(
            tau=tau, coverage=cov, deferral_rate=1-cov,
            team_acc=accuracy_score(y, team),
            sel_risk=1-accuracy_score(y[mask], mpreds[mask]) if mask.sum()>0 else 0,
        ))
    return pd.DataFrame(rows)


def ms_defer(Xtr, ytr, htr, Xte, yte, hte, model_preds_train, model_conf_train):
    sc = StandardScaler()
    Xtr_s = sc.fit_transform(Xtr)
    Xte_s = sc.transform(Xte)

    n_cls = len(np.unique(ytr))
    DEFER = n_cls

    model_wrong = (model_preds_train != ytr)
    human_correct = (htr == ytr)

    low_conf = model_conf_train < np.percentile(model_conf_train, 30)
    should_defer = human_correct & (model_wrong | low_conf)
    ext_y = np.where(should_defer, DEFER, ytr)

    n_defer = should_defer.sum()
    if n_defer < 5:
        base2 = LogisticRegression(C=1.0, max_iter=2000, random_state=42)
        base2.fit(Xtr_s, ytr)
        mp = base2.predict(Xte_s)
        return dict(team_acc=accuracy_score(yte, mp),
                    deferral_rate=0.0, defer_mask=np.zeros(len(yte), dtype=bool))

    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=ConvergenceWarning)
        warnings.filterwarnings('ignore', category=RuntimeWarning)
        ext = LogisticRegression(C=1.0, max_iter=3000, random_state=42)
        ext.fit(Xtr_s, ext_y)

    ep = ext.predict(Xte_s)
    eprob = ext.predict_proba(Xte_s)
    defer = (ep == DEFER)

    classes = ext.classes_
    cmask = classes != DEFER
    if cmask.sum() > 0:
        cp = eprob[:, cmask]
        cl = classes[cmask]
        mpred = cl[np.argmax(cp, axis=1)]
    else:
        mpred = np.zeros(len(Xte_s), dtype=int)

    team = np.where(defer, hte, mpred)
    return dict(team_acc=accuracy_score(yte, team),
                deferral_rate=defer.mean(), defer_mask=defer)
