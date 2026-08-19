import warnings

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import cross_val_predict
from sklearn.exceptions import ConvergenceWarning


def make_human(X_train, y_train, X_test, feature_names, human_feats,
               noise=0.08, C=0.3):
    idx = [feature_names.index(f) for f in human_feats if f in feature_names]
    if len(idx) == 0:
        idx = list(range(min(5, X_train.shape[1])))

    sc = StandardScaler()
    Xh_tr = sc.fit_transform(X_train[:, idx])
    Xh_te = sc.transform(X_test[:, idx])

    h = LogisticRegression(C=C, random_state=42, max_iter=1000)
    h.fit(Xh_tr, y_train)

    probs = h.predict_proba(Xh_te)
    probs += np.random.normal(0, noise, probs.shape)
    probs = np.clip(probs, 0.01, 0.99)
    probs /= probs.sum(axis=1, keepdims=True)
    return np.argmax(probs, axis=1)


def train_zoo(X_train, y_train, X_test):
    sc = StandardScaler()
    Xtr = sc.fit_transform(X_train)
    Xte = sc.transform(X_test)

    specs = {
        'Logistic (L2)': LogisticRegression(C=1.0, penalty='l2', random_state=42, max_iter=1000),
        'Logistic (L1)': LogisticRegression(C=0.3, penalty='l1', solver='saga', random_state=42, max_iter=2000),
        'Random Forest': RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42),
        'k-NN': KNeighborsClassifier(n_neighbors=15),
    }

    out = {}
    for name, mdl in specs.items():
        # Suppress ConvergenceWarnings and numpy RuntimeWarnings during
        # L1/saga fits — saga may not fully converge within max_iter on
        # small folds, and intermediate matmul operations can overflow,
        # but partial convergence is acceptable for probability estimates.
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=ConvergenceWarning)
            warnings.filterwarnings('ignore', category=RuntimeWarning)
            try:
                cv_probs_tr = cross_val_predict(mdl, Xtr, y_train, cv=3, method='predict_proba')
            except ValueError:
                # Some estimators (e.g. KNN) may fail predict_proba in
                # cross_val_predict if a fold has unseen classes. Fall back
                # to calibrated probabilities, which changes from out-of-fold
                # to in-sample estimates for training-side deferral features.
                cal_cv = CalibratedClassifierCV(mdl, cv=3, method='isotonic')
                cal_cv.fit(Xtr, y_train)
                cv_probs_tr = cal_cv.predict_proba(Xtr)
                print(f"    Note: {name} fell back to calibrated in-sample probabilities for deferral features")

        cv_preds_tr = np.argmax(cv_probs_tr, axis=1)
        cv_conf_tr = np.max(cv_probs_tr, axis=1)

        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=ConvergenceWarning)
            warnings.filterwarnings('ignore', category=RuntimeWarning)
            cal = CalibratedClassifierCV(mdl, cv=3, method='isotonic')
            cal.fit(Xtr, y_train)
        preds = cal.predict(Xte)
        probs = cal.predict_proba(Xte)

        out[name] = dict(
            preds=preds,
            probs=probs,
            conf=np.max(probs, axis=1),
            cv_preds_train=cv_preds_tr,
            cv_conf_train=cv_conf_tr
        )
    return out
