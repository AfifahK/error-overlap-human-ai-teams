"""
Complementarity > Accuracy for Human-AI Team Selection

Across three binary classification tasks, this experiment shows that
model-human error overlap predicts human-AI team accuracy better than
standalone model accuracy. Under learned deferral, the least accurate
model in the pool can form the strongest team.

Usage:
    pip install scikit-learn pandas numpy matplotlib scipy
    python experiment.py                          # full run, all datasets
    python experiment.py --dataset heart          # single dataset
    python experiment.py --dataset all --n-splits 3  # fast smoke run

Outputs: fig1.png–fig4.png, results.csv, significance_tests.txt, fairness_analysis.txt
"""

import argparse
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import ConvergenceWarning
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

np.random.seed(42)

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')

# ============================================================
# 1. DATASETS
# ============================================================

def load_heart():
    path = os.path.join(DATA_DIR, 'heart.csv')
    cols = ['age','sex','cp','trestbps','chol','fbs','restecg',
            'thalach','exang','oldpeak','slope','ca','thal','target']
    df = pd.read_csv(path, names=cols, na_values='?')

    df = df.dropna()
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.dropna()
    df['target'] = (df['target'] > 0).astype(int)
    features = [c for c in df.columns if c != 'target']
    print(f"  Heart Disease: {df.shape[0]} samples, {len(features)} features, prevalence={df['target'].mean():.2f}")
    return df, features, 'target'


def load_german():
    path = os.path.join(DATA_DIR, 'german.data')
    cols = ['status','duration','history','purpose','amount','savings',
            'employment','installment_rate','personal','other_debtors',
            'residence','property','age','other_plans','housing',
            'existing_credits','job','dependents','telephone',
            'foreign_worker','target']
    df = pd.read_csv(path, sep=' ', names=cols)

    t = df['target'].values
    if hasattr(t[0], 'lower'):
        df['target'] = df['target'].apply(lambda x: 1 if str(x).lower()=='bad' else 0)
    else:
        t = t.astype(int)
        if set(t) <= {1,2}:
            df['target'] = (t == 2).astype(int)

    for c in df.select_dtypes(include='object').columns:
        if c != 'target':
            df[c] = LabelEncoder().fit_transform(df[c].astype(str))

    feature_cols = [c for c in df.columns if c != 'target']
    df = df.dropna()
    print(f"  German Credit: {df.shape[0]} samples, {len(feature_cols)} features, default rate={df['target'].mean():.2f}")
    return df, feature_cols, 'target'


def load_breast():
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = 1 - data.target
    features = list(data.feature_names)
    print(f"  Breast Cancer: {df.shape[0]} samples, {len(features)} features, malignant rate={df['target'].mean():.2f}")
    return df, features, 'target'


def refresh_data():
    """Download datasets from UCI and save to data/."""
    os.makedirs(DATA_DIR, exist_ok=True)

    import urllib.request

    heart_url = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
                 "heart-disease/processed.cleveland.data")
    heart_path = os.path.join(DATA_DIR, 'heart.csv')
    print(f"  Downloading Heart Disease -> {heart_path}")
    urllib.request.urlretrieve(heart_url, heart_path)

    german_url = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
                  "statlog/german/german.data")
    german_path = os.path.join(DATA_DIR, 'german.data')
    print(f"  Downloading German Credit -> {german_path}")
    urllib.request.urlretrieve(german_url, german_path)

    print("  Done.")


# ============================================================
# HUMAN
# ============================================================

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


# ============================================================
# MODEL ZOO
# ============================================================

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

# ============================================================
# 4. METRICS
# ============================================================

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


# ============================================================
# 5. DEFERRAL
# ============================================================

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


# ============================================================
# 6. STATISTICAL TESTS
# ============================================================

def nadeau_bengio_corrected_ttest(diffs, n_train, n_test):
    """
    Corrected paired t-test for repeated cross-validation.
    Nadeau & Bengio (2003). Accounts for non-independence of folds.
    """
    k = len(diffs)
    mean_diff = np.mean(diffs)
    var_diff = np.var(diffs, ddof=1)

    corrected_var = var_diff * (1/k + n_test/n_train)

    if corrected_var <= 0:
        return mean_diff, 1.0

    t_stat = mean_diff / np.sqrt(corrected_var)
    p_value = 2 * stats.t.sf(np.abs(t_stat), df=k-1)
    return t_stat, p_value


def run_significance_tests(R, report_lines):
    """
    For each dataset, compare best-by-accuracy vs best-by-learned-deferral
    and run all pairwise tests.
    """
    for ds in ['Heart Disease', 'German Credit', 'Breast Cancer']:
        sub = R[R['dataset'] == ds]
        if sub.empty:
            continue
        report_lines.append(f"\n{'='*70}")
        report_lines.append(f"  STATISTICAL SIGNIFICANCE: {ds}")
        report_lines.append(f"{'='*70}")

        means = sub.groupby('model').agg(
            standalone=('model_acc', 'mean'),
            learned=('ms_acc', 'mean'),
            oracle=('oracle_acc', 'mean'),
            overlap=('error_overlap', 'mean'),
        )
        best_acc_model = means['standalone'].idxmax()
        best_team_model = means['learned'].idxmax()

        report_lines.append(f"\n  Best by standalone accuracy:    {best_acc_model} ({means.loc[best_acc_model, 'standalone']:.3f})")
        report_lines.append(f"  Best by learned deferral team:  {best_team_model} ({means.loc[best_team_model, 'learned']:.3f})")

        # Per-model mean +/- std
        report_lines.append(f"\n  Per-model mean +/- std ({sub['fold'].nunique()}-fold CV):")
        report_lines.append(f"  {'Model':<22s} {'Standalone':>16s} {'Overlap':>16s} {'Oracle Team':>16s} {'Thresh Team':>16s} {'Learned Team':>16s}")
        report_lines.append(f"  {'-'*22} {'-'*16} {'-'*16} {'-'*16} {'-'*16} {'-'*16}")

        for model_name in means.sort_values('standalone', ascending=False).index:
            msub = sub[sub['model'] == model_name]
            sa_m, sa_s = msub['model_acc'].mean(), msub['model_acc'].std()
            ov_m, ov_s = msub['error_overlap'].mean(), msub['error_overlap'].std()
            or_m, or_s = msub['oracle_acc'].mean(), msub['oracle_acc'].std()
            th_m, th_s = msub['thresh_acc'].mean(), msub['thresh_acc'].std()
            lr_m, lr_s = msub['ms_acc'].mean(), msub['ms_acc'].std()
            report_lines.append(
                f"  {model_name:<22s} "
                f"{sa_m:.3f}+/-{sa_s:.3f}  "
                f"{ov_m:.3f}+/-{ov_s:.3f}  "
                f"{or_m:.3f}+/-{or_s:.3f}  "
                f"{th_m:.3f}+/-{th_s:.3f}  "
                f"{lr_m:.3f}+/-{lr_s:.3f}"
            )

        # Key comparison
        if best_acc_model != best_team_model:
            report_lines.append(f"\n  KEY COMPARISON: {best_acc_model} (best acc) vs {best_team_model} (best team)")

            folds = sorted(sub['fold'].unique())
            diffs = []
            acc_vals = []
            comp_vals = []
            for fold in folds:
                av = sub[(sub['model'] == best_acc_model) & (sub['fold'] == fold)]['ms_acc'].values[0]
                cv = sub[(sub['model'] == best_team_model) & (sub['fold'] == fold)]['ms_acc'].values[0]
                diffs.append(cv - av)
                acc_vals.append(av)
                comp_vals.append(cv)

            diffs = np.array(diffs)
            acc_vals = np.array(acc_vals)
            comp_vals = np.array(comp_vals)

            report_lines.append(f"    Per-fold diffs (best_team - best_acc): {np.array2string(diffs, precision=4, suppress_small=True)}")
            report_lines.append(f"    Mean difference: {diffs.mean():.4f} ({diffs.mean()*100:.2f} pp)")
            report_lines.append(f"    Std of differences: {diffs.std(ddof=1):.4f}")
            report_lines.append(f"    Folds best_team wins: {(diffs > 0).sum()}/{len(diffs)}")
            report_lines.append(f"    Folds best_acc wins:  {(diffs < 0).sum()}/{len(diffs)}")
            report_lines.append(f"    Ties: {(diffs == 0).sum()}/{len(diffs)}")

            # Wilcoxon
            nonzero_diffs = diffs[diffs != 0]
            if len(nonzero_diffs) >= 6:
                try:
                    w_stat, w_p = stats.wilcoxon(nonzero_diffs, alternative='two-sided')
                    report_lines.append(f"\n    Wilcoxon signed-rank test:")
                    report_lines.append(f"      W = {w_stat:.1f}, p = {w_p:.4f} {'***' if w_p<0.001 else '**' if w_p<0.01 else '*' if w_p<0.05 else '(n.s.)'}")
                except ValueError as e:
                    report_lines.append(f"\n    Wilcoxon: FAILED ({e})")
            else:
                report_lines.append(f"\n    Wilcoxon: too few non-zero diffs ({len(nonzero_diffs)}) for reliable test")

            # Standard paired t-test
            t_stat, t_p = stats.ttest_rel(comp_vals, acc_vals)
            report_lines.append(f"\n    Paired t-test (uncorrected):")
            report_lines.append(f"      t = {t_stat:.3f}, p = {t_p:.4f} {'***' if t_p<0.001 else '**' if t_p<0.01 else '*' if t_p<0.05 else '(n.s.)'}")

            # Nadeau-Bengio
            n_samples = {'Heart Disease': 297, 'German Credit': 1000, 'Breast Cancer': 569}
            n = n_samples.get(ds, 500)
            n_test = n // 10
            n_train = n - n_test

            nb_t, nb_p = nadeau_bengio_corrected_ttest(diffs, n_train, n_test)
            report_lines.append(f"\n    Nadeau-Bengio corrected paired t-test:")
            report_lines.append(f"      t = {nb_t:.3f}, p = {nb_p:.4f} {'***' if nb_p<0.001 else '**' if nb_p<0.01 else '*' if nb_p<0.05 else '(n.s.)'}")
            report_lines.append(f"      (n_train={n_train}, n_test={n_test})")
        else:
            report_lines.append(f"\n  Best-by-accuracy and best-by-team are THE SAME model. No rank flip.")

        # All pairwise
        report_lines.append(f"\n  ALL PAIRWISE (learned deferral team acc, Wilcoxon):")
        models = sorted(means.index, key=lambda m: -means.loc[m, 'learned'])
        report_lines.append(f"  {'Model A':<22s} {'Model B':<22s} {'Mean Diff':>10s} {'W-stat':>8s} {'p-val':>8s} {'Sig':>5s}")
        report_lines.append(f"  {'-'*22} {'-'*22} {'-'*10} {'-'*8} {'-'*8} {'-'*5}")

        for i in range(len(models)):
            for j in range(i+1, len(models)):
                mA, mB = models[i], models[j]
                folds = sorted(sub['fold'].unique())
                dp = []
                for fold in folds:
                    vA = sub[(sub['model'] == mA) & (sub['fold'] == fold)]['ms_acc'].values[0]
                    vB = sub[(sub['model'] == mB) & (sub['fold'] == fold)]['ms_acc'].values[0]
                    dp.append(vA - vB)
                dp = np.array(dp)
                md = dp.mean()

                nz = dp[dp != 0]
                if len(nz) >= 6:
                    try:
                        ws, wp = stats.wilcoxon(nz, alternative='two-sided')
                        sig = '***' if wp<0.001 else '**' if wp<0.01 else '*' if wp<0.05 else ''
                        report_lines.append(f"  {mA:<22s} {mB:<22s} {md:>+10.4f} {ws:>8.1f} {wp:>8.4f} {sig:>5s}")
                    except ValueError:
                        report_lines.append(f"  {mA:<22s} {mB:<22s} {md:>+10.4f} {'--':>8s} {'--':>8s} {'':>5s}")
                else:
                    report_lines.append(f"  {mA:<22s} {mB:<22s} {md:>+10.4f} {'<6nz':>8s} {'n/a':>8s} {'':>5s}")

        # Correlation
        report_lines.append(f"\n  CORRELATION: overlap vs oracle team gain (n=5, low power)")
        overlaps = means['overlap'].values
        best_indiv = np.maximum(means['standalone'].values, sub.groupby('model')['human_acc'].mean().reindex(means.index).values)
        gains = means['oracle'].values - best_indiv
        if len(overlaps) >= 3:
            r_val, r_p = stats.pearsonr(overlaps, gains)
            rho, rho_p = stats.spearmanr(overlaps, gains)
            report_lines.append(f"    Pearson r = {r_val:.3f}, p = {r_p:.4f}")
            report_lines.append(f"    Spearman rho = {rho:.3f}, p = {rho_p:.4f}")


# ============================================================
# 7. MAIN LOOP
# ============================================================

def run(df, feats, tgt, hfeats, name, n_splits=10):
    X = df[feats].values.astype(float)
    y = df[tgt].values.astype(int)
    for j in range(X.shape[1]):
        m = np.isnan(X[:,j])
        if m.any(): X[m,j] = np.nanmean(X[:,j])

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    rows = []
    thresh_curves = {}

    for fold, (tri, tei) in enumerate(skf.split(X, y), 1):
        Xtr, Xte = X[tri], X[tei]
        ytr, yte = y[tri], y[tei]

        zoo = train_zoo(Xtr, ytr, Xte)
        hte = make_human(Xtr, ytr, Xte, feats, hfeats)
        htr = make_human(Xtr, ytr, Xtr, feats, hfeats)

        for mname, md in zoo.items():
            r = compute_metrics(md['preds'], hte, yte)
            r['model'] = mname; r['fold'] = fold; r['dataset'] = name

            tc = thresh_defer(md['probs'], md['preds'], hte, yte)
            if len(tc) > 0:
                best = tc.loc[tc['team_acc'].idxmax()]
                r['thresh_acc'] = best['team_acc']
                r['thresh_defer'] = best['deferral_rate']
            else:
                r['thresh_acc'] = r['model_acc']; r['thresh_defer'] = 0
            thresh_curves[(mname, fold)] = tc

            ms = ms_defer(Xtr, ytr, htr, Xte, yte, hte,
                         md['cv_preds_train'], md['cv_conf_train'])
            r['ms_acc'] = ms['team_acc']
            r['ms_defer'] = ms['deferral_rate']

            rows.append(r)

    return pd.DataFrame(rows), thresh_curves


# ============================================================
# 8. FAIRNESS
# ============================================================

def run_fairness(df, feats, tgt, hfeats, group_col, n_splits=10):
    X = df[feats].values.astype(float)
    y = df[tgt].values.astype(int)
    group = df[group_col].values
    for j in range(X.shape[1]):
        m = np.isnan(X[:,j])
        if m.any(): X[m,j] = np.nanmean(X[:,j])

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    rows = []

    for fold, (tri, tei) in enumerate(skf.split(X, y), 1):
        Xtr, Xte = X[tri], X[tei]
        ytr, yte = y[tri], y[tei]
        g_te = group[tei]

        zoo = train_zoo(Xtr, ytr, Xte)
        hte = make_human(Xtr, ytr, Xte, feats, hfeats)
        htr = make_human(Xtr, ytr, Xtr, feats, hfeats)

        for mname, md in zoo.items():
            tc = thresh_defer(md['probs'], md['preds'], hte, yte)
            if len(tc) > 0:
                best_tau = tc.loc[tc['team_acc'].idxmax(), 'tau']
                thresh_defer_mask = md['conf'] < best_tau
            else:
                thresh_defer_mask = np.zeros(len(yte), dtype=bool)

            ms = ms_defer(Xtr, ytr, htr, Xte, yte, hte,
                         md['cv_preds_train'], md['cv_conf_train'])
            learned_defer_mask = ms['defer_mask']

            for gval in np.unique(g_te):
                gmask = (g_te == gval)
                rows.append(dict(
                    model=mname, fold=fold, group=gval,
                    group_size=gmask.sum(),
                    thresh_defer_rate=thresh_defer_mask[gmask].mean(),
                    learned_defer_rate=learned_defer_mask[gmask].mean(),
                    group_acc_model=accuracy_score(yte[gmask], md['preds'][gmask]),
                    group_acc_human=accuracy_score(yte[gmask], hte[gmask]),
                ))

    return pd.DataFrame(rows)


# ============================================================
# 9. PLOTTING
# ============================================================

COL = {'Logistic (L2)':'#e41a1c', 'Logistic (L1)':'#377eb8',
       'Random Forest':'#4daf4a', 'Gradient Boosting':'#984ea3', 'k-NN':'#ff7f00'}
MRK = {'Logistic (L2)':'o', 'Logistic (L1)':'s',
       'Random Forest':'^', 'Gradient Boosting':'D', 'k-NN':'v'}


def plot_figures(R, TC, datasets):
    # ---- FIGURE 1 ----
    fig, axes = plt.subplots(1, len(datasets), figsize=(14, 4.2))
    if len(datasets) == 1:
        axes = [axes]
    for i, ds in enumerate(datasets):
        ax = axes[i]
        sub = R[R['dataset']==ds]
        g = sub.groupby('model').agg(
            ma=('model_acc','mean'), mas=('model_acc','std'),
            ta=('ms_acc','mean'), tas=('ms_acc','std'),
            oa=('oracle_acc','mean'), ha=('human_acc','mean'))

        for mn in g.index:
            ax.errorbar(g.loc[mn,'ma'], g.loc[mn,'ta'],
                        xerr=g.loc[mn,'mas'], yerr=g.loc[mn,'tas'],
                        fmt=MRK.get(mn,'o'), color=COL.get(mn,'gray'),
                        ms=9, capsize=3, label=mn,
                        markeredgecolor='white', markeredgewidth=.5, zorder=5)
            ax.plot(g.loc[mn,'ma'], g.loc[mn,'oa'], MRK.get(mn,'o'),
                    color=COL.get(mn,'gray'), ms=9, alpha=.25, zorder=4)

        lo = min(ax.get_xlim()[0], ax.get_ylim()[0]) - .01
        hi = max(ax.get_xlim()[1], ax.get_ylim()[1]) + .01
        ax.plot([lo,hi],[lo,hi],'k--',alpha=.25,lw=1)
        ax.set_xlim(lo,hi); ax.set_ylim(lo,hi)

        ha = g['ha'].iloc[0]
        ax.axhline(ha, color='gray', ls=':', alpha=.4, lw=1)
        ax.text(lo+.005, ha+.005, 'Human alone', fontsize=6.5, color='gray')
        ax.set_xlabel('Standalone Model Accuracy')
        ax.set_ylabel('Team Accuracy (Learned Deferral)')
        ax.set_title(ds, fontweight='bold')
        if i==0: ax.legend(fontsize=6.5, loc='lower right')

    plt.suptitle('Standalone Accuracy vs Team Accuracy\n(opaque = learned deferral, transparent = oracle)',
                 fontsize=10, y=1.04)
    plt.tight_layout(); plt.savefig('fig1.png', dpi=300, bbox_inches='tight'); plt.close()
    print("Saved fig1.png")

    # ---- FIGURE 2 ----
    fig, axes = plt.subplots(1, len(datasets), figsize=(14, 4.2))
    if len(datasets) == 1:
        axes = [axes]
    for i, ds in enumerate(datasets):
        ax = axes[i]
        sub = R[R['dataset']==ds]
        g = sub.groupby('model').agg(
            ma=('model_acc','mean'), ha=('human_acc','mean'),
            oa=('oracle_acc','mean'), ov=('error_overlap','mean'))

        xs, ys = [], []
        for mn in g.index:
            x = g.loc[mn,'ov']
            y = g.loc[mn,'oa'] - max(g.loc[mn,'ma'], g.loc[mn,'ha'])
            ax.scatter(x, y, c=COL.get(mn,'gray'), marker=MRK.get(mn,'o'),
                       s=110, label=mn, edgecolors='white', lw=.5, zorder=5)
            xs.append(x); ys.append(y)

        if len(xs)>=2:
            z = np.polyfit(xs, ys, 1)
            xl = np.linspace(min(xs)-.03, max(xs)+.03, 50)
            ax.plot(xl, np.polyval(z, xl), 'k--', alpha=.3, lw=1)
            r = np.corrcoef(xs, ys)[0,1]
            ax.text(.05,.95, f'r = {r:.2f}', transform=ax.transAxes, fontsize=9, va='top')

        ax.axhline(0, color='gray', ls=':', alpha=.3)
        ax.set_xlabel('Error Overlap')
        ax.set_ylabel('Team Gain over Best Individual')
        ax.set_title(ds, fontweight='bold')
        if i==0: ax.legend(fontsize=6.5)

    plt.suptitle('Error Overlap vs Collaboration Benefit (Oracle Deferral)',
                 fontsize=10, y=1.04)
    plt.tight_layout(); plt.savefig('fig2.png', dpi=300, bbox_inches='tight'); plt.close()
    print("Saved fig2.png")

    # ---- FIGURE 3 ----
    fig, axes = plt.subplots(1, len(datasets), figsize=(14, 4.2))
    if len(datasets) == 1:
        axes = [axes]
    for i, ds in enumerate(datasets):
        ax = axes[i]
        sub = R[R['dataset']==ds]
        g = sub.groupby('model')['ms_acc'].mean()

        for mn in g.index:
            key = (mn, 1)
            if key in TC:
                tc = TC[key]
                if len(tc) > 0:
                    ax.plot(tc['coverage'], tc['sel_risk'],
                            color=COL.get(mn,'gray'), lw=2,
                            label=f"{mn} (team={g[mn]:.1%})")

        ax.set_xlabel('Coverage'); ax.set_ylabel('Selective Risk')
        ax.set_title(ds, fontweight='bold'); ax.set_xlim(0, 1.05)
        ax.legend(fontsize=5.5, loc='upper left')

    plt.suptitle('Risk-Coverage Curves (Similar Curves Can Yield Different Team Performance)',
                 fontsize=10, y=1.04)
    plt.tight_layout(); plt.savefig('fig3.png', dpi=300, bbox_inches='tight'); plt.close()
    print("Saved fig3.png")

    # ---- FIGURE 4 ----
    fig, axes = plt.subplots(1, len(datasets), figsize=(14, 4.5))
    if len(datasets) == 1:
        axes = [axes]
    for i, ds in enumerate(datasets):
        ax = axes[i]
        sub = R[R['dataset']==ds]
        g = sub.groupby('model').agg(
            ma=('model_acc','mean'), ta=('thresh_acc','mean'),
            ms=('ms_acc','mean'), oa=('oracle_acc','mean'),
            ha=('human_acc','mean')).sort_values('ma')

        names = g.index.tolist()
        x = np.arange(len(names))
        w = .18
        ax.barh(x-1.5*w, g['ma'], w, label='Model alone', color='#bdbdbd', ec='white')
        ax.barh(x-.5*w, g['ta'], w, label='Threshold', color='#74a9cf', ec='white')
        ax.barh(x+.5*w, g['ms'], w, label='Learned', color='#0570b0', ec='white')
        ax.barh(x+1.5*w, g['oa'], w, label='Oracle', color='#023858', ec='white', alpha=.6)

        ha = g['ha'].iloc[0]
        ax.axvline(ha, color='red', ls='--', alpha=.4, lw=1)
        ax.text(ha+.003, len(names)-.3, 'Human', fontsize=6.5, color='red')

        ax.set_yticks(x); ax.set_yticklabels(names, fontsize=7.5)
        ax.set_xlabel('Accuracy'); ax.set_title(ds, fontweight='bold')
        if i==len(datasets)-1: ax.legend(fontsize=6.5, loc='lower right')

    plt.suptitle('Standalone vs Team Accuracy Across Deferral Strategies',
                 fontsize=10, y=1.04)
    plt.tight_layout(); plt.savefig('fig4.png', dpi=300, bbox_inches='tight'); plt.close()
    print("Saved fig4.png")


# ============================================================
# 10. MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Error overlap in human-AI complementarity experiment")
    parser.add_argument('--dataset', default='all',
                        choices=['heart', 'german', 'breast', 'all'],
                        help='Which dataset to run (default: all)')
    parser.add_argument('--n-splits', type=int, default=10,
                        help='Number of CV folds (default: 10)')
    parser.add_argument('--refresh-data', action='store_true',
                        help='Re-download datasets from UCI to data/')
    args = parser.parse_args()

    if args.refresh_data:
        print("Refreshing datasets...")
        refresh_data()
        if args.dataset == 'all' and args.n_splits == 10:
            return

    heart_human  = ['age','cp','exang','oldpeak','ca']
    german_human = ['duration','amount','employment','age','housing']
    breast_human = ['mean radius','mean texture','mean smoothness',
                    'mean compactness','worst radius']

    dataset_configs = {
        'heart':  ('Heart Disease', load_heart, heart_human),
        'german': ('German Credit', load_german, german_human),
        'breast': ('Breast Cancer', load_breast, breast_human),
    }

    if args.dataset == 'all':
        selected = ['heart', 'german', 'breast']
    else:
        selected = [args.dataset]

    print("="*60)
    print("LOADING DATASETS")
    print("="*60)

    loaded = {}
    for key in selected:
        name, loader, hfeats = dataset_configs[key]
        df, feats, tgt = loader()
        loaded[key] = (df, feats, tgt, hfeats, name)

    print("\n" + "="*60 + "\nRUNNING EXPERIMENTS\n" + "="*60)

    all_results = []
    all_tc = {}
    dataset_names = []

    for key in selected:
        df, feats, tgt, hfeats, name = loaded[key]
        print(f"\n--- {name} ---")
        r, tc = run(df, feats, tgt, hfeats, name, n_splits=args.n_splits)
        all_results.append(r)
        all_tc.update(tc)
        dataset_names.append(name)

    R = pd.concat(all_results, ignore_index=True)
    TC = all_tc

    # ---- Results table ----
    print("\n" + "="*60 + f"\nRESULTS (mean +/- std, {args.n_splits}-fold CV)\n" + "="*60)

    for ds in dataset_names:
        sub = R[R['dataset']==ds]
        g = sub.groupby('model').agg(
            model_acc=('model_acc','mean'), model_std=('model_acc','std'),
            overlap=('error_overlap','mean'), overlap_std=('error_overlap','std'),
            comp_gap=('comp_gap','mean'),
            oracle=('oracle_acc','mean'), oracle_std=('oracle_acc','std'),
            thresh=('thresh_acc','mean'), thresh_std=('thresh_acc','std'),
            ms=('ms_acc','mean'), ms_std=('ms_acc','std'),
            ms_def=('ms_defer','mean'),
            human=('human_acc','mean'),
        ).sort_values('model_acc', ascending=False)

        g['acc_rank'] = range(1, len(g)+1)
        g['ms_rank'] = g['ms'].rank(ascending=False).astype(int)

        print(f"\n{'='*115}")
        print(f"  {ds}  |  Human accuracy: {g['human'].iloc[0]:.3f}")
        print(f"{'='*115}")
        header = f"  {'Model':<20s} {'Acc':>12s} {'Overlap':>12s} {'Gap':>6s} {'Oracle':>12s} {'Thresh':>12s} {'Learned':>12s} {'Def%':>5s} {'AR':>3s} {'LR':>3s}"
        print(header)
        print(f"  {'-'*20} {'-'*12} {'-'*12} {'-'*6} {'-'*12} {'-'*12} {'-'*12} {'-'*5} {'-'*3} {'-'*3}")
        for mn in g.index:
            r = g.loc[mn]
            print(f"  {mn:<20s} "
                  f"{r['model_acc']:.3f}+/-{r['model_std']:.3f} "
                  f"{r['overlap']:.3f}+/-{r['overlap_std']:.3f} "
                  f"{r['comp_gap']:.3f} "
                  f"{r['oracle']:.3f}+/-{r['oracle_std']:.3f} "
                  f"{r['thresh']:.3f}+/-{r['thresh_std']:.3f} "
                  f"{r['ms']:.3f}+/-{r['ms_std']:.3f} "
                  f" {r['ms_def']:.0%} "
                  f" {int(r['acc_rank']):>2d} "
                  f" {int(r['ms_rank']):>2d}")

    R.to_csv('results.csv', index=False)
    print("\nSaved results.csv")

    # ---- Statistical tests ----
    print("\n" + "="*60 + "\nSTATISTICAL SIGNIFICANCE TESTS\n" + "="*60)

    report = []
    report.append("STATISTICAL SIGNIFICANCE REPORT")
    report.append(f"{args.n_splits}-fold stratified CV, seed=42")
    report.append(f"Tests: Wilcoxon signed-rank, paired t-test, Nadeau-Bengio corrected t-test")

    run_significance_tests(R, report)

    report_text = '\n'.join(report)
    print(report_text)

    with open('significance_tests.txt', 'w') as f:
        f.write(report_text)
    print("\nSaved significance_tests.txt")

    # ---- Figures ----
    plot_figures(R, TC, dataset_names)

    # ---- Fairness (only if German Credit is included) ----
    if 'german' in selected:
        print("\n" + "="*60)
        print("FAIRNESS ANALYSIS: German Credit")
        print("="*60)

        df, feats, tgt, hfeats, name = loaded['german']
        fairness_df = run_fairness(df, feats, tgt, hfeats, 'foreign_worker', n_splits=args.n_splits)

        fair_report = []
        fair_report.append("FAIRNESS ANALYSIS: German Credit by foreign_worker")
        fair_report.append("  foreign_worker=0: foreign worker (majority, ~96%)")
        fair_report.append("  foreign_worker=1: non-foreign worker (minority, ~4%)")
        fair_report.append("")

        fg = fairness_df.groupby(['model', 'group']).agg(
            thresh_defer=('thresh_defer_rate', 'mean'),
            learned_defer=('learned_defer_rate', 'mean'),
            model_acc=('group_acc_model', 'mean'),
            human_acc=('group_acc_human', 'mean'),
            size=('group_size', 'mean'),
        ).reset_index()

        fair_report.append(f"  {'Model':<22s} {'Group':>6s} {'Size':>5s} {'Thresh Def%':>11s} {'Learned Def%':>12s} {'Model Acc':>10s} {'Human Acc':>10s}")
        fair_report.append(f"  {'-'*22} {'-'*6} {'-'*5} {'-'*11} {'-'*12} {'-'*10} {'-'*10}")

        for model in sorted(fg['model'].unique()):
            for gval in sorted(fg['group'].unique()):
                r = fg[(fg['model']==model) & (fg['group']==gval)].iloc[0]
                glabel = 'foreign' if gval == 0 else 'non-for'
                fair_report.append(
                    f"  {model:<22s} {glabel:>6s} {r['size']:>5.0f} "
                    f"{r['thresh_defer']:>10.1%} {r['learned_defer']:>11.1%} "
                    f"{r['model_acc']:>9.3f} {r['human_acc']:>9.3f}")
            fair_report.append("")

        fair_report.append("  DEFERRAL RATE DISPARITY (non-foreign minus foreign):")
        fair_report.append(f"  {'Model':<22s} {'Thresh Gap':>11s} {'Learned Gap':>12s}")
        fair_report.append(f"  {'-'*22} {'-'*11} {'-'*12}")

        for model in sorted(fg['model'].unique()):
            foreign = fg[(fg['model']==model) & (fg['group']==0)].iloc[0]
            non_foreign = fg[(fg['model']==model) & (fg['group']==1)].iloc[0]
            t_gap = non_foreign['thresh_defer'] - foreign['thresh_defer']
            l_gap = non_foreign['learned_defer'] - foreign['learned_defer']
            fair_report.append(f"  {model:<22s} {t_gap:>+10.1%} {l_gap:>+11.1%}")

        fair_text = '\n'.join(fair_report)
        print(fair_text)

        with open('fairness_analysis.txt', 'w') as f:
            f.write(fair_text)
        print("\nSaved fairness_analysis.txt")

    print("\n" + "="*60)
    print("ALL DONE. Output files:")
    print("  results.csv              - raw per-fold metrics")
    print("  significance_tests.txt   - full statistical report")
    if 'german' in selected:
        print("  fairness_analysis.txt    - group deferral rates")
    print("  fig1.png - fig4.png      - figures")
    print("="*60)


if __name__ == '__main__':
    main()
