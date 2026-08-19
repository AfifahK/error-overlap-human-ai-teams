"""
Complementarity > Accuracy for Human-AI Team Selection

Usage:
    pip install scikit-learn pandas numpy matplotlib scipy
    python experiment.py                          # full run, all datasets
    python experiment.py --dataset heart          # single dataset
    python experiment.py --dataset all --n-splits 3  # fast smoke run

Outputs: outputs/fig1.png–fig4.png, outputs/results.csv, outputs/significance_tests.txt, outputs/fairness_analysis.txt
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

from datasets import load_heart, load_german, load_breast, refresh_data
from models import make_human, train_zoo
from metrics import compute_metrics
from deferral import thresh_defer, ms_defer
from significance import run_significance_tests
from plotting import plot_figures

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')

np.random.seed(42)


# ============================================================
# CV LOOPS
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
# MAIN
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

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    R.to_csv(os.path.join(OUTPUT_DIR, 'results.csv'), index=False)
    print("\nSaved outputs/results.csv")

    # ---- Statistical tests ----
    print("\n" + "="*60 + "\nSTATISTICAL SIGNIFICANCE TESTS\n" + "="*60)

    report = []
    report.append("STATISTICAL SIGNIFICANCE REPORT")
    report.append(f"{args.n_splits}-fold stratified CV, seed=42")
    report.append(f"Tests: Wilcoxon signed-rank, paired t-test, Nadeau-Bengio corrected t-test")

    run_significance_tests(R, report)

    report_text = '\n'.join(report)
    print(report_text)

    with open(os.path.join(OUTPUT_DIR, 'significance_tests.txt'), 'w') as f:
        f.write(report_text)
    print("\nSaved outputs/significance_tests.txt")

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

        with open(os.path.join(OUTPUT_DIR, 'fairness_analysis.txt'), 'w') as f:
            f.write(fair_text)
        print("\nSaved outputs/fairness_analysis.txt")

    print("\n" + "="*60)
    print("ALL DONE. Output files:")
    print("  outputs/results.csv              - raw per-fold metrics")
    print("  outputs/significance_tests.txt   - full statistical report")
    if 'german' in selected:
        print("  outputs/fairness_analysis.txt    - group deferral rates")
    print("  outputs/fig1.png - fig4.png      - figures")
    print("="*60)


if __name__ == '__main__':
    main()
