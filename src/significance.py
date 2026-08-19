import numpy as np
from scipy import stats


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
