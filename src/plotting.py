import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'outputs')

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
    plt.tight_layout(); plt.savefig(os.path.join(OUTPUT_DIR, 'fig1.png'), dpi=300, bbox_inches='tight'); plt.close()
    print("Saved outputs/fig1.png")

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
    plt.tight_layout(); plt.savefig(os.path.join(OUTPUT_DIR, 'fig2.png'), dpi=300, bbox_inches='tight'); plt.close()
    print("Saved outputs/fig2.png")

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
    plt.tight_layout(); plt.savefig(os.path.join(OUTPUT_DIR, 'fig3.png'), dpi=300, bbox_inches='tight'); plt.close()
    print("Saved outputs/fig3.png")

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
    plt.tight_layout(); plt.savefig(os.path.join(OUTPUT_DIR, 'fig4.png'), dpi=300, bbox_inches='tight'); plt.close()
    print("Saved outputs/fig4.png")
