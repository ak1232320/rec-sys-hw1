"""Figure 1: lambda curves (tune vs test cutoffs), relative to the popularity fill.

Reads outputs/main/main_metrics.json; writes report/fig_lambda.png. Run with Python 3.12
(matplotlib). Palette: validated categorical slots 1-3 (blue, orange, aqua; the contrast warning
is relieved by direct labels and by the tables in the report); the ablation is a neutral dashed line.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
M = json.loads((HERE.parent / 'outputs' / 'main' / 'main_metrics.json').read_text(encoding='utf-8'))
SERIES = [('llm', 'LLM (Qwen3-Emb.)', '#257de0', '-'), ('e5', 'mE5 (non-LLM)', '#f47230', '-'),
          ('tfidf', 'TF-IDF', '#00b894', '-'), ('shuffled', 'LLM, shuffled', '#666666', (0, (4, 2)))]
if 'para' in M['lambda_curves_all_warm_macro']:
    SERIES.insert(3, ('para', 'LLM-Rec view', '#6a4ce2', '-'))
TEXT, GRID = '#191919', '#e6e6e6'


def main():
    lam = M['lambdas']
    curves = M['lambda_curves_all_warm_macro']
    per = M['splits']
    star = M['lambda_star']
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times'],
                         'font.size': 8, 'axes.edgecolor': '#999999', 'axes.labelcolor': TEXT,
                         'xtick.color': '#666666', 'ytick.color': '#666666'})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3))
    for ax, split, title in ((axes[0], 'tune', 'Tune cutoffs (2020-09 … 2021-03): λ chosen here'),
                             (axes[1], 'test', 'Test cutoffs (2021-06 … 2022-09): λ fixed')):
        base = per[split]['macro']['pop_fill']['all_warm']
        ax.axhline(0, color='#999999', lw=0.8, zorder=1)
        ax.text(0.00015, 0, 'popularity fill', va='bottom', fontsize=6.5, color='#666666')
        for key, label, color, style in SERIES:
            if key not in curves:
                continue
            y = [100 * (v / base - 1) for v in curves[key][split]]
            ax.plot(lam, y, color=color, lw=1.4, ls=style, zorder=3)
            k = lam.index(star['shuffled_blend' if key == 'shuffled' else f'{key}_blend'])
            ax.plot([lam[k]], [y[k]], 'o', ms=5.5, color=color, mec='white', mew=1.2, zorder=4)
            if split == 'test':
                if key == 'para':                     # lies on the TF-IDF line: one shared label
                    continue
                text = 'TF-IDF ≈ LLM-Rec view' if key == 'tfidf' and 'para' in curves else label
                ax.annotate(text, (lam[1], y[1]), xytext=(0, 3), textcoords='offset points',
                            fontsize=6.5, color=TEXT, va='bottom')
        ax.set_xscale('symlog', linthresh=0.002)
        ax.set_xlim(0, 5)
        ax.set_xticks([0, 0.01, 0.1, 1, 5])
        ax.set_xticklabels(['0', '0.01', '0.1', '1', '5'])
        ax.set_xlabel('λ (weight of log(1 + buyers))')
        ax.set_title(title, fontsize=8, color=TEXT)
        ax.grid(axis='y', color=GRID, lw=0.6)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel('nDCG@10, all warm users:\n% change vs popularity fill')
    handles = [plt.Line2D([], [], color=c, ls=s, lw=1.4, label=l) for k, l, c, s in SERIES if k in curves]
    handles.append(plt.Line2D([], [], marker='o', color='#666666', ls='', ms=5, label='λ* chosen on tune'))
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, -0.03))
    axes[1].set_ylabel('(own scale)', fontsize=7, color='#666666')
    fig.subplots_adjust(left=0.1, right=0.98, top=0.88, bottom=0.3, wspace=0.18)
    fig.savefig(HERE / 'fig_lambda.png', dpi=220)
    print('saved', HERE / 'fig_lambda.png')


if __name__ == '__main__':
    main()
