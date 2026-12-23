#!/usr/bin/env python3
"""Figures and a per-configuration summary table for the full run.

Reads the per-trial CSV from extract_trials.py and the likelihood summary from
likelihood_report.py. Trials are averaged first (the trial is the unit of
replication); error bars are 95 % percentile bootstrap intervals over the 30 trials.

    python scripts/plot_full_run.py results/full-energy/trials.csv \\
        --likelihood results/full-energy/report/likelihood.json --out docs/results
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Validated categorical slots 1-3 (all-pairs, light surface). Colour = quantization tier.
TIER_COLOR = {'BF16': '#257de0', '8-bit': '#f47230', '4-bit': '#00b894'}
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'
ENGINE_STYLE = {'llama_cpp': dict(ls='-', marker='o'), 'vllm': dict(ls='--', marker='s')}
ENGINE_NAME = {'llama_cpp': 'llama.cpp', 'vllm': 'vLLM'}
MODEL_NAME = {'qwen3.8-27b': 'Qwen3.8-27B (dense)', 'gemma-4-26b-a4b': 'Gemma 4 26B-A4B (MoE)',
              'nemotron-3.5-lightning-30b-a3b': 'Nemotron 3.5 30B-A3B (hybrid MoE)'}
MODELS = list(MODEL_NAME)
# Run separately (scripts/spark_run_gemma-4-12b.sh); labelled when its rows are plotted.
MODEL_NAME['gemma-4-12b'] = 'Gemma 4 12B (dense)'
SHORT = {'gguf-bf16': 'BF16', 'gguf-ud-q8_k_xl': 'Q8_K_XL', 'gguf-ud-q4_k_xl': 'Q4_K_XL',
         'unsloth-bf16': 'BF16', 'unsloth-fp8': 'FP8', 'unsloth-nvfp4': 'NVFP4', 'nvidia-nvfp4': 'NVFP4'}
TIER = {'BF16': 'BF16', 'Q8_K_XL': '8-bit', 'FP8': '8-bit', 'Q4_K_XL': '4-bit', 'NVFP4': '4-bit'}
CONC = [1, 2, 4, 8, 16]

from matplotlib.ticker import FuncFormatter, LogLocator  # noqa: E402


def plain_log(ax, axis='y'):
    a = ax.yaxis if axis == 'y' else ax.xaxis
    a.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    a.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    a.set_minor_formatter(FuncFormatter(lambda v, _: ''))


plt.rcParams.update({
    'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9, 'axes.edgecolor': GRID,
    'axes.labelcolor': TEXT, 'xtick.color': TEXT2, 'ytick.color': TEXT2, 'axes.grid': True,
    'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.spines.top': False, 'axes.spines.right': False,
    'lines.linewidth': 2, 'lines.markersize': 5, 'legend.frameon': False, 'figure.dpi': 150,
    'savefig.bbox': 'tight', 'text.color': TEXT,
})


def boot(values, n=2000, seed=0):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    rng = np.random.default_rng(seed)
    means = rng.choice(v, (n, len(v))).mean(axis=1)
    return v.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def summarise(d):
    d = d.copy()
    d['quant'] = d.label.map(SHORT)
    d['tier'] = d.quant.map(TIER)
    d['artifact'] = d.engine.map(ENGINE_NAME) + ' ' + d.quant
    d['j_per_answer'] = d.system_energy_j / d.requests
    d['system_w'] = d.system_energy_j / d.wall_s
    d['cut_frac'] = d.finish_length / d.requests
    metrics = ['output_tok_s', 'user_output_tok_s_mean', 'ttft_s_p95', 'latency_s_p95',
               'joules_per_output_token_system', 'joules_per_output_token', 'j_per_answer',
               'qa_exact_match', 'answer_tokens_mean', 'system_w', 'cut_frac',
               'server_idle_power_w_system', 'system_baseline_power_w_system']
    rows = []
    for key, x in d.groupby(['base_model', 'engine', 'label', 'concurrency']):
        r = dict(zip(['base_model', 'engine', 'label', 'concurrency'], key))
        r.update(quant=x.quant.iloc[0], tier=x.tier.iloc[0], artifact=x.artifact.iloc[0], trials=len(x),
                 imputed_energy_trials=int(x.energy_imputed.sum()))
        for m in metrics:
            r[m], r[m + '_lo'], r[m + '_hi'] = boot(x[m])
        r['joules_per_output_token_system_cv_pct'] = 100 * x.joules_per_output_token_system.std() / x.joules_per_output_token_system.mean()
        r['answer_tokens_cv_pct'] = 100 * x.answer_tokens_mean.std() / x.answer_tokens_mean.mean()
        rows.append(r)
    return d, pd.DataFrame(rows)


def artifacts(s, model):
    a = s[s.base_model == model][['engine', 'label', 'quant', 'tier', 'artifact']].drop_duplicates()
    order = {'BF16': 0, '8-bit': 1, '4-bit': 2}
    return a.assign(o=a.tier.map(order), e=a.engine.map({'llama_cpp': 0, 'vllm': 1})).sort_values(['e', 'o'])


def legend_handles():
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, lw=2, label=t) for t, c in TIER_COLOR.items()]
    h += [Line2D([], [], color=TEXT2, label=ENGINE_NAME[e], **ENGINE_STYLE[e]) for e in ENGINE_STYLE]
    return h


def conc_axis(ax):
    ax.set_xscale('log', base=2)
    ax.set_xticks(CONC)
    ax.set_xticklabels(CONC)
    ax.set_xlabel('Concurrent clients')
    ax.minorticks_off()


def lines_by_concurrency(s, metric, ylabel, title, path, logy=False, label_ends=True, note=None):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=logy)
    all_ends = []
    for ax, model in zip(axes, MODELS):
        ends = []
        for _, a in artifacts(s, model).iterrows():
            x = s[(s.base_model == model) & (s.engine == a.engine) & (s.label == a.label)].sort_values('concurrency')
            st = ENGINE_STYLE[a.engine]
            eb = ax.errorbar(x.concurrency, x[metric], yerr=[x[metric] - x[metric + '_lo'], x[metric + '_hi'] - x[metric]],
                             color=TIER_COLOR[a.tier], ls=st['ls'], marker=st['marker'], capsize=0, elinewidth=1,
                             markeredgecolor='white', markeredgewidth=1)
            for bar in eb[2]:
                bar.set_linestyle('-')
            ends.append((x[metric].iloc[-1], a.artifact))
        all_ends.append(ends)
        conc_axis(ax)
        if logy:
            ax.set_yscale('log')
            plain_log(ax)
        ax.set_title(MODEL_NAME[model], loc='left')
        ax.set_xlim(0.8, 40 if label_ends else 20)
    if label_ends:
        for ax, ends in zip(axes, all_ends):
            ax.autoscale_view()
        for ax, ends in zip(axes, all_ends):
            place_end_labels(ax, ends, logy)
    axes[0].set_ylabel(ylabel)
    fig.suptitle(title, x=0.01, ha='left', fontsize=11, fontweight='bold')
    fig.legend(handles=legend_handles(), loc='lower center', ncol=5, bbox_to_anchor=(0.5, -0.06))
    if note:
        fig.text(0.01, -0.1, note, fontsize=8, color=TEXT2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def place_end_labels(ax, ends, logy):
    """Direct labels at line ends, nudged apart so they do not overlap."""
    ends = sorted(ends)
    tr = np.log10 if logy else (lambda v: v)
    inv = (lambda v: 10 ** v) if logy else (lambda v: v)
    ys = [tr(v) for v, _ in ends]
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi)  # freeze, so the labels do not move the axis
    gap = (tr(hi) - tr(lo)) * 0.065
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    # Shift the stack down if it runs off the top.
    over = ys[-1] - (tr(hi) - gap * 0.3)
    if over > 0:
        ys = [y - over for y in ys]
        for i in range(len(ys) - 2, -1, -1):
            ys[i] = min(ys[i], ys[i + 1] - gap)
    for (v, name), y in zip(ends, ys):
        ax.annotate(name, (16, v), xytext=(19, inv(y)), textcoords='data', fontsize=7.5, color=TEXT,
                    va='center', arrowprops=dict(arrowstyle='-', color=GRID, lw=0.8))


def pareto(points, xmax=True):
    """Indices of configurations not dominated on (x: higher better, y: lower better)."""
    keep = []
    for i, (x, y) in enumerate(points):
        if not any((x2 >= x and y2 <= y) and (x2 > x or y2 < y) for j, (x2, y2) in enumerate(points) if j != i):
            keep.append(i)
    return keep


def pareto_figure(s, xmetric, xlabel, title, path, note):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
    frontier_rows = []
    for ax, model in zip(axes, MODELS):
        x = s[s.base_model == model].reset_index(drop=True)
        for _, r in x.iterrows():
            ax.plot(r[xmetric], r.joules_per_output_token_system, ls='none', marker=ENGINE_STYLE[r.engine]['marker'],
                    color=TIER_COLOR[r.tier], markersize=4 + r.concurrency ** 0.5 * 1.6,
                    markeredgecolor='white', markeredgewidth=1, alpha=0.9)
        idx = pareto(list(zip(x[xmetric], x.joules_per_output_token_system)))
        f = x.loc[idx].sort_values(xmetric)
        ax.plot(f[xmetric], f.joules_per_output_token_system, color=TEXT2, lw=1, zorder=0)
        for _, r in f.iterrows():
            frontier_rows.append(dict(model=model, artifact=r.artifact, concurrency=r.concurrency,
                                      x=r[xmetric], j_per_token=r.joules_per_output_token_system))
        for _, r in f.iloc[[0, -1]].iterrows() if len(f) > 1 else f.iterrows():
            ax.annotate(f'{r.artifact}, c={r.concurrency}', (r[xmetric], r.joules_per_output_token_system),
                        xytext=(4, 6), textcoords='offset points', fontsize=7.5)
        ax.set_yscale('log')
        plain_log(ax)
        ax.set_title(MODEL_NAME[model], loc='left')
        ax.set_xlabel(xlabel)
    axes[0].set_ylabel('System energy per output token (J)')
    fig.suptitle(title, x=0.01, ha='left', fontsize=11, fontweight='bold')
    fig.legend(handles=legend_handles(), loc='lower center', ncol=5, bbox_to_anchor=(0.5, -0.06))
    fig.text(0.01, -0.11, note, fontsize=8, color=TEXT2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return frontier_rows


def fig_energy_vs_throughput(s, path):
    fig, ax = plt.subplots(figsize=(6, 4.2))
    markers = dict(zip(MODELS, ['o', 's', '^']))
    for model in MODELS:
        x = s[s.base_model == model]
        ax.plot(x.output_tok_s, x.joules_per_output_token_system, ls='none', marker=markers[model],
                color=TEXT2, markerfacecolor='white', markersize=6, label=MODEL_NAME[model])
    t = np.logspace(np.log10(s.output_tok_s.min() * 0.8), np.log10(s.output_tok_s.max() * 1.2), 50)
    for w, name in ((100, '100 W'), ):
        ax.plot(t, w / t, color='#257de0', lw=1.5, ls='--')
        ax.annotate(f'constant {name}: J/token = {w} / (tokens/s)', (t[34], w / t[34]), xytext=(10, 6),
                    textcoords='offset points', fontsize=8, color='#257de0')
    slope = np.polyfit(np.log(s.output_tok_s), np.log(s.joules_per_output_token_system), 1)[0]
    ax.set_xscale('log')
    ax.set_yscale('log')
    plain_log(ax)
    plain_log(ax, 'x')
    ax.set_xlabel('Aggregate throughput (output tokens/s, log)')
    ax.set_ylabel('System energy per output token (J, log)')
    ax.set_title(f'Fig. 5  Energy per token is almost exactly 1 / throughput (log-log slope {slope:.2f})',
                 loc='left', fontsize=10, fontweight='bold')
    ax.legend(loc='lower left')
    fig.text(0.01, -0.04, 'Each point is one configuration (mean of 30 trials); all 80 configurations.',
             fontsize=8, color=TEXT2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_power(s, path):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, model in zip(axes, MODELS):
        x = s[s.base_model == model]
        for _, a in artifacts(s, model).iterrows():
            y = x[(x.engine == a.engine) & (x.label == a.label)].sort_values('concurrency')
            st = ENGINE_STYLE[a.engine]
            ax.plot(y.concurrency, y.system_w, color=TIER_COLOR[a.tier], ls=st['ls'], marker=st['marker'],
                    markeredgecolor='white', markeredgewidth=1)
        for col, name in (('server_idle_power_w_system', 'model loaded, idle'),
                          ('system_baseline_power_w_system', 'no server')):
            v = x[col].mean()
            ax.axhline(v, color=TEXT2, lw=1.2, ls=(0, (6, 4)))
            ax.annotate(f'{name} {v:.0f} W', (1, v), xytext=(0, 3), textcoords='offset points', fontsize=7.5, color=TEXT2)
        conc_axis(ax)
        ax.set_ylim(0, 150)
        ax.set_title(MODEL_NAME[model], loc='left')
    axes[0].set_ylabel('Mean system (DC input) power (W)')
    fig.suptitle('Fig. 6  Power barely moves: ~95–135 W under load, and ~45 W of it is drawn with the model just sitting loaded',
                 x=0.01, ha='left', fontsize=11, fontweight='bold')
    fig.legend(handles=legend_handles(), loc='lower center', ncol=5, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_quality(s, lik, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw=dict(width_ratios=[1.1, 1]))
    rows = []
    for model in MODELS:
        for _, a in artifacts(s, model).iterrows():
            q = s[(s.base_model == model) & (s.engine == a.engine) & (s.label == a.label)]
            k = next((r for r in lik if r['base_model'] == model and r['engine'] == a.engine and r['label'] == a.label), {})
            rows.append(dict(model=model, artifact=a.artifact, tier=a.tier, engine=a.engine,
                             em=q.qa_exact_match.mean(), kl=k.get('kl_to_engine_bf16'),
                             kl_llama=k.get('kl_to_llama_cpp_bf16')))
    q = pd.DataFrame(rows)
    ylabels, y = [], 0
    ypos = []
    for model in MODELS:
        for _, r in q[q.model == model].iterrows():
            ypos.append(y)
            ylabels.append(f'{r.artifact}')
            y += 1
        y += 0.8
    q['y'] = ypos
    for _, r in q.iterrows():
        axes[0].plot(r.em, r.y, marker=ENGINE_STYLE[r.engine]['marker'], color=TIER_COLOR[r.tier], ls='none', markersize=7)
        axes[0].annotate(f'{r.em:.2f}', (r.em, r.y), xytext=(6, 0), textcoords='offset points', va='center', fontsize=7.5)
        kl = r.kl if r.kl and r.kl > 0 else None
        if kl:
            axes[1].plot(kl, r.y, marker=ENGINE_STYLE[r.engine]['marker'], color=TIER_COLOR[r.tier], ls='none', markersize=7)
            axes[1].annotate(f'{kl:.4f}' if kl < 0.01 else f'{kl:.3f}', (kl, r.y), xytext=(6, 0),
                             textcoords='offset points', va='center', fontsize=7.5)
        else:
            axes[1].annotate('reference', (1.2e-4, r.y), va='center', fontsize=7.5, color=TEXT2)
    for ax in axes:
        ax.set_yticks(q.y)
        ax.set_yticklabels(ylabels)
        ax.invert_yaxis()
    start = 0
    for model in MODELS:
        n = (q.model == model).sum()
        axes[0].annotate(MODEL_NAME[model], (0.5, q.y.iloc[start] - 0.75), fontsize=8.5, fontweight='bold',
                         annotation_clip=False)
        start += n
    axes[0].set_xlim(0.5, 1.0)
    axes[0].set_xlabel('Exact match on generated answers (mean over 150 trials, all concurrencies)')
    axes[1].set_xscale('log')
    axes[1].set_xlim(1e-4, 3)
    axes[1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    axes[1].set_yticklabels([])
    axes[1].set_xlabel('KL divergence to the same engine\'s BF16 (log; teacher-forced, 100 questions)')
    fig.suptitle('Fig. 9  Quantization costs Qwen and Nemotron almost nothing; Gemma pays at every step, most with NVFP4',
                 x=0.01, ha='left', fontsize=11, fontweight='bold')
    fig.legend(handles=legend_handles(), loc='lower center', ncol=5, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return q


def fig_answer_length(s, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    x = s.groupby(['base_model', 'engine', 'label', 'artifact', 'tier'], as_index=False).agg(
        tok=('answer_tokens_mean', 'mean'), cut=('cut_frac', 'mean'))
    ylabels, ys, y = [], [], 0
    order = []
    for model in MODELS:
        for _, a in artifacts(s, model).iterrows():
            r = x[(x.base_model == model) & (x.engine == a.engine) & (x.label == a.label)].iloc[0]
            order.append((y, r, model))
            ylabels.append(r.artifact)
            ys.append(y)
            y += 1
        y += 0.8
    for y, r, model in order:
        for ax, v, fmt in ((axes[0], r.tok, '{:.0f}'), (axes[1], 100 * r.cut, '{:.1f} %')):
            ax.barh(y, v, height=0.62, color=TIER_COLOR[r.tier])
            ax.annotate(fmt.format(v), (v, y), xytext=(4, 0), textcoords='offset points', va='center', fontsize=7.5)
    for ax in axes:
        ax.set_yticks(ys)
        ax.set_yticklabels(ylabels)
        ax.invert_yaxis()
        ax.grid(axis='y', visible=False)
    for (y, r, model), prev in zip(order, [None] + order[:-1]):
        if prev is None or prev[2] != model:
            axes[0].annotate(MODEL_NAME[model], (0, y - 0.75), fontsize=8.5, fontweight='bold', annotation_clip=False)
    axes[1].set_yticklabels([])
    axes[0].set_xlabel('Output tokens per answer, reasoning included (mean)')
    axes[1].set_xlabel('Answers cut off at the 8,192-token context limit (%)')
    axes[1].set_xlim(0, 35)
    fig.suptitle('Fig. 10  Gemma reasons ~12x longer than Qwen per answer, and about a quarter of its answers never finish',
                 x=0.01, ha='left', fontsize=11, fontweight='bold')
    fig.legend(handles=legend_handles()[:3], loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_per_answer(s, path, conc=16):
    x = s[s.concurrency == conc]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    ylabels, ys, y, order = [], [], 0, []
    for model in MODELS:
        for _, a in artifacts(s, model).iterrows():
            r = x[(x.base_model == model) & (x.engine == a.engine) & (x.label == a.label)].iloc[0]
            order.append((y, r, model))
            ylabels.append(r.artifact)
            ys.append(y)
            y += 1
        y += 0.8
    for y, r, model in order:
        for ax, m, fmt in ((axes[0], 'joules_per_output_token_system', '{:.2f} J'), (axes[1], 'j_per_answer', '{:,.0f} J')):
            ax.barh(y, r[m], height=0.62, color=TIER_COLOR[r.tier])
            ax.errorbar(r[m], y, xerr=[[r[m] - r[m + '_lo']], [r[m + '_hi'] - r[m]]], color=TEXT2, lw=1)
            ax.annotate(fmt.format(r[m]), (r[m + '_hi'], y), xytext=(4, 0), textcoords='offset points', va='center', fontsize=7.5)
    for ax in axes:
        ax.set_yticks(ys)
        ax.set_yticklabels(ylabels)
        ax.invert_yaxis()
        ax.grid(axis='y', visible=False)
    for (y, r, model), prev in zip(order, [None] + order[:-1]):
        if prev is None or prev[2] != model:
            axes[0].annotate(MODEL_NAME[model], (0, y - 0.75), fontsize=8.5, fontweight='bold', annotation_clip=False)
    axes[1].set_yticklabels([])
    axes[0].set_xlabel(f'System energy per output token at c={conc} (J)')
    axes[1].set_xlabel(f'System energy per answer at c={conc} (J)')
    fig.suptitle('Fig. 11  Per token Qwen is the most expensive model; per answer it is the cheapest',
                 x=0.01, ha='left', fontsize=11, fontweight='bold')
    fig.legend(handles=legend_handles()[:3], loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.text(0.01, -0.1, 'Error bars: 95 % bootstrap interval over 30 trials. Energy per answer = trial system energy / answers in the trial.',
             fontsize=8, color=TEXT2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_engines(s, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    markers = dict(zip(MODELS, ['o', 's', '^']))
    for model in MODELS:
        b = s[(s.base_model == model) & (s.quant == 'BF16')]
        l = b[b.engine == 'llama_cpp'].set_index('concurrency')
        v = b[b.engine == 'vllm'].set_index('concurrency')
        for ax, m in ((axes[0], 'output_tok_s'), (axes[1], 'ttft_s_p95')):
            r = (v[m] / l[m]).reindex(CONC)
            ax.plot(CONC, r, color=TEXT2, marker=markers[model], markerfacecolor='white', lw=1.5)
            ax.annotate(MODEL_NAME[model].split(' (')[0], (16, r.iloc[-1]), xytext=(5, 0), textcoords='offset points',
                        va='center', fontsize=7.5)
    for ax, t in ((axes[0], 'Throughput, vLLM / llama.cpp'), (axes[1], 'p95 time to first token, vLLM / llama.cpp')):
        ax.axhline(1, color=TEXT2, lw=1.2, ls=(0, (6, 4)))
        conc_axis(ax)
        ax.set_xlim(0.8, 40)
        ax.set_title(t, loc='left')
    axes[0].set_ylabel('Ratio (same BF16 weights)')
    fig.suptitle('Fig. 12  Same BF16 weights: the engines tie at one client; vLLM pulls ahead as clients are added',
                 x=0.01, ha='left', fontsize=11, fontweight='bold')
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_variability(d, s, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    cv = s.groupby('concurrency').joules_per_output_token_system_cv_pct
    for i, c in enumerate(CONC):
        v = s[s.concurrency == c].joules_per_output_token_system_cv_pct
        rng = np.random.default_rng(c)
        axes[0].plot(np.full(len(v), i) + rng.uniform(-0.15, 0.15, len(v)), v, ls='none', marker='o', markersize=4,
                     color='#257de0', alpha=0.7, markeredgecolor='white', markeredgewidth=0.5)
        axes[0].plot([i - 0.28, i + 0.28], [v.median()] * 2, color=TEXT, lw=2)
        axes[0].annotate(f'{v.median():.0f} %', (i + 0.3, v.median()), va='center', fontsize=7.5)
    axes[0].set_xticks(range(5))
    axes[0].set_xticklabels(CONC)
    axes[0].set_xlabel('Concurrent clients')
    axes[0].set_ylabel('Trial-to-trial CV of J/token (%)')
    axes[0].set_title('One dot per configuration (bar = median)', loc='left')
    x = d[d.concurrency == 16].copy()
    key = ['base_model', 'engine', 'label']
    x['rel'] = x.joules_per_output_token_system / x.groupby(key).joules_per_output_token_system.transform('mean')
    axes[1].plot(100 * x.concurrency_occupancy, x.rel, ls='none', marker='o', markersize=3.5, color='#257de0',
                 alpha=0.5, markeredgecolor='none')
    r = np.corrcoef(x.concurrency_occupancy, x.rel)[0, 1]
    axes[1].axhline(1, color=TEXT2, lw=1.2, ls=(0, (6, 4)))
    axes[1].set_xlabel('Mean share of the 16 clients with a request in flight (%)')
    axes[1].set_ylabel('J/token relative to configuration mean')
    axes[1].set_title(f'All 480 trials at 16 clients (r = {r:.2f})', loc='left')
    fig.suptitle('Fig. 13  Trials vary more with more clients, because the slowest answer leaves the server half-empty',
                 x=0.01, ha='left', fontsize=11, fontweight='bold')
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('trials')
    ap.add_argument('--likelihood', required=True)
    ap.add_argument('--out', default='docs/results')
    args = ap.parse_args()
    out = Path(args.out)
    fig_dir = out / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)
    d, s = summarise(pd.read_csv(args.trials))
    lik = json.loads(Path(args.likelihood).read_text())
    lik = lik.get('rows', lik) if isinstance(lik, dict) else lik

    lines_by_concurrency(s, 'output_tok_s', 'Aggregate output tokens/s (log)',
                         'Fig. 1  Aggregate throughput rises with clients; 4-bit and vLLM scale furthest',
                         fig_dir / 'fig01_throughput_vs_concurrency.png', logy=True)
    lines_by_concurrency(s, 'user_output_tok_s_mean', 'Tokens/s seen by one client (log)',
                         'Fig. 2  What each client gets: llama.cpp divides its speed between clients far more than vLLM does',
                         fig_dir / 'fig02_per_client_speed_vs_concurrency.png', logy=True)
    lines_by_concurrency(s, 'ttft_s_p95', 'p95 time to first token (s, log)',
                         'Fig. 3  Time to first token grows with clients, much faster on llama.cpp',
                         fig_dir / 'fig03_ttft_vs_concurrency.png', logy=True)
    lines_by_concurrency(s, 'joules_per_output_token_system', 'System energy per output token (J, log)',
                         'Fig. 4  Energy per token falls 2.6–9x from 1 to 16 clients',
                         fig_dir / 'fig04_energy_per_token_vs_concurrency.png', logy=True,
                         note='System = Spark DC input rail (whole box). Error bars: 95 % bootstrap interval over 30 trials.')
    fig_energy_vs_throughput(s, fig_dir / 'fig05_energy_vs_throughput_all_configs.png')
    fig_power(s, fig_dir / 'fig06_system_power_vs_concurrency.png')
    f1 = pareto_figure(s, 'output_tok_s', 'Aggregate output tokens/s',
                       'Fig. 7  Energy vs throughput: one corner wins for every model (frontier in grey)',
                       fig_dir / 'fig07_pareto_energy_vs_throughput.png',
                       'Marker size grows with concurrency (1, 2, 4, 8, 16). Frontier: configurations no other beats on both axes. No quality filter.')
    f2 = pareto_figure(s, 'user_output_tok_s_mean', 'Tokens/s seen by one client',
                       'Fig. 8  Energy vs per-client speed: the real trade-off, walked along concurrency',
                       fig_dir / 'fig08_pareto_energy_vs_per_client_speed.png',
                       'Marker size grows with concurrency (1, 2, 4, 8, 16). Frontier: configurations no other beats on both axes. No quality filter.')
    q = fig_quality(s, lik, fig_dir / 'fig09_quality_exact_match_and_kl.png')
    fig_answer_length(s, fig_dir / 'fig10_answer_length_and_truncation.png')
    fig_per_answer(s, fig_dir / 'fig11_energy_per_token_vs_per_answer_c16.png')
    fig_engines(s, fig_dir / 'fig12_engines_same_bf16_weights.png')
    fig_variability(d, s, fig_dir / 'fig13_trial_variability.png')

    cols = ['base_model', 'engine', 'quant', 'concurrency', 'trials', 'imputed_energy_trials', 'output_tok_s',
            'user_output_tok_s_mean', 'ttft_s_p95', 'latency_s_p95', 'joules_per_output_token_system',
            'joules_per_output_token_system_lo', 'joules_per_output_token_system_hi', 'joules_per_output_token',
            'j_per_answer', 'qa_exact_match', 'answer_tokens_mean', 'cut_frac', 'system_w',
            'joules_per_output_token_system_cv_pct']
    s.sort_values(['base_model', 'engine', 'quant', 'concurrency'])[cols].round(4).to_csv(out / 'config-summary.csv', index=False)
    pd.DataFrame(f1).to_csv(out / 'frontier-energy-throughput.csv', index=False)
    pd.DataFrame(f2).to_csv(out / 'frontier-energy-per-client-speed.csv', index=False)
    q.drop(columns='y').to_csv(out / 'quality-by-artifact.csv', index=False)
    print('wrote', sorted(p.name for p in fig_dir.iterdir()))


if __name__ == '__main__':
    main()
