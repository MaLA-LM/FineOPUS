#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas>=2.2,<3", "openpyxl>=3.1,<4", "matplotlib>=3.8,<4", "seaborn>=0.13,<0.14"]
# ///
"""Plot final FT comparisons using exactly the Excel export's macro averages."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator
import seaborn as sns

import export_results_excel as excel

ORDER = [f'FineOPUS Stage {i}' for i in range(1, 7)] + ['MaLA', 'NLLB']
SHORT = [f'Stage {i}' for i in range(1, 7)] + ['MaLA', 'NLLB']
COLORS = ['#b9d1e5', '#9fc0d9', '#82adca', '#6095b7', '#397d9f', '#16816b', '#d98b42', '#8b9098']
METRICS = [('bleu', 'spBLEU-200', '.1f', 'YlGnBu'), ('chrf', 'chrF++', '.1f', 'YlOrRd'), ('comet', 'COMET', '.3f', 'YlGn')]
DATASETS = ['FLORES-200', 'NTREX-128', 'BOUQuET_Sentence']


def save_figure(fig, stem):
    for extension in ('png', 'pdf'):
        fig.savefig(stem.with_suffix('.' + extension), dpi=190, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def bar_panels(groups, title, note, stem):
    fig, axes = plt.subplots(len(groups), 3, figsize=(15.4, 4.1 * len(groups)), squeeze=False)
    for row_index, (group_title, values) in enumerate(groups):
        values = values.set_index('variant').reindex(ORDER)
        if values[['bleu', 'chrf', 'comet']].isna().any().any():
            raise ValueError(f'Incomplete model comparison: {group_title}')
        for axis, (metric, label, fmt, _) in zip(axes[row_index], METRICS):
            bars = axis.barh(SHORT, values[metric], color=COLORS, height=0.67)
            axis.invert_yaxis()
            axis.bar_label(bars, labels=[format(v, fmt) for v in values[metric]], padding=5, fontsize=9)
            axis.set_title(f'{group_title} · {label}', fontsize=11, loc='left', pad=12)
            axis.set_xlabel(label)
            axis.xaxis.set_major_locator(MaxNLocator(5))
            lo, hi = min(0, float(values[metric].min())), float(values[metric].max())
            axis.set_xlim(lo, hi + max(hi - lo, 0.01) * 0.21)
            axis.set_axisbelow(True)
            axis.grid(axis='x', color='#e5e9ec', linewidth=0.7)
            axis.spines[['top', 'right', 'left']].set_visible(False)
            axis.tick_params(axis='y', length=0)
    fig.suptitle(title, x=0.015, ha='left', fontsize=17, weight='bold', y=0.995)
    fig.text(0.015, 0.004, note, fontsize=9, color='#56616c')
    fig.tight_layout(rect=(0, 0.025, 1, 0.97), h_pad=2.1, w_pad=2)
    save_figure(fig, stem)


def heatmaps(rows, title, prefix, output, bundle, page_size):
    languages = sorted(rows['language'].unique())
    files = []
    # Use one color range per metric for all pages of this comparison.
    ranges = {m: (rows[m].min(), rows[m].max()) for m, *_ in METRICS}
    for page, start in enumerate(range(0, len(languages), page_size), 1):
        selected = languages[start:start + page_size]
        fig, axes = plt.subplots(1, 3, figsize=(18.0, max(5.2, 0.25 * len(selected) + 2.3)))
        for axis, (metric, label, fmt, cmap) in zip(axes, METRICS):
            matrix = rows.pivot(index='language', columns='variant', values=metric).reindex(index=selected, columns=ORDER)
            if matrix.isna().any().any():
                raise ValueError(f'Incomplete heatmap: {title} / {metric}')
            sns.heatmap(matrix, ax=axis, annot=True, fmt=fmt, cmap=cmap,
                        vmin=ranges[metric][0], vmax=ranges[metric][1],
                        annot_kws={'fontsize': 7}, linewidths=0.35, linecolor='white',
                        cbar_kws={'shrink': 0.7, 'pad': 0.02})
            axis.set_title(label, fontsize=12, pad=12)
            axis.set_xticklabels(SHORT, rotation=35, ha='right', fontsize=9)
            axis.tick_params(axis='y', labelsize=8, length=0)
            axis.set_xlabel('')
            axis.set_ylabel('Benchmark language code' if axis is axes[0] else '')
        fig.suptitle(f'{title} · languages {start + 1}–{start + len(selected)} of {len(languages)}',
                     fontsize=15, weight='bold', y=0.995)
        fig.text(0.01, 0.006, 'Final FT weights · Updated Stage 6 · Higher scores are better · COMET uses its original scale',
                 fontsize=8.5, color='#56616c')
        fig.tight_layout(rect=(0, 0.025, 1, 0.965), w_pad=2)
        bundle.savefig(fig, bbox_inches='tight')
        stem = output / f'{prefix}_page_{page:02d}'
        save_figure(fig, stem)
        files.append(stem.name)
    return files


def plot_results(source, output, page_size=28):
    output.mkdir(parents=True, exist_ok=True)
    _, raw = excel.load_results(source)
    tables = excel.shared.summary_tables(raw)
    if set(raw['variant']) != set(ORDER):
        raise ValueError('This comparison requires the eight expected FT models')
    coverage = raw.groupby('model')[['dataset', 'source', 'target']].apply(lambda x: set(map(tuple, x.values)))
    if any(v != coverage.iloc[0] for v in coverage):
        raise ValueError('Model benchmark coverage differs')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    note = 'Updated Stage 6 (green) · Equal-weight language averages · Final HF checkpoints · COMET on its original scale'
    ranking = tables['ModelRanking']
    bar_panels([('All available datasets', ranking)], 'FineOPUS FT · Overall comparison', note, output / 'overall_comparison')
    groups = [(name, tables['DatasetRanking'].loc[tables['DatasetRanking']['dataset'].eq(name)]) for name in DATASETS]
    bar_panels(groups, 'FineOPUS FT · Comparison by dataset', note, output / 'dataset_comparison')
    directions = []
    for key, title in [('eng_to_x', 'English → X'), ('x_to_eng', 'X → English')]:
        cells = tables['FinalByDirection'].loc[tables['FinalByDirection']['direction'].eq(key)]
        per_language = cells.groupby(['variant', 'language'])[excel.shared.METRICS].mean()
        values = per_language.groupby('variant')[excel.shared.METRICS].mean().reset_index()
        directions.append((title, values))
    bar_panels(directions, 'FineOPUS FT · Comparison by translation direction', note, output / 'direction_comparison')
    for name in ['ModelRanking', 'DatasetRanking', 'FinalByLanguage', 'FinalByDataset', 'FinalByDirection']:
        tables[name].drop(columns=['iteration'], errors='ignore').to_csv(output / f'{name}.tsv', sep='\t', index=False)
    pages = []
    with PdfPages(output / 'all_language_heatmaps.pdf', metadata={'Title': 'Updated FT language comparisons'}) as bundle:
        pages.extend(heatmaps(tables['FinalByLanguage'], 'Available-dataset language averages', 'all_datasets_heatmap', output, bundle, page_size))
        for name in DATASETS:
            selected = tables['FinalByDataset'].loc[tables['FinalByDataset']['dataset'].eq(name)]
            pages.extend(heatmaps(selected, name, name.lower() + '_heatmap', output, bundle, page_size))
    report = {'source': str(source.resolve()), 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
              'records': len(raw), 'models': ORDER, 'language_codes': int(raw['language'].nunique()),
              'overview_figures': ['overall_comparison', 'dataset_comparison', 'direction_comparison'],
              'heatmap_pages': pages, 'metrics': ['spBLEU-200', 'chrF++', 'COMET'],
              'aggregation': 'Same summary functions and source records as ft_mt_results.xlsx'}
    (output / 'plot_manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f'Wrote 3 comparison figures and {len(pages)} heatmap pages (PNG/PDF) to {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--page-size', type=int, default=28)
    args = parser.parse_args()
    if args.page_size < 1:
        raise ValueError('--page-size must be positive')
    source = args.source.resolve()
    plot_results(source, args.output_dir or source.parent / 'plots', args.page_size)


if __name__ == '__main__':
    main()
