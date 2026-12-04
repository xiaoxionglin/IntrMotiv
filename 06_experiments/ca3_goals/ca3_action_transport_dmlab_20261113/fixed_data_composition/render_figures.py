"""Render the completed offline comparison from canonical scalar CSV artifacts.

No refitting, smoothing, seed selection or new statistical estimation occurs.
Run this file with the project SF_git Python environment from any directory.
"""
from pathlib import Path
import hashlib
import json
import struct

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'analysis'
OUT = ROOT / 'figures'
HORIZONS = [1, 2, 4, 8, 16, 32, 64]
STYLES = {
    'PAR_LINEAR': ('Parallel register', '#0072B2', 'o', '-'),
    'TAG_R2': ('Rank-2 tags', '#D55E00', 's', '--'),
}


def save(fig, name):
    for extension in ('png', 'svg', 'pdf'):
        path = OUT / f'{name}.{extension}'
        fig.savefig(path, dpi=150, bbox_inches='tight')
        if extension == 'svg':
            path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
    plt.close(fig)


def complete_matrix(frame, seeds):
    if frame.duplicated(['seed', 'horizon']).any():
        raise ValueError('Duplicate seed/horizon figure inputs')
    matrix = frame.pivot(index='seed', columns='horizon', values='active_mse')
    matrix = matrix.reindex(index=seeds, columns=HORIZONS)
    if not np.isfinite(matrix.to_numpy()).all() or (matrix <= 0).any().any():
        raise ValueError('Log error curves require every declared seed/horizon and positive finite errors')
    return matrix


def main():
    manifest = json.loads((DATA / 'analysis_manifest.json').read_text())
    assert manifest['completed_fits'] == manifest['expected_fits'] == 20
    records = pd.read_csv(DATA / 'records.csv')
    seeds = sorted(records.seed.unique())
    assert len(seeds) == 10 and set(records.memory) == set(STYLES)
    font = font_manager.findfont('DejaVu Sans', fallback_to_default=False)
    assert Path(font).suffix.lower() in {'.ttf', '.otf'}
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 22,
                         'axes.titlesize': 24, 'axes.labelsize': 22,
                         'xtick.labelsize': 22, 'ytick.labelsize': 22,
                         'legend.fontsize': 22, 'svg.fonttype': 'none',
                         'axes.spines.top': False, 'axes.spines.right': False})
    OUT.mkdir(exist_ok=True)
    curves = records[records.stratum == 'all']
    fig, ax = plt.subplots(figsize=(8, 7), layout='constrained')
    for memory, (label, color, marker, style) in STYLES.items():
        matrix = complete_matrix(curves[(curves.memory == memory) &
                                        (curves.prediction_model == 'trained_model')], seeds)
        for values in matrix.to_numpy():
            ax.plot(HORIZONS, values, color=color, ls=style, lw=.7, alpha=.3)
        ax.plot(HORIZONS, matrix.mean(axis=0), color=color, marker=marker,
                ls=style, lw=2.3, ms=7, label=label)
    for model, label, style in [('fitted_state_only', 'State-only', ':'),
                                ('persistence', 'Persistence', '-.')]:
        # These common-data controls are identical across architectures/seeds.
        matrices = [complete_matrix(curves[(curves.memory == memory) &
                                           (curves.prediction_model == model)], seeds)
                    for memory in STYLES]
        assert np.allclose(matrices[0], matrices[1], rtol=0, atol=1e-10)
        assert np.allclose(matrices[0], matrices[0].iloc[0], rtol=0, atol=1e-10)
        ax.plot(HORIZONS, matrices[0].iloc[0], color='#333333', ls=style,
                lw=1.8, label=label)
    ax.set(xscale='log', yscale='log', xlabel='Recursive horizon (decisions)',
           ylabel='Active-DG MSE (log scale)',
           title='Fixed-data prediction: all test windows')
    ax.set_xticks(HORIZONS, labels=[str(x) for x in HORIZONS])
    ax.minorticks_off()
    ax.legend(loc='upper left', frameon=False)
    save(fig, 'recursive_prediction')

    paired = pd.read_csv(DATA / 'paired_contrasts.csv')
    summaries = pd.read_csv(DATA / 'contrast_summary.csv')
    def primary(frame):
        return frame[(frame.horizon == 8) & (frame.prediction_model == 'trained_model') &
                     (frame.stratum == 'absent_from_calibration_action_words') &
                     (frame.contrast == 'rank2_vs_parallel') & (frame.metric == 'active_mse')]
    points = primary(paired).sort_values('seed')
    result = primary(summaries)
    assert len(points) == 10 and points.seed.tolist() == seeds and len(result) == 1
    result = result.iloc[0]
    assert result.n == result.n_expected == 10 and result.n_missing == 0
    assert np.isclose(points.value.mean(), result['mean'], rtol=0, atol=1e-10)
    fig, ax = plt.subplots(figsize=(8, 7), layout='constrained')
    ax.axvline(0, color='#888888', lw=1.2)
    ax.scatter(points.value, range(10), color='#333333', s=45, label='Paired learning seed')
    ax.errorbar(result['mean'], 11, xerr=[[result['mean']-result.ci95_low],
                 [result.ci95_high-result['mean']]], fmt='D', color='#D55E00',
                 ms=8, capsize=6, lw=2.4, label='Mean and paired 95% CI')
    ax.set_yticks(list(range(10))+[11], labels=[str(seed) for seed in seeds]+['Mean'])
    ax.invert_yaxis()
    ax.set(xlabel='Active-DG MSE difference\n(rank-2 tags minus parallel register)',
           ylabel='Learning seed', title='Unseen eight-action compositions')
    save(fig, 'unseen_composition_contrast')
    sources = [DATA / name for name in ('records.csv', 'paired_contrasts.csv',
               'contrast_summary.csv', 'analysis_manifest.json')] + [Path(__file__)]
    display = {}
    for path in OUT.glob('*.png'):
        width, height = struct.unpack('>II', path.read_bytes()[16:24])
        minimum_points = 22 * 150 * 1000 / (width * 220)
        assert minimum_points >= 12, 'Text must remain at least 12 pt at the intended report display size'
        display[path.name] = dict(width=width, height=height,
                                  minimum_displayed_points=minimum_points)
    (OUT / 'figure_manifest.json').write_text(json.dumps({
        'study_sha256': manifest['study_sha256'], 'protocol_sha256': manifest['protocol_sha256'],
        'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sources},
        'font': font, 'matplotlib': matplotlib.__version__, 'seeds': seeds,
        'display_check': {'intended_width_pixels': 1000, 'screen_ppi': 220, 'images': display},
        'replication_unit': manifest['replication_unit'],
        'curves': 'All test windows; thin lines individual fits, thick lines arithmetic seed means; logarithmic axes.',
        'contrast': '263 unseen eight-action windows; 10 paired seed differences; existing pointwise paired-bootstrap 95% CI, 10000 resamples.',
        'transforms': 'No smoothing, filtering by performance, winsorization, or new inference.'
    }, indent=2, default=int)+'\n')


if __name__ == '__main__':
    main()
