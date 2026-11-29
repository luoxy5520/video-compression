"""Descriptive figures from immutable E2 measurements; no model/data loading.

Run with the existing server venv: python .../scripts/scientific_summary.py
Only Python stdlib, NumPy and Matplotlib are needed. Figures are general report
exports, not a claim of compliance with any journal's submission requirements.
"""
import csv
import hashlib
import json
import math
import platform
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import ScalarFormatter

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'results/precision_comparison'
OUT = ROOT / 'scientific_summary'
OUT.mkdir(exist_ok=True)
FIG = OUT / 'figures'
FIG.mkdir(exist_ok=True)
ROWS = json.loads((SOURCE / 'rows.json').read_text())
VIDEOS = sorted({r['video'] for r in ROWS})
METHODS = sorted({r['method'] for r in ROWS})
LOOKUP = {(r['method'], r['video']): r for r in ROWS}
assert len(ROWS) == len(LOOKUP) == 1026 and len(VIDEOS) == 18 and len(METHODS) == 57
for r in ROWS:
    assert r['real_decode'] and all(math.isfinite(r[k]) for k in ('actual_bytes', 'psnr_y', 'psnr_rgb', 'SSIM_RGB'))
    assert math.isclose(r['kbps'], r['actual_bytes'] * 8 * 16 / 17 / 1000, rel_tol=1e-10)
SUMMARY = json.loads((SOURCE / 'summary.json').read_text())
COVER = {r['method']: r for r in SUMMARY['coverage']}
MEAN = {r['method']: dict(r, mean_kbps=r['mean_actual_bytes'] * 8 * 16 / 17 / 1000) for r in SUMMARY['summary']}

P2 = ['P2_D42_low10000_P2', 'P2_D42_joint10000_P2', 'P2_D42_high10000_P2']
P3 = ['P3_D42_low1000_P3', 'P3_D42_1000_P3', 'P3_D42_high1000_P3']
CONT = ['P2_D42_joint10000_P2', 'P3_D42_1000_P3', 'P3_D42_3000_step2000', 'P3_D42_3000_P3']
NORM = ['P3_D42_1000_P3', 'Q075_norm_P3', 'Q050_norm_P3', 'Q025_norm_P3']
PLAIN = ['Q075_plain_P3', 'Q050_plain_P3', 'Q025_plain_P3']
BASE = [m for m in METHODS if m.startswith('Uniform_INT')]
H264 = sorted([m for m in METHODS if m.startswith('H264_medium_QP')], key=lambda m: MEAN[m]['mean_kbps'])
BLUE, ORANGE, GREEN, PURPLE, GREY = '#0072B2', '#B35400', '#006B50', '#8E507C', '#595959'
STYLE = {'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 11,
         'axes.labelsize': 10, 'legend.fontsize': 8.5, 'axes.spines.top': False,
         'axes.spines.right': False, 'axes.axisbelow': True, 'grid.color': '#DDDDDD',
         'grid.linewidth': .6, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
         'savefig.facecolor': 'white', 'figure.facecolor': 'white', 'savefig.bbox': None}
EXPORTS = []
SOURCE_DATA = []


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def export(fig, name, alt):
    """Explicit dimensions, 300dpi PNG, vector PDF/SVG, inspect later."""
    for fmt in ('png', 'pdf', 'svg'):
        p = FIG / f'{name}.{fmt}'
        fig.savefig(p, dpi=300, facecolor='white', transparent=False)
        EXPORTS.append(dict(path=str(p.relative_to(OUT)), sha256=sha(p), bytes=p.stat().st_size,
                            width_inches=float(fig.get_figwidth()), height_inches=float(fig.get_figheight()),
                            png_dpi=300 if fmt == 'png' else None, alt=alt))
    plt.close(fig)


def rd(ax, names, label, color, marker, style='-', mean=True, video=None):
    points = [MEAN[m] if mean else LOOKUP[m, video] for m in names]
    xkey, ykey = ('mean_kbps', 'mean_psnr_y') if mean else ('kbps', 'psnr_y')
    points.sort(key=lambda r: r[xkey])
    ax.plot([r[xkey] for r in points], [r[ykey] for r in points], label=label,
            color=color, marker=marker, linestyle=style, markersize=4.5, linewidth=1.6)


def clean(ax):
    ax.grid(True, axis='both')


with plt.rc_context(STYLE):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout='constrained')
    for ax in axes:
        rd(ax, BASE, 'Uniform', BLUE, 'o')
        rd(ax, H264, 'H.264 medium', GREY, 's')
        rd(ax, P2, 'D42 latent RD (10k)', ORANGE, '^')
        rd(ax, P3, 'D42 + pixel loss (1k)', GREEN, 'D')
        rd(ax, NORM, 'Frozen precision probes', PURPLE, 'v', '--')
        ax.set(xlabel='Mean actual complete bitrate (kb/s)', ylabel='Mean PSNR-Y (dB)')
        clean(ax)
    axes[0].set(title='a  Full measured range', xscale='log')
    axes[0].set_xlabel('Mean actual complete bitrate (kb/s; log scale)')
    axes[0].legend(loc='lower right')
    axes[1].set(title='b  Detail: learned operating points', xlim=(1650, 2650), ylim=(36.7, 40.4))
    for m, marker, label, offset in [(CONT[2], 'P', '2k continuation', (-65, 32)), (CONT[3], 'X', '3k continuation', (15, 13))]:
        r = MEAN[m]
        axes[1].scatter(r['mean_kbps'], r['mean_psnr_y'], marker=marker, s=65, color='#222222', zorder=5)
        axes[1].annotate(label, (r['mean_kbps'], r['mean_psnr_y']), xytext=offset,
                         textcoords='offset points', fontsize=8, arrowprops=dict(arrowstyle='-', lw=.7))
    fig.suptitle('Experiment 2 | Rate-distortion overview · 18 historical development videos', fontsize=13)
    export(fig, '01_rate_distortion', 'Two PSNR-Y versus actual bitrate panels: full log-scale range and a labelled detail. Means over18 historical videos; no independent validation. The high pixel-loss point remains visible despite inferior mean tradeoff.')

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), layout='constrained')
    steps = np.array([0, 1000, 2000, 3000])
    axes[0].plot(steps, [MEAN[m]['mean_psnr_y'] for m in CONT], 'o-', color=GREEN)
    axes[0].set(title='a  Quality at saved checkpoints', ylabel='Mean PSNR-Y (dB)', xlabel='Additional pixel-loss training steps')
    axes[1].plot(steps, [MEAN[m]['mean_kbps'] for m in CONT], 's-', color=BLUE)
    axes[1].set(title='b  Actual rate at saved checkpoints', ylabel='Mean actual bitrate (kb/s)', xlabel='Additional pixel-loss training steps')
    for ax in axes[:2]:
        ax.set_xticks(steps, ['0', '1k', '2k', '3k'])
        clean(ax)
    for i, (p2, p3) in enumerate(zip(P2, P3)):
        values = [LOOKUP[p3, v]['psnr_y'] - LOOKUP[p2, v]['psnr_y'] for v in VIDEOS]
        axes[2].scatter(i + np.linspace(-.14, .14, len(values)), values, s=17, facecolor='white', edgecolor=GREEN)
        axes[2].scatter(i, np.mean(values), marker='D', s=60, color='#222222', zorder=5)
        SOURCE_DATA.extend(dict(figure='02_training', panel='paired_pixel_quality', method=p3, video=v, value=d, unit='dB versus corresponding P2') for v, d in zip(VIDEOS, values))
    axes[2].axhline(0, color=GREY, linestyle='--', linewidth=1)
    axes[2].set(title='c  Pixel-loss effect after 1k steps', ylabel='Paired PSNR-Y change (dB)', xticks=[0, 1, 2], xticklabels=['Low', 'Middle', 'High'], xlabel='Matched source working point')
    axes[2].set_xlabel('Matched source working point\nCircles:18 videos; black diamonds:means', fontsize=9)
    clean(axes[2])
    fig.suptitle('Training diagnosis | Exact middle continuation and paired 1k endpoints', fontsize=13)
    export(fig, '02_training', 'Separate aligned panels show mean quality and actual bitrate at0,1000,2000,3000 extra pixel-loss updates. A third panel shows all18 paired video quality changes for low, middle and high1k endpoints, with arithmetic means. No confidence intervals or significance tests.')

    def csv_rows(name):
        return list(csv.DictReader((SOURCE / name).open()))

    uniform_rows = csv_rows('matched_quality_comparison.csv')
    h264_rows = csv_rows('h264_matched_quality_comparison.csv')
    chosen = [P3[0], CONT[2], 'Q075_norm_P3', 'Q050_norm_P3', 'Q025_norm_P3']
    labels = ['Pixel low 1k', 'Pixel mid 2k', 'Frozen step .075', 'Frozen step .050', 'Frozen step .025']
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout='constrained')
    for i, m in enumerate(chosen):
        for ax, source, kind in [(axes[0], uniform_rows, 'Uniform'), (axes[1], h264_rows, 'H264')]:
            rs = sorted([r for r in source if r['method'] == m], key=lambda r: r['video'])
            values = np.array([100 * float(r['saving_fraction']) if kind == 'Uniform' else 1 - float(r['saving_fraction']) for r in rs])
            assert len(values) > 0 and (kind == 'Uniform' or np.all(values > 0))
            offsets = np.linspace(-.16, .16, len(values))
            ax.scatter(values, i + offsets, s=21, facecolor='white', edgecolor=BLUE if kind == 'Uniform' else ORANGE, linewidth=.9)
            ax.scatter(np.mean(values), i, color='#222222', marker='D', s=50, zorder=4)
            if kind == 'H264':
                ax.scatter(np.median(values), i, color=PURPLE, marker='|', s=170, linewidth=2, zorder=4)
            SOURCE_DATA.extend(dict(figure='03_paired_comparison', panel=kind, method=m, video=r['video'], value=float(d), unit='percent saving' if kind == 'Uniform' else 'codec/H264 byte ratio') for r, d in zip(rs, values))
    axes[0].axvline(0, color=GREY, ls='--', lw=1)
    axes[0].set(title='a  Same-quality saving versus Uniform', xlabel='Byte saving (%) · positive favors codec')
    axes[1].axvline(1, color=GREY, ls='--', lw=1)
    axes[1].set(title='b  Same-quality size versus H.264', xlabel='Codec / H.264 Bytes (log scale) · <1 favors codec', xscale='log')
    axes[1].set_xticks([.1, .3, 1, 3, 10, 30])
    axes[1].xaxis.set_major_formatter(ScalarFormatter())
    for ax in axes:
        ax.set_yticks(range(len(chosen)), labels)
        ax.invert_yaxis()
        ax.grid(axis='x')
    axes[0].set_yticks(range(len(chosen)), [s + ' (n=18)' for s in labels])
    axes[1].set_yticks(range(len(chosen)), [s + f' (n={n})' for s, n in zip(labels, [18, 18, 18, 15, 7])])
    fig.supxlabel('Circles: supported videos | Black diamond: arithmetic mean | Purple tick: median (H.264 only)', fontsize=9)
    fig.suptitle('Per-video evidence | Measured Pareto interpolation only; all adverse cases retained', fontsize=13)
    export(fig, '03_paired_comparison', 'All supported per-video matched-quality results. Uniform savings include negative fine-step outcomes. H264 byte ratios use a log scale and retain large adverse outliers. Support counts18,18,18,15,7 differ across H264 rows. Means and medians are distinct markers; no extrapolation.')

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
    controls = [('D42_temporal5000_TP0', 'TP2 vs TP0'), ('D42_temporal5000_TP2Z', 'TP2 vs zero-history TP2Z')]
    for i, (control, label) in enumerate(controls):
        values = []
        for v in VIDEOS:
            a, b = LOOKUP['D42_temporal5000_TP2', v], LOOKUP[control, v]
            assert a['latent_mse'] == b['latent_mse'] and a['psnr_y'] == b['psnr_y']
            values.append(100 * (1 - a['actual_bytes'] / b['actual_bytes']))
        axes[0].scatter(i + np.linspace(-.12, .12, 18), values, facecolor='white', edgecolor=GREEN, s=25)
        axes[0].scatter(i, np.mean(values), marker='D', s=60, color='#222222', zorder=4)
        SOURCE_DATA.extend(dict(figure='04_entropy_precision', panel='fixed_symbols', method=control, video=v, value=d, unit='percent saving of TP2') for v, d in zip(VIDEOS, values))
    axes[0].axhline(0, color=GREY, ls='--', lw=1)
    axes[0].set(title='a  D42 temporal prior: identical symbols', xticks=[0, 1], xticklabels=['vs TP0', 'vs same-capacity\nzero history'], ylabel='Complete byte saving (%)', xlabel='Circles:18 videos; black diamond:mean')
    axes[0].set_xlim(-.5, 1.65)
    clean(axes[0])
    pos = np.arange(3)
    plain = [MEAN[m]['mean_actual_bytes'] / 1000 for m in PLAIN]
    norm = [MEAN[m]['mean_actual_bytes'] / 1000 for m in NORM[1:]]
    axes[1].bar(pos - .18, plain, width=.36, color='#D2D2D2', edgecolor=GREY, hatch='//', label='Plain prior units')
    axes[1].bar(pos + .18, norm, width=.36, color=BLUE, edgecolor='#222222', label='Normalized prior units')
    for i, (p, n, m) in enumerate(zip(plain, norm, NORM[1:])):
        axes[1].text(i, max(p, n) + 22, f'{MEAN[m]["mean_psnr_y"]:.2f} dB', ha='center', fontsize=8)
        for v in VIDEOS:
            a, b = LOOKUP[m, v], LOOKUP[PLAIN[i], v]
            assert all(a[k] == b[k] for k in ('latent_mse', 'psnr_y', 'psnr_rgb', 'SSIM_RGB'))
    axes[1].set(title='b  Frozen weights: prior-unit correction', xticks=pos, xticklabels=['.075', '.050', '.025'], xlabel='Quantization step (zero new training updates)', ylabel='Mean actual complete size (kB; 1000 Bytes)', ylim=(0, max(plain) * 1.17))
    axes[1].legend(loc='upper left')
    axes[1].grid(axis='y')
    fig.suptitle('Controlled mechanisms | Probability improvements separated from quality changes', fontsize=13)
    export(fig, '04_entropy_precision', 'Left:all18 D42 fixed-symbol temporal-prior savings against no history and same-capacity zero history, exactly equal latent MSE and PSNR. Right:plain and normalized prior-unit byte sizes at three frozen quantization steps; each pair has exactly equal reconstruction and quality. Bar baseline is zero. Normalization requires the updated decoder.')

    # Clean per-video appendix: all18, same scales, all adverse endpoints visible.
    appendix = FIG / '05_per_video_rd.pdf'
    with PdfPages(appendix) as pdf:
        for page in range(6):
            fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), layout='constrained')
            for ax, v in zip(axes, VIDEOS[page * 3:(page + 1) * 3]):
                rd(ax, BASE, 'Uniform', BLUE, 'o', mean=False, video=v)
                rd(ax, H264, 'H.264', GREY, 's', mean=False, video=v)
                rd(ax, P3, 'Pixel 1k', GREEN, 'D', mean=False, video=v)
                rd(ax, NORM, 'Frozen probes', PURPLE, 'v', '--', mean=False, video=v)
                ax.set(xscale='log', xlim=(25, 20000), ylim=(12, 58), xlabel='Actual bitrate (kb/s; log)', ylabel='PSNR-Y (dB)', title=Path(v).parent.parent.name.replace('exp_', '') + '\n' + Path(v).parent.name)
                clean(ax)
            axes[0].legend(loc='lower right', fontsize=7)
            fig.suptitle(f'Historical development only | All18 videos · page {page + 1}/6', fontsize=12)
            pdf.savefig(fig)
            plt.close(fig)
    EXPORTS.append(dict(path=str(appendix.relative_to(OUT)), sha256=sha(appendix), bytes=appendix.stat().st_size, pages=6,
                        alt='Clean per-video RD curves for all18 historical development videos with common scales, no omissions. Six pages, three videos per page.'))

write_csv(OUT / 'method_summary.csv', [dict(method=m, videos=18, mean_actual_bytes=MEAN[m]['mean_actual_bytes'], mean_kbps=MEAN[m]['mean_kbps'], mean_psnr_y=MEAN[m]['mean_psnr_y'], mean_psnr_rgb=MEAN[m]['mean_psnr_rgb'], mean_ssim_rgb=MEAN[m]['mean_SSIM_RGB']) for m in METHODS])
write_csv(OUT / 'paired_figure_data.csv', SOURCE_DATA)
selected = P3 + CONT[2:] + NORM[1:]
selected.sort(key=lambda m: MEAN[m]['mean_actual_bytes'])
table = []
for m in selected:
    r, c = MEAN[m], COVER[m]
    table.append(dict(method=m, mean_kbps=r['mean_kbps'], mean_psnr_y=r['mean_psnr_y'], mean_bytes=r['mean_actual_bytes'], uniform_same_rate_delta_db=c['mean_matched_rate_delta_db'], uniform_same_rate_n=c['matched_rate_videos'], uniform_same_quality_saving_percent=100 * c['mean_matched_quality_saving'], uniform_same_quality_n=c['matched_quality_videos']))
write_csv(OUT / 'selected_results.csv', table)

manifest = dict(status='FIGURES_GENERATED_REVIEW_PENDING', source_rows=1026, methods=57, videos=18,
    inputs=[dict(path=str(p.relative_to(ROOT)), sha256=sha(p)) for p in [SOURCE / 'rows.json', SOURCE / 'summary.json', SOURCE / 'matched_quality_comparison.csv', SOURCE / 'h264_matched_quality_comparison.csv']],
    source_script_sha256=sha(Path(__file__)), software=dict(python=platform.python_version(), numpy=np.__version__, matplotlib=matplotlib.__version__),
    semantics=dict(rate='8*complete_bytes*16/17/1000 kb/s;17frames,16fps;main+hyper+metadata', quality='arithmetic mean of per-video PSNR-Y dB;not PSNR of pooled MSE', aggregation='same18 historical development videos for each method;macro means;not independent validation', lines='straight guides between measured settings only;dashed line indicates frozen precision controls;not a fitted curve or BD-rate', uncertainty='descriptive observations;no CI,p-values or independent population inference;paired scatter retains all supported videos', interpolation='existing per-video Pareto-support log(Bytes) interpolation only;no extrapolation', exclusions='overview selects declared families for legibility;all57 methods in method_summary.csv;all18 videos in appendix;no adverse per-video exclusions', journal='not specified;general report figures,not verified submission compliance', normalized_decoder='requires updated reference_step-aware decoder'),
    figures=EXPORTS, skill_source='K-Dense-AI/scientific-agent-skills@c21d13b3cc2894680229ba9959a53281acb9200e',
    applied_skills=['scientific-visualization','matplotlib','scientific-writing'], human_scientific_review='PENDING;engineering summary,not submission-ready manuscript')
(OUT / 'figure_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
print(json.dumps(dict(figures=len(EXPORTS), selected_results=table), indent=2))
