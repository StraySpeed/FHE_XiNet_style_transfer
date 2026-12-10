"""Publication figures from preserved Spaghetti 3k ablation results (no inference)."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / 'artifacts/ablation_20261206_v1'
ROT = ROOT / 'artifacts/rotation_keys_20261209_v1/comparison/report/summary.json'
SEARCH = ROOT / 'artifacts/rotation_below13_20261209_v1/report/summary.json'
INK, GRID = '#243443', '#dce4e8'
PURPLE, BLUE, TEAL, ORANGE = '#afa4cf', '#a4c6df', '#65b4a7', '#b65d36'
KEY_COLORS = [PURPLE, BLUE, TEAL]
SOURCE_HASHES = {}


def read(path):
    path = Path(path)
    raw = path.read_bytes()
    SOURCE_HASHES[path.relative_to(ROOT).as_posix()] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw.decode('utf-8'))


def conditions(scope):
    values = read(OLD / scope / 'report/summary.json')['conditions']
    assert all(c['measured'] == 6 and c['precision_passes'] == 6 for c in values)
    return {c['arm']: c for c in values}


def stats(c):
    return [c['online_segment_seconds_' + x] for x in ('median', 'min', 'max')]


def configure():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 10,
        'axes.titlesize': 10.5, 'axes.titleweight': 'bold', 'axes.titlepad': 12,
        'axes.labelsize': 10, 'axes.edgecolor': '#657580', 'axes.linewidth': .65,
        'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
        'xtick.labelsize': 9, 'ytick.labelsize': 9,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.axisbelow': True, 'grid.color': GRID, 'grid.linewidth': .65,
        'legend.frameon': False, 'legend.fontsize': 8.5,
        'svg.fonttype': 'path', 'savefig.facecolor': 'white',
    })


def frame(ax, title, ylabel='Online time (s)'):
    ax.set_title(title, loc='left')
    ax.set_ylabel(ylabel)
    ax.grid(axis='y')
    ax.tick_params(axis='both', length=3)


def bars(ax, values, labels, colors, fmt='.2f'):
    values = np.array(values)
    center = values[:, 0]
    error = np.stack((center - values[:, 1], values[:, 2] - center))
    rects = ax.bar(np.arange(len(values)), center, color=colors, width=.58,
                   edgecolor=INK, linewidth=.55)
    varied = np.any(error > 0, axis=0)
    if varied.any():
        ax.errorbar(np.arange(len(values))[varied], center[varied], yerr=error[:,varied],
                    fmt='none', color=INK, elinewidth=.8, capsize=3, capthick=.8)
    ax.set_xticks(np.arange(len(values)), labels)
    top = values[:, 2].max()
    ax.set_ylim(0, top * 1.25)
    for i, v in enumerate(center):
        ax.annotate(format(v, fmt), (i, values[i, 2]), xytext=(0, 5),
                    textcoords='offset points', ha='center', fontsize=9)
    return rects


def save(fig, out, name):
    # Fixed physical dimensions, wide margins, and embedded vector text paths.
    fig.savefig(out / (name + '.png'), dpi=600)
    fig.savefig(out / (name + '.svg'))
    fig.savefig(out / 'previews' / (name + '.png'), dpi=150)
    plt.close(fig)


def operation_figure(out):
    full, reduce, act, fixed = [conditions(s) for s in ('full_folded', 'reduce32', 'activation_ckks', 'folding_block')]
    hg = ['B1D1H0G0', 'B1D1H0G1', 'B1D1H1G0', 'B1D1H1G1']
    native = {}
    for arm in hg:
        samples = []
        for path in sorted((OLD / 'folding_native').glob(arm + '_*/report/summary.json')):
            c = read(path)['conditions'][0]
            assert c['measured'] == c['precision_passes'] == 1
            samples.append(c['online_segment_seconds_median'])
        assert len(samples) == 6
        native[arm] = [statistics.median(samples), min(samples), max(samples)]
    data = {
        'full_delay': [stats(full[a]) for a in ('B1D0H1G1', 'B1D1H1G1')],
        'reduce32': [stats(reduce[a]) for a in ('B0D0H1G1', 'B0D1H1G1', 'B1D0H1G1', 'B1D1H1G1')],
        'activation': [stats(act[a]) for a in ('B1D1H0G1', 'B1D1H1G1')],
        'fold_fixed': [stats(fixed[a]) for a in hg],
        'fold_adjusted': [native[a] for a in hg],
        'samples_per_condition': 6,
    }
    fig, axs = plt.subplots(2, 2, figsize=(7.3, 7.0))
    fig.subplots_adjust(left=.105, right=.98, top=.86, bottom=.22, wspace=.38, hspace=.70)
    fig.suptitle('Measured effects of arithmetic optimizations', fontsize=13, fontweight='bold', y=.975)
    fig.text(.5, .937, 'Spaghetti 3k · CPU, 2 threads · 128 × 128 input', ha='center', fontsize=9)
    ax = axs[0, 0]; frame(ax, '(a) Rescaling delay · full model')
    bars(ax, data['full_delay'], ['Per product', 'After sum'], [PURPLE, TEAL], '.1f')
    ax.text(.96, .85, '2.187× faster', transform=ax.transAxes, ha='right', fontsize=9)
    ax = axs[0, 1]; frame(ax, '(b) BSGS × delay · reduce32')
    bars(ax, data['reduce32'], ['Neither', 'Delay', 'BSGS', 'Both'], [PURPLE, BLUE, '#95b6cb', TEAL])
    ax.text(.97, .88, '1×1 convolution', transform=ax.transAxes, ha='right', fontsize=8.5)
    ax = axs[1, 0]; frame(ax, '(c) HerPN folding · act32')
    bars(ax, data['activation'], ['Unfolded\n5 levels', 'Folded\n2 levels'], [PURPLE, TEAL], '.3f')
    ax = axs[1, 1]; frame(ax, '(d) Folding · residual block')
    x = np.arange(4)
    for offset, key, color, label in ((-.18, 'fold_fixed', PURPLE, 'Fixed depth 10'), (.18, 'fold_adjusted', TEAL, 'Adjusted depth')):
        a = np.array(data[key]); med = a[:, 0]
        ax.bar(x + offset, med, width=.32, color=color, edgecolor=INK, linewidth=.45,
               yerr=np.stack((med-a[:, 1], a[:, 2]-med)),
               error_kw={'elinewidth': .75, 'capsize': 2}, label=label)
        for xx, y in zip(x+offset, a[:, 2]):
            value = med[int(round(xx-offset))]
            ax.annotate(f'{value:.1f}', (xx, y), xytext=(0, 4), textcoords='offset points', ha='center', fontsize=7.5)
    ax.set_xticks(x, ['None', 'Gain', 'HerPN', 'Both']); ax.set_ylim(0, 66)
    ax.legend(loc='upper left', fontsize=7.5, ncol=1)
    fig.text(.105, .04, 'Bars: median of 6 runs; whiskers: observed min–max (not confidence intervals).\n'
             'Online segments exclude public preparation. Panel (d): adjusted depth changes Q.\n'
             'Different scopes have separate axes; these are not the 8 full-model factorial arms.', fontsize=8, linespacing=1.45)
    save(fig, out, '01_arithmetic_ablation')
    return data


def measured_rows(comparison, search):
    groups = {g['rotation_keys']: g for g in comparison['groups']}
    result = []
    for k in (43, 13):
        g = groups[k]; assert g['runs'] == 4
        result.append(dict(keys=k, runs=4, online=g['online_segment_seconds'],
                           session_bytes=g['session_upload_bytes'], keygen=g['total_keygen_seconds']['median'],
                           rss_gib=g['peak_rss_kib']['max']/1024**2,
                           max_error=g['vs_fp64']['max_abs_pixels'], rmse=g['vs_fp64']['rmse_pixels']))
    v = search['validation']; m, setup = v['metrics'], v['setup']
    assert m['counts_match'] and m['precision_pass'] and m['rotation_keys'] == 7
    result.append(dict(keys=7, runs=1,
                       online={x:m['online_segment_seconds'] for x in ('median','min','max')},
                       session_bytes=setup['session_upload_bytes'], keygen=setup['total_keygen_seconds'],
                       rss_gib=m['peak_rss_kib']/1024**2,
                       max_error=m['vs_fp64']['max_abs_pixels'], rmse=m['vs_fp64']['rmse_pixels']))
    return result


def measured_figure(out, rows):
    fig, axs = plt.subplots(2, 2, figsize=(7.3, 6.8))
    fig.subplots_adjust(left=.105, right=.98, top=.85, bottom=.24, wspace=.38, hspace=.72)
    fig.suptitle('Measured CPU comparison: 43, 13 and 7 rotation keys', fontsize=12.5, fontweight='bold', y=.974)
    fig.text(.5, .932, 'Same model, CKKS parameters and arithmetic backend', ha='center', fontsize=9)
    labels = ['43\n(n = 4)', '13\n(n = 4)', '7\n(n = 1)']
    panels = [
        ('(a) Online inference', 'Time (s)', [[r['online'][s] for s in ('median','min','max')] for r in rows], '.2f'),
        ('(b) Context + evaluation keys', 'Serialized size (GiB)', [[r['session_bytes']/2**30]*3 for r in rows], '.3f'),
        ('(c) Peak process memory', 'Peak RSS (GiB)', [[r['rss_gib']]*3 for r in rows], '.4f'),
        ('(d) Error against FP64 output', 'Max absolute error (pixel)', [[r['max_error']]*3 for r in rows], '.5f'),
    ]
    for ax, (title, ylabel, values, fmt) in zip(axs.flat, panels):
        frame(ax, title, ylabel)
        bars(ax, values, labels, KEY_COLORS, fmt)
        ax.set_xlabel('Rotation keys', labelpad=5)
    axs[1, 1].set_ylim(0, .115)
    axs[1, 1].axhline(.1, color=ORANGE, linestyle='--', linewidth=1)
    axs[1, 1].text(.04, .91, 'Acceptance threshold: 0.1 pixel', transform=axs[1,1].transAxes, color=ORANGE, fontsize=8)
    fig.text(.105, .04, '(a) Median and observed min–max; (c–d) maximum over runs.\n'
             '7 keys: one validation run (n = 1), with no variability estimate.\n'
             'Public preparation is excluded from (a). All configurations pass the error gates.', fontsize=8, linespacing=1.45)
    save(fig, out, '02_rotation_keys_measured')


def total_figure(out, measured, search):
    rate = search['mbps'] * 1e6 / 8
    client = search['context_seconds'] + search['client_seconds']
    rows = []
    for r in measured:
        if r['keys'] == 7:
            v = search['validation']; m, s = v['metrics'], v['setup']
            setup = s['context_seconds'] + s['total_keygen_seconds'] + m['encryption_seconds'] + m['decryption_seconds']
        else:
            setup = client + r['keygen']
        transfer = (r['session_bytes'] + search['input_output_bytes']) / rate
        inference = r['online']['median']
        rows.append(dict(keys=r['keys'],setup_client=setup,transfer=transfer,inference=inference,total=setup+transfer+inference))
    assert abs(rows[1]['total'] - search['original13_total_seconds']) < 1e-8
    assert abs(rows[2]['total'] - search['validation']['total_online_measured_plus_network']) < 1e-8
    fig, ax = plt.subplots(figsize=(7.3, 4.8))
    fig.subplots_adjust(left=.14, right=.87, top=.76, bottom=.35)
    fig.suptitle('Single-image latency including initial key upload', fontsize=13, fontweight='bold', y=.965)
    fig.text(.5, .91, 'Fresh keys · 100 Mbps · measured computation + modeled communication', ha='center', fontsize=8.8)
    y = np.arange(3); left = np.zeros(3)
    for field, color, hatch in [('setup_client', PURPLE, None), ('transfer', BLUE, '///'), ('inference', TEAL, None)]:
        values = np.array([r[field] for r in rows])
        ax.barh(y, values, left=left, height=.50, color=color, hatch=hatch, edgecolor=INK, linewidth=.55)
        if field != 'setup_client':
            for pos, start, width in zip(y, left, values):
                ax.text(start+width/2, pos, f'{width:.1f} s', ha='center', va='center', fontsize=9,
                        bbox={'facecolor':'white','alpha':.85,'edgecolor':'none','pad':1.5})
        left += values
    for yy, total in zip(y, left):
        ax.annotate(f'{total:.2f} s', (total, yy), xytext=(7, 0), textcoords='offset points', va='center', fontweight='bold', fontsize=10)
    ax.set_yticks(y, ['43 keys\noriginal', '13 keys\nfixed basis', '7 keys\nvalidation'])
    ax.invert_yaxis(); ax.set_xlim(0, 625); ax.set_xlabel('Estimated total time (s)', labelpad=8); ax.grid(axis='x')
    handles = [Patch(facecolor=PURPLE,edgecolor=INK,linewidth=.5,label='Keygen + context + client'),
               Patch(facecolor=BLUE,edgecolor=INK,linewidth=.5,hatch='///',label='Payload transfer (estimate)'),
               Patch(facecolor=TEAL,edgecolor=INK,linewidth=.5,label='Online inference')]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5,.87), ncol=3, fontsize=7.5,
               handlelength=1.5, columnspacing=1.0)
    fig.text(.105, .06, 'Totals combine measured compute with payload bytes / bandwidth; no network was timed.\n'
             '43/13: repeated-run medians and pooled context/client terms; 7: one validation run.\n'
             'Public preparation excluded. The 7-key total including its preparation is 439.33 s.', fontsize=8, linespacing=1.5)
    save(fig, out, '03_single_image_latency_breakdown')
    return rows


def search_figure(out, search):
    rows = search['rows']; best = min(rows, key=lambda r:r['total_seconds'])
    assert best['keys'] == 7 and len(rows) == 43
    fig, axs = plt.subplots(1, 2, figsize=(7.5, 5.1))
    fig.subplots_adjust(left=.105, right=.98, top=.76, bottom=.31, wspace=.34)
    fig.suptitle('Rotation-key budget and single-image total latency', fontsize=12.5, fontweight='bold', y=.973)
    fig.text(.5, .921, 'Fresh keys · 100 Mbps · public preparation excluded', ha='center', fontsize=9)
    for ax, selected, title in zip(axs, (rows, [r for r in rows if 4<=r['keys']<=14]), ('(a) All budgets · logarithmic y-axis', '(b) Near the estimated minimum')):
        ax.plot([r['keys'] for r in selected], [r['total_seconds'] for r in selected], '-o',
                color='#247f78', markersize=3, linewidth=1.25)
        ax.set_title(title, loc='left', fontsize=9.5, pad=10)
        ax.set_xlabel('Rotation keys'); ax.set_ylabel('Estimated total (s)'); ax.grid(alpha=.85)
        ax.scatter([13], [search['original13_total_seconds']], marker='x', color='#77697c', s=35, zorder=5)
    axs[0].set_yscale('log'); axs[0].set_xticks([1,7,13,25,43]); axs[0].set_xlim(0,44)
    axs[0].set_ylim(230,2.2e6)
    ax=axs[1]; ax.set_xlim(3.7,14.3); ax.set_ylim(300,428); ax.set_xticks([4,6,7,8,10,12,14])
    ax.scatter([7],[best['total_seconds']],s=37,color='#247f78',zorder=5)
    ax.annotate('7 keys: 316.11 s\nmodel estimate', (7,best['total_seconds']), xytext=(8.5,347),
                fontsize=8, ha='left', va='center', arrowprops={'arrowstyle':'-','color':'#247f78','lw':.8})
    value=search['validation']['total_online_measured_plus_network']
    ax.scatter([7],[value],marker='D',facecolor='white',edgecolor=ORANGE,s=32,zorder=6)
    ax.annotate('314.52 s\nvalidation + transfer estimate', (7,value), xytext=(7.7,303),
                fontsize=7.4, ha='left', va='bottom',color=ORANGE,
                arrowprops={'arrowstyle':'-','color':ORANGE,'lw':.8})
    ax.annotate('Original 13-key basis', (13,search['original13_total_seconds']), xytext=(8.1,389),
                fontsize=8, color='#77697c',arrowprops={'arrowstyle':'-','color':'#77697c','lw':.8})
    handles=[Line2D([0],[0],color='#247f78',marker='o',markersize=3,label='Cost-model estimate'),
             Line2D([0],[0],color='#77697c',marker='x',linestyle='none',label='Original 13-key basis'),
             Line2D([0],[0],color=ORANGE,marker='D',markerfacecolor='white',linestyle='none',label='7-key validation + modeled transfer')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.883),ncol=3,fontsize=7.0,handlelength=1.5,columnspacing=.8)
    fig.text(.105,.10,'7–10 keys differ by only 4.24 s in the model; the global optimum is not established.\n'
             'Very small budgets are extrapolations without full-network accuracy validation.\n'
             'All totals use modeled transfer: RTT, framing and serialization costs are excluded.',fontsize=8,linespacing=1.5)
    save(fig,out,'04_rotation_key_budget_search')


CAPTIONS = '''# Ablation report figures

PNG files are 600 dpi with an opaque white background; SVG files are vectors with embedded text paths. Use **Insert → Pictures** in Word and keep the original aspect ratio. Suggested width: 15–16 cm. English labels match the existing project figures; the Korean captions below can be pasted into the report. These figures do not modify the DOCX.

## 01_arithmetic_ablation

**그림. 연산 최적화 요소의 실측 효과.** (a) 전체 모델의 rescaling delay, (b) reduce32 층의 BSGS 및 rescaling delay, (c) act32 활성화층의 HerPN folding, (d) 첫 residual block의 HerPN·residual gain folding을 비교하였다. 막대는 조건별 6회 실행의 중앙값이며 오차 막대는 관측 최솟값–최댓값으로, 신뢰구간이 아니다. 시간은 공개 가중치 준비 구간을 제외하였다. (d)의 adjusted depth는 각 구성의 필요 깊이에 맞춰 Q chain을 변경한 실험이다. 서로 다른 층과 암호 파라미터의 속도 향상을 곱하거나 전체 모델의 8개 조합 결과로 해석하지 않는다. BSGS는 stem 층에서는 오히려 느려졌으므로 모든 층에 동일한 가속을 보장하지 않는다.

배치: 기존 연산 최적화 결과 표 뒤. 표준 OpenFHE 인코더와 일반 multiply/add를 사용한 실험이며, 아래 회전 키 실험과 절대시간을 직접 비교하지 않는다.

## 02_rotation_keys_measured

**그림. 회전 키 43개·13개·7개 구성의 실측 비교.** 동일한 Spaghetti 3k 모델 및 CKKS 파라미터에서 (a) 온라인 추론 시간, (b) context와 평가 키의 binary 직렬화 크기, (c) 프로세스 최대 RSS, (d) 평문 FP64 출력 대비 최대 절대 오차를 비교하였다. 43개와 기존 13개는 이미지 2장 × 2회, 7개는 이미지 1장 × 1회 실행하였다. (a)는 중앙값 및 관측 범위, (c–d)는 실행 전체의 최댓값이다. 7개 구성에는 반복 변동을 나타내는 오차 막대를 표시하지 않았다. 키 크기는 네트워크 트래픽 측정값이 아니다. 세 구성 모두 최대 오차 0.1픽셀 및 RMSE 0.01픽셀 미만의 기준을 통과하였다.

배치: 회전 키 구성의 실측 비교표 뒤. 7개 구성의 반복 수가 다르므로 오차 크기로 우열을 주장하지 않는다.

## 03_single_image_latency_breakdown

**그림. 신규 키 생성과 초기 전송을 포함한 단일 이미지 총시간 구성.** 128×128 이미지 1장, 100 Mbps의 유효 업·다운로드 속도 및 순차 실행을 가정하였다. 단색 구간은 실측 계산 시간에 근거하며, 빗금 구간은 context·평가 키·입출력 암호문 크기를 전송률로 나눈 통신 추정치이다. 43개와 기존 13개는 반복 실행 중앙값 및 공통 context·클라이언트 측정값을 사용하고, 7개는 단일 검증 실행값을 사용하였다. 합산 총시간은 각각 607.99초, 369.42초, 314.52초이며 실제 네트워크 요청의 응답시간을 측정한 값은 아니다. 공개 가중치 준비 시간은 제외하였다. 7개 실행의 준비 시간까지 포함하면 439.33초이다.

배치: 총시간 수식과 통신량 설명 뒤. 빗금은 전송 추정을 뜻한다. RTT, 프로토콜 overhead, 직렬화·역직렬화 및 계산/통신 중첩은 포함하지 않는다.

## 04_rotation_key_budget_search

**그림. 회전 키 개수에 따른 단일 이미지 총시간 추정.** (a)는 1–43개 전체 범위를 로그 축으로 표시하고, (b)는 최솟값 부근의 4–14개를 선형 축으로 확대하였다. 각 키 개수에서 선정한 키 및 조합 경로의 비용 모형을 사용하였다. 기존 13개 구성은 재선정한 13개와 구별하여 ×로 표시하였다. 비용 모형의 최솟값은 7개, 316.11초이며, 7개 구성의 실제 계산 시간에 전송 추정치를 합산한 값은 314.52초이다. 마름모 역시 실제 네트워크 총시간의 실측값이 아니다. 7–10개의 추정 차이는 4.24초로 작으며 전역 최적성이나 통계적 우위를 확정하지 않는다. 1·2개 등 매우 적은 키 구성은 긴 회전 조합에 대한 외삽으로, 전체 모델의 정확도 검증이 완료된 구성이 아니다.

배치: 키 예산 탐색 표 뒤. 총시간은 신규 세션 1회 기준이며 키를 여러 이미지에 재사용하는 경우와 구분한다.

## Provenance and reproduction

`figure_data.json` contains plotted values, source hashes and measurement conventions. `previews/` contains lightweight 150 dpi copies; use the top-level 600 dpi PNGs or SVGs in the report. `ablation_figures.zip` bundles the four figures, captions, plot data and reproduction script.

From the repository root, with the preserved experiment artifacts present:

```powershell
.\\.venv\\Scripts\\python.exe ablation/report_figures.py --output figures/ablation_report
```

An existing output directory requires `--overwrite`. No training, key generation, inference or network experiment is run.
'''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'figures/ablation_report')
    parser.add_argument('--overwrite',action='store_true')
    args=parser.parse_args(); out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=args.overwrite); (out/'previews').mkdir(exist_ok=args.overwrite)
    configure()
    comparison, search=read(ROT),read(SEARCH)
    op=operation_figure(out)
    measured=measured_rows(comparison,search)
    measured_figure(out,measured)
    components=total_figure(out,measured,search)
    search_figure(out,search)
    data=dict(model='Spaghetti c64 HerPN 3k; BN frozen after step 1000',input_shape=[3,128,128],
              cpu='Intel i7-12700F; 2 threads; OpenFHE 1.5.0 in WSL2',
              measured_operation_stats='[median, min, max], seconds; 6 runs/condition',
              operations=op,measured_rotation_policies=measured,total_components=components,
              estimated_budget_curve=search['rows'],source_sha256=SOURCE_HASHES,
              note='100 Mbps payload model only. No measured network requests. Original production model and results preserved.')
    (out/'figure_data.json').write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    (out/'README.md').write_text(CAPTIONS,encoding='utf-8')
    with zipfile.ZipFile(out/'ablation_figures.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.is_file() and p.suffix in ('.png','.svg','.json','.md'):z.write(p,p.name)
        z.write(Path(__file__),'reproduce/report_figures.py')
    print(json.dumps({'output':str(out),'files':[p.name for p in sorted(out.iterdir()) if p.is_file()],
                      'total_seconds':[r['total'] for r in components]},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
