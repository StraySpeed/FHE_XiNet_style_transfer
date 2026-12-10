"""Validate and summarize completed CPU rotation-key comparisons."""
import argparse
import csv
import json
import itertools
import math
from pathlib import Path
import statistics
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ablation.common import new_dir, save


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def distribution(values):
    return dict(mean=statistics.mean(values), median=statistics.median(values),
                min=min(values), max=max(values))


def summarize(root):
    root = Path(root)
    protocol = read(root/'protocol.json')
    if not protocol['cpu_only'] or protocol['threads'] != 2:
        raise ValueError('Unexpected execution protocol')
    expected_runs = 4 * protocol['repeats_per_input']
    if len(protocol['jobs']) != expected_runs or any(j['status'] != 'completed' for j in protocol['jobs']):
        raise ValueError('Comparison incomplete: report requires all scheduled runs')
    rows = []
    contexts = []
    micro = []
    if {(j['keys'], j['status']) for j in protocol['micro']} != {(43, 'completed'), (13, 'completed')}:
        raise ValueError('Rotation microbenchmarks did not complete')
    targets = read(root/'micro_keys43'/'setup.json')['rotation_indices']
    expected_checks = set(itertools.product(('batch', 'single'), (0, 9, 23, 28), targets))
    if len(set(targets)) != 43:
        raise ValueError('Wrong target rotation set')
    for keys in (43, 13):
        entries = [json.loads(line) for line in (root/f'micro_keys{keys}'/'micro.jsonl').read_text().splitlines()]
        checks = {(m['mode'], m['level'], m['rotation']) for m in entries}
        if len(entries) != 344 or checks != expected_checks or any(not math.isfinite(m['max_abs_normalized']) or m['max_abs_normalized'] >= 1e-4 for m in entries):
            raise ValueError('Rotation microbenchmark coverage or accuracy failed')
        micro.append(dict(keys=keys, checks=len(checks), max_abs_normalized=max(m['max_abs_normalized'] for m in entries)))
        contexts.append(read(root/f'micro_keys{keys}'/'context.json'))
    for job in protocol['jobs']:
        directory = root/'runs'/job['id']
        m = read(directory/'metrics.json')
        setup = read(directory/'setup.json')
        contexts.append(read(directory/'context.json'))
        if not (m['precision_pass'] and m['counts_match'] and m['full_network']):
            raise ValueError('Full-network validation failed: '+job['id'])
        if m['rotation_keys'] != job['keys'] or setup['rotation_keys'] != job['keys']:
            raise ValueError('Actual key count differs from requested count')
        if not (m['vs_fp64']['max_abs_pixels'] < .1 and m['vs_fp64']['rmse_pixels'] < .01):
            raise ValueError('Raw numerical precision gate failed')
        if (m['logical_rotations'], m['ctpt'], m['ctct'], m['encodes'], m['rescales'], m['final_level'], m['final_ciphertexts']) != (946, 15240, 16, 15307, 740, 29, 2):
            raise ValueError('Graph or operation counts changed')
        rows.append({'id': job['id'], 'sample': job['sample'], 'repeat': job['repeat'], **setup, **m})
    if any(c != contexts[0] for c in contexts):
        raise ValueError('Q/P or other CKKS parameters differ between runs')
    groups = []
    measured = ('total_keygen_seconds', 'rotation_keygen_seconds', 'server_wall_seconds',
                'preparation_seconds', 'online_segment_seconds', 'peak_rss_kib',
                'key_setup_rss_kib', 'encryption_seconds', 'decryption_seconds')
    invariant = ('context_bytes', 'relinearization_key_bytes', 'rotation_key_bytes',
                 'session_upload_bytes', 'input_ciphertext_bytes', 'output_ciphertext_bytes',
                 'physical_rotations', 'logical_rotations', 'explicit_hoists')
    for keys in (43, 13):
        selected = [r for r in rows if r['rotation_keys'] == keys]
        group = dict(rotation_keys=keys, runs=len(selected))
        for field in measured:
            group[field] = distribution([r[field] for r in selected])
        for field in invariant:
            values = {r[field] for r in selected}
            if len(values) != 1:
                raise ValueError('Unexpected run-dependent count/size: '+field)
            group[field] = values.pop()
        for reference in ('vs_fp64', 'vs_fp32'):
            group[reference] = {name: max(r[reference][name] for r in selected)
                                for name in ('max_abs_pixels', 'rmse_pixels', 'mae_pixels')}
        group['phase_seconds'] = {phase: distribution([r['phase_seconds'][phase] for r in selected])
                                  for phase in selected[0]['phase_seconds']}
        groups.append(group)
    paired = []
    for base in [r for r in rows if r['rotation_keys'] == 43]:
        candidates = [r for r in rows if r['rotation_keys'] == 13 and (r['sample'], r['repeat']) == (base['sample'], base['repeat'])]
        if len(candidates) != 1:
            raise ValueError('Missing or duplicate pair')
        other = candidates[0]
        a = np.fromfile(root/'runs'/base['id']/'decrypted.f64', dtype='<f8')
        b = np.fromfile(root/'runs'/other['id']/'decrypted.f64', dtype='<f8')
        if a.shape != (3*128*128,) or b.shape != a.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError('Invalid raw output array')
        diff = (b-a)*127.5
        paired.append(dict(sample=base['sample'], repeat=base['repeat'],
                           wall_ratio_13_over_43=other['server_wall_seconds']/base['server_wall_seconds'],
                           online_ratio_13_over_43=other['online_segment_seconds']/base['online_segment_seconds'],
                           output_max_abs_pixels=float(np.max(np.abs(diff))),
                           output_rmse_pixels=float(np.sqrt(np.mean(diff**2)))))
    stages = {}
    for row in rows:
        data = [json.loads(line) for line in (root/'runs'/row['id']/'layers.jsonl').read_text().splitlines()]
        for stage in data:
            stages.setdefault((row['rotation_keys'], stage['stage']), []).append(stage)
    layer_summary = []
    for (keys, name), observations in stages.items():
        rotations = {o['physical_rotations'] for o in observations}
        levels = {o['level'] for o in observations}
        if len(rotations) != 1 or len(levels) != 1:
            raise ValueError('Run-dependent layer operation counts or levels')
        layer_summary.append(dict(rotation_keys=keys, stage=name, physical_rotations=rotations.pop(), level=levels.pop(),
                                  **{field: distribution([o[field] for o in observations])
                                     for field in ('wall_seconds', 'preparation_seconds', 'online_seconds')}))
    return dict(context=contexts[0], micro=micro, groups=groups, pairs=paired, layers=layer_summary, runs=rows)


def chart(out, groups):
    from ablation.plotting import pyplot, finish
    plt = pyplot()
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.5))
    labels = ['43 keys', '13 keys']
    colors = ['#899aaa', '#147f86']
    panels = [('session_upload_bytes', 'Context + evaluation keys', 'GiB', 1024**3),
              ('online_segment_seconds', 'Server online segments', 'seconds', 1),
              ('peak_rss_kib', 'Peak process RSS', 'GiB', 1024**2)]
    for ax, (field, title, unit, divisor) in zip(axes, panels):
        if isinstance(groups[0][field], dict):
            agg = 'max' if field == 'peak_rss_kib' else 'median'
            values = [r[field][agg]/divisor for r in groups]
            err = None if agg == 'max' else np.array([[r[field][agg]-r[field]['min'] for r in groups],
                                                    [r[field]['max']-r[field][agg] for r in groups]])/divisor
        else:
            values = [r[field]/divisor for r in groups]; err = None
        bars = ax.bar(labels, values, color=colors, yerr=err, capsize=4)
        ax.bar_label(bars, fmt='%.3f', padding=5)
        ax.set(title=title, ylabel=unit, ylim=(0, max(values)*1.25))
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Spaghetti 3k / 128 x 128 / CPU, 2 threads\nLatency: median with observed range; memory: maximum', fontsize=11)
    finish(fig, out/'tradeoff.svg', plt)


def report(root, output=None):
    root = Path(root)
    summary = summarize(root)
    out = new_dir(output or root/'report')
    save(out/'summary.json', summary)
    fields = ['id', 'sample', 'repeat', 'rotation_keys', 'rotation_key_bytes', 'session_upload_bytes',
              'total_keygen_seconds', 'rotation_keygen_seconds', 'server_wall_seconds', 'preparation_seconds',
              'online_segment_seconds', 'peak_rss_kib', 'physical_rotations', 'explicit_hoists',
              'encryption_seconds', 'decryption_seconds', 'input_ciphertext_bytes', 'output_ciphertext_bytes']
    with (out/'runs.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore');writer.writeheader();writer.writerows(summary['runs'])
    layer_rows = [{**{k: r[k] for k in ('rotation_keys', 'stage', 'physical_rotations', 'level')},
                   **{k+'_median': r[k]['median'] for k in ('wall_seconds', 'preparation_seconds', 'online_seconds')}}
                  for r in summary['layers']]
    with (out/'layers.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(layer_rows[0]));writer.writeheader();writer.writerows(layer_rows)
    a, b = summary['groups']
    repeats = read(root/'protocol.json')['repeats_per_input']
    lines = ['# CPU rotation-key comparison: 43 versus 13', '',
             f'Preserved Spaghetti 3k checkpoint, two 128×128 inputs (166936, 168943), {repeats} repeats per input and policy.',
             'Each subprocess uses fresh independent keys. Execution order is ABBA by input, reversed in the second repeat.', '',
             '| Metric | 43 keys | 13 keys |', '|---|---:|---:|']
    for title, field, divisor in [('Rotation keys (GiB)', 'rotation_key_bytes', 1024**3),
                                 ('Context + evaluation keys (GiB)', 'session_upload_bytes', 1024**3),
                                 ('Input ciphertexts (MiB)', 'input_ciphertext_bytes', 1024**2),
                                 ('Output ciphertexts (MiB)', 'output_ciphertext_bytes', 1024**2)]:
        lines.append(f'| {title} | {a[field]/divisor:.6f} | {b[field]/divisor:.6f} |')
    for title, field, divisor in [('Key generation (s)', 'total_keygen_seconds', 1),
                                 ('Rotation-key generation (s)', 'rotation_keygen_seconds', 1),
                                 ('Server wall, preparation included (s)', 'server_wall_seconds', 1),
                                 ('Public preparation (s)', 'preparation_seconds', 1),
                                 ('Server online segments (s)', 'online_segment_seconds', 1),
                                 ('Peak RSS (GiB)', 'peak_rss_kib', 1024**2),
                                 ('Encryption (s)', 'encryption_seconds', 1),
                                 ('Decryption and unpacking (s)', 'decryption_seconds', 1)]:
        def cell(row):
            d = row[field];return f"{d['median']/divisor:.4f} [{d['min']/divisor:.4f}, {d['max']/divisor:.4f}]"
        lines.append(f'| {title}: median [min, max] | {cell(a)} | {cell(b)} |')
    for title, field in [('Logical rotations', 'logical_rotations'), ('Physical rotations', 'physical_rotations'),
                         ('Explicit hoisting precomputations', 'explicit_hoists')]:
        lines.append(f'| {title} | {a[field]} | {b[field]} |')
    for field in ('max_abs_pixels', 'rmse_pixels'):
        lines.append(f"| Worst {field}, versus FP64 | {a['vs_fp64'][field]:.8f} | {b['vs_fp64'][field]:.8f} |")
    reduction = 100*(1-b['session_upload_bytes']/a['session_upload_bytes'])
    ratio = b['online_segment_seconds']['median']/a['online_segment_seconds']['median']
    lines += ['', f'Session context/evaluation-key bytes decrease by **{reduction:.2f}%**. The online median ratio (13/43) is **{ratio:.4f}×**.', '',
              '## Correctness and controlled conditions', '',
              '- The 13-key basis is ±1, ±2, ±4, ±128, ±256, ±512, and 16384 (modulo 32768).',
              '- Composite paths have at most four rotations. Batched rotations share common prefixes and hoist once per non-leaf prefix.',
              '- All 43 requested offsets pass both single and batched tests at levels 0, 9, 23 and 28: 344 checks per policy.',
              '- All full runs pass raw max error <0.1 pixel and RMSE <0.01 pixel versus the FP64 reference, before clipping.',
              '- Actual Q/P chains are identical: N=65536, 32768 slots, depth budget 30, 40-bit scale, first modulus 60 bits, HYBRID digits=3, HEStd_128_classic.',
              '- BSGS-128, both folds, delayed rescaling, fast encoding, fused multiply-add and tile size 8 are unchanged.',
              '- Logical counts are unchanged: 946 rotations, 15240 ct×pt, 16 ct×ct, 740 explicit rescales, 15307 encodes. Final output: two ciphertexts, level 29.', '',
              '## Paired comparisons', '', '| Input | Repeat | Wall 13/43 | Online 13/43 | Output max difference (pixel) | Output RMSE (pixel) |',
              '|---|---:|---:|---:|---:|---:|']
    for p in summary['pairs']:
        lines.append(f"| {p['sample']} | {p['repeat']} | {p['wall_ratio_13_over_43']:.4f} | {p['online_ratio_13_over_43']:.4f} | {p['output_max_abs_pixels']:.8f} | {p['output_rmse_pixels']:.8f} |")
    lines += ['', '## Server phase breakdown', '',
              'Median seconds across full runs. These phases exclude public preparation.', '',
              '| Phase | 43 keys | 13 keys |', '|---|---:|---:|']
    for phase in ('rotations_and_add', 'multiply_add', 'rescale', 'polynomial', 'skip'):
        lines.append(f"| {phase} | {a['phase_seconds'][phase]['median']:.4f} | {b['phase_seconds'][phase]['median']:.4f} |")
    lines += ['', '## Interpretation', '',
              'Sizes are measured by actual OpenFHE binary serialization into a counting stream, with no multi-GiB key files written. Input and output ciphertext sizes are measured from the actual arrays, not templates. No network transfer is performed. Session upload contains the context, relinearization key and rotation keys; it excludes the client-only secret key and the optional public key.',
              'Timing excludes key serialization and client encryption/decryption from server inference. Online segments subtract streamed public preparation, so they are not measurements of a fully resident encoded-weight cache. No such cache was created. Peak RSS includes keys and inference within one process; microbenchmarks run in separate processes.',
              f'Another CPU workload was observed on this machine. Sequential interleaved runs and min–max ranges reduce interpretation risk, but {2*repeats} runs per policy are not confidence intervals or an isolated-machine benchmark. Key switching randomness is independent, so numerical differences cannot be assigned solely to rotation composition.',
              'Original weights and the original 43-key production path are retained. Only the shared server class was parameterized over its backend; its original alias remains available.', '',
              '![Measured trade-off](tradeoff.png)', '']
    (out/'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    chart(out, summary['groups'])
    print('REPORT', out, flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report(args.runs, args.output)
