"""Single-image, fresh-session latency estimates from measured CPU costs and bytes.

Intermediate budgets are estimates, not end-to-end measurements. The search
retains the existing 13-key basis and adds keys from the original 43-key set.
"""
import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ablation.common import new_dir, save, sha

SLOTS = 32768
BASIS = frozenset(k % SLOTS for k in (1,-1,2,-2,4,-4,128,-128,256,-256,512,-512,16384))


def base_path(rotation):
    choices = []
    for half in (0, SLOTS//2):
        x = (rotation-half+SLOTS//2) % SLOTS-SLOTS//2
        unit = 1 if abs(x) <= 7 else 128 if x % 128 == 0 and abs(x)//128 <= 7 else 0
        if not unit:
            continue
        steps = tuple(((1 if x >= 0 else -1)*unit*(1 << bit)) % SLOTS
                      for bit in range(3) if (abs(x)//unit) & (1 << bit))
        choices.append(steps+((half,) if half else ()))
    if not choices:
        raise ValueError('Unsupported target')
    return min(choices, key=len)


def routes(keys, targets):
    result = {}
    for target in targets:
        base = base_path(target)
        # Merge subsets of the original <=4 basis steps when their sum has a
        # direct key. Order groups by their first original bit for stable ties.
        @lru_cache(None)
        def partition(mask):
            if mask == 0:
                return ()
            first = mask & -mask
            options = []
            sub = mask
            while sub:
                if sub & first:
                    value = sum(base[i] for i in range(len(base)) if sub & (1 << i)) % SLOTS
                    if value in keys:
                        rest = partition(mask ^ sub)
                        if rest is not None:
                            options.append((value,)+rest)
                sub = (sub-1) & mask
            return min(options, key=lambda p: (len(p), p)) if options else None
        result[target] = partition((1 << len(base))-1)
        if result[target] is None or sum(result[target]) % SLOTS != target:
            raise ValueError('Invalid route')
    return result


def score(events, paths, costs):
    seconds = 0.; physical = 0; hoists = 0
    for e in events:
        c = costs[e['level']]
        if e['kind'] == 'single':
            count = len(paths[e['indices'][0]])
            physical += count; seconds += count*c['single_seconds']
        else:
            edges = set(); parents = set()
            for index in e['indices']:
                p = paths[index]
                edges.update(p[:i] for i in range(1,len(p)+1))
                parents.update(p[:i] for i in range(len(p)))
            physical += len(edges);hoists += len(parents)
            seconds += len(edges)*c['fast_seconds']+len(parents)*c['hoist_seconds']
    return dict(rotation_cost_estimate_seconds=seconds, physical_rotations=physical, explicit_hoists=hoists)


def estimate(profile, baseline, output, mbps):
    if mbps <= 0:
        raise ValueError('Bandwidth must be positive')
    profile,baseline = Path(profile),Path(baseline)
    previous = json.loads((baseline/'report/summary.json').read_text(encoding='utf-8'))
    measured = {g['rotation_keys']: g for g in previous['groups']}
    events = [json.loads(s) for s in (profile/'schedule.jsonl').read_text().splitlines()]
    probes = [json.loads(s) for s in (profile/'costs.jsonl').read_text().splitlines()]
    targets = set(k for e in events for k in e['indices'])
    assert len(targets) == 43 and sum(len(e['indices']) for e in events) == 946
    costs = {level: {name: statistics.median(p[name] for p in probes if p['level']==level)
                     for name in ('single_seconds','fast_seconds','hoist_seconds')}
             for level in {e['level'] for e in events}}
    selected = set(BASIS)
    # Exact preservation of the old 13-key route and operation counts.
    path13 = {k:base_path(k) for k in targets}
    s13 = score(events,path13,costs)
    s43 = score(events,{k:(k,) for k in targets},costs)
    assert (s13['physical_rotations'],s13['explicit_hoists']) == (1574,144)
    assert (s43['physical_rotations'],s43['explicit_hoists']) == (946,50)
    assert routes(BASIS,targets) == path13
    sweep = [dict(keys=13, added_key=None, indices=sorted(selected), paths=path13, **s13)]
    while len(selected)<43:
        candidates=[]
        for k in sorted(targets-selected):
            paths=routes(selected|{k},targets)
            result=score(events,paths,costs)
            candidates.append((result['rotation_cost_estimate_seconds'], k, paths, result))
        _,k,paths,result=min(candidates,key=lambda v:(v[0],v[1]))
        selected.add(k)
        sweep.append(dict(keys=len(selected),added_key=k,indices=sorted(selected),paths=paths,**result))
    a,b=measured[13],measured[43]
    byte_per_key=(b['session_upload_bytes']-a['session_upload_bytes'])/30
    extra_time=(a['online_segment_seconds']['median']-b['online_segment_seconds']['median'])
    calibration=extra_time/(s13['rotation_cost_estimate_seconds']-s43['rotation_cost_estimate_seconds'])
    bandwidth=mbps*1e6/8
    # Common terms cannot make one key policy better than another. Use a shared
    # client median to avoid interpreting independent-run noise as a key benefit.
    oldruns=previous['runs']
    client=statistics.median(r['encryption_seconds']+r['decryption_seconds'] for r in oldruns)
    context=statistics.median(r['context_seconds'] for r in oldruns)
    ciphertext_bytes=a['input_ciphertext_bytes']+a['output_ciphertext_bytes']
    prep=statistics.median(r['preparation_seconds'] for r in oldruns)
    for row in sweep:
        k=row['keys'];fraction=(k-13)/30
        keygen=a['total_keygen_seconds']['median']+fraction*(b['total_keygen_seconds']['median']-a['total_keygen_seconds']['median'])
        key_bytes=a['session_upload_bytes']+(k-13)*byte_per_key
        infer=b['online_segment_seconds']['median']+calibration*(row['rotation_cost_estimate_seconds']-s43['rotation_cost_estimate_seconds'])
        linear=a['online_segment_seconds']['median']-fraction*extra_time
        if k in measured:
            keygen=measured[k]['total_keygen_seconds']['median']
            infer=measured[k]['online_segment_seconds']['median']
            key_bytes=measured[k]['session_upload_bytes']
        common=context+client+(key_bytes+ciphertext_bytes)/bandwidth+keygen
        row.update(session_key_bytes=int(key_bytes),key_transfer_seconds=key_bytes/bandwidth,
                   keygen_seconds=keygen,online_inference_seconds=infer,
                   one_image_total_seconds=common+infer,
                   one_image_with_preparation_seconds=common+infer+prep,
                   linear_interpolation_total_seconds=common+linear,
                   inference_source='measured median' if k in measured else 'calibrated rotation-cost estimate')
    best=min(sweep,key=lambda r:r['one_image_total_seconds'])
    # Sensitivity scenarios, NOT statistical confidence intervals: observed
    # endpoint extrema and each of the three operation-cost probe trials.
    sensitivity=[]
    cost_variants={'median':costs}
    for trial in range(3):
        cost_variants[f'trial{trial}']={p['level']:p for p in probes if p['trial']==trial}
    endpoints=[('low_gap',a['online_segment_seconds']['min'],b['online_segment_seconds']['max']),
               ('median',a['online_segment_seconds']['median'],b['online_segment_seconds']['median']),
               ('high_gap',a['online_segment_seconds']['max'],b['online_segment_seconds']['min'])]
    for name,variant in cost_variants.items():
        left=score(events,path13,variant)['rotation_cost_estimate_seconds']
        right=score(events,{k:(k,) for k in targets},variant)['rotation_cost_estimate_seconds']
        for case,online13,online43 in endpoints:
            values=[]
            for row in sweep:
                predicted=online43+(score(events,row['paths'],variant)['rotation_cost_estimate_seconds']-right)*(online13-online43)/(left-right)
                values.append(row['one_image_total_seconds']-row['online_inference_seconds']+predicted)
            winner=min(range(len(values)),key=lambda i:values[i])
            sensitivity.append(dict(probe=name,endpoints=case,best_keys=sweep[winner]['keys'],totals=values))
    out=new_dir(output)
    result=dict(scope='one image, fresh client key set, serial transfer and computation',mbps=mbps,
                measurement='CPU per-level operation costs and prior full-model endpoints; no network transfer or full intermediate-model execution',
                search='13-key basis retained; greedy additions among original 43 offsets; deterministic merged routes; not exhaustive over subsets',
                context_seconds=context,common_client_seconds=client,common_preparation_seconds=prep,
                ciphertext_transfer_seconds=ciphertext_bytes/bandwidth,calibration_factor=calibration,
                extra_key_bytes=byte_per_key,extra_key_transfer_seconds=byte_per_key/bandwidth,
                estimated_best_keys=best['keys'],estimated_best_seconds=best['one_image_total_seconds'],
                sensitivity_best_keys=sorted({c['best_keys'] for c in sensitivity}),sensitivity=sensitivity,rows=sweep,
                provenance={str(p):sha(p) for p in (profile/'schedule.jsonl',profile/'costs.jsonl',baseline/'report/summary.json',Path(__file__))})
    save(out/'summary.json',result)
    flat=[{k:v for k,v in r.items() if k not in ('paths','indices')} for r in sweep]
    with (out/'sweep.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    lines=['# One-image rotation-key budget estimate','',
           f'Bandwidth: {mbps:g} Mbps payload throughput. Each additional key costs {byte_per_key/bandwidth:.3f} seconds to transfer.',
           f'Estimated best of this 13–43-key greedy family: **{best["keys"]} keys**, **{best["one_image_total_seconds"]:.2f} seconds** before public weight preparation.', '',
           f'Endpoint/probe sensitivity scenarios choose {result["sensitivity_best_keys"]} keys. These scenarios are not confidence intervals. Near-tied budgets cannot be distinguished reliably by this estimate.', '',
           '| Keys | Key transfer (s) | Inference, preparation excluded (s) | Total (s) | Total including preparation (s) | Source |',
           '|---|---:|---:|---:|---:|---|']
    for r in sweep:
        lines.append(f'| {r["keys"]} | {r["key_transfer_seconds"]:.2f} | {r["online_inference_seconds"]:.2f} | {r["one_image_total_seconds"]:.2f} | {r["one_image_with_preparation_seconds"]:.2f} | {r["inference_source"]} |')
    lines += ['', 'Total = context creation + key generation + (context/evaluation keys + input/output ciphertext bytes) / bandwidth + encryption/decryption + inference.',
              'The optional preparation column adds the common measured public preparation median. Preparation-excluded time is a sum of segments, not a resident-cache measurement.',
              '13/43 inference and key-generation medians are measured. Other inference times are estimated by the actual rotation schedule, per-level CPU rotation/hoisting probes, and calibration to both measured endpoints. Intermediate key-generation times and bytes are interpolated between the measured endpoints.',
              'No multi-GiB key files, full encoded-weight cache, or real network transfers were produced. TCP/TLS framing, RTT, serialization/deserialization and deployment scheduling are excluded. This is an idealized communication-inclusive estimate, not a measured end-to-end request.',
              'The search retains the original 13-key basis and considers one greedy nested family, not all key subsets or budgets below 13. Selection is model-specific. Unit-cost probes use a representative rotation at each used level; their predictions are not confidence intervals.', '',
              '![Single-image trade-off](single_image.png)','']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    from ablation.plotting import pyplot,finish
    plt=pyplot();fig,ax=plt.subplots(figsize=(8,4.5))
    ax.plot([r['keys'] for r in sweep],[r['one_image_total_seconds'] for r in sweep],'-o',ms=3,color='#147f86',label='Greedy composition cost estimate')
    ax.plot([r['keys'] for r in sweep],[r['linear_interpolation_total_seconds'] for r in sweep],'--',color='#899aaa',label='Linear endpoint interpolation')
    ax.fill_between([r['keys'] for r in sweep],
                    [min(c['totals'][i] for c in sensitivity) for i in range(len(sweep))],
                    [max(c['totals'][i] for c in sensitivity) for i in range(len(sweep))],
                    color='#147f86',alpha=.14,label='Endpoint/probe sensitivity (not a CI)')
    ax.scatter([13,43],[sweep[0]['one_image_total_seconds'],sweep[-1]['one_image_total_seconds']],s=65,color='#252a34',zorder=4,label='Measured inference endpoints + modeled transfer')
    ax.set(xlabel='Number of rotation keys',ylabel='Single-image total (seconds)',title=f'Fresh session, one image, {mbps:g} Mbps\nPublic weight preparation excluded')
    ax.grid(alpha=.2);ax.legend(fontsize=8)
    finish(fig,out/'single_image.svg',plt)
    print(json.dumps({k:result[k] for k in ('estimated_best_keys','estimated_best_seconds','extra_key_transfer_seconds','sensitivity_best_keys')},indent=2))
    print('FIRST MARGINS',[(r['keys'],round(r['one_image_total_seconds']-sweep[0]['one_image_total_seconds'],3)) for r in sweep[:8]])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile',type=Path,required=True)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mbps',type=float,default=100.)
    args=p.parse_args();estimate(args.profile,args.baseline,args.output,args.mbps)
