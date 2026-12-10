"""Search/report rotation budgets below 13 for one fresh-session image."""
import argparse
from collections import deque
import csv
import json
from pathlib import Path
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ablation.common import new_dir,save,sha
from ablation.rotation_estimate import base_path,score


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def profile_data(profile):
    events=[json.loads(s) for s in (profile/'schedule.jsonl').read_text().splitlines()]
    samples=[json.loads(s) for s in (profile/'costs.jsonl').read_text().splitlines()]
    fields=('single_seconds','fast_seconds','hoist_seconds')
    levels={e['level'] for e in events}
    costs={l:{f:statistics.median(s[f] for s in samples if s['level']==l) for f in fields} for l in levels}
    return events,samples,costs


def prepare(profile,output):
    events,_,costs=profile_data(profile);weights={};patterns={}
    for e in events:
        c=costs[e['level']]
        if e['kind']=='single':
            t=e['indices'][0]//128;weights[t]=weights.get(t,0)+c['single_seconds']
        else:
            p=tuple(t if t<16384 else t-32768 for t in e['indices'])
            v=patterns.setdefault(p,[0.,0.,0]);v[0]+=c['fast_seconds'];v[1]+=c['hoist_seconds'];v[2]+=1
    lines=[str(len(weights))]+[f'{k} {v:.17g}' for k,v in sorted(weights.items())]+[str(len(patterns))]
    lines += [f'{len(p)} {v[0]:.17g} {v[1]:.17g} {v[2]} '+' '.join(map(str,p)) for p,v in patterns.items()]
    if output.exists():raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text('\n'.join(lines)+'\n',encoding='ascii')


def bfs_paths(keys,targets,modulus=None,limit=None):
    parents={0:None};queue=deque([0]);remaining=set(targets)
    while queue and remaining:
        x=queue.popleft()
        for step in keys:
            y=x+step
            if modulus:y%=modulus
            if limit is not None and not -limit<=y<=limit:continue
            if y in parents:continue
            parents[y]=(x,step);remaining.discard(y);queue.append(y)
    if remaining:raise ValueError(f'Unreachable targets: {remaining}')
    paths={}
    for t in targets:
        x=t;steps=[]
        while x:
            x,step=parents[x];steps.append(step)
        paths[t]=tuple(reversed(steps))
    return paths


def get_paths(row,targets):
    if row['family']=='full':return bfs_paths(row['indices'],targets,modulus=32768)
    small=[t if t<16384 else t-32768 for t in targets if t%128]
    giant=[t//128 for t in targets if t%128==0]
    s=bfs_paths(row['spatial_keys'],small,limit=14)
    g=bfs_paths(row['giant_units'],giant,modulus=256)
    return {**{t%32768:tuple(k%32768 for k in p) for t,p in s.items()},
            **{t*128:tuple(k*128 for k in p) for t,p in g.items()}}


def features(events,paths):
    cache={};result=[]
    for e in events:
        if e['kind']=='single':
            result.append((e['level'],len(paths[e['indices'][0]]),0,0));continue
        pattern=tuple(e['indices'])
        if pattern not in cache:
            edges={};parents=set();next_node=1
            for t in pattern:
                node=0
                for step in paths[t]:
                    edge=(node,step)
                    if edge not in edges:edges[edge]=next_node;next_node+=1
                    parents.add(node);node=edges[edge]
            cache[pattern]=(len(edges),len(parents))
        fast,hoist=cache[pattern];result.append((e['level'],0,fast,hoist))
    return result


def feature_cost(fs,costs):
    return sum(n*costs[l]['single_seconds']+f*costs[l]['fast_seconds']+h*costs[l]['hoist_seconds'] for l,n,f,h in fs)


def report(search,profile,baseline,output,mbps=100,validation=None):
    records=[json.loads(s) for s in search.read_text().splitlines()]
    events,samples,costs=profile_data(profile)
    targets=sorted({t for e in events for t in e['indices']})
    old=read(baseline/'report/summary.json');measured={g['rotation_keys']:g for g in old['groups']}
    p13={t:base_path(t) for t in targets};p43={t:(t,) for t in targets}
    c13=score(events,p13,costs)['rotation_cost_estimate_seconds'];c43=score(events,p43,costs)['rotation_cost_estimate_seconds']
    m13,m43=measured[13],measured[43]
    slope=(m13['online_segment_seconds']['median']-m43['online_segment_seconds']['median'])/(c13-c43)
    unitbytes=(m43['session_upload_bytes']-m13['session_upload_bytes'])/30
    unitgen=(m43['total_keygen_seconds']['median']-m13['total_keygen_seconds']['median'])/30
    rate=mbps*1e6/8
    context=statistics.median(r['context_seconds'] for r in old['runs'])
    client=statistics.median(r['encryption_seconds']+r['decryption_seconds'] for r in old['runs'])
    preparation=statistics.median(r['preparation_seconds'] for r in old['runs'])
    ctbytes=m13['input_ciphertext_bytes']+m13['output_ciphertext_bytes']
    spatial=[r for r in records if r['group']=='spatial'];giant=[r for r in records if r['group']=='giant']
    candidates={k:[] for k in range(1,44)}
    for r in records:
        if r['group'] in ('full','mixed'):
            candidates[r['count']].append(dict(keys=r['count'],indices=r['keys'],family='full',cost=r['cost'],search_exhaustive=r['exhaustive']))
    for s in spatial:
        for g in giant:
            k=s['count']+g['count']
            candidates[k].append(dict(keys=k,indices=sorted([x%32768 for x in s['keys']]+[x*128 for x in g['keys']]),
                                     family='split',spatial_keys=s['keys'],giant_units=g['keys'],cost=s['cost']+g['cost'],
                                     search_exhaustive=s['exhaustive'] and g['exhaustive']))
    rows=[];traits={};path_sets={}
    for k in range(1,44):
        r=min(candidates[k],key=lambda r:r['cost']);r=dict(r)
        paths=get_paths(r,targets)
        assert len(r['indices'])==k and len(set(r['indices']))==k
        assert all(set(path)<=set(r['indices']) and sum(path)%32768==t for t,path in paths.items())
        fs=features(events,paths);raw=feature_cost(fs,costs)
        if abs(raw-r['cost'])>1e-7*max(raw,1):raise ValueError(('Native/Python cost mismatch',k,raw,r['cost']))
        traits[k]=fs
        if 4<=k<=14:path_sets[k]=paths
        keybytes=round(m13['session_upload_bytes']+(k-13)*unitbytes)
        keygen=m13['total_keygen_seconds']['median']+(k-13)*unitgen
        online=m43['online_segment_seconds']['median']+slope*(raw-c43)
        total=context+client+keygen+(keybytes+ctbytes)/rate+online
        r.update(session_key_bytes=keybytes,keygen_seconds=keygen,communication_seconds=(keybytes+ctbytes)/rate,
                 key_transfer_seconds=keybytes/rate,online_seconds=online,total_seconds=total,
                 total_with_preparation_seconds=total+preparation,
                 max_route_length=max(map(len,paths.values())),physical_rotations=sum(n+f for _,n,f,_ in fs),
                 explicit_hoists=sum(h for *_,h in fs))
        rows.append(r)
    best=min(rows,key=lambda r:r['total_seconds'])
    original13_total=context+client+m13['total_keygen_seconds']['median']+(m13['session_upload_bytes']+ctbytes)/rate+m13['online_segment_seconds']['median']
    sensitivity=[]
    variants={'median':costs}
    for trial in range(3):variants[f'trial{trial}']={s['level']:s for s in samples if s['trial']==trial}
    endpoints=[('low_gap',m13['online_segment_seconds']['min'],m43['online_segment_seconds']['max']),
               ('median',m13['online_segment_seconds']['median'],m43['online_segment_seconds']['median']),
               ('high_gap',m13['online_segment_seconds']['max'],m43['online_segment_seconds']['min'])]
    for name,cost in variants.items():
        left=score(events,p13,cost)['rotation_cost_estimate_seconds'];right=score(events,p43,cost)['rotation_cost_estimate_seconds']
        for label,a,b in endpoints:
            values=[r['total_seconds']-r['online_seconds']+b+(a-b)*(feature_cost(traits[r['keys']],cost)-right)/(left-right) for r in rows]
            winner=min(range(len(values)),key=lambda i:values[i])
            sensitivity.append(dict(probe=name,endpoints=label,best_keys=rows[winner]['keys'],totals=values))
    # A direct key gives length 1; every unselected target has length >=2.
    # This bounds unexplored giant subsets beyond the exhaustive size limit.
    weights={}
    for e in events:
        if e['kind']=='single':
            t=e['indices'][0];weights[t]=weights.get(t,0)+costs[e['level']]['single_seconds']
    ordered=sorted(weights.values(),reverse=True);bounds=[]
    for g in range(9,30):
        lb=2*sum(ordered)-sum(ordered[:g]);options=[]
        for s in spatial:
            k=s['count']+g
            fixed=rows[k-1]['total_seconds']-rows[k-1]['online_seconds']
            options.append(fixed+m43['online_segment_seconds']['median']+slope*(lb+s['cost']-c43))
        bounds.append(dict(giant_keys=g,total_lower_bound_seconds=min(options)))
    out=new_dir(output);(out/'policies').mkdir()
    for k,paths in path_sets.items():
        row=rows[k-1];lines=['FXKEYROUTES1',str(k),' '.join(map(str,row['indices'])),str(len(targets))]
        lines += [f'{t} {len(paths[t])} '+' '.join(map(str,paths[t])) for t in targets]
        (out/'policies'/f'keys{k}.txt').write_text('\n'.join(lines)+'\n',encoding='ascii')
    result=dict(scope=f'one image, new keys, {mbps:g} Mbps serial payload transfer; CPU only',mbps=mbps,
                best_keys=best['keys'],best_total_seconds=best['total_seconds'],best_indices=best['indices'],
                original13_total_seconds=original13_total,
                context_seconds=context,client_seconds=client,preparation_seconds=preparation,
                input_output_bytes=ctbytes,byte_per_rotation_key=unitbytes,keygen_seconds_per_extra_key=unitgen,
                calibration_slope=slope,rows=rows,sensitivity=sensitivity,
                sensitivity_best_keys=sorted({s['best_keys'] for s in sensitivity}),large_budget_lower_bounds=bounds,
                large_subset_enumerations=sum(r['evaluated'] for r in giant if r['exhaustive']),
                original13=m13,original43=m43,
                provenance={str(p):sha(p) for p in (search,profile/'schedule.jsonl',profile/'costs.jsonl',baseline/'report/summary.json',Path(__file__))})
    if validation:
        metric=read(validation/'metrics.json');setup=read(validation/'setup.json')
        row=rows[metric['rotation_keys']-1]
        assert metric['precision_pass'] and metric['counts_match'] and setup['rotation_indices']==row['indices']
        assert (metric['physical_rotations'],metric['explicit_hoists'])==(row['physical_rotations'],row['explicit_hoists'])
        assert setup['session_upload_bytes']==row['session_key_bytes']
        assert metric['input_ciphertext_bytes']+metric['output_ciphertext_bytes']==ctbytes
        network=(setup['session_upload_bytes']+metric['input_ciphertext_bytes']+metric['output_ciphertext_bytes'])/rate
        fixed=setup['context_seconds']+setup['total_keygen_seconds']+metric['encryption_seconds']+metric['decryption_seconds']+network
        result['validation']=dict(directory=str(validation),metrics=metric,setup=setup,communication_seconds=network,
                                  total_online_measured_plus_network=fixed+metric['online_segment_seconds'],
                                  total_wall_measured_plus_network=fixed+metric['server_wall_seconds'],
                                  predicted_online_seconds=row['online_seconds'],
                                  online_prediction_error_seconds=metric['online_segment_seconds']-row['online_seconds'],
                                  online_prediction_error_percent=100*(metric['online_segment_seconds']/row['online_seconds']-1),
                                  peak_rss_gib=metric['peak_rss_kib']/1024**2)
        result['provenance'].update({str(p):sha(p) for p in (validation/'metrics.json',validation/'setup.json',validation/'context.json')})
    save(out/'summary.json',result)
    fields=['keys','keygen_seconds','communication_seconds','online_seconds','total_seconds','total_with_preparation_seconds','physical_rotations','explicit_hoists','max_route_length','family','indices']
    with (out/'curve.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    lines=['# One-image rotation-key search including fewer than 13 keys','',
           f'Point-estimate minimum: **{best["keys"]} keys**, **{best["total_seconds"]:.2f} s** excluding public preparation; **{best["total_with_preparation_seconds"]:.2f} s** including it.',
           f'Sensitivity scenarios select {result["sensitivity_best_keys"]} keys; these scenarios are not statistical confidence intervals.',
           f'Selected canonical offsets: `{best["indices"]}`. Maximum composed route: {best["max_route_length"]} rotations.', '',
           '| Keys | Keygen s | All payload communication s | Inference s, prep excluded | Total s | Total with prep s | Physical rotations | Max route |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f'| {r["keys"]} | {r["keygen_seconds"]:.2f} | {r["communication_seconds"]:.2f} | {r["online_seconds"]:.2f} | {r["total_seconds"]:.2f} | {r["total_with_preparation_seconds"]:.2f} | {r["physical_rotations"]} | {r["max_route_length"]} |')
    lines += ['', '## Assumptions and search scope','',
              'Total = context creation + key generation + client encryption/decryption + transfer of context, relinearization keys, rotation keys, and input/output ciphertexts + inference. The common public preparation time is listed separately. The secret key stays with the client; the server does not need the public encryption key in this evaluator.',
              f'{mbps:g} Mbps means {rate:,.0f} payload bytes/s in both directions. No real network traffic was sent. Packet framing, RTT, serialization/deserialization CPU time, compression and scheduling overlap are excluded; this is not a complete measured deployment latency.',
              'Inference predictions reuse measured CPU costs at 24 levels and calibration against the original 13/43 full-model measurements. Key bytes and generation times below 13 are extrapolated from those measurements, except where a validation run measures them explicitly. Optimized 13-key rows here may differ from the original fixed 13-key basis.',
              'The allowed generators are the original 43 required offsets. All 1-key and 2-key subsets were enumerated using full-slot shortest routes. Spatial subsets were enumerated within ±1..±7, using a bounded [-14,14] search. All channel-generator subsets of sizes 1..8 were enumerated in the cyclic group of 256 channel positions. Larger channel sets use additions/exchanges, and a direct/unselected-target lower bound is recorded.',
              'The two-group candidates are additionally checked using full-slot routes with forward additions and 1-for-1 exchanges for budgets 3..14. This is not an exhaustive global subset/route optimization for budgets >=3. Shortest-path tie ordering, prefix sharing, the candidate pool, and cache effects can change the estimated optimum.',
              'Very small budgets can require thousands of composed rotations. Their times are cost-model extrapolations, not executed inference or accuracy guarantees. Holding security parameters and levels fixed does not guarantee unchanged CKKS error after long compositions.', '',
              '## Reference and validation','',
              f'Original 13-key measured online inference: {m13["online_segment_seconds"]["median"]:.2f} s. Original 43-key: {m43["online_segment_seconds"]["median"]:.2f} s. Common preparation median: {preparation:.2f} s. These are separate from the optimized-budget estimates above.',
              f'The original fixed 13-key basis has a total estimate of {original13_total:.2f} s excluding preparation. The reselected 13-key row above uses different keys/routes.',
              f'One extra key costs {unitbytes/rate+unitgen:.2f} s for transfer plus generation. Seven/eight-key totals differ by {rows[7]["total_seconds"]-rows[6]["total_seconds"]:.2f} s; budgets 7–10 span {max(r["total_seconds"] for r in rows[6:10])-min(r["total_seconds"] for r in rows[6:10]):.2f} s in this model.']
    if validation:
        v=result['validation'];m=v['metrics']
        lines += ['',f'One CPU full-model validation run at {m["rotation_keys"]} keys: online {m["online_segment_seconds"]:.2f} s; wall {m["server_wall_seconds"]:.2f} s; max error {m["vs_fp64"]["max_abs_pixels"]:.8f} pixel; RMSE {m["vs_fp64"]["rmse_pixels"]:.8f} pixel.',
                  f'Measured client/setup/server times plus modeled {mbps:g} Mbps communication: {v["total_online_measured_plus_network"]:.2f} s excluding preparation, {v["total_wall_measured_plus_network"]:.2f} s including it. A single validation run is not enough to rank near-tied budgets.',
                  f'Online prediction residual: {v["online_prediction_error_seconds"]:+.2f} s ({v["online_prediction_error_percent"]:+.2f}%). Peak process RSS: {v["peak_rss_gib"]:.3f} GiB. Binary key and ciphertext sizes, physical rotation/hoist counts, precision gates, and final level all passed checks.']
    lines += ['','![Key budget curve](curve.png)','']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    from ablation.plotting import pyplot,finish
    plt=pyplot();fig,axes=plt.subplots(1,2,figsize=(11,4.3))
    for ax,selected in zip(axes,(rows,[r for r in rows if 4<=r['keys']<=16])):
        ax.plot([r['keys'] for r in selected],[r['total_seconds'] for r in selected],'-o',ms=3,color='#147f86')
        ax.set(xlabel='Number of rotation keys',ylabel='One-image total (seconds)');ax.grid(alpha=.2)
    axes[0].set_yscale('log');axes[0].set_title('1–43 keys (log scale)')
    axes[1].set_title('Low-budget region (linear scale)')
    axes[1].scatter([best['keys']],[best['total_seconds']],color='#b74345',zorder=5)
    axes[1].annotate(f'{best["keys"]} keys: {best["total_seconds"]:.1f} s',(best['keys'],best['total_seconds']),xytext=(12,16),textcoords='offset points')
    axes[1].scatter([13],[original13_total],marker='x',color='#846345',zorder=5)
    axes[1].annotate('Original fixed 13-key basis',(13,original13_total),xytext=(-110,12),textcoords='offset points',fontsize=8)
    fig.suptitle(f'Fresh session, one image, {mbps:g} Mbps — cost-model estimates; public preparation excluded',fontsize=11)
    finish(fig,out/'curve.svg',plt)
    print(json.dumps({k:result[k] for k in ('best_keys','best_total_seconds','best_indices','sensitivity_best_keys','large_subset_enumerations')},indent=2))
    print('REPORT',out)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True)
    a=sub.add_parser('prepare');a.add_argument('--profile',type=Path,required=True);a.add_argument('--output',type=Path,required=True)
    b=sub.add_parser('report')
    for arg in ('search','profile','baseline','output'):b.add_argument('--'+arg,type=Path,required=True)
    b.add_argument('--mbps',type=float,default=100);b.add_argument('--validation',type=Path)
    args=p.parse_args()
    if args.mode=='prepare':prepare(args.profile,args.output)
    else:
        if args.mbps<=0:p.error('Bandwidth must be positive')
        report(args.search,args.profile,args.baseline,args.output,args.mbps,args.validation)
