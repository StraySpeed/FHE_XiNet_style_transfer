"""CPU-only 43-key versus 13-key full inference comparison, in fresh processes."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ablation.common import new_dir, save, sha, source_hashes
from ablation.run import native, linux


def execute(binary,mode,keys,payload,sample,output,log,timeout):
    command=native(['timeout','--signal=TERM','--kill-after=15s',str(timeout),
                    'env','OMP_NUM_THREADS=2','OPENBLAS_NUM_THREADS=2','CUDA_VISIBLE_DEVICES=',
                    '/usr/bin/time','-v',linux(binary),mode,str(keys),linux(payload/'weights.bin'),linux(payload/sample),linux(output)])
    start=time.monotonic()
    with log.open('w',encoding='utf-8') as f:
        result=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,check=False)
    return dict(returncode=result.returncode,wall_seconds=time.monotonic()-start,command=command,
                status='completed' if result.returncode==0 else 'failed')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--payload',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--binary',type=Path,default=ROOT/'ablation/build/xinet_rotation_keys')
    p.add_argument('--repeats',type=int,default=2)
    p.add_argument('--timeout-seconds',type=int,default=3600)
    args=p.parse_args()
    if args.repeats<1 or args.timeout_seconds<1:p.error('Positive repeats and timeout required')
    payload=args.payload.resolve();manifest=json.loads((payload/'manifest.json').read_text(encoding='utf-8'))
    for name,digest in manifest['files'].items():
        if sha(payload/name)!=digest:raise ValueError('Payload changed: '+name)
    if manifest['input_shape'] != [3,128,128] or manifest['step']!=3000:
        raise ValueError('This protocol requires the preserved 128x128 3k model')
    names=[s['payload'] for s in manifest['samples']]
    if len(names)!=2:raise ValueError('This comparison requires exactly two images')
    output=new_dir(args.output);(output/'logs').mkdir();(output/'runs').mkdir()
    protocol=dict(cpu_only=True,threads=2,repeats_per_input=args.repeats,payload=str(payload),
                  payload_manifest_sha256=sha(payload/'manifest.json'),binary_sha256=sha(args.binary),source_hashes=source_hashes(),
                  key_policy='Fresh independent client key pair per subprocess; no paired randomness',
                  order_policy='ABBA by image, reversed each repeat',micro=[],jobs=[],
                  timing='Actual server wall and streamed-public-preparation-excluded segments; not resident-cache latency',
                  shared='Spaghetti 3k final.pt, full graph, Q/P/N, optimized encoder, fused multiply-add, BSGS-128, folding, delayed rescaling, tile 8')
    save(output/'protocol.json',protocol)
    for keys in (43,13):
        name=f'micro_keys{keys}';print('START',name,flush=True)
        result=execute(args.binary,'micro',keys,payload,names[0],output/name,output/'logs'/f'{name}.log',args.timeout_seconds)
        protocol['micro'].append(dict(keys=keys,**result));save(output/'protocol.json',protocol)
        print('MICRO',keys,result['status'],flush=True)
        if result['returncode']:return result['returncode']
    for repeat in range(args.repeats):
        for i,sample in enumerate(names):
            order=(43,13) if (repeat+i)%2==0 else (13,43)
            for keys in order:
                name=f'keys{keys}_{Path(sample).stem}_r{repeat}'
                job=dict(id=name,keys=keys,sample=Path(sample).stem,repeat=repeat,status='running')
                protocol['jobs'].append(job);save(output/'protocol.json',protocol)
                print('START',name,flush=True)
                job.update(execute(args.binary,'run',keys,payload,sample,output/'runs'/name,output/'logs'/f'{name}.log',args.timeout_seconds))
                save(output/'protocol.json',protocol);print('END',name,job['status'],flush=True)
                if job['returncode']:return job['returncode']
    from ablation.rotation_report import report
    report(output)
    return 0


if __name__=='__main__':raise SystemExit(main())
