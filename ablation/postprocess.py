"""Benchmark the actual Python display path on preserved decrypted outputs (CPU)."""
import argparse
import io
import json
from pathlib import Path
import platform
import statistics
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, nargs='+', required=True, help='Existing raw normalized BGR decrypted.f64 files')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=1000)
    args = parser.parse_args()
    if args.repeats < 2 or args.output.exists():
        parser.error('Use at least two repeats and a new output file')
    import numpy as np
    import torch
    from PIL import Image
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)

    def pixels(x, sigmoid=False):
        y = x.sigmoid()*255 if sigmoid else (x+1)*127.5
        return y[0].flip(0).permute(1,2,0).clamp(0,255).round().byte().numpy()

    results=[]
    with torch.inference_mode():
        for path in args.inputs:
            data=np.fromfile(path,dtype='<f8')
            if data.size != 3*128*128 or not np.isfinite(data).all():
                raise ValueError('Expected finite 3x128x128 decrypted values')
            x=torch.from_numpy(data.reshape(1,3,128,128).copy()).float()
            stages={}
            for name,fn in [('actual_affine_clip_round_rgb',lambda:pixels(x)),
                            ('hypothetical_sigmoid_not_model',lambda:pixels(x,True))]:
                samples=[]
                for i in range(-20,args.repeats):
                    start=time.perf_counter_ns();rgb=fn();elapsed=(time.perf_counter_ns()-start)/1e9
                    if i>=0:samples.append(elapsed)
                stages[name]=dict(median_seconds=statistics.median(samples),min_seconds=min(samples),max_seconds=max(samples),samples_seconds=samples)
            # Report PNG compression separately; there is no file-system I/O.
            image=Image.fromarray(pixels(x));samples=[]
            for i in range(-5,100):
                start=time.perf_counter_ns();buffer=io.BytesIO();image.save(buffer,format='PNG');elapsed=(time.perf_counter_ns()-start)/1e9
                if i>=0:samples.append(elapsed)
            stages['png_encode_to_memory']=dict(median_seconds=statistics.median(samples),min_seconds=min(samples),max_seconds=max(samples),samples_seconds=samples)
            results.append(dict(input=str(path.resolve()),dtype='float32',shape=[1,3,128,128],timings=stages))
    output=dict(device='cpu',threads=2,platform=platform.platform(),torch_version=torch.__version__,repeats=args.repeats,
                formula='(y+1)*127.5; BGR->RGB, CHW->HWC, clamp, round, uint8, numpy',
                sigmoid_is_hypothetical=True,full_model_reexecuted=False,results=results)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(output,indent=2,ensure_ascii=False),encoding='utf-8')
    for r in results:print(Path(r['input']).parent.name,{k:round(v['median_seconds']*1e3,4) for k,v in r['timings'].items()})


if __name__=='__main__':
    main()
