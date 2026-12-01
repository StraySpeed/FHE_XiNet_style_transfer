"""Build both adapters in the isolated WSL prefix; never launches GPU work."""
import argparse
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]
BASE=Path.home() / 'fhe-xinet-fides-v1'


def run(*args):
    print(' '.join(map(str,args)),flush=True)
    subprocess.run(list(map(str,args)),cwd=ROOT,check=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-env',action='store_true')
    args=parser.parse_args()
    if args.prepare_env:
        run('python3',ROOT/'ckks_fides/prepare_env.py')
    run('cmake','-S',ROOT/'ckks_fides','-B',BASE/'app-cpu150',
        '-DOpenFHE_DIR=/usr/local/lib/OpenFHE','-DCMAKE_BUILD_TYPE=Release')
    run('cmake','--build',BASE/'app-cpu150','-j2')
    run('cmake','-S',ROOT/'ckks_fides','-B',BASE/'app-gpu','-DFX_FIDES=ON',
        '-Dfideslib_DIR='+str(BASE/'fides-install/share/fideslib/cmake'),
        '-DOpenFHE_DIR='+str(BASE/'openfhe-install/lib/OpenFHE'),
        '-DCUDAToolkit_ROOT='+str(BASE/'cuda-12.8'),'-DCMAKE_BUILD_TYPE=Release')
    run('cmake','--build',BASE/'app-gpu','-j2')


if __name__=='__main__':
    main()
