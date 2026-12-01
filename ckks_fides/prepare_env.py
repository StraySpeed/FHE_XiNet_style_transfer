"""Install an isolated, pinned CPU build environment in WSL; never run GPU code."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import urllib.request

BASE = Path.home() / 'fhe-xinet-fides-v1'
FIDES_COMMIT = 'ba79c3c2f66b8c57ad615f3ea0fa6daacea223ad'


def run(*args, cwd=None):
    print('RUN', *map(str, args), flush=True)
    subprocess.run(list(map(str, args)), cwd=cwd, check=True)


def main():
    BASE.mkdir(exist_ok=True)
    downloads = BASE / 'downloads'
    downloads.mkdir(exist_ok=True)
    cuda = BASE / 'cuda-12.8'
    cuda.mkdir(exist_ok=True)
    base_url = 'https://developer.download.nvidia.com/compute/cuda/redist/'
    manifest = json.load(urllib.request.urlopen(base_url + 'redistrib_12.8.1.json'))
    (downloads / 'redistrib_12.8.1.json').write_text(json.dumps(manifest, indent=2))
    for component in ('cuda_nvcc', 'cuda_cudart', 'cuda_cccl', 'cuda_nvml_dev'):
        item = manifest[component]['linux-x86_64']
        archive = downloads / Path(item['relative_path']).name
        if not archive.exists():
            print('DOWNLOAD', component, item['size'], flush=True)
            urllib.request.urlretrieve(base_url + item['relative_path'], archive)
        assert hashlib.sha256(archive.read_bytes()).hexdigest() == item['sha256']
        marker = cuda / ('.installed-' + component)
        if marker.exists():
            continue
        extracted = downloads / component
        extracted.mkdir(exist_ok=True)
        with tarfile.open(archive) as tar:
            tar.extractall(extracted, filter='data')
        roots = list(extracted.iterdir())
        assert len(roots) == 1
        shutil.copytree(roots[0], cuda, dirs_exist_ok=True)
        marker.write_text(item['sha256'])
    if not (cuda / 'lib64').exists():
        (cuda / 'lib64').symlink_to('lib', target_is_directory=True)
    run(cuda / 'bin/nvcc', '--version')
    fides = BASE / 'FIDESlib'
    if not fides.exists():
        run('git','clone','--no-checkout','https://github.com/CAPS-UMU/FIDESlib.git',fides)
        run('git','checkout','--detach',FIDES_COMMIT,cwd=fides)
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=fides,text=True).strip()==FIDES_COMMIT
    run('git', 'submodule', 'update', '--init', '--recursive', 'nvtx', cwd=fides)
    source = BASE / 'openfhe-src'
    if not source.exists():
        run('git','clone','--depth','1','--branch','v1.6.1',
            'https://github.com/openfheorg/openfhe-development.git',source)
    marker = source / '.fides-patch-applied'
    patch = fides / 'deps/fideslib-1.6.1-compile.patch'
    if not marker.exists():
        run('git','apply','--check',patch,cwd=source)
        run('git','apply',patch,cwd=source)
        marker.write_text(hashlib.sha256(patch.read_bytes()).hexdigest())
    run('cmake','-S',source,'-B',BASE/'openfhe-build',
        '-DCMAKE_BUILD_TYPE=Release','-DBUILD_STATIC=ON','-DBUILD_SHARED=ON',
        '-DWITH_NATIVEOPT=OFF','-DWITH_OPENMP=ON','-DNATIVE_SIZE=64','-DMATHBACKEND=4',
        '-DBUILD_UNITTESTS=OFF','-DBUILD_EXAMPLES=OFF','-DBUILD_BENCHMARKS=OFF',
        '-DCMAKE_INSTALL_PREFIX='+str(BASE/'openfhe-install'))
    run('cmake','--build',BASE/'openfhe-build','-j','2')
    run('cmake','--install',BASE/'openfhe-build')
    run('cmake','-S',fides,'-B',BASE/'fides-build','-DCMAKE_BUILD_TYPE=Release',
        '-DCUDA_PATH='+str(cuda),'-DFIDESLIB_ARCH=86-real',
        '-DOPENFHE_INSTALL_PREFIX='+str(BASE/'openfhe-install'),
        '-DFIDESLIB_INSTALL_PREFIX='+str(BASE/'fides-install'),
        '-DFIDESLIB_INSTALL_OPENFHE=OFF','-DFIDESLIB_COMPILE_TESTS=OFF',
        '-DFIDESLIB_COMPILE_BENCHMARKS=OFF')
    run('cmake','--build',BASE/'fides-build','--target','fideslib','-j','2')
    run('cmake','--install',BASE/'fides-build')
    print('ENVIRONMENT_READY', flush=True)


if __name__ == '__main__':
    main()
