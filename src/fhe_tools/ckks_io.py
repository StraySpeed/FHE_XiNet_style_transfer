"""Plain tensor interchange and unclipped error checks for CKKS inference."""
import math
from pathlib import Path
import struct
import numpy as np


def write_tensors(path, tensors):
    """Write ordinary FP64 arrays, not encoded CKKS plaintexts."""
    with Path(path).open('xb') as stream:
        stream.write(b'FXCKKS1\0')
        stream.write(struct.pack('<I', len(tensors)))
        for name, tensor in tensors.items():
            name = name.encode('utf-8')
            array = np.ascontiguousarray(tensor, dtype='<f8')
            stream.write(struct.pack('<I', len(name)))
            stream.write(name)
            stream.write(struct.pack('<I', array.ndim))
            stream.write(struct.pack('<' + 'I' * array.ndim, *array.shape))
            stream.write(struct.pack('<Q', array.size))
            stream.write(array.tobytes())


def read_tensors(path):
    result = {}
    with Path(path).open('rb') as stream:
        def take(size):
            data = stream.read(size)
            if len(data) != size:
                raise ValueError('Truncated CKKS tensor payload')
            return data

        def integer(code):
            return struct.unpack(code, take(struct.calcsize(code)))[0]

        if take(8) != b'FXCKKS1\0':
            raise ValueError('Invalid CKKS tensor payload')
        for _ in range(integer('<I')):
            name = take(integer('<I')).decode('utf-8')
            shape = tuple(integer('<I') for _ in range(integer('<I')))
            count = integer('<Q')
            if count != math.prod(shape) or name in result:
                raise ValueError('Invalid tensor shape or duplicate name')
            result[name] = np.frombuffer(take(count * 8), dtype='<f8').reshape(shape).copy()
        if stream.read(1):
            raise ValueError('Trailing data in CKKS tensor payload')
    return result


def error(actual, reference):
    actual, reference = np.asarray(actual, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    if actual.shape != reference.shape or not actual.size:
        raise ValueError('Output and reference shapes must match and be nonempty')
    delta = (actual - reference) * 127.5
    return dict(max_abs_pixels=float(np.abs(delta).max()),
                rmse_pixels=float(np.sqrt(np.mean(delta * delta))),
                mae_pixels=float(np.abs(delta).mean()))


def acceptable(errors):
    return (all(math.isfinite(v) for v in errors.values())
            and errors['max_abs_pixels'] < .1 and errors['rmse_pixels'] < .01)
