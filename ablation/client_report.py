"""Summarize the local client probe without claiming a network/full-HE run."""
import json
from pathlib import Path
from ablation.common import save


def report(root):
    root = Path(root)
    measurements = root / 'measurements'
    setup = json.loads((measurements / 'setup.json').read_text(encoding='utf-8'))
    protocol = json.loads((root / 'protocol.json').read_text(encoding='utf-8'))
    rows = [json.loads((measurements / (s['id'] + '.json')).read_text(encoding='utf-8')) for s in protocol['samples']]
    assert all(r['input_serialization_coefficients_unchanged'] for r in rows)
    assert len({(r['input_ciphertext_bytes'], r['output_ciphertext_bytes']) for r in rows}) == 1
    up, down = rows[0]['input_ciphertext_bytes'], rows[0]['output_ciphertext_bytes']
    session = setup['minimal_session_upload_bytes']
    transfer = [dict(mbps=b, request_seconds=(up+down)*8/(b*1e6),
                     session_seconds=session*8/(b*1e6)) for b in (10, 100, 1000)]
    summary = dict(protocol=protocol, setup=setup, samples=rows, ideal_transfer_lower_bounds=transfer,
                   network_measured=False, full_encrypted_inference_executed=False)
    save(root / 'summary.json', summary)
    lines = ['# Client and communication audit', '',
             'OpenFHE 1.5.0; CPU, two threads; Spaghetti 3k packing at 128 x 128.', '',
             '**This is a client-only probe, not a full encrypted model run or a network benchmark.**',
             'Input encryption is measured on the two preserved inputs. Output ciphertexts encrypt the preserved plaintext reference directly at level 29 (two components, scale degree 1). They match the deployed output layout, not its accumulated inference noise. Historical end-to-end inference logs remain the source for actual inference-output decryption timings/errors.', '',
             '## Communication volume', '',
             '| Object | Bytes | MiB | Frequency |', '|---|---:|---:|---|']
    objects = [('Input ciphertext vector', up, 'Each request'), ('Output ciphertext vector (level-matched)', down, 'Each response'),
               ('Context', setup['context_bytes'], 'Session / key lifetime'),
               ('Relinearization keys', setup['relinearization_key_bytes'], 'Session / key lifetime'),
               ('Rotation keys (43)', setup['rotation_key_bytes'], 'Session / key lifetime'),
               ('Public key', setup['public_key_bytes_optional_upload'], 'Optional; not required by this server evaluator'),
               ('Secret key', setup['secret_key_bytes_client_only'], 'Client storage only; never transmitted')]
    for name, size, frequency in objects:
        lines.append(f'| {name} | {size:,} | {size/2**20:.4f} | {frequency} |')
    lines += ['', f'Minimal initial upload (context + evaluation keys): **{session/2**30:.4f} GiB**.',
              f'Steady request + response: **{(up+down)/2**20:.4f} MiB**. Plain RGB input is 49,152 bytes.',
              'Binary, uncompressed OpenFHE serialization; independent objects include their own archive/context metadata. Ciphertexts are serialized to memory and deserialized; the counting sink is verified against the real buffer length. Keys pass through the same serializer into a counting sink without allocating or writing a multi-GB blob. Key counting time is not a network or memory-copy serialization benchmark.', '',
              '## Client timings', '',
              'Per-image medians in milliseconds. Crypto/codec: 20 measured iterations after two warmups by default. Postprocessing: 1,000 iterations after ten warmups, CPU FP64.', '',
              '| Operation | ' + ' | '.join(r['sample'] for r in rows) + ' |', '|---|' + '---:|'*len(rows)]
    for key, title in [('encode_encrypt', 'CKKS encode + encrypt'),
                       ('input_serialize_to_memory', 'Input serialization'), ('input_deserialize', 'Input deserialization'),
                       ('output_serialize_to_memory', 'Output serialization'), ('output_deserialize', 'Output deserialization'),
                       ('decrypt_decode_unpack', 'Decrypt + decode + unpack (level-matched probe)'),
                       ('actual_affine_clip_round_rgb', 'Actual affine + clip + round + RGB'),
                       ('hypothetical_sigmoid_rgb_not_model', 'Hypothetical sigmoid + RGB (not model behavior)')]:
        values = ' | '.join(f"{r['timings'][key]['median_seconds']*1000:.4f}" for r in rows)
        lines.append(f'| {title} | {values} |')
    lines += ['', 'The selected student outputs raw normalized BGR. Its display conversion is `(y+1)*127.5`, then clipping, rounding and RGB reordering; there is no final sigmoid. The sigmoid timing is an isolated what-if kernel, not an alternative output or a model accuracy test. File encoding/writing, image loading/resizing, and network protocol overhead are excluded.', '',
              '## Ideal bandwidth-only estimates (not measurements)', '',
              '| Link rate (Mbps) | Request + response (s) | Initial context + evaluation keys (s) |', '|---:|---:|---:|']
    for r in transfer:
        lines.append(f"| {r['mbps']} | {r['request_seconds']:.4f} | {r['session_seconds']:.4f} |")
    lines += ['', 'Assumes equal sustained uplink/downlink rate; no TLS/TCP headers, RTT, loss, contention or serialization time. With asymmetric rates, use `8*input_bytes/uplink_bps + 8*output_bytes/downlink_bps`. Keys are reusable for the same client key pair and supported context/rotations; do not charge a fresh key upload for every image.',
              'Request latency should include client encoding/encryption, serialization/deserialization on both endpoints, both network transfers, server wall time, and client decryption/postprocessing. Preparation-excluded segment sums are a second metric, not measured resident-cache service latency.', '']
    (root / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    return summary
