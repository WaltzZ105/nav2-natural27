"""Check the release used by the two-GPU training recipe."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

MANIFEST_SHA = '25d14e8d85e0f95209485f49094bc363e93aa620ddfaecc7d0ab43f18a8cebad'
ALPHABET = 'FLRS'


def action_targets(frame):
    target = np.full((27, 4), -100, dtype=np.int64)
    active = frame['cells'] != 255
    codes = frame['codes'][active].astype(np.int64)
    codes[codes == 255] = -100
    target[frame['cells'][active]] = codes
    return target


def verify(path, expected):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f'Unexpected SHA256 for {path}')


def validate(release):
    manifest = release / 'manifest.json'
    verify(manifest, MANIFEST_SHA)
    for name, checksum in json.loads(manifest.read_text())['files'].items():
        verify(release / name, checksum)
    shards = json.loads((release / 'shards.json').read_text())
    for shard in shards:
        verify(release.parent / shard['archive'], shard['sha256'])
    print(f'Validated Natural27 labels and {len(shards):,} shared RGB shards.', flush=True)


if __name__ == '__main__':
    validate(Path(sys.argv[1]))
