import hashlib
import json
import os
import tempfile
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(obj):
    return digest(json.dumps(obj, sort_keys=True, allow_nan=False).encode())


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(data, str):
        data = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False, encoding='utf8',
                                     newline='\n', suffix='.tmp') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


class Store:
    """A single writer. Interruptions leave at most an ignored temporary file."""
    def __init__(self, root, identity):
        self.root = Path(root)
        p = self.root / 'identity.json'
        if p.exists() and read(p) != identity:
            raise ValueError('Run identity changed. Use a new run directory.')
        if not p.exists():
            write(p, identity)
        self.key = fingerprint(identity)

    def get(self, group, name):
        p = self.root / group / (name + '.json')
        if p.exists():
            obj = read(p)
            if obj['key'] != self.key or obj['checksum'] != fingerprint(obj['record']):
                raise ValueError(f'Corrupt or foreign record {p}')
            return obj['record']

    def save(self, group, name, record):
        existing = self.get(group, name)
        if existing is not None and record != existing:
            raise ValueError('Refusing to overwrite completed observation')
        if existing is None:
            write(self.root / group / (name + '.json'),
                  dict(key=self.key, checksum=fingerprint(record), record=record))
        return record
