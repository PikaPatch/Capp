"""Small on-disk records shared by the controller and scientific CLIs."""
import hashlib
import json
import os
from pathlib import Path
import tempfile


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                     delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(value, f, ensure_ascii=True, allow_nan=False)
            f.write('\n')
            f.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def checksum(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


class StageProgress:
    def __init__(self, path):
        self.path = path
        self.state = {'status': 'running', 'stage': 'starting', 'percent': 0}
        self.update()

    def update(self, **changes):
        self.state.update(changes)
        if self.path is not None:
            write_json(self.path, self.state)
