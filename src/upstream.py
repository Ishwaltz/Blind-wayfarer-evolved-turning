"""Fetch and verify the exact upstream source; do not redistribute or relicense it."""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def ensure_upstream():
    manifest = json.loads((ROOT/'configs/upstream.json').read_text())
    directory = ROOT/'.upstream/simulator'
    directory.mkdir(parents=True,exist_ok=True)
    for name,expected in manifest['files'].items():
        path=directory/name
        if not path.exists():
            url=f"https://raw.githubusercontent.com/{manifest['repository']}/{manifest['commit']}/simulator/{name}"
            with urllib.request.urlopen(url,timeout=30) as response: data=response.read()
            if hashlib.sha256(data).hexdigest()!=expected: raise RuntimeError(f'Upstream checksum mismatch: {name}')
            path.write_bytes(data)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected: raise RuntimeError(f'Modified upstream file: {name}')
    sys.path.insert(0,str(directory))
    return directory

if __name__=='__main__': print(ensure_upstream())
