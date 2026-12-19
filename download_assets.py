"""Download private release data with GitHub CLI, or verify a manually downloaded ZIP."""
import argparse
import hashlib
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1048576),b''):h.update(chunk)
    return h.hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--archive',type=Path);args=parser.parse_args()
    manifest=json.loads((ROOT/'configs/assets.json').read_text())
    if args.archive:
        archive=args.archive.resolve()
    else:
        if not shutil.which('gh'):raise SystemExit('Install GitHub CLI and run gh auth login, or download the release ZIP in your browser and use --archive /path/to/frozen-inputs.zip')
        cache=ROOT/'.cache';cache.mkdir(exist_ok=True);archive=cache/manifest['asset']
        if not archive.exists():subprocess.run(['gh','release','download',manifest['tag'],'--repo',manifest['repository'],'--pattern',manifest['asset'],'--dir',str(cache)],check=True)
    if digest(archive)!=manifest['sha256']:raise SystemExit('Archive checksum mismatch; nothing was extracted.')
    expected={entry['path']:entry for entry in manifest['files']}
    with zipfile.ZipFile(archive) as source:
        if set(source.namelist())!=set(expected):raise SystemExit('Unexpected archive members.')
        for info in source.infolist():
            target=(ROOT/info.filename).resolve()
            if not target.is_relative_to(ROOT):raise SystemExit('Unsafe archive path.')
            if target.exists():
                if digest(target)!=expected[info.filename]['sha256']:raise SystemExit(f'Existing file differs; refusing to overwrite: {info.filename}')
                continue
            data=source.read(info)
            if hashlib.sha256(data).hexdigest()!=expected[info.filename]['sha256']:raise SystemExit(f'File checksum mismatch: {info.filename}')
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
    print(f"Verified and installed {len(expected)} frozen input files.")

if __name__=='__main__':main()
