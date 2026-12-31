"""Build a source ZIP and verify each archived byte against its source hash."""
from pathlib import Path
import hashlib
import json
import zipfile


def package(destination=None):
    root=Path(__file__).resolve().parents[1]
    dest=Path(destination or root.parent/'prior-reversion.zip')
    paths=[p for p in root.rglob('*') if p.is_file() and
           not any(x in p.relative_to(root).parts for x in ('.git','__pycache__','.pytest_cache','runs'))
           and not p.name.endswith(('.pyc','.tmp','.zip'))]
    entries={str(Path(root.name)/p.relative_to(root)).replace('\\','/'):p for p in paths}
    hashes={name:hashlib.sha256(p.read_bytes()).hexdigest() for name,p in sorted(entries.items())}
    with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name,p in sorted(entries.items()):
            z.write(p,name)
        for directory in ('data/external','data/processed','figures'):
            z.writestr(root.name+'/'+directory+'/',b'')
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        for name,sha in hashes.items():
            assert hashlib.sha256(z.read(name)).hexdigest()==sha
    checks=dict(archive_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),files=hashes)
    dest.with_suffix('.sha256.json').write_text(json.dumps(checks,indent=2)+'\n',encoding='utf8')
    print(dest,len(paths),'verified files',dest.stat().st_size,'bytes')


if __name__=='__main__':
    package()
