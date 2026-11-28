"""Build the source archive and demonstration dataset."""
from pathlib import Path
import argparse
import hashlib
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def release_files():
    fixed = ['LICENSE', 'LICENSE-DATA', 'CITATION.cff', '.zenodo.json', 'README.md',
             'THIRD_PARTY_NOTICES.md', 'pyproject.toml', 'MANIFEST.in',
             '.gitignore', '.gitattributes']
    selected = {ROOT / name for name in fixed}
    for directory, suffixes in {
        'src/picsynth': {'.py'}, 'recipes': {'.yaml'},
        'scripts': {'.py'}, 'tests': {'.py', '.yaml'},
        'examples/demo': {'.yaml', '.json', '.gds', '.jpg', '.svg'},
    }.items():
        selected.update(p for p in (ROOT / directory).rglob('*') if p.is_file() and p.suffix in suffixes)
    if not (ROOT / 'examples/demo/CHECKS.json').is_file():
        raise ValueError('Missing demo asset checksums')
    for path in selected:
        if not path.is_file() or not path.resolve().is_relative_to(ROOT.resolve()):
            raise ValueError(f'Missing or external release asset: {path}')
        relative = path.relative_to(ROOT).as_posix()
        if path.suffix.lower() in {'.gds', '.gdsii', '.oas', '.oasis'} and relative != 'examples/demo/demo.gds':
            raise ValueError(f'Unexpected CAD asset: {relative}')
    return sorted(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    version = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))['project']['version']
    prefix = f'picsynth-generator-{version}'
    output = args.out or ROOT / 'dist' / f'{prefix}-source.zip'
    files = release_files()
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            archive.write(path, f'{prefix}/{path.relative_to(ROOT).as_posix()}')
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise ValueError('Archive CRC verification failed')
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix('.zip.sha256').write_text(f'{digest}  {output.name}\n', encoding='ascii')
    print(f'{output}: {len(files)} files; SHA256 {digest}')


if __name__ == '__main__':
    main()
