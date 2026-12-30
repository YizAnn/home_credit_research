"""Read-only evidence checks and safe destinations for the course entry point."""

from pathlib import Path
import hashlib
import json
import platform
import importlib.metadata

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    """Hash a file without interpreting its contents."""
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_json(path: Path):
    """Read a UTF-8 configuration or receipt."""
    return json.loads(path.read_text(encoding='utf-8'))


def verify_manifest(root: Path, manifest: str = 'SHA256SUMS') -> int:
    """Verify named files; reject traversal, duplicates and symlinks."""
    root = root.resolve()
    seen = set()
    for line in (root / manifest).read_text(encoding='utf-8').splitlines():
        expected, name = line.split(maxsplit=1)
        relative = Path(name.lstrip('*'))
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError(f'Invalid manifest path: {relative}')
        target = root / relative
        if (relative in seen or not target.resolve().is_relative_to(root)
                or target.is_symlink() or not target.is_file()):
            raise ValueError(f'Invalid or missing file: {relative}')
        if sha256(target) != expected:
            raise ValueError(f'SHA-256 mismatch: {relative}')
        seen.add(relative)
    if not seen:
        raise ValueError('Empty manifest')
    return len(seen)


def fresh_directory(path: Path, protected=()) -> Path:
    """Create a new output directory outside all protected input trees."""
    path = path.resolve()
    for item in (ROOT, *protected):
        item = item.resolve()
        if path.is_relative_to(item) or item.is_relative_to(path):
            raise ValueError(f'Output overlaps protected path: {item}')
    path.mkdir(parents=True, exist_ok=False)
    return path


def check_environment() -> dict:
    """Report historical direct dependency versions without installing them."""
    versions = {'python': platform.python_version()}
    for line in (ROOT / 'requirements.txt').read_text().splitlines():
        if '==' in line and not line.startswith('#'):
            name, _ = line.split('==', 1)
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = None
    return versions
