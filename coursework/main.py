"""Course entry point: verify, test, demonstrate, or export approved results."""

import argparse
import json
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from course_io import (check_environment, fresh_directory,
                       verify_manifest, load_json, sha256)


def run_tests() -> int:
    """Run unit tests with the historical modules on the import path."""
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT / 'src')
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        env[key] = '2'
    return subprocess.run([sys.executable, '-m', 'unittest', 'discover',
                           '-s', str(ROOT / 'tests'), '-v'],
                          cwd=ROOT, env=env, check=False).returncode


def main() -> int:
    """Parse an explicit action; default to read-only integrity verification."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command')
    sub.add_parser('verify', help='verify frozen artifacts; no raw data')
    sub.add_parser('environment', help='show installed direct dependencies')
    check = sub.add_parser('check-development', help='hash a private dev CSV')
    check.add_argument('--features', type=Path, required=True)
    sub.add_parser('test', help='run small unit tests, no real study data')
    for command in ('demo',):
        sub.add_parser(command).add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command in (None, 'verify'):
            print(json.dumps({'package_files_verified': verify_manifest(ROOT),
                              'real_model_fits': 0,
                              'real_holdout_reads': 0}, indent=2))
        elif args.command == 'check-development':
            expected = load_json(ROOT / 'configs/phase5_freeze.json')[
                'development_features_sha256']
            if sha256(args.features) != expected:
                raise ValueError('Not the frozen development matrix')
            print('Frozen development matrix SHA-256: PASS')
        elif args.command == 'environment':
            print(json.dumps(check_environment(), indent=2))
        elif args.command == 'test':
            return run_tests()
        elif args.command == 'demo':
            from synthetic_demo import run_demo
            result = run_demo(fresh_directory(args.out))
            print(json.dumps(result, indent=2))
    except (OSError, ValueError, RuntimeError) as error:
        print(f'ERROR: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
