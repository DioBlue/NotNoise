"""Run legacy training without allowing recursive deletion of research evidence.

Usage: python -m mmasc.preserved_entry mmasc.probe <original arguments>
This wrapper preserves frozen module bytes and does not change model settings.
It is a deletion guard, not a general sandbox or a substitute for snapshots.
"""
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[2]
MODULES = {'mmasc.probe', 'mmasc.anchors', 'mmasc.finetune'}


def protect_evidence(event, args, root=ROOT):
    if event != 'shutil.rmtree':
        return
    raw = args[0]
    # Relative dir_fd calls have no trustworthy workspace interpretation here.
    if len(args) > 1 and args[1] is not None:
        raise PermissionError('Recursive deletion with dir_fd is disabled in the preservation entry')
    target = Path(raw).resolve()
    for name in ('runs', 'reports', 'data', 'archives'):
        evidence = (Path(root) / name).resolve()
        if target == evidence or target.is_relative_to(evidence) or evidence.is_relative_to(target):
            raise PermissionError(f'Research evidence kept: recursive replacement of {target} is disabled. Use a new output/run root.')


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in MODULES:
        raise SystemExit('Usage: python -m mmasc.preserved_entry {mmasc.probe|mmasc.anchors|mmasc.finetune} <original arguments>')
    module = sys.argv[1]
    sys.argv = [module, *sys.argv[2:]]
    sys.addaudithook(protect_evidence)
    runpy.run_module(module, run_name='__main__')


if __name__ == '__main__':
    main()
