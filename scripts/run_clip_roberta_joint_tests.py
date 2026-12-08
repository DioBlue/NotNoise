"""Run synthetic tests in a fresh workspace directory, avoiding shared TEMP ACLs."""
import os
from pathlib import Path
import tempfile


def main():
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    parent = root / "tmp" / "clip_roberta_joint_tests"
    parent.mkdir(parents=True, exist_ok=True)
    # Each invocation owns a fresh directory. pytest may clean its basetemp;
    # give it only a new child, never an existing user directory or test run.
    run = Path(tempfile.mkdtemp(prefix="run-", dir=parent))
    print(f"Synthetic test files: {run}", flush=True)
    import pytest
    return pytest.main([
        "-q", "--tb=short", "--basetemp", str(run / "work"),
        "--junitxml", str(run / "tests.xml"),
        "tests/test_clip_roberta.py", "tests/test_clip_roberta_matrix.py", "tests/test_clip_roberta_joint.py",
    ])


if __name__ == "__main__":
    raise SystemExit(main())
