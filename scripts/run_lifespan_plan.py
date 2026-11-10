"""Run local lifespan experiments using only the saved ChatGPT plan grant."""

import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


def main():
    args = sys.argv[1:]
    preflight = args[:1] == ["--check-responsibility"]
    if preflight:
        args = args[1:]
    if not args or args[0] not in {"lifespan", "lifespan-artifact", "companion"}:
        raise SystemExit("Choose lifespan, lifespan-artifact or companion.")

    # Conda on Windows locates its SSL dependency beside the base interpreter.
    dll_directory = Path(sys.base_prefix) / "Library" / "bin"
    if os.name == "nt" and dll_directory.is_dir():
        os.environ["PATH"] = str(dll_directory) + os.pathsep + os.environ.get("PATH", "")

    if preflight:
        import pytest

        workspace = Path(__file__).resolve().parents[1]
        with TemporaryDirectory(prefix=".pytest-responsibility-", dir=workspace) as temp:
            status = pytest.main(["-q", "-p", "no:cacheprovider", "--basetemp", str(Path(temp) / "run"),
                                  str(workspace / "tests/test_lifespan_responsibility.py"),
                                  str(workspace / "tests/test_lifespan_demand.py")])
        if status != 0:
            raise SystemExit(status)

    from experience_loops.cli import main as cli

    cli([args[0], "--chatgpt-plan", *args[1:]], saved_plan_only=True)


if __name__ == "__main__":
    main()
