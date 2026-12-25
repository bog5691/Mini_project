"""Pack the code, the fixed splits and finished runs into colab_package.zip for upload to Colab.

Usage: python scripts/make_colab_zip.py
"""

from __future__ import annotations

import zipfile

from uncertainpv.data import PROJECT_ROOT

FILES = ["pyproject.toml", "README.md", "reports/latency.csv"]
FOLDERS = ["configs", "src/uncertainpv", "scripts", "tests", "results/splits", "results/runs"]
SUFFIXES = {".py", ".yaml", ".json", ".npz"}


def main() -> None:
    paths = [PROJECT_ROOT / name for name in FILES]
    for folder in FOLDERS:
        found = [p for p in (PROJECT_ROOT / folder).rglob("*") if p.suffix in SUFFIXES]
        if not found:
            raise SystemExit(f"Nothing to pack in {folder}. See README.md.")
        paths.extend(sorted(found))
    target = PROJECT_ROOT / "colab_package.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, path.relative_to(PROJECT_ROOT).as_posix())
    print(f"Wrote {target.name}: {len(paths)} files, {target.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
