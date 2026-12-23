"""Build the small, uploadable source archive. Never include data or local environments."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = {
    "configs": "*.json",
    "data_prep": "*.py",
    "docs": "*.md",
    "examples": "pilot.jsonl",
    "infer": "*.py",
    "model": "*.py",
    "notebooks": "colab_pipeline.ipynb",
    "tests": "*.py",
    "tokenizer": "*.py",
    "train": "*.py",
}


def build():
    path = ROOT / "dist/mini-phonon.zip"
    path.parent.mkdir(exist_ok=True)
    files = [ROOT / f for f in ("LICENSE", "scripts/package.py", "scripts/setup_colab.py",
                               "README.md", "requirements.txt", "requirements-colab.txt",
                               "requirements-audio.txt", "pyproject.toml")]
    for folder, pattern in ALLOWED.items():
        files.extend(sorted((ROOT / folder).glob(pattern)))
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        for f in files:
            archive.write(f, f.relative_to(ROOT).as_posix())
    with ZipFile(path) as archive:
        if archive.testzip():
            raise OSError("Corrupt ZIP")
        print(path, len(archive.namelist()), "files", path.stat().st_size, "bytes")


if __name__ == "__main__":
    build()
