"""Fetch or verify the exact local model files listed in configs/models.json."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GENERATOR = "Qwen/Qwen3-4B-Instruct-2507"


def verify(path, expected):
    if not path.is_file() or path.stat().st_size != expected["bytes"]:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == expected["sha256"]


def restore(spec, models, *, check):
    repo, revision = spec["repo"], spec["revision"]
    directory = models / repo.split("/")[-1]
    print(repo, revision, flush=True)
    for name, expected in spec["files"].items():
        path = directory / name
        if not path.resolve().is_relative_to(models.resolve()):
            raise ValueError("The model path must be under the selected models directory")
        if not path.exists() and not check:
            from huggingface_hub import hf_hub_download

            print("  Downloading", name, flush=True)
            hf_hub_download(repo_id=repo, revision=revision, filename=name, local_dir=directory)
        if not verify(path, expected):
            raise ValueError(f"Missing or different file: {path}. Use an empty directory to restore another copy.")
    if repo != GENERATOR:
        marker = directory / "verified-demo.json"
        if not check:
            metadata = {"repo": repo, "revision": revision, "files": {
                name: {"bytes": info["bytes"], "digest": info["sha256"]}
                for name, info in spec["files"].items()}}
            marker.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        if not marker.is_file() or json.loads(marker.read_bytes()).get("revision") != revision:
            raise ValueError(f"Missing or wrong index metadata for {repo}. Run again without --check.")
    print(f"  OK  {len(spec['files'])} files", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--retrieval-only", action="store_true", help="Skip the Qwen generator")
    parser.add_argument("--check", action="store_true", help="Verify local files offline without downloading")
    args = parser.parse_args()
    for spec in json.loads((ROOT / "configs/models.json").read_bytes()):
        if not (args.retrieval_only and spec["repo"] == GENERATOR):
            restore(spec, args.models.resolve(), check=args.check)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, ImportError) as error:
        raise SystemExit(str(error)) from error
