"""Assemble a local candidate training archive from reviewed, frozen artifacts."""
import argparse
import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile

from checkpoint import CATALOG, inspect, require_digest

HERE = Path(__file__).resolve().parent


def assemble(name, candidate, config, dest):
    report = inspect(name, candidate / "final.pt", candidate / "policy.onnx")
    hashes = CATALOG[name]["config_sha256"]
    with TemporaryDirectory() as directory:
        root = Path(directory)
        for filename, expected in hashes.items():
            source = config / filename
            require_digest(source, expected)
            # Replace the archived machine's absolute YAML scalar paths, retaining asset filenames.
            text = re.sub(r"(?m)^(\s*[\w-]+:[ \t]*)/(?:[^/\s\"']+/)+([^/\s\"']+)([ \t]*)$",
                          r"\1${DUCK_ASSETS}/\2\3", source.read_text())
            (root / filename).write_text(text)
        (root / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
        (root / "README.txt").write_text(
            f"{name} | HD1910 | Python 3.12: torch, numpy, onnxruntime\n"
            f"python checkpoint.py {name} final.pt policy.onnx\n"
            "Config paths under ${DUCK_ASSETS} must be mapped to the matching training assets.\n"
            "Package contains model weights and configuration snapshots. Task and teacher assets are separate.\n"
        )
        paths = [candidate / "final.pt", candidate / "policy.onnx", HERE / "catalog.json", HERE / "checkpoint.py",
                 *root.iterdir()]
        sums = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        manifest = root / "SHA256SUMS"
        manifest.write_text("".join(f"{sums[key]}  {key}\n" for key in sorted(sums)))
        # Open exclusively to preserve an existing, verified release artifact.
        with zipfile.ZipFile(dest, "x", compression=zipfile.ZIP_DEFLATED) as archive:
            for p in sorted([*paths, manifest], key=lambda p: p.name):
                archive.writestr(zipfile.ZipInfo(f"{name}/{p.name}"), p.read_bytes(),
                                 compress_type=zipfile.ZIP_DEFLATED, compresslevel=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=CATALOG)
    parser.add_argument("candidate", type=Path, help="Frozen final.pt and policy.onnx")
    parser.add_argument("config", type=Path, help="Original env.yaml and agent.yaml")
    parser.add_argument("output", type=Path, help="New .zip filename")
    args = parser.parse_args()
    assemble(args.model, args.candidate, args.config, args.output)
