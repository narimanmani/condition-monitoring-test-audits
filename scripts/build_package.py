"""Build the v1.3.0 release from the pinned v1.2.1 ZIP and validation files."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_STORED, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
BASE = "sensors-reviewer-reproducibility-v1.2.1.zip"
BASE_HASH = "af5838845d3dac7b30282d978772f40b16338313f0c2df00b4c7ef208140eed0"
NAME = "condition-monitoring-test-audits-v1.3.0.zip"
FILES = ("ABB-LICENSE.txt", "audit-intervals.tex", "bug-counts.csv", "expected.json",
         "iofrol.csv.gz", "paintcontrol.csv.gz", "validate.py")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def build(original, dest):
    data = original.read_bytes()
    if digest(data) != BASE_HASH:
        raise ValueError("Expected the original v1.2.1 release ZIP")
    source = ROOT / "validation"
    files = {"README.md": (source / "README.md").read_bytes(), BASE: data}
    files.update({"validation/" + f: (source / f).read_bytes() for f in FILES})
    files["SHA256SUMS"] = "".join(
        f"{digest(content)}  {name}\n" for name, content in files.items()
    ).encode("ascii")
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / NAME
    with ZipFile(path, "w") as archive:
        for name, content in files.items():
            info = ZipInfo(name, date_time=(2026, 12, 24, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            compression = ZIP_STORED if name.endswith((".gz", ".zip")) else ZIP_DEFLATED
            archive.writestr(info, content, compress_type=compression, compresslevel=7)
    checksum = f"{digest(path.read_bytes())}  {NAME}\n"
    (dest / (NAME + ".sha256")).write_bytes(checksum.encode("ascii"))
    print(checksum, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path, help="Path to " + BASE)
    parser.add_argument("--dest", type=Path, default=Path.cwd())
    args = parser.parse_args()
    build(args.original, args.dest)
