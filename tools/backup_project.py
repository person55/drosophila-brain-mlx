"""Take a verified, local-only research snapshot on the designated Mac volume."""

import hashlib
import json
import plistlib
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ROOT / "outputs/dev/private/backup.json"
if not SETTINGS.is_file():
    raise SystemExit(
        "Configure the local snapshot destination in outputs/dev/private/backup.json"
    )
config = json.loads(SETTINGS.read_text())
VOLUME = Path(config["volume"])
UUID = config["uuid"]
location = Path(config["location"])
if (
    not UUID
    or VOLUME.parent != Path("/Volumes")
    or location.is_absolute()
    or ".." in location.parts
):
    raise SystemExit("Invalid snapshot destination")
BACKUP = VOLUME / location
INCLUDE = (
    "AGENTS.md",
    "ATTRIBUTION.md",
    "CLAUDE.md",
    "LICENSE",
    "Makefile",
    "README.md",
    ".gitignore",
    ".graphifyignore",
    "pyproject.toml",
    "bench",
    "docs",
    "src",
    "tests",
    "tools",
    "web",
    "data",
    "graphify-out/graph.json",
    "graphify-out/graph.html",
    "graphify-out/GRAPH_REPORT.md",
    "outputs/exp01",
    "outputs/exp02",
    "outputs/exp02r",
    "outputs/exp03",
    "outputs/exp04",
    "outputs/dev/private",
    "outputs/3d/atlas",
    "outputs/3d/gallery",
    "outputs/3d/research",
    "outputs/3d/baseline",
    "outputs/dev/qa",
)


def check_disk():
    dest = BACKUP / "snapshots"
    if not VOLUME.is_mount() or not dest.is_dir() or dest.resolve() != dest:
        raise SystemExit("Expected external backup folder is not mounted.")
    info = plistlib.loads(
        subprocess.check_output(["diskutil", "info", "-plist", str(VOLUME)])
    )
    if info.get("VolumeUUID") != UUID or dest.stat().st_dev != VOLUME.stat().st_dev:
        raise SystemExit("External disk identity mismatch.")
    return dest


def sources():
    for path in INCLUDE:
        src = ROOT / path
        if not src.exists() or src.is_symlink():
            raise SystemExit(f"Missing or linked source {path}")
        for p in sorted(src.rglob("*")) if src.is_dir() else [src]:
            rel = p.relative_to(ROOT)
            if rel.is_relative_to("outputs/dev/qa/static"):
                continue  # Development server symlinks to web/, already included.
            if (
                any(
                    x in rel.parts
                    for x in ("__pycache__", ".pytest_cache", ".git", ".DS_Store")
                )
                or p.name.startswith(("._", ".env"))
                or p.suffix in {".pyc", ".tmp", ".headers"}
                or any(x.endswith(".egg-info") for x in rel.parts)
            ):
                continue
            if p.is_symlink():
                raise SystemExit(f"Unexpected symlink {rel}")
            if p.is_file():
                yield rel


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    dest = check_disk()
    files = list(sources())
    total = sum((ROOT / p).stat().st_size for p in files)
    if shutil.disk_usage(dest).free < total + 1024**3:
        raise SystemExit("Insufficient free space")
    name = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S%z")
    stage = dest / (".partial-" + name)
    stage.mkdir(mode=0o700)
    # Never replace a previous backup. An interrupted copy remains marked partial.
    for rel in files:
        dst = stage / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dst)
    bundle = stage / "history.bundle"
    subprocess.run(
        ["git", "bundle", "create", str(bundle), "--all"], cwd=ROOT, check=True
    )
    subprocess.run(["git", "bundle", "verify", str(bundle)], cwd=ROOT, check=True)
    manifest = stage / "SHA256SUMS"
    with manifest.open("x") as f:
        for rel in files:
            hashed = digest(ROOT / rel)
            if hashed != digest(stage / rel):
                raise RuntimeError(f"Verification failure: {rel}")
            f.write(f"{hashed}  {rel}\n")
        f.write(f"{digest(bundle)}  history.bundle\n")
    if check_disk() != dest or (dest / name).exists():
        raise RuntimeError("Destination changed")
    final = dest / name
    stage.rename(final)
    record = ROOT / "outputs/dev/backups"
    record.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(final / "SHA256SUMS", record / (name + ".sha256"))
    message = (
        f"{final}\n{len(files)} files ({total} bytes) + history.bundle\n"
        f"SHA256SUMS {digest(final / 'SHA256SUMS')}\n"
    )
    (record / (name + ".txt")).write_text(message)
    print(message)


if __name__ == "__main__":
    main()
