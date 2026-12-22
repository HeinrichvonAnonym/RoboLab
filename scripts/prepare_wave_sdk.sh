#!/usr/bin/env bash
# Populate the official documentation-only submodule with an installed SDK.
set -euo pipefail
cd "$(dirname "$0")/.."
sdk_root="$PWD/third_party/sharpa-wave-sdk"
sdk_source="${1:-/opt/sharpa-wave-sdk}"
expected_commit=1c48c44ab7aa08e495bf603e8b68dc5290d01328
if [[ $# -gt 1 || ${1:-} == --help ]]; then
  echo "Usage: $0 [installed-sdk-directory] (default: /opt/sharpa-wave-sdk)"
  exit 0
fi
if [[ ! -e "$sdk_root/.git" ]] || [[ $(git -C "$sdk_root" rev-parse HEAD) != "$expected_commit" ]]; then
  echo "Initialize the pinned submodule first: git submodule update --init third_party/sharpa-wave-sdk" >&2
  exit 1
fi
# The upstream Git tag contains only README.md. Preserve it; the release's
# runtime files remain local and must never be committed to either repository.
/usr/bin/python3 - "$sdk_source" "$sdk_root" <<'PY'
from pathlib import Path
import shutil
import subprocess
import sys

source, destination = (Path(p).resolve() for p in sys.argv[1:])
if source == destination:
    raise SystemExit("Choose the installed/extracted SDK directory, not the submodule itself.")
try:
    version = dict(line.split("=", 1) for line in (source / "VERSION").read_text().splitlines() if "=" in line)
except OSError as error:
    raise SystemExit(f"Cannot read SDK VERSION: {error}")
if version.get("VERSION") != "5.2.0" or version.get("BUILD_ID") != "5.2.0.31":
    raise SystemExit("Expected the validated SDK 5.2.0, BUILD_ID=5.2.0.31; refusing a different runtime.")
files = ("LICENSE", "NOTICE", "VERSION", "config.yaml", "sdk-release-info.json", "wave_sdk")
directories = ("config", "include", "lib", "python", "sample")
required = (*files, *directories, "include/SharpaWaveSDK.h", "lib/libsharpa-wave-sdk.so")
missing = [name for name in required if not (source / name).exists()]
if missing or not list((source / "python/sharpa").glob("sharpa.cpython-*-linux-gnu.so")):
    raise SystemExit(f"Incomplete SDK release tree: {missing or ['Python native module']}")
git_dir = Path(subprocess.check_output(
    ["git", "-C", str(destination), "rev-parse", "--absolute-git-dir"], text=True).strip())
exclude = git_dir / "info/exclude"
exclude.parent.mkdir(parents=True, exist_ok=True)
old = exclude.read_text() if exclude.exists() else ""
patterns = ("*.so", "*.so.*", *("/" + name for name in (*files, *directories)))
additions = [pattern for pattern in patterns if pattern not in old.splitlines()]
if additions:
    exclude.write_text(old.rstrip("\n") + "\n# Local Sharpa SDK release artifacts\n" + "\n".join(additions) + "\n")
for name in files:
    shutil.copy2(source / name, destination / name)
for name in directories:
    shutil.copytree(source / name, destination / name, dirs_exist_ok=True, symlinks=True)
print(f"Prepared SDK 5.2.0.31 in {destination}; release artifacts are ignored by Git.")
PY
