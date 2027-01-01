#!/bin/sh
# Brings .venv in line with uv.lock, only if uv.lock changed since the last time that worked.
set -eu
done_for=.venv/installed-uv.lock
cmp -s uv.lock "$done_for" && exit 0

uv=.tools/bin/uv
[ -x "$uv" ] || uv=uv
# Panda3D comes from its own site, which this home network can't always look up:
# leave it alone when the right version is already there.
wanted=$(grep -A1 '^name = "panda3d"' uv.lock | sed -n 's/^version = "\(.*dev.*\)"/\1/p')
have=$("$uv" pip show panda3d 2>/dev/null | sed -n 's/^Version: //p')
skip=
[ -n "$wanted" ] && [ "$wanted" = "$have" ] && skip="--no-install-package panda3d"

echo "uv.lock changed: installing packages"
# --inexact keeps MuJoCo, which is installed beside the lock file.
"$uv" sync --frozen --extra train --inexact $skip
"$uv" pip install "mujoco>=3.3"
cp uv.lock "$done_for"
echo "packages are up to date"
