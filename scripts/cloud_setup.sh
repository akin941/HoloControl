#!/usr/bin/env bash
# Prepare a Linux cloud session (no camera, no macOS): system libraries that
# OpenCV loads, then the exact locked Python environment.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ "$(uname -s)" = "Linux" ] && ! ldconfig -p | grep -q 'libGL\.so\.1'; then
  sudo=""
  [ "$(id -u)" -eq 0 ] || sudo="sudo"
  $sudo apt-get update -qq
  $sudo apt-get install -y -qq --no-install-recommends libgl1 libglib2.0-0
fi

command -v uv >/dev/null || pip install -q uv
uv sync --extra dev --extra spatial
