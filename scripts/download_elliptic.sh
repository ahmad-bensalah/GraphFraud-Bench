#!/usr/bin/env bash
# Download the Elliptic Bitcoin dataset through PyTorch Geometric and check it.
# The data is not committed: it has its own terms (see the README).
# Usage: scripts/download_elliptic.sh [--root data/elliptic]
set -euo pipefail
cd "$(dirname "$0")/.."
uv run python -m gfb download "$@"
