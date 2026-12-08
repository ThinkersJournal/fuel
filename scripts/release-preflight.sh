#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Fuel's own checks before `releaseant publish`. Uploads nothing.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
cargo metadata --no-deps --format-version 1 >"$tmp"
python3 scripts/check-dev-dep-publish-cycles.py "$tmp"
echo "preflight ok. On Windows run releaseant with RUSTC_WRAPPER unset (sccache: os error 206)."
