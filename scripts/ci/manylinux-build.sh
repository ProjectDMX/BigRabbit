#!/usr/bin/env bash
#
# Build the release wheels inside the pytorch manylinux_2_28 CUDA container, so the
# shipped .so get a glibc 2.28 floor (the same floor as torch's own cu130 wheels)
# instead of inheriting whatever glibc the build host runs.
#
# Host usage (CI runner or a dev machine with docker):
#   scripts/ci/manylinux-build.sh
#
# The script re-execs itself inside the container; everything below the
# BR_IN_CONTAINER guard runs in the container as root.
#
# Environment (host side):
#   BR_BUILDER_IMAGE   builder image (default: pytorch/manylinux2_28-builder:cuda13.0)
#   BR_CI_CACHE_DIR    persistent cache dir on the host, holds the uv binary and
#                      uv's package cache across builds (default: ~/.cache/bigrabbit-ci)
#   BR_OUT_DIR         host dir that receives the wheels (default: <repo>/dist)
#   BR_PYTHON_MATRIX   space-separated runtime wheel tags (default: cp312)
#   BR_MANYLINUX_RETAG use the detected manylinux tag (default: 0).
#                      The GitHub installer looks up linux_x86_64 wheels by filename.
#   BIGRABBIT_BUILD_NO_STAMP / _RELEASE / _DEV_STAMP / _STRIP and
#   BIGRABBIT_KERNEL_CACHE_* are forwarded into the container. Other
#   BIGRABBIT_BUILD_* vars are NOT: _CLEAN is set by this script per matrix
#   iteration, and the rest (_KEEP_TEMP, _NO_ISOLATION, _OUT_DIR, ...) only
#   make sense when driving build-release-wheels.sh directly.
set -euo pipefail

say() { printf '\033[1;36m==>\033[0m %s\n' "$*"; }

if [[ -z "${BR_IN_CONTAINER:-}" ]]; then
  ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
  IMAGE="${BR_BUILDER_IMAGE:-pytorch/manylinux2_28-builder:cuda13.0}"
  CACHE_DIR="${BR_CI_CACHE_DIR:-$HOME/.cache/bigrabbit-ci}"
  OUT_DIR="${BR_OUT_DIR:-$ROOT/dist}"
  mkdir -p "$CACHE_DIR" "$OUT_DIR"

  say "building in $IMAGE"
  exec docker run --rm \
    -e BR_IN_CONTAINER=1 \
    -e BR_HOST_UID="$(id -u)" \
    -e BR_HOST_GID="$(id -g)" \
    -e BIGRABBIT_BUILD_NO_STAMP="${BIGRABBIT_BUILD_NO_STAMP:-}" \
    -e BIGRABBIT_BUILD_RELEASE="${BIGRABBIT_BUILD_RELEASE:-}" \
    -e BIGRABBIT_BUILD_DEV_STAMP="${BIGRABBIT_BUILD_DEV_STAMP:-}" \
    -e BIGRABBIT_BUILD_STRIP="${BIGRABBIT_BUILD_STRIP:-}" \
    -e BIGRABBIT_KERNEL_CACHE_SPECS="${BIGRABBIT_KERNEL_CACHE_SPECS:-}" \
    -e BIGRABBIT_KERNEL_CACHE_VERBOSE="${BIGRABBIT_KERNEL_CACHE_VERBOSE:-}" \
    -e MAX_JOBS -e BIGRABBIT_KERNEL_CACHE_JOBS \
    -e BR_PYTHON_MATRIX="${BR_PYTHON_MATRIX:-}" \
    -e BR_MANYLINUX_RETAG="${BR_MANYLINUX_RETAG:-}" \
    -v "$ROOT:/workspace" \
    -v "$CACHE_DIR:/ci-cache" \
    -v "$OUT_DIR:/ci-out" \
    -w /workspace \
    "$IMAGE" bash scripts/ci/manylinux-build.sh
fi

# ---------------- inside the container (root) ----------------

# The mounted repo belongs to the host user; git refuses to touch it from root
# without this (and the version stamp both reads and restores via git).
git config --global --add safe.directory /workspace

# Wheels and the stamp-restored version.py are written as root into host-owned
# dirs; hand them back to the host user even when the build dies mid-way.
restore_ownership() {
  chown -R "$BR_HOST_UID:$BR_HOST_GID" /ci-out 2>/dev/null || true
  chown "$BR_HOST_UID:$BR_HOST_GID" \
    /workspace/python/bigrabbit/version.py /workspace/.git/index 2>/dev/null || true
}
trap restore_ownership EXIT

export PATH="/ci-cache/bin:$PATH"
if [[ ! -x /ci-cache/bin/uv ]]; then
  say "installing uv into the persistent cache"
  curl -LsSf https://astral.sh/uv/install.sh | UV_INSTALL_DIR=/ci-cache/bin sh -s -- --quiet
fi
export UV_CACHE_DIR=/ci-cache/uv

MATRIX="${BR_PYTHON_MATRIX:-cp312}"
RETAG="${BR_MANYLINUX_RETAG:-0}"

export BIGRABBIT_BUILD_OUT_DIR=/ci-out
# One clean here instead of per-invocation: with several interpreters, each
# build-release-wheels.sh run would otherwise wipe the previous ABI's wheel.
rm -f /ci-out/bigrabbit-*.whl /ci-out/bigrabbit_kernel_cache-*.whl /ci-out/bigrabbit-kernel-cache-*.whl
export BIGRABBIT_BUILD_CLEAN=0

# Build venvs are throwaway (recreated per build from the warm uv cache) so stale
# build deps can never linger; only the cache dir persists across builds.
first=1
for cptag in $MATRIX; do
  PYBIN="/opt/python/${cptag}-${cptag}/bin/python"
  [[ -x "$PYBIN" ]] || { echo "no such interpreter in the builder image: $PYBIN" >&2; exit 1; }
  VENV="/tmp/build-venv-$cptag"
  say "creating build venv ($cptag)"
  bash scripts/prepare-build-venv.sh "$PYBIN" "$VENV"

  export BIGRABBIT_BUILD_PYTHON="$VENV/bin/python"
  # The kernel-cache wheel is py3-none: build it once, with the first interpreter.
  export BIGRABBIT_BUILD_SKIP_KERNEL_CACHE="$((1 - first))"
  first=0
  # No exec: the ownership trap above must still fire after the build returns.
  bash scripts/build-release-wheels.sh
done

# The glob excludes bigrabbit_kernel_cache wheels.
case " 1 true yes on " in *" $(printf '%s' "$RETAG" | tr '[:upper:]' '[:lower:]') "*)
  say "retagging runtime wheels to their detected manylinux policy"
  uv pip install --quiet --python "$VENV/bin/python" "auditwheel==6.6.0"
  found=0
  for whl in /ci-out/bigrabbit-*linux_x86_64.whl; do
    [[ -e "$whl" ]] || continue
    "$VENV/bin/python" scripts/ci/retag-manylinux.py "$whl"
    found=1
  done
  [[ "$found" == 1 ]] || { echo "BR_MANYLINUX_RETAG set but no linux_x86_64 runtime wheels in /ci-out" >&2; exit 1; }
  ;;
esac
