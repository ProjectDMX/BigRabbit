#!/usr/bin/env bash
#
# prepare-build-venv.sh <python> <venv>: a fresh venv holding what
# scripts/build-release-wheels.sh needs under --no-build-isolation. Needs uv on PATH.
set -euo pipefail

python="$1"
venv="$2"
uv venv --quiet --clear --python "$python" "$venv"
# Provenance pin: PyPI's torch 2.11.0 is itself the cu130 build, but this index
# serves ONLY cu130 wheels, so the resolve can never pick a different-CUDA torch
# and tag the kernel-cache wheel wrong; everything else is plain PyPI.
uv pip install --quiet --python "$venv/bin/python" \
  --index-url https://download.pytorch.org/whl/cu130 "torch>=2.11,<2.12"
uv pip install --quiet --python "$venv/bin/python" \
  "setuptools>=77" wheel ninja "apache-tvm-ffi==0.1.16"
