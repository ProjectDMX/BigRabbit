# Precompiled BigRabbit kernels

This project builds the `bigrabbit-kernel-cache` wheel alongside the
[BigRabbit runtime](../../README.md). The wheel contains shared libraries for
[common kernel variants](../../python/bigrabbit/kernel/aot.py).
Both wheels use the same BigRabbit revision. The cache package adds a CUDA
version tag and works across supported Python versions.

## Build in CI

Run [Build install bundle](../../.github/workflows/wheels.yml) from the Actions
tab. It uses the [Linux CUDA builder](../../scripts/ci/manylinux-build.sh) to
produce the Python 3.12 runtime and the matching kernel wheel. A branch build
includes the commit in both versions. A tag such as `v0.0.1` must match
[the runtime version](../../python/bigrabbit/version.py).

Manual runs only upload the `bigrabbit-linux-x86_64.tar.gz` artifact. It
contains `install.sh`, both wheels in `dist/` and the bundled Safety files.
Pushing a matching version tag also publishes a GitHub Release in that
repository. It includes the bundle and the three standalone assets used
by the one-line install command. The released script pins its downloads
to that tag and repository.

## Build from the repository root

Use a clean checkout, a [CUDA toolkit](../../docs/install.md#requirements) and
`uv`. The following commands prepare a dedicated build environment and run
the [release build](../../scripts/build-release-wheels.sh).

```bash
build_env=$(mktemp -d)
scripts/prepare-build-venv.sh 3.12 "$build_env"
export BIGRABBIT_BUILD_PYTHON="$build_env/bin/python"
scripts/build-release-wheels.sh
```

The two wheels go into `dist/`. Set `BIGRABBIT_BUILD_OUT_DIR` to change the
destination or `BIGRABBIT_BUILD_PYTHON` to select another build environment.
The build uses `readelf` from binutils to check both wheels before moving
them into the output directory. Shared libraries locate bundled dependencies
relative to `$ORIGIN`. To check existing wheels from the repository root, run
`python scripts/ci/check-wheel-paths.py dist/*.whl`.

For a quick packaging check, build a single variant in a separate directory.

```bash
BIGRABBIT_BUILD_OUT_DIR=dist/smoke \
BIGRABBIT_KERNEL_CACHE_SPECS=bigrabbit__store_1024_128_1_false \
scripts/build-release-wheels.sh
```

Use the full build for distribution. The default GPU targets are defined in
[the toolchain settings](../../python/bigrabbit/kernel/_toolchain.py).

## Editable GGUF install

For an [editable install](../../docs/install.md#install-from-source), run the
following in the same checkout and activated environment before the first
`br serve`. This example builds just the GGUF, expert copy and prefix comparison
libraries used by Qwen4-35B-A3B on a single RTX A6000 (8.6). For an RTX 4090
use 8.9. Omit `BIGRABBIT_KERNEL_CACHE_SPECS` for the full set of libraries.

```bash
uv pip install "setuptools>=77" wheel
specs=bigrabbit__ggml_v2,bigrabbit__radix
specs+=,bigrabbit__fast_index_copy_multi_1024_2,bigrabbit__fast_index_copy_multi_1024_8
specs+=,bigrabbit__fast_index_copy_multi_256_8
BIGRABBIT_KERNEL_CACHE_ARCHES=8.6 BIGRABBIT_KERNEL_CACHE_SPECS="$specs" \
  uv build --wheel --no-build-isolation --python "$VIRTUAL_ENV/bin/python" \
  --out-dir "$PWD/dist/gguf" ./packages/kernel-cache
uv pip install dist/gguf/bigrabbit_kernel_cache-*.whl
```

With `[accel]` on CUDA 13.0, install the FlashInfer binaries that match the
installed Python package as well.

```bash
fi_version=$(python -c 'from importlib.metadata import version; print(version("flashinfer-python"))')
uv pip install --extra-index-url https://flashinfer.ai/whl \
  --extra-index-url https://flashinfer.ai/whl/cu130 \
  "flashinfer-cubin==$fi_version" "flashinfer-jit-cache==$fi_version"
```

## Install and verify

With a matching pair in `dist/`, run `bash install.sh --yes` from the repository
root. To install from another directory, set `BIGRABBIT_WHEEL` and
`BIGRABBIT_KERNEL_CACHE_WHEEL` to the two wheel paths.

The runtime [looks up](../../python/bigrabbit/kernel/utils.py) each library as
`bigrabbit_kernel_cache/jit_cache/<name>/<name>.so`. Missing variants normally
compile on first use. To exercise the precompiled path and fail on a missing
variant, run a representative workload with `BIGRABBIT_DISABLE_JIT=1`.
