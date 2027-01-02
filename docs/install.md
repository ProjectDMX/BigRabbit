# Install

**English** | [简体中文](zh-CN/install.md)

On Windows 11, start with the [PowerShell setup for Ubuntu on WSL2](windows.md).
Run the Linux commands below inside Ubuntu.

| Installation | When compilation happens |
| --- | --- |
| [Install from a release](#install-with-installsh) | The installer fetches the runtime and prebuilt CUDA kernels. GPU-specific selection runs on first use. |
| [Install a bundle](#install-a-bundle) | The same wheels are included in the archive. Additional variants can compile on first use. |
| [Use local wheels or a checkout](#installer-options) | Without a bundled or specified wheel, the installer builds both wheels locally. |
| [Install from source](#install-from-source) | Editable installation builds the native extensions. Other kernels compile as needed. |

## Requirements

**Software**

| | Requirement |
|---|---|
| OS | Linux x86_64; Ubuntu 22.04 or newer (or another distribution with binutils ≥ 2.36) |
| NVIDIA driver | r580 or newer (CUDA 13) |
| CUDA toolkit | Source install only: 13.x with `nvcc` (the native extensions are compiled against it, and its major version must match torch's CUDA 13). Prebuilt variants need only the driver. Missing variants need the CUDA toolkit |
| Tensor parallelism | The default communicator uses the NCCL library installed with PyTorch for both source and wheel installs |
| Compiler | A C compiler for every install: Triton compiles its kernel launchers at run time (`build-essential`). A source install also needs C++20 and binutils ≥ 2.36, whose assembler supports the AVX-VNNI instructions in the CPU expert kernels (Ubuntu 22.04's `build-essential`, GCC 11.4 with binutils 2.38, works) |
| Python | The released installer uses [uv](https://docs.astral.sh/uv/) to provision Python 3.12. Source installs support 3.10–3.13. |

The installer fetches PyTorch 2.11 (CUDA 13.0), Transformers, Triton,
FlashInfer, sglang-kernel and Ninja. Allow space for these dependencies in
addition to the weights. A full installation occupied about 15 GiB on Linux.

The source tree and runtime wheel include the DMI ring transport and the code
BigRabbit uses from MISO and DMI-BigRabbit-Integration. Installation and serving
require no GitHub access to those repositories. Public dependencies, including
SafeServe from PyPI, and model weights still need to be downloaded or supplied
locally.

Monitoring reserves a 128 MiB GPU payload ring on the primary rank and
256 MiB of pinned host staging memory before KV sizing. Checkpoints that match
a [bundled Safety plan](safety.md#start) start with active review. For other
checkpoints, provide `--safety-config FILE` or explicitly disable monitoring
with `--safety-config off`.

**Hardware**

- GPU: NVIDIA Ampere or newer on Linux x86_64, including GeForce RTX 30/40/50 and
  the corresponding RTX workstation generations. See [GPU families and memory
  requirements](gguf-memory.md#supported-gpus) for build targets and tested configurations.
- CPU: x86_64 with AVX2. AVX-512 is used for the CPU expert kernels when
  available.
- Host RAM: the expert banks remain in host memory while GPU caches hold copies.
  Budget for those banks, host-resident tables, loading/runtime overhead and any
  `--prefix-cache-host-gib` allocation. [GGUF checkpoint estimates](gguf-memory.md#checkpoints)
  account for each checkpoint's actual expert layout. `--host-table-backend disk`
  keeps Flash-Next's large per-layer embedding tables on the SSD instead.
- Disk: room for the checkpoint, preferably on an NVMe SSD. Flash-Next
  uses direct I/O for its default host-table loading; put the Hugging Face
  cache on a filesystem supporting direct I/O, rather than tmpfs (`/dev/shm`).

| Checkpoint | Size |
|---|---|
| [Qwen3.8-Flash-Next NVFP4](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4) | 126 GiB |
| [Qwen3.8-Flash-Next bigrabbit-2bit](https://huggingface.co/Samfisheryu/Qwen3.8-flash-next-nowag-2bit) | 92 GiB |

## Install from source

```bash
sudo apt install build-essential git curl # Ubuntu
curl -LsSf https://astral.sh/uv/install.sh | sh && source "$HOME/.local/bin/env"   # uv, if not installed
git clone https://github.com/ProjectDMX/BigRabbit.git && cd BigRabbit
export CUDA_HOME=/usr/local/cuda-13.0     # wherever your CUDA 13 toolkit lives
"$CUDA_HOME/bin/nvcc" --version          # must print a 13.x release
export PATH=$CUDA_HOME/bin:$PATH
uv venv --python 3.12 && source .venv/bin/activate
uv pip install --python .venv/bin/python -e ".[accel]"
```

`[accel]` adds the FlashInfer and
sglang-kernel fast paths; without it the engine falls back to its Triton kernels.

An editable install does not include the [precompiled kernel package](../packages/kernel-cache/README.md).
Keep `nvcc` on `PATH` when running `br serve` so it can compile missing variants.
The same JIT fallback applies whenever the `bigrabbit-kernel-cache` package is
missing or lacks a kernel. Release wheels require glibc 2.35 or newer
(Ubuntu 22.04+).

For a shorter first GGUF startup, [build the native kernels for your GPU](../packages/kernel-cache/README.md#editable-gguf-install)
and install the matching FlashInfer binaries before running `br serve`. The
installer already includes both packages. Triton still prepares GPU-specific
programs at startup. Keep its cache directory across launches.

After downloading or converting a model with FP8 dense projections, prepare
compilation and kernel selection on the serving GPU:

```bash
br prepare-dense --model ./flash-next-nowag --gpu 0
br serve --model ./flash-next-nowag --gpu 0
```

Use the same model, GPU, dtype, TP, speculation and capacity options for both
commands, with the same installation and cache directories. `prepare-dense`
exits when preparation finishes; it does not start an HTTP server. Start `serve`
separately to reuse the compiled kernels and saved choices. Missing or mismatched
caches still trigger automatic preparation during `serve`.

Choices are saved under `${XDG_CACHE_HOME:-~/.cache}/bigrabbit/fp8-gemv/`.
The `fp8_decode_gemv` report in `/v1/stats` separates `restored` choices from this
startup's `selected` measurements and `seconds`. Model loading and CUDA Graph
capture still happen on every start.

## Install with install.sh

On a fresh Ubuntu 22.04+ machine with a supported NVIDIA driver, install
the system tools if needed.

```bash
sudo apt update
sudo apt install curl build-essential
```

Run the installer in Bash or Zsh as your normal user. It downloads the runtime and
precompiled kernels from the same [GitHub release](https://github.com/ProjectDMX/BigRabbit/releases/latest).

```bash
source <(curl -fsSL https://github.com/ProjectDMX/BigRabbit/releases/latest/download/install.sh) --yes
br start
```

After a successful install, `source` makes `br` available in this terminal.
The installer leaves your shell startup files unchanged. If a different
terminal cannot find `br`, see [Installer options](#installer-options).

Use `br start --choose --plan` to preview a version without fetching weights.
Select an existing **Local** version or enter its directory or first GGUF
shard under **Local files or Hub ID**.

The [model picker](cli.md#br-start) prepares DSH Web in a private directory.
It uses Node.js 22.19 or newer and npm when available, and installs a private
Node.js under `DSH_HOME` (default `~/.dsh`) when needed. Choose
`br start --no-dsh` to skip both.

### Install a bundle

Download `bigrabbit-linux-x86_64.tar.gz` from [GitHub Releases](https://github.com/ProjectDMX/BigRabbit/releases)
and run these commands in the download directory. Keep `dist/` beside
`install.sh`. The installer needs internet access to fetch dependencies.

```bash
mkdir -p bigrabbit-install
tar -xzf bigrabbit-linux-x86_64.tar.gz -C bigrabbit-install
source ./bigrabbit-install/install.sh --yes
br start
```

### Installer options

To build from a checkout, install the [source prerequisites](#requirements)
and run `source ./install.sh --yes` in the repository root.
For scripts and CI, `bash install.sh --yes` runs in a separate process and
leaves the parent shell's `PATH` unchanged.

If your shell cannot find `br`, add the install directory to your path with
`export PATH="${BIGRABBIT_BIN_DIR:-$HOME/.local/bin}:$PATH"`.

- `BIGRABBIT_WHEEL` takes a runtime wheel as a local path or URL. A
  `bigrabbit_kernel_cache-*.whl` in the same directory as a local wheel is picked
  up automatically; otherwise set `BIGRABBIT_KERNEL_CACHE_WHEEL`. Without
  `BIGRABBIT_WHEEL`, the script uses the wheels in `dist/` next to it, or else
  builds unstamped dev wheels from the source checkout (CUDA toolkit required).
  A standalone copy with neither uses the release. `BIGRABBIT_REPO=owner/repo`
  overrides the repository for that download.
- `BIGRABBIT_KERNEL_CACHE_SPECS` (source build only): comma-separated kernels to
  prebuild into the kernel-cache wheel, for quick builds; the default builds all.
- `BIGRABBIT_HOME` (default `~/.bigrabbit`) holds versioned environments in `venvs/`.
  Upgrades create a fresh environment, check its dependencies and run `br --help`
  before switching the command. A failed installation leaves the old command
  usable. Keep the previous environment while any of its processes are running.
- `BIGRABBIT_BIN_DIR` (default `~/.local/bin`) receives the `br` link and, when
  uv is missing, uv itself.
- `--yes` installs uv without asking. Without a terminal (CI, `docker build`) it
  is required.
- It also writes `~/.config/environment.d/50-bigrabbit.conf`, which sets
  `BIGRABBIT_BR_BIN` for desktop front ends after the next login.
- `bash install.sh -h` lists these options.

## Verify

```bash
br --version
# from source (run in the checkout):
.venv/bin/python -c "import bigrabbit.kernel._pinned_tensor, bigrabbit.kernel._cpu_moe"
# with install.sh:
"$(dirname "$(readlink -f "$(command -v br)")")/python" -c "import bigrabbit.kernel._pinned_tensor, bigrabbit.kernel._cpu_moe"
br bench bw          # optional: calibrates CPU vs PCIe bandwidth for the MoE backend
br doctor            # optional: read-only environment self-check (see below)
```

Then head to [quickstart.md](quickstart.md).

## Troubleshooting

- **Not sure what is blocking startup?** Run `br doctor` first. It checks the
  GPU and driver, Python dependencies, disk space, serving ports, model files
  and container memory limits, and reports pass/warn/fail with fix hints. It
  changes nothing (exit code 1 only on a fail), so it is also safe to run in
  CI. See [cli.md#br-doctor](cli.md#br-doctor).
- **`CUDA_HOME is required to build ...`**: set `CUDA_HOME` to a CUDA 13 toolkit
  before installing.
- **No `nvcc` under `CUDA_HOME`**: you have a runtime/base CUDA image or a
  driver-only host. Install the full toolkit (a `-devel` image or the NVIDIA
  runfile); the native extensions and the runtime kernel JIT need the compiler.
- **nvcc / torch CUDA major mismatch**: the toolkit on `PATH` is an older CUDA
  (e.g. 11.x or 12.x). Point `CUDA_HOME` and `PATH` at CUDA 13.
- **`Error: unsupported instruction 'vpdpbusd'`** while building: the system
  assembler is too old (e.g. Ubuntu 20.04 ships binutils 2.34). Use Ubuntu
  22.04+ or a newer binutils.
- **`bigrabbit.kernel._pinned_tensor is not installed`**: the extensions were
  not built (for example, the source tree was put on `PYTHONPATH` instead of
  installed). Re-run `uv pip install --python .venv/bin/python -e ".[accel]"`.

### Video generation

`br video` needs the `video` extra, which pins `diffusers==0.43.0`, `accelerate==1.16.0`
and `av==18.0.0` and requires Python 3.11 or newer.

```bash
uv pip install -e ".[accel,video]"
```

The rest of BigRabbit does not import these packages. Without them, `br video` exits
with the install hint.
