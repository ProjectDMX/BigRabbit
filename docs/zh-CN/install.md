# 安装

[English](../install.md) | **简体中文** · [文档目录](README.md)

Windows 11 用户请先看 [PowerShell 一键安装与 WSL2 指南](windows.md)。下方 Linux 命令请在 Ubuntu 终端运行。

| 安装方式 | 编译时机 |
| --- | --- |
| [使用发布包安装](#使用-installsh-安装) | 自动下载运行时和预编译内核，首次启动时按显卡选择内核。 |
| [安装压缩包](#安装压缩包) | 压缩包内含相同的两个 wheel 包，缺少的内核变体按需编译。 |
| [指定本地安装包或从仓库构建](#安装选项) | 如果未提供 wheel 包，脚本会从源码构建。 |
| [从源码安装](#从源码安装) | 可编辑安装时会编译原生扩展。其他内核按需编译。 |

## 环境要求

**软件**

| | 要求 |
|---|---|
| 操作系统 | Linux x86_64，Ubuntu 22.04 或更新版本，或其他提供 binutils ≥ 2.36 的发行版 |
| NVIDIA 驱动 | r580 或更新版本（CUDA 13） |
| CUDA 工具包 | 从源码安装需要带 `nvcc` 的 13.x 版本。编译原生扩展时会使用该工具包，其主版本必须与 torch 使用的 CUDA 13 一致。运行预编译的内核变体只需驱动，编译缺失的变体需要 CUDA 工具包 |
| 张量并行 | 无论从源码还是从 wheel 包安装，默认通信器都使用随 PyTorch 安装的 NCCL 库 |
| 编译器 | 所有安装方式都需要 C 编译器（可通过 `build-essential` 安装），因为 Triton 在运行时编译内核启动程序。从源码安装还需要支持 C++20 的编译器和 binutils ≥ 2.36，该版本及更新版本的汇编器支持 CPU 专家内核使用的 AVX-VNNI 指令。Ubuntu 22.04 的 `build-essential`（GCC 11.4 和 binutils 2.38）满足要求 |
| Python | 发布版安装器通过 [uv](https://docs.astral.sh/uv/) 安装 Python 3.12。从源码安装支持 3.10–3.13。 |

安装过程会自动从 PyPI 安装 PyTorch 2.11（CUDA 13.0 构建版）、Transformers、Triton、FlashInfer 和 sglang-kernel。安装编译依赖 TVM FFI 时会一并安装 Ninja。

源码和运行时 wheel 都包含 DMI 环形缓冲区传输组件，以及大白兔使用的 MISO 和 DMI-BigRabbit-Integration 代码。SafeServe 从 PyPI 安装。安装和运行无需访问这些 GitHub 仓库或取得相应权限。公共依赖和模型权重仍需下载或在本地备好。

启用监控后，系统会在确定 KV 缓存大小前，在主 GPU 上预留 128 MiB 的环形数据缓冲区，并在主机上预留 256 MiB 的锁页内存用于暂存数据。匹配[内置 Safety 方案](safety.md#开始使用)的检查点会自动开启主动审核。对于其他检查点，请使用 `--safety-config FILE` 指定方案，或使用 `--safety-config off` 显式关闭监控。

**硬件**

- **GPU** 需要在 Linux x86_64 上使用 NVIDIA Ampere 或更新架构的显卡，包括 GeForce RTX 30/40/50 系列及对应代际的 RTX 工作站显卡。编译目标和已测试的配置见 [GPU 系列与内存要求](gguf-memory.md#支持的-gpu)。
- **CPU** 需要支持 AVX2 的 x86_64 处理器。如果支持 AVX-512，CPU 专家内核会使用该指令集。
- **主机内存** 需容纳全部专家权重。即使 GPU 缓存中已有副本，专家权重仍会保留在主机内存中。估算内存需求时还要计入主机常驻表、加载和运行时开销，以及 `--prefix-cache-host-gib` 指定的容量。[GGUF 检查点内存估算](gguf-memory.md#检查点)已考虑各检查点的实际专家布局。使用 `--host-table-backend disk` 可将 Flash-Next 各层的大型嵌入表放在 SSD 上。
- **磁盘** 需有足够空间存放检查点，推荐使用 NVMe SSD。Flash-Next 默认使用直接 I/O 加载主机端的表。请将 Hugging Face 缓存放在支持直接 I/O 的文件系统上，避免使用 tmpfs（`/dev/shm`）。

| 检查点 | 大小 |
|---|---|
| [Qwen3.8-Flash-Next NVFP4](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4) | 126 GiB |
| [Qwen3.8-Flash-Next bigrabbit-2bit](https://huggingface.co/Samfisheryu/Qwen3.8-flash-next-nowag-2bit) | 92 GiB |

## 从源码安装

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

`[accel]` 会启用 FlashInfer 和 sglang-kernel 的加速路径。省略此选项时，引擎会回退到自带的 Triton 内核。

可编辑安装不包含[预编译内核包（英文）](../../packages/kernel-cache/README.md)。运行 `br serve` 时，请确保能通过 `PATH` 找到 `nvcc`，以便编译缺失的变体。未安装 `bigrabbit-kernel-cache` 包或包中缺少某个内核时，也会自动回退到即时编译（JIT）。正式发布的 wheel 包要求 glibc 2.35 或更新版本（Ubuntu 22.04 及以上）。

要缩短 GGUF 首次启动时间，可在运行 `br serve` 前[为本机显卡构建原生内核](../../packages/kernel-cache/README.md#editable-gguf-install)，并安装匹配的 FlashInfer 预编译包。一键安装已包含这些组件。Triton 在启动时仍会为当前显卡编译内核，保留缓存目录可供下次启动复用。

下载或转换使用 FP8 稠密投影的模型后，请在用于提供推理服务的 GPU 上预先编译并选择内核。

```bash
br prepare-dense --model ./flash-next-nowag --gpu 0
br serve --model ./flash-next-nowag --gpu 0
```

两条命令的模型、GPU、数据类型（dtype）、张量并行（TP）、推测解码和容量选项必须一致，安装目录和缓存目录也要相同。`prepare-dense` 准备完成后即退出，不会启动 HTTP 服务器。另行启动 `serve` 即可复用已编译的内核和已保存的选择结果。如果缓存缺失或不匹配，`serve` 仍会自动执行准备工作。

内核选择结果保存在 `${XDG_CACHE_HOME:-~/.cache}/bigrabbit/fp8-gemv/` 下。`/v1/stats` 中的 `fp8_decode_gemv` 报告会分别列出从缓存恢复的选择结果（`restored`）、本次启动时实测选出的结果（`selected`）和耗时（`seconds`）。每次启动仍需加载模型和捕获 CUDA 图。

## 使用 install.sh 安装

在 Ubuntu 22.04 及以上版本上，如果还没有安装系统工具，请先运行以下命令。

```bash
sudo apt update
sudo apt install curl build-essential
```

在 Bash 或 Zsh 中以普通用户身份运行。安装器会从同一个 [GitHub 发布版本](https://github.com/ProjectDMX/BigRabbit/releases/latest) 下载运行时和预编译内核。安装约占 15 GiB，模型权重和缓存另计。

```bash
source <(curl -fsSL https://github.com/ProjectDMX/BigRabbit/releases/latest/download/install.sh) --yes
br start
```

安装成功后，`source` 让当前终端立即识别 `br`。安装器不会修改终端启动文件。新终端找不到 `br` 时，请参阅[安装选项](#安装选项)。

用 `br start --choose --plan` 可预览版本和下载量，不下载权重。已有权重可在[模型选择界面](cli.md#br-start)直接选标有 **Local** 的版本，也可在 **Local files or Hub ID** 输入本地目录或 GGUF 首片。

启动器会为 DSH Web 准备独立环境。缺少 Node.js 22.19 或更新版本及 npm 时，会在 `DSH_HOME` 下安装。只需 API 服务时可用 `br start --no-dsh` 跳过此步骤。

### 安装压缩包

从 [GitHub Releases](https://github.com/ProjectDMX/BigRabbit/releases) 下载 `bigrabbit-linux-x86_64.tar.gz`，在下载目录运行以下命令。保留 `install.sh` 旁的 `dist/` 目录，安装依赖仍需联网。

```bash
mkdir -p bigrabbit-install
tar -xzf bigrabbit-linux-x86_64.tar.gz -C bigrabbit-install
source ./bigrabbit-install/install.sh --yes
br start
```

### 安装选项

从仓库构建时，请先准备好[编译环境](#环境要求)，再到仓库根目录执行 `source ./install.sh --yes`。
在脚本和 CI 中可继续使用 `bash install.sh --yes`，它不会改变父进程的 `PATH`。

如果终端找不到 `br`，请运行 `export PATH="${BIGRABBIT_BIN_DIR:-$HOME/.local/bin}:$PATH"`，将安装目录加入当前终端的搜索路径。

- `BIGRABBIT_WHEEL` 可设为运行时 wheel 包的本地路径或 URL。使用本地文件时，脚本会自动选取同一目录下的 `bigrabbit_kernel_cache-*.whl`。其他情况请设置 `BIGRABBIT_KERNEL_CACHE_WHEEL`。未设置 `BIGRABBIT_WHEEL` 时，脚本会使用其所在目录下 `dist/` 中的 wheel 包。如果找不到这些包，就会用当前源码构建未标注发布版本的开发版 wheel 包（需要 CUDA 工具包）。
- `BIGRABBIT_KERNEL_CACHE_SPECS` 仅适用于从源码构建。可提供以逗号分隔的内核列表，只预编译这些内核并将其打包到内核缓存 wheel 中，以缩短构建时间。默认构建全部内核。
- `BIGRABBIT_HOME`（默认 `~/.bigrabbit`）下的 `venvs/` 存放各版本的虚拟环境。升级时会先在新环境中检查依赖并运行 `br --help`，成功后再切换 `br`。仍有进程在使用旧环境时请保留该环境。
- `BIGRABBIT_BIN_DIR`（默认 `~/.local/bin`）存放 `br` 链接。如果尚未安装 uv，脚本也会将 uv 安装到此目录。
- `--yes` 允许脚本直接安装 uv，无需询问。在没有终端的环境（如 CI、`docker build`）中必须指定此选项。
- 脚本还会写入 `~/.config/environment.d/50-bigrabbit.conf`，下次登录后该文件会为桌面前端设置 `BIGRABBIT_BR_BIN`。
- `BIGRABBIT_KEEP_VERSIONS=N`（可选）在切换成功后清理旧环境，保留最近 N 个；详见下文[版本化环境、校验与回滚](#版本化环境校验与回滚)。
- 运行 `bash install.sh -h` 可查看这些选项。

## 版本化环境、校验与回滚

每次成功安装都会在 `$BIGRABBIT_HOME/venvs/<版本>.<后缀>/` 下创建一个新环境，
并把 `$BIGRABBIT_BIN_DIR` 中的 `br` 链接指向它，因此升级不会动到被替换的旧环境。
BigRabbit 维护一份环境注册表，支持校验、切换与回滚：

```bash
br versions scan      # 把已有环境纳入注册表（一次性）
br versions list      # 已登记版本；* 标记当前生效版本
br versions verify    # 重新校验各版本的完整性 manifest
br versions switch 0.0.2.abcd1234   # 校验后切换 br 链接
br rollback           # 切回上一个校验通过的版本
```

`br versions` 与 `br rollback` 接受 `--home` 和 `--bin-dir` 参数，用于非默认安装位置。

- **完整性 manifest**：每个环境带有一份 `manifest.json`，记录关键产物
  （`bin/br`、`pyvenv.cfg` 及已安装发行版元数据）的 sha256。只有目标版本通过
  校验才会执行切换或回滚；manifest 缺失、损坏或不匹配时会拒绝切换，并报告
  当前生效的版本。
- **保留策略**：运行安装器前设置 `BIGRABBIT_KEEP_VERSIONS=N`，切换成功后最多
  保留 N 个环境（默认保留全部）。当前版本和仍有进程在运行的环境绝不删除。
  之后可运行 `br versions prune --keep N` 手动执行同一策略；不加 `--yes` 时只
  列出将删除的内容。注册表位于 `$BIGRABBIT_HOME/registry.json`。
- **运行中的进程**：切换 `br` 链接不影响已在运行的环境；请如同安装选项所述，
  等旧环境进程退出后再删除它。

本功能只做本地版本管理，不含签名的远端更新源。未来的发布渠道可以在登记版本
前用公开签名校验下载内容；此处的注册表与 manifest 校验是该设计中的本地部分。

## 验证安装

```bash
br --version
# from source (run in the checkout):
.venv/bin/python -c "import bigrabbit.kernel._pinned_tensor, bigrabbit.kernel._cpu_moe"
# with install.sh:
"$(dirname "$(readlink -f "$(command -v br)")")/python" -c "import bigrabbit.kernel._pinned_tensor, bigrabbit.kernel._cpu_moe"
br bench bw          # optional: calibrates CPU vs PCIe bandwidth for the MoE backend
```

然后参阅[快速开始](quickstart.md)。

## 故障排查

- **`CUDA_HOME is required to build ...`**。安装前将 `CUDA_HOME` 设为 CUDA 13 工具包所在目录。
- **`CUDA_HOME` 下找不到 `nvcc`**。你使用的可能是 CUDA 的 runtime 或 base 镜像，或主机只安装了驱动。请安装完整工具包（使用 `-devel` 镜像或 NVIDIA 的 runfile 安装程序）。构建原生扩展和在运行时即时编译内核都需要编译器。
- **nvcc 与 torch 的 CUDA 主版本不一致**。`PATH` 指向较旧的 CUDA 工具包（如 11.x 或 12.x）。将 `CUDA_HOME` 和 `PATH` 指向 CUDA 13。
- **构建时出现 `Error: unsupported instruction 'vpdpbusd'`**。系统汇编器版本过旧，例如 Ubuntu 20.04 自带 binutils 2.34。请使用 Ubuntu 22.04 或更新版本，或升级 binutils。
- **`bigrabbit.kernel._pinned_tensor is not installed`**。原生扩展尚未构建，例如只将源码目录加入了 `PYTHONPATH`，未执行安装。请重新运行 `uv pip install --python .venv/bin/python -e ".[accel]"`。
