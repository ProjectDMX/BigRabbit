# GGUF 检查点与硬件要求

[English](../gguf-memory.md) | **简体中文** · [文档目录](README.md)

选择检查点时，要同时看**主机可用内存和每张 GPU 的可用显存**。专家权重保存在主机内存中，GPU 则存放计算所需的权重、专家缓存和请求状态。增加显存并不能等量减少主机内存需求。

## 检查点

所有容量均以 **GiB（2³⁰ 字节）** 为单位。计算依据是各检查点中张量的实际类型和形状，也考虑了同一量化版本内的混合精度。

| 模型 | GGUF 检查点 | 下载大小 | 模型数据所需主机内存下限 | 完全合并专家布局后的主机内存 |
|---|---|---:|---:|---:|
| Qwen3.8-Flash-Next | [GSQ-RCO IQ2_XS](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/tree/ed59f92082b1e93c0e96d60a8b11aab089b52f09/IQ2_XS) | 63.35 | **33.27** | 35.08 |
| Qwen3.8-Flash-Next | [UD-IQ3_XXS，三分片](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/f4286609079916ed607e9516f511070ab987430d/UD-IQ3_XXS) | 76.33 | **45.73** | 54.57 |
| Qwen3.8-Flash-Next | [UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main/UD-Q4_K_XL) | 103.69 | **72.57** | 92.28 |
| GLM-5.3-Flash | [UD-Q4_K_XL](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF/tree/main/UD-Q4_K_XL) | 185.99 | **174.59** | 209.44 |

Flash-Next IQ3 的[内置 Safety 方案](safety.md#开始使用)使用[四分片版本](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/681a69fde6ae9334a7f9405718a21fd4c85dc79a/UD-IQ3_XXS)，下载量为 77.88 GiB。表中三分片版本的内存估算仅适用于该版本。

主机内存下限按不同专家布局分开存放计算，包含对齐填充后的专家权重区和加载后保留的缓冲区。不同布局共用一个缓存时，需要更宽的存储槽，主机内存用量可能增至最后一列所示的数值。实际分配量由缓存方案决定。

这些数字仅表示**模型数据的内存下限**，还需为加载峰值、运行时和操作系统预留空间。计算假设使用单张 GPU，关闭 MTP（`--speculative-method none`），输入嵌入存放在 GPU 上，禁用主机前缀缓存（预算由 `--prefix-cache-host-gib` 设置，参见[命令行指南](cli.md)），并将 Flash-Next 各层的嵌入表放在 SSD 上（`--host-table-backend disk`）。如果改用主机锁页内存存放这些表，表中各个 Qwen 检查点都要额外占用 **26.82 GiB**。启用主机前缀缓存还需加上配置的缓存预算。下载大小包含全部分片。Qwen 可选的 Q8_0 MTP 附加文件需要额外的 **2.60 GiB** 磁盘空间，首次启动时据此生成的 Q2_0 专家副本还会占用 **0.76 GiB**。GLM 的下载文件已包含 MTP 权重。

将选定版本的全部分片下载到同一目录，再将第一个分片的路径传给大白兔，无需转换。参见[加载 GGUF](models.md#gguf)。

## 最低显存需求

每种配置都需要满足以下理论条件。

```text
VRAM ≥ resident weights + expert cache + request state
       + execution workspace + CUDA graphs + driver/library allocations
```

启用 MTP 后，还需存放草稿模型的权重和状态。上下文越长，并发请求越多，请求状态占用的显存就越大。显存还要能容纳启动和校准期间的峰值用量。

在单张 GPU 且关闭 MTP 的情况下，最小的 wave 专家缓存使用共享池，槽位数等于一层的专家数。权重和缓存的显存占用如下。

| 检查点 | 常驻权重下限 | 专家缓存 | 小计下限 | 对应的模型数据主机内存用量 |
|---|---:|---:|---:|---:|
| Qwen GSQ-RCO IQ2_XS | 3.50 | 0.73 | **4.22** | 35.08 |
| Qwen UD-IQ3_XXS（三分片） | 4.07 | 1.13 | **5.19** | 54.57 |
| Qwen UD-Q4_K_XL | 4.98 | 1.91 | **6.89** | 92.28 |
| GLM UD-Q4_K_XL | 9.08 | 4.94 | **14.02** | 209.44 |

小计未包含请求状态和执行开销，**不能作为运行服务器所需的最低显存容量**。主机内存一列按小容量 GPU 缓存所用的合并布局计算。将输入嵌入移到主机内存后，按表格顺序，显存小计将分别减少约 0.31 / 0.49 / 0.63 / 0.63 GiB，主机内存用量也会相应增加。

自动启动时会预留更大的专家缓存，以便让多项工作重叠执行，因此默认命令需要的显存多于上述小缓存配置。多张 GPU 上的部分数据会各存一份，需逐卡评估显存容量。

**已验证的配置**包括在 RTX 4090（24 GB）上运行 Qwen GGUF，以及在 RTX A6000（48 GB）上运行 GLM GGUF。这些配置已确认可用。完成启动和生成所需的最低显存容量尚未实测。

## 支持的 GPU

**需要 Linux x86_64、NVIDIA Ampere 或更新架构的 GPU、CUDA 13 和 r580 或更新版本的驱动。** 主机 CPU 必须支持 AVX2，AVX-512 可选。参见[安装要求](install.md#环境要求)。

| 架构 | 编译目标 | GPU 系列或示例 |
|---|---|---|
| Ampere | `sm_80`, `sm_86` | GeForce RTX 30; RTX A6000/A5000/A4000; A100/A30/A10/A40 |
| Ada Lovelace | `sm_89` | GeForce RTX 40; RTX 6000 Ada; L4/L40/L40S |
| Hopper | `sm_90` | H100/H200 |
| Blackwell | `sm_100`, `sm_120` | GeForce RTX 50; RTX PRO Blackwell; B200 |

表中列出的是各架构的编译目标。发布验证覆盖 RTX 4090 和 RTX A6000。显卡还需有足够的显存来运行所选配置。本版本不支持 RTX 20 系列和 T4。架构名称和计算能力以 [NVIDIA 的 GPU 列表](https://developer.nvidia.com/cuda/gpus)为准。

## 计算细节

[字节数明细](../data/gguf-memory.csv)依据各 GGUF 文件头中的张量类型和形状计算。主机内存估算包含槽位对齐、按页取整和读取缓冲区。显存估算包含加载器展开的浮点张量（至少按 BF16 计算）和对齐后的专家槽位，尚未计入设备分配时的取整开销。

这些估算仅适用于表中的文件。ISTA IQ2_XS 是[质量对比（英文）](../quality.md)中的 GGUF 基线。
