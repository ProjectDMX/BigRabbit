# 快速开始

[English](../quickstart.md) | **简体中文** · [文档目录](README.md)

[安装大白兔](install.md#使用-installsh-安装)后，运行 [`br start`](cli.md#br-start) 选择模型并打开 DSH Web。
只需后台 API 服务时用 `br start --no-dsh`，停止服务用 `br daemon stop`。下文介绍如何在前台直接启动服务器。

## 启动服务

使用完整的 Flash-Next BigRabbit 2-bit 检查点时，服务会自动选用[内置 Safety 方案](safety.md#开始使用)。

```bash
br serve --model Samfisheryu/Qwen3.8-flash-next-nowag-2bit
```

这个检查点已包含基础模型的其余权重、逐层嵌入表（PLE）、MTP 权重、分词器和配置，无需另行下载基础模型或指定 `--nowag-expert-path`。

NoWAG 和 NVFP4 的下载大小分别约为 92 GiB 和 126 GiB。请另为运行时缓存预留磁盘空间。显存需求见[硬件指南](gguf-memory.md)。

部分 Flash-Next GGUF 版本也有[内置方案](safety.md#开始使用)。使用 Flash-Next NVFP4 时，需指定为该版本校准的方案。若不启用监控，可显式指定 `--safety-config off`。

```bash
br serve --model RadixArk/Qwen3.8-Flash-Next-NVFP4 --safety-config /path/to/plan.json
```

也可以先把 2-bit 检查点下载到本地，之后直接从该目录启动。

```bash
hf download Samfisheryu/Qwen3.8-flash-next-nowag-2bit --local-dir ./flash-next-nowag
br prepare-dense --model ./flash-next-nowag
br serve --model ./flash-next-nowag
```

`prepare-dense` 会编译并选择 FP8 稠密层内核，完成后退出。它与 `serve` 应使用相同的启动参数和缓存目录，详见[启动前准备](install.md#从源码安装)。

- **双卡部署**。添加 `--tp-size 2 --gpu 0,1`，把模型分配到两张 GPU 上。
- **推测解码**。两个检查点默认都用原生多 token 预测（MTP）生成草稿。加上 `--speculative-method none` 可关闭。
- **上下文长度**。默认保留检查点声明的上限。如果现有缓存连一个完整请求都放不下，启动时会提示可支持的长度。可用 `--max-seq-len-override <tokens>` 显式指定上限，也可增加缓存容量。`/v1/models` 返回实际配置的上限。
- **长请求**。主机 KV 可用时，Qwen4 默认使用 `overflow`，优先保留活跃 KV，单条超长请求独占运行时可读取主机历史。要并发处理多篇长文档，可指定 `--kv-placement tiered`，让多个请求同时读取主机 KV。这也是 Qwen3.8-Flash-Next 在主机 KV 可用时的默认策略。`--kv-placement gpu` 要求所有活跃 KV 留在显存中。`--prefix-cache-host-gib 0` 会关闭整个主机缓存层。

数据类型、注意力与 MoE 后端、缓存大小、组批方式，以及工具调用和推理内容的解析方式，都会根据模型和 GPU 自动确定。可调参数见[命令行参考](cli.md)。

看到日志 `API server is ready to serve on 127.0.0.1:1919` 后即可发送请求。服务就绪前，生成请求会收到 HTTP 503。

## 发送请求

在另一个终端中查看当前加载的模型。

```bash
curl http://127.0.0.1:1919/v1/models
```

`data[0].context_length` 和 `max_model_len` 表示服务器可接受的最大请求长度，包含提示词和输出。`br launch` 会根据这个上限配置智能体。

下例使用前面的 2-bit 模型。若 `data[0].id` 不同，请将 `model` 改为实际返回的 ID。

```bash
curl http://127.0.0.1:1919/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen3.8-flash-next-nowag-2bit",
    "messages": [{"role": "user", "content": "What is a Mixture-of-Experts model?"}],
    "max_tokens": 256,
    "stream": true
  }'
```

大白兔同时支持 OpenAI 和 Anthropic 的客户端。把客户端的基础 URL 指向本机服务即可。

- **OpenAI** 支持 `/v1/chat/completions`、`/v1/responses` 和 `/v1/models`。
- **Anthropic** 支持 `/v1/messages` 和 `/v1/messages/count_tokens`。
- **原始提示词** 可直接发给 `POST /generate`。该接口不套用聊天模板，使用贪心解码，接受 `{"prompt": ..., "max_tokens": N, "ignore_eos": false}`，以 `data: {"text": ...}` 事件流返回结果。命令行可使用 `br ctl generate`。

请求参数和限制见 [API 行为](cli.md#api-行为)。

## 在终端对话

第一条命令连接已经运行的服务。第二条在同一进程内启动引擎并进入对话，任选其一即可。

```bash
br shell                                    # attach to the server above
br shell --model Samfisheryu/Qwen3.8-flash-next-nowag-2bit   # start an engine and chat, one process
```

输入 `/help` 查看可用命令。连接已有服务时，客户端无需 GPU，也可以通过 `--server URL` 连接另一台机器上的服务。

## 接入编程智能体

```bash
br launch dsh   # dsh / claude / codex / hermes / openclaw / opencode
```

`br launch` 会写入智能体的模型服务配置，按需安装其命令行工具，再启动智能体并连接本机服务。没有交互终端时，请传入 `-y`，否则安装会取消。可先用 `--dry-run` 预览改动。

DSH 可以直接读取公开网址。如需[网页搜索](cli.md#网页工具)，请在启动 DSH 前设置 `DEEPSEEK_SEARCH_API_KEY`。

DSH 使用[指定版本](cli.md#dsh)并在 Web 界面中加载[内置审批插件](safety.md#在-dsh-中审批)。当工具调用触发策略时，DSH 会先征求你的同意。若你拒绝，下一个匹配的请求会触发[重放](safety.md#拒绝后的重放)。

带策略的方案默认先缓存整轮回复。如需立即流式输出且不重放，可在方案中设置 `"mode": "monitor"`。其他智能体沿用各自的权限审批流程。
