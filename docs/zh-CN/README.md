# 大白兔中文文档

[English](../README.md) | **简体中文** · [中文首页](../../README.zh-CN.md)

## 运行服务

| 我想做什么 | 指南 |
| --- | --- |
| 安装命令行工具或从源码构建 | [安装指南](install.md) |
| 在 Windows 11 上使用 NVIDIA 显卡 | [PowerShell 一键安装与 WSL2](windows.md) |
| 启动服务并发送第一个请求 | [快速开始](quickstart.md) |
| 选择模型、估算内存和显存需求，或处理图片 | [支持的模型](models.md) · [GGUF 硬件需求](gguf-memory.md) |
| 在本地生成视频 | [样片、性能与运行命令](video.md) |
| 看模型在回答时关注了哪段话 | [模型内部观测](model-inspection.md) |
| 读取隐藏状态、注意力和 logits | [DMI 使用指南](dmi.md) · [打分与插件](logit-readouts.md) |
| 让编程助手开发自定义模型观测 | [DMI 扩展规范（英文）](../dmi-extensions.md) · [探针与监听器](../examples/inspection/) · [HTTP 插件](../examples/topk/) |
| 配置探针、安全策略和工具调用审批 | [Safety](safety.md) |
| 接入编程智能体 | [启动智能体](cli.md#br-launch) · [DSH Web](cli.md#dsh) · [网页搜索](cli.md#网页工具) |
| 查看延迟、吞吐量和内存占用 | [运行监控](monitoring.md) · [命令行参考](cli.md) |

## 性能与质量

- [智能体工作负载](performance.md#智能体工作负载)介绍并发编程会话和八个智能体协作任务的回放结果。
- [推理性能](performance.md#并发吞吐)对比并发吞吐和单请求速度。
- [量化质量（英文）](../quality.md)对比专家权重的显存占用和六项基准测试的得分。
- [构建质量回归门](quality.md)介绍 golden 集、top-1/KL 门禁与 compare 命令的用法。

## 开发文档（英文）

- [请求执行过程](../engine.md) · [ReplaySSM](../replayssm.md) · [运行时源码](../../python/bigrabbit/)
- [构建预编译内核](../../packages/kernel-cache/README.md)
- [运行测试](../../tests/README.md) · [测量性能](../../benchmarks/README.md)
