# 模型内部观测

[大白兔](../../README.zh-CN.md) · [English](../model-inspection.md) | **简体中文**

**模型回答时，最关注的是哪句话？** 换个问法，你能看到它的注意力随之转移。

## 同一张时刻表，问题只改一个字

我们把机场快线的时刻表给 Qwen4 看了两次，让它把话补完。第二次只把「**首**班车」改成了「**末**班车」。

<picture>
  <source media="(max-width: 660px)" srcset="../../assets/readme/zh-CN/airport-mobile.svg">
  <source type="image/svg+xml" srcset="../../assets/readme/zh-CN/airport.svg">
  <img src="../../assets/readme/zh-CN/airport-mobile.png" width="100%" alt="问首班车时，Qwen4 补出「上午」。改问末班车后，它对末班车那行的注意力从 33.6% 升到 60.1%，补出「下午」的概率从 0.8% 升到 39.9%，最终补出「下午」。">
</picture>

从「首」换成「末」，模型分给末班车那行的注意力从 **33.6%** 升到 **60.1%**。接下来写出「下午」的概率，也从不到 **1%** 升到近 **40%**。

<details>
<summary>图里的百分比怎么看？</summary>

紫色表示模型预测下一个词时，第 15 层分给两条发车信息的注意力。剩下的注意力落在待补全的句子上。单凭注意力无法断定模型为什么选了某个词。

绿色表示在相同输入下单独测得的下一个词的概率。图里只列了「上午」和「下午」，其余概率分给了其他词。

[用 Qwen4-35B-A3B UD-Q4_K_XL 复现这个例子](dmi.md#机场快线)

</details>

## 大白兔怎么看到这些变化？

大白兔内置了 [DMI（Deep Model Inspection）](https://github.com/ProjectDMX/DMI)，能在模型运行时直接读取内部信号。你可以用它观察模型如何回答，内置的安全功能也通过它发现可疑操作。

<picture>
  <source type="image/svg+xml" srcset="../../assets/readme/zh-CN/inspection.svg">
  <img src="../../assets/readme/zh-CN/inspection.png" width="100%" alt="模型推理时，DMI 读取内部信号，供应用分析回答或提示需要审核的操作。">
</picture>

比如，你只想比价，助手却听了酒店网页上的「**立即预订**」，准备下单。一旦大白兔发现风险，[DSH 会先让你确认](safety.md#在-dsh-中审批)。你可以拒绝预订，让助手继续比价。

## 自己试试

<details>
<summary>复制一段提示词，让编程助手帮你跑</summary>

用编程助手打开大白兔的代码仓库，发给它这段话。

```text
请按 docs/zh-CN/dmi.md 和 docs/dmi-extensions.md 的说明，
用我本地的 Qwen4 复现中文版「机场快线」。先检查版本是否支持。
如果需要下载文件或改动正在运行的服务，先问我。
把两次回答并排列出来，标出模型给每条发车信息分了多少注意力，
以及下一个词是「上午」和「下午」的概率。直接显示词语，不用编号。
```

</details>

**开发文档** · [DMI 使用指南](dmi.md) · [打分接口](logit-readouts.md) · [给编程助手的扩展规范（英文）](../dmi-extensions.md)
