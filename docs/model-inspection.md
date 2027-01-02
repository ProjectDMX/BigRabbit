# Model Inspection

[BigRabbit](../README.md) · **English** | [简体中文](zh-CN/model-inspection.md)

**What caught the model’s attention just before it answered?** With BigRabbit, you can see how its focus shifts when you change a question.

## One timetable, two questions

We gave Qwen4 the same Airport Express timetable twice. We changed just one word, from **first** to **last**, and asked it to finish the sentence.

<picture>
  <source media="(max-width: 660px)" srcset="../assets/readme/airport-mobile.svg">
  <source type="image/svg+xml" srcset="../assets/readme/airport.svg">
  <img src="../assets/readme/airport-mobile.png" width="100%" alt="Qwen4 completed the first train sentence with nine and the last train sentence with six. Attention to the last train rose from 22.5% to 53.5%. The probability of six rose from 24.5% to 69.9%.">
</picture>

Qwen4 got both right. But the first answer was a closer call. It gave **nine** a 35.7% chance and **six** a 24.5% chance. For the last train, **six** jumped to 69.9%.

<details>
<summary>What do the percentages mean?</summary>

Purple shows how much attention each timetable entry received at layer 15 as Qwen4 predicted the next word. The rest went to the unfinished sentence. Attention alone can’t tell us why a model chose a word.

Green shows each word’s probability in a separate measurement with the same input. Other possible words account for the rest.

[Reproduce the example with Qwen4-35B-A3B UD-Q4_K_XL](dmi.md#airport-express)

</details>

## How BigRabbit looks inside

BigRabbit uses [Deep Model Inspection (DMI)](https://github.com/ProjectDMX/DMI) to read signals from inside the model while it runs. The same connection powers custom measurements and built-in Safety.

<picture>
  <source type="image/svg+xml" srcset="../assets/readme/inspection.svg">
  <img src="../assets/readme/inspection.png" width="100%" alt="DMI reads model signals during inference. Applications can inspect answers or flag actions for review.">
</picture>

Imagine asking an agent to compare hotel prices. A listing tells it to **book now**. If Safety flags the booking, [DSH shows you the proposed action](safety.md#approval-in-dsh) so you can decline it and keep comparing prices.

## Try it yourself

<details>
<summary>Copy a prompt for your coding agent</summary>

Open the BigRabbit repository in your coding agent and paste this request.

```text
Follow docs/dmi.md and docs/dmi-extensions.md to reproduce the English
Airport Express example with my local Qwen4 model. Check that my version
supports the example. Ask before downloading anything or changing a running
service. Show the two answers side by side, the attention each timetable
entry received and the probability of each next word. Display the words instead of their numeric IDs.
```

</details>

**For developers** · [DMI guide](dmi.md) · [Scoring API](logit-readouts.md) · [Extension guide for coding agents](dmi-extensions.md)
