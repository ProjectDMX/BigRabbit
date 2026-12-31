# Contributing to BigRabbit

Bug reports, benchmark results, and documentation fixes are welcome. For a new
model, backend, or change to a default, open an issue first so we can agree on
the expected behavior and how to verify it. Small fixes can go straight to a PR.

## Report a problem

[Search existing issues](https://github.com/ProjectDMX/BigRabbit/issues) and
include the smallest example that shows the problem. Use a synthetic prompt
and remove credentials, DSH sign-in links, and private data. Report suspected
[vulnerabilities privately](SECURITY.md).

## Make a change

For next-token scores, custom model readouts or Safety probes, start with the
[integration guide for coding agents](docs/dmi-extensions.md). Its client
and plugin templates work outside the engine.

Fork the repository and work on a branch from `main`. Follow the
[source build guide](docs/install.md#install-from-source). In that checkout,
install the development dependencies and run the checks relevant to your change.

```bash
source .venv/bin/activate
uv pip install --python .venv/bin/python -e ".[accel,dev]"
uvx ruff@0.17.3 check --select E9,F63,F7,F82 .
```

Keep model-specific behavior in the component that implements it. For example,
a new model that supports an existing attention interface should use the existing
registration path without adding a model-name check to the scheduler.
[How a request runs](docs/engine.md) shows the boundaries.

## Show what changed

- **Bug fixes.** Include a reproducible case and the result before and after
  the fix. The [testing guide](tests/README.md) lists focused suites and
  prerequisites. If you use coding agents, give a separate test author the
  public behavior without sharing the implementation or diff.
- **Models and kernels.** Name the reference implementation, checkpoint,
  precision, and hardware. Give the inputs and the numerical comparison.
- **Performance.** Use the same workload and hardware for both runs. Record
  concurrency, prompt and output lengths, cache reuse, speculative decoding,
  and Safety mode. Distinguish [engine rates](docs/monitoring.md#tokens-and-throughput)
  from end-to-end throughput. See [benchmarks](benchmarks/README.md).
- **User-facing changes.** Update the affected guides in English and
  [Simplified Chinese](docs/zh-CN/README.md) where both exist.

Open a focused PR against `main`. Include test commands, results, and any
checks you could not run. The [CI workflow](.github/workflows/ci.yml) runs
lint, GPU-free tests, and the Safety integration suite.

Before merging into `main`, wait for the `lint` and `test` checks to pass and
for approval from another reviewer with write access. This applies to
maintainers too. Request a fresh review after pushing code changes.

Follow the [code of conduct](CODE_OF_CONDUCT.md). Preserve upstream licenses
and attribution when adapting code. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

## Titles and triage

Choose the [issue form](https://github.com/ProjectDMX/BigRabbit/issues/new/choose)
that fits your report. Keep its title prefix and describe the problem or goal.
Use `[Performance]` for a slowdown and `[Benchmark]` to share measurements.
Each form sets a category and `needs-triage`. A blank issue is also welcome.

Write PR titles in English as `type(scope): summary`. The scope is optional.
Aim for 72 characters or fewer. Use `!` before the colon for a breaking change
and explain the migration in the PR body.

- `fix(memory): avoid OOM during concurrent prefill`
- `perf(kernel): reduce Q4 decode latency`
- `feat(cli)!: rename the cache option`
- `release: BigRabbit v0.0.2`

Use `feat`, `fix`, `perf`, `refactor`, `docs`, `test`, `bench`, `release`,
`ci`, `build` or `chore`. The title check is advisory. Automation suggests
labels from the title and files and marks outside contributions. Maintainers
can adjust titles and labels before merging.

### For maintainers

- Remove `needs-triage` after the first review. Use `needs-reproduction`,
  `confirmed` or `blocked` when applicable. Set `P0` for immediate blockers,
  `P1` for high impact or `P2` for normal priority.
- Use `help wanted` for open work and `good first issue` for well-scoped
  starter tasks. Apply `highlight` or `hotfix` deliberately.
- Group planned fixes under a milestone matching the release tag, such as
  `v0.0.2`. Review the [generated release categories](.github/release.yml)
  and contributor credits. For a batch release, include the individual changes
  and credit their authors in the reviewed notes. GitHub sees only the PRs
  merged into this repository.

### Release notes

For a tag such as `v1.2.3`, copy the [bilingual template](docs/releases/TEMPLATE.md)
to `docs/releases/1.2.3.md` in the release PR. Follow the
[v0.0.2 layout](https://github.com/ProjectDMX/BigRabbit/releases/tag/v0.0.2).
Start with an English summary, put the full Simplified Chinese translation in
the collapsed `<details>` block, then continue with the English sections.
Replace the TODO comments and remove unused sections in both languages.
Check that defaults, upgrade commands and measurements agree.

The [release workflow](.github/workflows/wheels.yml) sets the title to
`BigRabbit v1.2.3` from the tag. The Markdown file supplies only the body.
After publishing, the workflow checks both fields on GitHub.
