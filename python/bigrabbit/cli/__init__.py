from __future__ import annotations

import sys
from collections.abc import Sequence
from typing import TextIO


def _print_help(file: TextIO) -> None:
    print(
        """usage: br <command> [args]

Commands:
  start       Choose a model, start serving and open DSH Web
  serve       Start the BigRabbit API server (use serve --video for video generation)
  prepare-dense  Compile and select dense kernels before serving a model
  shell       Chat with a BigRabbit server in the terminal
  ctl         Query and manage a running BigRabbit server
  monitor     Watch a running BigRabbit server in a full-screen terminal view
  daemon      Run the BigRabbit supervisor (persistent engine service)
  launch      Configure and launch an agent against a BigRabbit server
  checkpoint  Convert an HF safetensors checkpoint to BRW
  bench       Run a micro-benchmark (e.g. "bench bw" = CPU vs PCIe bandwidth)
  video       Generate a local video (Wan2.1 or MiniMax-H3)
  generate    Alias for video
  versions    List, verify and switch installed BigRabbit versions
  rollback    Switch back to the previous verified BigRabbit version

Use "br <command> --help" for command-specific options.
Use "br --version" to print the BigRabbit version.""",
        file=file,
    )


def _run_start(argv: list[str]) -> int:
    from bigrabbit.cli.start import main

    return main(argv)


def _run_serve(argv: list[str]) -> int:
    if argv[:1] == ["--video"]:
        from bigrabbit.server.video import main

        return main(argv[1:])

    from bigrabbit.server import launch_server

    launch_server(argv=argv, prog="br serve")
    return 0


def _run_prepare_dense(argv: list[str]) -> int:
    from bigrabbit.cli.prepare_dense import main

    return main(argv, prog="br prepare-dense")


def _run_shell(argv: list[str]) -> int:
    from bigrabbit.shell import main

    return main(argv, prog="br shell")


def _run_launch(argv: list[str]) -> int:
    from bigrabbit.cli.launch import main

    return main(argv, prog="br launch")


def _run_checkpoint(argv: list[str]) -> int:
    from bigrabbit.checkpoint.__main__ import main

    return main(argv, prog="br checkpoint")


def _run_monitor(argv: list[str]) -> int:
    try:
        from bigrabbit.monitor import main
    except ModuleNotFoundError as exc:  # textual is declared, but a bare checkout may lack it
        raise SystemExit(f"br monitor needs the Python package {exc.name!r}, which is not installed")

    return main(argv, prog="br monitor")


def _run_ctl(argv: list[str]) -> int:
    from bigrabbit.cli.ctl import main

    return main(argv, prog="br ctl")


def _run_daemon(argv: list[str]) -> int:
    from bigrabbit.daemon import main  # torch-free supervisor

    return main(argv, prog="br daemon")


def _run_generate(argv: list[str]) -> int:
    from bigrabbit.cli.video import main

    return main(argv, prog="br generate")


def _run_video(argv: list[str]) -> int:
    from bigrabbit.cli.video import main

    return main(argv, prog="br video")


def _run_versions(argv: list[str]) -> int:
    from bigrabbit.cli.versions import main

    return main(argv, prog="br versions")


def _run_rollback(argv: list[str]) -> int:
    from bigrabbit.cli.versions import rollback_main

    return rollback_main(argv, prog="br rollback")


def _print_bench_help(file: TextIO) -> None:
    print(
        """usage: br bench <subcommand> [args]

Subcommands:
  bw          Benchmark CPU vs PCIe bandwidth and pick the MoE backend (hybrid/offload)

Use "br bench <subcommand> --help" for subcommand-specific options.""",
        file=file,
    )


def _run_bench(argv: list[str]) -> int:
    if not argv:
        _print_bench_help(sys.stderr)
        return 2
    sub = argv[0]
    if sub in {"-h", "--help"}:
        _print_bench_help(sys.stdout)
        return 0
    if sub == "bw":
        from bigrabbit.moe.benchbw import main

        return main(argv[1:], prog="br bench bw")
    print(f"unknown br bench subcommand: {sub}", file=sys.stderr)
    _print_bench_help(sys.stderr)
    return 2


COMMANDS = {
    "start": "_run_start",
    "serve": "_run_serve",
    "prepare-dense": "_run_prepare_dense",
    "shell": "_run_shell",
    "ctl": "_run_ctl",
    "monitor": "_run_monitor",
    "daemon": "_run_daemon",
    "launch": "_run_launch",
    "checkpoint": "_run_checkpoint",
    "bench": "_run_bench",
    "video": "_run_video",
    "generate": "_run_generate",
    "versions": "_run_versions",
    "rollback": "_run_rollback",
}


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        _print_help(sys.stderr)
        return 2
    if args[0] in {"-h", "--help"}:
        _print_help(sys.stdout)
        return 0
    if args[0] in {"-V", "--version"}:
        from bigrabbit.version import __version__

        print(f"bigrabbit version {__version__}")
        return 0

    command = args[0]
    runner_name = COMMANDS.get(command)
    if runner_name is None:
        print(f"unknown br command: {command}", file=sys.stderr)
        _print_help(sys.stderr)
        return 2

    runner = globals()[runner_name]
    return runner(args[1:])
