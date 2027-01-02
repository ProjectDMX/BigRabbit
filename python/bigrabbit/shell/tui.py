"""The interactive terminal chat: prompt loop, status bar, and the ``/`` commands.

Everything it knows about the model comes over HTTP from the server it attached to (see
:mod:`bigrabbit.shell.client`) -- the served model id, the thinking gears the family supports,
the cache geometry behind the status bar. No engine imports, no torch.
"""

from __future__ import annotations

import asyncio
import contextlib
import shutil
import signal
import time
from dataclasses import dataclass
from typing import List, Tuple

from bigrabbit.cli.cache_report import (
    cache_rate,
    expert_slots,
    format_bytes,
    format_cache_status,
    format_percent,
)
from bigrabbit.env import ENV
from bigrabbit.metrics_report import format_request, format_value
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.shortcuts import PromptSession
from prompt_toolkit.styles import Style

from bigrabbit.readiness import format_progress

from .client import (
    ContentDelta,
    ReasoningDelta,
    Sampling,
    ShellClient,
    ShellClientError,
    TurnDone,
)
from .render import (
    SHELL_FALLBACK_WIDTH,
    SHELL_STATUS_REFRESH_INTERVAL,
    ShellConsoleRenderer,
    ShellOutputBuffer,
    ShellStatusLine,
)

# How often the status bar re-reads /v1/stats while a turn is streaming. Matched to the bar's
# own repaint interval; the endpoint is a dict read on the server and is excluded from its
# access log (see server/access_log_filter.py), so polling it is free.
STATS_POLL_INTERVAL = SHELL_STATUS_REFRESH_INTERVAL
# Minimum gap between two "loading ..." lines while waiting for a server to come up. A phase
# change always prints immediately.
LOAD_PROGRESS_INTERVAL = 2.0


def _format_shell_model_label(model_id: str) -> str:
    name = str(model_id).rstrip("/").rsplit("/", 1)[-1] or str(model_id)
    lower_name = name.lower()
    if "qwen3.5" in lower_name:
        return "Qwen3.5"
    if "qwen3" in lower_name:
        return "Qwen3"
    return name


def _apply_think_command(
    arg: str, gears: Tuple[str, ...], current: str | None
) -> Tuple[str | None, str]:
    """Resolve a ``/think`` argument to ``(new_gear, message)``. ``new_gear`` is the gear to use
    going forward (unchanged on status/invalid input); ``message`` is the line to print."""
    if not gears:
        return current, "This model has no shell-controllable thinking."
    if arg in ("", "status"):
        return current, f"Thinking: {current} (available: {', '.join(gears)})"
    if arg == "toggle":
        idx = gears.index(current) if current in gears else -1
        nxt = gears[(idx + 1) % len(gears)]
        return nxt, f"Thinking: {nxt}"
    if arg in gears:
        return arg, f"Thinking: {arg}"
    return current, f"Usage: /think [{'|'.join(gears)}|toggle|status]"


def _cache_usage(resizable: bool) -> str:
    return "/cache [status | moe <slots>]" if resizable else "/cache [status]"


@dataclass
class ShellStats:
    expert_slots: int = 0
    cache_rate: float | None = None
    safety_holds: bool = False  # Safety holds each turn's output until its verdict
    model_label: str | None = None
    think_gear: str | None = None
    status: str = "idle"
    # This turn's usage and the engine's decode speed for it, once the server settles them:
    # stream fragments are not tokens, and their arrival is not the generation speed.
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    decode_tps: float | None = None
    kv_used_pages: int = 0
    kv_total_pages: int = 0
    # KV page unit, so the status bar can render kv in tokens (pages x page_size).
    page_size: int = 1
    mamba_used_slots: int = 0
    mamba_total_slots: int = 0
    swa_used_tokens: int = 0
    swa_total_tokens: int = 0
    gpu_mem_bytes: int = 0
    shared_pool: dict | None = None
    def reset(self) -> None:
        self.status = "idle"
        self.prompt_tokens = self.completion_tokens = self.decode_tps = None

    def mark_started(self) -> None:
        self.reset()
        # Under a holding Safety the first delta can come long after prefill ends.
        self.status = "waiting for first delta" if self.safety_holds else "prefill"

    def apply_usage(self, done: TurnDone) -> None:
        """The turn's usage as the server reports it at the end of the stream."""
        self.prompt_tokens, self.completion_tokens = done.prompt_tokens, done.completion_tokens

    def apply_stats_doc(self, doc: dict) -> None:
        """Absorb a ``/v1/stats`` document. Every pool keeps last-known-value semantics: a
        model without that pool reports null and the segment stays off the bar."""
        kv = doc.get("kv")
        if isinstance(kv, dict) and int(kv.get("total_pages", 0) or 0) > 0:
            self.kv_used_pages = int(kv.get("used_pages", 0) or 0)
            self.kv_total_pages = int(kv["total_pages"])
            self.page_size = int(kv.get("page_size", 1) or 1)
        mamba = doc.get("mamba")
        if isinstance(mamba, dict) and int(mamba.get("total_slots", 0) or 0) > 0:
            self.mamba_used_slots = int(mamba.get("used_slots", 0) or 0)
            self.mamba_total_slots = int(mamba["total_slots"])
        swa = doc.get("swa")
        if isinstance(swa, dict) and int(swa.get("total_pages", 0) or 0) > 0:
            # /v1/stats denominates the window pool in its own pages; the bar shows tokens.
            swa_page_size = int(swa.get("page_size", 1) or 1)
            self.swa_used_tokens = int(swa.get("used_pages", 0) or 0) * swa_page_size
            self.swa_total_tokens = int(swa["total_pages"]) * swa_page_size
        vram = int(doc.get("vram_bytes", 0) or 0)
        if vram > 0:
            self.gpu_mem_bytes = vram
        self.shared_pool = doc.get("shared_pool") or self.shared_pool
        self.safety_holds = doc.get("safety") == "active"

    def apply_cache_status(self, doc: dict) -> None:
        """Absorb a ``/v1/cache/status`` document: expert residency as /cache and br monitor
        show it (expert slots on the GPU over the model's routed experts)."""
        geometry = doc.get("geometry") or {}
        self.expert_slots, _ = expert_slots(doc)
        self.cache_rate = cache_rate(self.expert_slots, geometry)
        page_size = int(geometry.get("page_size", 0) or 0)
        if page_size > 0:
            self.page_size = page_size

    def mark_finished(self) -> None:
        self.status = "done"

    def format(self) -> str:
        prefix = f"[{self.status}]"
        if self.model_label:
            prefix += f" {self.model_label}"
            if self.think_gear is not None:
                prefix += f" ({self.think_gear})"
        token_status = (f"↓{format_value(self.prompt_tokens)} ↑{format_value(self.completion_tokens)} "
                        f"{format_value(self.decode_tps)} tok/s")
        segments = [prefix, token_status]
        if self.cache_rate is not None:  # MoE models only
            segments.append(f"expert residency {format_percent(self.cache_rate)} "
                            f"({self.expert_slots} slots)")
        if self.kv_total_pages > 0:
            kv_pct = format_percent(self.kv_used_pages / self.kv_total_pages)
            ps = self.page_size
            segments.append(f"kv {self.kv_used_pages * ps}/{self.kv_total_pages * ps} {kv_pct}")
        if self.mamba_total_slots > 0:  # hybrid (GDN) models only
            segments.append(f"mamba {self.mamba_used_slots}/{self.mamba_total_slots}")
        if self.swa_total_tokens > 0:  # SWA (window pool) models only
            swa_pct = format_percent(self.swa_used_tokens / self.swa_total_tokens)
            segments.append(f"swa {self.swa_used_tokens}/{self.swa_total_tokens} {swa_pct}")
        if self.shared_pool is not None:
            pool = self.shared_pool
            segments.append(f"shared {format_bytes(pool['held_bytes'])}"
                            f"/{format_bytes(pool['budget_bytes'])}")
        if self.gpu_mem_bytes > 0:
            segments.append(f"torch {format_bytes(self.gpu_mem_bytes)}")
        return " | ".join(segments)


async def _handle_cache_command(
    args: List[str], client: ShellClient, stats: ShellStats, renderer: ShellConsoleRenderer
) -> bool | None:
    """Show cache usage or resize explicit expert slots. Return whether resizing is available."""
    from bigrabbit.cli.ctl import parse_count

    try:
        doc = await client.cache_status()
    except ShellClientError as exc:
        renderer.write(f"{exc}\n")
        return None
    geometry = doc.get("geometry") or {}
    stats.apply_cache_status(doc)
    resizable = "moe_experts" in (geometry.get("limits") or {})
    if not args or args == ["status"]:
        renderer.write(format_cache_status(doc) + "\n")
        return resizable
    tokens = args[0].split("=", 1) if len(args) == 1 else args
    if not resizable or len(tokens) != 2 or tokens[0].lower() != "moe":
        renderer.write(f"Usage: {_cache_usage(resizable)}\n")
        return resizable
    try:
        slots = parse_count(tokens[1])
    except ValueError as exc:
        renderer.write(f"{exc}\n")
        return resizable
    size = slots * int((geometry.get("unit_bytes") or {}).get("moe_per_expert") or 0)
    detail = f" ({format_bytes(size)})" if size else ""
    renderer.write(f"Rebuilding cache (moe={slots} slots{detail}); serving pauses until done...\n")
    try:
        result = await client.cache_rebuild(moe_cache_size=slots)
    except ShellClientError as exc:
        renderer.write(f"{exc}\n")
        return resizable
    status = result.get("status")
    if status != "ok":
        detail = f": {result['error']}" if result.get("error") else ""
        renderer.write(f"Cache rebuild {status}{detail}\n")
        return resizable

    renderer.write("Cache rebuilt.\n")
    with contextlib.suppress(ShellClientError):
        # Re-read and report the geometry the engine actually landed on: it resolves the sizes
        # itself (and the residency rate follows the new slot count), so the fresh table is a
        # truer answer than echoing back what was asked for.
        doc = await client.cache_status()
        stats.apply_cache_status(doc)
        renderer.write(format_cache_status(doc) + "\n")
    return resizable


def _help_text(think_gears: Tuple[str, ...], resizable: bool) -> str:
    """Shell commands available on the served model."""
    think = (
        f"/think [{'|'.join(think_gears)}|toggle|status]"
        if think_gears
        else "/think"
    )
    think_help = (
        "switch the model's thinking gear"
        if think_gears
        else "(this model has no controllable thinking)"
    )
    rows = [
        ("/help", "show this message"),
        (think, think_help),
        (_cache_usage(resizable), "show cache usage"),
        ("/reset", "clear the conversation history"),
        ("/exit", "quit (Ctrl-D also works)"),
    ]
    width = max(len(name) for name, _ in rows if len(name) < 40)
    lines = ["Commands:"]
    for name, help_text in rows:
        if len(name) >= 40:  # too long to pair with its help on one line
            lines.append(f"  {name}")
            continue
        lines.append(f"  {name.ljust(width)}  {help_text}".rstrip())
    lines.append("")
    lines.append("Ctrl-C cancels the turn being generated; Esc+Enter inserts a newline.")
    return "\n".join(lines)


@contextlib.contextmanager
def _sigint_cancels(task: asyncio.Task):
    """Bind ^C to "cancel this turn" for as long as ``task`` runs.

    Per turn, not once for the session: prompt_toolkit claims SIGINT while it owns the terminal
    (to deliver it as a key) and calls ``remove_signal_handler`` on the way out, which drops
    whatever the loop had registered -- a handler installed once would be silently gone after
    the first prompt. Outside a turn the default handling is what we want anyway: ^C at the
    prompt reaches prompt_toolkit as a keystroke and quits the shell."""
    loop = asyncio.get_running_loop()
    try:
        loop.add_signal_handler(signal.SIGINT, task.cancel)
    except (NotImplementedError, RuntimeError):  # Windows, or not the main thread
        yield
        return
    try:
        yield
    finally:
        with contextlib.suppress(NotImplementedError, RuntimeError):
            loop.remove_signal_handler(signal.SIGINT)


def _shell_sampling() -> Sampling:
    """Sampling for a shell turn. Unset knobs stay unset so the server fills them from the
    model's own generation_config.json (``--sampling-defaults model``)."""
    return Sampling(
        max_tokens=ENV.SHELL_MAX_TOKENS.value,
        temperature=ENV.SHELL_TEMPERATURE.value,
        top_p=ENV.SHELL_TOP_P.value,
        top_k=ENV.SHELL_TOP_K.value,
    )


async def run_shell(origin: str, *, connect_grace: float = 0.0, api_key: str | None = None) -> int:
    """Attach to the BigRabbit server at ``origin`` and run the terminal chat.

    ``connect_grace`` is how long to keep retrying a refused connection before giving up --
    left at 0 when attaching to a server the user says is already running, raised when the
    caller just started one in this process (see ``server/api_server.py``).
    ``api_key`` authenticates against a server started with ``--api-key``; None lets the
    client fall back to the environment's key, then the placeholder."""
    client = ShellClient(origin, api_key=api_key)
    try:
        return await _run_shell(client, origin, connect_grace=connect_grace)
    finally:
        await client.aclose()


async def _run_shell(client: ShellClient, origin: str, *, connect_grace: float) -> int:
    write = ShellConsoleRenderer._write_stdout
    last_line = ""
    last_at = 0.0

    def _on_progress(doc: dict) -> None:
        """One line per phase, then at most one per LOAD_PROGRESS_INTERVAL -- a 60 GiB
        checkpoint moves ``done_bytes`` far too often to echo every reading."""
        nonlocal last_line, last_at
        line = format_progress(doc)
        now = time.monotonic()
        new_phase = line.split(":", 1)[0] != last_line.split(":", 1)[0]
        if line == last_line or (not new_phase and now - last_at < LOAD_PROGRESS_INTERVAL):
            return
        last_line, last_at = line, now
        write(f"{line}\n")

    try:
        await client.wait_until_ready(on_progress=_on_progress, connect_grace=connect_grace)
        model_id = await client.model_id()
    except ShellClientError as exc:
        write(f"{exc}\n")
        return 1
    except (KeyboardInterrupt, asyncio.CancelledError):
        return 130

    if not model_id:
        write(f"{origin} reports no served model\n")
        return 1

    # Best-effort: an unreadable status bar is not a reason to refuse to chat.
    cache_doc: dict = {}
    stats_doc: dict = {}
    with contextlib.suppress(ShellClientError):
        cache_doc = await client.cache_status()
        stats_doc = await client.stats()

    geometry = cache_doc.get("geometry") or {}
    reasoning = geometry.get("reasoning") or {}
    think_gears: Tuple[str, ...] = tuple(reasoning.get("gears") or ())
    think_kwargs: dict = reasoning.get("kwargs") or {}
    think_gear: str | None = reasoning.get("default")

    resizable = "moe_experts" in (geometry.get("limits") or {})

    stats = ShellStats(model_label=_format_shell_model_label(model_id), think_gear=think_gear)
    stats.apply_cache_status(cache_doc)
    stats.apply_stats_doc(stats_doc)

    write(f"BigRabbit shell -> {model_id} @ {origin}  (/help for commands, /exit to quit)\n")

    terminal_size = shutil.get_terminal_size((SHELL_FALLBACK_WIDTH, 24))
    status_line = ShellStatusLine(
        stats.format,
        display_width=terminal_size.columns,
        display_height=terminal_size.lines,
    )
    renderer = ShellConsoleRenderer(
        write=status_line.write_output,
        display_width=terminal_size.columns,
    )
    history: List[Tuple[str, str]] = []

    async def poll_stats() -> None:
        """Keep the status bar live while a turn streams: pools, memory, expert residency. Token
        counts come only from this turn's own stream: service totals include other clients."""
        while True:
            await asyncio.sleep(STATS_POLL_INTERVAL)
            try:
                doc, cache = await client.stats(), await client.cache_status()
            except ShellClientError:
                continue  # a blip in the status bar must never break the turn
            stats.apply_stats_doc(doc)
            stats.apply_cache_status(cache)
            status_line.force()

    async def run_turn(cmd: str) -> None:
        nonlocal history
        messages: List[dict] = []
        for user_msg, assistant_msg in history:
            messages.append({"role": "user", "content": user_msg})
            messages.append({"role": "assistant", "content": assistant_msg})
        messages.append({"role": "user", "content": cmd})

        stats.think_gear = think_gear
        stats.mark_started()
        terminal_size = shutil.get_terminal_size((SHELL_FALLBACK_WIDTH, 24))
        renderer.display_width = terminal_size.columns
        status_line.display_width = terminal_size.columns
        status_line.display_height = terminal_size.lines
        output_buffer = ShellOutputBuffer(renderer)
        status_line.activate()
        poller = asyncio.create_task(poll_stats())

        answer: List[str] = []
        failure: str | None = None
        cancelled = False
        response_id = None
        events = client.chat(
            messages,
            model=model_id,
            sampling=_shell_sampling(),
            chat_template_kwargs=think_kwargs.get(think_gear) if think_gear else None,
        )
        try:
            renderer.begin_turn(cmd)
            async for event in events:
                if isinstance(event, ReasoningDelta):
                    output_buffer.write_reasoning(event.text)
                    stats.status = "decode"
                elif isinstance(event, ContentDelta):
                    answer.append(event.text)
                    output_buffer.write_content(event.text)
                    stats.status = "decode"
                elif isinstance(event, TurnDone):
                    stats.apply_usage(event)
                    response_id = event.response_id
                status_line.maybe()
        except ShellClientError as exc:
            failure = str(exc)
        except asyncio.CancelledError:
            # ^C during a turn: closing the stream below disconnects, which the server turns
            # into an abort, so the engine stops decoding instead of finishing a dead turn.
            cancelled = True
        finally:
            poller.cancel()
            with contextlib.suppress(Exception, asyncio.CancelledError):
                await events.aclose()
            output_buffer.flush()
            stats.mark_finished()
            renderer.finish_turn()
            status_line.deactivate()

        if failure is not None:
            write(f"{failure}\n")
            return
        if cancelled:
            write("(cancelled)\n")
        if response_id is not None:
            # The engine's view of this turn, with the definitions br ctl requests uses.
            with contextlib.suppress(ShellClientError):
                record = await client.request_record(response_id)
                if record is not None:
                    stats.decode_tps = record["decode_tps"]  # the summary line's own value
                    renderer.write(format_request(record) + "\n")
        # Keep what was actually shown, partial turn included, so a follow-up ("go on") sees
        # the same conversation the user does. The reasoning channel is never stored: it is
        # rendered separately and must not re-enter the next prompt.
        text = "".join(answer)
        if text or not cancelled:
            history.append((cmd, text))

    async def handle_command(cmd: str) -> None:
        nonlocal history, think_gear, resizable
        if cmd == "":
            return
        if cmd.startswith("/"):
            parts = cmd.split()
            slash = parts[0]
            if slash == "/exit":
                raise EOFError
            if slash in ("/help", "/?"):
                renderer.write(_help_text(think_gears, resizable) + "\n")
                return
            if slash == "/reset":
                history = []
                stats.reset()
                return
            if slash in ("/think", "/thinking"):
                arg = parts[1].lower() if len(parts) > 1 else "status"
                think_gear, message = _apply_think_command(arg, think_gears, think_gear)
                stats.think_gear = think_gear
                renderer.write(message + "\n")
                return
            if slash == "/cache":
                can_resize = await _handle_cache_command(parts[1:], client, stats, renderer)
                if can_resize is not None:
                    resizable = can_resize
                return
            renderer.write(f"Unknown command: {cmd}. Try /help.\n")
            return

        turn_task = asyncio.create_task(run_turn(cmd))
        with _sigint_cancels(turn_task), contextlib.suppress(asyncio.CancelledError):
            # run_turn reports the cancellation and closes its stream itself; suppressing here
            # only covers the case where it re-raises after cleanup.
            await turn_task

    key_bindings = KeyBindings()

    @key_bindings.add("enter")
    def _submit(event):
        event.current_buffer.validate_and_handle()

    @key_bindings.add("escape", "enter")
    def _insert_newline(event):
        event.current_buffer.insert_text("\n")

    @key_bindings.add("c-d")
    def _exit(event):
        event.app.exit(exception=EOFError())

    session = PromptSession(
        "$ ",
        multiline=True,
        key_bindings=key_bindings,
        erase_when_done=True,
        bottom_toolbar=lambda: stats.format(),
        style=Style.from_dict(
            {
                "bottom-toolbar": "reverse",
            }
        ),
    )

    try:
        while True:
            cmd = (await session.prompt_async()).strip()
            await handle_command(cmd)
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        print("Exiting shell...")
    return 0
