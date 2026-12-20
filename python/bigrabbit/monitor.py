"""Read-only terminal view of a running server. Without --base-url, monitor follows
the current daemon-managed model. Press q to leave the server running."""

from __future__ import annotations

import argparse
import re
from collections import deque
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone

from rich.text import Text
from textual.app import App, ComposeResult
from textual.containers import Grid, Vertical, VerticalScroll
from textual.widgets import ContentSwitcher, DataTable, Sparkline, Static

from bigrabbit.cli.cache_report import cache_rate, expert_slots, format_bytes, pool_components
from bigrabbit.cli.ctl import (
    ControlCliError, _request_json, _same_instance, _telemetry, add_base_url, positive_seconds, resolve_base_url,
)

ENGINE, HARDWARE, HELD, WARN = "#5fb3f5", "#7bd88f", "#ff9f43", "#ff6b6b"
STATES = {"idle": "grey50", "loading": "#c792ea", "busy": "#7bd88f", "held by Safety": HELD}
# /health's maintenance states other than serving: none of them accepts generation.
MAINTENANCE = {"rebuilding": ("rebuilding the cache", "#c792ea"),
               "failed": ("cache rebuild failed, restart required", WARN),
               "stopping": ("stopping", "#c792ea")}
HISTORY = 4096  # rows the requests view keeps
STALE_S = 3.0  # engine reports come about once a second while the scheduler works
POOL_COLOURS = ("#5fb3f5", "#c792ea", "#7bd88f", "#ffd866", "#ff9f43", "#78dce8")
OUTCOMES = {"successful": "#7bd88f", "cancelled": "#ffd866", "failed": WARN, "rejected": WARN}
COLUMNS = ("finished", "id", "outcome", "input", "cached", "computed", "engine out", "released",
           "prefill tok/s", "decode tok/s", "first engine", "first frontend", "total")
NO_TELEMETRY = "/v1/telemetry did not answer"


def _num(value, unit: str = "") -> str:
    """Thousands separators; floats of 100 or more as integers; None as —."""
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:,.0f}{unit}" if abs(value) >= 100 else f"{value:,.1f}{unit}"
    return f"{value:,}{unit}"


def _finished(entry: dict) -> datetime:
    """When a request ended, in local time: its receipt ``ts`` (UTC) plus its duration.
    Records are listed as responses end, so this orders them; strptime reads the ``Z``
    that datetime.fromisoformat rejects before Python 3.11."""
    received = datetime.strptime(entry["ts"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    return (received + timedelta(milliseconds=entry["duration_ms"])).astimezone()


def _row(e: dict) -> list:
    """A /v1/requests record as a table row."""
    right = lambda value: Text(value, justify="right")
    engine = e.get("engine") or {}
    rid = e.get("id") or e["path"]
    return [_finished(e).strftime("%H:%M:%S"), rid if len(rid) <= 16 else rid[:15] + "…",
            Text(e["outcome"], style=OUTCOMES[e["outcome"]]),
            *(right(_num(v)) for v in (
                e["prompt_tokens"], e["cached_prompt_tokens"], engine.get("computed_tokens"),
                engine.get("output_tokens"), e["completion_tokens"],
                e.get("prefill_compute_tps"), e.get("decode_tps"))),
            *(right(_num(None if v is None else round(v), " ms")) for v in (
                engine.get("first_token_ms"), e.get("ttft_ms"), e["duration_ms"]))]


def _bytes(value) -> str:
    return "—" if value is None else format_bytes(value)


def _ctx(tokens: int) -> str:
    if tokens % 2**20 == 0:
        return f"{tokens // 2**20}M"
    return f"{tokens // 1024}K" if tokens % 1024 == 0 else f"{tokens:,}"


def _bar(parts: list[tuple[str, float, str]], total: float, width: int = 48) -> Text:
    """One stacked bar of (label, bytes, colour) over ``total``, its legend on the next line
    under it (after the callers' 14-column labels)."""
    bar, legend = Text(), Text()
    for label, amount, colour in parts:
        bar.append("█" * round(width * amount / total), style=colour)
        legend.append(f"  ■ {label} {format_bytes(amount)}", style=colour)
    bar.append("░" * max(0, width - len(bar.plain)), style="grey35")
    return bar + Text("\n" + " " * 12) + legend


class Tile(Vertical):
    """A value, a subtitle and the value's recent history."""

    def __init__(self, title: str, colour: str, short_title: str = "") -> None:
        super().__init__(classes="tile")
        self.border_title, self.colour = title, colour
        self.full_title, self.short_title = title, short_title
        self.history: deque[float] = deque(maxlen=90)

    def on_resize(self) -> None:
        if self.short_title:
            # The border reserves three cells at each end of the title.
            fits = self.outer_size.width >= len(self.full_title) + 6
            self.border_title = self.full_title if fits else self.short_title

    def compose(self) -> ComposeResult:
        yield Static(classes="value")
        yield Static(classes="sub")
        yield Sparkline([], min_color=self.colour, max_color=self.colour)

    def clear(self) -> None:
        self.history.clear()
        self.query_one(Sparkline).data = []
        self.show("—", "", None)

    def show(self, value: str, sub: str, sample: float | None, colour: str | None = None) -> None:
        self.styles.border = ("round", colour or self.colour)
        self.query_one(".value", Static).update(Text(value, style=f"bold {colour or ''}"))
        self.query_one(".sub", Static).update(sub)
        if sample is not None:  # a missing reading adds no point rather than a fake zero
            self.history.append(sample)
            self.query_one(Sparkline).data = list(self.history)


class HardwarePanel(Vertical):
    """One tile row per GPU (filled once the server names its GPUs) and one for the host."""

    def compose(self) -> ComposeResult:
        yield Grid(classes="gpu-tiles")
        with Grid(classes="host-tiles"):
            for title in ("CPU", "System RAM", "Disk"):
                yield Tile(title, HARDWARE)


class Monitor(App):
    CSS = """
    #head { height: auto; padding: 0 1; }
    ContentSwitcher, ContentSwitcher > * { height: 1fr; }
    #overview, #hardware { overflow-y: auto; }
    #recent { min-height: 10; }
    #gpus { min-height: 4; }
    Grid { grid-size: 4; grid-gutter: 0 1; height: auto; grid-rows: 6; }
    .host-tiles { grid-size: 3; }
    HardwarePanel { height: auto; }
    .tile { border: round #808080; border-title-color: $text; padding: 0 1; height: 6; }
    .sub { color: $text-muted; }
    Sparkline { height: 2; background: $boost; }
    #bars, #host { height: auto; padding: 0 1; }
    DataTable { height: 1fr; }
    #foot { dock: bottom; height: 1; padding: 0 1; color: $text-muted; }
    """
    BINDINGS = [("1", "view('overview')", "Overview"), ("2", "view('requests')", "Requests"),
                ("3", "view('hardware')", "Hardware"), ("q", "quit", "Quit")]

    def __init__(self, base_url: str | None, interval: float) -> None:
        super().__init__()
        self.explicit_url = base_url
        self.base_url, self.interval = base_url, interval
        self.cursor, self.instance = 0, None
        # Ring indices of listed records whose engine report can still arrive (engine_pending).
        self.pending: set[int] = set()
        self.recent: deque[tuple[int, list]] = deque(maxlen=30)  # (ring index, row), newest first
        self.drafts: tuple[int, int] | None = None
        self.gpu_ids: tuple[tuple[int, str | None], ...] = ()
        self.fetching = False  # a slow poll must not overlap the next one (same cursor)

    def compose(self) -> ComposeResult:
        yield Static(id="head")
        with ContentSwitcher(initial="overview"):
            with VerticalScroll(id="overview"):
                with Grid(id="engine-tiles"):
                    yield Tile("Wave prefill tok/s", ENGINE, "Prefill")
                    yield Tile("Effective decode tok/s", ENGINE, "Decode")
                    yield Tile("Engine / released tok/s", ENGINE, "Out / sent")
                    yield Tile("Drafts accepted since refresh", ENGINE, "Drafts")
                yield HardwarePanel()
                yield Static(id="bars")
                yield DataTable(id="recent", cursor_type="none")
            with Vertical(id="requests"):
                yield DataTable(id="all", cursor_type="row")
            with Vertical(id="hardware"):
                yield HardwarePanel()
                yield Static(id="host")
                yield DataTable(id="gpus", cursor_type="none")
        yield Static("1 overview   2 requests   3 hardware   q quit        read only: q leaves "
                     "the server running", id="foot")

    def on_mount(self) -> None:
        self.query_one("#recent", DataTable).add_columns(*COLUMNS)
        self.columns = self.query_one("#all", DataTable).add_columns(*COLUMNS)
        self.gpu_columns = self.query_one("#gpus", DataTable).add_columns(
            "GPU", "PCI", "name", "load", "temp", "power", "PCIe", "to GPU", "from GPU",
            "device memory", "this server", "torch allocated", "torch reserved", "torch as of")
        self.poll()
        self.set_interval(self.interval, self.poll)

    def action_view(self, view: str) -> None:
        self.query_one(ContentSwitcher).current = view
        target = {"overview": "#overview", "requests": "#all", "hardware": "#gpus"}[view]
        self.query_one(target).focus()

    def poll(self) -> None:
        if not self.fetching:
            self.fetching = True
            self.run_worker(self._fetch, thread=True)

    def _fetch(self) -> None:
        try:
            self.base_url = resolve_base_url(self.explicit_url)
            get = lambda path, **query: _request_json("GET", self.base_url, path, query=query)
            health, stats = get("/health"), get("/v1/stats")
            cache, telemetry = get("/v1/cache/status"), _telemetry(self.base_url)
            # From the oldest pending record: a cancellation gains its engine report late.
            same = self.instance == (self.base_url, stats["instance_id"])
            since = min(self.pending, default=self.cursor) if same else 0
            requests = get("/v1/requests", since=since, limit=512)
            if not _same_instance(stats, health, cache, telemetry, requests):
                raise ControlCliError("Model changed during refresh.")
        except (ControlCliError, OSError) as exc:  # a restarting server: try again next poll
            self.call_from_thread(self._disconnected, exc)
            return
        self.call_from_thread(self.render_docs, health, stats, cache, requests, telemetry)

    def _disconnected(self, error: Exception) -> None:
        self.fetching = False
        self.base_url = self.explicit_url
        self.query_one("#head", Static).update(Text.assemble(
            (" DISCONNECTED · STALE DATA ", f"bold black on {WARN}"),
            f"  Retrying {self.base_url or 'the current model'}\n"
            f"Check with br daemon status or start a model with br start.\n{error}"))

    def render_docs(self, health: dict, stats: dict, cache: dict, requests: dict,
                    telemetry: dict | None) -> None:
        self.fetching = False
        instance = self.base_url, stats["instance_id"]
        if instance != self.instance:
            self.instance, self.drafts, self.cursor = instance, None, 0
            self.pending.clear()
            self.recent.clear()
            self.query_one("#all", DataTable).clear()
            self.query_one("#recent", DataTable).clear()
            for tile in self.query(Tile):
                tile.clear()
        if self._records(requests):
            recent = self.query_one("#recent", DataTable)
            recent.clear()  # the latest few, newest first; nobody scrolls this one
            for _, row in self.recent:
                recent.add_row(*row)
        self._engine(health, stats)
        self._hardware(stats, telemetry)
        self._bars(stats, cache, telemetry)

    def _records(self, page: dict) -> bool:
        """Append new records to the requests view (its scroll and cursor stay) and fill in the
        rows of pending records once they settle. Returns whether the recent rows changed."""
        table = self.query_one("#all", DataTable)
        first = page["next_cursor"] - len(page["entries"])  # entries are contiguous to the end
        self.pending = {i for i in self.pending if i >= first}  # the rest left the server's history
        changed = False
        for index, entry in enumerate(page["entries"], first):
            if index >= self.cursor:
                row = _row(entry)
                table.add_row(*row, key=str(index))
                self.recent.appendleft((index, row))
            elif index in self.pending and not entry["engine_pending"]:
                row = _row(entry)
                for column, value in zip(self.columns, row):
                    table.update_cell(str(index), column, value)
                self.recent = deque(((i, row if i == index else r) for i, r in self.recent),
                                    maxlen=self.recent.maxlen)
            else:
                continue
            changed = True
            if entry["engine_pending"]:
                self.pending.add(index)
            else:
                self.pending.discard(index)
        evicted = max(0, table.row_count - HISTORY)
        if evicted:
            for row in table.ordered_rows[:evicted]:
                table.remove_row(row.key)
            # The rows below moved up: keep the cursor on its record and the view on its rows.
            table.move_cursor(row=max(0, table.cursor_row - evicted), scroll=False)
            table.scroll_to(y=max(0, table.scroll_y - evicted), animate=False, immediate=True)
        self.cursor = page["next_cursor"]
        return changed

    def _engine(self, health: dict, stats: dict) -> None:
        tp, req, model, engine = stats["throughput"], stats["requests"], stats["model"], stats["engine"]
        held = (engine or {}).get("held_tokens", 0) if stats.get("safety") == "active" else 0
        counts = tp["engine_counts"]
        maintenance = health.get("maintenance", "serving")
        if health["status"] == "error":
            badge = (f"error: {health['message']}", WARN)
        elif health["status"] == "loading":
            badge = (f"loading ({health['phase']})", STATES["loading"])
        elif maintenance != "serving":
            badge = MAINTENANCE[maintenance]
        else:
            state = "held by Safety" if held else "busy" if req["active"] else "idle"
            badge = (state, STATES[state])
        # No live phase exists: name the phases the window saw.
        seen = [name for name, key in (("Wave", "wave_seconds"), ("decode", "decode_seconds"))
                if counts[key]]
        age = engine and engine["sample_age_s"]
        report = ("no engine report yet" if engine is None else
                  Text(f"engine report {age:.0f} s old", style=WARN if req["active"] and age > STALE_S
                       else ""))
        targets = "  ".join(f"{name} target {r['target']}" for name, r in
                            ((stats.get("scheduling") or {}).get("concurrency") or {}).items()
                            if isinstance(r, dict) and "target" in r)
        # Health, the report's age and Safety first: a narrow terminal wraps the rest.
        self.query_one("#head", Static).update(Text.assemble(
            (f" {badge[0]} ", f"bold black on {badge[1]}"), "  ", report,
            f"  Safety {stats.get('safety') or '—'}   ",
            ("BigRabbit  ", "bold"), (re.sub(r"(-\d{5}-of-\d{5})?\.gguf$", "", model["id"]), "bold"),
            f"  ctx {_ctx(model['ctx'])}  {self.base_url}\n"
            f"active {req['active']}  running {req['running']}  queued {req['queued']}  "
            f"phases in the last {tp['window_s']:g} s: {', '.join(seen) or 'none'}  {targets}"))
        wave, decode, output, drafts = self.query_one("#engine-tiles", Grid).query(Tile)
        wave.show(_num(tp["wave_prefill_tps"]),
                  f"{_num(counts['wave_prefill_rows'])} rows / {counts['wave_seconds']:.2f} s, "
                  f"last {tp['window_s']:g} s", tp["wave_prefill_tps"] or 0.0)
        decode.show(_num(tp["effective_decode_tps"]),
                    f"{_num(counts['decode_tokens'] + counts['rider_tokens'])} tok "
                    f"({counts['rider_tokens']} riding) / {counts['decode_seconds']:.2f} s",
                    tp["effective_decode_tps"] or 0.0)
        output.show(f"{_num(tp['engine_output_tps'])} / {_num(tp['decode_tps'])}",
                    f"chart: engine · {held:,} held by Safety now" if held else "chart: engine",
                    tp["engine_output_tps"], HELD if held else None)
        spec = stats["speculative"]
        now = (spec["accepted_draft_tokens"], spec["draft_tokens"])
        step = (now[0] - self.drafts[0], now[1] - self.drafts[1]) if self.drafts else (0, 0)
        self.drafts = now
        rate = 100 * step[0] / step[1] if step[1] else None
        drafts.show(_num(rate, " %") if spec["enabled"] else "off",
                    f"in total {now[0]:,} / {now[1]:,} ({_num(100 * now[0] / now[1] if now[1] else None, ' %')})"
                    if spec["enabled"]
                    else "no speculative decoding", rate)

    def _hardware(self, stats: dict, telemetry: dict | None) -> None:
        gpus, ranks = stats.get("gpus") or [], stats.get("ranks") or []
        readings = {g["uuid"]: g for g in (telemetry or {}).get("gpus", [])}
        host = (telemetry or {}).get("host")
        table = self.query_one("#gpus", DataTable)
        gpu_ids = tuple((g["index"], g["uuid"]) for g in gpus)
        if self.gpu_ids != gpu_ids:
            self.gpu_ids = gpu_ids
            table.clear()
            for grid in self.query(".gpu-tiles"):
                grid.remove_children()
                grid.mount_all(Tile(f"GPU {g['index']} {name}", HARDWARE) for g in gpus
                               for name in ("load", "VRAM", "temperature · power", "PCIe"))
        else:  # newly mounted tiles fill on the next poll
            for panel in self.query(HardwarePanel):
                self._panel(panel, gpus, readings, telemetry is None, host)
        self.query_one("#host", Static).update(
            "GPU numbers are the server's CUDA indices; the PCI bus identifies the card on the "
            "host. \"this server\" is the device memory NVML charges the server's processes: — "
            "when NVML lists no such PID (a server inside a container).")
        for gpu, rank in zip(gpus, ranks):
            hw = readings.get(gpu["uuid"]) or {}
            row = (
                gpu["index"], hw.get("pci_bus_id") or "—", gpu["name"],
                _num(hw.get("utilization_pct"), " %"),
                _num(hw.get("temperature_c"), " °C"),
                f"{_num(hw.get('power_w'), ' W')} / {_num(hw.get('power_limit_w'), ' W')}",
                f"Gen{_num(hw.get('pcie_generation'))} x{_num(hw.get('pcie_width'))}",
                f"{_bytes(hw.get('pcie_rx_bytes_per_s'))}/s",
                f"{_bytes(hw.get('pcie_tx_bytes_per_s'))}/s",
                f"{_bytes(hw.get('memory_used_bytes'))} / {_bytes(hw.get('memory_total_bytes'))}",
                _bytes(hw.get("server_process_bytes")), _bytes(rank["allocated_bytes"]),
                # Ranks report at idle and wave open, not on every poll.
                _bytes(rank["reserved_bytes"]),
                f"{stats['sample_time_s'] - rank['sample_time_s']:.0f} s ago")
            key = str(gpu["index"])
            if key not in table.rows:
                table.add_row(*row, key=key)
            else:
                for column, value in zip(self.gpu_columns, row):
                    if table.get_cell(key, column) != value:
                        table.update_cell(key, column, value, update_width=True)

    def _panel(self, panel: HardwarePanel, gpus: list, readings: dict,
               missing: bool, host: dict | None) -> None:
        grid = panel.query_one(".gpu-tiles", Grid)
        tiles = list(grid.query(Tile))
        for i, gpu in enumerate(gpus):
            hw = readings.get(gpu["uuid"]) or {}
            load, vram, heat, pcie = tiles[4 * i:4 * i + 4]
            if not hw.get("available"):
                for tile in (load, vram, heat, pcie):
                    tile.show("unavailable", NO_TELEMETRY if missing else "NVML unavailable", None)
                continue
            used, total = hw["memory_used_bytes"], hw["memory_total_bytes"]
            temp, power = hw["temperature_c"], hw["power_w"]
            load.border_title = f"GPU {gpu['index']} · PCI {hw.get('pci_bus_id') or '—'} load"
            load.show(_num(hw["utilization_pct"], " %"), gpu["name"], hw["utilization_pct"])
            vram.show(f"{_bytes(used)} / {_bytes(total)}",
                      f"this server {_bytes(hw.get('server_process_bytes'))}", used,
                      WARN if used is not None and used > 0.95 * total else None)
            heat.show(f"{_num(temp, ' °C')} · {_num(power, ' W')}",
                      f"of {_num(hw['power_limit_w'], ' W')} limit", power,
                      WARN if temp is not None and temp >= 83 else None)
            pcie.show(f"Gen{_num(hw['pcie_generation'])} x{_num(hw['pcie_width'])}",
                      f"to GPU {_bytes(hw['pcie_rx_bytes_per_s'])}/s · from "
                      f"{_bytes(hw['pcie_tx_bytes_per_s'])}/s", hw["pcie_rx_bytes_per_s"])
        cpu, ram, disk = panel.query_one(".host-tiles", Grid).query(Tile)
        if host is None:
            for tile in (cpu, ram, disk):
                tile.show("unavailable", NO_TELEMETRY, None)
            return
        cpu.show(_num(host["cpu_utilization_pct"], " %"),
                 f"{host['physical_cores']} cores · {host['logical_cpus']} threads",
                 host["cpu_utilization_pct"])
        ram.show(f"{_bytes(host['ram_used_bytes'])} / {_bytes(host['ram_total_bytes'])}",
                 "in use on the host", host["ram_used_bytes"],
                 WARN if host["ram_used_bytes"] > 0.95 * host["ram_total_bytes"] else None)
        disk.show(f"read {_bytes(host['disk_read_bytes_per_s'])}/s",
                  f"write {_bytes(host['disk_write_bytes_per_s'])}/s",
                  host["disk_read_bytes_per_s"])

    def _bars(self, stats: dict, cache: dict, telemetry: dict | None) -> None:
        req = stats["requests"]
        slots, _ = expert_slots(cache)
        residency = cache_rate(slots, cache.get("geometry") or {})
        prompt = req["prompt_tokens_total"]
        lines = [Text.assemble(
            ("prefix cache  ", "bold"),
            f"{100 * req['cached_prompt_tokens_total'] / prompt:.1f}% of {prompt:,} input "
            "tokens reused" if prompt else "no input yet",
            ("      expert residency  ", "bold"),
            f"{100 * residency:.1f}% ({slots:,} expert slots on the GPU)" if residency else "—")]
        pool = stats.get("shared_pool")
        if pool is not None:
            large, other = pool_components(pool)
            parts = [(name, n, POOL_COLOURS[i % len(POOL_COLOURS)])
                     for i, (name, n) in enumerate(large)]
            parts += [("other", other, "grey62"),
                      ("idle", pool["idle_bytes"], "grey42")]
            lines.append(Text("shared pool   ", style="bold") + _bar(parts, pool["budget_bytes"])
                         + Text(f"  free {format_bytes(pool['free_bytes'])}"))
            if pool["host_budget_bytes"]:
                lines.append(Text("host tier     ", style="bold") + _bar(
                    [("used", pool["host_used_bytes"], "#78dce8")], pool["host_budget_bytes"]))
        host = (telemetry or {}).get("host")
        if host is not None:
            lines.append(Text("system RAM    ", style="bold") + _bar(
                [("used", host["ram_used_bytes"], HARDWARE)], host["ram_total_bytes"]))
        self.query_one("#bars", Static).update(Text("\n").join(lines))



def main(argv: Sequence[str] | None = None, *, prog: str = "br monitor") -> int:
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    add_base_url(parser)
    parser.add_argument("--interval", type=positive_seconds, default=1.0,
                        help="Seconds between polls (default: 1)")
    args = parser.parse_args(argv)
    Monitor(args.base_url, args.interval).run()
    return 0
