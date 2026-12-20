"""Interactive launcher. The terminal owns the palette, including live theme changes."""

import asyncio
from dataclasses import replace
from pathlib import Path

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import Button, Checkbox, Input, Label, OptionList, Select, Static

from bigrabbit.quant import KV_OPTIONS

from .catalog import GIB, Choice, Version, discover, locate
from .models import Settings, available, system_info


class Menu(OptionList):
    # Queue Safety changes alongside Enter, in the same order as the keystrokes.
    BINDINGS = [Binding("s,S", "safety")]

    class Safety(OptionList.OptionMessage):
        pass

    def action_safety(self):
        if self.highlighted is not None:
            self.post_message(self.Safety(self, self.get_option_at_index(self.highlighted), self.highlighted))


class Advanced(VerticalScroll):
    def __init__(self, settings, **kwargs):
        super().__init__(**kwargs)
        self.settings = settings

    def compose(self) -> ComposeResult:
        s = self.settings
        for name, field, hint in (
            ("Model cache", "model_dir", str(s.cache)),
            ("GPU", "gpu", "Leave blank for auto or enter indices such as 0,1"),
            ("Context", "context", "Leave blank for auto or enter a token count"),
            ("API port", "port", "1919"),
            ("Safety", "safety_config", "Automatic, a matching plan file, or off"),
        ):
            with Horizontal():
                yield Label(name)
                kind = "integer" if field in ("port", "context") else "text"
                yield Input(str(getattr(s, field) or ""), placeholder=hint, id=field,
                            type=kind, compact=True)
        with Horizontal():
            yield Label("KV cache")
            yield Select([(x, x) for x in KV_OPTIONS], value=s.kv_dtype,
                         allow_blank=False, compact=True)
        yield Checkbox("Open DSH Web when ready", value=not s.no_dsh, compact=True)

    def read(self, settings: Settings) -> Settings:
        values = {field.id: field.value.strip() for field in self.query(Input)}
        updated = replace(settings, model_dir=values["model_dir"], gpu=values["gpu"],
                          context=int(values["context"]) if values["context"] else None,
                          port=int(values["port"] or 1919), kv_dtype=str(self.query_one(Select).value),
                          safety_config=values["safety_config"] or None, no_dsh=not self.query_one(Checkbox).value)
        updated.validate()
        return updated


class Picker(App[Settings]):
    CSS = """
    Screen { align: center middle; background: ansi_default; color: ansi_default; }
    #panel { width: 94; max-width: 100%; height: auto; max-height: 100%; padding: 1 2; }
    #brand { color: ansi_default; text-style: bold; }
    #title { margin-top: 1; text-style: bold; }
    #columns { padding-left: 2; text-style: bold; }
    #models, #models:focus {
        border: round #34857f; background: ansi_default; background-tint: transparent;
        color: ansi_default; padding: 0 1;
    }
    #models > .option-list--option { padding: 0; }
    #models:focus > .option-list--option-highlighted, #models > .option-list--option-highlighted {
        background: #11615b; color: #ffffff; text-style: bold;
    }
    #models > .option-list--option-hover { background: ansi_default; text-style: underline; }
    #advanced, #custom { display: none; height: auto; }
    Horizontal { height: 2; }
    Horizontal Label { width: 17; }
    Input, Select { width: 1fr; }
    #actions { height: auto; align-vertical: middle; }
    #keys { width: 1fr; height: auto; }
    #toggle { min-width: 14; height: 1; border: none; }
    #error { height: auto; color: ansi_default; text-style: bold; }
    """
    BINDINGS = [
        Binding("escape", "back", priority=True),
        Binding("tab", "advance", priority=True),
        Binding("ctrl+c", "quit", priority=True),
    ]

    def __init__(self, settings: Settings, *, preview: bool):
        super().__init__()
        self.preview = preview
        # ANSI defaults track changes to the terminal palette without reading replies from stdin.
        self.theme = "ansi-dark"
        self.custom: Choice | None = None
        self.settings = settings
        self.family: str | None = None
        self.groups: dict[str, list[Choice]] = {}
        self.selected: dict[str | None, int] = {}
        self.plans: dict[Version, str | None] = {}
        self.disabled: dict[Version, bool] = {}
        self.unmatched: set[Version] = set()

    def compose(self) -> ComposeResult:
        s = self.settings
        with VerticalScroll(id="panel"):
            yield Label("BigRabbit    /    br start", id="brand")
            yield Static(system_info(), id="hardware", markup=False)
            yield Static(id="disk", markup=False)
            yield Label(id="title")
            yield Static(id="columns", markup=False)
            yield Menu(id="models")
            with Horizontal(id="custom"):
                yield Label("Model path or ID")
                yield Input(placeholder="Directory, first GGUF shard or owner/repository", id="model", compact=True)
            yield Advanced(s, id="advanced")
            yield Static("", id="error", markup=False)
            with Horizontal(id="actions"):
                yield Static(id="keys")
                yield Button("Tab Advanced", id="toggle")

    def on_mount(self):
        self.options = self.query_one("#models", Menu)
        self.groups = discover(self.settings.cache, list(map(Path, self.settings.local_models)))
        self.render_menu()
        self.options.focus()

    @property
    def choices(self) -> list[Choice]:
        return [self.custom] if self.custom else self.groups.get(self.family, [])

    def current(self) -> Choice | None:
        return self.choices[self.options.highlighted or 0] if self.choices else None

    def plan(self, v: Version) -> str | None:
        base = self.settings.safety_config
        if self.disabled.get(v, base == "off"):
            return "off"
        return self.plans.get(v, None if base == "off" else base)

    def needs_plan(self, v: Version) -> bool:
        return self.plan(v) is None and (v in self.unmatched or not v.guarded)

    def columns(self, name: str, files: str, status: str) -> str:
        width = self.size.width
        if width < 54:
            return f"{name}  {files}  {status}"
        if width < 74:
            return f"{name:<18} {files:<13} {status}"
        return f"{name:<24} {files:<22} {status}"

    def version_row(self, item: Choice) -> Text:
        v = item.version
        narrow = self.size.width < 74
        name = f"{v.name} ×{v.shards}" if narrow and v.shards else v.label
        size = f"{v.gib:g}G" if narrow else f"{v.gib:g} GiB"
        if item.cached:
            files = f"Local {size}" if v.gib else "Local"
        elif item.missing_files:
            files = "Partial"
        elif item.parts:
            files = f"Partial {len(item.parts)}/{v.shards}"
            if not narrow and item.remaining > 0:
                files += f" ~{item.remaining:.1f}G"
        elif not v.gib:
            files = "Hub ID"
        else:
            files = f"Get {size}" if narrow else f"Download {size}"
        plan = self.plan(v)
        if plan == "off":
            status = "Off"
        elif plan:
            status = "Custom"
        else:
            status = "No matching plan" if self.needs_plan(v) else "On"
        return Text(self.columns(name, files, status))

    def on_resize(self):
        if self.groups and self.options.display:
            self.render_menu()

    def render_menu(self):
        width, height = self.size
        compact = width < 74 or height < 22
        self.query_one("#panel").styles.padding = (0, 1) if compact else (1, 2)
        self.query_one("#hardware").display = not compact and self.family is None
        disk = self.query_one("#disk", Static)
        disk.display = not compact
        disk.update(f"{available(self.settings.cache) / GIB:.1f} GiB free on disk")
        self.query_one("#error", Static).update("")
        if self.family is None:
            title = "Choose a model"
            columns = self.columns("Model", "Downloaded", "Versions")
            rows = [Text(self.columns(name, str(sum(c.cached for c in choices)), f"{len(choices)}  ›"))
                    for name, choices in self.groups.items()]
            rows.append(Text("Local files or Hub ID  ›"))
        else:
            title = f"{self.family}  /  Choose a version"
            columns = self.columns("Version", "Model files", "Safety")
            rows = [self.version_row(c) for c in self.choices]
        self.query_one("#title", Label).update(title)
        self.query_one("#columns", Static).update(columns if width >= 54 else "")
        self.options.styles.max_height = max(4, height - (9 if compact else 14))
        self.options.clear_options().add_options(rows)
        self.options.highlighted = self.selected.get(self.family, 0)
        self.show_keys()

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted):
        self.selected[self.family] = self.options.highlighted or 0
        self.query_one("#error", Static).update("")
        self.show_keys()

    def show_keys(self):
        if not self.options.display:
            return
        item = self.current()
        if item is None:
            keys = "↑↓ Choose   Enter Select   Esc Cancel"
        elif not self.preview and self.needs_plan(item.version):
            keys = "S Disable Safety   Esc Back"
        else:
            start = "Show plan" if self.preview else "Start" if item.cached else "Download & start"
            keys = f"↑↓ Choose   S Safety on/off   Enter {start}   Esc Back"
        if len(keys) + 18 > self.size.width:
            keys = keys.replace("↑↓ Choose   ", "").replace("   ", "  ")
        if self.size.width < 66:
            keys = keys.replace("Download & start", "Get & start").replace("Safety on/off", "Safety")
        self.query_one("#keys", Static).update(keys)

    def on_menu_safety(self, event: Menu.Safety):
        if self.choices:
            item = self.choices[event.option_index]
            v = item.version
            self.disabled[v] = self.plan(v) != "off"
            self.options.replace_option_prompt_at_index(event.option_index, self.version_row(item))
            self.query_one("#error", Static).update("")
            self.show_keys()

    async def on_option_list_option_selected(self, event: OptionList.OptionSelected):
        index = event.option_index
        self.selected[self.family] = index
        if self.family is None:
            if index == len(self.groups):
                self.query_one("#custom").display = True
                self.query_one("#model").focus()
            else:
                self.family = list(self.groups)[index]
                self.render_menu()
            return
        item = self.choices[index]
        v = item.version
        plan = self.plan(v)
        error = self.query_one("#error", Static)
        missing = "No matching plan. Press S to disable, Tab to set plan."
        if not self.preview and self.needs_plan(v):
            error.update(missing)
            return
        settings = replace(self.settings, model=v.repo, gguf_file=v.first, safety_config=plan)
        if settings.version:
            settings.checkpoint = item
        try:
            settings.validate()
            if not self.preview and plan is None and settings.local:
                error.update("Checking the local checkpoint against the Safety plan…")
                if not await asyncio.to_thread(settings.has_plan):
                    self.unmatched.add(v)
                    self.options.replace_option_prompt_at_index(index, self.version_row(item))
                    self.show_keys()
                    raise ValueError(missing)
        except (ValueError, OSError) as exc:
            error.update(str(exc))
            return
        self.exit(settings)

    async def on_input_submitted(self, event: Input.Submitted):
        if event.input.id != "model":
            self.toggle()
            return
        candidate = replace(self.settings, model=event.value.strip())
        try:
            candidate.validate()
            v = candidate.version or Version("Custom", candidate.model, 0)
            if Path(candidate.model).is_absolute():
                choice = Choice(v, Path(candidate.model))
                if not candidate.safety_config:
                    self.query_one("#error", Static).update("Checking local Safety coverage…")
                    await asyncio.to_thread(candidate.has_plan)
            else:
                choice = locate(v, candidate.cache, list(map(Path, candidate.local_models)))
        except (ValueError, OSError) as exc:
            self.query_one("#error", Static).update(str(exc))
            return
        self.query_one("#custom").display = False
        self.family = "Custom model"
        self.custom = choice
        self.render_menu()
        self.options.focus()

    def action_advance(self):
        if self.query_one("#advanced").display:
            self.screen.focus_next()
        else:
            self.toggle()

    def action_back(self):
        if self.query_one("#advanced").display:
            self.toggle()
        elif self.query_one("#custom").display:
            self.query_one("#custom").display = False
            self.options.focus()
        elif self.family is not None:
            self.custom = None
            self.family = None
            self.render_menu()
        else:
            self.exit()

    def on_button_pressed(self):
        self.toggle()

    def toggle(self):
        advanced = self.query_one("#advanced", Advanced)
        opening = not advanced.display
        error = self.query_one("#error", Static)
        error.update("")
        item = self.current()
        if opening:
            plan = self.plan(item.version) if item else self.settings.safety_config
            self.query_one("#safety_config", Input).value = plan or ""
        else:
            try:
                updated = advanced.read(self.settings)
            except (ValueError, OSError) as exc:
                error.update(str(exc))
                return
            if item:
                self.disabled[item.version] = updated.safety_config == "off"
                if updated.safety_config != "off":
                    self.plans[item.version] = updated.safety_config
                updated.safety_config = self.settings.safety_config
            if updated.cache != self.settings.cache:
                self.unmatched.clear()
                self.groups = discover(updated.cache, list(map(Path, updated.local_models)))
                if item:
                    self.selected[self.family] = next(i for i, c in enumerate(self.choices) if c.version == item.version)
            self.settings = updated
        self.query_one("#custom").display = False
        self.options.display = not opening
        self.query_one("#columns").display = not opening
        advanced.display = opening
        self.query_one("#toggle", Button).label = "Done" if opening else "Tab Advanced"
        if opening:
            self.query_one("#hardware").display = False
            self.query_one("#disk").display = False
            self.query_one("#title", Label).update("Advanced settings")
            self.query_one("#keys", Static).update("Tab Next    Esc Done")
        else:
            self.render_menu()
        self.query_one("#model_dir" if opening else "#models").focus()
