"""Modal dialogs for the TUI: forms, confirmations, info panels, palette.

Every dialog dismisses with a plain value: a dict of field values for a form,
a bool for a confirmation, an action name for the palette, and None when the
reader backs out. The app methods that push a screen decide what the value
means.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal

from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, ListItem, ListView, Static

__all__ = [
    "CommandPaletteScreen",
    "ConfirmScreen",
    "Field",
    "FormScreen",
    "InfoScreen",
]


@dataclass(slots=True)
class Field:
    """One row of a form."""

    key: str
    label: str
    kind: str = "text"
    value: Any = ""
    options: tuple[tuple[str, Any], ...] = field(default_factory=tuple)
    placeholder: str = ""


def _widget(field: Field) -> Any:
    key = f"field-{field.key}"
    if field.kind == "checkbox":
        from textual.widgets import Checkbox

        return Checkbox(field.label, value=bool(field.value), id=key)
    if field.kind == "select":
        from textual.widgets import Select

        return Select(
            [(label, value) for label, value in field.options],
            value=field.value,
            allow_blank=True,
            id=key,
        )
    if field.kind == "formats":
        return Static(field.label, classes="formats-title")
    input_type: Literal["integer", "number", "text"] = (
        "number" if field.kind in {"number", "int"} else "text"
    )
    return Input(
        value="" if field.value is None else str(field.value),
        placeholder=field.placeholder,
        type=input_type,
        id=key,
    )


class FormScreen(ModalScreen):
    """A titled form with labelled fields plus Cancel and a submit button."""

    BINDINGS: ClassVar[list[Any]] = [("escape", "cancel", "Cancel")]

    def __init__(
        self,
        title: str,
        fields: list[Field],
        *,
        submit_label: str = "OK",
        intro: str = "",
    ) -> None:
        super().__init__()
        self._title = title
        self._fields = fields
        self._submit_label = submit_label
        self._intro = intro

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Static(self._title, id="dialog-title")
            if self._intro:
                yield Static(self._intro, classes="form-intro")
            with VerticalScroll(id="dialog-body"):
                for spec in self._fields:
                    if spec.kind == "formats":
                        yield Static(spec.label, classes="formats-title")
                        selected = set(spec.value or ())
                        from textual.widgets import Checkbox

                        with Vertical(id=f"field-{spec.key}"):
                            for label, value in spec.options:
                                yield Checkbox(
                                    label,
                                    value=value in selected,
                                    id=f"field-{spec.key}-{value}",
                                )
                        continue
                    widget = _widget(spec)
                    if spec.kind == "checkbox":
                        yield widget
                        continue
                    with Horizontal(classes="form-row"):
                        yield Label(f"{spec.label}:")
                        yield widget
            with Horizontal(id="dialog-buttons"):
                yield Button("Cancel", id="cancel")
                yield Button(self._submit_label, variant="primary", id="submit")

    @on(Button.Pressed, "#submit")
    @on(Input.Submitted)
    def action_submit(self) -> None:
        values = self._collect()
        if values is not None:
            self.dismiss(values)

    @on(Button.Pressed, "#cancel")
    def action_cancel(self) -> None:
        self.dismiss(None)

    def _collect(self) -> dict[str, Any] | None:
        values: dict[str, Any] = {}
        for spec in self._fields:
            if spec.kind == "checkbox":
                from textual.widgets import Checkbox

                flag = self.query_one(f"#field-{spec.key}", Checkbox)
                values[spec.key] = bool(flag.value)
                continue
            if spec.kind == "formats":
                from textual.widgets import Checkbox

                chosen: list[str] = []
                for _label, value in spec.options:
                    box = self.query_one(f"#field-{spec.key}-{value}", Checkbox)
                    if box.value:
                        chosen.append(str(value))
                values[spec.key] = chosen
                continue
            if spec.kind == "select":
                from textual.widgets import Select

                choice = self.query_one(f"#field-{spec.key}", Select)
                values[spec.key] = choice.value
                continue
            entry = self.query_one(f"#field-{spec.key}", Input)
            text = entry.value.strip()
            if spec.kind == "number":
                if not text:
                    values[spec.key] = None
                    continue
                try:
                    values[spec.key] = float(text)
                except ValueError:
                    self.notify(f"{spec.label} needs a number", severity="error")
                    return None
                continue
            if spec.kind == "int":
                if not text:
                    values[spec.key] = None
                    continue
                try:
                    values[spec.key] = int(text)
                except ValueError:
                    self.notify(f"{spec.label} needs a whole number", severity="error")
                    return None
                continue
            values[spec.key] = text
        return values


class ConfirmScreen(ModalScreen):
    """A yes or no question about a destructive action."""

    BINDINGS: ClassVar[list[Any]] = [("escape", "cancel", "Cancel")]

    def __init__(self, question: str, *, danger: bool = False) -> None:
        super().__init__()
        self._question = question
        self._danger = danger

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Static("Confirm", id="dialog-title")
            yield Static(self._question, classes="form-intro")
            with Horizontal(id="dialog-buttons"):
                yield Button("Cancel", id="cancel")
                yield Button(
                    "Confirm",
                    variant="error" if self._danger else "primary",
                    id="submit",
                )

    @on(Button.Pressed, "#submit")
    def action_submit(self) -> None:
        self.dismiss(True)

    @on(Button.Pressed, "#cancel")
    def action_cancel(self) -> None:
        self.dismiss(False)


class InfoScreen(ModalScreen):
    """A read-only panel of text: doctor output, catalog, config, probe results."""

    BINDINGS: ClassVar[list[Any]] = [
        ("escape", "close", "Close"),
        ("q", "close", "Close"),
    ]

    def __init__(self, title: str, body: str) -> None:
        super().__init__()
        self._title = title
        self._body = body

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Static(self._title, id="dialog-title")
            with VerticalScroll(id="dialog-body"):
                yield Static(self._body, id="info-body", markup=False)
            with Horizontal(id="dialog-buttons"):
                yield Button("Close", variant="primary", id="submit")

    @on(Button.Pressed, "#submit")
    def action_close(self) -> None:
        self.dismiss(None)


class CommandPaletteScreen(ModalScreen):
    """Filterable list of every command this surface offers."""

    BINDINGS: ClassVar[list[Any]] = [("escape", "dismiss_none", "Close")]

    def __init__(self, commands: list[tuple[str, str, str]]) -> None:
        super().__init__()
        self._commands = commands
        self._visible = commands

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Static("Commands", id="dialog-title")
            yield Input(placeholder="type to filter", id="palette-input")
            yield ListView(id="palette-list")

    def on_mount(self) -> None:
        self.query_one("#palette-input", Input).focus()
        self._populate()

    def _populate(self) -> None:
        listing = self.query_one("#palette-list", ListView)
        listing.clear()
        for label, description, _action in self._visible:
            listing.append(ListItem(Static(f"{label}  [dim]{description}[/]")))

    @on(Input.Changed, "#palette-input")
    def filter_commands(self, event: Input.Changed) -> None:
        needle = event.value.strip().lower()
        if not needle:
            self._visible = self._commands
        else:
            self._visible = [
                command
                for command in self._commands
                if needle in f"{command[0]} {command[1]}".lower()
            ]
        self._populate()

    @on(ListView.Selected, "#palette-list")
    def chosen(self, event: ListView.Selected) -> None:
        self._run(event.list_view.index)

    @on(Input.Submitted, "#palette-input")
    def run_first_match(self) -> None:
        """Enter runs the highlighted command, or the only match."""
        listing = self.query_one("#palette-list", ListView)
        index = listing.index if listing.index is not None else 0
        self._run(index)

    def _run(self, index: int | None) -> None:
        if index is None or not (0 <= index < len(self._visible)):
            return
        _label, _description, action = self._visible[index]
        self.dismiss(action)

    def action_dismiss_none(self) -> None:
        self.dismiss(None)
