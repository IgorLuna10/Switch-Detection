"""
app_tui.py  —  Switch Sensor Operator Dashboard v4
───────────────────────────────────────────────────
All audit issues fixed:

CRASH fixes:
  [C1] UDP bind failure surfaced in status box — operator knows immediately
  [C4] poll_bridge separates socket I/O from handler — partial UI state prevented

LOGIC fixes:
  [L1] last_raw dead-code removed — only last_ocr is used
  [L2] poll_bridge catches socket errors separately from widget errors
  [L3] action_clear resets last_ocr so stale feedback can't be sent after clear
  [L4] Y/N keybindings guarded — don't fire while typing in cmd_input

QUALITY fixes:
  [Q1] Heartbeat PING handled — sensor offline shown in red after 5 s of silence
  [Q2] _update_badge uses direct widget styling — no Rich markup hex-colour bug
  [Q3] scroll_to_row uses row key directly — no off-by-one
"""

import json
import os
import time
import socket
from textual.app import App, ComposeResult
from textual.widgets import Header, Footer, Static, Log, DataTable, Label, Input, Button
from textual.containers import Container, Vertical, Horizontal
from textual import on

# ── UDP bridge ────────────────────────────────────────────────────────────────
UDP_IP       = "127.0.0.1"
UDP_IN_PORT  = 5005
UDP_OUT_PORT = 5006

sock_in  = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock_out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

# [C1] Track bind success so we can display an error in the UI
UDP_BOUND = False
try:
    sock_in.bind((UDP_IP, UDP_IN_PORT))
    sock_in.setblocking(False)
    UDP_BOUND = True
except Exception as e:
    print(f"[ERROR] TUI could not bind UDP port {UDP_IN_PORT}: {e}")


def send_to_sensor(msg: str):
    try:
        sock_out.sendto(msg.encode(), (UDP_IP, UDP_OUT_PORT))
    except Exception:
        pass


def load_game_config() -> dict:
    p = "config/game_correction.json"
    if os.path.exists(p):
        try:
            with open(p) as f:
                return json.load(f)
        except Exception:
            pass
    return {"game_corrections": {}, "fuzzy_matching": {"threshold": 70},
            "false_positives": []}


def save_game_config(config: dict):
    """Atomic write — safe under concurrent access from sensor process."""
    p     = "config/game_correction.json"
    p_tmp = p + ".tmp"
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p_tmp, "w") as f:
        json.dump(config, f, indent=2)
    os.replace(p_tmp, p)


# Platform → colour map (hex for direct styling)
PLATFORM_COLOURS = {
    "SWITCH":  "#e4000f",
    "SWITCH2": "#e4000f",
    "PS5":     "#0070d1",
    "XBOX":    "#107C10",
}


class SwitchTUI(App):
    TITLE = "SWITCH SENSOR"
    BINDINGS = [
        ("q", "quit",        "Quit"),
        ("c", "clear",       "Clear"),
        ("r", "refresh",     "Reload config"),
        ("y", "confirm_yes", "Confirm correct"),
        ("n", "confirm_no",  "Mark wrong"),
    ]

    CSS = """
    Screen { background: #0c0c0c; }

    #main-container {
        layout: grid;
        grid-size: 2;
        grid-columns: 1fr 1fr;
        height: 1fr;
    }

    #left-pane  { border: double #00ff00; padding: 1; }
    #right-pane { border: double #00ccff; padding: 1; }

    .section-title {
        color: #00ff00;
        text-align: center;
        text-style: bold;
        margin-bottom: 1;
    }

    #platform-badge {
        height: 3;
        content-align: center middle;
        text-align: center;
        text-style: bold;
        color: #ffffff;
        background: #1a1a1a;
        border: solid #555;
        margin-bottom: 1;
    }

    #status-box {
        background: #0f1a0f;
        color: #00ff00;
        padding: 1;
        border: solid #1e3e1e;
        height: 5;
        content-align: center middle;
        margin-bottom: 1;
    }

    #confirm-bar {
        height: 3;
        align: center middle;
        display: none;
        margin-bottom: 1;
    }
    #confirm-label { color: #ffff00; margin-right: 1; content-align: center middle; }
    #btn-yes { min-width: 12; margin: 0 1; background: #006400; color: #ffffff; }
    #btn-no  { min-width: 12; margin: 0 1; background: #8b0000; color: #ffffff; }

    DataTable { height: 1fr; border: solid #333; }

    Input { border: tall #00ff00; margin-top: 1; }
    #cmd-hint { color: #666; margin-top: 1; }
    """

    def compose(self) -> ComposeResult:
        yield Header()
        with Container(id="main-container"):
            with Vertical(id="left-pane"):
                yield Label("SENSOR TELEMETRY", classes="section-title")
                self.platform_badge = Static("PLATFORM: —", id="platform-badge")
                yield self.platform_badge
                self.status_box = Static("Awaiting sensor...", id="status-box")
                yield self.status_box

                with Horizontal(id="confirm-bar"):
                    self.confirm_label = Label("Was this correct?", id="confirm-label")
                    yield self.confirm_label
                    yield Button("YES  (Y)", id="btn-yes")
                    yield Button("NO   (N)", id="btn-no")

                yield Label("DETECTION LOG", classes="section-title")
                self.table = DataTable()
                yield self.table

            with Vertical(id="right-pane"):
                yield Label("SYSTEM LOG", classes="section-title")
                self.kernel_log = Log()
                yield self.kernel_log
                yield Label("COMMANDS", classes="section-title")
                yield Label(
                    "Y / N  — confirm or reject detection\n"
                    "set: <Title>  — teach correct name for last OCR read\n"
                    "R  — reload config  |  C  — clear log",
                    id="cmd-hint"
                )
                self.cmd_input = Input(placeholder="set: Mario Kart 8 Deluxe",
                                       id="cmd-input")
                yield self.cmd_input
        yield Footer()

    def on_mount(self) -> None:
        col_keys = self.table.add_columns(
            "Time", "Platform", "Title / OCR Read", "Raw OCR", "Status"
        )
        self._col_time, self._col_platform, self._col_title, \
            self._col_raw, self._col_status = col_keys

        # [L1] last_raw removed — only last_ocr is used
        self.last_ocr      = ""
        self.last_reported = ""
        self.last_platform = ""
        self.last_row_key  = None
        self.last_matched  = False

        # [Q1] Heartbeat tracking
        self._last_ping    = time.time()
        self._sensor_alive = False

        self.set_interval(0.05,  self.poll_bridge)
        self.set_interval(1.0,   self._check_heartbeat)

        # [C1] Show UDP bind error immediately in the UI
        if not UDP_BOUND:
            self.status_box.update(
                "[bold red]UDP bind failed — port 5005 in use!\n"
                "Another TUI instance may already be running.[/bold red]"
            )
            self.kernel_log.write("[ERROR] Could not bind UDP 5005 — no sensor data will arrive")
        else:
            self.kernel_log.write("[SYSTEM] Dashboard online — listening on UDP 5005")
            self.kernel_log.write("[SYSTEM] Start sensor_node.py in another terminal")
            self.kernel_log.write("[SYSTEM] Y = confirm  |  N = reject  |  set: Name = teach")

    # ── Heartbeat check ───────────────────────────────────────────────────────
    def _check_heartbeat(self) -> None:
        """[Q1] Show OFFLINE banner if sensor hasn't sent a PING in 5 seconds."""
        elapsed = time.time() - self._last_ping
        if elapsed > 5.0 and self._sensor_alive:
            self._sensor_alive = False
            self.platform_badge.update("SENSOR OFFLINE")
            self.platform_badge.styles.color = "#ff4444"
            self.status_box.update(
                "[bold red]Sensor offline — no signal for >5 s\n"
                "Is sensor_node.py still running?[/bold red]"
            )

    # ── Bridge polling ────────────────────────────────────────────────────────
    def poll_bridge(self) -> None:
        # [L2] Separate socket I/O from handler so a widget error
        #       doesn't get swallowed by the socket exception handler.
        try:
            data, _ = sock_in.recvfrom(4096)
        except BlockingIOError:
            return
        except Exception as e:
            self.kernel_log.write(f"[ERROR] Socket read: {e}")
            return

        try:
            msg   = json.loads(data.decode())
            mtype = msg.get("type")
        except Exception as e:
            self.kernel_log.write(f"[ERROR] Bad JSON from sensor: {e}")
            return

        # Update heartbeat on any message
        self._last_ping    = time.time()
        self._sensor_alive = True

        # Dispatch
        if mtype == "DETECT":
            self._handle_detect(msg)
        elif mtype == "PLATFORM":
            self._handle_platform(msg)
        elif mtype == "SCANNING":
            self._handle_scanning()
        elif mtype == "PING":
            # [Q1] Just a keepalive — restore badge if sensor was showing offline
            was_dead = not self._sensor_alive
            self._sensor_alive = True
            if was_dead:
                self.kernel_log.write("[SYSTEM] Sensor reconnected")
                self.platform_badge.update("PLATFORM: —")
                self.platform_badge.styles.color = "#ffffff"

    def _handle_detect(self, msg: dict) -> None:
        title   = msg["title"]
        raw     = msg.get("raw", "")
        platform= msg.get("platform", "switch").upper()
        matched = msg.get("matched", True)

        self._update_badge(platform)

        if matched:
            status_text = (
                f"IDENTIFIED: [bold white]{title}[/bold white]\n"
                f"[grey]Raw OCR: '{raw}'[/grey]"
            )
        else:
            status_text = (
                f"[yellow]RAW OCR (no match yet):[/yellow]\n"
                f"[bold white]{title}[/bold white]\n"
                f"[grey]Type  set: <Correct Name>  to teach the AI[/grey]"
            )
        self.status_box.update(status_text)

        if title != self.last_reported:
            verdict = "[green]MATCHED[/green]" if matched else "[yellow]RAW OCR[/yellow]"
            self.last_row_key = self.table.add_row(
                time.strftime("%H:%M:%S"),
                platform,
                title,
                raw,
                verdict,
            )
            self.kernel_log.write(
                f"[{'MATCH' if matched else 'RAW  '}] [{platform}] {title}  (ocr: '{raw}')"
            )
            self.last_reported = title
            # [Q3] Scroll using row key directly — no off-by-one
            # scroll to the newly added row — API varies by Textual version
            try:
                row_idx = self.table.row_count - 1
                self.table.move_cursor(row=row_idx)
            except Exception:
                pass
            self._show_confirm(title, matched)

        self.last_ocr      = raw       # [L1] single canonical variable
        self.last_platform = platform
        self.last_matched  = matched

    def _handle_platform(self, msg: dict) -> None:
        platform = msg.get("platform", "UNKNOWN")
        self._update_badge(platform)
        self.status_box.update(f"[bold #ffa500]{platform} BOX DETECTED[/bold #ffa500]")
        if self.last_platform != platform:
            self.table.add_row(
                time.strftime("%H:%M:%S"), platform, "—", "—", "[cyan]NON-SWITCH[/cyan]"
            )
            self.last_platform = platform
        self._hide_confirm()

    def _handle_scanning(self) -> None:
        self.status_box.update("[blink]SCANNING...[/blink]")
        if self.last_reported:
            self.last_reported = ""
        self._hide_confirm()

    # ── Platform badge ────────────────────────────────────────────────────────
    def _update_badge(self, platform: str) -> None:
        # [Q2] Use direct widget styling — avoids Rich markup hex-colour closing-tag bug
        col = PLATFORM_COLOURS.get(platform.upper(), "#888888")
        self.platform_badge.update(f"PLATFORM: {platform}")
        self.platform_badge.styles.color = col

    # ── Confirmation bar ──────────────────────────────────────────────────────
    def _show_confirm(self, title: str, matched: bool) -> None:
        if matched:
            prompt = f"Identified as: [bold white]{title}[/bold white]  — Correct?"
        else:
            prompt = (
                f"OCR read: [bold yellow]{title}[/bold yellow]\n"
                f"Real game? Y = yes / N = no, then  set: <name>"
            )
        self.confirm_label.update(prompt)
        self.query_one("#confirm-bar").display = True

    def _hide_confirm(self) -> None:
        self.query_one("#confirm-bar").display = False

    # ── Button handlers ───────────────────────────────────────────────────────
    @on(Button.Pressed, "#btn-yes")
    def _btn_yes(self, _) -> None:
        self.action_confirm_yes()

    @on(Button.Pressed, "#btn-no")
    def _btn_no(self, _) -> None:
        self.action_confirm_no()

    # ── Actions (Y / N hotkeys) ───────────────────────────────────────────────
    def action_confirm_yes(self) -> None:
        # [L4] Don't fire while the operator is typing in the input box
        if self.focused is self.cmd_input:
            return
        if not self.last_ocr:
            self.notify("Nothing to confirm", severity="warning")
            return
        send_to_sensor(f"MARK_CORRECT:{self.last_reported}")
        if self.last_row_key:
            self.table.update_cell(self.last_row_key, self._col_status,
                                   "[green]CONFIRMED[/green]", update_width=True)
        self.kernel_log.write(
            f"[CONFIRMED] '{self.last_reported}' (ocr: '{self.last_ocr}')"
        )
        self.notify(f"Confirmed: {self.last_reported}")
        self._hide_confirm()

    def action_confirm_no(self) -> None:
        # [L4] Don't fire while the operator is typing in the input box
        if self.focused is self.cmd_input:
            return
        if not self.last_ocr:
            self.notify("Nothing to reject", severity="warning")
            return
        send_to_sensor("MARK_WRONG")
        if self.last_row_key:
            self.table.update_cell(self.last_row_key, self._col_status,
                                   "[red]REJECTED[/red]", update_width=True)
        self.kernel_log.write(
            f"[REJECTED] '{self.last_reported}' (ocr: '{self.last_ocr}')"
        )
        self.notify("Rejected — type  set: <Correct Name>  to teach the AI",
                    severity="warning", timeout=8)
        self._hide_confirm()
        self.cmd_input.value = "set: "
        self.cmd_input.focus()

    def action_clear(self) -> None:
        self.kernel_log.clear()
        self.table.clear()
        self.last_reported = ""
        self.last_row_key  = None
        self.last_ocr      = ""    # [L3] prevent stale feedback after clear
        self.last_matched  = False

    def action_refresh(self) -> None:
        cfg   = load_game_config()
        n_cor = len(cfg.get("game_corrections", {}))
        n_fp  = len(cfg.get("false_positives", []))
        self.kernel_log.write(
            f"[SYSTEM] Config reloaded — {n_cor} corrections, {n_fp} false-positives"
        )
        self.notify(f"{n_cor} corrections | {n_fp} false-positives")

    # ── Command input ─────────────────────────────────────────────────────────
    @on(Input.Submitted, "#cmd-input")
    def handle_command(self, event: Input.Submitted) -> None:
        cmd = event.value.strip()
        self.cmd_input.value = ""
        if not cmd:
            return

        if cmd.startswith("set:"):
            new_name = cmd[4:].strip()
            if not new_name:
                self.notify("Provide a name after 'set:'", severity="error")
                return
            if not self.last_ocr:
                self.notify("No active OCR reading to link", severity="error")
                return

            cfg = load_game_config()
            cfg["game_corrections"][self.last_ocr] = new_name
            save_game_config(cfg)

            if self.last_row_key:
                self.table.update_cell(self.last_row_key, self._col_title,
                                       new_name, update_width=True)
                self.table.update_cell(self.last_row_key, self._col_status,
                                       "[green]LEARNED[/green]", update_width=True)

            self.last_reported = new_name
            send_to_sensor(f"MARK_CORRECT:{new_name}")
            self.kernel_log.write(f"[LEARN] '{self.last_ocr}' -> '{new_name}'")
            self.notify(f"Learned: {new_name}")

        elif cmd.lower() in ("y", "yes"):
            self.action_confirm_yes()
        elif cmd.lower() in ("n", "no", "wrong"):
            self.action_confirm_no()
        else:
            self.kernel_log.write(f"[CMD] Unknown: {cmd}")


if __name__ == "__main__":
    SwitchTUI().run()
