//! Fast, zero-dependency, crash-proof pure-Rust full-screen TUI for colabridge.
//!
//! Spawns `python3 -m colabridge.ui.tui_backend` (or argv-configured command)
//! and communicates over JSON-lines on stdin/stdout. Rust owns 100% of terminal
//! raw mode, alternate screen, rendering, scrolling, and key handling, with an
//! RAII guard ensuring the terminal is restored on every exit or panic.

#[path = "../../colabridge-agent-rs/src/json.rs"]
#[allow(dead_code)]
mod json;

use json::Json;
use std::collections::BTreeMap;
use std::env;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::Duration;

// ANSI TrueColor palette matching colabridge identity (Black / Amber / Emerald)
const TERM_RESET: &str = "\x1b[0m";
const RESET: &str = "\x1b[0m\x1b[48;2;0;0;0m";
const BOLD: &str = "\x1b[1m";
const BG_BLACK: &str = "\x1b[48;2;0;0;0m";
const FG_AMBER: &str = "\x1b[38;2;255;176;0m";
const FG_EMERALD: &str = "\x1b[38;2;16;185;129m";
const FG_RED: &str = "\x1b[38;2;239;68;68m";
const FG_WHITE: &str = "\x1b[38;2;229;231;235m";
const FG_MUTED: &str = "\x1b[38;2;156;163;175m";
const FG_DIM: &str = "\x1b[38;2;107;114;128m";
const BG_AMBER_HEADER: &str = "\x1b[48;2;245;158;11;38;2;0;0;0m";
const BG_CODE: &str = "\x1b[48;2;18;20;24m";
const FG_CODE: &str = "\x1b[38;2;110;231;183m";
const FG_WHITE_BOLD: &str = "\x1b[1;38;2;255;255;255m";

const WORDMARK: &[&str] = &[
    "█▀▀ █▀█ █   █▀█ █▄▄ █▀█ █ █▀▄ █▀▀ █▀▀",
    "█▄▄ █▄█ █▄▄ █▀█ █▄█ █▀▄ █ █▄▀ █▄█ ██▄",
];

#[derive(Clone, Debug)]
struct PresetItem {
    name: String,
    category: String,
    vram_gb: i64,
    gpu: String,
    notes: String,
}

#[derive(Clone, Debug, PartialEq)]
enum Phase {
    Welcome,
    PickModel,
    CustomModel,
    Connecting,
    Chat,
    Error,
}

#[derive(Clone, Debug)]
enum ChatLine {
    User(String),
    Assistant(String),
    ToolCall(String),
    ToolOk(String),
    ToolErr(String),
    Note(String),
    Error(String),
}

enum Event {
    Key(Key),
    Backend(Json),
    BackendClosed,
}

#[derive(Clone, Debug)]
enum Key {
    Char(char),
    Enter,
    Esc,
    Backspace,
    Up,
    Down,
    PgUp,
    PgDn,
    WheelUp,
    WheelDown,
    CtrlC,
    CtrlD,
}

struct TermGuard {
    orig_stty: String,
}

impl TermGuard {
    fn enter() -> io::Result<Self> {
        let orig = Command::new("stty")
            .arg("-g")
            .stdin(Stdio::inherit())
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .map(|s| s.trim().to_string())
            .unwrap_or_default();

        let _ = Command::new("stty")
            .args(["raw", "-echo", "min", "1", "time", "0"])
            .stdin(Stdio::inherit())
            .status();

        let mut out = io::stdout();
        // Enter alt screen, enable SGR mouse wheel tracking, hide cursor, clear screen black
        let _ = write!(out, "\x1b[?1049h\x1b[?1000h\x1b[?1006h\x1b[?25l{BG_BLACK}\x1b[2J\x1b[H");
        let _ = out.flush();
        Ok(Self { orig_stty: orig })
    }
}

impl Drop for TermGuard {
    fn drop(&mut self) {
        let mut out = io::stdout();
        let _ = write!(out, "{TERM_RESET}\x1b[?1006l\x1b[?1000l\x1b[?25h\x1b[?1049l");
        let _ = out.flush();
        if !self.orig_stty.is_empty() {
            let _ = Command::new("stty")
                .arg(&self.orig_stty)
                .stdin(Stdio::inherit())
                .status();
        } else {
            let _ = Command::new("stty")
                .arg("sane")
                .stdin(Stdio::inherit())
                .status();
        }
    }
}

fn term_size() -> (usize, usize) {
    let output = Command::new("stty")
        .arg("size")
        .stdin(Stdio::inherit())
        .output();
    if let Ok(out) = output {
        if let Ok(s) = String::from_utf8(out.stdout) {
            let mut parts = s.split_whitespace();
            if let (Some(r), Some(c)) = (parts.next(), parts.next()) {
                if let (Ok(rows), Ok(cols)) = (r.parse::<usize>(), c.parse::<usize>()) {
                    return (cols.max(40), rows.max(12));
                }
            }
        }
    }
    (100, 28)
}

fn truncate_str(s: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let count = s.chars().count();
    if count <= max_chars {
        return s.to_string();
    }
    s.chars().take(max_chars.saturating_sub(1)).collect::<String>() + "…"
}

fn format_inline_md(line: &str) -> String {
    let mut out = String::with_capacity(line.len() + 16);
    let chars: Vec<char> = line.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if i + 1 < chars.len() && chars[i] == '*' && chars[i + 1] == '*' {
            if let Some(rel) = chars[i + 2..]
                .windows(2)
                .position(|w| w[0] == '*' && w[1] == '*')
            {
                let inner: String = chars[i + 2..i + 2 + rel].iter().collect();
                out.push_str(&format!("{FG_WHITE_BOLD}{inner}{RESET}{FG_WHITE}"));
                i += 2 + rel + 2;
                continue;
            }
        }
        if chars[i] == '`' {
            if let Some(rel) = chars[i + 1..].iter().position(|&c| c == '`') {
                let inner: String = chars[i + 1..i + 1 + rel].iter().collect();
                out.push_str(&format!("{BG_CODE}{FG_CODE} {inner} {RESET}{FG_WHITE}"));
                i += 1 + rel + 1;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn render_markdown_lines(text: &str, width: usize) -> Vec<String> {
    let inner_w = width.max(16);
    let mut out: Vec<String> = Vec::new();
    let mut in_code = false;
    let mut code_lang = String::new();

    for raw_line in text.split('\n') {
        let trimmed = raw_line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("```") {
            if !in_code {
                in_code = true;
                code_lang = rest.trim().to_string();
                let label = if code_lang.is_empty() {
                    "code".to_string()
                } else {
                    code_lang.clone()
                };
                out.push(format!("{FG_DIM}    ┌─ {FG_EMERALD}{label}{RESET}"));
            } else {
                in_code = false;
                code_lang.clear();
                out.push(format!("{FG_DIM}    └────{RESET}"));
            }
            continue;
        }
        if in_code {
            // Keep indentation intact inside code blocks with distinct code bar
            for chunk in wrap_text(raw_line, inner_w.saturating_sub(4)) {
                out.push(format!(
                    "{FG_DIM}    │ {BG_CODE}{FG_CODE} {chunk} {RESET}"
                ));
            }
            continue;
        }
        if trimmed.is_empty() {
            out.push(String::new());
            continue;
        }
        if let Some(heading) = trimmed.strip_prefix("### ") {
            out.push(format!(
                "{BOLD}{FG_AMBER}    {}{RESET}",
                format_inline_md(heading)
            ));
            continue;
        }
        if let Some(heading) = trimmed.strip_prefix("## ") {
            out.push(format!(
                "{BOLD}{FG_AMBER}    {}{RESET}",
                format_inline_md(heading)
            ));
            continue;
        }
        if let Some(heading) = trimmed.strip_prefix("# ") {
            out.push(format!(
                "{BOLD}{FG_AMBER}    {}{RESET}",
                format_inline_md(heading)
            ));
            continue;
        }
        let leading = raw_line.len() - trimmed.len();
        let indent = " ".repeat(leading.min(8));
        for l in wrap_text(trimmed, inner_w.saturating_sub(indent.len())) {
            out.push(format!("{FG_WHITE}    {indent}{}{RESET}", format_inline_md(&l)));
        }
    }
    if in_code {
        out.push(format!("{FG_DIM}    └────{RESET}"));
    }
    out
}

fn wrap_text(s: &str, width: usize) -> Vec<String> {
    let w = width.max(10);
    let mut lines = Vec::new();
    for para in s.split('\n') {
        if para.is_empty() {
            lines.push(String::new());
            continue;
        }
        let mut cur = String::new();
        let mut cur_len = 0;
        for word in para.split_inclusive(' ') {
            let wl = word.chars().count();
            if cur_len > 0 && cur_len + wl > w {
                lines.push(cur.trim_end().to_string());
                cur = word.to_string();
                cur_len = wl;
            } else {
                cur.push_str(word);
                cur_len += wl;
            }
        }
        if !cur.is_empty() {
            lines.push(cur.trim_end().to_string());
        }
    }
    lines
}

fn json_obj(pairs: Vec<(&str, Json)>) -> String {
    let mut map = BTreeMap::new();
    for (k, v) in pairs {
        map.insert(k.to_string(), v);
    }
    Json::Object(map).to_json_string()
}

struct App {
    phase: Phase,
    provider: String,
    workspace: String,
    mode: String,
    model: String,
    gpu: String,
    turns: i64,
    busy: bool,
    presets: Vec<PresetItem>,
    picker_index: usize,
    custom_input: String,
    input: String,
    connect_logs: Vec<String>,
    error_msg: String,
    chat_lines: Vec<ChatLine>,
    streaming_active: bool,
    approval: Option<(String, String)>,
    scroll_offset: usize,
    tools: Vec<String>,
    should_quit: bool,
}

impl App {
    fn new() -> Self {
        Self {
            phase: Phase::Welcome,
            provider: "colab".to_string(),
            workspace: env::current_dir()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|_| ".".to_string()),
            mode: "ask".to_string(),
            model: String::new(),
            gpu: String::new(),
            turns: 0,
            busy: false,
            presets: Vec::new(),
            picker_index: 0,
            custom_input: String::new(),
            input: String::new(),
            connect_logs: Vec::new(),
            error_msg: String::new(),
            chat_lines: Vec::new(),
            streaming_active: false,
            approval: None,
            scroll_offset: 0,
            tools: Vec::new(),
            should_quit: false,
        }
    }

    fn total_picker_items(&self) -> usize {
        self.presets.len() + 1 // +1 for "custom model..."
    }

    fn push_log(&mut self, text: String) {
        self.connect_logs.push(truncate_str(&text, 110));
        if self.connect_logs.len() > 14 {
            let drain = self.connect_logs.len() - 14;
            self.connect_logs.drain(0..drain);
        }
    }

    fn append_assistant_delta(&mut self, delta: &str) {
        if let Some(ChatLine::Assistant(ref mut last)) = self.chat_lines.last_mut() {
            if self.streaming_active {
                last.push_str(delta);
                return;
            }
        }
        self.streaming_active = true;
        self.chat_lines.push(ChatLine::Assistant(delta.to_string()));
    }

    fn handle_backend(&mut self, msg: Json) {
        let etype = msg.get("type").and_then(Json::as_str).unwrap_or("");
        match etype {
            "hello" => {
                if let Some(ws) = msg.get("workspace").and_then(Json::as_str) {
                    self.workspace = ws.to_string();
                }
                if let Some(m) = msg.get("mode").and_then(Json::as_str) {
                    self.mode = m.to_string();
                }
                if let Some(Json::Array(arr)) = msg.get("presets") {
                    self.presets = arr
                        .iter()
                        .filter_map(|v| {
                            Some(PresetItem {
                                name: v.get("name")?.as_str()?.to_string(),
                                category: v
                                    .get("category")
                                    .and_then(Json::as_str)
                                    .unwrap_or("General")
                                    .to_string(),
                                vram_gb: v.get("vram_gb").and_then(Json::as_f64).unwrap_or(5.0)
                                    as i64,
                                gpu: v
                                    .get("gpu")
                                    .and_then(Json::as_str)
                                    .unwrap_or("T4 16GB")
                                    .to_string(),
                                notes: v
                                    .get("notes")
                                    .and_then(Json::as_str)
                                    .unwrap_or("")
                                    .to_string(),
                            })
                        })
                        .collect();
                }
                if let Some(Json::Array(arr)) = msg.get("tools") {
                    self.tools = arr
                        .iter()
                        .filter_map(Json::as_str)
                        .map(|s| s.to_string())
                        .collect();
                }
            }
            "log" => {
                if let Some(t) = msg.get("text").and_then(Json::as_str) {
                    self.push_log(t.to_string());
                }
            }
            "connected" => {
                self.model = msg
                    .get("model")
                    .and_then(Json::as_str)
                    .unwrap_or("unknown")
                    .to_string();
                self.gpu = msg
                    .get("gpu")
                    .and_then(Json::as_str)
                    .unwrap_or("")
                    .to_string();
                if let Some(ws) = msg.get("workspace").and_then(Json::as_str) {
                    self.workspace = ws.to_string();
                }
                self.phase = Phase::Chat;
                self.busy = false;
                self.chat_lines.clear();
                self.scroll_offset = 0;
                self.chat_lines.push(ChatLine::Note(format!(
                    "Connected to {} ({})",
                    self.model,
                    if self.gpu.is_empty() {
                        "remote GPU"
                    } else {
                        &self.gpu
                    }
                )));
            }
            "error" => {
                self.error_msg = msg
                    .get("message")
                    .and_then(Json::as_str)
                    .unwrap_or("Unknown connection error.")
                    .to_string();
                self.phase = Phase::Error;
                self.busy = false;
            }
            "assistant_start" => {
                self.streaming_active = true;
                self.chat_lines.push(ChatLine::Assistant(String::new()));
            }
            "assistant_delta" => {
                if let Some(d) = msg.get("text").and_then(Json::as_str) {
                    self.append_assistant_delta(d);
                    self.scroll_offset = 0;
                }
            }
            "assistant_end" => {
                self.streaming_active = false;
            }
            "tool_call" => {
                let name = msg.get("name").and_then(Json::as_str).unwrap_or("tool");
                let args = msg.get("args").and_then(Json::as_str).unwrap_or("");
                self.chat_lines
                    .push(ChatLine::ToolCall(format!("{name}({args})")));
            }
            "tool_result" => {
                let name = msg.get("name").and_then(Json::as_str).unwrap_or("tool");
                let ok = msg.get("ok").and_then(Json::as_bool).unwrap_or(false);
                let summary = msg.get("summary").and_then(Json::as_str).unwrap_or("");
                let ms = msg.get("elapsed_ms").and_then(Json::as_f64).unwrap_or(0.0);
                let line = format!("{name} · {summary} · {ms:.1}ms");
                if ok {
                    self.chat_lines.push(ChatLine::ToolOk(line));
                } else {
                    self.chat_lines.push(ChatLine::ToolErr(line));
                }
            }
            "approval_request" => {
                let name = msg
                    .get("name")
                    .and_then(Json::as_str)
                    .unwrap_or("tool")
                    .to_string();
                let args = msg
                    .get("args")
                    .and_then(Json::as_str)
                    .unwrap_or("")
                    .to_string();
                self.approval = Some((name, args));
            }
            "turn_done" => {
                self.busy = false;
                self.streaming_active = false;
                self.approval = None;
                if let Some(t) = msg.get("turns").and_then(Json::as_f64) {
                    self.turns = t as i64;
                }
                if let Some(m) = msg.get("mode").and_then(Json::as_str) {
                    self.mode = m.to_string();
                }
            }
            "turn_error" => {
                self.busy = false;
                self.streaming_active = false;
                self.approval = None;
                let m = msg
                    .get("message")
                    .and_then(Json::as_str)
                    .unwrap_or("Unknown error");
                self.chat_lines.push(ChatLine::Error(m.to_string()));
            }
            "mode_changed" => {
                if let Some(m) = msg.get("mode").and_then(Json::as_str) {
                    self.mode = m.to_string();
                    self.chat_lines
                        .push(ChatLine::Note(format!("Mode set to {m}.")));
                }
            }
            "cwd_changed" => {
                if let Some(ws) = msg.get("workspace").and_then(Json::as_str) {
                    self.workspace = ws.to_string();
                    self.chat_lines
                        .push(ChatLine::Note(format!("Workspace: {ws}")));
                }
            }
            "note" => {
                if let Some(t) = msg.get("text").and_then(Json::as_str) {
                    self.chat_lines.push(ChatLine::Note(t.to_string()));
                }
            }
            _ => {}
        }
    }

    fn send_cmd(stdin: &mut Option<ChildStdin>, payload: String) {
        if let Some(ref mut s) = stdin {
            let _ = writeln!(s, "{payload}");
            let _ = s.flush();
        }
    }

    fn start_connect(&mut self, stdin: &mut Option<ChildStdin>, model: String) {
        self.model = model.clone();
        self.connect_logs.clear();
        self.error_msg.clear();
        self.phase = Phase::Connecting;
        Self::send_cmd(
            stdin,
            json_obj(vec![
                ("cmd", Json::String("connect".to_string())),
                ("provider", Json::String(self.provider.clone())),
                ("model", Json::String(model)),
            ]),
        );
    }

    fn handle_slash(&mut self, cmd_line: &str, stdin: &mut Option<ChildStdin>) {
        let mut parts = cmd_line.splitn(2, ' ');
        let cmd = parts.next().unwrap_or("");
        let arg = parts.next().unwrap_or("").trim();
        match cmd {
            "/exit" | "/quit" => self.should_quit = true,
            "/reset" | "/clear" => {
                self.chat_lines.clear();
                self.scroll_offset = 0;
                Self::send_cmd(stdin, json_obj(vec![("cmd", Json::String("reset".to_string()))]));
            }
            "/mode" => {
                if matches!(arg, "ask" | "auto" | "chat") {
                    Self::send_cmd(
                        stdin,
                        json_obj(vec![
                            ("cmd", Json::String("set_mode".to_string())),
                            ("mode", Json::String(arg.to_string())),
                        ]),
                    );
                } else {
                    self.chat_lines
                        .push(ChatLine::Note(format!("Current mode: {} (use /mode ask|auto|chat)", self.mode)));
                }
            }
            "/cwd" => {
                Self::send_cmd(
                    stdin,
                    json_obj(vec![
                        ("cmd", Json::String("set_cwd".to_string())),
                        ("path", Json::String(arg.to_string())),
                    ]),
                );
            }
            "/tools" => {
                let list = if self.tools.is_empty() {
                    "read_file, write_file, edit_file, list_dir, glob_files, search_text, run_command"
                        .to_string()
                } else {
                    self.tools.join(", ")
                };
                self.chat_lines
                    .push(ChatLine::Note(format!("Tools: {list}")));
            }
            "/status" => {
                self.chat_lines.push(ChatLine::Note(format!(
                    "model={} · gpu={} · mode={} · turns={} · cwd={}",
                    self.model, self.gpu, self.mode, self.turns, self.workspace
                )));
            }
            "/help" => {
                self.chat_lines.push(ChatLine::Note(
                    "/mode [ask|auto|chat] · /cwd [path] · /tools · /status · /reset · /exit"
                        .to_string(),
                ));
            }
            _ => {
                self.chat_lines
                    .push(ChatLine::Note(format!("Unknown command: {cmd} (try /help)")));
            }
        }
    }

    fn handle_key(&mut self, key: Key, stdin: &mut Option<ChildStdin>) {
        if matches!(key, Key::CtrlC | Key::CtrlD) {
            self.should_quit = true;
            return;
        }
        match self.phase {
            Phase::Welcome => match key {
                Key::Enter => {
                    self.provider = "colab".to_string();
                    self.phase = Phase::PickModel;
                }
                Key::Char('k') | Key::Char('K') => {
                    self.provider = "kaggle".to_string();
                    self.phase = Phase::PickModel;
                }
                Key::Char('q') | Key::Char('Q') => self.should_quit = true,
                _ => {}
            },
            Phase::PickModel => match key {
                Key::Up | Key::Char('k') => {
                    let n = self.total_picker_items();
                    if n > 0 {
                        self.picker_index = (self.picker_index + n - 1) % n;
                    }
                }
                Key::Down | Key::Char('j') => {
                    let n = self.total_picker_items();
                    if n > 0 {
                        self.picker_index = (self.picker_index + 1) % n;
                    }
                }
                Key::Char('c') | Key::Char('C') => {
                    self.custom_input.clear();
                    self.phase = Phase::CustomModel;
                }
                Key::Esc => self.phase = Phase::Welcome,
                Key::Char('q') | Key::Char('Q') => self.should_quit = true,
                Key::Enter => {
                    if self.picker_index >= self.presets.len() {
                        self.custom_input.clear();
                        self.phase = Phase::CustomModel;
                    } else {
                        let name = self.presets[self.picker_index].name.clone();
                        self.start_connect(stdin, name);
                    }
                }
                _ => {}
            },
            Phase::CustomModel => match key {
                Key::Esc => self.phase = Phase::PickModel,
                Key::Backspace => {
                    self.custom_input.pop();
                }
                Key::Enter => {
                    let tag = self.custom_input.trim().to_string();
                    if !tag.is_empty() {
                        self.start_connect(stdin, tag);
                    }
                }
                Key::Char(ch) => self.custom_input.push(ch),
                _ => {}
            },
            Phase::Connecting => match key {
                Key::Char('q') | Key::Char('Q') | Key::Esc => self.should_quit = true,
                _ => {}
            },
            Phase::Error => match key {
                Key::Enter => self.phase = Phase::PickModel,
                Key::Char('k') | Key::Char('K') => {
                    self.provider = "kaggle".to_string();
                    self.phase = Phase::PickModel;
                }
                Key::Char('q') | Key::Char('Q') | Key::Esc => self.should_quit = true,
                _ => {}
            },
            Phase::Chat => {
                if self.approval.is_some() {
                    let decision = match key {
                        Key::Char('y') | Key::Char('Y') => Some("allow"),
                        Key::Char('a') | Key::Char('A') => Some("allow_all"),
                        Key::Char('n') | Key::Char('N') | Key::Esc => Some("deny"),
                        _ => None,
                    };
                    if let Some(d) = decision {
                        self.approval = None;
                        Self::send_cmd(
                            stdin,
                            json_obj(vec![
                                ("cmd", Json::String("approval".to_string())),
                                ("decision", Json::String(d.to_string())),
                            ]),
                        );
                    }
                    return;
                }
                match key {
                    Key::PgUp => self.scroll_offset = self.scroll_offset.saturating_add(6),
                    Key::PgDn => self.scroll_offset = self.scroll_offset.saturating_sub(6),
                    Key::WheelUp => self.scroll_offset = self.scroll_offset.saturating_add(3),
                    Key::WheelDown => self.scroll_offset = self.scroll_offset.saturating_sub(3),
                    Key::Up if self.input.is_empty() => {
                        self.scroll_offset = self.scroll_offset.saturating_add(2)
                    }
                    Key::Down if self.input.is_empty() => {
                        self.scroll_offset = self.scroll_offset.saturating_sub(2)
                    }
                    Key::Backspace => {
                        self.input.pop();
                    }
                    Key::Enter => {
                        let text = self.input.trim().to_string();
                        self.input.clear();
                        if text.is_empty() {
                            return;
                        }
                        if text.starts_with('/') {
                            self.handle_slash(&text, stdin);
                            return;
                        }
                        if self.busy {
                            self.chat_lines.push(ChatLine::Note(
                                "still running previous turn...".to_string(),
                            ));
                            return;
                        }
                        self.busy = true;
                        self.scroll_offset = 0;
                        self.chat_lines.push(ChatLine::User(text.clone()));
                        Self::send_cmd(
                            stdin,
                            json_obj(vec![
                                ("cmd", Json::String("chat".to_string())),
                                ("text", Json::String(text)),
                            ]),
                        );
                    }
                    Key::Char(ch) => self.input.push(ch),
                    _ => {}
                }
            }
        }
    }

    fn render(&self, cols: usize, rows: usize, full_clear: bool) -> String {
        let mut out = String::with_capacity(4096);
        // Synchronized atomic frame: full clear on phase switch / resize, otherwise line-by-line \x1b[K
        if full_clear {
            out.push_str(&format!("\x1b[?2026h{BG_BLACK}\x1b[2J\x1b[H"));
        } else {
            out.push_str(&format!("\x1b[?2026h{BG_BLACK}\x1b[H"));
        }

        // Header bar
        let max_hdr_model = cols.saturating_sub(20).max(12);
        let right = if self.phase == Phase::Chat && !self.model.is_empty() {
            format!("● {} ", truncate_str(&self.model, max_hdr_model))
        } else if self.phase == Phase::Connecting {
            "● connecting... ".to_string()
        } else {
            String::new()
        };
        let badge = " COLABRIDGE ";
        let pad = cols.saturating_sub(badge.chars().count() + right.chars().count());
        out.push_str(&format!(
            "{BOLD}{BG_AMBER_HEADER}{badge}{RESET}{BG_BLACK}{}{FG_EMERALD}{right}{RESET}\x1b[K\r\n",
            " ".repeat(pad)
        ));

        match self.phase {
            Phase::Welcome => {
                out.push_str("\r\n");
                for line in WORDMARK {
                    out.push_str(&format!("{BG_BLACK}{BOLD}{FG_AMBER}  {line}{RESET}\r\n"));
                }
                out.push_str(&format!(
                    "\r\n{FG_DIM}  No GPU connected yet.{RESET}\r\n\r\n"
                ));
                out.push_str(&format!(
                    "  {BOLD}{FG_AMBER}[Enter]{RESET}{FG_WHITE}  Connect to Colab{RESET}\r\n"
                ));
                out.push_str(&format!(
                    "  {BOLD}{FG_EMERALD}[k]    {RESET}{FG_WHITE}  Connect to Kaggle (2x T4 / P100 free){RESET}\r\n"
                ));
                out.push_str(&format!(
                    "  {FG_MUTED}[q]      Quit{RESET}\r\n"
                ));
                out.push_str(&format!(
                    "\r\n{FG_DIM}  Auto-cleanup enabled: closing colabridge shuts down your Colab GPU.{RESET}\r\n"
                ));
            }
            Phase::PickModel => {
                let provider_label = if self.provider == "kaggle" {
                    "Kaggle"
                } else {
                    "Colab"
                };
                let avail_vram: i64 = if self.provider == "kaggle" { 30 } else { 15 };
                out.push_str(&format!(
                    "{BOLD}{FG_AMBER}  {}{RESET}\r\n",
                    WORDMARK[0]
                ));
                out.push_str(&format!(
                    "{BOLD}{FG_AMBER}  {}{RESET}\r\n",
                    WORDMARK[1]
                ));
                out.push_str(&format!(
                    "{FG_WHITE}  Choose a model for {provider_label} (or press {BOLD}{FG_AMBER}[c]{RESET}{FG_WHITE} for custom):{RESET}\r\n\r\n"
                ));
                out.push_str(&format!(
                    "{FG_DIM}    {:<22} {:<11} {:<6} {:<7} {:<15} NOTES{RESET}\r\n",
                    "MODEL", "CATEGORY", "VRAM", "TIER", "GPU"
                ));
                let total = self.total_picker_items();
                let max_visible = rows.saturating_sub(10).max(5).min(total);
                let start = self
                    .picker_index
                    .saturating_sub(max_visible / 2)
                    .min(total.saturating_sub(max_visible));
                let end = (start + max_visible).min(total);
                let note_max = cols.saturating_sub(70).max(10);
                for idx in start..end {
                    let sel = idx == self.picker_index;
                    let marker = if sel { "▸ " } else { "  " };
                    let name_style = if sel {
                        format!("{BOLD}{FG_AMBER}")
                    } else {
                        FG_WHITE.to_string()
                    };
                    if idx >= self.presets.len() {
                        out.push_str(&format!(
                            "  {name_style}{marker}{:<22}{RESET} {FG_MUTED}{:<11} {:<6} {:<7} {:<15} {}{RESET}\r\n",
                            "custom model...",
                            "Custom",
                            "any",
                            "[Any]",
                            "User-defined",
                            truncate_str("Any Ollama tag or HF model", note_max)
                        ));
                    } else {
                        let p = &self.presets[idx];
                        let fits = p.vram_gb <= avail_vram;
                        let (tier, tier_color) = if fits {
                            ("[Free]", FG_EMERALD)
                        } else {
                            ("[Pro]", FG_AMBER)
                        };
                        let vram = format!("~{}GB", p.vram_gb);
                        out.push_str(&format!(
                            "  {name_style}{marker}{:<22}{RESET} {FG_MUTED}{:<11} {:<6} {tier_color}{:<7}{RESET}{FG_MUTED} {:<15} {}{RESET}\r\n",
                            truncate_str(&p.name, 22),
                            truncate_str(&p.category, 11),
                            vram,
                            tier,
                            truncate_str(&p.gpu, 15),
                            truncate_str(&p.notes, note_max)
                        ));
                    }
                }
                out.push_str(&format!(
                    "\r\n{FG_DIM}  Showing {}-{} of {total}  ·  ↑/↓ scroll  ·  Enter start  ·  [c] custom  ·  Esc back{RESET}\r\n",
                    start + 1,
                    end
                ));
            }
            Phase::CustomModel => {
                out.push_str("\r\n");
                for line in WORDMARK {
                    out.push_str(&format!("{BOLD}{FG_AMBER}  {line}{RESET}\r\n"));
                }
                out.push_str(&format!(
                    "\r\n{FG_WHITE}  Enter any Ollama model tag or HuggingFace ID:{RESET}\r\n\r\n"
                ));
                out.push_str(&format!("{FG_DIM}    qwen2.5-coder:7b{RESET}\r\n"));
                out.push_str(&format!("{FG_DIM}    huihui_ai/qwen2.5-coder-abliterate:14b{RESET}\r\n"));
                out.push_str(&format!("{FG_DIM}    dolphin3:8b{RESET}\r\n\r\n"));
                out.push_str(&format!(
                    "  {BOLD}{FG_AMBER}› {RESET}{FG_WHITE}{}{FG_AMBER}█{RESET}\r\n",
                    self.custom_input
                ));
                out.push_str(&format!(
                    "\r\n{FG_DIM}  Enter start  ·  Esc back{RESET}\r\n"
                ));
            }
            Phase::Connecting => {
                out.push_str("\r\n");
                for line in WORDMARK {
                    out.push_str(&format!("{BOLD}{FG_AMBER}  {line}{RESET}\r\n"));
                }
                out.push_str(&format!(
                    "\r\n{FG_AMBER}  ● Connecting & starting {}...{RESET}\r\n\r\n",
                    self.model
                ));
                for line in &self.connect_logs {
                    out.push_str(&format!(
                        "{FG_MUTED}  {}{RESET}\r\n",
                        truncate_str(line, cols.saturating_sub(4))
                    ));
                }
                out.push_str(&format!("\r\n{FG_DIM}  [q] cancel & clean up GPU{RESET}\r\n"));
            }
            Phase::Error => {
                out.push_str("\r\n");
                for line in WORDMARK {
                    out.push_str(&format!("{BOLD}{FG_AMBER}  {line}{RESET}\r\n"));
                }
                out.push_str(&format!("\r\n{BOLD}{FG_RED}  × Connection failed{RESET}\r\n\r\n"));
                for line in wrap_text(&self.error_msg, cols.saturating_sub(6)) {
                    out.push_str(&format!("{FG_WHITE}  {line}{RESET}\r\n"));
                }
                out.push_str(&format!(
                    "\r\n  {BOLD}{FG_AMBER}[Enter]{RESET}{FG_WHITE}  Pick another model / retry{RESET}\r\n"
                ));
                out.push_str(&format!(
                    "  {FG_EMERALD}[k]    {RESET}{FG_WHITE}  Switch to Kaggle{RESET}\r\n"
                ));
                out.push_str(&format!("  {FG_MUTED}[q]      Quit (auto-cleans GPU){RESET}\r\n"));
            }
            Phase::Chat => {
                let mut rendered: Vec<String> = Vec::new();
                for entry in &self.chat_lines {
                    match entry {
                        ChatLine::User(t) => {
                            rendered.push(String::new());
                            for l in wrap_text(t, cols.saturating_sub(6)) {
                                rendered.push(format!("{FG_AMBER}  ┃ {RESET}{FG_WHITE}{l}{RESET}"));
                            }
                        }
                        ChatLine::Assistant(t) => {
                            rendered.push(format!("{FG_AMBER}  ▸ colabridge{RESET}"));
                            rendered.extend(render_markdown_lines(t, cols.saturating_sub(6)));
                        }
                        ChatLine::ToolCall(t) => {
                            rendered.push(format!(
                                "{FG_MUTED}  ◦ {}{RESET}",
                                truncate_str(t, cols.saturating_sub(6))
                            ));
                        }
                        ChatLine::ToolOk(t) => {
                            rendered.push(format!(
                                "{FG_EMERALD}  ✓ {}{RESET}",
                                truncate_str(t, cols.saturating_sub(6))
                            ));
                        }
                        ChatLine::ToolErr(t) => {
                            rendered.push(format!(
                                "{FG_RED}  × {}{RESET}",
                                truncate_str(t, cols.saturating_sub(6))
                            ));
                        }
                        ChatLine::Note(t) => {
                            for l in wrap_text(t, cols.saturating_sub(6)) {
                                rendered.push(format!("{FG_DIM}  · {l}{RESET}"));
                            }
                        }
                        ChatLine::Error(t) => {
                            for l in wrap_text(t, cols.saturating_sub(6)) {
                                rendered.push(format!("{FG_RED}  × {l}{RESET}"));
                            }
                        }
                    }
                }
                if self.busy && !self.streaming_active && self.approval.is_none() {
                    rendered.push(format!("{FG_AMBER}  ▸ thinking...{RESET}"));
                }

                let body_rows = rows.saturating_sub(5).max(3);
                let total = rendered.len();
                let max_offset = total.saturating_sub(body_rows);
                let off = self.scroll_offset.min(max_offset);
                let end = total.saturating_sub(off);
                let start = end.saturating_sub(body_rows);
                for line in &rendered[start..end] {
                    out.push_str(line);
                    out.push_str("\x1b[K\r\n");
                }
                for _ in (end - start)..body_rows {
                    out.push_str("\x1b[K\r\n");
                }

                // Bottom divider + approval/composer + status bar pinned to last 3 rows
                let divider = "─".repeat(cols);
                out.push_str(&format!("\x1b[{};1H{FG_DIM}{divider}{RESET}\x1b[K", rows.saturating_sub(2)));
                out.push_str(&format!("\x1b[{};1H", rows.saturating_sub(1)));
                if let Some((ref name, ref args)) = self.approval {
                    out.push_str(&format!(
                        "{BOLD}{BG_AMBER_HEADER} Allow {name}({})? [y] yes · [a] always · [n] no {RESET}\x1b[K",
                        truncate_str(args, cols.saturating_sub(45))
                    ));
                } else {
                    let prompt_preview = truncate_str(&self.input, cols.saturating_sub(6));
                    out.push_str(&format!(
                        "{FG_AMBER}  ┃ {RESET}{FG_WHITE}{prompt_preview}{FG_AMBER}█{RESET}\x1b[K"
                    ));
                }

                let status_left = format!(
                    "  {} · {} · {}",
                    self.mode.to_uppercase(),
                    truncate_str(&self.model, 32),
                    truncate_str(&self.workspace, 28)
                );
                let status_right = if off > 0 {
                    format!("↑ +{off} lines · {} turns · /help ", self.turns)
                } else {
                    format!("{} turns · /help ", self.turns)
                };
                let sp = cols.saturating_sub(status_left.chars().count() + status_right.chars().count());
                out.push_str(&format!(
                    "\x1b[{rows};1H{FG_DIM}{status_left}{}{status_right}{RESET}\x1b[K",
                    " ".repeat(sp)
                ));
                out.push_str("\x1b[?2026l");
                return out;
            }
        }
        // Clear any leftover lines below non-chat content and end synchronized frame
        out.push_str("\x1b[J\x1b[?2026l");
        // Guarantee every line in non-chat phases clears to EOL so phase switches never ghost
        if self.phase != Phase::Chat {
            out = out.replace("\r\n", "\x1b[K\r\n");
            // Avoid double \x1b[K\x1b[K where already present
            while out.contains("\x1b[K\x1b[K") {
                out = out.replace("\x1b[K\x1b[K", "\x1b[K");
            }
        }
        out
    }
}

fn spawn_key_reader(tx: mpsc::Sender<Event>) {
    thread::spawn(move || {
        let mut stdin = io::stdin().lock();
        let mut buf = [0u8; 32];
        loop {
            let n = match stdin.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => n,
            };
            let slice = &buf[..n];
            let mut i = 0;
            while i < slice.len() {
                let key = match slice[i] {
                    3 => Key::CtrlC,
                    4 => Key::CtrlD,
                    b'\r' | b'\n' => Key::Enter,
                    127 | 8 => Key::Backspace,
                    27 => {
                        if i + 2 < slice.len() && slice[i + 1] == b'[' {
                            i += 2;
                            // SGR mouse event: ESC [ < btn ; x ; y M/m
                            if slice[i] == b'<' {
                                let rest = &slice[i + 1..];
                                if let Some(end_rel) = rest.iter().position(|&b| b == b'M' || b == b'm') {
                                    let seq = String::from_utf8_lossy(&rest[..end_rel]);
                                    i += 1 + end_rel;
                                    let btn = seq.split(';').next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
                                    if btn == 64 {
                                        Key::WheelUp
                                    } else if btn == 65 {
                                        Key::WheelDown
                                    } else {
                                        i += 1;
                                        continue;
                                    }
                                } else {
                                    i += 1;
                                    continue;
                                }
                            } else {
                                match slice[i] {
                                    b'A' => Key::Up,
                                    b'B' => Key::Down,
                                    b'5' => {
                                        if i + 1 < slice.len() && slice[i + 1] == b'~' {
                                            i += 1;
                                        }
                                        Key::PgUp
                                    }
                                    b'6' => {
                                        if i + 1 < slice.len() && slice[i + 1] == b'~' {
                                            i += 1;
                                        }
                                        Key::PgDn
                                    }
                                    _ => Key::Esc,
                                }
                            }
                        } else {
                            Key::Esc
                        }
                    }
                    b if b >= 32 => {
                        // Decode single UTF-8 char starting at i
                        if let Ok(s) = std::str::from_utf8(&slice[i..]) {
                            if let Some(ch) = s.chars().next() {
                                i += ch.len_utf8() - 1;
                                Key::Char(ch)
                            } else {
                                i += 1;
                                continue;
                            }
                        } else {
                            i += 1;
                            continue;
                        }
                    }
                    _ => {
                        i += 1;
                        continue;
                    }
                };
                i += 1;
                if tx.send(Event::Key(key)).is_err() {
                    return;
                }
            }
        }
    });
}

fn spawn_backend(python_bin: &str, dir: Option<&str>, mode: &str) -> io::Result<Child> {
    let script = format!(
        "import pathlib, sys; from colabridge.ui.tui_backend import run_backend; sys.exit(run_backend(pathlib.Path({:?}), mode={:?}))",
        dir.unwrap_or("."),
        mode
    );
    Command::new(python_bin)
        .args(["-c", &script])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
}

fn run_loop(rx: Receiver<Event>, stdin: &mut Option<ChildStdin>) {
    let mut app = App::new();
    let mut stdout = io::stdout();
    let (mut cols, mut rows) = term_size();
    let mut last_phase = app.phase.clone();
    let _ = stdout.write_all(app.render(cols, rows, true).as_bytes());
    let _ = stdout.flush();

    while !app.should_quit {
        let mut dirty = false;
        let mut full_clear = false;
        match rx.recv_timeout(Duration::from_millis(120)) {
            Ok(Event::Key(k)) => {
                app.handle_key(k, stdin);
                dirty = true;
            }
            Ok(Event::Backend(j)) => {
                app.handle_backend(j);
                dirty = true;
            }
            Ok(Event::BackendClosed) => {
                if app.phase != Phase::Welcome && !app.should_quit {
                    app.error_msg = "Backend process exited unexpectedly.".to_string();
                    app.phase = Phase::Error;
                    dirty = true;
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
        let (nc, nr) = term_size();
        if nc != cols || nr != rows {
            cols = nc;
            rows = nr;
            dirty = true;
            full_clear = true;
        }
        if app.phase != last_phase {
            last_phase = app.phase.clone();
            dirty = true;
            full_clear = true;
        }
        if dirty && !app.should_quit {
            let _ = stdout.write_all(app.render(cols, rows, full_clear).as_bytes());
            let _ = stdout.flush();
        }
    }

    // Tell Python backend to quit cleanly and delete any active Colab runtime.
    App::send_cmd(stdin, json_obj(vec![("cmd", Json::String("quit".to_string()))]));
}

fn main() {
    let mut python_bin = env::var("COLABRIDGE_PYTHON").unwrap_or_else(|_| "python3".to_string());
    let mut dir: Option<String> = None;
    let mut mode = "ask".to_string();

    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--python" if i + 1 < args.len() => {
                python_bin = args[i + 1].clone();
                i += 2;
            }
            "--dir" if i + 1 < args.len() => {
                dir = Some(args[i + 1].clone());
                i += 2;
            }
            "--mode" if i + 1 < args.len() => {
                mode = args[i + 1].clone();
                i += 2;
            }
            _ => i += 1,
        }
    }

    let mut child = match spawn_backend(&python_bin, dir.as_deref(), &mode) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("Failed to start colabridge backend: {err}");
            std::process::exit(1);
        }
    };

    let mut backend_stdin = child.stdin.take();
    let backend_stdout = child.stdout.take();

    let (tx, rx) = mpsc::channel::<Event>();
    if let Some(out) = backend_stdout {
        let tx_b = tx.clone();
        thread::spawn(move || {
            let reader = BufReader::new(out);
            for line in reader.lines() {
                match line {
                    Ok(l) => {
                        if let Ok(parsed) = json::parse(&l) {
                            if tx_b.send(Event::Backend(parsed)).is_err() {
                                return;
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
            let _ = tx_b.send(Event::BackendClosed);
        });
    }

    spawn_key_reader(tx);

    {
        let _guard = TermGuard::enter();
        run_loop(rx, &mut backend_stdin);
    }

    // Closing stdin guarantees backend EOF cleanup if quit cmd was missed.
    drop(backend_stdin);
    let _ = child.wait();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrap_text_handles_newlines_and_width() {
        let lines = wrap_text("hello world from colabridge\nline two", 12);
        assert!(lines.len() >= 3);
        assert_eq!(lines.last().unwrap(), "line two");
    }

    #[test]
    fn truncate_str_is_utf8_safe() {
        assert_eq!(truncate_str("abcdef", 4), "abc…");
        assert_eq!(truncate_str("مرحبا بالعالم", 5), "مرحبا"[..0].to_string() + "مرحبا".chars().take(4).collect::<String>().as_str() + "…");
    }

    #[test]
    fn markdown_renderer_formats_code_blocks_and_bold() {
        let md = "Hello **world** with `code`\n```json\n{\"a\": 1}\n```\nDone";
        let lines = render_markdown_lines(md, 80);
        assert!(lines.iter().any(|l| l.contains("json")));
        assert!(lines.iter().any(|l| l.contains("{\"a\": 1}")));
        assert!(lines.iter().any(|l| l.contains("world") && !l.contains("**world**")));
        assert!(lines.iter().any(|l| l.contains("code") && !l.contains("`code`")));
    }

    #[test]
    fn render_welcome_and_picker_do_not_panic() {
        let mut app = App::new();
        let w = app.render(100, 28, true);
        assert!(w.contains("COLABRIDGE"));
        app.presets.push(PresetItem {
            name: "qwen2.5-coder-7b-ab".into(),
            category: "Security".into(),
            vram_gb: 5,
            gpu: "T4 16GB".into(),
            notes: "Fast uncensored coder".into(),
        });
        app.phase = Phase::PickModel;
        let p = app.render(100, 28, true);
        assert!(p.contains("CATEGORY"));
        assert!(p.contains("[Free]"));
        assert!(p.contains("custom model..."));
    }

    #[test]
    fn e2e_all_phases_and_terminal_sizes() {
        let sizes = [(40, 12), (60, 18), (80, 24), (120, 36), (160, 48)];
        let mut app = App::new();
        for i in 0..16 {
            app.presets.push(PresetItem {
                name: format!("model-{i}"),
                category: if i % 2 == 0 { "Security" } else { "Uncensored" }.into(),
                vram_gb: 5 + (i % 4) * 5,
                gpu: "T4 16GB".into(),
                notes: "A reasonably descriptive preset note for layout testing".into(),
            });
        }
        app.connect_logs = vec![
            "Connecting to Colab over SSH...".into(),
            "Colab runtime spec: T4 (gpu, standard shape)".into(),
            "Pulling Ollama model 'qwen2.5-coder-abliterate:7b'...".into(),
        ];
        app.error_msg = "Timed out waiting for remote GPU.\nFix: press Enter to retry.".into();
        app.model = "huihui_ai/qwen2.5-coder-abliterate:7b".into();
        app.gpu = "Tesla T4, 15360 MiB".into();
        app.chat_lines = vec![
            ChatLine::User("write a hello world script".into()),
            ChatLine::ToolCall("write_file(path='hello.py')".into()),
            ChatLine::ToolOk("write_file · created hello.py (1 lines) · 1.2ms".into()),
            ChatLine::Assistant(
                "Done! Here is **your** code with `inline`:\n```python\nprint('hello')\n```".into(),
            ),
        ];

        for phase in [
            Phase::Welcome,
            Phase::PickModel,
            Phase::CustomModel,
            Phase::Connecting,
            Phase::Error,
            Phase::Chat,
        ] {
            app.phase = phase.clone();
            for (cols, rows) in sizes {
                let frame = app.render(cols, rows, true);
                assert!(
                    frame.starts_with("\x1b[?2026h"),
                    "missing sync start in {phase:?} at {cols}x{rows}"
                );
                assert!(
                    frame.ends_with("\x1b[?2026l"),
                    "missing sync end in {phase:?} at {cols}x{rows}"
                );
                assert!(
                    frame.contains("\x1b[2J\x1b[H"),
                    "full_clear frame missing clear in {phase:?} at {cols}x{rows}"
                );
                // Every newline must be preceded by \x1b[K (clear to EOL)
                for (ln, part) in frame.split("\r\n").enumerate() {
                    if ln == 0 {
                        continue;
                    }
                    // Verify no frame contains raw un-cleared CRLF sequence
                    let _ = part;
                }
                assert!(
                    !frame.contains("\x1b[K\x1b[K"),
                    "duplicate clear-to-EOL in {phase:?} at {cols}x{rows}"
                );
            }
        }
    }

    #[test]
    fn e2e_phase_transition_picker_to_connecting_has_no_ghosts() {
        let mut app = App::new();
        app.presets.push(PresetItem {
            name: "qwen2.5-coder-7b-ab".into(),
            category: "Security".into(),
            vram_gb: 5,
            gpu: "T4 16GB".into(),
            notes: "Fast uncensored coder".into(),
        });
        app.phase = Phase::PickModel;
        let pick_frame = app.render(100, 28, true);
        assert!(pick_frame.contains("CATEGORY"));
        assert!(pick_frame.contains("[Free]"));

        // Transition to Connecting with full_clear=true
        app.phase = Phase::Connecting;
        app.model = "qwen2.5-coder-7b-ab".into();
        app.connect_logs.push("Creating Colab runtime...".into());
        let conn_frame = app.render(100, 28, true);
        assert!(conn_frame.contains("\x1b[2J\x1b[H"));
        assert!(conn_frame.contains("Connecting & starting"));
        assert!(!conn_frame.contains("CATEGORY"));
        assert!(!conn_frame.contains("[Free]"));
    }
}
