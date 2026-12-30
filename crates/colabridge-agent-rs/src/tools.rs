//! Workspace-sandboxed tool implementations for colabridge-agent.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use crate::json::Json;

const MAX_READ_LINES: usize = 400;
const MAX_OUTPUT_CHARS: usize = 12_000;
const MAX_SEARCH_RESULTS: usize = 60;
const DEFAULT_COMMAND_TIMEOUT_SECS: f64 = 30.0;
const MAX_COMMAND_TIMEOUT_SECS: f64 = 120.0;

const IGNORED_DIRS: &[&str] = &[
    ".git",
    ".venv",
    "__pycache__",
    "node_modules",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "dist",
    "build",
    "target",
];

#[derive(Debug, Clone)]
pub struct ToolResult {
    pub ok: bool,
    pub output: String,
    pub summary: String,
    pub diff: Option<String>,
}

impl ToolResult {
    pub fn ok(output: impl Into<String>, summary: impl Into<String>) -> Self {
        Self {
            ok: true,
            output: output.into(),
            summary: summary.into(),
            diff: None,
        }
    }

    pub fn ok_with_diff(
        output: impl Into<String>,
        summary: impl Into<String>,
        diff: Option<String>,
    ) -> Self {
        Self {
            ok: true,
            output: output.into(),
            summary: summary.into(),
            diff,
        }
    }

    pub fn err(output: impl Into<String>, summary: impl Into<String>) -> Self {
        Self {
            ok: false,
            output: output.into(),
            summary: summary.into(),
            diff: None,
        }
    }

    pub fn to_json(&self) -> Json {
        let mut map = BTreeMap::new();
        map.insert("ok".to_string(), Json::Bool(self.ok));
        map.insert("output".to_string(), Json::String(self.output.clone()));
        map.insert("summary".to_string(), Json::String(self.summary.clone()));
        map.insert(
            "diff".to_string(),
            match &self.diff {
                Some(d) => Json::String(d.clone()),
                None => Json::Null,
            },
        );
        Json::Object(map)
    }
}

pub struct Workspace {
    pub root: PathBuf,
}

impl Workspace {
    pub fn new(root: &Path) -> Result<Self, String> {
        let canonical = fs::canonicalize(root)
            .map_err(|e| format!("Invalid workspace root {}: {e}", root.display()))?;
        Ok(Self { root: canonical })
    }

    pub fn resolve_path(&self, raw: &str) -> Result<PathBuf, String> {
        if raw.trim().is_empty() {
            return Err("path must be a non-empty string".to_string());
        }
        let candidate = Path::new(raw);
        let joined = if candidate.is_absolute() {
            candidate.to_path_buf()
        } else {
            self.root.join(candidate)
        };
        let normalized = normalize_lexically(&joined);
        // Walk up to the nearest existing ancestor and canonicalize it to defeat
        // symlink escapes even when creating nested non-existent files.
        let mut ancestor = normalized.as_path();
        let mut suffix: Vec<std::ffi::OsString> = Vec::new();
        let resolved = loop {
            if ancestor.exists() {
                let mut base = fs::canonicalize(ancestor).unwrap_or_else(|_| ancestor.to_path_buf());
                for part in suffix.into_iter().rev() {
                    base.push(part);
                }
                break base;
            }
            match (ancestor.file_name(), ancestor.parent()) {
                (Some(name), Some(parent)) => {
                    suffix.push(name.to_os_string());
                    ancestor = parent;
                }
                _ => break normalized.clone(),
            }
        };
        if !resolved.starts_with(&self.root) {
            return Err(format!(
                "Path '{}' is outside the workspace ({}).",
                raw,
                self.root.display()
            ));
        }
        Ok(resolved)
    }

    pub fn display_path(&self, path: &Path) -> String {
        match path.strip_prefix(&self.root) {
            Ok(rel) => {
                let s = rel.to_string_lossy();
                if s.is_empty() {
                    ".".to_string()
                } else {
                    s.to_string()
                }
            }
            Err(_) => path.to_string_lossy().to_string(),
        }
    }
}

fn normalize_lexically(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn is_binary(bytes: &[u8]) -> bool {
    let sample = &bytes[..bytes.len().min(512)];
    sample.contains(&0)
}

fn truncate(text: &str, limit: usize) -> String {
    if text.len() <= limit {
        return text.to_string();
    }
    if let Some((byte_idx, _)) = text.char_indices().nth(limit) {
        let omitted = text[byte_idx..].chars().count();
        format!("{}\n... [truncated {omitted} chars]", &text[..byte_idx])
    } else {
        text.to_string()
    }
}

fn simple_diff(rel: &str, old_text: &str, new_text: &str) -> (String, usize, usize) {
    if old_text == new_text {
        return (String::new(), 0, 0);
    }
    let old_lines: Vec<&str> = old_text.lines().collect();
    let new_lines: Vec<&str> = new_text.lines().collect();
    let mut prefix = 0;
    while prefix < old_lines.len()
        && prefix < new_lines.len()
        && old_lines[prefix] == new_lines[prefix]
    {
        prefix += 1;
    }
    let mut old_end = old_lines.len();
    let mut new_end = new_lines.len();
    while old_end > prefix
        && new_end > prefix
        && old_lines[old_end - 1] == new_lines[new_end - 1]
    {
        old_end -= 1;
        new_end -= 1;
    }
    let ctx_start = prefix.saturating_sub(2);
    let ctx_old_end = (old_end + 2).min(old_lines.len());
    let ctx_new_end = (new_end + 2).min(new_lines.len());

    let mut out = format!("--- a/{rel}\n+++ b/{rel}\n");
    out.push_str(&format!(
        "@@ -{},{} +{},{} @@\n",
        ctx_start + 1,
        ctx_old_end - ctx_start,
        ctx_start + 1,
        ctx_new_end - ctx_start
    ));
    for line in &old_lines[ctx_start..prefix] {
        out.push_str(&format!(" {line}\n"));
    }
    for line in &old_lines[prefix..old_end] {
        out.push_str(&format!("-{line}\n"));
    }
    for line in &new_lines[prefix..new_end] {
        out.push_str(&format!("+{line}\n"));
    }
    for line in &old_lines[old_end..ctx_old_end] {
        out.push_str(&format!(" {line}\n"));
    }
    let removed = old_end - prefix;
    let added = new_end - prefix;
    (truncate(&out, 4000), added, removed)
}

fn is_ignored_dir(name: &str) -> bool {
    IGNORED_DIRS.contains(&name)
}

fn glob_match(pattern: &str, text: &str) -> bool {
    if pattern.is_ascii() && text.is_ascii() {
        return glob_match_bytes(pattern.as_bytes(), text.as_bytes());
    }
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0, 0);
    let mut star_pi: Option<usize> = None;
    let mut star_ti: usize = 0;

    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_pi = Some(pi);
            pi += 1;
            star_ti = ti;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

fn glob_match_bytes(p: &[u8], t: &[u8]) -> bool {
    let (mut pi, mut ti) = (0, 0);
    let mut star_pi: Option<usize> = None;
    let mut star_ti: usize = 0;

    while ti < t.len() {
        if pi < p.len() && (p[pi] == b'?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star_pi = Some(pi);
            pi += 1;
            star_ti = ti;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

pub fn execute_tool(ws: &Workspace, name: &str, args: &Json) -> ToolResult {
    match name {
        "read_file" => tool_read_file(ws, args),
        "write_file" => tool_write_file(ws, args),
        "edit_file" => tool_edit_file(ws, args),
        "list_dir" => tool_list_dir(ws, args),
        "glob_files" => tool_glob_files(ws, args),
        "search_text" => tool_search_text(ws, args),
        "run_command" => tool_run_command(ws, args),
        "git_status" => tool_git_status(ws),
        "git_diff" => tool_git_diff(ws, args),
        "context_scan" => tool_context_scan(ws, args),
        "estimate_tokens" => tool_estimate_tokens(args),
        other => ToolResult::err(format!("Unknown tool: {other}"), "unknown tool"),
    }
}

fn tool_read_file(ws: &Workspace, args: &Json) -> ToolResult {
    let raw = args.get("path").and_then(Json::as_str).unwrap_or("");
    let path = match ws.resolve_path(raw) {
        Ok(p) => p,
        Err(e) => return ToolResult::err(e, "invalid path"),
    };
    let rel = ws.display_path(&path);
    if !path.exists() {
        return ToolResult::err(format!("File not found: {rel}"), "not found");
    }
    if !path.is_file() {
        return ToolResult::err(format!("Not a file: {rel}"), "not a file");
    }
    let bytes = match fs::read(&path) {
        Ok(b) => b,
        Err(e) => return ToolResult::err(format!("Read error: {e}"), "read error"),
    };
    if is_binary(&bytes) {
        return ToolResult::err(
            format!("Binary file skipped ({} bytes): {rel}", bytes.len()),
            "binary file",
        );
    }
    let text = String::from_utf8_lossy(&bytes);
    let lines: Vec<&str> = text.lines().collect();
    let total = lines.len();
    let start_line = args
        .get("start_line")
        .and_then(Json::as_f64)
        .map(|n| n.max(1.0) as usize)
        .unwrap_or(1);
    let end_line = args
        .get("end_line")
        .and_then(Json::as_f64)
        .map(|n| n.max(1.0) as usize)
        .unwrap_or(start_line + MAX_READ_LINES - 1);
    let start_idx = start_line.saturating_sub(1);
    if start_idx >= total && total > 0 {
        return ToolResult::err(
            format!("start_line {start_line} exceeds file length ({total} lines)."),
            "out of range",
        );
    }
    let end_idx = end_line.max(start_line).min(total);
    let mut out_lines = Vec::with_capacity(end_idx.saturating_sub(start_idx));
    for (offset, line) in lines[start_idx..end_idx].iter().enumerate() {
        out_lines.push(format!("{:>5}: {line}", start_line + offset));
    }
    let mut body = out_lines.join("\n");
    if end_idx < total {
        body.push_str(&format!(
            "\n... [{} more lines; use start_line/end_line to read more]",
            total - end_idx
        ));
    }
    let summary = format!("{rel} ({}/{} lines)", end_idx.saturating_sub(start_idx), total);
    let output = if body.is_empty() {
        "(empty file)".to_string()
    } else {
        truncate(&body, MAX_OUTPUT_CHARS)
    };
    ToolResult::ok(output, summary)
}

fn tool_write_file(ws: &Workspace, args: &Json) -> ToolResult {
    let raw = args.get("path").and_then(Json::as_str).unwrap_or("");
    let path = match ws.resolve_path(raw) {
        Ok(p) => p,
        Err(e) => return ToolResult::err(e, "invalid path"),
    };
    let content = match args.get("content").and_then(Json::as_str) {
        Some(c) => c,
        None => return ToolResult::err("content must be a string", "invalid args"),
    };
    let existed = path.is_file();
    let old_text = if existed {
        fs::read_to_string(&path).unwrap_or_default()
    } else {
        String::new()
    };
    if let Some(parent) = path.parent() {
        if let Err(e) = fs::create_dir_all(parent) {
            return ToolResult::err(format!("mkdir error: {e}"), "write error");
        }
    }
    if let Err(e) = fs::write(&path, content) {
        return ToolResult::err(format!("write error: {e}"), "write error");
    }
    let rel = ws.display_path(&path);
    let (diff, _, _) = simple_diff(&rel, &old_text, content);
    let count = content.lines().count();
    let verb = if existed { "updated" } else { "created" };
    ToolResult::ok_with_diff(
        format!("Wrote {count} line(s) to {rel}."),
        format!("{verb} {rel} ({count} lines)"),
        if diff.is_empty() { None } else { Some(diff) },
    )
}

fn tool_edit_file(ws: &Workspace, args: &Json) -> ToolResult {
    let raw = args.get("path").and_then(Json::as_str).unwrap_or("");
    let path = match ws.resolve_path(raw) {
        Ok(p) => p,
        Err(e) => return ToolResult::err(e, "invalid path"),
    };
    let target = match args.get("target").and_then(Json::as_str) {
        Some(t) if !t.is_empty() => t,
        _ => return ToolResult::err("target must be a non-empty string", "invalid args"),
    };
    let replacement = match args.get("replacement").and_then(Json::as_str) {
        Some(r) => r,
        None => return ToolResult::err("replacement must be a string", "invalid args"),
    };
    let replace_all = args.get("replace_all").and_then(Json::as_bool).unwrap_or(false);
    let rel = ws.display_path(&path);
    if !path.is_file() {
        return ToolResult::err(format!("File not found: {rel}"), "not found");
    }
    let old_text = match fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) => return ToolResult::err(format!("read error: {e}"), "read error"),
    };
    let count = old_text.matches(target).count();
    if count == 0 {
        return ToolResult::err(
            format!("Target text not found in {rel}."),
            "target not found",
        );
    }
    if count > 1 && !replace_all {
        return ToolResult::err(
            format!(
                "Target text matched {count} times in {rel}. Provide more context or set replace_all=true."
            ),
            format!("ambiguous ({count} matches)"),
        );
    }
    let new_text = if replace_all {
        old_text.replace(target, replacement)
    } else {
        old_text.replacen(target, replacement, 1)
    };
    if let Err(e) = fs::write(&path, &new_text) {
        return ToolResult::err(format!("write error: {e}"), "write error");
    }
    let (diff, added, removed) = simple_diff(&rel, &old_text, &new_text);
    ToolResult::ok_with_diff(
        format!("Edited {rel} (+{added} -{removed})."),
        format!("{rel} (+{added} -{removed})"),
        if diff.is_empty() { None } else { Some(diff) },
    )
}

fn tool_list_dir(ws: &Workspace, args: &Json) -> ToolResult {
    let raw = args.get("path").and_then(Json::as_str).unwrap_or(".");
    let target = match ws.resolve_path(raw) {
        Ok(p) => p,
        Err(e) => return ToolResult::err(e, "invalid path"),
    };
    let rel_root = ws.display_path(&target);
    if !target.exists() {
        return ToolResult::err(format!("Directory not found: {rel_root}"), "not found");
    }
    if !target.is_dir() {
        return ToolResult::err(format!("Not a directory: {rel_root}"), "not a dir");
    }
    let max_depth = args
        .get("max_depth")
        .and_then(Json::as_f64)
        .map(|n| (n as usize).clamp(1, 5))
        .unwrap_or(2);
    let mut entries = Vec::new();
    walk_dir(ws, &target, 1, max_depth, &mut entries);
    let output = if entries.is_empty() {
        "(empty directory)".to_string()
    } else {
        truncate(&entries.join("\n"), MAX_OUTPUT_CHARS)
    };
    ToolResult::ok(output, format!("{rel_root} ({} entries)", entries.len()))
}

fn walk_dir(ws: &Workspace, dir: &Path, depth: usize, max_depth: usize, out: &mut Vec<String>) {
    if depth > max_depth || out.len() >= 200 {
        return;
    }
    let Ok(read) = fs::read_dir(dir) else { return };
    let mut items: Vec<PathBuf> = read.filter_map(|e| e.ok().map(|x| x.path())).collect();
    items.sort_by(|a, b| {
        let ad = a.is_dir();
        let bd = b.is_dir();
        match (ad, bd) {
            (true, false) => std::cmp::Ordering::Less,
            (false, true) => std::cmp::Ordering::Greater,
            _ => a
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .to_lowercase()
                .cmp(&b.file_name().unwrap_or_default().to_string_lossy().to_lowercase()),
        }
    });
    for child in items {
        let name = child.file_name().unwrap_or_default().to_string_lossy();
        if is_ignored_dir(&name) {
            continue;
        }
        let rel = ws.display_path(&child);
        if child.is_dir() {
            out.push(format!("{rel}/"));
            walk_dir(ws, &child, depth + 1, max_depth, out);
        } else {
            out.push(rel);
        }
        if out.len() >= 200 {
            break;
        }
    }
}

fn collect_files(dir: &Path, out: &mut Vec<PathBuf>) {
    if out.len() >= 2_000 {
        return;
    }
    let Ok(read) = fs::read_dir(dir) else { return };
    let mut items: Vec<PathBuf> = read.filter_map(|e| e.ok().map(|x| x.path())).collect();
    items.sort();
    for path in items {
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        if is_ignored_dir(&name) {
            continue;
        }
        if path.is_dir() {
            collect_files(&path, out);
        } else if path.is_file() {
            out.push(path);
        }
        if out.len() >= 2_000 {
            break;
        }
    }
}

fn tool_glob_files(ws: &Workspace, args: &Json) -> ToolResult {
    let pattern = args
        .get("pattern")
        .and_then(Json::as_str)
        .unwrap_or("")
        .trim();
    if pattern.is_empty() {
        return ToolResult::err("pattern must be a non-empty string", "invalid args");
    }
    let raw_base = args.get("path").and_then(Json::as_str).unwrap_or(".");
    let base = match ws.resolve_path(raw_base) {
        Ok(p) => p,
        Err(e) => return ToolResult::err(e, "invalid path"),
    };
    let mut files = Vec::new();
    if base.is_file() {
        files.push(base);
    } else {
        collect_files(&base, &mut files);
    }
    let mut matches = Vec::new();
    for file in files {
        let rel = ws.display_path(&file);
        let name = file.file_name().unwrap_or_default().to_string_lossy();
        if glob_match(pattern, &rel) || glob_match(pattern, &name) {
            matches.push(rel);
            if matches.len() >= 200 {
                break;
            }
        }
    }
    let output = if matches.is_empty() {
        "(no matches)".to_string()
    } else {
        truncate(&matches.join("\n"), MAX_OUTPUT_CHARS)
    };
    ToolResult::ok(output, format!("{} match(es)", matches.len()))
}

fn tool_search_text(ws: &Workspace, args: &Json) -> ToolResult {
    let pattern = args.get("pattern").and_then(Json::as_str).unwrap_or("");
    if pattern.is_empty() {
        return ToolResult::err("pattern must be a non-empty string", "invalid args");
    }
    let raw_base = args.get("path").and_then(Json::as_str).unwrap_or(".");
    let base = match ws.resolve_path(raw_base) {
        Ok(p) => p,
        Err(e) => return ToolResult::err(e, "invalid path"),
    };
    let max_results = args
        .get("max_results")
        .and_then(Json::as_f64)
        .map(|n| (n as usize).clamp(1, 200))
        .unwrap_or(MAX_SEARCH_RESULTS);
    let needle = pattern.to_lowercase();
    let mut files = Vec::new();
    if base.is_file() {
        files.push(base);
    } else {
        collect_files(&base, &mut files);
    }
    let mut hits = Vec::new();
    for file in files {
        let Ok(bytes) = fs::read(&file) else { continue };
        if is_binary(&bytes) {
            continue;
        }
        let text = String::from_utf8_lossy(&bytes);
        let rel = ws.display_path(&file);
        for (idx, line) in text.lines().enumerate() {
            if line.to_lowercase().contains(&needle) {
                let preview: String = line.trim().chars().take(160).collect();
                hits.push(format!("{rel}:{}: {preview}", idx + 1));
                if hits.len() >= max_results {
                    break;
                }
            }
        }
        if hits.len() >= max_results {
            break;
        }
    }
    let output = if hits.is_empty() {
        "(no matches)".to_string()
    } else {
        truncate(&hits.join("\n"), MAX_OUTPUT_CHARS)
    };
    ToolResult::ok(output, format!("{} match(es)", hits.len()))
}

fn tool_run_command(ws: &Workspace, args: &Json) -> ToolResult {
    let command = args
        .get("command")
        .and_then(Json::as_str)
        .unwrap_or("")
        .trim();
    if command.is_empty() {
        return ToolResult::err("command must be a non-empty string", "invalid args");
    }
    let timeout_secs = args
        .get("timeout")
        .and_then(Json::as_f64)
        .unwrap_or(DEFAULT_COMMAND_TIMEOUT_SECS)
        .clamp(1.0, MAX_COMMAND_TIMEOUT_SECS);
    let mut child = match Command::new("sh")
        .arg("-c")
        .arg(command)
        .current_dir(&ws.root)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => return ToolResult::err(format!("Could not run command: {e}"), "os error"),
    };
    let deadline = Instant::now() + Duration::from_secs_f64(timeout_secs);
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return ToolResult::err(
                        format!("Command timed out after {:.0}s.", timeout_secs),
                        format!("timeout ({:.0}s)", timeout_secs),
                    );
                }
                thread::sleep(Duration::from_millis(25));
            }
            Err(e) => return ToolResult::err(format!("wait error: {e}"), "wait error"),
        }
    }
    let out = match child.wait_with_output() {
        Ok(o) => o,
        Err(e) => return ToolResult::err(format!("output error: {e}"), "output error"),
    };
    let code = out.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let mut parts = Vec::new();
    if !stdout.is_empty() {
        parts.push(stdout.trim_end_matches('\n').to_string());
    }
    if !stderr.is_empty() {
        parts.push(format!("[stderr]\n{}", stderr.trim_end_matches('\n')));
    }
    let body = if parts.is_empty() {
        "(no output)".to_string()
    } else {
        parts.join("\n")
    };
    let output = truncate(&format!("exit_code: {code}\n{body}"), MAX_OUTPUT_CHARS);
    if code == 0 {
        ToolResult::ok(output, format!("exit {code}"))
    } else {
        ToolResult::err(output, format!("exit {code}"))
    }
}

fn run_git(ws: &Workspace, git_args: &[&str], timeout_secs: f64) -> Result<(i32, String), String> {
    let mut child = Command::new("git")
        .args(git_args)
        .current_dir(&ws.root)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Could not run git: {e}"))?;
    let deadline = Instant::now() + Duration::from_secs_f64(timeout_secs);
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!("git timed out after {:.0}s.", timeout_secs));
                }
                thread::sleep(Duration::from_millis(20));
            }
            Err(e) => return Err(format!("git wait error: {e}")),
        }
    }
    let out = child
        .wait_with_output()
        .map_err(|e| format!("git output error: {e}"))?;
    let code = out.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let mut parts = Vec::new();
    if !stdout.is_empty() {
        parts.push(stdout.trim_end_matches('\n').to_string());
    }
    if !stderr.is_empty() {
        parts.push(format!("[stderr]\n{}", stderr.trim_end_matches('\n')));
    }
    Ok((code, parts.join("\n")))
}

fn tool_git_status(ws: &Workspace) -> ToolResult {
    match run_git(ws, &["status", "--short", "--branch"], 15.0) {
        Ok((0, body)) => {
            let text = if body.is_empty() {
                "(clean working tree)".to_string()
            } else {
                truncate(&body, MAX_OUTPUT_CHARS)
            };
            ToolResult::ok(text, "git status")
        }
        Ok((code, body)) => ToolResult::err(truncate(&body, MAX_OUTPUT_CHARS), format!("git exit {code}")),
        Err(e) => ToolResult::err(e, "git error"),
    }
}

fn tool_git_diff(ws: &Workspace, args: &Json) -> ToolResult {
    let staged = args.get("staged").and_then(Json::as_bool).unwrap_or(false);
    let stat_only = args.get("stat").and_then(Json::as_bool).unwrap_or(false);
    let mut git_args: Vec<String> = vec!["diff".to_string()];
    if staged {
        git_args.push("--staged".to_string());
    }
    if stat_only {
        git_args.push("--stat".to_string());
    }
    if let Some(raw_path) = args.get("path").and_then(Json::as_str) {
        let trimmed = raw_path.trim();
        if !trimmed.is_empty() {
            let resolved = match ws.resolve_path(trimmed) {
                Ok(p) => p,
                Err(e) => return ToolResult::err(e, "invalid path"),
            };
            git_args.push("--".to_string());
            git_args.push(ws.display_path(&resolved));
        }
    }
    let refs: Vec<&str> = git_args.iter().map(String::as_str).collect();
    match run_git(ws, &refs, 20.0) {
        Ok((0, body)) => {
            let text = if body.is_empty() {
                "(no diff)".to_string()
            } else {
                truncate(&body, MAX_OUTPUT_CHARS)
            };
            let summary = if staged { "git diff --staged" } else { "git diff" };
            ToolResult::ok(text, summary)
        }
        Ok((code, body)) => ToolResult::err(truncate(&body, MAX_OUTPUT_CHARS), format!("git exit {code}")),
        Err(e) => ToolResult::err(e, "git error"),
    }
}

fn tool_estimate_tokens(args: &Json) -> ToolResult {
    let text = args.get("text").and_then(Json::as_str).unwrap_or("");
    let chars = text.chars().count();
    let tokens = (chars + 3) / 4;
    ToolResult::ok(tokens.to_string(), format!("{tokens} tok"))
}

fn tool_context_scan(ws: &Workspace, args: &Json) -> ToolResult {
    let max_chars = args
        .get("max_chars")
        .and_then(Json::as_f64)
        .map(|v| v.max(256.0) as usize)
        .unwrap_or(6_000);
    let candidates = ["AGENTS.md", "COLABRIDGE.md", "README.md"];
    let mut blocks = Vec::new();
    let mut names = Vec::new();
    let mut total_chars = 0usize;
    for name in candidates {
        let candidate = ws.root.join(name);
        if !candidate.is_file() {
            continue;
        }
        let Ok(bytes) = fs::read(&candidate) else {
            continue;
        };
        if bytes.iter().take(4096).any(|&b| b == 0) {
            continue;
        }
        let content = String::from_utf8_lossy(&bytes);
        let remaining = max_chars.saturating_sub(total_chars);
        if remaining == 0 {
            break;
        }
        let snippet = truncate(&content, remaining);
        total_chars += snippet.chars().count();
        names.push(name);
        blocks.push(format!("# {name}\n{snippet}"));
    }
    let tokens = (total_chars + 3) / 4;
    let summary = if names.is_empty() {
        "no context files".to_string()
    } else {
        format!("{} (~{tokens} tok)", names.join(", "))
    };
    ToolResult::ok(blocks.join("\n\n"), summary)
}
