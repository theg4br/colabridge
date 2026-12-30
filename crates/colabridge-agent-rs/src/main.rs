mod json;
mod tools;

use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;

use crate::json::Json;
use crate::tools::{execute_tool, ToolResult, Workspace};

fn handle_request(line: &str) -> Json {
    let req = match json::parse(line) {
        Ok(v) => v,
        Err(e) => return ToolResult::err(format!("Invalid request JSON: {e}"), "bad request").to_json(),
    };
    let name = match req.get("tool").and_then(Json::as_str) {
        Some(n) => n,
        None => return ToolResult::err("Missing 'tool' field.", "bad request").to_json(),
    };
    let root_str = req.get("root").and_then(Json::as_str).unwrap_or(".");
    let ws = match Workspace::new(&PathBuf::from(root_str)) {
        Ok(w) => w,
        Err(e) => return ToolResult::err(e, "bad workspace").to_json(),
    };
    let empty = Json::Object(BTreeMap::new());
    let args = req.get("args").unwrap_or(&empty);
    execute_tool(&ws, name, args).to_json()
}

fn main() {
    let mut args = std::env::args().skip(1);
    match args.next().as_deref() {
        Some("--version") | Some("-V") => {
            println!("colabridge-agent {}", env!("CARGO_PKG_VERSION"));
        }
        Some("exec") => {
            let mut input = String::new();
            let mut stdin = io::stdin().lock();
            if let Err(e) = std::io::Read::read_to_string(&mut stdin, &mut input) {
                let resp = ToolResult::err(format!("stdin error: {e}"), "io error").to_json();
                println!("{}", resp.to_json_string());
                std::process::exit(1);
            }
            println!("{}", handle_request(input.trim()).to_json_string());
        }
        Some("serve") => {
            let stdin = io::stdin().lock();
            let mut stdout = io::stdout().lock();
            for line in stdin.lines() {
                match line {
                    Ok(text) => {
                        let trimmed = text.trim();
                        if trimmed.is_empty() {
                            continue;
                        }
                        let resp = handle_request(trimmed).to_json_string();
                        if writeln!(stdout, "{resp}").is_err() || stdout.flush().is_err() {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
        }
        Some("tool") => {
            let Some(name) = args.next() else {
                eprintln!("usage: colabridge-agent tool <name> --root <dir> --args '<json>'");
                std::process::exit(2);
            };
            let mut root = ".".to_string();
            let mut raw_args = "{}".to_string();
            while let Some(flag) = args.next() {
                match flag.as_str() {
                    "--root" => {
                        if let Some(v) = args.next() {
                            root = v;
                        }
                    }
                    "--args" => {
                        if let Some(v) = args.next() {
                            raw_args = v;
                        }
                    }
                    other => {
                        eprintln!("unknown flag: {other}");
                        std::process::exit(2);
                    }
                }
            }
            let parsed_args = match json::parse(&raw_args) {
                Ok(v) => v,
                Err(e) => {
                    let resp = ToolResult::err(format!("Invalid args JSON: {e}"), "bad args").to_json();
                    println!("{}", resp.to_json_string());
                    std::process::exit(1);
                }
            };
            let ws = match Workspace::new(&PathBuf::from(root)) {
                Ok(w) => w,
                Err(e) => {
                    let resp = ToolResult::err(e, "bad workspace").to_json();
                    println!("{}", resp.to_json_string());
                    std::process::exit(1);
                }
            };
            println!("{}", execute_tool(&ws, &name, &parsed_args).to_json().to_json_string());
        }
        _ => {
            eprintln!("usage: colabridge-agent <exec|serve|tool|--version>");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_workspace(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("colabridge_rs_{tag}_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn json_roundtrip_escapes_and_unicode() {
        let raw = r#"{"msg":"hi\n\"world\"","n":42,"ok":true,"arr":[1,2,null]}"#;
        let parsed = json::parse(raw).unwrap();
        assert_eq!(parsed.get("msg").and_then(Json::as_str), Some("hi\n\"world\""));
        assert_eq!(parsed.get("n").and_then(Json::as_f64), Some(42.0));
        assert_eq!(parsed.get("ok").and_then(Json::as_bool), Some(true));
        let re = json::parse(&parsed.to_json_string()).unwrap();
        assert_eq!(re, parsed);
    }

    #[test]
    fn workspace_blocks_escape() {
        let dir = temp_workspace("escape");
        let ws = Workspace::new(&dir).unwrap();
        assert!(ws.resolve_path("../outside.txt").is_err());
        assert!(ws.resolve_path("/etc/passwd").is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_write_edit_and_search_roundtrip() {
        let dir = temp_workspace("rw");
        let ws = Workspace::new(&dir).unwrap();

        let write_args = json::parse(r#"{"path":"sub/a.py","content":"x = 1\ny = 2\n"}"#).unwrap();
        let written = execute_tool(&ws, "write_file", &write_args);
        assert!(written.ok);
        assert!(written.diff.as_deref().unwrap_or("").contains("+x = 1"));

        let read_args = json::parse(r#"{"path":"sub/a.py","start_line":1,"end_line":2}"#).unwrap();
        let read = execute_tool(&ws, "read_file", &read_args);
        assert!(read.ok);
        assert!(read.output.contains("1: x = 1"));

        let edit_args =
            json::parse(r#"{"path":"sub/a.py","target":"y = 2","replacement":"y = 99"}"#).unwrap();
        let edited = execute_tool(&ws, "edit_file", &edit_args);
        assert!(edited.ok);
        assert!(edited.summary.contains("(+1 -1)"));

        let search_args = json::parse(r#"{"pattern":"y = 99"}"#).unwrap();
        let found = execute_tool(&ws, "search_text", &search_args);
        assert!(found.ok);
        assert!(found.output.contains("sub/a.py:2:"));

        let glob_args = json::parse(r#"{"pattern":"*.py"}"#).unwrap();
        let globbed = execute_tool(&ws, "glob_files", &glob_args);
        assert!(globbed.ok);
        assert!(globbed.output.contains("sub/a.py"));

        let cmd_args = json::parse(r#"{"command":"echo rust-ok"}"#).unwrap();
        let cmd = execute_tool(&ws, "run_command", &cmd_args);
        assert!(cmd.ok);
        assert!(cmd.output.contains("rust-ok"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn handle_request_executes_and_reports_errors() {
        let dir = temp_workspace("req");
        let req = format!(
            r#"{{"tool":"list_dir","root":"{}","args":{{"path":"."}}}}"#,
            dir.display()
        );
        let resp = handle_request(&req);
        assert_eq!(resp.get("ok").and_then(Json::as_bool), Some(true));

        let bad = handle_request("not json");
        assert_eq!(bad.get("ok").and_then(Json::as_bool), Some(false));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn json_rejects_deep_nesting_and_malformed_inputs() {
        let deep = format!("{}{}", "[".repeat(100), "]".repeat(100));
        assert!(json::parse(&deep).is_err());
        assert!(json::parse("{\"a\":1} trailing").is_err());
        assert!(json::parse("{\"a\":\"unterminated").is_err());
        assert!(json::parse("{\"a\":\"\\u12\"}").is_err());
        assert!(json::parse("{\"a\":}").is_err());
        assert!(json::parse("").is_err());
    }

    #[test]
    fn binary_files_and_utf8_truncation_are_safe() {
        let dir = temp_workspace("bin_utf8");
        let ws = Workspace::new(&dir).unwrap();

        fs::write(dir.join("blob.bin"), b"\x00\x01\x02needle\x00").unwrap();
        let read_bin = execute_tool(
            &ws,
            "read_file",
            &json::parse(r#"{"path":"blob.bin"}"#).unwrap(),
        );
        assert!(!read_bin.ok);
        assert_eq!(read_bin.summary, "binary file");

        let search_bin = execute_tool(
            &ws,
            "search_text",
            &json::parse(r#"{"pattern":"needle"}"#).unwrap(),
        );
        assert!(search_bin.ok);
        assert_eq!(search_bin.output, "(no matches)");

        // Huge Arabic UTF-8 file must truncate cleanly on char boundaries without panic.
        let big_ar = "مرحبا بالعالم\n".repeat(1200);
        fs::write(dir.join("ar.txt"), &big_ar).unwrap();
        let read_ar = execute_tool(
            &ws,
            "read_file",
            &json::parse(r#"{"path":"ar.txt","start_line":1,"end_line":2000}"#).unwrap(),
        );
        assert!(read_ar.ok);
        assert!(read_ar.output.contains("truncated"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn symlink_escape_blocked_for_existing_and_nested_targets() {
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let root = temp_workspace("sym_root");
            let outside = temp_workspace("sym_out");
            fs::write(outside.join("secret.txt"), "top-secret").unwrap();
            symlink(&outside, root.join("linkdir")).unwrap();
            symlink(outside.join("secret.txt"), root.join("linkfile")).unwrap();

            let ws = Workspace::new(&root).unwrap();
            assert!(ws.resolve_path("linkfile").is_err());
            assert!(ws.resolve_path("linkdir/secret.txt").is_err());
            assert!(ws.resolve_path("linkdir/new/nested/evil.txt").is_err());

            let _ = fs::remove_dir_all(&root);
            let _ = fs::remove_dir_all(&outside);
        }
    }

    #[test]
    fn worst_case_tool_errors_and_timeouts() {
        let dir = temp_workspace("errors");
        let ws = Workspace::new(&dir).unwrap();

        fs::write(dir.join("empty.txt"), "").unwrap();
        let empty = execute_tool(
            &ws,
            "read_file",
            &json::parse(r#"{"path":"empty.txt"}"#).unwrap(),
        );
        assert!(empty.ok);
        assert_eq!(empty.output, "(empty file)");

        fs::write(dir.join("dup.txt"), "foo\nfoo\n").unwrap();
        let ambig = execute_tool(
            &ws,
            "edit_file",
            &json::parse(r#"{"path":"dup.txt","target":"foo","replacement":"bar"}"#).unwrap(),
        );
        assert!(!ambig.ok);
        assert!(ambig.summary.contains("ambiguous"));

        let all = execute_tool(
            &ws,
            "edit_file",
            &json::parse(
                r#"{"path":"dup.txt","target":"foo","replacement":"bar","replace_all":true}"#,
            )
            .unwrap(),
        );
        assert!(all.ok);
        assert_eq!(fs::read_to_string(dir.join("dup.txt")).unwrap(), "bar\nbar\n");

        let miss = execute_tool(
            &ws,
            "edit_file",
            &json::parse(r#"{"path":"dup.txt","target":"zzz","replacement":"x"}"#).unwrap(),
        );
        assert!(!miss.ok);

        let dir_as_file = execute_tool(
            &ws,
            "read_file",
            &json::parse(r#"{"path":"."}"#).unwrap(),
        );
        assert!(!dir_as_file.ok);

        let file_as_dir = execute_tool(
            &ws,
            "list_dir",
            &json::parse(r#"{"path":"dup.txt"}"#).unwrap(),
        );
        assert!(!file_as_dir.ok);

        let out_of_range = execute_tool(
            &ws,
            "read_file",
            &json::parse(r#"{"path":"dup.txt","start_line":999}"#).unwrap(),
        );
        assert!(!out_of_range.ok);

        let unknown = execute_tool(&ws, "nope", &json::parse("{}").unwrap());
        assert!(!unknown.ok);

        let empty_cmd = execute_tool(
            &ws,
            "run_command",
            &json::parse(r#"{"command":"   "}"#).unwrap(),
        );
        assert!(!empty_cmd.ok);

        let stderr_cmd = execute_tool(
            &ws,
            "run_command",
            &json::parse(r#"{"command":"echo err >&2; exit 7"}"#).unwrap(),
        );
        assert!(!stderr_cmd.ok);
        assert_eq!(stderr_cmd.summary, "exit 7");
        assert!(stderr_cmd.output.contains("[stderr]"));

        let timeout_cmd = execute_tool(
            &ws,
            "run_command",
            &json::parse(r#"{"command":"sleep 5","timeout":1}"#).unwrap(),
        );
        assert!(!timeout_cmd.ok);
        assert!(timeout_cmd.summary.contains("timeout"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn git_tools_and_context_scan_work() {
        let dir = temp_workspace("git_ctx");
        fs::write(dir.join("README.md"), "# Demo\nHello colabridge\n").unwrap();
        let ws = Workspace::new(&dir).unwrap();

        let tok = execute_tool(
            &ws,
            "estimate_tokens",
            &json::parse(r#"{"text":"abcdefgh"}"#).unwrap(),
        );
        assert!(tok.ok);
        assert_eq!(tok.output, "2");

        let ctx = execute_tool(&ws, "context_scan", &json::parse("{}").unwrap());
        assert!(ctx.ok);
        assert!(ctx.output.contains("# README.md"));
        assert!(ctx.output.contains("Hello colabridge"));
        assert!(ctx.summary.contains("README.md"));

        let init = execute_tool(
            &ws,
            "run_command",
            &json::parse(r#"{"command":"git init -q"}"#).unwrap(),
        );
        assert!(init.ok);
        let st = execute_tool(&ws, "git_status", &json::parse("{}").unwrap());
        assert!(st.ok);
        assert!(st.output.contains("README.md"));

        let bad_diff = execute_tool(
            &ws,
            "git_diff",
            &json::parse(r#"{"path":"../outside"}"#).unwrap(),
        );
        assert!(!bad_diff.ok);

        let diff = execute_tool(&ws, "git_diff", &json::parse("{}").unwrap());
        assert!(diff.ok);

        let _ = fs::remove_dir_all(&dir);
    }
}
