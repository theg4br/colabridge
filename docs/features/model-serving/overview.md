# Model Serving Feature (vLLM)

## Purpose

Install and manage a vLLM OpenAI-compatible server on the Colab VM, driven entirely over
SSH by the local CLI.

## Remote layout

Everything lives in `/content/colabridge`:

| File | Purpose |
| --- | --- |
| `vllm.pid` | PID of the running `vllm serve` process |
| `vllm.log` | Combined stdout/stderr of the server (truncated on each start) |
| `server.json` | Metadata of the running server: `model`, `api_key`, `port`, `max_model_len`, `served_model_name` |

## Installation

- Check: `python3 -c "import vllm; print(vllm.__version__)"`.
- Install/upgrade: `python3 -m pip install --disable-pip-version-check -U vllm`
  (streamed to the local console; can take several minutes).
- Performed automatically by `up` when vLLM is missing (or with `--upgrade-vllm`), and
  standalone via `colabridge install [--upgrade]`.

## Starting a server

Shell script executed over SSH:

- Ensures `/content/colabridge` exists and prepends standard bins to `PATH`.
- Exports `HF_TOKEN` when provided.
- Runs detached: `nohup vllm serve <model> --host 127.0.0.1 --port <port> --api-key <key>
  [--max-model-len N] [--gpu-memory-utilization G] [--dtype D] [extra args...]
  > vllm.log 2>&1 < /dev/null &`.
- Writes `$!` to `vllm.pid`, writes `server.json` (base64-decoded to avoid shell quoting
  issues), and echoes the PID.
- Binds to loopback only (`127.0.0.1`); reachability is exclusively through SSH port
  forwarding.

## Reuse, restart, stop

- `up` reads `server.json` and checks the PID with `kill -0`.
- If a server is running with the same model, port, and API key (existing key is reused
  when `--api-key` was not explicitly provided), it is reused without restarting.
- Otherwise the old process is stopped (SIGTERM, wait up to 15 s, then SIGKILL) and a new
  one is started. `--restart` forces a restart.
- `colabridge stop` runs the stop script and clears local session state.
- `colabridge logs --lines N` prints the tail of `vllm.log`.

## Health and startup wait

- After the local port forward is up, `up` polls `GET /health` through
  `http://127.0.0.1:<local_port>/health` until HTTP 200.
- Every few polls it checks the remote PID is alive; if the process exited, the last log
  lines are printed and the command fails fast.
- Periodically prints the latest non-empty remote log line as progress (model downloads
  can be long).
- On timeout (`--startup-timeout`, default 1200 s) it prints log lines and fails.

## Presets

| Preset | Model | Max model len | Target GPU |
| --- | --- | --- | --- |
| `smollm2-1.7b` | `HuggingFaceTB/SmolLM2-1.7B-Instruct` | 4096 | T4 16GB |
| `qwen2.5-1.5b` | `Qwen/Qwen2.5-1.5B-Instruct` | 8192 | T4 16GB |
| `qwen2.5-3b` (default) | `Qwen/Qwen2.5-3B-Instruct` | 8192 | T4 16GB |
| `deepseek-r1-1.5b` | `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` | 8192 | T4 16GB |
| `qwen2.5-7b` | `Qwen/Qwen2.5-7B-Instruct` | 8192 | L4 24GB / A100 |

- `--model` accepts any HuggingFace model ID; `--preset` selects a curated entry.
- Default when neither is given: `qwen2.5-3b`.
- Default `--max-model-len` when unspecified: 4096 (presets override).
- Default `--gpu-memory-utilization`: 0.9; `--dtype` and repeatable `--vllm-arg` pass
  through additional vLLM engine flags (e.g. `--enforce-eager`).
- `--hf-token` (or `HF_TOKEN`) is exported for gated models.
- `--served-model-name NAME` overrides the model name reported by vLLM and stored in
  `server.json`, session state, and `colabridge env` (`COLABRIDGE_MODEL`).
