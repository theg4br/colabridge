# colabridge

Run models on Google Colab GPUs and access them from your local machine through an
OpenAI-compatible endpoint, tunneled over SSH.

- **Colab side**: a self-contained notebook boots an SSH server and exposes it with a
  `cloudflared` quick tunnel.
- **Local side**: the `colabridge` CLI connects over SSH, installs vLLM, starts/stops
  models, forwards the API port to `localhost`, and gives you a chat REPL.

## Quickstart

1. Generate a configured notebook:

   ```bash
   colabridge notebook --output colabridge.ipynb
   ```

2. Open `colabridge.ipynb` in Google Colab (GPU runtime) and run the cells. Copy the
   `colabridge up ...` command printed at the end (it contains the tunnel host and
   password).

3. On your local machine, run the printed command, for example:

   ```bash
   colabridge up --host <random>.trycloudflare.com --password <password> --preset qwen2.5-3b
   ```

4. While `up` is running, use the endpoint from another terminal:

   ```bash
   colabridge chat
   # or
   eval "$(colabridge env)"
   export OPENAI_BASE_URL OPENAI_API_KEY
   ```

See `docs/` for architecture and feature documentation.

## Development

```bash
uv venv
uv pip install -e ".[dev]"
pytest
```
