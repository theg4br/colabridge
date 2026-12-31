"""Official Google Colab API client and cloud runtime provisioning."""

from __future__ import annotations

import json
import re
import secrets
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import httpx

from ..core.errors import ColabridgeError
from .connection import ParsedConnection, parse_connection_text
from .notebook_template import (
    CLOUD_CONNECTION_MARKER,
    DEFAULT_SSH_PORT,
    cloud_bootstrap_code,
    tailscale_bootstrap_code,
)

API_BASE_URL = "https://colaboratory.googleapis.com"
MCP_URL = f"{API_BASE_URL}/mcp"

Emit = Callable[[str], None]

_TRANSIENT_MCP_KEYWORDS = (
    "DEADLINE_EXCEEDED",
    "UNAVAILABLE",
    "RESOURCE_EXHAUSTED",
)


@dataclass(frozen=True)
class RuntimeSpec:
    """A Colab runtime specification (accelerator, variant and shape)."""

    variant: str
    accelerator: str
    shape: str
    eligible: bool = True

    def to_key(self) -> dict[str, str]:
        return {
            "variant": self.variant,
            "accelerator": self.accelerator,
            "shape": self.shape,
        }

    def matches(self, other: "RuntimeSpec") -> bool:
        return (
            self.variant.upper() == other.variant.upper()
            and self.accelerator.upper() == other.accelerator.upper()
            and self.shape.upper() == other.shape.upper()
        )

    def describe(self) -> str:
        variant = self.variant.removeprefix("VARIANT_").lower()
        shape = self.shape.removeprefix("SHAPE_").lower()
        return f"{self.accelerator} ({variant}, {shape} shape)"


@dataclass(frozen=True)
class RuntimeInfo:
    """A runtime assigned to the authenticated Google account."""

    name: str
    spec: RuntimeSpec


@dataclass(frozen=True)
class CloudConnection:
    """Result of provisioning a cloud runtime and bootstrapping its SSH tunnel."""

    connection: ParsedConnection
    runtime: RuntimeInfo
    spec: RuntimeSpec


class _MCPToolError(ColabridgeError):
    """Internal MCP error with a transient flag for retries."""

    def __init__(self, message: str, *, transient: bool = False) -> None:
        super().__init__(message)
        self.transient = transient


def _normalize_choice(value: str | None) -> str:
    return str(value or "").strip().upper()


def eligible_gpu_specs(specs: list[RuntimeSpec]) -> list[RuntimeSpec]:
    """Return eligible GPU runtime specs."""
    return [
        spec
        for spec in specs
        if spec.eligible and _normalize_choice(spec.variant) == "VARIANT_GPU"
    ]


def resolve_runtime_spec(
    specs: list[RuntimeSpec], accelerator: str | None = None
) -> RuntimeSpec:
    """Pick an eligible GPU runtime spec, preferring T4/standard by default."""
    candidates = eligible_gpu_specs(specs)
    if accelerator:
        wanted = _normalize_choice(accelerator)
        matching = [spec for spec in candidates if _normalize_choice(spec.accelerator) == wanted]
        if not matching:
            available = sorted({spec.accelerator for spec in candidates})
            hint = ", ".join(available) if available else "none"
            raise ColabridgeError(
                f"Colab GPU {accelerator!r} is not available for this Google account. "
                f"Eligible GPUs: {hint}."
            )
        candidates = matching
    if not candidates:
        raise ColabridgeError(
            "No eligible Colab GPU runtime specs were returned for this Google account. "
            "Check your Colab subscription/quotas or run 'colabridge cloud specs'."
        )

    def sort_key(spec: RuntimeSpec) -> tuple[int, int, str]:
        is_standard = 0 if _normalize_choice(spec.shape) == "SHAPE_STANDARD" else 1
        is_t4 = 0 if _normalize_choice(spec.accelerator) == "T4" else 1
        return (is_standard, is_t4, spec.accelerator)

    return sorted(candidates, key=sort_key)[0]


def _spec_from_mapping(data: Mapping[str, Any], *, eligible: bool = True) -> RuntimeSpec:
    return RuntimeSpec(
        variant=_normalize_choice(str(data.get("variant") or "VARIANT_UNSPECIFIED")),
        accelerator=_normalize_choice(str(data.get("accelerator") or "NONE")),
        shape=_normalize_choice(str(data.get("shape") or "SHAPE_UNSPECIFIED")),
        eligible=eligible,
    )


def _operation_error_text(operation: Mapping[str, Any]) -> str:
    error = operation.get("error")
    if not isinstance(error, Mapping):
        return "unknown error"
    message = str(error.get("message") or "unknown error")
    reasons: list[str] = []
    details = error.get("details")
    if isinstance(details, list):
        for detail in details:
            if isinstance(detail, Mapping):
                reason = detail.get("reason")
                if isinstance(reason, str) and reason and reason not in reasons:
                    reasons.append(reason)
    if reasons:
        message += f" ({'; '.join(reasons)})"
    return message


def _content_text(result: Mapping[str, Any]) -> str:
    content = result.get("content")
    if not isinstance(content, list):
        return ""
    texts: list[str] = []
    for item in content:
        if isinstance(item, Mapping):
            text = item.get("text")
            if isinstance(text, str):
                texts.append(text)
    return "\n".join(texts).strip()


def _jsonrpc_messages(response: httpx.Response) -> list[dict[str, Any]]:
    text = response.text.strip()
    if not text:
        return []
    content_type = response.headers.get("content-type", "").lower()
    messages: list[dict[str, Any]] = []
    if "text/event-stream" in content_type or text.startswith(("event:", "data:", "id:")):
        blocks = re.split(r"\r?\n\r?\n", text)
        for block in blocks:
            data_lines = [
                line.split(":", 1)[1].lstrip()
                for line in block.splitlines()
                if line.startswith("data:")
            ]
            if not data_lines:
                continue
            raw = "\n".join(data_lines).strip()
            if not raw:
                continue
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, list):
                messages.extend(item for item in payload if isinstance(item, dict))
            elif isinstance(payload, dict):
                messages.append(payload)
        return messages
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise _MCPToolError(f"Colab MCP returned invalid JSON: {exc}") from exc
    if isinstance(payload, list):
        messages.extend(item for item in payload if isinstance(item, dict))
    elif isinstance(payload, dict):
        messages.append(payload)
    return messages


def parse_bootstrap_output(stdout: str) -> ParsedConnection:
    """Extract and validate the Connection JSON from Colab bootstrap stdout."""
    for line in reversed((stdout or "").splitlines()):
        index = line.find(CLOUD_CONNECTION_MARKER)
        if index == -1:
            continue
        payload = line[index + len(CLOUD_CONNECTION_MARKER) :].strip()
        return parse_connection_text(payload)
    raise ColabridgeError(
        "The Colab runtime bootstrap finished without returning connection details."
    )


class ColabCloudClient:
    """Thin client for the official Colab REST API and hosted MCP endpoint."""

    def __init__(
        self,
        access_token: str,
        project_id: str,
        *,
        api_base_url: str = API_BASE_URL,
        mcp_url: str = MCP_URL,
        http_client: httpx.Client | None = None,
        timeout: float = 60.0,
    ) -> None:
        if not access_token:
            raise ColabridgeError("Missing Google access token. Run 'colabridge auth'.")
        if not project_id:
            raise ColabridgeError(
                "Missing Google Cloud project ID for the Colab API. "
                "Set COLABRIDGE_GOOGLE_PROJECT_ID or run 'colabridge auth'."
            )
        self.access_token = access_token
        self.project_id = project_id
        self._api_base_url = api_base_url.rstrip("/")
        self._mcp_url = mcp_url
        self._http = http_client
        self._timeout = timeout

    def _auth_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.access_token}",
            "x-goog-user-project": self.project_id,
        }

    def _http_request(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        params: Mapping[str, Any] | None = None,
        json_body: Any = None,
        timeout: float | None = None,
    ) -> httpx.Response:
        request_timeout = self._timeout if timeout is None else timeout
        if self._http is not None:
            return self._http.request(
                method,
                url,
                headers=headers,
                params=params,
                json=json_body,
                timeout=request_timeout,
            )
        with httpx.Client(timeout=request_timeout) as client:
            return client.request(
                method,
                url,
                headers=headers,
                params=params,
                json=json_body,
            )

    def _api_error(self, response: httpx.Response) -> ColabridgeError:
        try:
            payload = response.json()
        except ValueError:
            payload = {}
        message = ""
        if isinstance(payload, Mapping):
            error = payload.get("error")
            if isinstance(error, Mapping):
                message = str(error.get("message") or "")
            elif error:
                message = str(error)
        if not message:
            message = response.text.strip()[:500] or f"HTTP {response.status_code}"
        hint = ""
        if response.status_code == 401:
            hint = " Google credentials are missing or expired; run 'colabridge auth'."
        elif response.status_code == 403:
            hint = (
                f" Make sure the Colab API is enabled in Google Cloud project "
                f"{self.project_id!r} and that your OAuth consent screen allows this account."
            )
        return ColabridgeError(
            f"Colab API request failed ({response.status_code}): {message}.{hint}"
        )

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        json_body: Any = None,
        timeout: float | None = None,
    ) -> Any:
        url = f"{self._api_base_url}/{path.lstrip('/')}"
        try:
            response = self._http_request(
                method,
                url,
                headers=self._auth_headers(),
                params=params,
                json_body=json_body,
                timeout=timeout,
            )
        except httpx.HTTPError as exc:
            raise ColabridgeError(f"Could not reach the Colab API: {exc}") from exc
        if response.status_code >= 400:
            raise self._api_error(response)
        if not response.text.strip():
            return {}
        try:
            return response.json()
        except ValueError as exc:
            raise ColabridgeError("Colab API returned an invalid JSON response.") from exc

    def list_runtime_specs(self) -> list[RuntimeSpec]:
        payload = self._request("GET", "/v1beta/runtimespecs")
        raw_specs = payload.get("runtimeSpecs", []) if isinstance(payload, Mapping) else []
        specs: list[RuntimeSpec] = []
        if isinstance(raw_specs, list):
            for item in raw_specs:
                if not isinstance(item, Mapping):
                    continue
                key = item.get("key")
                if not isinstance(key, Mapping):
                    continue
                specs.append(_spec_from_mapping(key, eligible=bool(item.get("eligible"))))
        return specs

    def list_runtimes(self) -> list[RuntimeInfo]:
        payload = self._request("GET", "/v1beta/runtimes")
        raw_runtimes = payload.get("runtimes", []) if isinstance(payload, Mapping) else []
        runtimes: list[RuntimeInfo] = []
        if isinstance(raw_runtimes, list):
            for item in raw_runtimes:
                if not isinstance(item, Mapping):
                    continue
                name = item.get("name")
                runtime_spec = item.get("runtimeSpec")
                if not isinstance(name, str) or not name:
                    continue
                if not isinstance(runtime_spec, Mapping):
                    runtime_spec = {}
                runtimes.append(
                    RuntimeInfo(
                        name=name,
                        spec=_spec_from_mapping(runtime_spec, eligible=True),
                    )
                )
        return runtimes

    def get_runtime(self, name: str) -> RuntimeInfo:
        payload = self._request("GET", f"/v1beta/{name.lstrip('/')}")
        if not isinstance(payload, Mapping):
            raise ColabridgeError(f"Colab API returned an unexpected runtime for {name}.")
        runtime_name = payload.get("name")
        if not isinstance(runtime_name, str) or not runtime_name:
            runtime_name = name
        runtime_spec = payload.get("runtimeSpec")
        if not isinstance(runtime_spec, Mapping):
            runtime_spec = {}
        return RuntimeInfo(
            name=runtime_name,
            spec=_spec_from_mapping(runtime_spec, eligible=True),
        )

    def _wait_operation(
        self,
        operation: Mapping[str, Any],
        *,
        what: str,
        emit: Emit,
        poll_interval: float,
        timeout: float,
        sleep: Callable[[float], None],
        monotonic: Callable[[], float],
    ) -> Mapping[str, Any]:
        current: Mapping[str, Any] = operation
        if not isinstance(current.get("name"), str) or not current["name"]:
            raise ColabridgeError(f"Colab API did not return an operation for {what}.")
        started = monotonic()
        last_emit = started
        while not current.get("done"):
            now = monotonic()
            if now - started >= timeout:
                raise ColabridgeError(
                    f"Timed out after {timeout:.0f}s waiting for {what}. It may still be "
                    "starting; check 'colabridge cloud list' or retry."
                )
            sleep(max(poll_interval, 0.0))
            current = self._request("GET", f"/v1beta/{str(current['name']).lstrip('/')}")
            if not isinstance(current, Mapping):
                raise ColabridgeError(f"Colab API returned an invalid operation for {what}.")
            now = monotonic()
            if not current.get("done") and now - last_emit >= 15:
                emit(f"  Still waiting for {what}...")
                last_emit = now
        if current.get("error"):
            message = _operation_error_text(current)
            hint = ""
            error = current.get("error")
            if isinstance(error, Mapping) and error.get("code") == 9:
                hint = " Try another accelerator, reuse an existing runtime, or retry later."
            raise ColabridgeError(
                f"Could not provision {what}: {message}.{hint}".replace("..", ".")
            )
        return current

    def create_runtime(
        self,
        spec: RuntimeSpec,
        *,
        runtime_id: str | None = None,
        emit: Emit = print,
        poll_interval: float = 2.0,
        timeout: float = 600.0,
        sleep: Callable[[float], None] | None = None,
        monotonic: Callable[[], float] | None = None,
    ) -> RuntimeInfo:
        """Create a Colab runtime and wait for it to become ready."""
        chosen_id = runtime_id or f"colabridge-{uuid.uuid4().hex[:12]}"
        request_id = str(uuid.uuid4())
        emit(f"Creating Colab runtime ({spec.describe()})...")
        operation = self._request(
            "POST",
            "/v1beta/runtimes",
            params={"requestId": request_id, "runtimeId": chosen_id},
            json_body={"runtimeSpec": spec.to_key()},
        )
        if not isinstance(operation, Mapping):
            raise ColabridgeError("Colab API returned an invalid create-runtime response.")
        done = self._wait_operation(
            operation,
            what=f"Colab runtime ({spec.describe()})",
            emit=emit,
            poll_interval=poll_interval,
            timeout=timeout,
            sleep=sleep or time.sleep,
            monotonic=monotonic or time.monotonic,
        )
        response = done.get("response")
        runtime_name = f"runtimes/{chosen_id}"
        if isinstance(response, Mapping):
            candidate = response.get("name")
            if isinstance(candidate, str) and candidate.startswith("runtimes/"):
                runtime_name = candidate
        runtime = self.get_runtime(runtime_name)
        if _normalize_choice(runtime.spec.variant) == "VARIANT_UNSPECIFIED":
            runtime = RuntimeInfo(name=runtime.name, spec=spec)
        return runtime

    def delete_runtime(self, name: str, *, allow_missing: bool = True) -> None:
        result = self._request(
            "DELETE",
            f"/v1beta/{name.lstrip('/')}",
            params={"allowMissing": "true" if allow_missing else "false"},
        )
        if (
            isinstance(result, Mapping)
            and isinstance(result.get("name"), str)
            and result.get("done") is False
        ):
            self._wait_operation(
                result,
                what=f"deletion of {name}",
                emit=lambda line: None,
                poll_interval=2.0,
                timeout=120.0,
                sleep=time.sleep,
                monotonic=time.monotonic,
            )

    def _mcp_tool(
        self, tool: str, arguments: Mapping[str, Any], *, timeout: float
    ) -> dict[str, Any]:
        payload = {
            "jsonrpc": "2.0",
            "id": secrets.randbelow(1_000_000_000) + 1,
            "method": "tools/call",
            "params": {"name": tool, "arguments": dict(arguments)},
        }
        headers = {
            **self._auth_headers(),
            "content-type": "application/json",
            "accept": "application/json, text/event-stream",
        }
        try:
            response = self._http_request(
                "POST",
                self._mcp_url,
                headers=headers,
                json_body=payload,
                timeout=timeout,
            )
        except httpx.TimeoutException as exc:
            raise _MCPToolError(
                f"Colab MCP request '{tool}' timed out: {exc}", transient=True
            ) from exc
        except httpx.HTTPError as exc:
            raise _MCPToolError(
                f"Could not reach the Colab MCP endpoint: {exc}", transient=True
            ) from exc

        if response.status_code >= 400:
            try:
                error_payload = response.json()
            except ValueError:
                raise self._api_error(response) from None
            if not isinstance(error_payload, dict) or not error_payload.get("jsonrpc"):
                raise self._api_error(response)

        messages = _jsonrpc_messages(response)
        selected: dict[str, Any] | None = None
        for message in messages:
            if "result" in message or "error" in message:
                selected = message
        if selected is None:
            if response.status_code >= 400:
                raise self._api_error(response)
            raise _MCPToolError(
                f"Colab MCP returned no response for '{tool}': {response.text[:300]}"
            )
        if "error" in selected:
            error = selected.get("error")
            if isinstance(error, Mapping):
                text = str(error.get("message") or error)
                code = error.get("code")
                if code is not None:
                    text = f"{text} (code {code})"
            else:
                text = str(error)
            raise _MCPToolError(
                f"Colab MCP error calling '{tool}': {text}",
                transient=any(keyword in text for keyword in _TRANSIENT_MCP_KEYWORDS),
            )
        result = selected.get("result")
        if not isinstance(result, Mapping):
            raise _MCPToolError(f"Colab MCP returned an invalid result for '{tool}'.")
        if result.get("isError"):
            text = _content_text(result) or json.dumps(result)[:500]
            transient = any(keyword in text for keyword in _TRANSIENT_MCP_KEYWORDS)
            hint = ""
            if response.status_code == 401:
                hint = " Run 'colabridge auth' to sign in again."
            elif response.status_code == 403:
                hint = (
                    f" Make sure the Colab API is enabled in Google Cloud project "
                    f"{self.project_id!r} and that your OAuth consent screen allows "
                    f"this account."
                )
            raise _MCPToolError(
                f"Colab MCP tool '{tool}' failed: {text}{hint}", transient=transient
            )
        structured = result.get("structuredContent")
        if structured is None:
            structured = result.get("structured_content")
        if isinstance(structured, Mapping):
            return dict(structured)
        if isinstance(structured, str):
            try:
                parsed = json.loads(structured)
            except json.JSONDecodeError as exc:
                raise _MCPToolError(
                    f"Colab MCP returned invalid structured content for '{tool}'."
                ) from exc
            if isinstance(parsed, Mapping):
                return dict(parsed)
        text = _content_text(result)
        if text:
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                return {"text": text}
            if isinstance(parsed, Mapping):
                return dict(parsed)
        return {}

    def create_session(self, runtime_name: str, session_id: str) -> str:
        result = self._mcp_tool(
            "create_session",
            {"parent": runtime_name, "sessionId": session_id},
            timeout=self._timeout,
        )
        name = result.get("name")
        if not isinstance(name, str) or not name:
            raise ColabridgeError("Colab MCP did not return a session name.")
        return name

    def delete_session(self, session_name: str) -> None:
        self._mcp_tool("delete_session", {"name": session_name}, timeout=self._timeout)

    def execute_python(
        self,
        runtime_name: str,
        code: str,
        *,
        emit: Emit = print,
        timeout: float = 650.0,
        max_attempts: int = 3,
        sleep: Callable[[float], None] | None = None,
    ) -> dict[str, Any]:
        """Run Python in a fresh runtime session via MCP and close the session."""
        sleeper = sleep or time.sleep
        session_id = f"colabridge-bootstrap-{uuid.uuid4().hex[:12]}"
        session_name = self.create_session(runtime_name, session_id)
        execution_id = str(uuid.uuid4())
        result: dict[str, Any] | None = None
        try:
            for attempt in range(1, max(1, max_attempts) + 1):
                try:
                    result = self._mcp_tool(
                        "execute_code",
                        {
                            "session": session_name,
                            "code": code,
                            "executionId": execution_id,
                        },
                        timeout=timeout,
                    )
                    break
                except _MCPToolError as exc:
                    if not exc.transient or attempt >= max(1, max_attempts):
                        if exc.transient:
                            raise ColabridgeError(
                                f"Colab code execution did not finish: {exc}"
                            ) from exc
                        raise
                    emit(f"  Colab execution interrupted ({exc}); reattaching...")
                    sleeper(min(2 * attempt, 10))
            if result is None:
                raise ColabridgeError("Colab code execution returned no result.")
            execution_error = result.get("executionError")
            if isinstance(execution_error, Mapping):
                name = str(execution_error.get("name") or "Error")
                value = str(execution_error.get("value") or "").strip()
                summary = f"{name}: {value}" if value else name
                traceback = execution_error.get("traceback")
                details = ""
                if isinstance(traceback, list) and traceback:
                    details = "\n" + "\n".join(str(line) for line in traceback)
                raise ColabridgeError(f"Colab bootstrap code failed: {summary}{details}")
            return result
        finally:
            try:
                self.delete_session(session_name)
            except Exception:  # noqa: BLE001 - best-effort cleanup must not mask errors
                pass


def ensure_cloud_connection(
    client: ColabCloudClient,
    *,
    spec: RuntimeSpec | None = None,
    accelerator: str | None = None,
    ssh_port: int = DEFAULT_SSH_PORT,
    transport: str = "cloudflared",
    tailscale_authkey: str | None = None,
    reuse: bool = True,
    emit: Emit = print,
    poll_interval: float = 2.0,
    timeout: float = 600.0,
    execute_timeout: float = 650.0,
) -> CloudConnection:
    """Reuse/create a Colab GPU runtime and bootstrap SSH transport on it."""
    mode = transport.strip().lower()
    if mode not in ("cloudflared", "tailscale"):
        raise ColabridgeError(
            f"Unsupported transport {transport!r}. Choose 'cloudflared' or 'tailscale'."
        )
    if mode == "tailscale" and not (tailscale_authkey and tailscale_authkey.strip()):
        raise ColabridgeError(
            "Tailscale transport requires an auth key. Pass --tailscale-authkey or set "
            "COLABRIDGE_TAILSCALE_AUTHKEY."
        )
    if spec is None:
        spec = resolve_runtime_spec(client.list_runtime_specs(), accelerator)
    emit(f"Colab runtime spec: {spec.describe()}")

    runtime: RuntimeInfo | None = None
    created = False
    if reuse:
        for candidate in client.list_runtimes():
            if candidate.spec.matches(spec):
                runtime = candidate
                break
    if runtime is not None:
        emit(f"Reusing Colab runtime {runtime.name} ({runtime.spec.describe()})")
    else:
        runtime = client.create_runtime(
            spec, emit=emit, poll_interval=poll_interval, timeout=timeout
        )
        created = True
        emit(f"Colab runtime ready: {runtime.name}")

    try:
        if mode == "tailscale":
            assert tailscale_authkey is not None
            node_name = runtime.name.rsplit("/", 1)[-1]
            emit("Bootstrapping SSH + Tailscale on the Colab runtime (can take a minute)...")
            bootstrap = tailscale_bootstrap_code(
                tailscale_authkey.strip(), ssh_port=ssh_port, hostname=node_name
            )
        else:
            emit("Bootstrapping SSH + cloudflared on the Colab runtime (can take a minute)...")
            bootstrap = cloud_bootstrap_code(ssh_port)
        result = client.execute_python(
            runtime.name,
            bootstrap,
            emit=emit,
            timeout=execute_timeout,
        )
        connection = parse_bootstrap_output(str(result.get("stdout") or ""))
    except Exception:
        if created:
            try:
                client.delete_runtime(runtime.name, allow_missing=True)
                emit(f"Deleted Colab runtime {runtime.name} after failure to save quota.")
            except Exception:  # noqa: BLE001 - best-effort cleanup must not mask original error
                pass
        raise
    emit(f"Colab SSH ready ({mode}): {connection.host}")
    return CloudConnection(connection=connection, runtime=runtime, spec=runtime.spec)
