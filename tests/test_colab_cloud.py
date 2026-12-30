from __future__ import annotations

import json
import uuid
from typing import Any
from urllib.parse import parse_qs

import httpx
import pytest

from colabridge.cloud import colab_cloud
from colabridge.cloud.colab_cloud import (
    CloudConnection,
    ColabCloudClient,
    RuntimeInfo,
    RuntimeSpec,
    _MCPToolError,
    eligible_gpu_specs,
    ensure_cloud_connection,
    parse_bootstrap_output,
    resolve_runtime_spec,
)
from colabridge.cloud.notebook_template import CLOUD_CONNECTION_MARKER, cloud_bootstrap_code
from colabridge.core.errors import ColabridgeError

T4 = RuntimeSpec("VARIANT_GPU", "T4", "SHAPE_STANDARD", True)
T4_HIGHMEM = RuntimeSpec("VARIANT_GPU", "T4", "SHAPE_HIGHMEM", True)
L4 = RuntimeSpec("VARIANT_GPU", "L4", "SHAPE_STANDARD", True)
A100 = RuntimeSpec("VARIANT_GPU", "A100", "SHAPE_STANDARD", True)
CPU = RuntimeSpec("VARIANT_CPU", "NONE", "SHAPE_STANDARD", True)
INELIGIBLE = RuntimeSpec("VARIANT_GPU", "A100", "SHAPE_STANDARD", False)


def _client(
    handler: Any, *, access_token: str = "token-1", project_id: str = "proj-1"
) -> tuple[ColabCloudClient, httpx.Client]:
    http = httpx.Client(transport=httpx.MockTransport(handler))
    return (
        ColabCloudClient(access_token, project_id, http_client=http, timeout=5.0),
        http,
    )


def _connection_json(**overrides: Any) -> str:
    data = {
        "host": "https://cloud.trycloudflare.com",
        "user": "root",
        "password": "cloud-pw",
        "ssh_port": 2222,
    }
    data.update(overrides)
    return json.dumps(data)


def test_runtime_spec_helpers_and_matching() -> None:
    assert T4.to_key() == {
        "variant": "VARIANT_GPU",
        "accelerator": "T4",
        "shape": "SHAPE_STANDARD",
    }
    assert T4.describe() == "T4 (gpu, standard shape)"
    assert T4.matches(
        RuntimeSpec("variant_gpu", "t4", "shape_standard", True)
    )
    assert not T4.matches(L4)


def test_eligible_gpu_specs_filters_variant_and_eligibility() -> None:
    specs = [CPU, T4, INELIGIBLE, T4_HIGHMEM, L4]
    assert eligible_gpu_specs(specs) == [T4, T4_HIGHMEM, L4]


def test_resolve_runtime_spec_defaults_to_t4_standard() -> None:
    specs = [CPU, L4, T4_HIGHMEM, T4]
    assert resolve_runtime_spec(specs) == T4
    assert resolve_runtime_spec(specs, " l4 ") == L4
    assert resolve_runtime_spec([CPU, T4_HIGHMEM, L4]) == L4


def test_resolve_runtime_spec_errors_are_actionable() -> None:
    with pytest.raises(ColabridgeError, match="Colab GPU 'A100' is not available") as exc:
        resolve_runtime_spec([T4, L4], "A100")
    assert "Eligible GPUs: L4, T4" in str(exc.value)

    with pytest.raises(ColabridgeError, match="No eligible Colab GPU runtime specs"):
        resolve_runtime_spec([CPU, INELIGIBLE])

    with pytest.raises(ColabridgeError, match="Colab GPU 'A100' is not available"):
        resolve_runtime_spec([CPU], "A100")


def test_parse_bootstrap_output_extracts_marker_line() -> None:
    stdout = (
        "Installing openssh-server...\n"
        "Downloading cloudflared...\n"
        f"{CLOUD_CONNECTION_MARKER}{_connection_json()}\n"
    )
    connection = parse_bootstrap_output(stdout)
    assert connection.host == "cloud.trycloudflare.com"
    assert connection.password == "cloud-pw"


def test_parse_bootstrap_output_requires_marker() -> None:
    with pytest.raises(ColabridgeError, match="without returning connection details"):
        parse_bootstrap_output("some logs\nno connection here\n")


def test_cloud_bootstrap_code_compiles_and_uses_marker() -> None:
    code = cloud_bootstrap_code(2225)
    compile(code, "<cloud-bootstrap>", "exec")
    assert "SSH_PORT = 2225" in code
    assert "ensure_openssh()" in code
    assert "start_sshd(SSH_PORT, SSH_PASSWORD)" in code
    assert "start_tunnel(SSH_PORT)" in code
    assert f'print("{CLOUD_CONNECTION_MARKER}" + json.dumps(connection))' in code
    assert "start_new_session=True" in code


def test_list_runtime_specs_sends_auth_and_quota_project_headers() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "runtimeSpecs": [
                    {
                        "key": {
                            "variant": "VARIANT_GPU",
                            "accelerator": "T4",
                            "shape": "SHAPE_STANDARD",
                        },
                        "eligible": True,
                    },
                    {
                        "key": {
                            "variant": "VARIANT_GPU",
                            "accelerator": "A100",
                            "shape": "SHAPE_HIGHMEM",
                        },
                        "eligible": False,
                    },
                    {"key": "malformed"},
                    "not-a-mapping",
                ]
            },
        )

    client, http = _client(handler)
    with http:
        specs = client.list_runtime_specs()
    assert seen[0].method == "GET"
    assert seen[0].url.path == "/v1beta/runtimespecs"
    assert seen[0].headers["authorization"] == "Bearer token-1"
    assert seen[0].headers["x-goog-user-project"] == "proj-1"
    assert specs == [T4, RuntimeSpec("VARIANT_GPU", "A100", "SHAPE_HIGHMEM", False)]


def test_list_runtimes_and_get_runtime_parse_resources() -> None:
    requested_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_paths.append(request.url.path)
        if request.url.path == "/v1beta/runtimes":
            return httpx.Response(
                200,
                json={
                    "runtimes": [
                        {
                            "name": "runtimes/rt-1",
                            "runtimeSpec": {
                                "variant": "VARIANT_GPU",
                                "accelerator": "L4",
                                "shape": "SHAPE_STANDARD",
                            },
                        },
                        {"runtimeSpec": {}},
                        "bad",
                    ]
                },
            )
        if request.url.path == "/v1beta/runtimes/rt-2":
            return httpx.Response(
                200,
                json={
                    "runtimeSpec": {
                        "variant": "VARIANT_GPU",
                        "accelerator": "T4",
                        "shape": "SHAPE_STANDARD",
                    }
                },
            )
        return httpx.Response(404, json={"error": {"message": "missing"}})

    client, http = _client(handler)
    with http:
        runtimes = client.list_runtimes()
        fetched = client.get_runtime("runtimes/rt-2")
    assert runtimes == [RuntimeInfo("runtimes/rt-1", L4)]
    assert fetched.name == "runtimes/rt-2"
    assert fetched.spec == T4
    assert requested_paths == ["/v1beta/runtimes", "/v1beta/runtimes/rt-2"]


def test_get_runtime_rejects_malformed_response() -> None:
    client, http = _client(lambda request: httpx.Response(200, json=[]))
    with http:
        with pytest.raises(ColabridgeError, match="unexpected runtime"):
            client.get_runtime("runtimes/rt-1")


@pytest.mark.parametrize(
    ("status", "payload", "match"),
    [
        (401, {"error": {"message": "bad token"}}, "run 'colabridge auth'"),
        (
            403,
            {"error": {"message": "API disabled"}},
            "Colab API is enabled in Google Cloud project 'proj-1'",
        ),
        (500, {"error": {"message": "server exploded"}}, "server exploded"),
        (502, None, "HTTP 502"),
    ],
)
def test_api_errors_include_status_message_and_hints(
    status: int, payload: Any, match: str
) -> None:
    if payload is None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(status)
    else:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(status, json=payload)

    client, http = _client(handler)
    with http:
        with pytest.raises(ColabridgeError, match=match):
            client.list_runtime_specs()


def test_api_network_errors_are_wrapped() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline", request=request)

    client, http = _client(handler)
    with http:
        with pytest.raises(ColabridgeError, match="Could not reach the Colab API"):
            client.list_runtime_specs()


def test_create_runtime_posts_spec_polls_operation_and_fetches_runtime() -> None:
    calls: list[tuple[str, str, dict[str, list[str]], Any]] = []
    poll_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal poll_count
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        calls.append(
            (
                request.method,
                request.url.path,
                parse_qs(request.url.query.decode("utf-8")),
                body,
            )
        )
        if request.method == "POST":
            return httpx.Response(
                200, json={"name": "operations/op-1", "done": False}
            )
        if request.url.path == "/v1beta/operations/op-1":
            poll_count += 1
            if poll_count == 1:
                return httpx.Response(
                    200, json={"name": "operations/op-1", "done": False}
                )
            return httpx.Response(
                200,
                json={
                    "name": "operations/op-1",
                    "done": True,
                    "response": {"name": "runtimes/actual-name"},
                },
            )
        if request.url.path == "/v1beta/runtimes/actual-name":
            return httpx.Response(
                200,
                json={"name": "runtimes/actual-name", "runtimeSpec": {}},
            )
        raise AssertionError(f"unexpected request {request.method} {request.url}")

    lines: list[str] = []
    client, http = _client(handler)
    with http:
        runtime = client.create_runtime(
            T4,
            runtime_id="colabridge-test",
            emit=lines.append,
            poll_interval=0.0,
            timeout=60.0,
            sleep=lambda seconds: None,
        )

    assert runtime == RuntimeInfo("runtimes/actual-name", T4)
    assert calls[0][0] == "POST"
    assert calls[0][1] == "/v1beta/runtimes"
    assert calls[0][3] == {"runtimeSpec": T4.to_key()}
    assert calls[0][2]["runtimeId"] == ["colabridge-test"]
    request_id = calls[0][2]["requestId"][0]
    assert str(uuid.UUID(request_id)) == request_id
    assert calls[1][1] == "/v1beta/operations/op-1"
    assert calls[2][1] == "/v1beta/operations/op-1"
    assert calls[3][1] == "/v1beta/runtimes/actual-name"
    assert any("Creating Colab runtime" in line for line in lines)


def test_create_runtime_uses_requested_spec_when_response_omits_it() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"name": "operations/op", "done": True})
        return httpx.Response(
            200, json={"name": "runtimes/rt-1", "runtimeSpec": {}}
        )

    client, http = _client(handler)
    with http:
        runtime = client.create_runtime(
            L4, emit=lambda line: None, sleep=lambda seconds: None
        )
    assert runtime.name == "runtimes/rt-1"
    assert runtime.spec == L4


def test_create_runtime_reports_operation_failure_with_hint() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"name": "operations/op", "done": False})
        return httpx.Response(
            200,
            json={
                "name": "operations/op",
                "done": True,
                "error": {
                    "code": 9,
                    "message": "No capacity for accelerator",
                    "details": [{"reason": "CAPACITY_EXHAUSTED"}],
                },
            },
        )

    client, http = _client(handler)
    with http:
        with pytest.raises(
            ColabridgeError,
            match=r"No capacity for accelerator \(CAPACITY_EXHAUSTED\)",
        ) as exc:
            client.create_runtime(
                T4,
                emit=lambda line: None,
                poll_interval=0.0,
                timeout=60.0,
                sleep=lambda seconds: None,
            )
    assert "Try another accelerator" in str(exc.value)


def test_create_runtime_times_out_with_actionable_message() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"name": "operations/op", "done": False})

    ticks = iter([0.0, 5.0, 5.0, 100.0])
    sleeps: list[float] = []

    def fake_monotonic() -> float:
        return next(ticks)

    client, http = _client(handler)
    with http:
        with pytest.raises(ColabridgeError, match="Timed out after 10s") as exc:
            client.create_runtime(
                T4,
                emit=lambda line: None,
                poll_interval=3.0,
                timeout=10.0,
                sleep=sleeps.append,
                monotonic=fake_monotonic,
            )
    assert "colabridge cloud list" in str(exc.value)
    assert sleeps == [3.0]


def test_create_runtime_rejects_missing_operation_name() -> None:
    client, http = _client(
        lambda request: httpx.Response(200, json={"done": False})
    )
    with http:
        with pytest.raises(ColabridgeError, match="did not return an operation"):
            client.create_runtime(
                T4, emit=lambda line: None, sleep=lambda seconds: None
            )


def test_delete_runtime_sends_allow_missing() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={})

    client, http = _client(handler)
    with http:
        client.delete_runtime("runtimes/rt-1")
    assert seen[0].method == "DELETE"
    assert seen[0].url.path == "/v1beta/runtimes/rt-1"
    assert seen[0].url.params["allowMissing"] == "true"


def test_mcp_create_session_and_sse_parsing() -> None:
    seen: list[tuple[httpx.Request, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        seen.append((request, payload))
        name = payload["params"]["name"]
        if name == "create_session":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {
                        "content": [{"type": "text", "text": '{"name": "ignored"}'}],
                        "structuredContent": {
                            "name": "runtimes/rt-1/sessions/sess-1"
                        },
                    },
                },
            )
        if name == "delete_session":
            return httpx.Response(
                200,
                content=(
                    "event: message\n"
                    'data: {"jsonrpc":"2.0","method":"notifications/progress"}\n'
                    "\n"
                    "event: message\n"
                    'data: {"jsonrpc":"2.0","id":7,"result":{"content":[]}}\n'
                    "\n"
                ),
                headers={"content-type": "text/event-stream"},
            )
        raise AssertionError(name)

    client, http = _client(handler)
    with http:
        session = client.create_session("runtimes/rt-1", "sess-1")
        client.delete_session(session)

    assert session == "runtimes/rt-1/sessions/sess-1"
    request, payload = seen[0]
    assert request.method == "POST"
    assert str(request.url) == colab_cloud.MCP_URL
    assert request.headers["authorization"] == "Bearer token-1"
    assert request.headers["x-goog-user-project"] == "proj-1"
    assert request.headers["accept"] == "application/json, text/event-stream"
    assert payload["method"] == "tools/call"
    assert payload["params"] == {
        "name": "create_session",
        "arguments": {"parent": "runtimes/rt-1", "sessionId": "sess-1"},
    }
    assert seen[1][1]["params"] == {
        "name": "delete_session",
        "arguments": {"name": "runtimes/rt-1/sessions/sess-1"},
    }


def test_mcp_tool_parses_snake_case_structured_content() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "result": {
                    "content": [{"type": "text", "text": "ignored"}],
                    "structured_content": {"stdout": "from-snake"},
                },
            },
        )

    client, http = _client(handler)
    with http:
        result = client._mcp_tool("execute_code", {"code": "x"}, timeout=5.0)
    assert result == {"stdout": "from-snake"}


def test_mcp_tool_falls_back_to_text_json_and_plain_text() -> None:
    responses = [
        httpx.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "result": {
                    "content": [{"type": "text", "text": '{"name": "from-text-json"}'}]
                },
            },
        ),
        httpx.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "result": {"content": [{"type": "text", "text": "plain message"}]},
            },
        ),
        httpx.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "result": {"content": [], "structuredContent": "{bad"},
            },
        ),
    ]
    client, http = _client(lambda request: responses.pop(0))
    with http:
        assert client._mcp_tool("x", {}, timeout=5.0) == {"name": "from-text-json"}
        assert client._mcp_tool("x", {}, timeout=5.0) == {"text": "plain message"}
        with pytest.raises(ColabridgeError, match="invalid structured content"):
            client._mcp_tool("x", {}, timeout=5.0)


def test_mcp_tool_errors_and_transient_classification() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        arguments = payload["params"]["arguments"]
        if arguments.get("mode") == "iserror":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {
                        "isError": True,
                        "content": [{"type": "text", "text": "UNAVAILABLE: retry"}],
                    },
                },
            )
        if arguments.get("mode") == "jsonrpc":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "error": {"code": -32602, "message": "Invalid params"},
                },
            )
        if arguments.get("mode") == "http403":
            return httpx.Response(
                403,
                json={"error": {"code": 403, "message": "API not enabled"}},
            )
        if arguments.get("mode") == "iserror401":
            return httpx.Response(
                401,
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {
                        "isError": True,
                        "content": [{"type": "text", "text": "credentials required"}],
                    },
                },
            )
        if arguments.get("mode") == "badjson":
            return httpx.Response(200, text="not json")
        if arguments.get("mode") == "noresponse":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "method": "notifications/progress",
                    "params": {},
                },
            )
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": payload["id"], "result": {}})

    client, http = _client(handler)
    with http:
        with pytest.raises(_MCPToolError, match="UNAVAILABLE: retry") as exc:
            client._mcp_tool("x", {"mode": "iserror"}, timeout=5.0)
        assert exc.value.transient is True

        with pytest.raises(ColabridgeError, match=r"Invalid params \(code -32602\)"):
            client._mcp_tool("x", {"mode": "jsonrpc"}, timeout=5.0)

        with pytest.raises(ColabridgeError, match="Colab API is enabled") as exc2:
            client._mcp_tool("x", {"mode": "http403"}, timeout=5.0)
        assert "API not enabled" in str(exc2.value)

        with pytest.raises(ColabridgeError, match="Run 'colabridge auth'") as exc3:
            client._mcp_tool("x", {"mode": "iserror401"}, timeout=5.0)
        assert "credentials required" in str(exc3.value)

        with pytest.raises(ColabridgeError, match="invalid JSON"):
            client._mcp_tool("x", {"mode": "badjson"}, timeout=5.0)

        with pytest.raises(ColabridgeError, match="returned no response"):
            client._mcp_tool("x", {"mode": "noresponse"}, timeout=5.0)


def test_mcp_tool_wraps_network_timeout_and_no_session_name() -> None:
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    client, http = _client(timeout_handler)
    with http:
        with pytest.raises(_MCPToolError, match="timed out") as exc:
            client._mcp_tool("execute_code", {}, timeout=5.0)
        assert exc.value.transient is True

    def missing_name_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": payload["id"],
                "result": {"structuredContent": {}},
            },
        )

    client2, http2 = _client(
        lambda request: httpx.Response(500, text="oops")
    )
    with http2:
        with pytest.raises(ColabridgeError, match=r"request failed \(500\)") as exc:
            client2.create_session("runtimes/rt", "sess")
        assert "oops" in str(exc.value)

    client3, http3 = _client(missing_name_handler)
    with http3:
        with pytest.raises(ColabridgeError, match="did not return a session name"):
            client3.create_session("runtimes/rt", "sess")


def test_execute_python_creates_session_runs_code_and_cleans_up() -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        tool = payload["params"]["name"]
        arguments = payload["params"]["arguments"]
        calls.append((tool, arguments))
        if tool == "create_session":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {
                        "structuredContent": {
                            "name": "runtimes/rt-1/sessions/colabridge-bootstrap-x"
                        }
                    },
                },
            )
        if tool == "execute_code":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {
                        "structuredContent": {
                            "stdout": "hello\n",
                            "stderr": "",
                            "session": arguments["session"],
                        }
                    },
                },
            )
        if tool == "delete_session":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {"structuredContent": {}},
                },
            )
        raise AssertionError(tool)

    client, http = _client(handler)
    with http:
        result = client.execute_python(
            "runtimes/rt-1", "print('hello')", emit=lambda line: None
        )

    assert result["stdout"] == "hello\n"
    assert [tool for tool, _ in calls] == [
        "create_session",
        "execute_code",
        "delete_session",
    ]
    assert calls[0][1]["parent"] == "runtimes/rt-1"
    assert calls[0][1]["sessionId"].startswith("colabridge-bootstrap-")
    execute_args = calls[1][1]
    assert execute_args["session"] == "runtimes/rt-1/sessions/colabridge-bootstrap-x"
    assert execute_args["code"] == "print('hello')"
    assert str(uuid.UUID(execute_args["executionId"])) == execute_args["executionId"]
    assert calls[2][1] == {
        "name": "runtimes/rt-1/sessions/colabridge-bootstrap-x"
    }


def test_execute_python_retries_transient_error_with_same_execution_id() -> None:
    attempts: list[dict[str, Any]] = []
    sleeps: list[float] = []
    deleted: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        tool = payload["params"]["name"]
        arguments = payload["params"]["arguments"]
        if tool == "create_session":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {"structuredContent": {"name": "runtimes/rt/sessions/s1"}},
                },
            )
        if tool == "execute_code":
            attempts.append(arguments)
            if len(attempts) == 1:
                return httpx.Response(
                    200,
                    json={
                        "jsonrpc": "2.0",
                        "id": payload["id"],
                        "result": {
                            "isError": True,
                            "content": [
                                {"type": "text", "text": "DEADLINE_EXCEEDED: running"}
                            ],
                        },
                    },
                )
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {"structuredContent": {"stdout": "done"}},
                },
            )
        if tool == "delete_session":
            deleted.append(arguments)
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {"structuredContent": {}},
                },
            )
        raise AssertionError(tool)

    lines: list[str] = []
    client, http = _client(handler)
    with http:
        result = client.execute_python(
            "runtimes/rt",
            "code",
            emit=lines.append,
            max_attempts=3,
            sleep=sleeps.append,
        )

    assert result == {"stdout": "done"}
    assert len(attempts) == 2
    assert attempts[0]["session"] == attempts[1]["session"]
    assert attempts[0]["executionId"] == attempts[1]["executionId"]
    assert sleeps == [2]
    assert any("reattaching" in line for line in lines)
    assert len(deleted) == 1


def test_execute_python_reports_execution_error_and_cleanup_failure() -> None:
    deleted = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal deleted
        payload = json.loads(request.content.decode("utf-8"))
        tool = payload["params"]["name"]
        if tool == "create_session":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {"structuredContent": {"name": "runtimes/rt/sessions/s1"}},
                },
            )
        if tool == "execute_code":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {
                        "structuredContent": {
                            "executionError": {
                                "name": "RuntimeError",
                                "value": "sshd failed",
                                "traceback": ["Traceback:", "line 2"],
                            }
                        }
                    },
                },
            )
        if tool == "delete_session":
            deleted += 1
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {"structuredContent": {}},
                },
            )
        raise AssertionError(tool)

    client, http = _client(handler)
    with http:
        with pytest.raises(ColabridgeError, match="RuntimeError: sshd failed") as exc:
            client.execute_python("runtimes/rt", "code", emit=lambda line: None)
    assert "line 2" in str(exc.value)
    assert deleted == 1


def test_execute_python_does_not_retry_non_transient_and_ignores_cleanup_failure() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        payload = json.loads(request.content.decode("utf-8"))
        tool = payload["params"]["name"]
        if tool == "create_session":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {"structuredContent": {"name": "runtimes/rt/sessions/s1"}},
                },
            )
        if tool == "execute_code":
            attempts += 1
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {
                        "isError": True,
                        "content": [{"type": "text", "text": "ABORTED: kernel died"}],
                    },
                },
            )
        if tool == "delete_session":
            return httpx.Response(500, text="cleanup failed")
        raise AssertionError(tool)

    client, http = _client(handler)
    with http:
        with pytest.raises(ColabridgeError, match="kernel died"):
            client.execute_python(
                "runtimes/rt", "code", emit=lambda line: None, sleep=lambda s: None
            )
    assert attempts == 1

    def delete_fails_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        tool = payload["params"]["name"]
        if tool == "create_session":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {"structuredContent": {"name": "runtimes/rt/sessions/s1"}},
                },
            )
        if tool == "execute_code":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {"structuredContent": {"stdout": "ok"}},
                },
            )
        return httpx.Response(500, text="cleanup failed")

    client2, http2 = _client(delete_fails_handler)
    with http2:
        assert client2.execute_python(
            "runtimes/rt", "code", emit=lambda line: None
        ) == {"stdout": "ok"}


def test_execute_python_gives_up_after_max_attempts() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        payload = json.loads(request.content.decode("utf-8"))
        tool = payload["params"]["name"]
        if tool == "create_session":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {"structuredContent": {"name": "runtimes/rt/sessions/s1"}},
                },
            )
        if tool == "execute_code":
            attempts += 1
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {
                        "isError": True,
                        "content": [{"type": "text", "text": "UNAVAILABLE: down"}],
                    },
                },
            )
        return httpx.Response(
            200,
            json={"jsonrpc": "2.0", "id": payload["id"], "result": {}},
        )

    client, http = _client(handler)
    with http:
        with pytest.raises(ColabridgeError, match="did not finish"):
            client.execute_python(
                "runtimes/rt",
                "code",
                emit=lambda line: None,
                max_attempts=2,
                sleep=lambda s: None,
            )
    assert attempts == 2


class FakeCloudClient:
    def __init__(
        self,
        *,
        specs: list[RuntimeSpec] | None = None,
        runtimes: list[RuntimeInfo] | None = None,
        stdout: str | None = None,
        created_runtime: RuntimeInfo | None = None,
    ) -> None:
        self.specs = specs if specs is not None else [CPU, T4, L4]
        self.runtimes = runtimes or []
        self.stdout = stdout or f"{CLOUD_CONNECTION_MARKER}{_connection_json()}"
        self.created_runtime = created_runtime
        self.list_spec_calls = 0
        self.list_runtime_calls = 0
        self.created_specs: list[RuntimeSpec] = []
        self.executed: list[tuple[str, str]] = []

    def list_runtime_specs(self) -> list[RuntimeSpec]:
        self.list_spec_calls += 1
        return self.specs

    def list_runtimes(self) -> list[RuntimeInfo]:
        self.list_runtime_calls += 1
        return self.runtimes

    def create_runtime(self, spec: RuntimeSpec, *, emit: Any, **kwargs: Any) -> RuntimeInfo:
        self.created_specs.append(spec)
        runtime = self.created_runtime or RuntimeInfo("runtimes/created", spec)
        emit(f"Colab runtime ready: {runtime.name}")
        return runtime

    def execute_python(
        self, runtime_name: str, code: str, *, emit: Any, timeout: float = 650.0
    ) -> dict[str, Any]:
        self.executed.append((runtime_name, code))
        return {"stdout": self.stdout, "stderr": ""}


def test_ensure_cloud_connection_reuses_matching_runtime() -> None:
    fake = FakeCloudClient(runtimes=[RuntimeInfo("runtimes/rt-1", T4)])
    lines: list[str] = []
    result = ensure_cloud_connection(
        fake,  # type: ignore[arg-type]
        spec=T4,
        emit=lines.append,
    )
    assert result.connection.host == "cloud.trycloudflare.com"
    assert result.connection.password == "cloud-pw"
    assert result.runtime == RuntimeInfo("runtimes/rt-1", T4)
    assert result.spec == T4
    assert fake.created_specs == []
    assert len(fake.executed) == 1
    assert fake.executed[0][0] == "runtimes/rt-1"
    assert CLOUD_CONNECTION_MARKER in fake.executed[0][1]
    output = "\n".join(lines)
    assert "Reusing Colab runtime runtimes/rt-1" in output
    assert "Colab SSH ready (cloudflared): cloud.trycloudflare.com" in output


def test_ensure_cloud_connection_creates_when_no_matching_runtime() -> None:
    fake = FakeCloudClient(runtimes=[RuntimeInfo("runtimes/other", L4)])
    lines: list[str] = []
    result = ensure_cloud_connection(
        fake,  # type: ignore[arg-type]
        spec=T4,
        emit=lines.append,
    )
    assert fake.created_specs == [T4]
    assert result.runtime == RuntimeInfo("runtimes/created", T4)
    assert result.spec == T4
    output = "\n".join(lines)
    assert "Reusing Colab runtime" not in output
    assert "Colab runtime ready: runtimes/created" in output


def test_ensure_cloud_connection_resolves_spec_when_not_given() -> None:
    fake = FakeCloudClient(runtimes=[])
    result = ensure_cloud_connection(
        fake,  # type: ignore[arg-type]
        emit=lambda line: None,
    )
    assert fake.list_spec_calls == 1
    assert fake.created_specs == [T4]
    assert result.spec == T4

    fake2 = FakeCloudClient(runtimes=[])
    result2 = ensure_cloud_connection(
        fake2,  # type: ignore[arg-type]
        accelerator="L4",
        emit=lambda line: None,
    )
    assert fake2.created_specs == [L4]
    assert result2.spec == L4


def test_ensure_cloud_connection_reuse_false_creates_and_custom_port() -> None:
    fake = FakeCloudClient(runtimes=[RuntimeInfo("runtimes/rt-1", T4)])
    ensure_cloud_connection(
        fake,  # type: ignore[arg-type]
        spec=T4,
        ssh_port=2230,
        reuse=False,
        emit=lambda line: None,
    )
    assert fake.created_specs == [T4]
    assert "SSH_PORT = 2230" in fake.executed[0][1]


def test_ensure_cloud_connection_errors_when_marker_missing() -> None:
    fake = FakeCloudClient(runtimes=[RuntimeInfo("runtimes/rt-1", T4)], stdout="logs only")
    with pytest.raises(ColabridgeError, match="without returning connection details"):
        ensure_cloud_connection(
            fake,  # type: ignore[arg-type]
            spec=T4,
            emit=lambda line: None,
        )


def test_colab_cloud_client_validates_credentials() -> None:
    with pytest.raises(ColabridgeError, match="Missing Google access token"):
        ColabCloudClient("", "proj")
    with pytest.raises(ColabridgeError, match="Missing Google Cloud project ID"):
        ColabCloudClient("token", "")


def test_cloud_bootstrap_returns_cloud_connection_type() -> None:
    spec = RuntimeSpec("VARIANT_GPU", "T4", "SHAPE_STANDARD", True)
    result = CloudConnection(
        connection=parse_bootstrap_output(f"{CLOUD_CONNECTION_MARKER}{_connection_json()}"),
        runtime=RuntimeInfo("runtimes/rt", spec),
        spec=spec,
    )
    assert result.spec.variant == "VARIANT_GPU"


def test_ensure_cloud_connection_tailscale_validation_and_bootstrap() -> None:
    fake = FakeCloudClient(runtimes=[RuntimeInfo("runtimes/rt-ts", T4)])
    with pytest.raises(ColabridgeError, match="Unsupported transport"):
        ensure_cloud_connection(
            fake,  # type: ignore[arg-type]
            spec=T4,
            transport="bogus",
            emit=lambda line: None,
        )
    with pytest.raises(ColabridgeError, match="requires an auth key"):
        ensure_cloud_connection(
            fake,  # type: ignore[arg-type]
            spec=T4,
            transport="tailscale",
            emit=lambda line: None,
        )

    ts_json = json.dumps(
        {
            "host": "100.64.0.42",
            "user": "root",
            "password": "ts-pw",
            "ssh_port": 2223,
            "transport": "tailscale",
        }
    )
    fake_ts = FakeCloudClient(
        runtimes=[RuntimeInfo("runtimes/rt-ts", T4)],
        stdout=f"{CLOUD_CONNECTION_MARKER}{ts_json}",
    )
    lines: list[str] = []
    result = ensure_cloud_connection(
        fake_ts,  # type: ignore[arg-type]
        spec=T4,
        transport="tailscale",
        tailscale_authkey="tskey-auth-test",
        emit=lines.append,
    )
    assert result.connection.host == "100.64.0.42"
    assert result.connection.transport == "tailscale"
    assert result.connection.ssh_port == 2223
    assert "tailscaled" in fake_ts.executed[0][1]
    assert "--tun=userspace-networking" in fake_ts.executed[0][1]
    assert "Colab SSH ready (tailscale): 100.64.0.42" in "\n".join(lines)
