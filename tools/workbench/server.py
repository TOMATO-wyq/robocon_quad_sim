"""
零额外 Web 框架依赖的本地工作台 HTTP / SSE / MJPEG 服务器。

纯 Python 标准库 http.server.ThreadingHTTPServer 实现：
- 静态前端资源 (/, /static/style.css, /static/app.js)
- JSON REST API (/api/arena, /api/state, /api/control, /api/teleop, /api/tp, /api/mode,
                 /api/params, /api/params/yaml, /api/faults, /api/record, /api/views, /api/rviz)
- Server-Sent Events (/api/stream) 15 Hz 推送实时遥测与轨迹
- Multipart MJPEG (/api/video/<view>.mjpeg) 与单帧 JPEG (/api/snapshot/<view>.jpg)
"""
from __future__ import annotations

import json
import mimetypes
import socketserver
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .rviz_bridge import RvizBridge
from .sim_engine import VALID_VIEWS, WorkbenchSimEngine

STATIC_DIR = Path(__file__).resolve().parent / "static"


class ThreadingWorkbenchHTTPServer(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        engine: WorkbenchSimEngine,
        rviz_bridge: RvizBridge | None = None,
    ) -> None:
        self.engine = engine
        self.rviz = rviz_bridge or RvizBridge()
        super().__init__(server_address, _WorkbenchRequestHandler)


class _WorkbenchRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
        # Keep console quiet except errors; startup banner prints URL clearly.
        return

    @property
    def engine(self) -> WorkbenchSimEngine:
        return self.server.engine  # type: ignore[attr-defined]

    @property
    def rviz(self) -> RvizBridge:
        return self.server.rviz  # type: ignore[attr-defined]

    def _send_bytes(self, data: bytes, content_type: str, status: int = 200, extra_headers: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, obj: Any, status: int = 200) -> None:
        raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self._send_bytes(raw, "application/json; charset=utf-8", status=status)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(min(length, 1024 * 1024))
        if not raw:
            return {}
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON 请求体必须为对象")
        return data

    def _serve_static(self, rel_path: str) -> None:
        safe = (STATIC_DIR / rel_path.lstrip("/")).resolve()
        if not str(safe).startswith(str(STATIC_DIR.resolve())) or not safe.is_file():
            self._send_json({"error": "Not Found"}, status=HTTPStatus.NOT_FOUND)
            return
        ctype, _ = mimetypes.guess_type(str(safe))
        if not ctype:
            ctype = "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype = f"{ctype}; charset=utf-8"
        self._send_bytes(safe.read_bytes(), ctype)

    def _handle_sse_stream(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        last_seq = -1
        try:
            while not self.engine._stop_evt.is_set():
                seq, state = self.engine.wait_next_state(last_seq, timeout=0.5)
                if seq != last_seq and state:
                    last_seq = seq
                    payload = json.dumps(state, ensure_ascii=False, separators=(",", ":"))
                    msg = f"data: {payload}\n\n".encode("utf-8")
                    self.wfile.write(msg)
                    self.wfile.flush()
                else:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                time.sleep(0.06)  # ~15 Hz cap to keep browser smooth
        except (BrokenPipeError, ConnectionResetError, OSError):
            return

    def _handle_mjpeg_stream(self, view: str) -> None:
        if view not in VALID_VIEWS:
            self._send_json({"error": f"Unknown view: {view}"}, status=HTTPStatus.NOT_FOUND)
            return
        boundary = "quadworkbenchframe"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={boundary}")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        last_seq = -1
        try:
            # Send initial frame right away if available
            first = self.engine.get_jpeg_frame(view)
            if first:
                header = (
                    f"--{boundary}\r\n"
                    f"Content-Type: image/jpeg\r\n"
                    f"Content-Length: {len(first)}\r\n\r\n"
                ).encode("ascii")
                self.wfile.write(header + first + b"\r\n")
                self.wfile.flush()
            while not self.engine._stop_evt.is_set():
                seq, jpg = self.engine.wait_next_jpeg(view, last_seq, timeout=0.5)
                if jpg and seq != last_seq:
                    last_seq = seq
                    header = (
                        f"--{boundary}\r\n"
                        f"Content-Type: image/jpeg\r\n"
                        f"Content-Length: {len(jpg)}\r\n\r\n"
                    ).encode("ascii")
                    self.wfile.write(header + jpg + b"\r\n")
                    self.wfile.flush()
                time.sleep(0.05)
        except (BrokenPipeError, ConnectionResetError, OSError):
            return

    def _serve_index_with_boot(self) -> None:
        html_path = STATIC_DIR / "index.html"
        if not html_path.is_file():
            self._send_json({"error": "Not Found"}, status=HTTPStatus.NOT_FOUND)
            return
        arena_info = self.engine.get_static_arena_info()
        arena_info["rviz"] = self.rviz.status()
        state_info = self.engine.get_state()
        boot_arena = json.dumps(arena_info, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
        boot_state = json.dumps(state_info, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
        boot_tag = f"<script>window.__BOOT_ARENA__={boot_arena};window.__BOOT_STATE__={boot_state};</script>\n</head>"
        html = html_path.read_text(encoding="utf-8").replace("</head>", boot_tag, 1)
        self._send_bytes(html.encode("utf-8"), "text/html; charset=utf-8")

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            self._serve_index_with_boot()
            return
        if path.startswith("/static/"):
            self._serve_static(path[len("/static/"):])
            return
        if path == "/api/arena":
            info = self.engine.get_static_arena_info()
            info["rviz"] = self.rviz.status()
            self._send_json(info)
            return
        if path == "/api/state":
            self._send_json(self.engine.get_state())
            return
        if path == "/api/policy":
            self._send_json({
                "ok": True,
                "policy": self.engine.get_policy_info(),
                "policy_presets": self.engine.get_static_arena_info().get("policy_presets", []),
            })
            return
        if path == "/api/stream":
            self._handle_sse_stream()
            return
        if path == "/api/params/yaml":
            yml = self.engine.export_params_yaml().encode("utf-8")
            self._send_bytes(
                yml,
                "text/yaml; charset=utf-8",
                extra_headers={"Content-Disposition": 'attachment; filename="robocon_workbench_params.yaml"'},
            )
            return
        if path == "/api/rviz/status":
            self._send_json(self.rviz.status())
            return
        if path.startswith("/api/video/") and path.endswith(".mjpeg"):
            view = path[len("/api/video/") : -len(".mjpeg")]
            self._handle_mjpeg_stream(view)
            return
        if path.startswith("/api/snapshot/") and path.endswith(".jpg"):
            view = path[len("/api/snapshot/") : -len(".jpg")]
            if view not in VALID_VIEWS:
                self._send_json({"error": f"Unknown view: {view}"}, status=HTTPStatus.NOT_FOUND)
                return
            jpg = self.engine.get_jpeg_frame(view)
            if not jpg:
                self._send_json({"error": "Frame not ready"}, status=HTTPStatus.SERVICE_UNAVAILABLE)
                return
            self._send_bytes(jpg, "image/jpeg")
            return

        self._send_json({"error": f"Unknown route: {path}"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            body = self._read_json_body()
            if path == "/api/control":
                res = self.engine.control(
                    str(body.get("action", "speed")),
                    speed_scale=body.get("speed_scale"),
                )
                self._send_json(res)
                return
            if path == "/api/teleop":
                res = self.engine.set_teleop(
                    float(body.get("vx", 0.0)),
                    float(body.get("vy", 0.0)),
                    float(body.get("wz", 0.0)),
                )
                self._send_json(res)
                return
            if path == "/api/tp":
                res = self.engine.teleport(
                    body.get("preset_id"),
                    random_perturb=bool(body.get("random_perturb", False)),
                    custom_pose=body.get("custom_pose"),
                    auto_switch_mode=bool(body.get("auto_switch_mode", False)),
                )
                self._send_json(res)
                return
            if path == "/api/mode":
                res = self.engine.set_mode(
                    str(body.get("mode", "manual")),
                    course_stages=body.get("course_stages"),
                    full_loop_profile=body.get("full_loop_profile"),
                )
                self._send_json(res)
                return
            if path == "/api/params":
                res = self.engine.update_params(
                    preset=body.get("preset"),
                    params=body.get("params"),
                )
                self._send_json(res)
                return
            if path == "/api/policy":
                res = self.engine.switch_policy(
                    onnx_path=body.get("onnx_path") or body.get("path"),
                    max_vx=body.get("max_vx"),
                    max_vy=body.get("max_vy"),
                    max_wz=body.get("max_wz") if body.get("max_wz") is not None else body.get("max_yaw"),
                )
                self._send_json(res)
                return
            if path == "/api/faults":
                res = self.engine.set_fault(body)
                self._send_json(res)
                return
            if path == "/api/record":
                res = self.engine.record(
                    str(body.get("action", "stop")),
                    tag=str(body.get("tag", "")),
                    output_path=body.get("output_path"),
                )
                self._send_json(res)
                return
            if path == "/api/views":
                views = body.get("views")
                if not isinstance(views, list):
                    raise ValueError("views 必须为列表")
                res = self.engine.set_active_views([str(v) for v in views])
                self._send_json(res)
                return
            if path == "/api/vision_debug":
                res = self.engine.set_vision_debug(body)
                self._send_json(res)
                return
            if path == "/api/rviz":
                act = str(body.get("action", "status")).lower()
                if act == "launch":
                    self._send_json(self.rviz.launch())
                elif act == "stop":
                    self._send_json(self.rviz.stop())
                else:
                    self._send_json(self.rviz.status())
                return

            self._send_json({"error": f"Unknown route: {path}"}, status=HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)


class WorkbenchServer:
    """便捷封装，支持前台阻塞启动或后台线程启动（供单测与脚本复用）。"""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        initial_preset: str = "start_zone_1",
        start_paused: bool = False,
        policy_onnx: Path | None = None,
        max_vx: float | None = None,
        max_vy: float | None = None,
        max_yaw: float | None = None,
    ) -> None:
        self.host = str(host)
        self.port = int(port)
        kwargs: dict[str, Any] = {
            "initial_preset": initial_preset,
            "start_paused": start_paused,
        }
        if policy_onnx is not None:
            kwargs["policy_onnx"] = policy_onnx
        if max_vx is not None:
            kwargs["max_vx"] = max_vx
        if max_vy is not None:
            kwargs["max_vy"] = max_vy
        if max_yaw is not None:
            kwargs["max_yaw"] = max_yaw
        self.engine = WorkbenchSimEngine(**kwargs)
        self.rviz = RvizBridge()
        self.httpd = ThreadingWorkbenchHTTPServer((self.host, self.port), self.engine, self.rviz)
        self.actual_port = int(self.httpd.server_address[1])
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.actual_port}/"

    def start_background(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self.httpd.serve_forever,
            kwargs={"poll_interval": 0.2},
            name="WorkbenchHTTPServer",
            daemon=True,
        )
        self._thread.start()

    def serve_forever(self) -> None:
        self.httpd.serve_forever(poll_interval=0.2)

    def close(self) -> None:
        try:
            self.httpd.shutdown()
            self.httpd.server_close()
        finally:
            if self._thread is not None and self._thread.is_alive():
                self._thread.join(timeout=3.0)
            self.rviz.stop()
            self.engine.close()
