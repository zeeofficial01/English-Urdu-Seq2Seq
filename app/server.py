"""Local HTTP server for the English-to-Urdu Translator interface.

Uses only the Python standard library (``http.server``) so no additional web
framework is required. The Epoch 4 model is loaded exactly once when the server
is created and shared by all requests behind a lock. API responses never expose
internal file paths or stack traces.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.inference import InputValidationError, TranslationEngine  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_REQUEST_BODY_BYTES = 16 * 1024

STATIC_ASSETS: dict[str, tuple[str, str]] = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/static/style.css": ("style.css", "text/css; charset=utf-8"),
    "/static/app.js": ("app.js", "text/javascript; charset=utf-8"),
}

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; "
        "img-src 'self' data:; font-src 'self'; connect-src 'self'; "
        "base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
    ),
}


class TranslationApplication:
    """Holds the single translation engine and public model information."""

    def __init__(self, engine: TranslationEngine | None = None) -> None:
        self.engine = engine if engine is not None else TranslationEngine()
        self.model_info = self.engine.model_info()


class TranslatorHTTPServer(ThreadingHTTPServer):
    """Threaded HTTP server carrying the application state."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[BaseHTTPRequestHandler],
        application: TranslationApplication,
    ) -> None:
        self.app = application
        super().__init__(server_address, handler_class)


class TranslationRequestHandler(BaseHTTPRequestHandler):
    """Serves the static interface and JSON translation API."""

    protocol_version = "HTTP/1.1"
    server_version = "EnglishUrduTranslator/1.0"
    sys_version = ""
    timeout = 30

    def version_string(self) -> str:
        return self.server_version

    @property
    def app(self) -> TranslationApplication:
        return self.server.app  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        sys.stderr.write(
            "[%s] %s\n" % (self.log_date_time_string(), format % args)
        )

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        for key, value in SECURITY_HEADERS.items():
            self.send_header(key, value)
        if extra_headers:
            for key, value in extra_headers.items():
                self.send_header(key, value)
        self.end_headers()
        self.close_connection = True
        if self.command != "HEAD" and body:
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def _send_json(
        self,
        status: int,
        payload: dict[str, Any],
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Cache-Control": "no-store"}
        if extra_headers:
            headers.update(extra_headers)
        self._send_bytes(status, body, "application/json; charset=utf-8", headers)

    def _send_error_json(self, status: int, message: str) -> None:
        self._send_json(status, {"error": message})

    def do_GET(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path

        if path == "/api/info":
            payload: dict[str, Any] = {"status": "ok", "model_loaded": True}
            payload.update(self.app.model_info)
            self._send_json(HTTPStatus.OK, payload)
            return

        if path == "/api/health":
            self._send_json(
                HTTPStatus.OK,
                {"status": "ok", "model_loaded": True, "inference_device": "CPU"},
            )
            return

        if path == "/favicon.ico":
            self._send_bytes(HTTPStatus.NO_CONTENT, b"", "image/x-icon")
            return

        asset = STATIC_ASSETS.get(path)
        if asset is not None:
            filename, content_type = asset
            asset_path = STATIC_DIR / filename
            try:
                body = asset_path.read_bytes()
            except OSError:
                self._send_error_json(HTTPStatus.NOT_FOUND, "Not found.")
                return
            self._send_bytes(
                HTTPStatus.OK,
                body,
                content_type,
                {"Cache-Control": "no-cache"},
            )
            return

        self._send_error_json(HTTPStatus.NOT_FOUND, "Not found.")

    def do_POST(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        if path != "/api/translate":
            self._send_error_json(HTTPStatus.NOT_FOUND, "Not found.")
            return

        content_type = self.headers.get("Content-Type", "")
        media_type = content_type.split(";", 1)[0].strip().lower()
        if media_type != "application/json":
            self._send_error_json(
                HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                "Content-Type must be application/json.",
            )
            return

        length_header = self.headers.get("Content-Length")
        if length_header is None:
            self._send_error_json(
                HTTPStatus.LENGTH_REQUIRED, "Content-Length header is required."
            )
            return
        try:
            content_length = int(length_header)
        except ValueError:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Invalid Content-Length header.")
            return
        if content_length <= 0:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Request body is empty.")
            return
        if content_length > MAX_REQUEST_BODY_BYTES:
            self._send_error_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Request is too large.")
            return

        try:
            raw_body = self.rfile.read(content_length)
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Invalid JSON request body.")
            return
        except OSError:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Could not read request body.")
            return

        if not isinstance(payload, dict):
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Request body must be a JSON object.")
            return
        if "text" not in payload:
            self._send_error_json(
                HTTPStatus.BAD_REQUEST, "Please enter an English sentence to translate."
            )
            return

        try:
            result = self.app.engine.translate(payload["text"])
        except InputValidationError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
            return
        except Exception:  # pragma: no cover - defensive API boundary
            # Log details for the operator, but never expose paths/tracebacks
            # or internals in the HTTP response.
            traceback.print_exc(file=sys.stderr)
            self._send_error_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "Translation failed. Please try again.",
            )
            return

        self._send_json(HTTPStatus.OK, result)

    def do_HEAD(self) -> None:  # noqa: N802
        self._send_error_json(HTTPStatus.METHOD_NOT_ALLOWED, "Method not allowed.")

    def do_PUT(self) -> None:  # noqa: N802
        self._send_error_json(HTTPStatus.METHOD_NOT_ALLOWED, "Method not allowed.")

    def do_DELETE(self) -> None:  # noqa: N802
        self._send_error_json(HTTPStatus.METHOD_NOT_ALLOWED, "Method not allowed.")

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._send_error_json(HTTPStatus.METHOD_NOT_ALLOWED, "Method not allowed.")


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    engine: TranslationEngine | None = None,
) -> TranslatorHTTPServer:
    """Create the HTTP server and load the translation model exactly once."""
    application = TranslationApplication(engine=engine)
    return TranslatorHTTPServer((host, port), TranslationRequestHandler, application)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the local English-to-Urdu Translator web application."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port (default: 8000)")
    args = parser.parse_args(argv)

    if not 0 <= args.port <= 65535:
        print("Port must be between 0 and 65535.", file=sys.stderr)
        return 2

    startup_start = time.perf_counter()
    try:
        server = create_server(args.host, args.port)
    except OSError as exc:
        print(
            f"Could not start the server on {args.host}:{args.port}: "
            f"{exc.strerror or 'address unavailable'}",
            file=sys.stderr,
        )
        return 1
    except Exception as exc:  # pragma: no cover - startup failure path
        print(f"Startup failed: {exc}", file=sys.stderr)
        return 1

    bound_host, bound_port = server.server_address[:2]
    display_host = "127.0.0.1" if bound_host in ("0.0.0.0", "::") else bound_host
    startup_seconds = time.perf_counter() - startup_start
    print("English to Urdu Translator is running.", flush=True)
    print(f"Open: http://{display_host}:{bound_port}", flush=True)
    print(
        "Model loaded once on CPU "
        f"(Epoch {server.app.model_info['best_epoch']}, {startup_seconds:.2f}s).",
        flush=True,
    )
    print("Press Ctrl+C to stop.", flush=True)

    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        print("\nStopping server...", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
