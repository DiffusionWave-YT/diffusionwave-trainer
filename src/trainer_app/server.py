import argparse
import asyncio
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import signal
import sys
from time import monotonic
from urllib.parse import urlsplit
import webbrowser

from tornado.httpserver import HTTPServer
from tornado.web import Application, RequestHandler, StaticFileHandler

from threading import Lock
from ideogram46_trainer.web import Trainer as IdeogramTrainer
from .language import set_language

HERE = Path(__file__).resolve().parent
WEB_ASSETS = ("app.js", "h3.js", "app.css")


def browser_page():
    web = HERE / "web"
    revision = hashlib.sha256()
    for name in WEB_ASSETS:
        revision.update((web / name).read_bytes())
    return (web / "index.html").read_bytes().replace(b"__assets__", revision.hexdigest()[:16].encode())


class Trainer:
    def __init__(self):
        self.controllers = {"ideogram4.6": IdeogramTrainer()}
        self.lock = Lock()
        self.last = "ideogram4.6"

    @property
    def busy(self):
        return any(controller.busy for controller in tuple(self.controllers.values()))

    def api(self, action, body):
        with self.lock:
            model = body.get("model") or self.last
            if action == "init" and self.busy:
                model = self.last
            if model == "minimax_h3" and model not in self.controllers:
                from minimax_h3.web import H3Trainer
                self.controllers[model] = H3Trainer()
            if model == "krea2" and model not in self.controllers:
                from krea2.web import KreaTrainer
                self.controllers[model] = KreaTrainer()
            if not isinstance(model, str) or model not in self.controllers:
                raise ValueError("Unknown model")
            controller = self.controllers[model]
            if action in ("review", "audio", "inspect", "verify", "train", "cache"):
                if self.busy:
                    raise ValueError("En curso / Job in progress")
                result = controller.api(action, body)
                self.last = model
                return result
        if action == "init":
            return dict(controller.api(action, body), model=model)
        return controller.api(action, body)


class Page(RequestHandler):
    def set_default_headers(self):
        self.set_header("Cache-Control", "no-store")
        self.set_header("Referrer-Policy", "no-referrer")
        self.set_header("X-Content-Type-Options", "nosniff")
        self.set_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; "
            "object-src 'none'; frame-ancestors 'self'; base-uri 'none'; form-action 'self'",
        )

    def get(self):
        self.set_header("Content-Type", "text/html; charset=utf-8")
        self.finish(browser_page())


class BrowserAccess:

    def __init__(self, local, port, jupyter):
        self.local = local
        self.port = port
        self.jupyter = jupyter
        self.session = secrets.token_urlsafe(32)
        self.ticket = ""
        self.expires = 0
        self.terminal_url = None

    def invite(self):
        self.ticket = secrets.token_urlsafe(32)
        self.expires = monotonic() + 300
        return self.ticket

    def print_invite(self):
        if self.terminal_url is not None and (not self.ticket or monotonic() >= self.expires):
            print(f"Enlace privado / Private link (5 min)  |  {self.terminal_url}#dw={self.invite()}", flush=True)

    def redeem(self, ticket):
        if not self.ticket or monotonic() >= self.expires or not hmac.compare_digest(ticket, self.ticket.encode()):
            return False
        self.ticket = ""
        return True

    def local_request(self, request):
        if not self.local or request.remote_ip not in ("127.0.0.1", "::1"):
            return False
        prefix = request.headers.get("X-ProxyContextPath", "").rstrip("/")
        if self.jupyter and prefix.endswith(f"/proxy/{self.port}"):
            return True
        if request.host_name.lower() not in ("localhost", "127.0.0.1", "::1"):
            return False
        origin = request.headers.get("Origin")
        return not origin or urlsplit(origin).netloc.lower() == request.host.lower()


class Session(Page):
    def get(self):
        self.set_status(405)
        self.finish()

    def post(self):
        access = self.settings["access"]
        headers = self.request.headers
        admin = headers.get("X-DW-Token", "").encode()
        if admin and hmac.compare_digest(admin, self.settings["token"]):
            self.finish({"ticket": access.invite()})
            return
        if headers.get("X-DW-Client") != "browser" or headers.get("Sec-Fetch-Site", "same-origin") != "same-origin":
            self.set_status(403)
            self.finish()
            return
        cookie = f"dw_session_{access.port}"
        previous = self.get_cookie(cookie, "").encode()
        if not access.local_request(self.request) and not hmac.compare_digest(previous, access.session.encode()):
            if not access.redeem(headers.get("X-DW-Invite", "").encode()):
                access.print_invite()
                self.set_status(401)
                self.finish({"error": "Private link required"})
                return
            self.set_cookie(cookie, access.session, httponly=True, secure=True, samesite="Strict", expires_days=None)
        self.finish({"session": access.session})


class Api(Page):
    def get(self, action):
        self.set_status(405)
        self.finish()

    async def post(self, action):
        key = self.request.headers.get("X-DW-Token", "").encode()
        if not (hmac.compare_digest(key, self.settings["token"]) or
                hmac.compare_digest(key, self.settings["access"].session.encode())):
            self.set_status(401)
            self.finish({"error": "Unauthorized"})
            return
        try:
            body = json.loads(self.request.body)
            if not isinstance(body, dict):
                raise ValueError("Invalid request")

            def call():
                set_language(body.get("lang"))
                return self.settings["trainer"].api(action, body)

            result = await asyncio.to_thread(call)
            self.set_header("Content-Type", "application/json; charset=utf-8")
            self.finish(json.dumps(result, ensure_ascii=False, allow_nan=False).encode())
        except (OSError, KeyError, ValueError, TypeError, IndexError, OverflowError) as exc:
            self.set_status(400)
            self.finish({"error": str(exc)[:1500]})


def application(token, trainer, *, local=True, port=7860, jupyter=False):
    return Application(
        [
            (r"/", Page),
            (r"/session", Session),
            (r"/api/([a-z]+)", Api),
            (r"/(app.js|h3.js|app.css)", StaticFileHandler, {"path": str(HERE / "web")}),
            (r"/brand/([\w.-]+)", StaticFileHandler, {"path": str(HERE / "brand")}),
        ],
        trainer=trainer,
        access=BrowserAccess(local, port, jupyter),
        token=token.encode(),
    )


async def serve(args):
    token = os.getenv("DW_TOKEN") or secrets.token_urlsafe(24)
    if len(token) < 16 or not token.isascii() or not token.isprintable() or token.strip() != token:
        sys.exit("DW_TOKEN must contain at least 16 printable ASCII characters.")
    trainer = Trainer()
    app = application(token, trainer, local=args.host == "127.0.0.1", port=args.port,
                      jupyter=args.jupyter or bool(os.getenv("JUPYTERHUB_SERVICE_PREFIX")))
    server = HTTPServer(app, max_body_size=512 * 1024)
    server.listen(args.port, address=args.host)
    local = f"http://127.0.0.1:{args.port}/"
    print(f"Diffusion Wave Trainer  |  {local}", flush=True)
    print(f"Jupyter Server Proxy    |  proxy/{args.port}/", flush=True)
    if args.host == "0.0.0.0":
        print("Remote access enabled. Use HTTPS or a private tunnel.", flush=True)
        pod = os.getenv("RUNPOD_POD_ID")
        if sys.stdout.isatty():
            access = app.settings["access"]
            access.terminal_url = os.getenv("DW_PUBLIC_URL") or (
                f"https://{pod}-{args.port}.proxy.runpod.net/" if pod else "")
            if not access.terminal_url:
                print("Añade el fragmento #dw=… a la URL HTTPS privada del servicio.", flush=True)
            access.print_invite()
    if (
        not args.no_browser
        and args.host == "127.0.0.1"
        and (sys.platform in ("win32", "darwin") or os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY"))
    ):
        webbrowser.open(local)
    print("Ctrl+C para cerrar el servidor / stop server", flush=True)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()

    def shutdown(*_):
        if trainer.busy:
            print("Hay una tarea activa. Detenla desde la interfaz antes de salir.", flush=True)
            return
        loop.call_soon_threadsafe(stop.set)

    signal.signal(signal.SIGINT, shutdown)
    await stop.wait()
    server.stop()
    await server.close_all_connections()


def main():
    parser = argparse.ArgumentParser(description="Diffusion Wave Trainer")
    parser.add_argument("--port", type=int, default=int(os.getenv("DW_PORT", "7860")))
    parser.add_argument("--host", choices=["127.0.0.1", "0.0.0.0"], default="127.0.0.1")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--jupyter", action="store_true", help="Trust the local Jupyter Server Proxy")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Invalid port")
    if args.check:
        for name in ("index.html", *WEB_ASSETS):
            (HERE / "web" / name).stat()
        application("check", Trainer())
        print("Diffusion Wave Trainer · Web OK")
        return
    try:
        asyncio.run(serve(args))
    except OSError as exc:
        sys.exit(f"Port {args.port}: {exc}. Use --port to select another port.")


if __name__ == "__main__":
    main()
