"""Telegram on this computer, for programs that know nothing of it: they reach
api.telegram.org through a proxy, which answers for it and passes all other
sites on. Nothing is sent to Telegram."""

import email
import email.policy
import http.client
import json
import os
import select
import socket
import ssl
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qsl, urlparse

import certifi
import trustme

HOST = "api.telegram.org"
FARMER = {"id": 111, "is_bot": False, "type": "private", "first_name": "Farmer"}
GROUP = {"id": -100222, "type": "supergroup", "title": "Barn group"}
BOT = {"id": 999, "is_bot": True, "first_name": "Farm Bot", "username": "farm_bot"}


class Telegram:
    def __init__(self, folder: Path):
        self.messages: list[dict] = []
        """What the bot sent: the method and its fields, a file as its type."""
        self._updates: list[dict] = []
        self._changed = threading.Condition()
        authority = trustme.CA()
        certificate = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        authority.issue_cert(HOST).configure_cert(certificate)
        trusted = Path(os.environ.get("SSL_CERT_FILE") or certifi.where())
        roots = folder / "roots.pem"
        roots.write_bytes(authority.cert_pem.bytes() + trusted.read_bytes())
        self._proxy = ThreadingHTTPServer(("127.0.0.1", 0), _proxy(self, certificate))
        self._proxy.daemon_threads = True
        threading.Thread(target=self._proxy.serve_forever, daemon=True).start()
        address = f"http://127.0.0.1:{self._proxy.server_port}"
        self.environment = {
            "HTTPS_PROXY": address,
            "https_proxy": address,
            "SSL_CERT_FILE": str(roots),
            "REQUESTS_CA_BUNDLE": str(roots),
        }

    def close(self) -> None:
        self._proxy.shutdown()
        self._proxy.server_close()

    # ---- what people do ------------------------------------------------------------------

    def _tell(self, update: dict) -> None:
        with self._changed:
            self._updates.append({"update_id": len(self._updates) + 1, **update})
            self._changed.notify_all()

    def write(self, text: str) -> None:
        """The farmer writes to the bot."""
        message = {"message_id": 1, "chat": FARMER, "from": FARMER, "text": text}
        self._tell({"message": message})

    def press(self, message: dict) -> None:
        """The farmer presses the first button under a message."""
        buttons = message["reply_markup"]
        press = {"id": "1", "from": FARMER, "message": message}
        press["data"] = buttons["inline_keyboard"][0][0]["callback_data"]
        self._tell({"callback_query": press})

    # ---- what the bot asks ---------------------------------------------------------------

    def answer(self, method: str, fields: dict) -> object:
        match method:
            case "getMe":
                return BOT
            case "getWebhookInfo":
                return {"url": ""}
            case "getUpdates":
                after = int(fields.get("offset") or 1) - 1
                with self._changed:
                    self._changed.wait_for(lambda: self._updates[after:], timeout=1)
                    return self._updates[after:]
            case _ if method.startswith("send"):
                chat = {str(chat["id"]): chat for chat in (FARMER, GROUP)}
                buttons = fields.get("reply_markup", {})
                if isinstance(buttons, str):
                    buttons = json.loads(buttons)
                message = {**fields, "method": method, "reply_markup": buttons}
                message["chat"] = chat[str(fields["chat_id"])]
                message["message_id"] = len(self.messages) + 2
                self.messages.append(message)
                return message
        return True


def _fields(kind: str, body: bytes) -> dict:
    if "json" in kind:
        return json.loads(body)
    if "multipart" not in kind:
        return dict(parse_qsl(body.decode()))
    form = email.message_from_bytes(
        f"Content-Type: {kind}\r\n\r\n".encode() + body, policy=email.policy.default
    )
    return {
        part.get_param("name", header="content-disposition"): part.get_content_type()
        if part.get_filename()
        else part.get_content()
        for part in form.iter_parts()
    }


def _connection(host: str, port: int) -> socket.socket:
    """To another site, by the proxy that this computer may need itself."""
    proxy = urlparse(os.environ.get("HTTPS_PROXY", ""))
    if not proxy.hostname:
        return socket.create_connection((host, port))
    through = http.client.HTTPConnection(proxy.hostname, proxy.port)
    through.set_tunnel(host, port)
    through.connect()
    return through.sock


def _pass_on(one: socket.socket, other: socket.socket) -> None:
    ends = {one: other, other: one}
    while True:
        for end in select.select([one, other], [], [])[0]:
            data = end.recv(65536)
            if not data:
                return
            ends[end].sendall(data)


def _proxy(telegram: Telegram, certificate: ssl.SSLContext) -> type:
    class Api(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"] or 0))
            fields = _fields(self.headers["Content-Type"] or "", body)
            result = telegram.answer(self.path.rsplit("/", 1)[1], fields)
            reply = json.dumps({"ok": True, "result": result}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *_) -> None:
            pass

    class Proxy(BaseHTTPRequestHandler):
        def do_CONNECT(self) -> None:
            host, port = self.path.rsplit(":", 1)
            self.send_response(200)
            self.end_headers()
            if host == HOST:
                with certificate.wrap_socket(self.connection, server_side=True) as safe:
                    Api(safe, self.client_address, self.server)
            else:
                with _connection(host, int(port)) as site:
                    _pass_on(self.connection, site)

        def log_message(self, *_) -> None:
            pass

    return Proxy
