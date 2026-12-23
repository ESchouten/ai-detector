"""Telegram's Bot API, answered on this computer: nothing reaches Telegram.

The server and its detector find it through a local HTTPS proxy that passes every other
site through. It also plays the farmer in Telegram: /start with the pairing code, then the
confirmation button.
"""

import email
import email.policy
import json
import os
import select
import socket
import socketserver
import ssl
import threading
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qsl, urlparse

import certifi
import trustme

TELEGRAM = "api.telegram.org"
PHONE = 111
GROUP = -1001234567890
CHATS = {
    PHONE: {"id": PHONE, "type": "private", "first_name": "Erik"},
    GROUP: {"id": GROUP, "type": "supergroup", "title": "Barn group"},
}
FARMER = {"id": PHONE, "is_bot": False, "first_name": "Erik"}


def fields(content_type: str, body: bytes) -> dict:
    """A request's fields; an uploaded file as its name and type."""
    if not body:
        return {}
    if "json" in content_type:
        return json.loads(body)
    if "multipart" not in content_type:
        return dict(parse_qsl(body.decode()))
    message = email.message_from_bytes(
        f"Content-Type: {content_type}\r\n\r\n".encode() + body,
        policy=email.policy.default,
    )
    result = {}
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if part.get_filename():
            result[name] = {
                "file": part.get_filename(),
                "type": part.get_content_type(),
            }
        else:
            result[name] = part.get_content()
    return result


class FakeTelegram:
    def __init__(self, folder: Path):
        authority = trustme.CA()
        self.context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        authority.issue_cert(TELEGRAM).configure_cert(self.context)
        # Telegram is checked against this authority, every other site against the
        # roots this computer uses.
        roots = os.environ.get("SSL_CERT_FILE") or certifi.where()
        self.bundle = folder / "bundle.pem"
        self.bundle.write_bytes(authority.cert_pem.bytes() + Path(roots).read_bytes())
        # The proxy this test itself goes through, if any, for the sites passed through.
        self.upstream = urlparse(
            os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY", "")
        )
        self.calls: list[tuple[str, str, dict]] = []
        self.updates: dict[str, list[dict]] = {}
        self.lock = threading.Lock()
        self.pairing = ""
        self.update_id = 0
        self.message_id = 0
        telegram = self

        class Proxy(socketserver.StreamRequestHandler):
            def handle(self):
                telegram.tunnel(self.connection, self.rfile)

        self.proxy = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Proxy)
        self.proxy.daemon_threads = True
        threading.Thread(target=self.proxy.serve_forever, daemon=True).start()

    @property
    def env(self) -> dict[str, str]:
        """For the server and the detector it starts."""
        proxy = f"http://127.0.0.1:{self.proxy.server_address[1]}"
        return {
            "HTTPS_PROXY": proxy,
            "https_proxy": proxy,
            "SSL_CERT_FILE": str(self.bundle),
            "REQUESTS_CA_BUNDLE": str(self.bundle),
        }

    def close(self) -> None:
        self.proxy.shutdown()
        self.proxy.server_close()

    def start(self, token: str, code: str) -> None:
        """The farmer opens the pairing link, which sends the bot /start with its code."""
        with self.lock:
            self.pairing = code
            self.message_id += 1
            message = {"message_id": self.message_id, "date": 0, "chat": CHATS[PHONE]}
            self._queue(token, {"message": {**message, "from": FARMER, "text": f"/start {code}"}})  # fmt: skip

    def alerts(self, chat: int) -> list[tuple[str, dict]]:
        with self.lock:
            return [
                (method, payload)
                for method, _, payload in self.calls
                if method.startswith("send")
                and str(payload.get("chat_id")) == str(chat)
                and payload.get("caption")
            ]

    def _queue(self, token: str, update: dict) -> None:
        self.update_id += 1
        self.updates.setdefault(token, []).append(
            {"update_id": self.update_id, **update}
        )

    def answer(self, method: str, token: str, payload: dict):
        if method == "getMe":
            return {"id": 999, "is_bot": True, "first_name": "Farm Bot", "username": "farm_test_bot"}  # fmt: skip
        if method == "getWebhookInfo":
            return {"url": "", "pending_update_count": 0}
        if method == "getUpdates":
            offset = int(payload.get("offset") or 0)
            for _ in range(2):
                with self.lock:
                    pending = [
                        update
                        for update in self.updates.get(token, [])
                        if update["update_id"] >= offset
                    ]
                if pending:
                    break
                time.sleep(0.5)
            return pending
        if not method.startswith("send"):
            return True
        with self.lock:
            self.message_id += 1
            message = {
                "message_id": self.message_id,
                "date": 0,
                "chat": CHATS[int(payload["chat_id"])],
            }
            markup = payload.get("reply_markup") or {}
            if isinstance(markup, str):
                markup = json.loads(markup)
            buttons = sum(markup.get("inline_keyboard", []), [])
            if any(button.get("callback_data") == self.pairing for button in buttons):
                self._queue(
                    token,
                    {
                        "callback_query": {
                            "id": f"pressed-{self.message_id}",
                            "from": FARMER,
                            "data": self.pairing,
                            "message": {**message, "reply_markup": markup},
                        }
                    },
                )
        return message

    def tunnel(self, client: socket.socket, reader) -> None:
        request = reader.readline().decode()
        while reader.readline() not in (b"\r\n", b"\n", b""):
            pass
        _, address, _ = request.split(" ", 2)
        host, port = address.rsplit(":", 1)
        client.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
        if host == TELEGRAM:
            self.serve(self.context.wrap_socket(client, server_side=True))
            return
        if self.upstream.hostname:
            upstream = socket.create_connection(
                (self.upstream.hostname, self.upstream.port)
            )
            upstream.sendall(f"CONNECT {address} HTTP/1.1\r\nHost: {address}\r\n\r\n".encode())  # fmt: skip
            answer = b""
            while b"\r\n\r\n" not in answer:
                answer += upstream.recv(1)
        else:
            upstream = socket.create_connection((host, int(port)))
        with upstream:
            sockets = [client, upstream]
            while True:
                readable, _, _ = select.select(sockets, [], [], 60)
                if not readable:
                    return
                for source in readable:
                    data = source.recv(65536)
                    if not data:
                        return
                    (upstream if source is client else client).sendall(data)

    def serve(self, connection: ssl.SSLSocket) -> None:
        telegram = self

        class Api(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                _, bot, method = urlparse(self.path).path.split("/")[:3]
                token = bot.removeprefix("bot")
                payload = fields(self.headers.get("Content-Type", ""), body)
                with telegram.lock:
                    telegram.calls.append((method, token, payload))
                reply = json.dumps(
                    {"ok": True, "result": telegram.answer(method, token, payload)}
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

            do_GET = do_POST

            def log_message(self, format, *args):
                pass

        try:
            Api(connection, ("127.0.0.1", 0), self.proxy)
        except (ssl.SSLError, ConnectionError):
            pass
