"""Stands in for a build that smoke.py tries. Its first argument says how it goes:
`well`, or what goes wrong."""

import http.server
import json
import os
import sys
import threading
from pathlib import Path

how = sys.argv[1]
data = Path(os.environ["AIDETECTOR_DATA_DIR"])


class Page(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"<title>AI Detector</title>")

    def do_POST(self):
        code = "camera_not_connected" if how == "dumb" else "camera_no_answer"
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(400)
        self.end_headers()
        self.wfile.write(json.dumps({"code": code}).encode())

    def log_message(self, *_):
        pass


if how == "ends":
    sys.exit(3)
if how != "silent":
    server = http.server.HTTPServer(("127.0.0.1", 0), Page)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    (data / "server.json").write_text(json.dumps({"port": server.server_port}))
if how != "blind":
    settings = json.loads((data / "config.json").read_text())
    picture = data / settings["cameras"]["picture"]["source"]
    event = data / "detections/general/unvalidated/event"
    event.mkdir(parents=True)
    (event / "best.jpg").write_bytes(b"" if how == "empty" else picture.read_bytes())
    (event / "metadata.json").write_text(json.dumps({"detections": 1}))
sys.exit(input() != "quit" or how == "complains")
