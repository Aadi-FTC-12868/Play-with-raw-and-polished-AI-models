#!/usr/bin/env python3
"""Browser version of chat.py. Serves page.html on this computer only."""
import json
import sys
import threading
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import chat

PORT = 8765
ADDRESS = f"http://localhost:{PORT}"
PAGE = chat.PROMPT_FILE.parent / "page.html"
ALLOWED_HOSTS = {f"localhost:{PORT}", f"127.0.0.1:{PORT}"}
ollama_lock = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, body, kind="application/json"):
        data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def trusted(self):
        # Keeps other websites open in the browser from driving this server.
        if self.headers.get("Host") not in ALLOWED_HOSTS:
            return False
        return self.command == "GET" or (
            self.headers.get("Content-Type", "").startswith("application/json"))

    def do_GET(self):
        if not self.trusted():
            return self.reply(403, {"error": "Not allowed"})
        if self.path == "/":
            return self.reply(200, PAGE.read_text(encoding="utf-8"), "text/html")
        if self.path == "/api/prompt":
            return self.reply(200, {"app": "base-chat", "text": chat.PROMPT_FILE.read_text(encoding="utf-8")})
        if self.path == "/api/models":
            try:
                with ollama_lock:
                    chat.ensure_server()
                have, loaded = chat.installed_models(), chat.loaded_models()
            except (RuntimeError, SystemExit) as e:
                return self.reply(503, {"error": str(e)})
            return self.reply(200, {"default": chat.MODEL, "models": [
                {"id": m, "installed": m in have, "loaded": m in loaded, **info}
                for m, info in chat.MODELS.items()]})
        self.reply(404, {"error": "Not found"})

    def do_POST(self):
        if not self.trusted():
            return self.reply(403, {"error": "Not allowed"})
        try:
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            if self.path == "/api/prompt":
                chat.PROMPT_FILE.write_text(data["text"].strip() + "\n", encoding="utf-8")
                return self.reply(200, {"ok": True})
            model = data.get("model", chat.MODEL)
            if model not in chat.MODELS:
                raise ValueError
            if self.path == "/api/load":
                return self.load(model)
            name = " ".join(data["name"].split())
            you = " ".join(data.get("you", chat.USER).split()) or chat.USER
            turns = [[t[0], t[1], [[str(x) for x in (a, b, c)] for a, b, c in
                      (t[2] if len(t) > 2 and t[2] else [])]] for t in data["turns"]]
            use_tools = bool(data.get("tools", False))
            think = bool(data.get("think", False))
            temp = float(data.get("temp", 0.8))
        except (KeyError, IndexError, ValueError, TypeError, AttributeError):
            return self.reply(400, {"error": "Bad request"})
        if self.path == "/api/preview":
            return self.reply(200, {"text": chat.preview(name, turns, use_tools, you, model, think)})
        if self.path == "/api/chat":
            return self.stream(name, turns, temp, use_tools, you, model, think)
        self.reply(404, {"error": "Not found"})

    def load(self, model):
        try:
            with ollama_lock:
                chat.ensure_server()
                chat.load_model(model)
            self.reply(200, {"ok": True})
        except (RuntimeError, SystemExit) as e:
            self.reply(503, {"error": str(e)})

    def stream(self, name, turns, temp, use_tools, you, model, think):
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

        def send(item):
            self.wfile.write(json.dumps(item).encode() + b"\n")
            self.wfile.flush()

        # If the page hits Stop, send() fails and closing pieces ends the generation.
        pieces = chat.stream_reply(name, turns, temp, use_tools, you, model, think)
        try:
            try:
                with ollama_lock:
                    chat.ensure_server()
                    chat.load_model(model)
                for item in pieces:
                    send(item if isinstance(item, dict) else
                         {"tool": item} if isinstance(item, list) else {"text": item})
                send({"done": True})
            except (RuntimeError, SystemExit) as e:
                send({"error": str(e)})
        except ConnectionError:
            pass
        finally:
            pieces.close()


def already_running():
    try:
        with urllib.request.urlopen(ADDRESS + "/api/prompt", timeout=2) as resp:
            return json.load(resp).get("app") == "base-chat"
    except (OSError, ValueError, AttributeError):
        return False


def main():
    open_page = "--no-open" not in sys.argv
    if already_running():
        if open_page:
            webbrowser.open(ADDRESS)
        return
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Chat page: {ADDRESS}   (Ctrl-C to stop)")
    if open_page:
        webbrowser.open(ADDRESS)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
