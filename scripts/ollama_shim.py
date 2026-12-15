#!/usr/bin/env python3
"""Metrics shim in front of an ollama server, for use as a kvrouter backend.

ollama exposes no Prometheus /metrics endpoint, so kvrouter's scraper marks a bare
ollama replica unhealthy (and then returns 503). This shim:

  * serves GET /metrics with `vllm:num_requests_running` = requests it is currently
    proxying and `vllm:num_requests_waiting` 0 (parsed by kvrouter's AutoAdapter), and
  * transparently streams every other request/response (SSE included) to ollama.

It reports no KV-cache / prefix-cache telemetry (ollama does not expose any), so routing
against it is driven by prefix affinity + in-flight load only.

Usage: ollama_shim.py --listen 127.0.0.1:19000 --upstream http://127.0.0.1:11434
"""
import argparse
import http.client
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te",
       "trailer", "transfer-encoding", "upgrade"}


class Shim(BaseHTTPRequestHandler):
    # HTTP/1.0: response bodies are close-delimited, so streamed (chunked) upstream
    # bodies can be relayed verbatim without re-chunking.
    protocol_version = "HTTP/1.0"
    upstream = None
    lock = threading.Lock()
    running = 0

    def log_message(self, *_):
        pass

    def do_GET(self):
        if self.path.split("?")[0] == "/metrics":
            with Shim.lock:
                n = Shim.running
            body = (f"# TYPE vllm:num_requests_running gauge\nvllm:num_requests_running {n}\n"
                    f"# TYPE vllm:num_requests_waiting gauge\nvllm:num_requests_waiting 0\n").encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self._forward("GET")

    def do_POST(self):
        self._forward("POST")

    def _forward(self, method):
        u = Shim.upstream
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else None
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP and k.lower() != "host"}
        conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=600)
        with Shim.lock:
            Shim.running += 1
        try:
            conn.request(method, self.path, body, headers)
            resp = conn.getresponse()
            self.send_response(resp.status)
            for k, v in resp.getheaders():
                if k.lower() not in HOP:
                    self.send_header(k, v)
            self.end_headers()
            while True:
                chunk = resp.read1(65536)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass  # client went away: closing conn below aborts the ollama generation.
        except OSError as exc:
            try:
                self.send_error(502, f"upstream error: {exc}")
            except OSError:
                pass
        finally:
            conn.close()
            with Shim.lock:
                Shim.running -= 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--listen", required=True, help="host:port to bind")
    ap.add_argument("--upstream", required=True, help="ollama base URL, e.g. http://127.0.0.1:11434")
    a = ap.parse_args()
    Shim.upstream = urllib.parse.urlparse(a.upstream)
    host, _, port = a.listen.rpartition(":")
    ThreadingHTTPServer((host or "127.0.0.1", int(port)), Shim).serve_forever()


if __name__ == "__main__":
    main()
