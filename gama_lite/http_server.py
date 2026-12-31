#!/usr/bin/env python3
"""OpenAI-compatible facade for gama-lite (for GAMA harness / UI testing).
POST /v1/chat/completions -> GamaLite.answer(last user message)
"""
import json, os, sys, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gama_lite.orchestrator import GamaLite
CFG = os.environ.get("GAMA_LITE_CONFIG", "/root/work/stage_c/gama_lite_local_config.json")
PORT = int(os.environ.get("GAMA_LITE_PORT", "8905"))
g = GamaLite(config_path=CFG)

class H(BaseHTTPRequestHandler):
    def _j(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            import os
            p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chat.html")
            b = open(p, "rb").read()
            self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b); return
        if self.path.startswith("/health"):
            return self._j({"ok": True, "service": "gama-lite", "model": "gama-lite"})
        if self.path.startswith("/v1/models"):
            return self._j({"object": "list", "data": [{"id": "gama-lite", "object": "model", "owned_by": "gama"}]})
        return self._j({"err": "not found"}, 404)
    def do_POST(self):
        if not self.path.startswith("/v1/chat/completions"):
            return self._j({"err": "not found"}, 404)
        try:
            n = int(self.headers.get("Content-Length", 0)); body = json.loads(self.rfile.read(n) or b"{}")
            msgs = body.get("messages") or []
            q = ""
            for m in reversed(msgs):
                if m.get("role") == "user": q = str(m.get("content") or ""); break
            t0 = time.time()
            res = g.answer(q, top_k=int(body.get("top_k") or 0) or None) if q else {"answer": "Nema pitanja.", "citations": [], "trace": [], "contexts": []}
            dt = round(time.time() - t0, 2)
            out = {"id": "chatcmpl-" + uuid.uuid4().hex[:12], "object": "chat.completion", "created": int(time.time()),
                   "model": body.get("model") or "gama-lite",
                   "choices": [{"index": 0, "message": {"role": "assistant", "content": res.get("answer", "")}, "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                   "gama_lite": {"citations": res.get("citations", []), "trace": res.get("trace", []), "latency_s": dt,
                                 "context_ids": [c.get("id") for c in res.get("contexts", [])]}}
            return self._j(out)
        except Exception as e:
            return self._j({"err": str(e)[:300]}, 500)
    def log_message(self, *a): pass

if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
