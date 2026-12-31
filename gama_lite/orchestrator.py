#!/usr/bin/env python3
"""GamaLite orchestrator: embed upit -> Qdrant pretraga -> RAG v3 prompt ->
llama.cpp (OpenAI-kompatibilni) generator -> ELIZA-BOX verifier.

Sve preko HTTP-a (stdlib urllib, bez dodatnih zavisnosti za HTTP put).
Moguć i lokalni embedder (mode="local", transformers/torch) ako je potrebno.

Javni ugovor:
    g = GamaLite(config_path="gama_lite/config.example.json")
    res = g.answer("Pitanje", top_k=5)
    # res = {"answer": str, "citations": list[str], "trace": list[str],
    #        "contexts": list[dict], "raw": str, "prompt": str,
    #        "refused": bool, "timings": dict}
"""
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from hashlib import md5

from .verifier import REFUSAL, verify

# Isti instrukcioni prefiks kao Stage C / RAG v3 treninzima (build_prompts.py).
INSTR = (
    "Odgovori na osnovu teksta. Ako odgovor nije u tekstu, reci tačno: Nema odgovora u tekstu. "
    "Ne izmišljaj. Na kraju odgovora obavezno navedi izvor u obliku [ID], koristeći tačan ID iz zaglavlja."
)

DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.example.json")

DEFAULTS = {
    "embedder": {
        "mode": "http",
        "url": "http://127.0.0.1:8064/v1/embeddings",
        "model": "bge-m3",
        "dim": 1024,
        "pooling": "cls",
        "normalize": True,
        "timeout_s": 30,
        "local_model_path": "",
    },
    "qdrant": {
        "url": "http://127.0.0.1:6333",
        "collection": "gama_bhs_massive_v2",
        "vector_name": None,
        "vector_size": 1024,
        "distance": "Cosine",
        "top_k": 5,
        "timeout_s": 30,
    },
    "llm": {
        "mode": "http",
        "api": "chat",
        "url": "http://127.0.0.1:8904/v1/chat/completions",
        "completion_url": "http://127.0.0.1:8904/completion",
        "model": "bschat-1.2b-Q4_K_M",
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": 128,
        "timeout_s": 120,
        "system": "",
    },
    "verifier": {
        "refusal": REFUSAL,
        "min_overlap": 0.5,
        "require_citation": True,
    },
}


def _deep_merge(base, override):
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _post_json(url, body, timeout=30):
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = e.read().decode("utf-8", "replace")[:500]
        except Exception:
            pass
        raise RuntimeError("HTTP %s %s: %s" % (e.code, url, detail)) from None
    except urllib.error.URLError as e:
        raise RuntimeError("Ne mogu do %s: %s" % (url, e.reason)) from None
    try:
        return json.loads(raw)
    except Exception as e:
        raise RuntimeError("Nevalidan JSON iz %s: %s (početak: %r)" % (url, e, raw[:200])) from None


def _normalize(vec, eps=1e-12):
    n = math.sqrt(sum(float(x) * float(x) for x in vec))
    if n < eps:
        raise ValueError("Embedding vektor je nula (norm < %g)" % eps)
    return [float(x) / n for x in vec]


def _short_sid(s):
    return md5(str(s).encode("utf-8")).hexdigest()[:8]


def build_prompt(question, contexts):
    """Sastavlja RAG v3 prompt.

    Za top_k=1 je bajt-identičan formatu iz /root/work/stage_c/build_prompts.py:
        {INSTR}\\nID: {cid}\\nPitanje: {q}\\nTekst: {text}

    Za više konteksta (top_k>1): isti INSTR, zatim blokovi
        ID: {cid}\\nPitanje: {q}\\nTekst: {text}
        ID: {cid2}\\nTekst: {text2}
    tj. pitanje je u prvom bloku (kao u single-ID treningu), a dodatni
    konteksti su odvojeni praznim redom sa svojim ID-em.
    """
    if not contexts:
        return f"{INSTR}\nPitanje: {question}\nTekst: "
    first = contexts[0]
    cid = first.get("id", first.get("chunk_id"))
    text = first.get("text", "")
    parts = [f"{INSTR}\nID: {cid}\nPitanje: {question}\nTekst: {text}"]
    for c in contexts[1:]:
        ccid = c.get("id", c.get("chunk_id"))
        ctext = c.get("text", "")
        parts.append(f"ID: {ccid}\nTekst: {ctext}")
    return "\n\n".join(parts)


class GamaLite:
    def __init__(self, config=None, config_path=None):
        cfg = {}
        path = config_path
        if path is None and config is None:
            path = DEFAULT_CONFIG_PATH
        if path is not None:
            with open(path, encoding="utf-8") as f:
                cfg = json.load(f)
        if config:
            cfg = _deep_merge(cfg, config)
        self.config = _deep_merge(DEFAULTS, cfg)
        self._local_model = None
        self._local_tok = None

    # ------------------------------------------------------------------ embed
    def embed(self, text):
        ecfg = self.config["embedder"]
        mode = (ecfg.get("mode") or "http").lower()
        if mode == "http":
            body = {"model": ecfg.get("model") or "bge-m3", "input": [str(text)]}
            resp = _post_json(ecfg["url"], body, timeout=float(ecfg.get("timeout_s", 30)))
            vec = self._parse_embed_response(resp)
        elif mode == "local":
            vec = self._local_embed([str(text)])[0]
        else:
            raise ValueError("Nepoznat embedder.mode: %r (http|local)" % (mode,))

        vec = [float(x) for x in vec]
        dim = ecfg.get("dim")
        if dim and len(vec) != int(dim):
            raise ValueError(
                "Dimenzija embeddinga je %d, a config kaže %s (embedder.model=%s) — "
                "Qdrant kolekcija mora imati istu dimenziju."
                % (len(vec), dim, ecfg.get("model"))
            )
        if ecfg.get("normalize", True):
            vec = _normalize(vec)
        return vec

    @staticmethod
    def _parse_embed_response(resp):
        if isinstance(resp, dict):
            if "data" in resp and isinstance(resp["data"], list) and resp["data"]:
                d0 = resp["data"][0]
                if isinstance(d0, dict) and "embedding" in d0:
                    return d0["embedding"]
            if "embeddings" in resp and isinstance(resp["embeddings"], list) and resp["embeddings"]:
                return resp["embeddings"][0]
            if "embedding" in resp:
                return resp["embedding"]
        raise RuntimeError("Ne mogu parsirati embedding odgovor: %r" % (str(resp)[:200],))

    def _local_embed(self, texts):
        ecfg = self.config["embedder"]
        path = ecfg.get("local_model_path")
        if not path or not os.path.isdir(path):
            raise RuntimeError("embedder.mode=local ali local_model_path ne postoji: %r" % (path,))
        try:
            import torch
            import torch.nn.functional as F
            from transformers import AutoModel, AutoTokenizer
        except Exception as e:
            raise RuntimeError("Lokalni embedder traži torch+transformers: %s" % e) from None

        if self._local_model is None:
            self._local_tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
            self._local_model = AutoModel.from_pretrained(
                path, trust_remote_code=True, dtype=torch.float32
            ).eval()
        pooling = (ecfg.get("pooling") or "cls").lower()
        maxlen = int(ecfg.get("max_length", 512))
        with torch.no_grad():
            b = self._local_tok(
                texts, padding=True, truncation=True, max_length=maxlen, return_tensors="pt"
            )
            h = self._local_model(**b).last_hidden_state.float()
            if pooling == "cls":
                v = h[:, 0]
            else:
                m = b["attention_mask"].unsqueeze(-1).float()
                v = (h * m).sum(1) / m.sum(1).clamp(min=1e-6)
            v = F.normalize(v, dim=-1)
        return v.cpu().numpy().tolist()

    # ----------------------------------------------------------------- search
    def search(self, vector, top_k=None):
        qcfg = self.config["qdrant"]
        k = int(top_k if top_k is not None else qcfg.get("top_k", 5))
        col = qcfg["collection"]
        url = "%s/collections/%s/points/search" % (qcfg["url"].rstrip("/"), col)
        vname = qcfg.get("vector_name")
        if vname:
            vec_field = {"name": vname, "vector": vector}
        else:
            vec_field = vector
        body = {"vector": vec_field, "limit": k, "with_payload": True}
        if qcfg.get("score_threshold") is not None:
            body["score_threshold"] = qcfg["score_threshold"]
        bq = qcfg.get("bq") or {}
        if isinstance(bq, dict) and bq.get("rescore"):
            body["params"] = {"quantization": {"rescore": True, "oversampling": float(bq.get("oversampling", 3.0))}}
        resp = _post_json(url, body, timeout=float(qcfg.get("timeout_s", 30)))
        hits = resp.get("result") if isinstance(resp, dict) else None
        if hits is None:
            raise RuntimeError("Neočekivan Qdrant odgovor: %r" % (str(resp)[:200],))
        contexts = []
        for h in hits:
            payload = h.get("payload") or {}
            text = payload.get("text")
            if text is None:
                text = payload.get("content", payload.get("chunk", ""))
            cid = payload.get("chunk_id")
            if cid is None:
                cid = payload.get("sid")
            if cid is None:
                cid = str(h.get("id", ""))
            cid = str(cid)
            ctx = {
                "id": cid,
                "chunk_id": cid,
                "score": float(h.get("score", 0.0)),
                "text": str(text or ""),
            }
            if payload.get("title"):
                ctx["title"] = payload["title"]
            contexts.append(ctx)
        return contexts

    # --------------------------------------------------------------- generate
    def generate(self, prompt):
        lcfg = self.config["llm"]
        mode = (lcfg.get("mode") or "http").lower()
        if mode != "http":
            raise ValueError("Nepoznat llm.mode: %r (samo http)" % (mode,))
        api = (lcfg.get("api") or "chat").lower()
        timeout = float(lcfg.get("timeout_s", 120))
        if api == "chat":
            messages = []
            if lcfg.get("system"):
                messages.append({"role": "system", "content": lcfg["system"]})
            messages.append({"role": "user", "content": prompt})
            body = {
                "model": lcfg.get("model", "bschat-1.2b-Q4_K_M"),
                "messages": messages,
                "temperature": float(lcfg.get("temperature", 0.0)),
                "top_p": float(lcfg.get("top_p", 1.0)),
                "max_tokens": int(lcfg.get("max_tokens", 128)),
                "stream": False,
            }
            resp = _post_json(lcfg["url"], body, timeout=timeout)
            try:
                return str(resp["choices"][0]["message"]["content"]).strip()
            except Exception:
                raise RuntimeError("Neočekivan chat odgovor: %r" % (str(resp)[:300],)) from None
        elif api == "ollama":
            url = lcfg.get("url") or "http://127.0.0.1:11434/api/generate"
            body = {
                "model": lcfg.get("model", "gamalite"),
                "prompt": "Korisnik: " + prompt + "\nAsistent:",
                "stream": False,
                "options": {
                    "num_predict": int(lcfg.get("max_tokens", 128)),
                    "temperature": float(lcfg.get("temperature", 0.0)),
                    "num_ctx": int(lcfg.get("num_ctx", 4096)),
                },
            }
            resp = _post_json(url, body, timeout=timeout)
            if isinstance(resp, dict) and "response" in resp:
                return str(resp["response"]).strip()
            raise RuntimeError("Neočekivan ollama odgovor: %r" % (str(resp)[:300],))
        elif api == "completion":
            url = lcfg.get("completion_url") or lcfg["url"].rsplit("/v1/", 1)[0] + "/completion"
            body = {
                "prompt": prompt,
                "temperature": float(lcfg.get("temperature", 0.0)),
                "top_p": float(lcfg.get("top_p", 1.0)),
                "n_predict": int(lcfg.get("max_tokens", 128)),
                "stream": False,
            }
            resp = _post_json(url, body, timeout=timeout)
            if isinstance(resp, dict) and "content" in resp:
                return str(resp["content"]).strip()
            try:
                return str(resp["choices"][0]["text"]).strip()
            except Exception:
                raise RuntimeError("Neočekivan completion odgovor: %r" % (str(resp)[:300],)) from None
        raise ValueError("Nepoznat llm.api: %r (chat|completion)" % (api,))

    # ------------------------------------------------------------------ answer
    def answer(self, question, top_k=None):
        vcfg = self.config["verifier"]
        refusal = vcfg.get("refusal", REFUSAL)
        min_overlap = float(vcfg.get("min_overlap", 0.5))
        require_citation = bool(vcfg.get("require_citation", True))

        t0 = time.time()
        t_emb = t_ret = t_gen = 0.0

        a = time.time()
        vec = self.embed(question)
        t_emb = time.time() - a

        b = time.time()
        contexts = self.search(vec, top_k=top_k)
        t_ret = time.time() - b

        if not contexts:
            return {
                "answer": refusal,
                "citations": [],
                "trace": ["no_contexts->refuse"],
                "contexts": [],
                "raw": "",
                "prompt": "",
                "refused": True,
                "timings": {
                    "embed_s": round(t_emb, 4),
                    "retrieve_s": round(t_ret, 4),
                    "generate_s": 0.0,
                    "total_s": round(time.time() - t0, 4),
                },
            }

        prompt = build_prompt(question, contexts)

        c = time.time()
        raw = self.generate(prompt)
        t_gen = time.time() - c

        final, citations, trace = verify(
            raw,
            contexts,
            min_overlap=min_overlap,
            refusal=refusal,
            require_citation=require_citation,
        )
        return {
            "answer": final,
            "citations": citations,
            "trace": trace,
            "contexts": contexts,
            "raw": raw,
            "prompt": prompt,
            "refused": final == refusal,
            "timings": {
                "embed_s": round(t_emb, 4),
                "retrieve_s": round(t_ret, 4),
                "generate_s": round(t_gen, 4),
                "total_s": round(time.time() - t0, 4),
            },
        }


__all__ = ["GamaLite", "INSTR", "build_prompt", "DEFAULT_CONFIG_PATH", "_short_sid"]
