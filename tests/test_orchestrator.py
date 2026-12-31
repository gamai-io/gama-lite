#!/usr/bin/env python3
"""End-to-end test gama-lite pipeline sa mock embedder/Qdrant/LLM serverom.

Pokretanje:
    python3 /root/work/gama-lite/tests/test_orchestrator.py
    # ili: python3 -m unittest discover -s /root/work/gama-lite/tests -v

Ne treba GPU, mreža, ni pravi modeli: sve ide na 127.0.0.1:<random port>.
"""
import json
import os
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gama_lite.orchestrator import GamaLite, INSTR, build_prompt  # noqa: E402
from gama_lite.verifier import (  # noqa: E402
    REFUSAL,
    add_days,
    calc_pdv,
    convert_unit,
    cwords,
    norm,
    solve_exact,
    validate_json_schema,
    verify,
    verify_tool_call,
)

CTX1 = "PDV u Bosni i Hercegovini iznosi 17 posto."
CTX2 = "Sarajevo je glavni grad Bosne i Hercegovine."
ANSWERS = {
    "ok": "PDV u Bosni i Hercegovini iznosi 17 posto [doc-1].",
    "bad_cite": "PDV u Bosni i Hercegovini iznosi 17 posto [doc-999].",
    "ungrounded": "Glavni grad Francuske je Pariz [doc-1].",
    "refusal": "Nema odgovora u tekstu.",
    "second": "Sarajevo je glavni grad Bosne i Hercegovine [doc-2].",
}


class MockState:
    def __init__(self):
        self.requests = []
        self.llm_replies = []
        self.hits = [
            {"id": "pt-1", "score": 0.91, "payload": {"chunk_id": "doc-1", "text": CTX1}},
            {"id": "pt-2", "score": 0.72, "payload": {"chunk_id": "doc-2", "text": CTX2}},
        ]
        self.embed_vec = [1.0] + [0.0] * 1023

    def reset_llm(self, reply_key):
        self.llm_replies = [ANSWERS[reply_key]]


STATE = MockState()


class MockHandler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_POST(self):
        ln = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(ln) or b"{}")
        STATE.requests.append({"path": self.path, "body": body})
        if self.path == "/v1/embeddings":
            inp = body.get("input")
            assert isinstance(inp, list) and len(inp) == 1, body
            return self._json({
                "object": "list",
                "model": body.get("model"),
                "data": [{"object": "embedding", "index": 0, "embedding": STATE.embed_vec}],
            })
        if self.path == "/collections/gama_test/points/search":
            vec = body.get("vector")
            if isinstance(vec, dict):
                vec = vec.get("vector")
            assert isinstance(vec, list) and len(vec) == 1024, "vector mora imati 1024 dim"
            return self._json({
                "result": STATE.hits[: int(body.get("limit", 5))],
                "status": "ok",
                "time": 0.001,
            })
        if self.path == "/v1/chat/completions":
            reply = STATE.llm_replies.pop(0) if STATE.llm_replies else ANSWERS["ok"]
            return self._json({
                "id": "mock",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply},
                             "finish_reason": "stop"}],
            })
        if self.path == "/completion":
            reply = STATE.llm_replies.pop(0) if STATE.llm_replies else ANSWERS["ok"]
            return self._json({"content": reply, "tokens_predicted": 12})
        self._json({"error": "not found", "path": self.path}, 404)


class MockPipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        STATE.requests = []
        STATE.llm_replies = []
        base = "http://127.0.0.1:%d" % self.port
        self.cfg = {
            "embedder": {"mode": "http", "url": base + "/v1/embeddings", "model": "bge-m3",
                         "dim": 1024, "normalize": True, "timeout_s": 5},
            "qdrant": {"url": base, "collection": "gama_test", "vector_size": 1024,
                       "top_k": 5, "timeout_s": 5},
            "llm": {"mode": "http", "api": "chat", "url": base + "/v1/chat/completions",
                    "model": "bschat-1.2b-Q4_K_M", "max_tokens": 64, "timeout_s": 5},
            "verifier": {"min_overlap": 0.5, "require_citation": True},
        }

    def test_end_to_end_valid_answer(self):
        STATE.reset_llm("ok")
        g = GamaLite(config=self.cfg)
        res = g.answer("Koliki je PDV u Bosni i Hercegovini?", top_k=2)
        self.assertEqual(res["answer"], ANSWERS["ok"])
        self.assertEqual(res["citations"], ["doc-1"])
        self.assertEqual(res["trace"], ["ground_ov=1.00", "accepted"])
        self.assertFalse(res["refused"])
        self.assertEqual(len(res["contexts"]), 2)
        self.assertEqual(res["contexts"][0]["chunk_id"], "doc-1")
        self.assertEqual(res["contexts"][0]["text"], CTX1)
        # provjeri da je embedder dobio pitanje
        emb = [r for r in STATE.requests if r["path"] == "/v1/embeddings"][0]
        self.assertEqual(emb["body"]["input"], ["Koliki je PDV u Bosni i Hercegovini?"])
        # provjeri da je Qdrant dobio 1024d normiran vektor i limit
        qr = [r for r in STATE.requests if r["path"].endswith("/points/search")][0]
        self.assertEqual(len(qr["body"]["vector"]), 1024)
        self.assertAlmostEqual(qr["body"]["vector"][0], 1.0, places=6)
        self.assertEqual(qr["body"]["limit"], 2)
        # provjeri da je LLM dobio RAG v3 prompt
        llm = [r for r in STATE.requests if r["path"] == "/v1/chat/completions"][0]
        prompt = llm["body"]["messages"][-1]["content"]
        self.assertIn("Odgovori na osnovu teksta.", prompt)
        self.assertIn("ID: doc-1", prompt)
        self.assertIn("Pitanje: Koliki je PDV u Bosni i Hercegovini?", prompt)
        self.assertIn("Tekst: " + CTX1, prompt)
        self.assertEqual(llm["body"]["temperature"], 0.0)

    def test_invalid_citation_is_refused(self):
        STATE.reset_llm("bad_cite")
        g = GamaLite(config=self.cfg)
        res = g.answer("Koliki je PDV?", top_k=1)
        self.assertEqual(res["answer"], REFUSAL)
        self.assertEqual(res["citations"], [])
        self.assertTrue(res["refused"])
        self.assertIn("cite_mismatch->refuse", res["trace"])
        self.assertEqual(res["raw"], ANSWERS["bad_cite"])

    def test_ungrounded_answer_is_refused(self):
        STATE.reset_llm("ungrounded")
        g = GamaLite(config=self.cfg)
        res = g.answer("Koji je glavni grad Francuske?", top_k=1)
        self.assertEqual(res["answer"], REFUSAL)
        self.assertEqual(res["citations"], [])
        self.assertTrue(res["refused"])
        self.assertIn("ground_ov=0.00", res["trace"])
        self.assertIn("ungrounded->refuse", res["trace"])

    def test_refusal_passthrough(self):
        STATE.reset_llm("refusal")
        g = GamaLite(config=self.cfg)
        res = g.answer("Nesto sto nije u tekstu", top_k=1)
        self.assertEqual(res["answer"], REFUSAL)
        self.assertEqual(res["citations"], [])
        self.assertTrue(res["refused"])
        self.assertEqual(res["trace"], ["refusal_ok"])

    def test_citation_of_second_context_accepted(self):
        STATE.reset_llm("second")
        g = GamaLite(config=self.cfg)
        res = g.answer("Koji je glavni grad Bosne i Hercegovine?", top_k=2)
        self.assertEqual(res["answer"], ANSWERS["second"])
        self.assertEqual(res["citations"], ["doc-2"])
        self.assertEqual(res["trace"], ["ground_ov=1.00", "accepted"])

    def test_dimension_mismatch_raises(self):
        STATE.reset_llm("ok")
        cfg = json.loads(json.dumps(self.cfg))
        cfg["embedder"]["dim"] = 384
        g = GamaLite(config=cfg)
        with self.assertRaises(ValueError) as cm:
            g.answer("Pitanje", top_k=1)
        self.assertIn("Dimenzija embeddinga je 1024", str(cm.exception))

    def test_completion_api_mode(self):
        STATE.reset_llm("ok")
        cfg = json.loads(json.dumps(self.cfg))
        cfg["llm"]["api"] = "completion"
        cfg["llm"]["completion_url"] = "http://127.0.0.1:%d/completion" % self.port
        g = GamaLite(config=cfg)
        res = g.answer("Koliki je PDV?", top_k=1)
        self.assertEqual(res["answer"], ANSWERS["ok"])
        comp = [r for r in STATE.requests if r["path"] == "/completion"][0]
        self.assertEqual(
            comp["body"]["prompt"],
            INSTR + "\nID: doc-1\nPitanje: Koliki je PDV?\nTekst: " + CTX1,
        )


class VerifierUnitTest(unittest.TestCase):
    def test_prompt_single_matches_rag_v3(self):
        p = build_prompt("Sta je PDV?", [{"id": "abc12345", "text": CTX1}])
        self.assertEqual(
            p,
            INSTR + "\nID: abc12345\nPitanje: Sta je PDV?\nTekst: " + CTX1,
        )

    def test_cite_mismatch(self):
        out, cites, tr = verify("PDV iznosi 17 posto [nope].", [{"id": "doc-1", "text": CTX1}])
        self.assertEqual(out, REFUSAL)
        self.assertEqual(cites, [])
        self.assertEqual(tr, ["cite_mismatch->refuse"])

    def test_no_cite(self):
        out, cites, tr = verify("PDV iznosi 17 posto.", [{"id": "doc-1", "text": CTX1}])
        self.assertEqual(out, REFUSAL)
        self.assertEqual(tr, ["no_cite->refuse"])

    def test_mixed_citation_rejected(self):
        raw = "PDV iznosi 17 posto [doc-1] i Pariz je glavni grad Francuske [doc-x]."
        out, cites, tr = verify(raw, [{"id": "doc-1", "text": CTX1}])
        self.assertEqual(out, REFUSAL)
        self.assertEqual(tr, ["cite_mismatch->refuse"])

    def test_partial_grounding_threshold(self):
        # kontekst: pdv, iznosi, posto; odgovor "PDV iznosi stopa dodatak" -> 2/4 = 0.50 accepted;
        # "PDV iznosi stopa dodatak extra" -> 2/5 = 0.40 < 0.5 refuse
        ctx = [{"id": "d", "text": "PDV iznosi 17 posto."}]
        out, _, tr = verify("PDV iznosi stopa dodatak [d].", ctx)
        self.assertEqual(tr, ["ground_ov=0.50", "accepted"])
        out, _, tr = verify("PDV iznosi stopa dodatak extra [d].", ctx)
        self.assertEqual(out, REFUSAL)
        self.assertIn("ground_ov=0.40", tr)
        self.assertIn("ungrounded->refuse", tr)

    def test_refusal_strips_cite(self):
        out, cites, tr = verify("Nema odgovora u tekstu. [doc-1]", [{"id": "doc-1", "text": CTX1}])
        self.assertEqual(out, REFUSAL)
        self.assertEqual(cites, [])
        self.assertEqual(tr, ["refusal_stripped_cite"])

    def test_empty_answer_body_refused(self):
        out, _, tr = verify("[doc-1]", [{"id": "doc-1", "text": CTX1}])
        self.assertEqual(out, REFUSAL)
        self.assertIn("empty_answer->refuse", tr)

    def test_norm_and_cwords(self):
        self.assertEqual(norm("  Šta   je Čović? "), "sta je covic")
        self.assertEqual(cwords("Šta je Čović u Bosni?"), {"sta", "covic", "bosni"})


class CalculatorTest(unittest.TestCase):
    def test_pdv_modes(self):
        self.assertEqual(calc_pdv(1000, "base"), 170.0)
        self.assertEqual(calc_pdv(1000, "total"), 1170.0)
        self.assertEqual(calc_pdv(1170, "extract"), 1000.0)
        self.assertEqual(calc_pdv(1053.53, "base"), 179.1)
        self.assertEqual(calc_pdv(1617.25, "total"), 1892.18)
        self.assertEqual(calc_pdv(2248.48, "extract"), 1921.78)
        with self.assertRaises(ValueError):
            calc_pdv(10, "nepoznato")

    def test_dates(self):
        self.assertEqual(add_days("2026-06-20", 25), "15.07.2026")
        self.assertEqual(add_days("2026-12-31", 1), "01.01.2027")

    def test_units(self):
        self.assertEqual(convert_unit(88.98, "km", "m"), 88980.0)
        self.assertEqual(convert_unit(1.5, "kg", "g"), 1500.0)
        self.assertEqual(convert_unit(2, "h", "min"), 120.0)
        self.assertEqual(convert_unit(0.5, "l", "ml"), 500.0)
        with self.assertRaises(ValueError):
            convert_unit(1, "km", "kg")

    def test_solve_exact_on_oracle_box_rows(self):
        self.assertEqual(
            solve_exact({"kind": "pdv", "question": "Koliki je PDV (17%) na osnovicu 1053.53 KM?",
                         "params": {"base": 1053.53}}),
            179.1,
        )
        self.assertEqual(
            solve_exact({"kind": "pdv", "question": "Koliko ukupno iznosi račun bez PDV-a 1617.25 KM sa PDV-om 17%?",
                         "params": {"base": 1617.25}}),
            1892.18,
        )
        self.assertEqual(
            solve_exact({"kind": "pdv", "question": "Cijena sa PDV-om je 2248.48 KM. Kolika je osnovica bez PDV-a (17%)?",
                         "params": {"total": 2248.48}}),
            1921.78,
        )
        self.assertEqual(
            solve_exact({"kind": "percent", "question": "Proizvod košta 4728.71 KM i ima popust 20%. Koliko košta poslije popusta?",
                         "params": {"price": 4728.71, "discount": 20}}),
            3782.97,
        )
        self.assertEqual(
            solve_exact({"kind": "unit", "question": "Pretvori 88.98 km u m.",
                         "params": {"value": 88.98, "from": "km", "to": "m"}}),
            88980.0,
        )
        self.assertEqual(
            solve_exact({"kind": "date", "question": "Koji datum je 25 dana poslije 20.06.2026?",
                         "params": {"base": "2026-06-20", "days": 25}}),
            "15.07.2026",
        )

    def test_solve_exact_on_full_bs_exact_if_present(self):
        path = "/root/work/deep_research_loop/bs_eval/bs_exact.jsonl"
        if not os.path.exists(path):
            self.skipTest("bs_exact.jsonl nije dostupan")
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(l) for l in f if l.strip()]
        ok = 0
        for d in rows:
            got = solve_exact(d)
            exp = d["answer_num"]
            good = (got == exp) if isinstance(exp, str) else abs(float(got) - float(exp)) < 0.011
            ok += int(good)
        self.assertEqual(ok, len(rows), "bs_exact: %d/%d" % (ok, len(rows)))


class JsonSchemaTest(unittest.TestCase):
    SCHEMA = {
        "type": "object",
        "required": ["name", "arguments"],
        "properties": {
            "name": {"type": "string", "enum": ["rezervisi_sto", "posalji_email"]},
            "arguments": {
                "type": "object",
                "required": ["datum"],
                "properties": {
                    "datum": {"type": "string", "minLength": 8},
                    "osobe": {"type": "integer", "minimum": 1, "maximum": 20},
                },
                "additionalProperties": False,
            },
        },
        "additionalProperties": False,
    }

    def test_valid_tool_call(self):
        raw = '```json\n{"name": "rezervisi_sto", "arguments": {"datum": "15.12.2026", "osobe": 4}}\n```'
        ok, obj, tr = verify_tool_call(raw, self.SCHEMA)
        self.assertTrue(ok, tr)
        self.assertEqual(obj["name"], "rezervisi_sto")
        self.assertEqual(tr, ["codefence_stripped", "schema_ok"])

    def test_invalid_tool_call(self):
        ok, obj, tr = verify_tool_call(
            '{"name": "rezervisi_sto", "arguments": {"datum": "15", "osobe": 50, "x": 1}}',
            self.SCHEMA,
        )
        self.assertFalse(ok)
        self.assertEqual(obj["name"], "rezervisi_sto")
        self.assertTrue(any("schema_invalid" in t for t in tr))
        self.assertTrue(any("minLength" in t for t in tr))
        self.assertTrue(any("maximum" in t for t in tr))
        self.assertTrue(any("additional property" in t for t in tr))

    def test_broken_json(self):
        ok, obj, tr = verify_tool_call("nije json uopste", self.SCHEMA)
        self.assertFalse(ok)
        self.assertIsNone(obj)
        self.assertEqual(tr, ["invalid_json->reject"])

    def test_schema_errors_direct(self):
        ok, errs = validate_json_schema({"a": "x"}, {"type": "object", "required": ["a", "b"]})
        self.assertFalse(ok)
        self.assertEqual(len(errs), 1)
        self.assertIn("missing required 'b'", errs[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
