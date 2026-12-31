#!/usr/bin/env python3
"""hybrid_retrieve_v4.py — Stage C hybrid retrieval (SQLite FTS5 BM25 + Qdrant v2 dense CLS) on in-corpus 100 queries.
Outputs stats + v4_hybrid retrieval JSONL + prompts/meta for 2.4B v9 generation (short 8-hex IDs).
"""
import json, re, time, sqlite3, hashlib, unicodedata, urllib.request, os
from sentence_transformers import SentenceTransformer

MD = "/root/.cache/huggingface/hub/models--BAAI--bge-m3/snapshots/5617a9f61b028005a4858fdac845db406aefb181"
DB = "/root/work/rag_massive/bhs_fts5.db"
QDRANT = "http://127.0.0.1:6333"
COL = "gama_bhs_massive_v2"
INSTR = ("Odgovori na osnovu teksta. Ako odgovor nije u tekstu, reci tačno: Nema odgovora u tekstu. "
         "Ne izmišljaj. Na kraju odgovora obavezno navedi izvor u obliku [ID], koristeći tačan ID iz zaglavlja.")
STOP = set("i u na se da je su za od sa iz do po o a ali kao šta koji koja koje prema tekstu nije li te toga tome navodi pojmu piše kaže".split())


def norm(s):
    s = unicodedata.normalize("NFKD", str(s or ""))
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return re.sub(r"\s+", " ", s).strip()


def content_terms(q):
    ws = re.findall(r"[A-Za-zČĆŠŽĐčćšžđ0-9\-]{3,}", q)
    terms = []
    for w in ws:
        lw = norm(w).strip("-")
        if lw and lw not in STOP and lw not in terms:
            terms.append(lw)
    return terms[:12]


def fts_search(con, q, limit=20):
    terms = content_terms(q)
    if not terms:
        return []
    match = " OR ".join('"%s"' % t.replace('"', '') for t in terms)
    try:
        rows = con.execute("SELECT chunk_id, text, bm25(chunks) AS sc FROM chunks WHERE chunks MATCH ? ORDER BY sc LIMIT ?", (match, limit)).fetchall()
    except Exception:
        return []
    return [{"chunk_id": r[0], "text": r[1], "score": r[2]} for r in rows]


def dense_search(m, q, limit=20):
    v = m.encode([q], normalize_embeddings=True, show_progress_bar=False)[0].tolist()
    body = json.dumps({"vector": v, "limit": limit, "with_payload": True,
                       "params": {"quantization": {"rescore": True, "oversampling": 3.0}}}).encode()
    req = urllib.request.Request(f"{QDRANT}/collections/{COL}/points/search", data=body,
                                 headers={"Content-Type": "application/json"})
    res = json.load(urllib.request.urlopen(req, timeout=60))["result"]
    return [{"chunk_id": (h.get("payload") or {}).get("chunk_id"), "text": (h.get("payload") or {}).get("text", ""),
             "score": round(float(h["score"]), 4)} for h in res]


def sid(cid):
    return hashlib.md5(str(cid).encode()).hexdigest()[:8]


def main():
    rows = [json.loads(l) for l in open("/root/work/stage_c/incorpus_retrieval.jsonl", encoding="utf-8")]
    con = sqlite3.connect(DB)
    m = SentenceTransformer(MD, device="cpu")
    hits1 = hits5 = ansin = 0
    out = []
    t0 = time.time()
    for i, r in enumerate(rows):
        lex = fts_search(con, r["question"], 20)
        den = dense_search(m, r["question"], 20)
        rrf = {}
        for rank, h in enumerate(lex):
            cid = h["chunk_id"]
            rrf.setdefault(cid, {"chunk_id": cid, "text": h["text"], "rrf": 0.0, "lex_rank": rank + 1, "dense_rank": None})
            rrf[cid]["rrf"] += 1.0 / (60 + rank + 1)
        for rank, h in enumerate(den):
            cid = h["chunk_id"]
            if cid not in rrf:
                rrf.setdefault(cid, {"chunk_id": cid, "text": h["text"], "rrf": 0.0, "lex_rank": None, "dense_rank": rank + 1})
            rrf[cid]["rrf"] += 1.0 / (60 + rank + 1)
            rrf[cid]["dense_rank"] = rank + 1
        ranked = sorted(rrf.values(), key=lambda x: -x["rrf"])
        top = ranked[0]
        cids = [x["chunk_id"] for x in ranked]
        same1 = top["chunk_id"] == r["chunk_id"]
        in5 = r["chunk_id"] in cids[:5]
        t1 = norm(top["text"]); a = norm(r["answer"])
        ain = a in t1 or a.rstrip(".") in t1
        hits1 += same1; hits5 += in5; ansin += ain
        out.append({"id": r["id"], "gold": r["chunk_id"], "question": r["question"], "answer": r["answer"],
                    "hit1": bool(same1), "hit5": bool(in5), "ans_in_top1": bool(ain),
                    "lex_top1": lex[0]["chunk_id"] if lex else None, "dense_top1": den[0]["chunk_id"] if den else None,
                    "top1_chunk_id": top["chunk_id"], "top1_sid": sid(top["chunk_id"]), "top1_text": top["text"],
                    "top5": [{"chunk_id": x["chunk_id"], "rrf": round(x["rrf"], 5), "lex_rank": x["lex_rank"], "dense_rank": x["dense_rank"]} for x in ranked[:5]]})
        if (i + 1) % 20 == 0:
            print(json.dumps({"done": i + 1, "n": len(rows), "hit1": hits1, "hit5": hits5, "ansin": ansin, "sec": round(time.time() - t0, 1)}), flush=True)
    n = len(out)
    stats = {"n": n, "hit@1_chunk": round(hits1 / n, 4), "hit@5_chunk": round(hits5 / n, 4),
             "gold_answer_in_top1": round(ansin / n, 4), "sec": round(time.time() - t0, 1), "retriever": "FTS5_BM25_OR + Qdrant_BQ_dense_rescore_os3 RRF"}
    json.dump(stats, open("/root/work/stage_c/incorpus_stats_v4_hybrid.json", "w"), indent=1)
    print("HYBRID_STATS " + json.dumps(stats), flush=True)
    with open("/root/work/stage_c/incorpus_retrieval_v4_hybrid.jsonl", "w", encoding="utf-8") as f:
        for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # prompts + meta for 2.4B v9
    with open("/root/work/stage_c/incorpus_prompts_v4.jsonl", "w", encoding="utf-8") as fp, \
         open("/root/work/stage_c/incorpus_meta_v4.jsonl", "w", encoding="utf-8") as fm:
        for r in out:
            cid = r["top1_sid"]; text = r["top1_text"]
            prompt = f"{INSTR}\nID: {cid}\nPitanje: {r['question']}\nTekst: {text}"
            fp.write(json.dumps({"id": str(r["id"]), "prompt": prompt}, ensure_ascii=False) + "\n")
            fm.write(json.dumps({"id": str(r["id"]), "kind": "answerable", "question": r["question"],
                                 "answer": r["answer"], "chunk_id": cid, "text": text,
                                 "gold_chunk_id": r["gold"], "hit1": r["hit1"], "hit5": r["hit5"],
                                 "ans_in_top1": r["ans_in_top1"]}, ensure_ascii=False) + "\n")
    print("HYBRID_BUILT", flush=True)


if __name__ == "__main__":
    main()
