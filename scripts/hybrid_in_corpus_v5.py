#!/usr/bin/env python3
"""hybrid_in_corpus_v5.py — build a discriminating in-corpus retrieval test set (rare entities) and run hybrid retrieval:
FTS5 BM25 (exact phrase) + Qdrant v2 dense (BQ rescore os=3) with RRF.
Outputs stats + prompts/meta for 2.4B v9 Stage C e2e.
"""
import json, re, time, sqlite3, hashlib, unicodedata, urllib.request, glob, random
from sentence_transformers import SentenceTransformer

MD = "/root/.cache/huggingface/hub/models--BAAI--bge-m3/snapshots/5617a9f61b028005a4858fdac845db406aefb181"
DB = "/root/work/rag_massive/bhs_fts5.db"
QDRANT = "http://127.0.0.1:6333"
COL = "gama_bhs_massive_v2"
INSTR = ("Odgovori na osnovu teksta. Ako odgovor nije u tekstu, reci tačno: Nema odgovora u tekstu. "
         "Ne izmišljaj. Na kraju odgovora obavezno navedi izvor u obliku [ID], koristeći tačan ID iz zaglavlja.")
STOP = set("i u na se da je su za od sa iz do po o a ali kao šta koji koja koje prema tekstu nije li te toga tome".split())


def norm(s):
    s = unicodedata.normalize("NFKD", str(s or ""))
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return re.sub(r"\s+", " ", s).strip()


def sid(cid):
    return hashlib.md5(str(cid).encode()).hexdigest()[:8]


def main():
    con = sqlite3.connect(DB)
    q = "SELECT count(*) FROM chunks WHERE chunks MATCH ?"
    rng = random.Random(2026123102)
    picked = []; seen = set()
    files = sorted(glob.glob("/root/work/rag_massive/emb_10m/rank*_chunks.jsonl"))
    # sample chunks deterministically: every 50000th line from each rank until 600 candidates
    cand = []
    for fn in files:
        with open(fn, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i % 47000 != 12345:
                    continue
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                txt = re.sub(r"\s+", " ", str(d.get("text") or "")).strip()
                if not (450 <= len(txt) <= 1300): continue
                if sum(1 for c in txt if "\u0400" <= c <= "\u04ff") > 0.05 * len(txt): continue
                if ">>>" in txt or "http" in txt or "<<" in txt: continue
                cand.append((d.get("id"), txt))
                if len(cand) >= 900: break
        if len(cand) >= 900: break
    rng.shuffle(cand)
    print("candidates", len(cand), flush=True)
    for cid, txt in cand:
        if len(picked) >= 100: break
        if cid in seen: continue
        # find rare capitalized phrase (2-3 words) in a decent sentence
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", txt) if 45 <= len(s.strip()) <= 260]
        found = None
        for s in sents[:8]:
            for m in re.finditer(r"([A-ZČĆŠŽĐ][a-zčćšžđA-Z0-9\-]{2,}(?:\s+[A-ZČĆŠŽĐ][a-zčćšžđA-Z0-9\-]{2,}){1,2})", s):
                ent = m.group(1).strip()
                if len(ent) < 8: continue
                if ent.lower() in STOP: continue
                # check rarity via FTS count
                try:
                    n = con.execute(q, ('"%s"' % ent.replace('"', ' ').lower(),)).fetchone()[0]
                except Exception:
                    continue
                if 1 <= n <= 8:
                    found = (ent, s); break
            if found: break
        if not found: continue
        ent, sent = found
        seen.add(cid)
        ans = sent if sent.endswith((".", "!", "?")) else sent + "."
        picked.append({"id": cid, "chunk_id": cid, "chunk_row_id": sid(cid), "entity": ent,
                       "question": f"Šta se prema tekstu navodi o pojmu {ent}?",
                       "answer": ans, "text": txt, "fts_df": n})
        if len(picked) % 10 == 0: print("picked", len(picked), flush=True)
    print("picked_total", len(picked), flush=True)
    # batch embed questions
    m = SentenceTransformer(MD, device="cpu")
    t0 = time.time()
    vecs = m.encode([r["question"] for r in picked], batch_size=8, normalize_embeddings=True, show_progress_bar=False)
    print("embed_sec", round(time.time() - t0, 1), flush=True)

    def dense(v, k=20):
        body = json.dumps({"vector": v, "limit": k, "with_payload": True,
                           "params": {"quantization": {"rescore": True, "oversampling": 3.0}}}).encode()
        req = urllib.request.Request(f"{QDRANT}/collections/{COL}/points/search", data=body,
                                     headers={"Content-Type": "application/json"})
        res = json.load(urllib.request.urlopen(req, timeout=60))["result"]
        return [{"chunk_id": (h.get("payload") or {}).get("chunk_id"), "text": (h.get("payload") or {}).get("text", "")} for h in res]

    def lex_search(ent, k=20):
        # exact phrase first, fallback OR terms
        for match in ['"%s"' % ent.replace('"', ' ').lower(), " OR ".join('"%s"' % w for w in norm(ent).split() if len(w) > 2)]:
            try:
                rows = con.execute("SELECT chunk_id, text FROM chunks WHERE chunks MATCH ? ORDER BY bm25(chunks) LIMIT ?", (match, k)).fetchall()
                if rows: return [{"chunk_id": r[0], "text": r[1]} for r in rows]
            except Exception:
                continue
        return []

    hits1 = hits5 = ansin = lex1 = dense1 = 0
    out = []
    t1 = time.time()
    for r, v in zip(picked, vecs):
        lex = lex_search(r["entity"], 20)
        den = dense(v.tolist(), 20)
        rrf = {}
        for rank, h in enumerate(lex):
            cid = h["chunk_id"]
            rrf.setdefault(cid, {"chunk_id": cid, "text": h["text"], "rrf": 0.0, "lex_rank": None, "dense_rank": None})
            rrf[cid]["rrf"] += 1.0 / (60 + rank + 1); rrf[cid]["lex_rank"] = rank + 1
        for rank, h in enumerate(den):
            cid = h["chunk_id"]
            rrf.setdefault(cid, {"chunk_id": cid, "text": h["text"], "rrf": 0.0, "lex_rank": None, "dense_rank": None})
            rrf[cid]["rrf"] += 1.0 / (60 + rank + 1); rrf[cid]["dense_rank"] = rank + 1
        ranked = sorted(rrf.values(), key=lambda x: -x["rrf"])
        top = ranked[0]
        same1 = top["chunk_id"] == r["chunk_id"]
        in5 = any(x["chunk_id"] == r["chunk_id"] for x in ranked[:5])
        t1n = norm(top["text"]); a = norm(r["answer"])
        ain = a in t1n or a.rstrip(".") in t1n
        l1 = bool(lex) and lex[0]["chunk_id"] == r["chunk_id"]
        d1 = bool(den) and den[0]["chunk_id"] == r["chunk_id"]
        hits1 += same1; hits5 += in5; ansin += ain; lex1 += l1; dense1 += d1
        out.append({**{k: r[k] for k in ("id", "chunk_id", "entity", "question", "answer", "fts_df")},
                    "hit1": bool(same1), "hit5": bool(in5), "ans_in_top1": bool(ain), "lex_hit1": l1, "dense_hit1": d1,
                    "top1_chunk_id": top["chunk_id"], "top1_sid": sid(top["chunk_id"]), "top1_text": top["text"],
                    "top5": [{"chunk_id": x["chunk_id"], "rrf": round(x["rrf"], 5), "lex_rank": x["lex_rank"], "dense_rank": x["dense_rank"]} for x in ranked[:5]]})
    n = len(out)
    stats = {"n": n, "hit@1_chunk": round(hits1 / max(1, n), 4), "hit@5_chunk": round(hits5 / max(1, n), 4),
             "gold_answer_in_top1": round(ansin / max(1, n), 4), "lex_hit@1": round(lex1 / max(1, n), 4),
             "dense_hit@1": round(dense1 / max(1, n), 4), "retrieval_sec": round(time.time() - t1, 1),
             "retriever": "FTS5_BM25_exact_phrase + Qdrant_BQ_dense_rescore_os3 RRF"}
    json.dump(stats, open("/root/work/stage_c/incorpus_stats_v5_hybrid.json", "w"), indent=1)
    print("HYBRID_V5_STATS " + json.dumps(stats), flush=True)
    with open("/root/work/stage_c/incorpus_retrieval_v5_hybrid.jsonl", "w", encoding="utf-8") as f:
        for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open("/root/work/stage_c/incorpus_prompts_v5.jsonl", "w", encoding="utf-8") as fp, \
         open("/root/work/stage_c/incorpus_meta_v5.jsonl", "w", encoding="utf-8") as fm:
        for r in out:
            cid = r["top1_sid"]; text = r["top1_text"]
            prompt = f"{INSTR}\nID: {cid}\nPitanje: {r['question']}\nTekst: {text}"
            fp.write(json.dumps({"id": r["id"], "prompt": prompt}, ensure_ascii=False) + "\n")
            fm.write(json.dumps({"id": r["id"], "kind": "answerable", "question": r["question"],
                                 "answer": r["answer"], "chunk_id": cid, "text": text,
                                 "gold_chunk_id": r["chunk_id"], "hit1": r["hit1"], "hit5": r["hit5"],
                                 "ans_in_top1": r["ans_in_top1"]}, ensure_ascii=False) + "\n")
    print("HYBRID_V5_BUILT", flush=True)


if __name__ == "__main__":
    main()
