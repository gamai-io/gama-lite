#!/usr/bin/env python3
"""Stage C retrieval test on gama_bhs_massive_v2 (CLS bge-m3, 1024d fp16). Queries embedded with CLS SentenceTransformer."""
import json, re, time, unicodedata, urllib.request
from sentence_transformers import SentenceTransformer

MD = "/root/.cache/huggingface/hub/models--BAAI--bge-m3/snapshots/5617a9f61b028005a4858fdac845db406aefb181"
QDRANT = "http://127.0.0.1:6333"
COL = "gama_bhs_massive_v2"
STOP = set("i u na se da je su za od sa iz do po o a ali kao šta koji koja koje prema tekstu nije li".split())


def norm(s):
    s = unicodedata.normalize("NFKD", str(s or ""))
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return re.sub(r"\s+", " ", s).strip()


def cw(s):
    return {w for w in re.findall(r"[a-z0-9]+", norm(s)) if len(w) > 2 and w not in STOP}


def search(vec, k=5):
    body = json.dumps({"vector": vec, "limit": k, "with_payload": True,
                       "params": {"quantization": {"rescore": True, "oversampling": 3.0}}}).encode()
    req = urllib.request.Request(f"{QDRANT}/collections/{COL}/points/search", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)["result"]


def main():
    # verify collection count
    info = json.load(urllib.request.urlopen(f"{QDRANT}/collections/{COL}", timeout=10))["result"]
    print(json.dumps({"collection": COL, "points": info.get("points_count")}), flush=True)
    m = SentenceTransformer(MD, device="cpu")
    # 1) in-corpus sanity
    inc = [json.loads(l) for l in open("/root/work/stage_c/incorpus_retrieval.jsonl", encoding="utf-8")]
    t = time.time()
    vecs = m.encode([r["question"] for r in inc], batch_size=8, normalize_embeddings=True, show_progress_bar=False)
    e1 = time.time() - t
    hit1 = hit5 = ansin = 0; out_i = []
    for r, v in zip(inc, vecs):
        hits = search(v.tolist(), 5)
        top = hits[0].get("payload") or {}
        same = top.get("chunk_id") == r["chunk_id"]
        in5 = any(((h.get("payload") or {}).get("chunk_id") == r["chunk_id"]) for h in hits)
        t1 = norm(top.get("text", "")); a = norm(r["answer"])
        ain = a in t1 or a.rstrip(".") in t1
        hit1 += same; hit5 += in5; ansin += ain
        out_i.append({"id": r["id"], "gold": r["chunk_id"], "hit1": bool(same), "hit5": bool(in5),
                      "ans_in_top1": bool(ain), "top1": top.get("chunk_id"), "score": round(float(hits[0]["score"]), 4),
                      "question": r["question"], "gold_answer": r["answer"], "top1_text": top.get("text", "")[:1500],
                      "hits": [{"chunk_id": (h.get("payload") or {}).get("chunk_id"), "score": round(float(h["score"]), 4),
                                "text": (h.get("payload") or {}).get("text", "")} for h in hits]})
    n = len(inc)
    stats_i = {"n": n, "hit@1_chunk": round(hit1 / n, 4), "hit@5_chunk": round(hit5 / n, 4),
               "gold_answer_in_top1": round(ansin / n, 4), "embed_sec": round(e1, 1)}
    open("/root/work/stage_c/incorpus_stats_v3_cls.json", "w").write(json.dumps(stats_i, indent=1))
    with open("/root/work/stage_c/incorpus_retrieval_v3_cls.jsonl", "w", encoding="utf-8") as f:
        for r in out_i: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("INCORPUS_CLS " + json.dumps(stats_i), flush=True)
    # 2) DocQA dev200
    items = [json.loads(l) for l in open("/root/work/bs_specialists/docqa_bhs_dev200.jsonl", encoding="utf-8") if l.strip()]
    t = time.time()
    vecs = m.encode([it["question"] for it in items], batch_size=8, normalize_embeddings=True, show_progress_bar=False)
    e2 = time.time() - t
    rows = []; t2 = time.time()
    for idx, (it, v) in enumerate(zip(items, vecs)):
        hits = search(v.tolist(), 5)
        gw = cw(it.get("answer", "")) if it["kind"] == "answerable" else set()
        best = max([len(gw & cw((h.get("payload") or {}).get("text", ""))) / max(1, len(gw)) for h in hits]) if gw else 0.0
        rows.append({"idx": idx, "id": it["id"], "kind": it["kind"], "question": it["question"],
                     "answer": it.get("answer", ""), "gold_overlap_top5": round(best, 3),
                     "hits": [{"chunk_id": (h.get("payload") or {}).get("chunk_id"), "score": round(float(h["score"]), 4),
                               "text": (h.get("payload") or {}).get("text", "")} for h in hits]})
    ret = time.time() - t2
    with open("/root/work/stage_c/docqa_dev200_retrieval_v3_cls.jsonl", "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ans = [r for r in rows if r["kind"] == "answerable"]
    stats_d = {"n": len(rows), "embed_sec": round(e2, 1), "retrieval_sec": round(ret, 1),
               "hit@5_ov>=0.7": round(sum(r["gold_overlap_top5"] >= 0.7 for r in ans) / max(1, len(ans)), 4),
               "hit@5_ov>=0.5": round(sum(r["gold_overlap_top5"] >= 0.5 for r in ans) / max(1, len(ans)), 4),
               "top1_score_mean": round(sum(r["hits"][0]["score"] for r in rows) / max(1, len(rows)), 4)}
    open("/root/work/stage_c/docqa_retrieval_v3_cls_stats.json", "w").write(json.dumps(stats_d, indent=1))
    print("DOCQA_CLS " + json.dumps(stats_d), flush=True)


if __name__ == "__main__":
    main()
