#!/usr/bin/env python3
"""import_qdrant_10m.py — import 10M BHS chunks + bge-m3 f16 embeddings into Qdrant (gRPC) with multiprocessing.
Input: /root/work/rag_massive/emb_10m/rank{0..7}_{chunks.jsonl,emb_f16.npy}
Point id = 64-bit blake2b(chunk_id); payload: chunk_id, lang, file, offset_tok, text, source.
"""
import os, sys, json, time, hashlib, numpy as np, multiprocessing as mp
from qdrant_client import QdrantClient, models as qm

D = "/root/work/rag_massive/emb_10m"
EMB_D = "/root/work/rag_massive/emb_10m_cls"
IP = "172.18.0.7"
COL = os.environ.get("COL", "gama_bhs_massive_v2")
WORKERS = int(os.environ.get("WORKERS", "4"))
LIMIT = int(os.environ.get("LIMIT_PER_RANK", "0"))
RECREATE = os.environ.get("RECREATE", "0") == "1"
BATCH = int(os.environ.get("BATCH", "512"))

def qclient(timeout=120):
    return QdrantClient(host=IP, port=6333, prefer_grpc=True, grpc_port=6334, timeout=timeout)

def point_id(cid):
    return int(hashlib.blake2b(cid.encode("utf-8"), digest_size=8).hexdigest(), 16)

def worker(rank):
    import traceback
    try:
        return _worker(rank)
    except Exception as e:
        print(json.dumps({"rank": rank, "error": type(e).__name__, "msg": str(e)[:300]}), flush=True)
        traceback.print_exc()
        raise

def _worker(rank):
    t0 = time.time()
    jp = os.path.join(D, f"rank{rank}_chunks.jsonl")
    ep = os.path.join(EMB_D, f"rank{rank}_emb_f16.npy")
    if not (os.path.exists(jp) and os.path.exists(ep)):
        return {"rank": rank, "err": "missing files"}
    emb = np.load(ep, mmap_mode="r")
    n = emb.shape[0]
    c = qclient()
    ids, vecs, pays = [], [], []
    seen = 0; done = 0
    with open(jp, encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            if LIMIT and seen >= LIMIT: break
            d = json.loads(line)
            cid = d.get("id")
            if not cid: continue
            if seen >= n:
                return {"rank": rank, "err": f"json lines exceed emb rows {n}", "done": done}
            ids.append(point_id(cid))
            vecs.append(emb[seen])
            pays.append({"chunk_id": cid, "lang": d.get("lang", ""), "file": d.get("file", ""),
                         "offset_tok": int(d.get("offset_tok", 0)), "text": d.get("text", ""),
                         "source": f"lumi_tok/{d.get('lang','')}/{d.get('file','')}"})
            seen += 1
            if len(ids) >= BATCH:
                V = np.stack(vecs, axis=0)
                c.upsert(collection_name=COL, points=qm.Batch(ids=ids, vectors=V, payloads=pays), wait=False)
                done += len(ids); ids, vecs, pays = [], [], []
                if done % 20000 < BATCH:
                    print(json.dumps({"rank": rank, "done": done, "sec": round(time.time()-t0, 1),
                                      "pts_s": round(done/max(1e-9, time.time()-t0), 1)}), flush=True)
        if ids:
            V = np.stack(vecs, axis=0)
            c.upsert(collection_name=COL, points=qm.Batch(ids=ids, vectors=V, payloads=pays), wait=False)
            done += len(ids)
    print(json.dumps({"rank": rank, "done": done, "sec": round(time.time()-t0, 1),
                      "pts_s": round(done/max(1e-9, time.time()-t0), 1), "rows_emb": int(n)}), flush=True)
    return {"rank": rank, "done": done, "sec": round(time.time()-t0, 1)}

def main():
    c = qclient()
    if RECREATE:
        try: c.delete_collection(COL)
        except Exception: pass
    names = [x.name for x in c.get_collections().collections]
    if COL not in names:
        t0 = time.time()
        c.create_collection(collection_name=COL,
            vectors_config=qm.VectorParams(size=1024, distance=qm.Distance.COSINE,
                                           datatype=qm.Datatype.FLOAT16, on_disk=True),
            hnsw_config=qm.HnswConfigDiff(m=16, ef_construct=100, on_disk=True),
            on_disk_payload=True)
        print(json.dumps({"created": COL, "sec": round(time.time()-t0, 2)}), flush=True)
    ranks = list(range(8))
    if LIMIT: ranks = [0]
    ctx = mp.get_context("fork")
    t0 = time.time()
    with ctx.Pool(min(WORKERS, len(ranks))) as pool:
        res = pool.map(worker, ranks)
    print("IMPORT_DONE " + json.dumps({"col": COL, "sec": round(time.time()-t0, 1), "res": res}), flush=True)

if __name__ == "__main__":
    main()
