#!/usr/bin/env python3
"""reembed_cls.py — re-embed existing 10M rag chunks with bge-m3 CLS pooling (intended dense repr).
Reads /scratch/project_465003886/rag_massive/emb_10m/rank{rank}_chunks.jsonl (text already there).
Writes /scratch/project_465003886/rag_massive/emb_10m_cls/rank{rank}_emb_f16.npy (+ stats).
Runs 8 ranks, one per GCD, inside a single standard-g GPU job (LUMI).
"""
import json, os, time
import numpy as np, torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

IN = "/scratch/project_465003886/rag_massive/emb_10m"
OUT = "/scratch/project_465003886/rag_massive/emb_10m_cls"
MODEL = "/scratch/project_465003886/models/bge-m3"
BATCH = 32
MAXLEN = 512


def main():
    rank = int(os.environ.get("SLURM_PROCID", os.environ.get("RANK", "0")))
    os.makedirs(OUT, exist_ok=True)
    chunks_path = os.path.join(IN, f"rank{rank}_chunks.jsonl")
    emb_path = os.path.join(OUT, f"rank{rank}_emb_f16.npy")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model = AutoModel.from_pretrained(MODEL, trust_remote_code=True, dtype=torch.bfloat16).cuda().eval()
    print(json.dumps({"rank": rank, "model_loaded_sec": round(time.time() - t0, 1),
                      "gpu": torch.cuda.get_device_name(0)}), flush=True)

    @torch.inference_mode()
    def encode_batch(texts):
        b = tok(texts, padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt")
        b = {k: v.cuda() for k, v in b.items()}
        h = model(**b).last_hidden_state
        v = h[:, 0].float()  # CLS pooling (bge-m3 dense)
        return F.normalize(v, dim=-1).half().cpu().numpy()

    texts = []
    with open(chunks_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                texts.append(" ".join(str(d.get("text", "")).split()))
    print(json.dumps({"rank": rank, "chunks": len(texts)}), flush=True)
    embs = []
    et0 = time.time()
    for i in range(0, len(texts), BATCH):
        embs.append(encode_batch(texts[i:i + BATCH]))
        if (i // BATCH + 1) % 200 == 0:
            done = min(len(texts), i + BATCH)
            print(json.dumps({"rank": rank, "done": done, "of": len(texts),
                              "sec": round(time.time() - et0, 1),
                              "chunks_s": round(done / max(1e-9, time.time() - et0), 1)}), flush=True)
    E = np.concatenate(embs, axis=0).astype(np.float16)
    assert E.shape[1] == 1024 and E.shape[0] == len(texts)
    np.save(emb_path, E)
    stats = {"rank": rank, "chunks": len(texts), "dim": 1024, "pooling": "cls",
             "embed_sec": round(time.time() - et0, 1),
             "chunks_s": round(len(texts) / max(1e-9, time.time() - et0), 1),
             "total_sec": round(time.time() - t0, 1), "emb_bytes": int(E.nbytes),
             "emb_path": emb_path}
    open(os.path.join(OUT, f"rank{rank}_stats.json"), "w").write(json.dumps(stats, indent=1))
    print("REEMBED_CLS_RANK_DONE " + json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
