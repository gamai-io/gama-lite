#!/usr/bin/env python3
"""Build SQLite FTS5 (BM25) lexical index over all 10M local chunks for hybrid retrieval Stage C."""
import sqlite3, json, time, os, glob
DB="/root/work/rag_massive/bhs_fts5.db"
LOG="/root/work/rag_massive/build_bm25_fts.log"
def log(m):
    line=f"[{time.strftime('%H:%M:%S')}] {m}"; print(line,flush=True); open(LOG,"a").write(line+"\n")
if os.path.exists(DB): os.remove(DB)
con=sqlite3.connect(DB)
con.execute("PRAGMA journal_mode=OFF"); con.execute("PRAGMA synchronous=OFF"); con.execute("PRAGMA temp_store=MEMORY"); con.execute("PRAGMA cache_size=-2000000")
con.execute("CREATE VIRTUAL TABLE chunks USING fts5(chunk_id UNINDEXED, text, tokenize='unicode61 remove_diacritics 2')")
files=sorted(glob.glob("/root/work/rag_massive/emb_10m/rank*_chunks.jsonl"))
log(f"files={len(files)}")
t0=time.time(); total=0; batch=[]
for fi,fn in enumerate(files):
    for line in open(fn,encoding="utf-8"):
        if not line.strip(): continue
        d=json.loads(line); cid=d.get("id"); txt=d.get("text")
        if not cid or not txt: continue
        batch.append((cid," ".join(str(txt).split())))
        if len(batch)>=20000:
            con.executemany("INSERT INTO chunks(chunk_id,text) VALUES (?,?)",batch); con.commit(); total+=len(batch); batch=[]
            if total%200000==0: log(f"done={total} file={fi+1}/{len(files)} sec={time.time()-t0:.0f}")
    if batch: con.executemany("INSERT INTO chunks(chunk_id,text) VALUES (?,?)",batch); con.commit(); total+=len(batch); batch=[]
    log(f"file {fi+1}/{len(files)} total={total} sec={time.time()-t0:.0f}")
log(f"FTS_DONE total={total} sec={time.time()-t0:.0f} size={os.path.getsize(DB)}")
con.close()
