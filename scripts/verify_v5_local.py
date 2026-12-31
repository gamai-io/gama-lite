#!/usr/bin/env python3
import json, sys, hashlib
sys.path.insert(0, "/root/work/stage_c/agents/eliza_pkg")
from eliza_box import verify, trace_sha256, verify_norm as norm

META="/root/work/stage_c/incorpus_meta_v5.jsonl"
GEN="/root/work/stage_c/incorpus_generations_v5.jsonl"
OUT="/root/work/stage_c/incorpus_results_v5.jsonl"
SUM="/root/work/stage_c/incorpus_results_v5_summary.json"
metas=[json.loads(l) for l in open(META,encoding="utf-8") if l.strip()]
gens={}
for l in open(GEN,encoding="utf-8"):
    if l.strip():
        g=json.loads(l); gens[g["id"]]=g["raw"]
rows=[]; raw_ok=0; ver_ok=0; ans_ok=0; cite_ok=0; ref_raw=0
for m in metas:
    raw=gens.get(m["id"],"")
    cid=m["chunk_id"]; nout=norm(raw)
    has_cite=f"[{cid}]" in raw or f"[{cid.lower()}]" in raw.lower()
    if "nema odgovora" in nout: ref_raw+=1
    a_ok=bool(norm(m["answer"])) and norm(m["answer"]) in nout
    joint_raw=a_ok and has_cite
    fin,tr=verify(m,raw)
    nf=norm(fin); hc=f"[{cid}]" in fin
    a_ok_v=norm(m["answer"]) in nf
    joint_ver=a_ok_v and hc
    raw_ok+=joint_raw; ver_ok+=joint_ver; ans_ok+=a_ok; cite_ok+=has_cite
    rows.append({"id":m["id"],"question":m["question"],"answer":m["answer"],"raw":raw[:400],"final":fin[:400],
                 "ans_ok":a_ok,"cite_ok":has_cite,"raw_ok":bool(joint_raw),"verified_ok":bool(joint_ver),
                 "trace":tr,"hit1":m.get("hit1"),"changed":fin!=raw})
n=len(rows)
summ={"n":n,"raw":{"answer_ok":ans_ok,"cite_ok":cite_ok,"joint_ok":raw_ok,"pct":round(100*raw_ok/max(1,n),1),"refusal_rate":round(ref_raw/max(1,n),3)},
      "verified":{"joint_ok":ver_ok,"pct":round(100*ver_ok/max(1,n),1)},
      "changed":sum(1 for r in rows if r["changed"]),
      "trace_sha256":hashlib.sha256(json.dumps([[r["id"],r["trace"]] for r in rows],ensure_ascii=False).encode()).hexdigest()}
json.dump(summ,open(SUM,"w"),indent=1,ensure_ascii=False)
with open(OUT,"w",encoding="utf-8") as f:
    for r in rows: f.write(json.dumps(r,ensure_ascii=False)+"\n")
print("V5_VERIFY "+json.dumps(summ,ensure_ascii=False))
