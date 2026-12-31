import json,sys,hashlib
sys.path.insert(0,"/root/work/stage_c/agents/eliza_pkg")
from eliza_box import verify, verify_norm as norm
META="/root/work/stage_c/oracle_meta_v5.jsonl"
metas=[json.loads(l) for l in open(META,encoding="utf-8") if l.strip()]
for tag,gen in [("v9","/root/work/stage_c/oracle_generations_v9.jsonl"),("ragv3","/root/work/stage_c/oracle_generations_ragv3.jsonl")]:
    try:
        gens={}
        for l in open(gen,encoding="utf-8"):
            if l.strip():
                g=json.loads(l); gens[g["id"]]=g["raw"]
        rows=[]; raw_ok=ver_ok=ans_ok=cite_ok=0
        for m in metas:
            raw=gens.get(m["id"],""); cid=m["chunk_id"]; nout=norm(raw)
            has=f"[{cid}]" in raw or f"[{cid.lower()}]" in raw.lower()
            aok=bool(norm(m["answer"])) and norm(m["answer"]) in nout
            fin,tr=verify(m,raw); nf=norm(fin)
            vok=(norm(m["answer"]) in nf) and (f"[{cid}]" in fin)
            raw_ok+=bool(aok and has); ver_ok+=bool(vok); ans_ok+=aok; cite_ok+=has
            rows.append({"id":m["id"],"raw":raw[:300],"final":fin[:300],"ans_ok":aok,"cite_ok":has,"trace":tr})
        n=len(metas)
        print(tag,json.dumps({"n":n,"raw":{"ans_ok":ans_ok,"cite_ok":cite_ok,"joint":raw_ok,"pct":round(100*raw_ok/n,1)},"verified":{"joint":ver_ok,"pct":round(100*ver_ok/n,1)},"changed":sum(1 for r in rows if r["final"]!=r["raw"])},ensure_ascii=False))
        json.dump({"tag":tag,"n":n,"raw":{"ans_ok":ans_ok,"cite_ok":cite_ok,"joint":raw_ok},"verified":{"joint":ver_ok},"rows":rows},open(f"/root/work/stage_c/oracle_results_{tag}.json","w"),ensure_ascii=False,indent=1)
    except Exception as e: print(tag,"ERR",e)
