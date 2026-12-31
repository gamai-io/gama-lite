import json,random,os,collections
rnd=random.Random(1337)
v3files=["distill_local/q4_pilot_500_filtered.jsonl","distill_local/q35_9b_chat_500_filtered.jsonl","distill_local/ds32_pilot_100_filtered.jsonl","distill_local/q4_bhs3k_c1_filtered.jsonl","distill_local/q35_9b_pool2k_filtered.jsonl","distill_local/q35_9b_bhs3k_filtered.jsonl","distill_local/q35_27b_chat_500_filtered.jsonl","distill_local/ds32_mr420_filtered.jsonl","distill_local/q4_bhs_chunk2_filtered.jsonl"]
def clean(r):
    resp=(r.get('response') or '').strip()
    if '</think>' in resp:
        resp=resp.rsplit('</think>',1)[-1].strip()
    elif (r.get('teacher') or '')=='deepseek-r1-distill-qwen-32b': return ''
    return ' '.join(x.strip() for x in resp.splitlines() if x.strip()).strip()
trows=[]; seen=set(); by_t=collections.Counter()
for fn in v3files+["distill_local/canonical_tool_teacher.jsonl"]:
    for l in open(fn):
        r=json.loads(l); cat=r.get('category') or ''; resp=clean(r); prompt=(r.get('prompt') or '').strip()
        if not prompt or not resp or len(resp)>700: continue
        if cat=='tools' and r.get('teacher')!='canonical-tool': continue
        key=(r.get('id'),resp[:64])
        if key in seen: continue
        seen.add(key)
        msgs=[{"role":"user","content":prompt},{"role":"assistant","content":resp}]
        sysm=(r.get('system') or '').strip()
        if sysm: msgs=[{"role":"system","content":sysm}]+msgs
        row={"messages":msgs,"id":r.get('id'),"src":"distil:"+(r.get('teacher') or 'teacher'),"category":cat}
        trows.append(row); by_t[row['src']]+=1
rnd.shuffle(trows)
# nontool replay reservoir 3500
nontool_total=0; pick=[]; N=3500
for l in open('chat_v29_mix48.jsonl'):
    if not l.strip() or '<tool_call>' in l: continue
    nontool_total+=1
    if len(pick)<N: pick.append(l)
    else:
        j=rnd.randrange(0,nontool_total)
        if j<N: pick[j]=l
replay=[]
for l in pick:
    d=json.loads(l); replay.append({"messages":d['messages'],"src":"replay:"+str(d.get('src','v29')),"category":"replay"})
rows=trows+replay; rnd.shuffle(rows)
with open('distil_sft_v9.jsonl','w',encoding='utf-8') as f:
    for r in rows: f.write(json.dumps(r,ensure_ascii=False)+'\n')
stats={"total":len(rows),"teacher_rows":len(trows),"replay_rows":len(replay),"by_teacher":dict(by_t),"by_category":dict(collections.Counter(r.get('category') for r in trows)),"tool_rows":sum(1 for r in trows if r.get('category')=='tools')}
json.dump(stats,open('distil_sft_v9.jsonl.stats.json','w'),indent=1,ensure_ascii=False)
print(json.dumps(stats,ensure_ascii=False))
