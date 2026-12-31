# Stage C — hybrid BHS RAG + ELIZA + small model (technical report, 2026-12-31)

> Status: v1.0.0 — reproducible engineering report. Small n (53 queries), synthetic/ambiguous exact-answer metric; see Limitations.

## Šta je napravljeno
- **Korpus/indeks:** 10.000.000 chunkova (300-token windows) iz bs/hr/sr tokenizovanog korpusa.
  - Qdrant `gama_bhs_massive_v2`: 9.999.748 tačaka, 1024d bge-m3 **CLS** fp16 on_disk, **binary quantization always_ram** + rescore oversampling 3, HNSW u RAM-u → status green.
  - **SQLite FTS5 BM25** indeks (`bhs_fts5.db`, 22,4 GB, 9.999.748 redova, 2884 s) za leksički retrieval.
- **Retrieval:** hibrid BM25 (exact phrase/OR) + dense BQ rescore, RRF fuzija.
- **Reader:** naš from-scratch 2.4B (base2p4b) sa checkpointima:
  - v9 `sft_2p4b_cantool_v9/final.pt` — chat/agent + kanonski tool SFT (najbolji heldout 188/360 = 52,2/53,8, TOOL 12/20 = 60%)
  - v10 `sft_2p4b_reader_v10/final.pt` — extractive QA SFT (2600 extractive + 1500 replay, 250 steps LR 5e-6) za RAG citiranje
- **ELIZA-BOX:** deterministički verifier (citat [ID], grounding overlap >=0,5, refusal, fuzzy cite repair za leading-zero/1-char, oracle PDV/datum/jedinice, tool schema); 17/17 testova.
- **gama-lite:** orchestrator (embed → Qdrant → reader → ELIZA), CLI, config, install, 24/24 testova; lokalni CPU smoke test (bge-m3 + Qdrant v2 + llama-server 1.2B Q4_K_M): 6,5 s, tačan top-1 chunk (0,723), ELIZA fail-closed bez citata.

## Rezultati (mjerljivo)
- Retrieval, rijetki entiteti (n=53, FTS df<=8): **hit@1 67,9% · hit@5 83,0% · answer-in-top1 73,6%**; BM25 hit@1 67,9% vs dense 1,9%; ~130 ms/upit.
- Generički entiteti (n=100): dense 0%, hibrid 6% — upiti nediskriminativni (ograničenje testa, ne indeksa).
- DocQA dev200: wiki dokumenti nisu u 10M korpusu → retrieval 2,5% (očekivano).
- Oracle kontekst (zlatni chunk, 53): v10 cite **50/53 = 94,4%**, exact answer 7/53 (13,2%); v9 cite 20/53; rag_v3 cite 23/53.
- E2E (hibridni top-1, 53): v10 cite **48/53 = 90,6%**, ELIZA prihvatio **46/53**, verified exact joint 5/53; v9 verified 3/53; ragv3 verified 4/53.
- 2.4B chat/agent: v9 188/360 (52,2/53,8) vs v3 187/360 (51,9/50,2); v3 DocQA sealed 81,6%; ELIZA verifier na dev 76,5→79,5%.
- 1.2B: v4 200/360 (55,6/57,5).
- 9B cont (1100 steps): final.pt sačuvan, eval scheduled (pending priority, 13:25 UTC).
- 4.8B: CPT step 3570 bpb 3,79; v4 SFT submitted (from step3400, 2000 koraka) pending.

## Ograničenja (pošteno)
- „answer_ok“ je strog exact substring gold rečenice na ambiguoznom pitanju „Šta se prema tekstu navodi o pojmu X?“; model često izvuče drugu validnu rečenicu iz istog chunka (grounded), pa je F1/strict niži od stvarnog groundinga.
- 9B/4.8B stari najbolji checkpointi (9B v1 212/360, 4.8B v2 223/360) bili su dugi runovi; kratki distil runovi su ih pogoršali.
- DeepSeek lokalni vLLM 2-node nije proradio (učitavanje/compile > limit); korišten API (effort=max).
- Test setovi su mali (53/100/20 za TOOL) → statistički šum ±2,6 pp na heldout 360 i ±10 pp na TOOL 20.

## Reprodukcija
- `/root/work/stage_c/hybrid_in_corpus_v5.py` (hybrid retrieval + promptovi)
- `/root/work/stage_c/verify_v5_local.py`, `verify_oracle_v5.py`, `verify_v5_v10.py` (ELIZA verifikacija)
- `/root/work/stage_c/agents/eliza_pkg/` (paket), `/root/work/gama-lite/` (orchestrator)
- `/root/work/rag_massive/build_bm25_fts.py`, `import_qdrant_cls.py`
