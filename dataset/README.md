# canonical_tool_sft.jsonl

2,020 synthetic Bosnian tool-call SFT examples produced by `scripts/make_canonical_tool_sft.py` (seed 20261231).

Format: messages = `[{"role":"system","content":"Ti si bosanski asistent. Ako korisnik traži radnju, pozovi odgovarajući alat. Odgovori isključivo jednim pozivom alata u formatu:\n<tool_call>{\"name\": \"ime_alata\", \"arguments\": {...}}</tool_call>\nNe izmišljaj argumente."}, {"role":"user",...}, {"role":"assistant","content":"<tool_call>{...}</tool_call>"}]`

Covers: podsjetnici (`datum`), kalendar (`naslov`, `datum`), sastanci (`naslov`, `datum`, `vrijeme`, `s_kim`), termini/usluge (`naslov`, `datum`, `usluga`, `vrijeme`), zadaci (`naslov`), email (`primaoc`, `naslov`, `poruka`), obavještenja (`poruka`), SMS (`broj`, `tekst`, `poruka`), prognoza (`grad`, `datum`).

Purpose: align tool-training format with the heldout evaluator (`eval_heldout.py`): system prompt + XML-wrapped JSON with `name`/`arguments`. Original synthetic text; Apache-2.0.
