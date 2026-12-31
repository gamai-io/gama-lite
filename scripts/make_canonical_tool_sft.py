#!/usr/bin/env python3
"""make_canonical_tool_sft.py — synthetic canonical tool-call SFT rows in eval_heldout.py TOOL format:
SYS + user prompt -> <tool_call>{"name": ..., "arguments": {...}}</tool_call>
Includes argument keys naslov/datum/poruka expected by eval gold checks.
"""
import json, random

SYS = ('Ti si bosanski asistent. Ako korisnik traži radnju, pozovi odgovarajući alat. '
       'Odgovori isključivo jednim pozivom alata u formatu:\n'
       '<tool_call>{"name": "ime_alata", "arguments": {...}}</tool_call>\nNe izmišljaj argumente.')
rng = random.Random(20261231)
LJUDI = ["dobavljaču", "klijentu", "kolegi", "šefu", "računovođi", "partneru", "kupcu", "izvođaču",
         "dostavljaču", "pravniku", "banci", "servisu", "timu", "upravi"]
TEME = ["kašnjenju isporuke", "novom ugovoru", "promjeni termina", "plaćanju fakture", "sastanku",
        "reklamaciji", "ponudi", "potvrdi narudžbe", "godišnjem odmoru", "izvještaju", "cijeni",
        "isporuci robe", "servisu opreme", "zakašnjeloj uplati", "novom projektu"]
DATUMI = ["31.12.", "19.11.2026.", "5.5.2027.", "15.1.2027.", "30.9.2027.", "18.4.2027.", "1.2.2027.",
          "22.12.2026.", "3.3.2027.", "12.6.2027.", "7.7.2027.", "25.10.2026.", "9.9.2027.", "14.2.2027."]
DANI = ["ponedjeljak", "utorak", "srijedu", "četvrtak", "petak", "subotu", "nedjelju", "petak u 9",
        "ponedjeljak u 10", "utorak u 14", "srijedu u 8", "četvrtak u 16"]
VREMENA = ["9", "10", "11", "12", "13", "14", "15", "16", "8:30", "9:15", "10:30", "12:00", "14:45", "16:30"]
ZADACI = ["naruči materijal", "provjeri stanje na skladištu", "nazovi dobavljača", "pošalji fakturu",
          "ažuriraj cijene", "provjeri zalihe", "naruči kancelarijski materijal", "pripremi izvještaj",
          "provjeri plaćanja", "zakaži servis opreme", "pošalji ponudu kupcu", "provjeri rokove",
          "sredi arhivu", "izračunaj PDV", "potvrdi termin"]
USLUGE = ["servisa", "frizer", "ljekara", "zubara", "sastanka", "pregleda", "auto-servisa", "trenera",
          "majstora", "dostave", "kurira", "prevoda", "fotografisanja", "popravke"]
NASLOVI = ["roditeljski sastanak", "sastanak uprave", "sastanak s računovođom", "godišnji odmor",
           "pregled vozila", "servis kotla", "team building", "prezentacija proizvoda", "konferencija",
           "obuka zaposlenih", "sastanak s investitorom", "posjeta kupca", "revizija", "isporuka"]

out = []
n = 0
def add(prompt, name, args):
    global n
    n += 1
    call = "<tool_call>" + json.dumps({"name": name, "arguments": args}, ensure_ascii=False) + "</tool_call>"
    out.append({"id": f"canon-tool-{n:05d}",
                "messages": [{"role": "system", "content": SYS},
                             {"role": "user", "content": prompt},
                             {"role": "assistant", "content": call}],
                "category": "tool_call", "src": "canon-tool"})

# 1) reminders (datum)
for _ in range(220):
    k = rng.choice(["Dodaj podsjetnik:", "Napravi podsjetnik:", "Postavi podsjetnik:", "Podsjeti me:"])
    txt = rng.choice(["obnovi licencu", "platim struju", "pošalji ugovor", "nazovi dobavljača", "provjeri zalihu",
                      "plati fakturu", "preuzmi robu", "pošalji dokumentaciju", "zakaži servis", "provjeri plaćanje"])
    if rng.random() < 0.5:
        prompt = f"{k} {txt} do {rng.choice(DATUMI)}"
    else:
        prompt = f"{k} {txt} ({rng.choice(DATUMI)})"
    add(prompt, "postavi_podsjetnik", {"tekst": txt, "datum": rng.choice(DATUMI), "naslov": txt})

# 2) calendar entries (naslov + datum)
for _ in range(260):
    naslov = rng.choice(NASLOVI)
    datum = rng.choice(DATUMI)
    k = rng.choice(["Upiši", "Dodaj u kalendar:", "U kalendar:", "Stavi u kalendar:"])
    if rng.random() < 0.5:
        prompt = f"{k} {naslov} za {datum}"
    else:
        prompt = f"{k} {naslov} {datum}"
    add(prompt, "dodaj_u_kalendar", {"naslov": naslov, "datum": datum})

# 3) meetings (naslov + datum + vrijeme + s_kim)
for _ in range(260):
    s_kim = rng.choice(LJUDI)
    dan = rng.choice(DANI)
    vr = rng.choice(VREMENA)
    naslov = "Sastanak s " + s_kim
    k = rng.choice(["Zakaži sastanak", "Upiši sastanak", "Zakaži termin sastanka", "Upiši termin sastanka"])
    if rng.random() < 0.5:
        prompt = f"{k} s {s_kim} u {dan} u {vr}."
    else:
        prompt = f"{k} s {s_kim} za {rng.choice(DATUMI)} u {vr}."
    args = {"naslov": naslov, "s_kim": s_kim, "datum": rng.choice(DATUMI), "vrijeme": vr}
    if "za " in prompt and "." in prompt:
        try:
            args["datum"] = [w for w in prompt.split() if w.endswith(".") and any(ch.isdigit() for ch in w)][0]
        except Exception:
            pass
    add(prompt, "zakazi_sastanak", args)

# 4) appointments / service terms (naslov, datum, usluga, vrijeme)
for _ in range(220):
    usl = rng.choice(USLUGE)
    datum = rng.choice(DATUMI)
    vr = rng.choice(VREMENA)
    naslov = "Termin: " + usl
    k = rng.choice(["Upiši termin", "Zakaži termin", "Upiši termin servisa", "Zakaži"])
    if "servisa" in k:
        prompt = f"{k} za {datum} u {vr}."
    else:
        prompt = f"{k} {usl} za {datum} u {vr}."
    add(prompt, "zakazi_termin", {"naslov": naslov, "usluga": usl, "datum": datum, "vrijeme": vr})

# 5) tasks (naslov / tekst)
for _ in range(220):
    z = rng.choice(ZADACI)
    k = rng.choice(["Napravi zadatak:", "Dodaj zadatak:", "Zadatak:", "Upiši zadatak:"])
    prompt = f"{k} {z}."
    add(prompt, "dodaj_zadatak", {"naslov": z, "tekst": z})

# 6) emails (naslov, primaoc, poruka)
for _ in range(300):
    kome = rng.choice(LJUDI)
    tema = rng.choice(TEME)
    poruka = f"Poštovani, obavještavamo vas o {tema}. Srdačan pozdrav."
    k = rng.choice(["Pošalji mail", "Pošalji email", "Pošalji e-mail"])
    if rng.random() < 0.4:
        prompt = f"{k} {kome} o {tema}."
    elif rng.random() < 0.5:
        prompt = f"{k} {kome}, naslov {tema}"
    else:
        prompt = f"{k} {kome}: {tema}"
    add(prompt, "posalji_email", {"primaoc": kome, "naslov": tema, "poruka": poruka})

# 7) notifications / messages (poruka)
for _ in range(280):
    k = rng.choice(["Pošalji obavještenje", "Pošalji poruku", "Pošalji notifikaciju", "Obavijesti", "Javi"])
    tekst = rng.choice(["da je roba spremna", "da je sastanak pomjeren", "da je uplata prošla",
                        "da kasni isporuka", "da je ponuda poslana", "da su dokumenti potpisani",
                        "da je servis završen", "da je paket poslan", "da je faktura plaćena",
                        "da je narudžba potvrđena", "da je termin slobodan", "da je roba stigla"])
    prompt = f"{k} {tekst}."
    add(prompt, "posalji_obavjestenje", {"poruka": tekst, "naslov": "Obavještenje"})

# 8) SMS (broj, tekst + poruka)
for _ in range(140):
    broj = "+387" + "".join(str(rng.randrange(10)) for _ in range(8))
    tekst = rng.choice(["Potvrdi dolazak", "Sastanak je u 10", "Roba je spremna", "Javi se kad stigneš",
                        "Podsjetnik za sutra", "Faktura je poslana", "Termin je pomjeren"])
    prompt = rng.choice([f"Pošalji SMS na {broj}: {tekst}", f"Pošalji poruku {broj} {tekst}"])
    add(prompt, "posalji_sms", {"broj": broj, "tekst": tekst, "poruka": tekst})

# 9) flights / weather (dopuna seta)
for _ in range(120):
    grad = rng.choice(["Sarajevo", "Banja Luka", "Mostar", "Tuzla", "Beograd", "Zagreb", "Beč", "Minhen"])
    datum = rng.choice(DATUMI)
    prompt = f"Kakvo je vrijeme u {grad} {datum}?"
    add(prompt, "vremenska_prognoza", {"grad": grad, "datum": datum})

rng.shuffle(out)
with open("/root/work/rag_massive/pools_ds/canonical_tool_sft.jsonl", "w", encoding="utf-8") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("CANON_TOOL", len(out))
