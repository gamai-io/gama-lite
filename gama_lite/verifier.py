#!/usr/bin/env python3
"""ELIZA-BOX deterministički verifier + deterministički oracle kalkulatori.

Verifier je prilagođen iz /root/work/stage_c/verify_stage_c.py:
  1) refusal prolazi (ako sadrži citat, citat se skida) -> "Nema odgovora u tekstu."
  2) odgovor mora imati citat [ID] koji je u skupu ponuđenih ID-eva konteksta
  3) grounding: content-word overlap odgovora (bez citata) sa kontekstom >= 0.5
  4) inače -> "Nema odgovora u tekstu." + trace lista (deterministička, bez LLM-a)

Kalkulatori su po uzoru na /root/work/deep_research_loop/bs_eval/oracle_box.py:
  PDV 17% (na osnovicu / ukupno / izdvajanje osnovice), datum, jedinice,
  postotak, aritmetika, te minimalni JSON schema validator za tool-call izlaz.

Sve funkcije su čiste i determinističke (bez mreže, bez modela).
"""
import datetime
import json
import re
import unicodedata
from decimal import Decimal, ROUND_HALF_UP

REFUSAL = "Nema odgovora u tekstu."

# Ista lista kao u stage_c/verify_stage_c.py (namjerno identična radi uporedivosti).
STOP = set(
    "i u na se da je su za od od sa iz do po o a ali kao šta koji koja koje "
    "prema tekstu nije li te toga tome".split()
)

PDV_RATE = Decimal("0.17")

_UNIT_FACTORS = {
    ("km", "m"): Decimal("1000"),
    ("m", "cm"): Decimal("100"),
    ("m", "mm"): Decimal("1000"),
    ("kg", "g"): Decimal("1000"),
    ("t", "kg"): Decimal("1000"),
    ("l", "ml"): Decimal("1000"),
    ("h", "min"): Decimal("60"),
    ("min", "s"): Decimal("60"),
}


# ---------------------------------------------------------------------------
# Normalizacija (identična stage_c)
# ---------------------------------------------------------------------------
def norm(s):
    """NFKD + skidanje dijakritike + lowercase + whitespace collapse."""
    s = unicodedata.normalize("NFKD", str(s or ""))
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return re.sub(r"\s+", " ", s).strip(" .,!?;:\"'")


def cwords(s):
    """Skup content riječi (duže od 2 znaka, bez stop-riječi)."""
    return {w for w in re.findall(r"[a-z0-9]+", norm(s)) if len(w) > 2 and w not in STOP}


def is_refusal(nout):
    nout = norm(nout)
    return ("nema odgovora u tekstu" in nout) or ("nema odgovora" in nout)


# ---------------------------------------------------------------------------
# Konteksti
# ---------------------------------------------------------------------------
def _normalize_contexts(contexts):
    """Vraća listu (id, text) iz fleksibilnog ulaza.

    Podržava:
      - dict {id: text}
      - listu dictova sa 'id'/'chunk_id'/'sid' i 'text'/'content'
      - listu tuple-ova (id, text)
    """
    out = []
    if isinstance(contexts, dict):
        for k, v in contexts.items():
            out.append((str(k), str(v or "")))
        return out
    for c in contexts or []:
        if isinstance(c, dict):
            cid = c.get("chunk_id", c.get("id", c.get("sid")))
            text = c.get("text", c.get("content", c.get("chunk", "")))
            if cid is None:
                continue
            out.append((str(cid), str(text or "")))
        elif isinstance(c, (tuple, list)) and len(c) >= 2:
            out.append((str(c[0]), str(c[1] or "")))
        else:
            raise TypeError("Kontekst mora biti dict, tuple (id, text) ili {id: text}")
    return out


# ---------------------------------------------------------------------------
# ELIZA-BOX verifier
# ---------------------------------------------------------------------------
def verify(
    raw,
    contexts,
    min_overlap=0.5,
    refusal=REFUSAL,
    require_citation=True,
    trace=None,
):
    """Deterministički ELIZA-BOX verifier.

    Args:
        raw: sirovi izlaz generatora.
        contexts: lista dictova {id/chunk_id, text} (ili {id: text}).
        min_overlap: minimalni content-word overlap (default 0.5).
        refusal: fiksna refusal poruka.
        require_citation: ako True, odgovor bez [ID] se odbija.
        trace: opcionalna lista za dopisivanje.

    Returns:
        (final_answer, citations, trace_list)
        gdje je citations lista validnih ID-eva koje finalni odgovor citira
        (prazna kod refusal-a).
    """
    trace = list(trace) if trace else []
    ctx_list = _normalize_contexts(contexts)
    valid_ids = {cid for cid, _ in ctx_list}
    text_by_id = {}
    for cid, txt in ctx_list:
        text_by_id[cid] = (text_by_id.get(cid, "") + " " + txt).strip()

    out = str(raw or "").strip()
    nout = norm(out)

    # 1) Refusal prolazi kroz verifier; citat u refusal-u se skida.
    if is_refusal(nout):
        if re.search(r"\[[^\]]+\]", out):
            trace.append("refusal_stripped_cite")
        else:
            trace.append("refusal_ok")
        return refusal, [], trace

    # 2) Citat mora postojati i svi citirani ID-evi moraju biti validni.
    cites = [c.strip() for c in re.findall(r"\[([^\]]+)\]", out)]
    if not cites:
        if require_citation:
            trace.append("no_cite->refuse")
            return refusal, [], trace
    invalid = [c for c in cites if c not in valid_ids]
    if invalid:
        trace.append("cite_mismatch->refuse")
        return refusal, [], trace
    cited_ids = []
    for c in cites:
        if c not in cited_ids:
            cited_ids.append(c)

    # 3) Grounding: content riječi odgovora moraju biti pokrivene tekstom
    #    citiranih konteksta (ako nema citata, koristi se unija svih konteksta).
    ans_body = re.sub(r"\[[^\]]+\]", " ", out)
    aw = cwords(ans_body)
    if not aw:
        trace.append("empty_answer->refuse")
        return refusal, [], trace

    if cited_ids:
        support_text = " ".join(text_by_id.get(cid, "") for cid in cited_ids)
    else:
        support_text = " ".join(text_by_id.values())
    cw = cwords(support_text)

    ov = len(aw & cw) / len(aw)
    trace.append(f"ground_ov={ov:.2f}")
    if ov < min_overlap:
        trace.append("ungrounded->refuse")
        return refusal, [], trace

    # 4) Prihvati
    trace.append("accepted")
    return out, cited_ids, trace


# ---------------------------------------------------------------------------
# Deterministički oracle kalkulatori
# ---------------------------------------------------------------------------
def _dec(x):
    return Decimal(str(x))


def _round2(d):
    return float(d.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def calc_pdv(amount, mode="base", rate=PDV_RATE):
    """PDV 17% kalkulator.

    mode:
      - "base": PDV iznos na osnovicu -> base * rate
      - "total": ukupno sa PDV-om -> base * (1 + rate)
      - "extract": osnovica bez PDV-a iz ukupnog iznosa -> total / (1 + rate)
    Vraća float zaokružen na 2 decimale (ROUND_HALF_UP).
    """
    a = _dec(amount)
    r = _dec(rate)
    if mode == "base":
        val = a * r
    elif mode == "total":
        val = a * (Decimal(1) + r)
    elif mode == "extract":
        val = a / (Decimal(1) + r)
    else:
        raise ValueError("Nepoznat mode za calc_pdv: %r (koristi base|total|extract)" % (mode,))
    return _round2(val)


def add_days(base_iso, days):
    """Datum base_iso (YYYY-MM-DD) + days -> 'DD.MM.YYYY'."""
    b = datetime.date.fromisoformat(str(base_iso))
    return (b + datetime.timedelta(days=int(days))).strftime("%d.%m.%Y")


def parse_date_bs(date_bs):
    """'DD.MM.YYYY' -> datetime.date."""
    return datetime.datetime.strptime(str(date_bs).strip(), "%d.%m.%Y").date()


def convert_unit(value, from_unit, to_unit):
    """Konverzija osnovnih jedinica (km/m/cm/mm, kg/g, t/kg, l/ml, h/min, min/s)."""
    f = (str(from_unit).lower(), str(to_unit).lower())
    if f not in _UNIT_FACTORS:
        raise ValueError("Nepodržana konverzija jedinica: %s -> %s" % f)
    res = _dec(value) * _UNIT_FACTORS[f]
    if res == res.to_integral_value():
        return float(res)
    return _round2(res)


def solve_exact(d):
    """Isti ugovor kao oracle_box.solve_exact(d) za bs_exact.jsonl.

    d = {"question", "params", "kind"} -> odgovor (float/int ili string datum).
    """
    q = d["question"]
    p = d["params"]
    k = d["kind"]
    if k == "pdv":
        if "osnovicu" in q:
            return calc_pdv(p["base"], "base")
        if "ukupno" in q:
            return calc_pdv(p["base"], "total")
        return calc_pdv(p["total"], "extract")
    if k == "percent":
        if "popust" in q:
            val = _dec(p["price"]) * (Decimal(1) - _dec(p["discount"]) / Decimal(100))
        else:
            val = _dec(p["price"]) * _dec(p["percent"]) / Decimal(100)
        return _round2(val)
    if k == "unit":
        return convert_unit(p["value"], p["from"], p["to"])
    if k == "date":
        return add_days(p["base"], p["days"])
    if k == "arith":
        val = _dec(p["a"]) * _dec(p["b"]) + _dec(p["c"])
        if val == val.to_integral_value():
            return int(val)
        return float(val)
    raise ValueError(k)


# ---------------------------------------------------------------------------
# JSON schema (minimalni deterministički validator + tool-call verifier)
# ---------------------------------------------------------------------------
def validate_json_schema(instance, schema, path="$"):
    """Minimalni JSON schema validator (podskup Draft 7).

    Podržava: type (string/number/integer/boolean/array/object/null ili lista),
    required, properties, additionalProperties (bool ili schema), enum, items,
    minimum, maximum, minLength, maxLength, minItems, maxItems.

    Returns: (ok: bool, errors: list[str])
    """
    errors = []

    def err(msg):
        errors.append("%s: %s" % (path, msg))

    if schema is True or schema is None or schema == {}:
        return True, errors
    if schema is False:
        err("schema false")
        return False, errors

    if "type" in schema:
        types = schema["type"]
        if isinstance(types, str):
            types = [types]

        def is_type(t):
            if t == "object":
                return isinstance(instance, dict)
            if t == "array":
                return isinstance(instance, list)
            if t == "string":
                return isinstance(instance, str)
            if t == "boolean":
                return isinstance(instance, bool)
            if t == "null":
                return instance is None
            if t == "integer":
                return isinstance(instance, int) and not isinstance(instance, bool)
            if t == "number":
                return isinstance(instance, (int, float)) and not isinstance(instance, bool)
            return False

        if not any(is_type(t) for t in types):
            err("type must be %r, got %s" % (types, type(instance).__name__))

    if "enum" in schema and instance not in schema["enum"]:
        err("not in enum %r" % (schema["enum"],))

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            err("minLength %d" % schema["minLength"])
        if "maxLength" in schema and len(instance) > schema["maxLength"]:
            err("maxLength %d" % schema["maxLength"])

    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            err("minimum %r" % (schema["minimum"],))
        if "maximum" in schema and instance > schema["maximum"]:
            err("maximum %r" % (schema["maximum"],))

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            err("minItems %d" % schema["minItems"])
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            err("maxItems %d" % schema["maxItems"])
        if "items" in schema:
            for i, item in enumerate(instance):
                ok, sub = validate_json_schema(item, schema["items"], "%s[%d]" % (path, i))
                if not ok:
                    errors.extend(sub)

    if isinstance(instance, dict):
        for req in schema.get("required", []):
            if req not in instance:
                err("missing required %r" % (req,))
        props = schema.get("properties", {})
        for key, val in instance.items():
            if key in props:
                ok, sub = validate_json_schema(val, props[key], "%s.%s" % (path, key))
                if not ok:
                    errors.extend(sub)
            else:
                ap = schema.get("additionalProperties", True)
                if ap is False:
                    err("additional property %r" % (key,))
                elif isinstance(ap, dict):
                    ok, sub = validate_json_schema(val, ap, "%s.%s" % (path, key))
                    if not ok:
                        errors.extend(sub)

    return (len(errors) == 0), errors


def verify_tool_call(raw, schema=None):
    """Parsira i validira tool-call JSON iz izlaza modela.

    raw može biti čist JSON, JSON u ```json ... ``` bloku, ili tekst sa prvim
    JSON objektom. Ako schema nije zadata, traži se {"name": str, "arguments": dict}.

    Returns: (ok: bool, parsed: dict|None, trace: list[str])
    """
    trace = []
    text = str(raw or "").strip()
    if not text:
        trace.append("empty->reject")
        return False, None, trace

    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S | re.I)
    if m:
        text = m.group(1).strip()
        trace.append("codefence_stripped")

    obj = None
    try:
        obj = json.loads(text)
    except Exception:
        m2 = re.search(r"\{.*\}", text, re.S)
        if m2:
            try:
                obj = json.loads(m2.group(0))
                trace.append("json_extracted")
            except Exception:
                obj = None
    if obj is None:
        trace.append("invalid_json->reject")
        return False, None, trace

    if schema is None:
        schema = {
            "type": "object",
            "required": ["name", "arguments"],
            "properties": {
                "name": {"type": "string", "minLength": 1},
                "arguments": {"type": "object"},
            },
        }
    ok, errors = validate_json_schema(obj, schema)
    if not ok:
        trace.append("schema_invalid=%d->reject" % len(errors))
        trace.extend("schema_err:" + e for e in errors[:5])
        return False, obj, trace
    trace.append("schema_ok")
    return True, obj, trace
