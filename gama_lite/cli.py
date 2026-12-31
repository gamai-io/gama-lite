#!/usr/bin/env python3
"""gama-lite CLI.

Primjeri:
    python3 -m gama_lite.cli "Koliki je PDV na 1000 KM?" --config gama_lite/config.example.json
    python3 -m gama_lite.cli "Pitanje" --top-k 3 --json
    python3 -m gama_lite.cli --calc-pdv 1000 --pdv-mode base
    python3 -m gama_lite.cli --check-config path.json
"""
import argparse
import json
import os
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from gama_lite.orchestrator import DEFAULT_CONFIG_PATH, GamaLite
    from gama_lite.verifier import add_days, calc_pdv, convert_unit
else:
    from .orchestrator import DEFAULT_CONFIG_PATH, GamaLite
    from .verifier import add_days, calc_pdv, convert_unit


def main(argv=None):
    ap = argparse.ArgumentParser(description="gama-lite: offline bosanski RAG (Qdrant + GGUF + ELIZA-BOX)")
    ap.add_argument("question", nargs="?", help="Pitanje na bosanskom")
    ap.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Putanja do JSON configa")
    ap.add_argument("--top-k", type=int, default=None, help="Broj konteksta (default iz configa)")
    ap.add_argument("--json", action="store_true", help="Ispiši cijeli JSON rezultat")
    ap.add_argument("--check-config", metavar="PATH", help="Samo validiraj JSON config i ispiši ga")
    ap.add_argument("--calc-pdv", type=float, metavar="IZNOS", help="Deterministički PDV 17% kalkulator")
    ap.add_argument(
        "--pdv-mode",
        choices=["base", "total", "extract"],
        default="base",
        help="base=PDV na osnovicu, total=ukupno sa PDV, extract=osnovica iz ukupnog",
    )
    ap.add_argument("--add-days", nargs=2, metavar=("YYYY-MM-DD", "DAYS"), help="Datum + dani")
    ap.add_argument(
        "--convert", nargs=3, metavar=("VALUE", "FROM", "TO"), help="Konverzija jedinica (npr. 5 km m)"
    )
    args = ap.parse_args(argv)

    if args.check_config:
        with open(args.check_config, encoding="utf-8") as f:
            cfg = json.load(f)
        print(json.dumps({"ok": True, "path": args.check_config, "keys": sorted(cfg.keys())}, indent=1))
        return 0

    if args.calc_pdv is not None:
        out = {"amt": args.calc_pdv, "mode": args.pdv_mode, "pdv_rate": 0.17,
               "result": calc_pdv(args.calc_pdv, args.pdv_mode)}
        print(json.dumps(out, indent=1, ensure_ascii=False))
        return 0
    if args.add_days:
        print(add_days(args.add_days[0], int(args.add_days[1])))
        return 0
    if args.convert:
        print(convert_unit(float(args.convert[0]), args.convert[1], args.convert[2]))
        return 0

    if not args.question:
        ap.error("question je obavezan (ili koristi --calc-pdv/--add-days/--convert/--check-config)")

    g = GamaLite(config_path=args.config)
    res = g.answer(args.question, top_k=args.top_k)
    if args.json:
        print(json.dumps(res, indent=1, ensure_ascii=False))
    else:
        print(res["answer"])
        print("citations:", ", ".join(res["citations"]) or "-", file=sys.stderr)
        print("trace:", " | ".join(res["trace"]), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
