"""gama-lite: offline bosanski RAG paket (mali GGUF + Qdrant + ELIZA-BOX verifier)."""
from .verifier import (
    REFUSAL,
    verify,
    verify_tool_call,
    validate_json_schema,
    solve_exact,
    calc_pdv,
    add_days,
    convert_unit,
    norm,
    cwords,
)
from .orchestrator import GamaLite, INSTR, build_prompt

__all__ = [
    "GamaLite",
    "INSTR",
    "build_prompt",
    "REFUSAL",
    "verify",
    "verify_tool_call",
    "validate_json_schema",
    "solve_exact",
    "calc_pdv",
    "add_days",
    "convert_unit",
    "norm",
    "cwords",
]
__version__ = "0.1.0"
