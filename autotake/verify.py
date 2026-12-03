"""Dupla verificação interna do AutoTake (os utilizadores não a veem; só a Administração).

Monta o áudio do AutoTake com as escolhas automáticas, transcreve-o outra vez com o Scribe e confere, corte a corte, se as
primeiras e as últimas palavras de cada take estão lá. Se faltar alguma (palavra cortada), alarga esse corte e repete uma vez.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from rapidfuzz import fuzz

from . import audio
from .pipeline import _files, build_cuts
from .transcribe import transcribe_scribe, words_from_scribe

EDGE_N = 2          # quantas palavras de cada ponta têm de aparecer
WIDEN = 0.45        # quanto se alarga um corte que perdeu palavras
SLACK = 0.15


def _found(tok: str, pool: list[str]) -> bool:
    return any(tok == w or (len(tok) >= 5 and fuzz.ratio(tok, w) >= 80) for w in pool)


def check_cut(expected: list[str], got: list[str]) -> dict:
    """Compara as palavras esperadas de um take com as que o Scribe ouviu no corte montado."""
    if not expected:
        return {"ok": True, "head": True, "tail": True}
    n = min(EDGE_N, len(expected))
    head = all(_found(t, got[:n + 2]) for t in expected[:n])
    tail = all(_found(t, got[-(n + 2):]) for t in expected[-n:])
    return {"ok": head and tail, "head": head, "tail": tail}


def cut_windows(cuts: list[dict]) -> list[tuple[float, float]]:
    """Posição de cada corte no áudio montado (início, fim), seguindo a mesma montagem de audio.render."""
    out, pos = [], 0.0
    for c in cuts:
        dur = max(0.05, c["end"] - c["start"])
        out.append((pos, pos + dur))
        pos += dur + max(0.0, c.get("gap_after", 0))
    return out


def evaluate(cuts: list[dict], expected: list[list[str]], out_words: list[dict]) -> list[dict]:
    res = []
    for c, exp, (a, b) in zip(cuts, expected, cut_windows(cuts)):
        got = [w["t"] for w in out_words if w["t"] and a - SLACK <= w["s"] < b + SLACK]
        r = check_cut(exp, got)
        r.update(block=c["block"], take=c["take"], seg=c.get("seg"), at=round(a, 1))
        res.append(r)
    return res


def _transcribe_montage(ep: Path, cuts: list[dict], api_key: str) -> list[dict]:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        audio.render(_files(ep)["raw"], cuts, tmp / "m.wav")
        audio.make_transcription_copy(tmp / "m.wav", tmp / "m.flac")
        return words_from_scribe(transcribe_scribe(tmp / "m.flac", api_key))


def _widen(result: dict, bad: list[dict], extra: float) -> None:
    for r in bad:
        b = next(b for b in result["blocks"] if b["index"] == r["block"])
        if r["seg"] is None:
            t = next(t for t in b["takes"] if t["n"] == r["take"])
            tgt = t["cut"]
        else:
            tgt = b["composite"]["cuts"][r["seg"]]
        if not r["head"]:
            tgt[0] = round(max(0.0, tgt[0] - extra), 3)
        if not r["tail"]:
            tgt[1] = round(tgt[1] + extra, 3)


def run(ep: Path, api_key: str, can_fix: bool = True, write_result=None) -> dict:
    """Verifica o episódio e, se puder, corrige. Grava ep/verify.json. 'write_result(result)' grava o result.json (com lock)."""
    result = json.loads((ep / "result.json").read_text())
    words = words_from_scribe(json.loads(_files(ep)["transcript"].read_text()))
    report = {"rounds": [], "fixed": 0}
    for rnd in range(2):
        cuts = build_cuts(result, {}, None)
        expected = [[w["t"] for w in words[c["i0"]:c["i1"] + 1] if w["t"]] for c in cuts]
        res = evaluate(cuts, expected, _transcribe_montage(ep, cuts, api_key))
        bad = [r for r in res if not r["ok"]]
        report["rounds"].append({"cuts": len(res), "problemas": len(bad), "detalhe": bad[:50]})
        if not bad or not can_fix or rnd == 1:
            break
        _widen(result, bad, WIDEN)
        (write_result or (lambda r: (ep / "result.json").write_text(json.dumps(r, ensure_ascii=False))))(result)
        report["fixed"] = len(bad)
    report["ok"] = report["rounds"][-1]["problemas"] == 0
    (ep / "verify.json").write_text(json.dumps(report, ensure_ascii=False))
    return report
