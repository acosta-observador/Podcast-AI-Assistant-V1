"""Liga o guião ao áudio final de uma versão de revisão: transcrição do Scribe + alinhamento por frase."""
from .align import align
from .script_parser import MIN_SENT_TOKENS, split_sentences
from .text import tokenize
from .transcribe import words_from_scribe


def sync_items(items: list[dict], raw: dict) -> dict:
    """items: [{id, text}] pela ordem do guião. Devolve {id: segundos}: o início de cada parágrafo no áudio.

    Cada parágrafo usa a primeira frase que for encontrada; a ordem tem de ser crescente (um episódio final diz cada
    coisa uma vez). Os que não se encontram ficam entre os vizinhos, em proporção."""
    words = words_from_scribe(raw)
    blocks = []
    for it in items:
        sents = [{"tokens": tokenize(s)} for s in split_sentences(it["text"])]
        sents = [s for s in sents if len(s["tokens"]) >= MIN_SENT_TOKENS] or [{"tokens": tokenize(it["text"])}]
        blocks.append({"sentences": sents})
    cand: dict[int, list[tuple]] = {}
    for o in align(blocks, words):
        cand.setdefault(o.block, []).append((o.sent, words[o.i0]["s"]))
    times: dict[int, float] = {}
    prev = -1.0
    for b in range(len(items)):
        opts = sorted(cand.get(b, []))
        if not opts:
            continue
        first = opts[0][0]
        ts = [t for s, t in opts if s == first] or [opts[0][1]]
        ok = [t for t in ts if t >= prev - 0.5]
        if not ok:
            continue
        times[b] = min(ok)
        prev = times[b]
    out: dict = {}
    known = sorted(times)
    for b, it in enumerate(items):
        if b in times:
            out[it["id"]] = round(times[b], 2)
        elif known:
            lo = max((k for k in known if k < b), default=None)
            hi = min((k for k in known if k > b), default=None)
            if lo is not None and hi is not None:
                out[it["id"]] = round(times[lo] + (times[hi] - times[lo]) * (b - lo) / (hi - lo), 2)
            else:
                out[it["id"]] = round(times[lo if lo is not None else hi], 2)
    return {"times": out, "matched": len(times), "total": len(items)}
