"""Análise de Guião: as cenas do guião, os parágrafos de cada cena e, ao lado, os sons a ir buscar à ElevenLabs.

Os sons são texto livre, uma linha por som (escrito à mão ou sugerido pelo Claude). A Estrutura Plus lê estas linhas,
pede os áudios à ElevenLabs e põe-nos na linha do tempo.
"""
from __future__ import annotations

import hashlib
import json
import re

import httpx

from . import sounddesign as sd
from .script_parser import SCENE_RE, classify_items

read_items = classify_items
VISIBLE = ("narracao", "entrevista")      # o resto (títulos, avisos, notas da equipa) não interessa para o som
MUSIC_PREFIX = re.compile(r"^(m[úu]sica|music)\s*:\s*", re.I)
AMB_PREFIX = re.compile(r"^(ambiente|ambience)\s*:\s*", re.I)


# ---------- itens e cenas ----------
def link_blocks(items: list[dict], blocks: list[dict]) -> None:
    """Liga cada parágrafo de narração ao bloco do AutoTake com o mesmo texto (a Estrutura Plus mede o tempo por blocos).
    Primeiro texto igual; o que sobrar liga-se ao bloco livre mais parecido (guião ligeiramente mexido depois de processado)."""
    import difflib

    def norm(t: str) -> str:
        return re.sub(r"\s+", " ", t).strip().lower()
    pool: dict[str, list[int]] = {}
    for b in blocks:
        pool.setdefault(norm(b["text"]), []).append(b["index"])
    used: set[int] = set()
    for it in items:
        it.pop("block", None)
        if it["type"] == "narracao":
            lst = pool.get(norm(it["text"]))
            if lst:
                it["block"] = lst.pop(0)
                used.add(it["block"])
    free = [(b["index"], norm(b["text"])) for b in blocks if b["index"] not in used]
    if not free:
        return
    for it in items:
        if it["type"] != "narracao" or "block" in it or not free:
            continue
        nt, best, bi = norm(it["text"]), 0.0, None
        for k, (idx, nb) in enumerate(free):
            sm = difflib.SequenceMatcher(None, nt, nb, autojunk=False)
            if sm.real_quick_ratio() < 0.8 or sm.quick_ratio() < 0.8:
                continue
            r = sm.ratio()
            if r > best:
                best, bi = r, k
        if bi is not None and best >= 0.82:
            it["block"] = free.pop(bi)[0]


_AUTO_TITLE = re.compile(r"^(cena|scene)\s*\d+$", re.I)
_YEAR = re.compile(r"\b(19\d\d|20[0-2]\d)\b")


def scene_facts(items: list[dict], sc: dict) -> dict:
    """O 'sumo' de uma cena, tirado do próprio guião (sem Claude): primeira frase da narração, anos citados, quem fala."""
    mine = [it for it in items if sc["from"] <= it["id"] <= sc["to"]]
    nar = [it for it in mine if it["type"] == "narracao"]
    first = re.split(r"(?<=[.!?…])\s+", nar[0]["text"].strip())[0] if nar else ""
    years = sorted({int(y) for it in mine if it["type"] in ("narracao", "entrevista") for y in _YEAR.findall(it["text"])})
    who: list[str] = []
    for it in mine:
        if it["type"] == "entrevista" and it.get("speaker"):
            name = re.split(r"\bEP\b|\bSOM\b", re.sub(r"^[…\s.]+", "", it["speaker"]), flags=re.I)[0].strip(" ,-–").title()
            if name and name not in who:
                who.append(name)
    return {"summary": first[:140].rstrip(), "years": years[:12], "speakers": who, "words": sum(len(it["text"].split()) for it in nar)}


def scene_label(sc: dict) -> str:
    """Nome para mostrar: o título do guião, ou (se a cena é só 'CENA 3') o resumo."""
    t = (sc.get("title") or "").strip()
    return (sc.get("summary") or t) if _AUTO_TITLE.match(t) and sc.get("summary") else t


def scene_context(an: dict, sc: dict) -> str:
    """Cabeçalho que o Claude lê antes da cena: onde ela cabe no episódio, época, quem fala, duração aproximada."""
    scenes = an.get("scenes") or []
    lines = [f"Cena {sc['n']}" + (f": {sc['title']}" if sc.get("title") and not _AUTO_TITLE.match(sc["title"]) else "")]
    if sc.get("summary"):
        lines.append(f"Começa assim: {sc['summary']}")
    if sc.get("years"):
        y = sc["years"]
        lines.append("Época citada: " + (str(y[0]) if len(y) == 1 else f"{y[0]} a {y[-1]}"))
    if sc.get("speakers"):
        lines.append("Entrevistados nesta cena: " + ", ".join(sc["speakers"]))
    if sc.get("words"):
        lines.append(f"Narração: {sc['words']} palavras (cerca de {max(10, round(sc['words'] / 2.6))} segundos)")
    b = sc.get("brief") or {}
    if b.get("summary"):
        lines.append("RESUMO DA CENA: " + b["summary"])
    if b.get("setting"):
        lines.append("Lugar, época e acústica: " + b["setting"])
    if b.get("mood"):
        lines.append("Clima: " + b["mood"])
    if b.get("palette"):
        lines.append("Fontes de som prováveis: " + "; ".join(b["palette"][:10]))
    if b.get("layering"):
        lines.append("Camadas sugeridas: " + b["layering"])
    if len(scenes) > 1:
        lines.append("O episódio, cena a cena: " + " | ".join(f"{x['n']}. {scene_label(x)[:70]}" for x in scenes if scene_label(x)))
    return "\n".join(lines)


def local_scenes(items: list[dict]) -> list[dict]:
    """As cenas são as 'CENA n - título' do guião. O que vem antes da primeira (avisos, teaser) junta-se à primeira cena
    e o que vem depois da última (próximo episódio, créditos) à última."""
    if not items:
        return []
    heads = [it for it in items if it["type"] == "titulo" and SCENE_RE.match(it["text"])]
    if not heads:
        return [{"n": 1, "title": "Episódio", "from": items[0]["id"], "to": items[-1]["id"]}]
    out = []
    for i, h in enumerate(heads):
        title = re.sub(r"^[\[(#\s]*(cena|scene)\s*\d+\s*[-–—:.]?\s*", "", h["text"], flags=re.I).strip()
        out.append({"n": i + 1, "title": title or f"Cena {i + 1}", "from": h["id"],
                    "to": (heads[i + 1]["id"] - 1) if i + 1 < len(heads) else items[-1]["id"]})
    out[0]["from"] = items[0]["id"]
    for sc in out:
        sc.update(scene_facts(items, sc))
    return out


def scenes_for_structure(an: dict, blocks: list[dict]) -> list[dict]:
    """Cenas da análise em blocos do AutoTake (a Estrutura Plus trabalha por blocos)."""
    items = an.get("items") or []
    link_blocks(items, blocks)
    out = []
    for sc in an.get("scenes", []):
        bl = [it["block"] for it in items if sc["from"] <= it["id"] <= sc["to"] and it.get("block")]
        if bl:
            out.append({"n": sc["n"], "title": f"Cena {sc['n']}", "subtitle": scene_label(sc), "setting": "", "blocks": sorted(set(bl))})
    return out


# ---------- linhas de som ----------
SEQ_PREFIX = re.compile(r"^(depois|then)\s*:\s*", re.I)          # continua logo a seguir ao som da linha anterior (mesmo gesto)
SPOT_PREFIX = re.compile(r"^(pontual|spot)\s*:\s*", re.I)       # som pontual do lugar, espalhado pela duração do ambiente


def parse_lines(text: str) -> list[dict]:
    """Uma linha por som. 'porta pesada a fechar @ A sede da Polícia' fixa o ponto do texto onde entra.
    'música: piano lento' pede música; 'ambiente: ...' uma cama contínua do lugar; 'pontual: ...' um som esporádico do lugar
    (apito, buzina ao longe); 'depois: ...' um som que vem logo a seguir ao da linha anterior (maçaneta, depois o ranger da porta)."""
    out = []
    for raw in (text or "").splitlines():
        s = raw.strip().lstrip("-•*·").strip()
        if not s:
            continue
        kind, seq, spot = "sfx", False, False
        if MUSIC_PREFIX.match(s):
            kind, s = "music", MUSIC_PREFIX.sub("", s).strip()
        elif AMB_PREFIX.match(s):
            kind, s = "ambience", AMB_PREFIX.sub("", s).strip()
        if kind == "sfx" and SEQ_PREFIX.match(s):
            seq, s = True, SEQ_PREFIX.sub("", s).strip()
        if kind in ("sfx", "ambience") and SPOT_PREFIX.match(s):
            kind, spot, s = "ambience", True, SPOT_PREFIX.sub("", s).strip()
        body, _, anchor = s.partition("@")
        if body.strip():
            out.append({"text": body.strip()[:300], "anchor": anchor.strip()[:120], "kind": kind, "seq": seq, "spot": spot})
    return out


def scene_lines(an: dict, sc: dict) -> dict[int, list[dict]]:
    items = {it["id"]: it for it in an.get("items", [])}
    out = {}
    for iid in range(sc["from"], sc["to"] + 1):
        it = items.get(iid)
        if it and it["type"] == "narracao":
            ls = parse_lines((an.get("lines") or {}).get(str(iid), ""))
            if ls:
                out[iid] = ls
    return out


def count_lines(an: dict, sc: dict) -> int:
    return sum(len(v) for v in scene_lines(an, sc).values())


def lines_fate(an: dict, sc: dict, timed_blocks: set) -> dict:
    """Das linhas de som de uma cena: quantas podem entrar na linha do tempo e porque é que as outras não (precisa de link_blocks feito)."""
    items = {it["id"]: it for it in an["items"]}
    out = {"ok": 0, "nolink": 0, "notake": 0, "notake_paras": []}
    for iid, ls in scene_lines(an, sc).items():
        blk = items[iid].get("block")
        if blk is None:
            out["nolink"] += len(ls)
        elif blk not in timed_blocks:
            out["notake"] += len(ls)
            out["notake_paras"].append(blk)
        else:
            out["ok"] += len(ls)
    return out


def lines_sig(an: dict, sc: dict) -> str:
    keep = [(iid, [(l["text"], l["anchor"], l["kind"], l["seq"], l["spot"]) for l in ls]) for iid, ls in scene_lines(an, sc).items()]
    return hashlib.md5(json.dumps(keep, ensure_ascii=False).encode()).hexdigest()[:12]


# ---------- Claude ----------
def _call(system: str, user: str, key: str, max_tokens: int, timeout: int = 300, model: str | None = None) -> dict:
    r = httpx.post(sd.ANTHROPIC_URL, timeout=timeout, headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
                   json={"model": model or sd.ANTHROPIC_MODEL, "max_tokens": max_tokens, "system": system,
                         "messages": [{"role": "user", "content": user}]})
    if r.status_code != 200:
        raise RuntimeError(f"A Anthropic devolveu {r.status_code}: {r.text[:300]}")
    body = r.json()
    stop = body.get("stop_reason")
    text = "".join(p.get("text", "") for p in body.get("content", []))
    if stop == "max_tokens":
        raise RuntimeError("A resposta do Claude foi cortada por ser demasiado longa. Tenta outra vez ou divide a cena.")
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise RuntimeError(f"O Claude não devolveu JSON (fim: {stop}). Início da resposta: {text[:160]!r}")
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError as e:
        raise RuntimeError(f"O Claude devolveu JSON inválido ({e}). Início da resposta: {text[:160]!r}")


# ---------- resumo de cada cena (Claude) ----------
SUMMARY_SYSTEM = """És o sonoplasta e argumentista de áudio de um podcast true crime em português (Podcast Plus, Observador). Recebes TODAS as
cenas de um episódio, com o texto da narração e os excertos de entrevista. Para cada cena escreves uma ficha curta que depois serve para
escolher e escrever os sons (efeitos, ambientes, música) com muito mais critério.

Para cada cena devolves:
- "summary": 2 a 3 frases em português: o que acontece, quem está lá, o que está em jogo, o ponto de viragem. Factos do texto, sem inventar.
- "setting": lugar, época e acústica em poucas palavras ("esquadra da PJ, 1998, sala fechada com eco de tijoleira e telefones fixos").
- "mood": o clima emocional e o arco do som ("tensão contida que sobe até ao confronto, depois silêncio").
- "palette": 4 a 8 fontes de som concretas e específicas que esta cena pede, no tempo e lugar certos (objetos, materiais, ações, pessoas),
  em português. Nada de genérico: "porta de ferro de cela a fechar" e não "porta".
- "layering": 1 a 2 frases sobre COMO pôr em camadas os sons desta cena: o que é fundo contínuo, o que são pontuais, que momentos merecem
  várias camadas ao mesmo tempo (ex.: impacto + detalhe + cauda no espaço) e o que deve ficar em silêncio.

Só usas o que o texto diz ou o que é típico do lugar e da época. Negações, hipóteses e metáforas não são acontecimentos.
Responde APENAS com JSON: {"scenes": [{"n": 1, "summary": "...", "setting": "...", "mood": "...", "palette": ["..."], "layering": "..."}]}"""


def summarize_scenes(an: dict, key: str) -> dict[int, dict]:
    """Uma chamada ao Claude para o episódio todo: ficha de cada cena. Devolve {n: brief}."""
    items = an.get("items") or []
    parts = []
    for sc in an.get("scenes", []):
        mine = [it for it in items if sc["from"] <= it["id"] <= sc["to"] and it["type"] in VISIBLE]
        body = "\n".join(f"{'NARRAÇÃO' if it['type'] == 'narracao' else 'ENTREVISTA'}: {it['text'][:900]}" for it in mine)
        title = f" · {sc['title']}" if sc.get("title") and not _AUTO_TITLE.match(sc["title"]) else ""
        parts.append(f"=== CENA {sc['n']}{title} ===\n{body[:7000]}")
    data = _call(SUMMARY_SYSTEM, "\n\n".join(parts), key, 9000, timeout=420, model=sd.ANTHROPIC_MODEL)
    out: dict[int, dict] = {}
    for x in data.get("scenes", []):
        try:
            n = int(x.get("n"))
        except (TypeError, ValueError):
            continue
        out[n] = {"summary": str(x.get("summary", "")).strip()[:700], "setting": str(x.get("setting", "")).strip()[:300],
                  "mood": str(x.get("mood", "")).strip()[:300],
                  "palette": [str(p).strip()[:80] for p in (x.get("palette") or []) if str(p).strip()][:10],
                  "layering": str(x.get("layering", "")).strip()[:500]}
    if not out:
        raise RuntimeError("O Claude não devolveu resumos das cenas.")
    return out


# ---------- linhas de som: sugestões ----------
SUGGEST_SYSTEM = """És o sonoplasta de um podcast true crime em português (Podcast Plus, Observador). Recebes o texto de UMA cena, parágrafo
a parágrafo, e sugeres os sons a ir buscar a um gerador de efeitos sonoros (ElevenLabs) para os pôr na linha do tempo.
Tom: sombrio, tenso, sóbrio e realista. O objetivo é uma cena BEM PREENCHIDA e RICA de sons, como a faz um sonoplasta profissional:
nunca com a ideia mais simples da frase, sempre com o que realmente se ouviria ali.

Cada parágrafo tem uma etiqueta: NARRAÇÃO (lida pelo narrador) ou ENTREVISTA (excerto de entrevista ou arquivo: não leva sons).
Só sugeres sons para parágrafos de NARRAÇÃO. Alguns parágrafos mostram "já tem": são sons que já estão escritos; não os repitas,
acrescenta outros.

# COMO ESCREVER AS LINHAS (uma linha = um som)
Cada linha é um só som, em português, 3 a 8 palavras, ESPECÍFICO ("porta de ferro enferrujada de cela", não "porta").
Depois de " @ " podes pôr 3 a 6 palavras EXATAS do parágrafo onde o som entra. Sem " @ ", o som é distribuído ao longo do parágrafo.
Há quatro mecanismos, e deves usá-los todos:

1) SEQUÊNCIA ("depois:"). Um gesto real quase nunca é um som só: é uma sequência. Uma linha que começa por "depois:" entra logo a
   seguir ao som da linha anterior (sem " @ "). Uma porta a abrir não é só o ranger:
     maçaneta de porta de madeira a rodar @ abriu a porta
     depois: trinco metálico a soltar-se
     depois: porta pesada de madeira a ranger devagar
     depois: passos lentos a entrar numa sala de madeira
   Outros: carro a chegar (motor a aproximar-se, travão, porta do carro a abrir e fechar, chaves a tilintar); telefone (levantar
   o auscultador, voz abafada, pousar); carta (envelope a rasgar, papel a desdobrar); café (chávena a pousar, colher a mexer);
   elevador (botão, portas a abrir, sinal discreto); mala (fechos, tecido, pancada).

2) CAMADAS ("mesmo @"). Dois a quatro sons que acontecem AO MESMO TEMPO e se complementam: escreve as linhas com EXATAMENTE as
   mesmas palavras depois de " @ ". Cada camada com a sua função e outra gama de frequências:
   o corpo ("porta de ferro a bater"), o pormenor ("chaves a tilintar no chão") e o espaço/cauda ("eco longo num corredor de pedra").

3) AMBIENTE ("ambiente:"), uma cama contínua do lugar, escrita no primeiro parágrafo em que o lugar ou a hora mudam (dura até à
   próxima linha "ambiente:" ou ao fim da cena; só repetes quando o lugar muda). Um ambiente NUNCA é uma linha só. Pensa
   mais fundo do que a frase: "um estádio de futebol" não é "estádio com adeptos". Para cada lugar responde mentalmente:
   quem está lá, o que fazem, o que se ouve perto, o que se ouve longe, o que acontece de vez em quando, o que o espaço faz ao som.
   E escreve:
   - 1 linha "ambiente:" de BASE (a cama contínua, larga e estável: "ambiente: multidão de estádio, rugido contínuo e distante");
   - 1 linha "ambiente:" de TEXTURA (outra camada contínua e diferente: "ambiente: adeptos a cantar em coro ao longe, tambores de claque");
   - 1 a 3 linhas "pontual:" (sons esporádicos do lugar, que o sistema espalha pela duração: "pontual: apito de árbitro ao longe",
     "pontual: pancada seca de chuto numa bola", "pontual: corrida de botas na relva", "pontual: speaker de estádio abafado").
   Outros exemplos de pensar fundo: esquadra anos 90 (ventoinha e telefones ao longe; teclas de máquina de escrever, tosse, passos
   no corredor, porta de gabinete); rua à noite (trânsito distante, vento; cão ao longe, passos, janela a fechar, motor de
   mota); tribunal (murmúrio de sala, eco de pedra; cadeiras a arrastar, pasta a fechar, martelo, porta pesada); redação de jornal
   dos anos 90 (teclas, telefones; fotocopiadora, papel, impressora matricial); casa de madrugada (silêncio denso, relógio,
   frigorífico; tábua a ranger, torneira a pingar).

4) PONTOS ÚNICOS: sons soltos de um objeto ou ação nomeados no texto.

# DENSIDADE (nível pedido no fim da mensagem; se não houver, usa NORMAL)
- SECO: 1 som por momento; um ambiente de base por lugar e nada mais.
- NORMAL: os momentos importantes levam sequência ou camadas (2 a 3 linhas); ambiente base + textura e 1 pontual em cada lugar.
- RICO: os momentos importantes levam 3 a 5 linhas (sequência E camadas); ambiente com base, textura e 2 a 3 pontuais.
Em qualquer nível: parágrafos de ação, deslocações, objetos, documentos ou confronto levam sons a cada poucos segundos; parágrafos
de pura opinião, análise, datas ou cronologia seca levam pouco ou nada (só o ambiente a continuar).
Uma cena com 10 parágrafos de narração deve sair com pelo menos 25 linhas (NORMAL) contando sequências, camadas e ambientes.

# SONS QUE COSTUMAM SAIR MAL NO GERADOR (descreve-os de outra forma)
- Vozes e multidões inteligíveis: pede sempre "murmúrio indistinto, sem palavras" ou "coro de cânticos distante".
- Gritos de pânico, choro e risos: evita; mostra a reação por outra via (cadeira a cair, respiração, silêncio).
- Sirenes e buzinas: só ao longe e curtas. Tiros: um só e seco, com eco; nunca rajadas longas.
- Instrumentos e música dentro de efeitos: evita.
- Sons "de banco de efeitos" cómicos (ranger exagerado, pancadas de desenho animado): prefere o som realista e contido.

# REGRAS DE LEITURA
Lê cada parágrafo literalmente. Só podes sugerir sons de coisas que ACONTECEM fisicamente ou que são típicas do lugar descrito.
Negações ("não bateu à porta"), hipóteses, perguntas, metáforas e factos só contados de passagem NÃO dão som.
Usa o "RESUMO DA CENA" e as "Camadas sugeridas" no cabeçalho. Música: no máximo UMA linha na cena toda, só se a cena a pedir,
no parágrafo onde entra, escrita em português como uma descrição de banda sonora, com percussão/ritmo, harmonia e clima, um
instrumento em destaque e o género ou referência ("tipo série policial"): "música: percussão suave a marcar o tempo, harmonia
ominosa, tipo série policial, guitarra elétrica escura ao longe". Nada de "drone" ou "pulso" vagos.

Faz dois passos e devolve-os.
PASSO 1, "reading": só para os parágrafos que têm uma negação, hipótese, pergunta, metáfora ou facto contado de passagem que
  poderia enganar, escreve {"item": n, "not_happening": ["o que NÃO acontece"]}. Os restantes não entram.
PASSO 2, "paragraphs": {"item": n, "sounds": ["linha 1", "linha 2"]} para cada parágrafo de NARRAÇÃO com sons, por ordem de
  escuta (a ordem das linhas importa por causa de "depois:").

Responde APENAS com JSON: {"reading": [...], "paragraphs": [...]}"""

REFINE_SYSTEM = """És o realizador de som de um podcast true crime em português (Podcast Plus). Um sonoplasta júnior escreveu o rascunho
dos sons de UMA cena. Tu revês-o com olho crítico e devolves a versão final.

Sintaxe das linhas (já usada no rascunho): uma linha = um som; " @ frase" fixa o ponto do texto; "depois: som" continua logo a seguir ao
anterior (sequência de um mesmo gesto); linhas com o mesmo " @ " são camadas simultâneas; "ambiente: ..." é uma cama contínua do lugar;
"pontual: ..." é um som esporádico do lugar; "música: ..." é música.

Verifica, por esta ordem, e corrige:
1. POBREZA DE GESTOS: algum objeto/ação com um só som onde o gesto real tem vários (porta só ranger sem maçaneta, carro só motor sem
   porta, telefone só toque sem atender)? Acrescenta as linhas "depois:" em falta.
2. AMBIENTES POBRES: algum lugar com menos de base + textura + 1 pontual (no nível NORMAL; RICO pede 2 a 3 pontuais)? Pensa mais fundo
   que a frase: quem está lá, o que faz, o que se ouve perto, longe e de vez em quando. Acrescenta.
3. ÉPOCA E LUGAR: algum som contradiz a época ou o lugar (telemóvel nos anos 80)? Corrige ou remove.
4. BURACOS: parágrafos de ação sem som, ou mais de 10 segundos de ação sem nenhum? Preenche (sem inventar ações que o texto não tem).
5. FARSOLA: sons cómicos, genéricos ou de banco de efeitos; vozes ou gritos inteligíveis; sirenes longas; rajadas. Reescreve de forma
   realista e contida, ou remove.
6. NEGAÇÕES e metáforas: algum som para algo que NÃO acontece? Remove.
7. SOBRECARGA: sons que competem com a narração em parágrafos de opinião/cronologia. Remove ou reduz.
Mantém o que está bom. Não repitas a mesma coisa descrita duas vezes. Linhas curtas (3 a 8 palavras), em português.

Responde APENAS com JSON: {"notes": "2 a 4 frases: o que mudaste e porquê", "paragraphs": [{"item": n, "sounds": ["linha", ...]}]}
com TODOS os parágrafos do rascunho (os que não mudas, repete-os iguais)."""

DENSITIES = {"seco": "SECO", "normal": "NORMAL", "rico": "RICO"}


def _paragraph_text(an: dict, mine: list[dict], drafts: dict[int, str] | None = None) -> str:
    tag = {"narracao": "NARRAÇÃO", "entrevista": "ENTREVISTA"}

    def have(it):
        if drafts is not None:
            ls = [l for l in drafts.get(it["id"], "").splitlines() if l.strip()]
            return ("\n   RASCUNHO:\n" + "\n".join("   " + l for l in ls)) if ls else ""
        ls = [l for l in (an.get("lines") or {}).get(str(it["id"]), "").splitlines() if l.strip()]
        return f"\n   (já tem: {'; '.join(ls)})" if ls and it["type"] == "narracao" else ""
    return "\n\n".join(f"[{it['id']}] {tag[it['type']]}{' · ' + it['speaker'] if it.get('speaker') else ''}: {it['text'][:1500]}{have(it)}"
                       for it in mine)


def _clean_sounds(p: dict) -> list[str]:
    sounds = p.get("sounds", [])
    if isinstance(sounds, str):
        sounds = sounds.splitlines()
    return [str(x).strip() for x in sounds if str(x).strip()]


def _paragraph_map(data: dict, valid: set[int]) -> dict[int, str]:
    out: dict[int, str] = {}
    paras = data.get("paragraphs", [])
    if isinstance(paras, dict):                         # {"8": ["som", ...]}
        paras = [{"item": k, "sounds": v} for k, v in paras.items()]
    for p in paras:
        if not isinstance(p, dict):
            continue
        try:
            iid = int(p.get("item"))
        except (TypeError, ValueError):
            continue
        sounds = _clean_sounds(p)
        if iid in valid and sounds:
            out[iid] = "\n".join(sounds[:24])
    return out


def suggest_scene(an: dict, n: int, key: str, guide: str = "", notes: str = "", density: str = "normal") -> dict[int, str]:
    """O Claude lê a cena e sugere linhas de som por parágrafo (rascunho + revisão do 'realizador'). Devolve {item: 'linha\\nlinha'}."""
    sc = next(x for x in an["scenes"] if x["n"] == n)
    mine = [it for it in an["items"] if sc["from"] <= it["id"] <= sc["to"] and it["type"] in VISIBLE]
    dens = DENSITIES.get(density, "NORMAL")
    ctx = scene_context(an, sc)
    msg = ctx + "\n\n" + _paragraph_text(an, mine)
    if notes.strip():
        msg += f"\n\nNOTAS DO UTILIZADOR PARA ESTA CENA (têm prioridade):\n{notes.strip()}"
    msg += f"\n\nNÍVEL DE DENSIDADE: {dens}"
    system = SUGGEST_SYSTEM
    if guide.strip():
        system += "\n\n# GUIA DE ABORDAGEM DO UTILIZADOR (tem prioridade sobre o que acima for contrário)\n\n" + guide
    data = _call(system, msg, key, 12000, timeout=420)
    valid = {it["id"] for it in mine if it["type"] == "narracao"}
    out = _paragraph_map(data, valid)
    if not out:
        raise RuntimeError(f"O Claude leu a cena mas não sugeriu sons (devolveu {len(data.get('paragraphs', []))} parágrafos, {len(valid)} de narração). "
                           "Escreve uma nota para o Claude a pedir sons concretos, ou escreve os sons à mão.")
    try:                                                # segunda passagem: o realizador de som revê o rascunho (se falhar, fica o rascunho)
        rev = _call(REFINE_SYSTEM, ctx + "\n\n" + _paragraph_text(an, mine, out) + f"\n\nNÍVEL DE DENSIDADE: {dens}"
                    + (f"\n\nNOTAS DO UTILIZADOR (têm prioridade):\n{notes.strip()}" if notes.strip() else ""),
                    key, 12000, timeout=420)
        better = _paragraph_map(rev, valid)
        if sum(len(v.splitlines()) for v in better.values()) >= 0.7 * sum(len(v.splitlines()) for v in out.values()):
            out = {**out, **better}
    except Exception:
        pass
    return out


NORMALIZE_SYSTEM = """Escreves os prompts finais para a ElevenLabs (efeitos sonoros SFX v3 e música) a partir de pedidos em português ou inglês, para um
podcast true crime sombrio e sóbrio. A ElevenLabs não melhora prompts: tudo o que importa tem de estar no teu texto, em inglês.
Recebes o CONTEXTO DA CENA (resumo, lugar, época, clima, camadas) e, para cada pedido, o parágrafo do guião onde entra. Usa-os para
tornar cada som específico daquela cena, daquele lugar e daquela época, e nunca genérico.
Para cada pedido, na mesma ordem, devolve "prompt", "label" (nome curto em português, 2 a 3 palavras) e "duration" em segundos.

EFEITOS (pedido normal): UM só som por pedido, descrito com riqueza e personalidade, em 15 a 35 palavras, por esta ordem de ideias:
  a fonte e o material (heavy oak door, rusty iron cell gate, worn leather shoes), a ação concreta e o seu carácter (slams, drags,
  creaks slowly), o espaço acústico (empty stone stairwell, small tiled room, open street at night), a distância e o ponto de escuta
  (close-up, mid distance, far away, through a wall), a textura e a intensidade, a época se importar (1990s), e COMO TERMINA
  (sharp cut, long echoing tail, slow fade-out).
  Frases curtas e concretas. Evita palavras vazias (nice, cool, strange) e os sons "de banco de efeitos": quer-se um som com identidade.
  Nunca juntes dois sons diferentes num prompt (nada de "X followed by Y"): isso é feito com dois pedidos.
  Bom: "heavy rusty iron cell door slamming shut in an empty concrete corridor, close perspective, sharp metallic bang with a long dark echo that fades away"
  Bom: "old rotary desk phone ringing twice in a quiet 1990s police office, mid distance, slightly muffled by a closed door, bell with a worn plastic rattle"
  Mau: "door sound" (pobre) e "typewriter followed by phone" (dois sons).
"duration" (duração natural, incluindo a cauda; nunca cortes um som a meio): impactos e portas 3 a 5 s; passos, objetos e papel 2 a 5 s;
  veículos, multidões e máquinas 5 a 12 s. Só abaixo de 2 s para um clique seco.

CAMADAS: se um pedido vier marcado "(camada do mesmo momento que o n)", é uma camada do mesmo momento que outro. Tem de soar a coisa
DIFERENTE e complementar (outra gama de frequências, outra função: corpo grave, pormenor agudo, cauda do espaço), nunca uma repetição.
A cauda do espaço pode ser mais longa (6 a 10 s) e mais suave.

SEQUÊNCIA: se um pedido vier marcado "(logo a seguir ao n)", é o passo seguinte do MESMO gesto (maçaneta, depois o ranger da porta).
Descreve só esse passo, com a mesma sala, o mesmo material e a mesma perspetiva do anterior (para soarem ao mesmo sítio), e o início
natural do som (sem silêncio inicial). A "duration" de cada passo é curta e exata (um clique de trinco 0.5 a 1 s; a porta a ranger 2 a 3 s):
o sistema encadeia os passos pela duração, por isso não deixes folga nem cauda desnecessária, exceto no último passo, que pode ter a cauda.

SONS QUE SAEM MAL: nunca peças vozes ou multidões inteligíveis (usa "indistinct murmur, no intelligible words" ou "distant chanting crowd"),
gritos de pânico, rajadas longas de tiros, sirenes longas, nem música dentro de um efeito. Prefere sempre o som realista e contido.

MÚSICA (pedidos que começam por "música" ou "music"): um prompt de 20 a 45 palavras, em camadas, como a descrição de uma banda sonora:
percussão ou ritmo (ex.: soft ticking percussion), harmonia e clima (ominous harmony, melancholic strings), instrumento principal ou
textura com a sua posição na mistura (a gentle dark electric guitar in the distance, sparse felt piano), o género ou a referência de
ecrã (for a detective TV show, nordic noir documentary, true crime podcast underscore), e o carácter (mysterious, tense, restrained).
Evita descrições vagas e aborrecidas como "drone", "pulse", "dark ambient" sozinhas: têm de aparecer instrumentos e movimento concretos.
Sem nomes de artistas. Instrumental. Tem de funcionar como cama discreta sob uma voz. "duration": 20 a 60.
 Exemplo: "soft ticking percussion, ominous harmony for a detective TV show, mysterious, a gentle dark electric guitar in the distance"

AMBIENTE: há três tipos, indicados no pedido.
 - "ambiente (base)": a cama contínua e larga do lugar, estável, sem eventos que se destaquem (nada de buzinas ou vozes nítidas), com a
   fonte, o espaço e a distância (ex.: distant stadium crowd roar, continuous, wide open space, steady). 15 a 35 palavras, "duration" 24.
 - "ambiente (textura)": outra camada contínua, DIFERENTE da base, que lhe dá vida e personalidade (ex.: supporters chanting in unison far
   away with muffled bass drums). Também contínua e sem destaques. 15 a 35 palavras, "duration" 24.
 - "pontual": UM som esporádico do lugar, curto e isolado (ex.: a referee whistle blowing once, far away in a large open stadium). Com
   início e fim claros. 8 a 25 palavras, "duration" 3 a 8.

Responde APENAS com JSON: {"items": [{"prompt": "...", "label": "...", "duration": n}]}"""


def normalize_lines(lines: list[dict], key: str | None, context: str = "") -> list[dict]:
    """Linhas de som → prompts ricos em inglês (um pedido ao Claude para a cena toda, com o resumo da cena como contexto)."""
    fallback = [{"prompt": l["text"], "label": " ".join(l["text"].split()[:3]),
                 "duration": 20.0 if l["kind"] == "music" else 25.0 if l["kind"] == "ambience" else 3.0} for l in lines]
    if not key or not lines:
        return fallback
    try:
        seen: dict[tuple, int] = {}
        rows = []
        for i, l in enumerate(lines):
            tag = ""
            if l.get("seq") and i and l["kind"] == "sfx":
                tag = f" (logo a seguir ao {i})"
            elif l.get("anchor") and l["kind"] == "sfx":
                k = (l.get("para", "")[:60], l["anchor"].lower())
                if k in seen:
                    tag = f" (camada do mesmo momento que o {seen[k]})"
                else:
                    seen[k] = i + 1
            para = f"\n   parágrafo: {l['para'][:260]}" if l.get("para") else ""
            pre = ("música: " if l["kind"] == "music" else "pontual: " if l.get("spot") else
                   f"ambiente ({'base' if l.get('arole', 'base') == 'base' else 'textura'}): " if l["kind"] == "ambience" else "")
            rows.append(f"{i + 1}. {pre}{l['text']}{tag}{para}")
        req = (f"CONTEXTO DA CENA:\n{context}\n\n" if context.strip() else "") + "PEDIDOS:\n" + "\n".join(rows)
        data = _call(NORMALIZE_SYSTEM, req, key, 8000, timeout=180, model=sd.ANTHROPIC_MODEL)
        items = data.get("items", [])
        if len(items) != len(lines):
            return fallback
        out = []
        for x, fb in zip(items, fallback):
            try:
                dur = float(x.get("duration", fb["duration"]))
            except (TypeError, ValueError):
                dur = fb["duration"]
            out.append({"prompt": str(x.get("prompt") or fb["prompt"])[:450], "label": str(x.get("label") or fb["label"])[:40], "duration": dur})
        return out
    except Exception:
        return fallback


# ---------- ponte para a Estrutura Plus ----------
AMB_CHUNK = 28.0          # a ElevenLabs gera até 30 s de cada vez: os ambientes longos são blocos encadeados com crossfade
AMB_OVERLAP = 2.5
AMB_GAIN = {"base": 0.6, "textura": 0.45, "pontual": 0.5}
SEQ_OVERLAP = 0.85        # o passo seguinte de um gesto entra a 85% da duração do anterior (os sons encavalitam-se um pouco)
MAX_SPOTS = 4


def _ambience_chunks(a0: float, a1: float) -> list[tuple[float, float, float, float]]:
    """Troços (início, duração, fade de entrada, fade de saída) para cobrir [a0, a1] com blocos de ~28 s sobrepostos."""
    span = max(8.0, a1 - a0)
    out, t = [], a0
    while True:
        rest = a0 + span - t
        if rest <= AMB_CHUNK + 6.0:                      # o último troço leva o resto (até 30 s), sem sobras minúsculas
            out.append((t, min(30.0, max(8.0, rest)), AMB_OVERLAP if out else 1.0, 1.5))
            break
        out.append((t, AMB_CHUNK, AMB_OVERLAP if out else 1.0, AMB_OVERLAP))
        t += AMB_CHUNK - AMB_OVERLAP
    return out


def cues_for_scene(an: dict, n: int, tl: dict, key: str | None) -> tuple[list[dict], int]:
    """Linhas de som de uma cena → sons na linha do tempo. Devolve (sons, nº de linhas sem tempo).
    Cada gesto (sequência 'depois:' e camadas simultâneas) e cada ambiente (blocos encadeados) leva um 'group', para a app os mostrar juntos."""
    sc = next((x for x in an.get("scenes", []) if x["n"] == n), None)
    tsc = next((x for x in tl.get("scenes", []) if x["n"] == n), None)
    if not sc or not tsc:
        return [], 0
    items = {it["id"]: it for it in an["items"]}
    timed = {b["block"]: b for b in tl["blocks"]}
    per = scene_lines(an, sc)
    flat = [(iid, l) for iid, ls in per.items() for l in ls]
    if not flat:
        return [], 0
    for iid, ls in per.items():                          # base e textura dos ambientes contínuos de cada parágrafo
        k = 0
        for l in ls:
            if l["kind"] == "ambience" and not l["spot"]:
                l["arole"] = "base" if k == 0 else "textura"
                k += 1
    norm = normalize_lines([{**l, "para": items[iid]["text"]} for iid, l in flat], key, scene_context(an, sc))
    # onde começa o ambiente de cada parágrafo e onde acaba (no parágrafo seguinte que traga ambiente, ou no fim da cena)
    amb_paras = [iid for iid, ls in per.items() if any(l["kind"] == "ambience" for l in ls) and timed.get(items[iid].get("block"))]
    heads = {iid: sum(1 for l in ls if l["kind"] in ("sfx", "music") and not l["seq"]) for iid, ls in per.items()}
    cues: list[dict] = []
    skipped = 0
    seen_head: dict[int, int] = {}
    prev = None                                          # último efeito (para o "depois:")
    gid = 0
    groups: dict[str, list[dict]] = {}
    for (iid, l), nm in zip(flat, norm):
        blk = items[iid].get("block")
        b = timed.get(blk)
        if not b:
            skipped += 1
            continue
        blen = max(0.5, b["end"] - b["start"])
        if l["kind"] == "ambience":
            a0 = b["start"]
            nxt = next((timed[items[j]["block"]]["start"] for j in amb_paras if j > iid), tsc["end"])
            a1 = max(a0 + 8.0, min(tsc["end"], nxt + AMB_OVERLAP))
            role = "pontual" if l["spot"] else l.get("arole", "base")
            gid += 1
            g = f"a{n}-{gid}"
            if l["spot"]:
                span, count = a1 - a0, 0
                count = max(1, min(MAX_SPOTS, round((a1 - a0) / 18)))
                for q in range(count):                   # espalha os pontuais, com intervalos irregulares (e uma geração por cada um)
                    t = a0 + span * (q + 0.35 + 0.3 * ((q * 7 + iid) % 5) / 5) / count
                    d = max(2.0, min(10.0, nm["duration"]))
                    groups.setdefault(g, []).append({"kind": "ambience", "label": nm["label"] or "Pontual", "prompt": nm["prompt"], "block": blk,
                                                     "start": round(min(t, a1 - d), 2), "dur": round(d, 2), "gain": AMB_GAIN["pontual"],
                                                     "desc": l["text"], "anchor": "", "alane": 2, "role": role, "fin": 0.2, "fout": 0.6})
            else:
                alane = 0 if role == "base" else 1
                for q, (t, d, fi, fo) in enumerate(_ambience_chunks(a0, a1)):
                    groups.setdefault(g, []).append({"kind": "ambience", "label": (nm["label"] or "Ambiente") + (f" ({q + 1})" if q else ""),
                                                     "prompt": nm["prompt"], "block": blk, "start": round(t, 2), "dur": round(d, 2),
                                                     "gain": AMB_GAIN[role], "desc": l["text"], "anchor": "", "alane": alane, "role": role,
                                                     "fin": fi, "fout": fo})
            continue
        if l["kind"] == "music":
            start = b["start"] + blen * 0.1
            if l["anchor"]:
                text, a = sd._norm(items[iid]["text"]), sd._norm(l["anchor"])
                i = text.find(a)
                if i >= 0:
                    start = max(b["start"], b["start"] + blen * i / max(1, len(text)) - 0.3)
            dur = max(10.0, min(120.0, tsc["end"] - start, max(30.0, nm["duration"])))
            cues.append({"kind": "music", "label": nm["label"] or "Música", "prompt": nm["prompt"], "block": blk,
                         "start": round(start, 2), "dur": round(dur, 2), "gain": sd.DEFAULT_GAIN["music"],
                         "desc": l["text"], "anchor": l["anchor"]})
            continue
        # efeitos: ponto único, camada simultânea (mesmo " @ ") ou passo seguinte de um gesto ("depois:")
        dur = max(0.8 if l["seq"] else 1.5, min(12.0, nm["duration"]))
        if l["seq"] and prev and prev["iid"] == iid:
            start, key_g = prev["start"] + prev["dur"] * SEQ_OVERLAP, prev["g"]
            anchor = prev["anchor"]
        else:
            h = seen_head.get(iid, 0)
            seen_head[iid] = h + 1
            start = b["start"] + blen * (h + 1) / (heads.get(iid, 1) + 1) - 0.3
            anchor = l["anchor"]
            if anchor:
                text, a = sd._norm(items[iid]["text"]), sd._norm(anchor)
                i = text.find(a)
                if i >= 0:
                    start = b["start"] + blen * i / max(1, len(text)) - 0.3
            start = max(b["start"], min(b["end"] - 0.4, start))
            key_g = f"s{n}-{iid}-" + (sd._norm(anchor) if anchor else str(h))       # o mesmo " @ " é o mesmo momento (camadas)
        for j, part in enumerate(sd.split_prompt(nm["prompt"])):                    # rede de segurança: "X followed by Y"
            c = {"kind": "sfx", "label": nm["label"] if j == 0 else f"{nm['label']} ({j + 1})", "prompt": part, "block": blk,
                 "start": round(start + j * dur / 2, 2), "dur": round(max(1.5, dur) if j == 0 else max(1.5, dur / 2), 2),
                 "gain": sd.DEFAULT_GAIN["sfx"], "desc": l["text"], "anchor": anchor}
            cues.append(c)
            groups.setdefault(key_g, []).append(c)
        prev = {"iid": iid, "start": start, "dur": dur, "g": key_g, "anchor": anchor}
    have = {id(c) for c in cues}
    for g, members in groups.items():                    # grupos: só se tiverem mais de um som
        if len(members) > 1 or members[0].get("role"):
            for k, c in enumerate(members):
                c.update(group=g, layer=k + 1, of=len(members))
        for c in members:
            if id(c) not in have:
                cues.append(c)
    return cues, skipped
