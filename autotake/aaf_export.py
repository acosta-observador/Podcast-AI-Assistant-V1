"""Exportação AAF para o Pro Tools: uma faixa de narração (um clip por take) e as faixas de sons, com o áudio embebido.

O áudio vai embebido em PCM a 48 kHz (o volume de cada som já vem aplicado), em 16 ou 24 bits e em little-endian (WAV) ou big-endian
(estilo AIFF), porque o Pro Tools é esquisito com o áudio embebido num AAF. Importa-se com File > Import > Session Data...
"""
from __future__ import annotations

import re
import struct
import subprocess
import tempfile
import wave
import zipfile
from pathlib import Path

import aaf2

from . import audio

SR = 48000


def pcm_wav(src: Path, dst: Path | None, start: float = 0.0, dur: float | None = None, gain: float = 1.0, fade: float = 0.012, bits: int = 16, mono: bool = False, fin: float = 0.0, fout: float = 0.0) -> int:
    """Corta e converte para WAV PCM a 48 kHz, 16 ou 24 bits (cabeçalho simples, sem 'extensible'). Devolve o nº de amostras."""
    try:
        ch = 1 if mono else max(1, min(2, int(audio.probe(src).get("channels") or 1)))
    except Exception:
        ch = 1
    af = []
    if gain and abs(gain - 1.0) > 1e-3:
        af.append(f"volume={gain:.3f}")
    if dur:
        fi, fo = max(fade, fin), max(fade * 2, fout)
        af.append(f"afade=t=in:d={fi},afade=t=out:st={max(0.0, dur - fo):.3f}:d={fo}")
    cmd = ["ffmpeg", "-nostdin", "-v", "error"] + (["-ss", f"{start:.3f}"] if start else []) + ["-i", str(src)] + (["-t", f"{dur:.3f}"] if dur else [])
    cmd += (["-af", ",".join(af)] if af else []) + ["-ac", str(ch), "-ar", str(SR), "-f", "s24le" if bits == 24 else "s16le", "-"]
    p = subprocess.run(cmd, capture_output=True, stdin=subprocess.DEVNULL)
    if p.returncode != 0 or not p.stdout:
        why = p.stderr[-300:].decode(errors="ignore").strip()
        if p.returncode in (-9, 137):
            why = "o servidor ficou sem memória (processo morto). " + why
        elif not why:
            why = "não saiu áudio" + (" (corte para lá do fim do ficheiro?)" if start else "")
        raise RuntimeError(f"ffmpeg falhou (código {p.returncode}) ao cortar {Path(src).name} a partir de {start:.1f}s, {dur or 0:.1f}s: {why}")
    if dst is None:
        return p.stdout, ch
    with wave.open(str(dst), "wb") as w:
        w.setnchannels(ch)
        w.setsampwidth(3 if bits == 24 else 2)
        w.setframerate(SR)
        w.writeframes(p.stdout)
    return len(p.stdout) // ((3 if bits == 24 else 2) * ch)


HANDLE = float(__import__('os').getenv('AAF_HANDLE_SECONDS', '5'))  # 0 desliga as handles     # segundos de áudio extra de cada lado dos clips da narração, para o sonoplasta poder expandir a waveform


def _span(c: dict, max_lead: float | None = None):
    """(início no ficheiro de origem, duração a extrair, folga inicial) de um clip, já com as 'handles' (c['handle'], em s)."""
    h, st, dur = float(c.get("handle") or 0.0), float(c.get("start", 0.0)), c.get("dur")
    if not h or not dur:
        return st, dur, 0.0
    ss = max(0.0, st - h)
    if max_lead is not None:
        ss = max(ss, st - max(0.0, max_lead))
    lead = st - ss
    return ss, lead + dur + h, lead


def _swap(data: bytes, width: int) -> bytes:
    b = bytearray(data)
    if width == 2:
        b[0::2], b[1::2] = data[1::2], data[0::2]
    else:
        b[0::3], b[2::3] = data[2::3], data[0::3]
    return bytes(b)


def import_pcm(f, mob, wav: Path, big_endian: bool):
    """Como MasterMob.import_audio_essence, mas com a opção de gravar o áudio em big-endian."""
    a = aaf2.audio.WaveReader(str(wav))
    rate, ch, width, frames = a.getframerate(), a.getnchannels(), a.getsampwidth(), a.getnframes()
    src_mob = f.create.SourceMob(f"{mob.name}.PHYS")
    f.content.mobs.append(src_mob)
    essence, src_slot = src_mob.create_essence(rate, "sound")
    d = f.create.PCMDescriptor()
    src_mob.descriptor = d
    d["Channels"].value = ch
    d["BlockAlign"].value = a.getblockalign()
    d["SampleRate"].value = rate
    d["AverageBPS"].value = rate * ch * width
    d["QuantizationBits"].value = width * 8
    d["AudioSamplingRate"].value = rate
    d.length = frames
    src_slot.segment.length = frames
    stream = essence.open("w")
    while True:
        data = a.readframes(rate)
        if not data:
            break
        stream.write(_swap(data, width) if big_endian else data)
    slot = mob.create_timeline_slot(edit_rate=rate)
    slot.segment = src_mob.create_source_clip(src_slot.slot_id, media_kind="sound")
    slot.segment.length = frames
    return slot


def split_overlaps(clips: list[dict]) -> list[list[dict]]:
    """Uma faixa AAF é uma sequência: sons que se sobrepõem vão para faixas extra."""
    rows: list[tuple[float, list[dict]]] = []
    for c in sorted(clips, key=lambda x: x["pos"]):
        for i, (end, items) in enumerate(rows):
            if c["pos"] >= end - 1e-6:
                items.append(c)
                rows[i] = (c["pos"] + c["dur"], items)
                break
        else:
            rows.append((c["pos"] + c["dur"], [c]))
    return [items for _, items in rows]


def build_aaf(dst: Path, name: str, tracks: list[dict], progress=lambda done, total: None, bits: int = 16, big_endian: bool = False) -> None:
    """tracks: [{"name", "clips": [{"name", "src", "start", "dur", "gain", "pos"}]}]; 'pos' e 'dur' em segundos,
    'start' é o ponto de corte no ficheiro de origem."""
    laid = []
    for t in tracks:
        for k, items in enumerate(split_overlaps(t["clips"])):
            laid.append({"name": t["name"] if k == 0 else f"{t['name']} ({k + 1})", "clips": items})
    total = sum(len(t["clips"]) for t in laid)
    done = 0
    with tempfile.TemporaryDirectory() as tmp, aaf2.open(str(dst), "w") as f:
        comp = f.create.CompositionMob(name)
        comp.usage = "Usage_TopLevel"                    # composição principal: é a que o Pro Tools procura
        f.content.mobs.append(comp)
        for t in laid:
            slot = comp.create_sound_slot(edit_rate=SR)
            slot.name = t["name"]
            slot["PhysicalTrackNumber"].value = len(comp.slots)
            seq, pos = slot.segment, 0
            for c in t["clips"]:
                wav = Path(tmp) / "clip.wav"
                ss, dd, lead = _span(c)
                n_all = pcm_wav(Path(c["src"]), wav, ss, dd, c.get("gain", 1.0), bits=bits, fin=c.get("fin", 0.0), fout=c.get("fout", 0.0))
                lead_n = int(round(lead * SR))
                n = min(int(round(c["dur"] * SR)), n_all - lead_n) if lead and c.get("dur") else n_all
                start = int(round(c["pos"] * SR))
                if start > pos:
                    seq.components.append(f.create.Filler("sound", start - pos))
                    pos = start
                mob = f.create.MasterMob(c["name"])
                f.content.mobs.append(mob)
                src_slot = import_pcm(f, mob, wav, big_endian)
                seq.components.append(mob.create_source_clip(src_slot.slot_id, start=lead_n, length=n))
                pos += n
                wav.unlink(missing_ok=True)
                done += 1
                progress(done, total)
            seq.length = pos                              # o comprimento da sequência tem de ser a soma dos clips (o Pro Tools exige)


def write_bwf(dst: Path, pcm: bytes, ch: int, bits: int, time_ref: int, description: str = "") -> None:
    """WAV Broadcast (BWF) com a marca de tempo (TimeReference, em amostras desde 00:00:00:00). O Pro Tools usa-a para
    pôr o clip no sítio certo quando se importa com 'Spot > Original Time Stamp'."""
    width = bits // 8
    fmt = struct.pack("<HHIIHH", 1, ch, SR, SR * ch * width, ch * width, bits)
    bext = (description.encode("ascii", "ignore")[:256].ljust(256, b"\0") + b"Podcast Plus AI Assistant".ljust(32, b"\0")
            + b"".ljust(32, b"\0") + b"2000-01-01" + b"00:00:00" + struct.pack("<II", time_ref & 0xFFFFFFFF, time_ref >> 32)
            + struct.pack("<H", 1) + b"\0" * 64 + b"\0" * 190)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"bext" + struct.pack("<I", len(bext)) + bext \
        + b"data" + struct.pack("<I", len(pcm)) + pcm + (b"\0" if len(pcm) % 2 else b"")
    dst.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)


def build_bwf_zip(dst: Path, name: str, tracks: list[dict], progress=lambda done, total: None, bits: int = 24) -> None:
    """ZIP com uma pasta por faixa e um BWF por clip, cada um com a sua marca de tempo. Sem AAF, sem surpresas."""
    laid = []
    for t in tracks:
        for k, items in enumerate(split_overlaps(t["clips"])):
            laid.append({"name": t["name"] if k == 0 else f"{t['name']} ({k + 1})", "clips": items})
    total, done = sum(len(t["clips"]) for t in laid), 0
    safe = lambda s: re.sub(r"[^\w\- ]+", "", s, flags=re.U).strip()[:40] or "clip"
    readme = ("Pacote Pro Tools (BWF com marca de tempo)\n\n"
              "1. Abre (ou cria) uma sessão a 48 kHz com o início em 00:00:00:00.\n"
              "2. File > Import > Audio... e escolhe os ficheiros de UMA pasta (uma pasta = uma faixa).\n"
              "3. Em 'Destination' escolhe New Track; em 'Location' escolhe Spot e, no diálogo, carrega em 'Original Time Stamp'.\n"
              "4. Repete para cada pasta. Os clips ficam separados e nos sítios certos.\n\n"
              "Cada ficheiro é um WAV Broadcast de %d bits a 48 kHz com a posição gravada no próprio ficheiro.\n" % bits)
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as z:
        z.writestr("LEIA-ME.txt", readme)
        for ti, t in enumerate(laid, 1):
            folder = f"{ti:02d} {safe(t['name'])}"
            for ci, c in enumerate(t["clips"], 1):
                ss, dd, lead = _span(c, max_lead=c["pos"])
                pcm, ch = pcm_wav(Path(c["src"]), None, ss, dd, c.get("gain", 1.0), bits=bits, fin=c.get("fin", 0.0), fout=c.get("fout", 0.0))
                with tempfile.TemporaryDirectory() as tmp:
                    f = Path(tmp) / "c.wav"
                    write_bwf(f, pcm, ch, bits, int(round((c["pos"] - lead) * SR)), c["name"])
                    z.write(f, f"{folder}/{ci:03d} {safe(c['name'])}.wav")
                done += 1
                progress(done, total)


def build_aaf_linked(dst_zip: Path, name: str, tracks: list[dict], progress=lambda done, total: None, bits: int = 24) -> None:
    """ZIP com o .aaf (faixas, clips e posições) e a pasta 'Audio Files' com um WAV mono por clip. O AAF liga-se aos WAV
    (áudio ligado, não embebido), que é o caminho que o Pro Tools aceita de forma fiável."""
    laid = []
    for t in tracks:
        for k, items in enumerate(split_overlaps(t["clips"])):
            laid.append({"name": t["name"] if k == 0 else f"{t['name']} ({k + 1})", "clips": items})
    total, done = sum(len(t["clips"]) for t in laid), 0
    safe = lambda s: re.sub(r"[^\w\- ]+", "", s, flags=re.U).strip()[:40] or "clip"
    with tempfile.TemporaryDirectory() as tmp:
        media = Path(tmp) / "Audio Files"
        media.mkdir()
        aaf_path = Path(tmp) / f"{safe(name)}.aaf"
        with aaf2.open(str(aaf_path), "w") as f:
            comp = f.create.CompositionMob(name)
            comp.usage = "Usage_TopLevel"                    # composição principal: é a que o Pro Tools procura
            f.content.mobs.append(comp)
            for ti, t in enumerate(laid, 1):
                slot = comp.create_sound_slot(edit_rate=SR)
                slot.name = t["name"]
                slot["PhysicalTrackNumber"].value = ti
                seq, pos = slot.segment, 0
                for ci, c in enumerate(t["clips"], 1):
                    fname = f"{ti:02d}-{ci:03d} {safe(c['name'])}.wav"
                    wav = media / fname
                    ss, dd, lead = _span(c)
                    n_all = pcm_wav(Path(c["src"]), wav, ss, dd, c.get("gain", 1.0), bits=bits, mono=True, fin=c.get("fin", 0.0), fout=c.get("fout", 0.0))
                    lead_n = int(round(lead * SR))
                    n = min(int(round(c["dur"] * SR)), n_all - lead_n) if lead and c.get("dur") else n_all
                    meta = {"format": {"filename": str(wav), "format_name": "wav", "format_long_name": "WAV / WAVE (Waveform Audio)"},
                            "streams": [{"codec_type": "audio", "codec_name": f"pcm_s{bits}le", "sample_rate": str(SR), "channels": 1,
                                         "duration_ts": n_all}]}
                    master, src_mob, _tape = f.content.link_external_wav(meta)
                    master.name = c["name"]
                    for ms in master.slots:               # sequências do master mob: comprimento = duração do ficheiro
                        if ms.segment.length == 0:
                            ms.segment.length = n_all
                    try:                                      # o caminho fica relativo à pasta 'Audio Files'
                        src_mob.descriptor["Locator"][0]["URLString"].value = "file:///Audio%20Files/" + fname.replace(" ", "%20")
                    except Exception:
                        pass
                    start = int(round(c["pos"] * SR))
                    if start > pos:
                        seq.components.append(f.create.Filler("sound", start - pos))
                        pos = start
                    seq.components.append(master.create_source_clip(slot_id=master.slots[0].slot_id, start=lead_n, length=n))
                    pos += n
                    done += 1
                    progress(done, total)
                seq.length = pos                          # o comprimento da sequência tem de ser a soma dos clips (o Pro Tools exige)
        readme = ("Pacote para o Pro Tools (AAF com áudio ligado)\n\n"
                  "1. Descomprime o zip. O .aaf e a pasta 'Audio Files' têm de ficar lado a lado.\n"
                  "2. No Pro Tools: File > Import > Session Data... e escolhe o ficheiro .aaf.\n"
                  "3. Se o Pro Tools disser que há ficheiros em falta, escolhe 'Manually Find & Relink', aponta para a pasta\n"
                  "   'Audio Files' e carrega em Find/Relink para todos. Depois confirma a importação.\n"
                  "4. Sessão a 48 kHz. Cada faixa do AAF é uma faixa mono; os clips ficam separados e nos sítios certos.\n\n"
                  "Todo o áudio é WAV mono de %d bits a 48 kHz.\n"
                  "Os clips da narração trazem 5 segundos de áudio extra de cada lado (handles): arrasta a ponta do clip para a expandir e recuperar o que faltar.\n" % bits)
        with zipfile.ZipFile(dst_zip, "w", zipfile.ZIP_STORED) as z:
            z.writestr("LEIA-ME.txt", readme)
            z.write(aaf_path, aaf_path.name)
            for p in sorted(media.iterdir()):
                z.write(p, f"Audio Files/{p.name}")
