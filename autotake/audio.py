"""Utilitários de áudio com ffmpeg: conversões, envelope de energia, cortes e montagem."""
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

SR_ANALYSIS = 16000
FRAME = 0.01  # 10 ms


def run(cmd: list[str]) -> None:
    if cmd and cmd[0] == "ffmpeg" and "-nostdin" not in cmd:
        cmd = [cmd[0], "-nostdin", *cmd[1:]]
    p = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if p.returncode != 0:
        mem = " (o servidor ficou sem memória)" if p.returncode in (-9, 137) else ""
        raise RuntimeError(f"ffmpeg falhou (código {p.returncode}){mem}: {p.stderr[-600:]}")


def probe(path: Path) -> dict:
    p = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "format=duration:stream=sample_rate,channels,codec_name",
                        "-select_streams", "a:0", "-of", "json", str(path)],
                       capture_output=True, text=True)
    info = json.loads(p.stdout or "{}")
    st = (info.get("streams") or [{}])[0]
    return {"duration": float(info.get("format", {}).get("duration", 0)),
            "sample_rate": int(st.get("sample_rate", 48000)),
            "channels": int(st.get("channels", 1)),
            "codec": st.get("codec_name", "")}


def make_transcription_copy(src: Path, dst: Path) -> None:
    """FLAC mono 16 kHz: sem perdas nem atraso de codec, e muito mais leve para enviar."""
    run(["ffmpeg", "-y", "-i", str(src), "-ac", "1", "-ar", str(SR_ANALYSIS), "-c:a", "flac", str(dst)])


def make_preview(src: Path, dst: Path) -> None:
    run(["ffmpeg", "-y", "-i", str(src), "-ac", "1", "-ar", "44100", "-c:a", "libmp3lame", "-b:a", "96k", str(dst)])


def energy_envelope(src: Path) -> np.ndarray:
    """RMS em dB por janela de 10 ms, calculado em blocos para gastar pouca memória."""
    hop = int(SR_ANALYSIS * FRAME)
    block_frames = 6000                      # 60 s por bloco
    block_bytes = block_frames * hop * 2
    out: list[np.ndarray] = []
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(src), "-ac", "1", "-ar", str(SR_ANALYSIS),
                             "-f", "s16le", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    leftover = b""
    try:
        while True:
            chunk = proc.stdout.read(block_bytes)
            if not chunk:
                break
            chunk = leftover + chunk
            usable = (len(chunk) // (hop * 2)) * hop * 2
            leftover = chunk[usable:]
            if usable == 0:
                continue
            x = np.frombuffer(chunk[:usable], dtype=np.int16).astype(np.float32) / 32768.0
            frames = x.reshape(-1, hop)
            rms = np.sqrt((frames * frames).mean(axis=1) + 1e-12)
            out.append((20 * np.log10(rms)).astype(np.float32))
    finally:
        proc.stdout.close()
        proc.wait()
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def quietest_point(env: np.ndarray, t_from: float, t_to: float, prefer: float) -> float:
    """Ponto de menor energia entre t_from e t_to, com ligeira preferência por 'prefer'."""
    a, b = int(max(0, t_from) / FRAME), int(max(0, t_to) / FRAME)
    if b <= a or a >= len(env):
        return prefer
    seg = env[a:min(b, len(env))]
    dist = np.abs(np.arange(a, a + len(seg)) * FRAME - prefer)
    cost = seg + 4.0 * dist  # 4 dB por segundo de afastamento
    return float((a + int(np.argmin(cost))) * FRAME)


_THR_CACHE: dict = {}


def _speech_threshold(env: np.ndarray) -> float:
    """Limiar (dB) acima do qual há voz: ruído de fundo típico da gravação + 10 dB."""
    k = (id(env), len(env))
    if k not in _THR_CACHE:
        _THR_CACHE.clear()
        _THR_CACHE[k] = float(np.percentile(env, 10)) + 10.0 if len(env) else -60.0
    return _THR_CACHE[k]


MIN_SILENCE = 0.30      # só se corta dentro de um silêncio com pelo menos isto (a pausa mais curta entre palavras é menor)
MAX_EXTEND = 2.5        # quanto se procura para lá do que o Scribe diz (os tempos do Scribe podem cortar a última sílaba)
EDGE_ROOM = 0.35        # folga de silêncio que se deixa colada à voz


def _silence_after(env, t0: float, t_max: float):
    """Primeiro silêncio (>= MIN_SILENCE) a partir de t0 → (início, fim) em segundos; None se não houver até t_max."""
    thr, n = _speech_threshold(env), len(env)
    need = int(round(MIN_SILENCE / FRAME))
    i, hi = max(0, int(t0 / FRAME)), min(n, int(t_max / FRAME))
    run0 = None
    while i < hi:
        if env[i] < thr:
            if run0 is None:
                run0 = i
        else:
            if run0 is not None and i - run0 >= need:
                return run0 * FRAME, i * FRAME
            run0 = None
        i += 1
    if run0 is not None and (hi - run0 >= need or hi >= n):
        return run0 * FRAME, hi * FRAME
    return None


def _silence_before(env, t0: float, t_min: float):
    """Último silêncio (>= MIN_SILENCE) antes de t0 → (início, fim); None se não houver até t_min."""
    thr, n = _speech_threshold(env), len(env)
    need = int(round(MIN_SILENCE / FRAME))
    i, lo = min(n, int(t0 / FRAME)) - 1, max(0, int(t_min / FRAME))
    run1 = None
    while i >= lo:
        if env[i] < thr:
            if run1 is None:
                run1 = i
        else:
            if run1 is not None and run1 - i >= need:
                return (i + 1) * FRAME, (run1 + 1) * FRAME
            run1 = None
        i -= 1
    if run1 is not None and (run1 - lo + 1 >= need or lo == 0):
        return lo * FRAME, (run1 + 1) * FRAME
    return None


def refine_cut(env, words, i0, i1, pre=0.35, post=0.45) -> tuple[float, float]:
    """Corte de um take: nunca no meio de voz. Os tempos do Scribe servem só de ponto de partida:
    a partir daí procura-se, pela energia real do áudio, o silêncio mais próximo (>= 0.3 s) e corta-se lá dentro,
    deixando folga junto à voz, para não comer o início/fim de palavras (ex.: 'Elizabete', 'mil euros')."""
    s, e = words[i0]["s"], words[i1]["e"]
    # fim: o silêncio a seguir à última palavra (começa a procurar um pouco antes do fim dito pelo Scribe, que às vezes é curto)
    sil = _silence_after(env, e - 0.10, e + MAX_EXTEND)
    if sil:
        end = sil[0] + min(EDGE_ROOM, (sil[1] - sil[0]) / 2)
    else:
        end = quietest_point(env, e + 0.02, e + 1.0, e + 0.30)
    end = max(end, e + 0.05)
    # início: o silêncio antes da primeira palavra
    sil = _silence_before(env, s + 0.10, max(0.0, s - MAX_EXTEND))
    if sil:
        start = sil[1] - min(EDGE_ROOM, (sil[1] - sil[0]) / 2)
    else:
        start = quietest_point(env, max(0.0, s - 1.0), s - 0.02, s - 0.20)
    start = min(start, s - 0.05)
    return round(max(0.0, start), 3), round(end, 3)


def render(src: Path, cuts: list[dict], dst: Path, fade: float = 0.012, lead: float = 0.0) -> None:
    """cuts: [{start, end, gap_after}] no tempo do ficheiro original. Saída WAV 24-bit."""
    info = probe(src)
    sr, ch = info["sample_rate"], info["channels"]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        parts = []
        if lead > 0:                      # silêncio inicial, para alinhar com as outras faixas
            sil = tmp / "lead.wav"
            run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                 f"anullsrc=r={sr}:cl={'mono' if ch == 1 else 'stereo'}", "-t", f"{lead:.3f}",
                 "-ac", str(ch), "-c:a", "pcm_s24le", str(sil)])
            parts.append(sil)
        for k, c in enumerate(cuts):
            dur = max(0.05, c["end"] - c["start"])
            out = tmp / f"p{k:04d}.wav"
            af = f"afade=t=in:d={fade},afade=t=out:st={max(0, dur - fade * 2):.3f}:d={fade * 2}"
            run(["ffmpeg", "-y", "-v", "error", "-ss", f"{c['start']:.3f}", "-i", str(src), "-t", f"{dur:.3f}",
                 "-af", af, "-ar", str(sr), "-ac", str(ch), "-c:a", "pcm_s24le", str(out)])
            parts.append(out)
            if c.get("gap_after", 0) > 0:
                sil = tmp / f"s{k:04d}.wav"
                run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                     f"anullsrc=r={sr}:cl={'mono' if ch == 1 else 'stereo'}", "-t", f"{c['gap_after']:.3f}",
                     "-ac", str(ch), "-c:a", "pcm_s24le", str(sil)])
                parts.append(sil)
        lst = tmp / "list.txt"
        lst.write_text("".join(f"file '{p}'\n" for p in parts))
        run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(dst)])


def _decode_stereo(path: Path, sr: int) -> np.ndarray:
    """Um som → float32 estéreo (n, 2) a sr Hz."""
    p = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "2", "-ar", str(sr), "-"],
                       capture_output=True, stdin=subprocess.DEVNULL)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg falhou ao ler {Path(path).name}: {p.stderr.decode(errors='ignore')[-300:]}")
    x = np.frombuffer(p.stdout, dtype=np.float32)
    return x[: len(x) // 2 * 2].reshape(-1, 2)


def mix_track(items: list[dict], total: float, dst: Path) -> None:
    """Uma faixa de sound design como WAV 24-bit: cada som no seu instante (items: {file, start, gain}), com silêncio entre eles.
    O ficheiro tem 'total' segundos, para todas as faixas ficarem alinhadas quando se importam numa DAW.
    Monta por janelas de 20 s e só tem em memória os sons que estão a tocar nessa janela: o tamanho da faixa não pesa na memória
    (o filtro adelay do ffmpeg reservava memória proporcional ao atraso de cada som e rebentava em faixas longas)."""
    import wave
    sr, win = 44100, 44100 * 20
    n_total = int(total * sr) + 1
    todo = sorted(({"file": it["file"], "s0": int(max(0.0, it["start"]) * sr), "gain": float(it["gain"]), "fin": float(it.get("fin") or 0), "fout": float(it.get("fout") or 0)} for it in items), key=lambda c: c["s0"])
    active: list[dict] = []
    nxt = 0
    with wave.open(str(dst), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(3)
        w.setframerate(sr)
        for a in range(0, n_total, win):
            b = min(n_total, a + win)
            while nxt < len(todo) and todo[nxt]["s0"] < b:                       # entram os sons que começam nesta janela
                c = todo[nxt]
                nxt += 1
                c["x"] = _decode_stereo(c["file"], sr) * c["gain"]
                n = len(c["x"])
                k = min(int(c["fin"] * sr), n)                                    # fades de entrada e saída (ambientes)
                if k > 1:
                    c["x"][:k] *= np.linspace(0.0, 1.0, k, dtype=np.float32)[:, None]
                k = min(int(c["fout"] * sr), n)
                if k > 1:
                    c["x"][n - k:] *= np.linspace(1.0, 0.0, k, dtype=np.float32)[:, None]
                active.append(c)
            buf = np.zeros((b - a, 2), dtype=np.float32)
            keep = []
            for c in active:
                e0 = c["s0"] + len(c["x"])
                lo, hi = max(a, c["s0"]), min(b, e0)
                if hi > lo:
                    buf[lo - a:hi - a] += c["x"][lo - c["s0"]:hi - c["s0"]]
                if e0 > b:
                    keep.append(c)                                                # ainda toca na janela seguinte
            active = keep
            pcm = (np.clip(buf, -1.0, 1.0) * 8388607.0).astype("<i4")
            w.writeframes(pcm.view(np.uint8).reshape(-1, 4)[:, :3].tobytes())      # 24-bit little-endian
