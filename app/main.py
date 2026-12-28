"""Podcast Plus AI Assistant: servidor web (API + interface)."""
import base64
import json
import os
import re
import secrets
import shutil
import threading
import time
import traceback
import unicodedata
import tempfile
import zipfile
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from starlette.background import BackgroundTask
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response

import numpy as np

from autotake import review_sync, script_parser, aaf_export, verify as verify_tools, analysis as analysis_tools, audio as audio_tools, maestro as maestro_tools, sounddesign
from autotake.export import to_reaper
from autotake.transcribe import load_or_transcribe
from autotake.pipeline import GAP_BETWEEN_BLOCKS, build_cuts, process, render_episode

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.getenv("DATA_DIR", ROOT / "data")) / "episodes"
DATA.mkdir(parents=True, exist_ok=True)
API_KEY = os.getenv("ELEVENLABS_API_KEY")
ANTHROPIC_KEY = os.getenv("ANTHROPIC_API_KEY")
GEN_WORKERS = int(os.getenv("GEN_WORKERS", "4"))

GUIDE_PATH = DATA.parent / "guia_sound_design.md"

app = FastAPI(title="Podcast Plus AI Assistant")
jobs = ThreadPoolExecutor(max_workers=int(os.getenv("WORKERS", "1")))          # AutoTake (pesado)
structure_jobs = ThreadPoolExecutor(max_workers=2)                              # Estrutura Plus: não espera pelo AutoTake
_lock = threading.Lock()


# ---------- acesso: login com Google, só contas @observador.pt ----------
import hashlib
import hmac
from urllib.parse import urlencode

import httpx
from fastapi.responses import HTMLResponse, RedirectResponse

GOOGLE_ID = os.getenv("GOOGLE_CLIENT_ID", "").strip()
GOOGLE_SECRET = os.getenv("GOOGLE_CLIENT_SECRET", "").strip()
SESSION_SECRET = os.getenv("SESSION_SECRET", "").strip()
ALLOWED_DOMAIN = os.getenv("ALLOWED_DOMAIN", "observador.pt").strip().lower()
SESSION_DAYS = 30
ADMINS = {e.strip().lower() for e in os.getenv("ADMIN_EMAILS", "").split(",") if e.strip()}
AUTH_ON = bool(GOOGLE_ID and GOOGLE_SECRET and SESSION_SECRET)
# No Render (variável RENDER=true) sem credenciais fecha tudo; em local sem credenciais fica aberto para desenvolver
AUTH_LOCKED = not AUTH_ON and bool(os.getenv("RENDER"))
SECURE_COOKIE = bool(os.getenv("RENDER")) or os.getenv("COOKIE_SECURE") == "1"


def _sign(payload: str) -> str:
    sig = hmac.new(SESSION_SECRET.encode(), payload.encode(), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def _unsign(token: str) -> str | None:
    payload, _, sig = (token or "").rpartition(".")
    if not payload:
        return None
    good = hmac.new(SESSION_SECRET.encode(), payload.encode(), hashlib.sha256).hexdigest()
    return payload if hmac.compare_digest(sig, good) else None


def is_admin(email: str | None) -> bool:
    return bool(email) and email.lower() in ADMINS


_USERS = DATA.parent / "users.json"


def _users() -> dict:
    try:
        return json.loads(_USERS.read_text())
    except Exception:
        return {}


def _save_users(u: dict) -> None:
    write_json(_USERS, u)


def session_email(request: Request) -> str | None:
    raw = _unsign(request.cookies.get("pp_session", ""))
    if not raw:
        return None
    try:
        email, exp = raw.rsplit("|", 1)
        if float(exp) < time.time():
            return None
    except ValueError:
        return None
    if not email.endswith("@" + ALLOWED_DOMAIN):
        return None
    if _users().get(email, {}).get("blocked") and not is_admin(email):
        return None
    return email


def _base(request: Request) -> str:
    proto = request.headers.get("x-forwarded-proto", request.url.scheme).split(",")[0].strip()
    host = request.headers.get("x-forwarded-host", request.headers.get("host", "")).split(",")[0].strip()
    return f"{proto}://{host}"


def _login_page(msg: str = "", status: int = 200) -> HTMLResponse:
    note = f'<p class="e">{msg}</p>' if msg else ""
    html = f"""<!doctype html><html lang="pt"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Podcast Plus · Entrar</title><style>
:root{{color-scheme:light dark;--bg:#f6f5f1;--fg:#1c1b19;--mu:#6d6a63;--card:#fff;--ln:#e2dfd7}}
@media(prefers-color-scheme:dark){{:root{{--bg:#151513;--fg:#f1efe9;--mu:#9b978d;--card:#1f1f1c;--ln:#33322e}}}}
*{{box-sizing:border-box}}body{{margin:0;min-height:100vh;display:grid;place-items:center;background:var(--bg);color:var(--fg);font:16px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;padding:16px}}
.c{{background:var(--card);border:1px solid var(--ln);border-radius:16px;padding:36px 32px;max-width:380px;width:100%;text-align:center}}
h1{{font-size:22px;margin:0 0 6px}}p{{color:var(--mu);margin:0 0 24px;font-size:15px}}.e{{color:#c0392b;margin:0 0 18px}}
a.b{{display:inline-flex;align-items:center;gap:10px;padding:11px 20px;border-radius:10px;border:1px solid var(--ln);color:var(--fg);text-decoration:none;font-weight:600;transition:transform .15s cubic-bezier(.23,1,.32,1)}}
a.b:active{{transform:scale(.96)}}@media(hover:hover) and (pointer:fine){{a.b:hover{{background:var(--bg)}}}}
svg{{width:18px;height:18px}}</style></head><body><div class="c"><h1>Podcast Plus</h1><p>Entra com a tua conta @{ALLOWED_DOMAIN}.</p>{note}
<a class="b" href="/auth/login"><svg viewBox="0 0 48 48"><path fill="#EA4335" d="M24 9.5c3.5 0 6.6 1.2 9.1 3.6l6.8-6.8C35.8 2.4 30.3 0 24 0 14.6 0 6.5 5.4 2.6 13.2l7.9 6.1C12.4 13.6 17.7 9.5 24 9.5z"/><path fill="#4285F4" d="M46.5 24.5c0-1.6-.1-3.1-.4-4.5H24v9h12.7c-.6 3-2.3 5.5-4.8 7.2l7.5 5.8c4.4-4.1 7.1-10.1 7.1-17.5z"/><path fill="#FBBC05" d="M10.5 28.7c-.5-1.4-.8-3-.8-4.7s.3-3.2.8-4.7l-7.9-6.1C.9 16.4 0 20.1 0 24s.9 7.6 2.6 10.8l7.9-6.1z"/><path fill="#34A853" d="M24 48c6.5 0 11.9-2.1 15.9-5.8l-7.5-5.8c-2.1 1.4-4.9 2.3-8.4 2.3-6.3 0-11.6-4.1-13.5-9.8l-7.9 6.1C6.5 42.6 14.6 48 24 48z"/></svg>Entrar com Google</a></div></body></html>"""
    return HTMLResponse(html, status_code=status, headers={"Cache-Control": "no-store"})


@app.middleware("http")
async def auth_gate(request: Request, call_next):
    path = request.url.path
    if path == "/health" or path.startswith("/auth/"):
        return await call_next(request)
    if AUTH_LOCKED:
        return _login_page("Login não configurado no servidor (faltam GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET ou SESSION_SECRET).", 503)
    if AUTH_ON and not session_email(request):
        if path.startswith("/api/"):
            return JSONResponse({"detail": "Sessão expirada"}, status_code=401)
        return _login_page()
    return await call_next(request)


@app.get("/auth/login")
def auth_login(request: Request):
    if not AUTH_ON:
        return _login_page("Login com Google não configurado.", 503)
    state = secrets.token_urlsafe(24)
    q = urlencode({"client_id": GOOGLE_ID, "redirect_uri": _base(request) + "/auth/callback", "response_type": "code",
                   "scope": "openid email", "state": state, "hd": ALLOWED_DOMAIN, "prompt": "select_account"})
    r = RedirectResponse("https://accounts.google.com/o/oauth2/v2/auth?" + q, status_code=302)
    r.set_cookie("pp_state", _sign(state), max_age=600, httponly=True, secure=SECURE_COOKIE, samesite="lax", path="/auth")
    return r


@app.get("/auth/callback")
def auth_callback(request: Request, code: str = "", state: str = "", error: str = ""):
    if not AUTH_ON:
        return _login_page("Login com Google não configurado.", 503)
    if error:
        return _login_page("O login foi cancelado.", 400)
    expected = _unsign(request.cookies.get("pp_state", ""))
    if not code or not expected or not hmac.compare_digest(expected, state):
        return _login_page("O pedido de login expirou. Tenta outra vez.", 400)
    try:
        tok = httpx.post("https://oauth2.googleapis.com/token", timeout=15, data={
            "code": code, "client_id": GOOGLE_ID, "client_secret": GOOGLE_SECRET,
            "redirect_uri": _base(request) + "/auth/callback", "grant_type": "authorization_code"})
        tok.raise_for_status()
        idt = tok.json()["id_token"]
        claims = json.loads(base64.urlsafe_b64decode(idt.split(".")[1] + "=" * (-len(idt.split(".")[1]) % 4)))
    except Exception:
        return _login_page("Não foi possível confirmar o login com a Google.", 502)
    email = str(claims.get("email", "")).lower()
    if claims.get("aud") != GOOGLE_ID or claims.get("email_verified") is not True or not email.endswith("@" + ALLOWED_DOMAIN):
        return _login_page(f"Só contas @{ALLOWED_DOMAIN} podem entrar.", 403)
    with _lock:
        users = _users()
        u = users.setdefault(email, {"first": time.time(), "logins": 0, "blocked": False})
        if u.get("blocked") and not is_admin(email):
            return _login_page("Esta conta foi bloqueada. Fala com o administrador.", 403)
        u["last"] = time.time()
        u["logins"] = u.get("logins", 0) + 1
        _save_users(users)
    r = RedirectResponse("/", status_code=302)
    r.set_cookie("pp_session", _sign(f"{email}|{time.time() + SESSION_DAYS * 86400}"), max_age=SESSION_DAYS * 86400,
                 httponly=True, secure=SECURE_COOKIE, samesite="lax", path="/")
    r.delete_cookie("pp_state", path="/auth")
    return r


@app.get("/auth/logout")
def auth_logout():
    r = RedirectResponse("/", status_code=302)
    r.delete_cookie("pp_session", path="/")
    return r


@app.get("/api/me")
def whoami(request: Request):
    e = session_email(request) if AUTH_ON else None
    return {"email": e, "admin": is_admin(e)}


def _need_admin(request: Request) -> str:
    e = session_email(request) if AUTH_ON else None
    if not is_admin(e):
        raise HTTPException(403, "Só o administrador pode fazer isto")
    return e


@app.get("/api/admin/users")
def admin_users(request: Request):
    me = _need_admin(request)
    users = _users()
    for a in ADMINS:                                    # admins que ainda não entraram também aparecem
        users.setdefault(a, {"first": None, "last": None, "logins": 0, "blocked": False})
    rows = [{"email": e, "admin": is_admin(e), "me": e == me, **{k: u.get(k) for k in ("first", "last", "logins", "blocked")}}
            for e, u in users.items()]
    rows.sort(key=lambda r: (not r["admin"], -(r["last"] or 0)))
    return {"users": rows, "domain": ALLOWED_DOMAIN}


@app.get("/api/admin/health")
def admin_health(request: Request):
    """Testa de verdade o Claude (os dois modelos que a app usa) com uma chamada mínima, e diz se a ElevenLabs está configurada."""
    _need_admin(request)
    out = {"anthropic_key": bool(ANTHROPIC_KEY), "elevenlabs_key": bool(API_KEY), "claude": []}
    if ANTHROPIC_KEY:
        for model in dict.fromkeys([sounddesign.ANTHROPIC_MODEL, sounddesign.ANTHROPIC_FAST_MODEL]):
            t0 = time.time()
            try:
                r = httpx.post(sounddesign.ANTHROPIC_URL, timeout=30, headers={"x-api-key": ANTHROPIC_KEY, "anthropic-version": "2023-06-01"},
                               json={"model": model, "max_tokens": 5, "messages": [{"role": "user", "content": "Responde só: ok"}]})
                if r.status_code == 200:
                    out["claude"].append({"model": model, "ok": True, "ms": int((time.time() - t0) * 1000)})
                else:
                    try:
                        msg = r.json().get("error", {}).get("message", r.text[:200])
                    except Exception:
                        msg = r.text[:200]
                    out["claude"].append({"model": model, "ok": False, "status": r.status_code, "error": msg})
            except Exception as e:
                out["claude"].append({"model": model, "ok": False, "error": str(e)[:200]})
    if API_KEY:                                          # ElevenLabs: um efeito de 0,5 s (custa quase nada) e os créditos que restam
        el = {"sfx": None, "credits": None}
        for model in dict.fromkeys([sounddesign.SFX_MODEL, sounddesign.SFX_FALLBACK_MODEL]):
            t0 = time.time()
            try:
                r = httpx.post(sounddesign.SFX_URL, timeout=60, headers={"xi-api-key": API_KEY},
                               json={"text": "short wooden knock", "duration_seconds": 0.5, "model_id": model})
                if r.status_code == 200:
                    el["sfx"] = {"model": model, "ok": True, "ms": int((time.time() - t0) * 1000), "fallback": model != sounddesign.SFX_MODEL}
                    break
                try:
                    msg = r.json().get("detail", {}).get("message", r.text[:160])
                except Exception:
                    msg = r.text[:160]
                el["sfx"] = {"model": model, "ok": False, "status": r.status_code, "error": str(msg)[:200]}
            except Exception as e:
                el["sfx"] = {"model": model, "ok": False, "error": str(e)[:200]}
        try:
            sub = httpx.get("https://api.elevenlabs.io/v1/user/subscription", timeout=15, headers={"xi-api-key": API_KEY}).json()
            el["credits"] = {"used": sub.get("character_count"), "limit": sub.get("character_limit"), "tier": sub.get("tier")}
        except Exception:
            pass
        out["elevenlabs"] = el
    return out


@app.get("/api/admin/verify")
def admin_verify(request: Request):
    """Relatório da dupla verificação interna, por episódio (só administradores)."""
    _need_admin(request)
    out = []
    for p in sorted(DATA.iterdir()):
        v = read_json(p / "verify.json") if p.is_dir() else None
        m = read_json(p / "meta.json") if p.is_dir() else None
        if v and m:
            last = (v.get("rounds") or [{}])[-1]
            out.append({"id": p.name, "title": m.get("title"), "ok": v.get("ok"), "error": v.get("error"),
                        "cuts": last.get("cuts"), "problemas": last.get("problemas"), "corrigidos": v.get("fixed", 0),
                        "detalhe": last.get("detalhe", [])[:10]})
    return out


@app.post("/api/admin/verify/{eid}")
def admin_verify_run(eid: str, request: Request):
    _need_admin(request)
    d = ep_dir(eid)
    if not read_json(d / "result.json"):
        raise HTTPException(400, "O episódio ainda não foi processado")
    verify_jobs.submit(run_verify, d)
    return {"ok": True}


@app.get("/api/admin/trash")
def admin_trash(request: Request):
    _need_admin(request)
    purge_trash()
    out = []
    for t in (TRASH.iterdir() if TRASH.exists() else []):
        if not t.is_dir() or "__" not in t.name:
            continue
        eid, _, ts = t.name.rpartition("__")
        meta = read_json(t / "meta.json", {}) or {}
        ind = read_json(t / "indications.json", {"items": []}) or {"items": []}
        rv = read_json(t / "review.json", {}) or {}
        notes = len(rv.get("notes", [])) if isinstance(rv, dict) else 0
        out.append({"name": t.name, "title": meta.get("title", eid), "deleted": int(ts) if ts.isdigit() else 0,
                    "indications": len(ind.get("items", [])), "notes": notes, "days_left": max(0, TRASH_DAYS - int((time.time() - t.stat().st_mtime) / 86400))})
    out.sort(key=lambda r: -r["deleted"])
    return {"items": out, "days": TRASH_DAYS}


@app.post("/api/admin/trash/restore")
def admin_trash_restore(request: Request, body: dict = Body(...)):
    """Repõe um episódio apagado: guião, indicações, notas e sons escritos voltam; o áudio (gravação, sons gerados) não se guarda."""
    _need_admin(request)
    name = str(body.get("name", ""))
    if not re.fullmatch(r"[a-z0-9-]+__\d+", name):
        raise HTTPException(400, "Nome inválido")
    t = TRASH / name
    eid = name.rpartition("__")[0]
    if not t.is_dir():
        raise HTTPException(404, "Já não está na reciclagem")
    if (DATA / eid).exists():
        raise HTTPException(409, "Já existe um episódio com este nome")
    shutil.move(str(t), str(DATA / eid))
    d = DATA / eid
    meta = read_json(d / "meta.json", {}) or {}
    if meta.get("kind") != "review":
        if meta.get("audio_file") and not (d / meta["audio_file"]).exists():
            meta.pop("audio_file", None)                   # a gravação não se guarda: volta a ser um episódio só com guião
            write_json(d / "meta.json", meta)
            for f in ("result.json", "state.json", "selections.json"):
                (d / f).unlink(missing_ok=True)
            set_state(d, status="só guião", message="")
    return {"ok": True, "id": eid}


@app.delete("/api/admin/trash/{name}")
def admin_trash_delete(request: Request, name: str):
    _need_admin(request)
    if not re.fullmatch(r"[a-z0-9-]+__\d+", name):
        raise HTTPException(400, "Nome inválido")
    shutil.rmtree(TRASH / name, ignore_errors=True)
    return {"ok": True}


@app.post("/api/admin/users/block")
def admin_block(request: Request, body: dict = Body(...)):
    _need_admin(request)
    email = str(body.get("email", "")).strip().lower()
    if is_admin(email):
        raise HTTPException(400, "Não se pode bloquear um administrador")
    if not email.endswith("@" + ALLOWED_DOMAIN):
        raise HTTPException(400, "Email inválido")
    with _lock:
        users = _users()
        u = users.setdefault(email, {"first": None, "last": None, "logins": 0})
        u["blocked"] = bool(body.get("blocked", True))
        _save_users(users)
    return {"ok": True}


# ---------- reciclagem: apagar um episódio guarda 30 dias o que é pequeno (indicações, notas, guião, sons escritos) ----------
TRASH = DATA.parent / "trash"
TRASH_DAYS = 30
TRASH_KEEP = {".json", ".pdf", ".docx", ".txt", ".md", ".doc", ".rtf", ".odt"}     # o áudio (pesado) não se guarda


def purge_trash() -> None:
    if not TRASH.exists():
        return
    for t in TRASH.iterdir():
        try:
            if time.time() - t.stat().st_mtime > TRASH_DAYS * 86400:
                shutil.rmtree(t, ignore_errors=True)
        except OSError:
            pass


def move_to_trash(d: Path) -> None:
    TRASH.mkdir(parents=True, exist_ok=True)
    dst = TRASH / f"{d.name}__{int(time.time())}"
    shutil.move(str(d), str(dst))
    for f in list(dst.rglob("*")):
        if f.is_file() and f.suffix.lower() not in TRASH_KEEP:
            f.unlink(missing_ok=True)
    for sub in sorted((x for x in dst.rglob("*") if x.is_dir()), reverse=True):
        try:
            sub.rmdir()                                     # só pastas vazias
        except OSError:
            pass
    purge_trash()


# ---------- helpers de armazenamento (uma pasta por episódio) ----------
def ep_dir(eid: str) -> Path:
    if not re.fullmatch(r"[a-z0-9-]+", eid):
        raise HTTPException(404)
    d = DATA / eid
    if not d.exists():
        raise HTTPException(404, "Episódio não encontrado")
    return d


def read_json(p: Path, default=None):
    return json.loads(p.read_text()) if p.exists() else default


def write_json(p: Path, obj) -> None:
    tmp = p.with_name(f"{p.name}.{secrets.token_hex(4)}.tmp")       # nome único: duas escritas ao mesmo tempo não se pisam
    tmp.write_text(json.dumps(obj, ensure_ascii=False))
    tmp.replace(p)


def set_state(d: Path, **kw) -> None:
    with _lock:
        st = read_json(d / "state.json", {})
        st.update(kw, updated=time.time())
        write_json(d / "state.json", st)


def slug(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")[:40] or "episodio"


def safe_name(name: str) -> str:
    base = Path(name or "ficheiro").name
    return re.sub(r"[^\w.\-]+", "_", base)


# ---------- jobs em background ----------
def run_autotake(d: Path) -> None:
    try:
        tries = read_json(d / "state.json", {}).get("attempts", 0) + 1
        set_state(d, attempts=tries)
        process(d, API_KEY, lambda stage, msg="": set_state(d, status=stage, message=msg))
        set_state(d, status="pronto", message="", attempts=0)
        if VERIFY_CUTS and API_KEY:
            verify_jobs.submit(run_verify, d)
    except Exception as e:
        traceback.print_exc()
        set_state(d, status="erro", message=str(e))


verify_jobs = ThreadPoolExecutor(max_workers=1)                                  # dupla verificação interna do AutoTake
VERIFY_CUTS = os.getenv("VERIFY_CUTS", "1") != "0"


def run_verify(d: Path) -> None:
    """Interno: monta o áudio, transcreve-o outra vez e confere se há palavras cortadas; corrige alargando o corte."""
    rp = d / "result.json"
    try:
        m0 = rp.stat().st_mtime
        can_fix = not [c for c in read_struct(d)["clips"]]            # com sons já colocados, só reporta (alargar cortes desloca-os)

        def save(result):
            with _lock:
                if rp.stat().st_mtime != m0:
                    raise RuntimeError("o episódio mudou durante a verificação")
                write_json(rp, result)

        rep = verify_tools.run(d, API_KEY, can_fix, save)
        print(f"[verify] {d.name}: {rep['rounds'][-1]['problemas']} corte(s) com palavras em falta; corrigidos {rep['fixed']}", flush=True)
    except Exception as e:
        traceback.print_exc()
        write_json(d / "verify.json", {"ok": None, "error": str(e)[:300]})


def run_render(d: Path) -> None:
    try:
        set_state(d, render="a montar")
        result = read_json(d / "result.json")
        render_episode(d, result, read_json(d / "selections.json", {}), d / "work" / "montagem.wav", scenes_of(d, result))
        set_state(d, render="pronto")
    except Exception as e:
        traceback.print_exc()
        set_state(d, render="erro", render_message=str(e))


def struct_path(d: Path) -> Path:
    return d / "structure.json"


def read_struct(d: Path) -> dict:
    st = read_json(struct_path(d), {"status": None, "message": "", "done": 0, "total": 0, "scene": None, "clips": []})
    old = st.get("lv", 1) < sounddesign.LANES_VERSION       # numeração antiga das faixas (5 de efeitos, 1 de ambiente, 2 de música)
    for c in st["clips"]:
        if c.get("kind") == "music":
            if old:
                c["lane"] = sounddesign.MUSIC_LANE2 if c.get("lane") == 7 else sounddesign.MUSIC_LANE
            elif c.get("lane") not in (sounddesign.MUSIC_LANE, sounddesign.MUSIC_LANE2):
                c["lane"] = sounddesign.MUSIC_LANE
        elif c.get("kind") == "ambience":
            if old or not sounddesign.AMB_LANE <= c.get("lane", -1) < sounddesign.AMB_LANE + sounddesign.N_AMB_LANES:
                c["lane"] = sounddesign.AMB_LANE
        else:
            c["lane"] = min(c.get("lane", 0), sounddesign.N_SFX_LANES - 1)
        c.setdefault("scene", 1)
    st["lv"] = sounddesign.LANES_VERSION
    return st


def update_struct(d: Path, fn) -> None:
    with _lock:
        st = read_struct(d)
        fn(st)
        st["ts"] = time.time()
        write_json(struct_path(d), st)


def struct_busy(d: Path) -> bool:
    """Há sons a ser criados? Um trabalho parado há mais de 15 minutos (servidor reiniciado, falha) já não conta."""
    st = read_struct(d)
    running = st.get("status") in {"a planear", "a gerar"} or st.get("batch")
    return bool(running and time.time() - st.get("ts", 0) < 900)


def scenes_of(d: Path, result: dict) -> list[dict]:
    """Cenas da Estrutura Plus: as da Análise de Guião (as 'CENA n' do guião)."""
    an = load_analysis(d)
    sc = analysis_tools.scenes_for_structure(an, result["blocks"])
    if sc:
        return sc
    meta = read_json(d / "meta.json")
    return sounddesign.scenes_for(d / meta["script_file"], len(result["blocks"]))


def repositioned(clips: list[dict], tl: dict) -> list[dict]:
    """Os sons seguem o bloco a que pertencem: se os takes ou as pausas mudarem, mudam de sítio com ele."""
    by_block = {b["block"]: b for b in tl["blocks"]}
    out = []
    for c in clips:
        b = by_block.get(c.get("block"))
        out.append({**c, "start": round(b["start"] + c["rel"], 2)} if b and c.get("rel") is not None else c)
    return out


def run_structure(d: Path, scene: int) -> None:
    """Estrutura Plus, uma cena de cada vez: as regras locais escolhem os sons a partir do guião
    e a ElevenLabs gera cada um. Só os sons desta cena são substituídos."""
    try:
        update_struct(d, lambda st: st.update(status="a planear", message="", done=0, total=0, scene=scene))
        result, sel = read_json(d / "result.json"), read_json(d / "selections.json", {})
        scenes = scenes_of(d, result)
        tl = sounddesign.timeline(result, sel, scenes)
        sc = next((x for x in tl["scenes"] if x["n"] == scene), None)
        if not sc:
            raise RuntimeError("Cena não encontrada.")
        an = load_analysis(d)
        analysis_tools.link_blocks(an["items"], result["blocks"])
        asc = next((x for x in an["scenes"] if x["n"] == scene), None)
        cues, skipped = analysis_tools.cues_for_scene(an, scene, tl, ANTHROPIC_KEY)
        cues = [c for c in cues if c.get("kind") != "music"]       # a música faz-se no botão Gerar música da faixa Música
        if not cues:
            raise RuntimeError("Esta cena não tem indicações de guião (de sons e ambientes). Escreve indicações (ou pede ao Claude) em Indicações de Guião "
                               "e volta a carregar em Sonorizar.")
        planner, mood, reading = "analysis", asc["title"] if asc else "", []
        sig = analysis_tools.lines_sig(an, asc)
        fate = analysis_tools.lines_fate(an, asc, {b["block"] for b in tl["blocks"]}) if asc else {"nolink": 0, "notake": 0}
        note = (f"{skipped} linhas de som não entraram: " + ", ".join(
            x for x in (f"{fate['nolink']} em parágrafos que o AutoTake não reconhece (o texto do guião mudou desde que foi processado: usa Voltar a alinhar com o guião)" if fate["nolink"] else "",
                        f"{fate['notake']} em parágrafos sem take escolhido na gravação (vê o Mapa da gravação no AutoTake)" if fate["notake"] else "") if x) + ".") if skipped else ""
        by_block = {b["block"]: b for b in tl["blocks"]}
        for c in cues:
            b = by_block.get(c["block"])
            c["rel"] = round(c["start"] - b["start"], 2) if b else None
        sounddesign.assign_lanes(cues)
        (d / "sd").mkdir(exist_ok=True)

        locals_sig = [sig]

        def start(st):
            mine = lambda c: c.get("scene") == scene and c.get("src") != "maestro"     # as músicas do Maestro ficam
            for old in [c for c in st["clips"] if mine(c)]:
                (d / "sd" / f"{old['id']}.mp3").unlink(missing_ok=True)
                (d / "sd" / f"{old['id']}.alt.mp3").unlink(missing_ok=True)
            st["clips"] = [c for c in st["clips"] if not mine(c)]
            nxt = st.get("next", 1 + max([int(c["id"][1:]) for c in st["clips"]] or [0]))
            for c in cues:
                st["clips"].append({**c, "id": f"c{nxt}", "scene": scene, "state": "a gerar", "peaks": [], "message": ""})
                nxt += 1
            st.update(status="a gerar", next=nxt, total=len(cues), done=0, planner=planner, mood=mood, note=note)
            st.setdefault("sigs", {})[str(scene)] = locals_sig[0]
            st.setdefault("readings", {})[str(scene)] = reading
        update_struct(d, start)
        todo = [c["id"] for c in read_struct(d)["clips"] if c.get("scene") == scene and c["state"] == "a gerar"]

        def work(cid):
            gen_clip(d, cid)
            update_struct(d, lambda st: st.update(done=st["done"] + 1))
        with ThreadPoolExecutor(max_workers=GEN_WORKERS) as pool:
            list(pool.map(work, todo))
        update_struct(d, lambda st: st.update(status="pronto"))
    except Exception as e:
        err = str(e)
        traceback.print_exc()
        update_struct(d, lambda st: st.update(status="erro", message=err))


def run_structure_all(d: Path, scenes: list[int]) -> None:
    """Todas as cenas, uma a seguir à outra. 'batch' diz quantas faltam, para a página continuar a atualizar."""
    for i, n in enumerate(scenes):
        update_struct(d, lambda st: st.update(batch=len(scenes) - i))
        run_structure(d, n)
        if read_struct(d).get("status") == "erro":
            break
    update_struct(d, lambda st: st.update(batch=0))


def gen_clip(d: Path, cid: str) -> None:
    """Gera (ou volta a gerar) o áudio de um clip; os erros ficam no próprio clip."""
    clip = next(c for c in read_struct(d)["clips"] if c["id"] == cid)
    (d / "sd").mkdir(exist_ok=True)
    dst = d / "sd" / f"{cid}.mp3"
    try:
        sounddesign.generate(clip, API_KEY, dst)
        peaks = sounddesign.audio_peaks(dst, max(8, min(160, round(clip["dur"] * 3))))
        patch = {"state": "gerado", "peaks": peaks, "message": ""}
    except Exception as e:
        traceback.print_exc()
        patch = {"state": "erro", "message": str(e)}

    def apply(st):
        for c in st["clips"]:
            if c["id"] == cid:
                c.update(patch)
    update_struct(d, apply)


def run_clip(d: Path, cid: str) -> None:
    gen_clip(d, cid)


def free_mb() -> int:
    try:
        return int(shutil.disk_usage(DATA).free / 1048576)
    except OSError:
        return -1


def free_space() -> None:
    """Liberta espaço no disco: as exportações (AAF, WAV) e os ficheiros temporários voltam a fazer-se quando é preciso."""
    for d in DATA.iterdir():
        if d.is_dir():
            shutil.rmtree(d / "export", ignore_errors=True)
            for t in d.glob("*.tmp"):
                t.unlink(missing_ok=True)


@app.on_event("startup")
def resume_unfinished():
    # primeiro liberta espaço: com o disco cheio nem se consegue escrever o estado dos jobs
    try:
        free_space()
    except OSError:
        traceback.print_exc()
    print(f"[arranque] espaço livre em {DATA}: {free_mb()} MB", flush=True)
    for d in DATA.iterdir():
        try:
            _recover(d)
        except Exception:                      # um episódio com problemas não pode impedir o servidor de arrancar
            traceback.print_exc()


def _recover(d: Path) -> None:
    # jobs interrompidos por um reinício do servidor voltam para a fila
    mo = read_json(d / "maestro.json", {})
    if mo.get("status") in {"a planear", "a gerar"}:
        mo["status"], mo["message"] = "erro", "O servidor reiniciou a meio. Carrega outra vez para continuar."
        for sc in mo.get("scenes", {}).values():
            for p in sc.get("pieces", []):
                if p.get("state") == "a gerar":
                    p["state"], p["message"] = "erro", "Interrompido pelo reinício do servidor."
        write_json(d / "maestro.json", mo)
    aa = read_json(d / "analysis.json", {})
    if aa.get("status") in ("a sugerir sons", "a resumir cenas"):
        aa.update(status="erro", message="O servidor reiniciou a meio. Carrega outra vez no botão para tentar de novo.")
        write_json(d / "analysis.json", aa)
    ex = read_json(d / "export.json", {})
    if ex.get("status") == "a preparar":
        ex.update(status="erro", message="O servidor reiniciou a meio do AAF. Tenta outra vez.")
        write_json(d / "export.json", ex)
    ss = read_json(struct_path(d), {})
    if ss.get("status") in {"a planear", "a gerar"}:
        ss.update(status="erro", message="O servidor reiniciou a meio. Carrega em Create para tentar outra vez.", batch=0)
        write_json(struct_path(d), ss)
    st = read_json(d / "state.json", {})
    if st.get("status") in {"na fila", "a preparar", "a transcrever", "a alinhar"}:
        if st.get("attempts", 0) >= 2:
            # o servidor já reiniciou duas vezes a meio deste episódio (provavelmente falta de memória)
            set_state(d, status="erro", message="O servidor ficou sem memória a processar este episódio. "
                                                "Tenta um ficheiro mais curto ou um plano com mais memória.")
            return
        set_state(d, status="na fila")
        jobs.submit(run_autotake, d)


# ---------- API ----------
@app.get("/health")
def health():
    return {"ok": True, "scribe": bool(API_KEY), "anthropic": bool(ANTHROPIC_KEY), "disk_free_mb": free_mb()}


def _size(p: Path) -> int:
    try:
        if p.is_file():
            return p.stat().st_size
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
    except OSError:
        return 0


def _generated_size(d: Path) -> int:
    """Áudio que se volta a gerar: sons (Estrutura), músicas (Maestro), exportações e a montagem do AutoTake."""
    return sum(_size(d / n) for n in ("sd", "maestro", "export")) + _size(d / "work" / "montagem.wav")


@app.get("/api/storage")
def storage():
    """Disco do servidor: total, livre e, por episódio, quanto é áudio gerado, versões para a Redação e gravação original."""
    u = shutil.disk_usage(DATA)
    mb = lambda n: round(n / 1048576, 1)
    projs = {p["id"]: p["name"] for p in _projects()}
    eps = []
    for d in DATA.iterdir():
        if not d.is_dir():
            continue
        meta = read_json(d / "meta.json", {}) or {}
        total, gen, rev = _size(d), _generated_size(d), _size(d / "review")
        rvj = read_json(d / "review.json", {}) or {}
        inj = read_json(d / "indications.json", {"items": []}) or {}
        eps.append({"notas": len(rvj.get("notes", [])) if isinstance(rvj, dict) else 0, "indicacoes": len(inj.get("items", [])) if isinstance(inj, dict) else 0,
                    "id": d.name, "title": meta.get("title", d.name), "kind": meta.get("kind", "autotake"),
                    "project": projs.get(meta.get("project") or DEFAULT_PROJECT["id"], ""),
                    "total_mb": mb(total), "gerado_mb": mb(gen), "versoes_mb": mb(rev), "original_mb": mb(max(0, total - gen - rev))})
    eps.sort(key=lambda e: -e["total_mb"])
    return {"total_mb": int(u.total / 1048576), "usado_mb": int(u.used / 1048576), "livre_mb": int(u.free / 1048576), "episodios": eps}


@app.post("/api/episodes/{eid}/purge-generated")
def purge_generated(eid: str):
    """Apaga o áudio gerado deste episódio (sons, músicas, exportações, montagem). Os takes, o guião, as notas e as versões
    da Redação ficam; os sons e músicas passam a 'por gerar' e podem ser criados outra vez."""
    d = ep_dir(eid)
    if struct_busy(d) or maestro_busy(d) or d.name in _aaf_live:
        raise HTTPException(409, "Há sons, músicas ou um AAF a ser preparados neste episódio. Espera que acabem.")
    freed = _generated_size(d)
    for n in ("sd", "maestro", "export"):
        shutil.rmtree(d / n, ignore_errors=True)
    (d / "work" / "montagem.wav").unlink(missing_ok=True)
    if struct_path(d).exists():
        def clips(st):
            for c in st.get("clips", []):
                if c.get("state") == "gerado":
                    c["state"], c["message"], c["peaks"] = "erro", "Áudio apagado para libertar espaço. Gera outra vez.", []
        update_struct(d, clips)
    if (d / "maestro.json").exists():
        def pieces(mm):
            for sc in mm.get("scenes", {}).values():
                for pc in sc.get("pieces", []):
                    if pc.get("state") == "gerado":
                        pc["state"], pc["message"] = "novo", ""
        update_maestro(d, pieces)
    if (d / "state.json").exists():
        set_state(d, render=None, render_message="")
    if (d / "export.json").exists():
        update_export(d, status=None, file=None, message="")
    return {"ok": True, "freed_mb": round(freed / 1048576, 1)}


@app.get("/api/episodes")
def list_episodes():
    items = []
    for d in sorted(DATA.iterdir(), reverse=True):
        meta = read_json(d / "meta.json")
        if meta and meta.get("kind") != "review":          # os episódios só de revisão não aparecem no AutoTake
            items.append({**meta, "state": read_json(d / "state.json", {})})
    return items


DEFAULT_PROJECT = {"id": "sombras-duarte-lima", "name": "As Sombras de Duarte Lima", "total": 6}
PROJECTS_FILE = DATA.parent / "projects.json"


def _projects() -> list:
    items = read_json(PROJECTS_FILE, None)
    if not isinstance(items, list) or not items:
        items = [{**DEFAULT_PROJECT, "created": 0}]
    return items


@app.get("/api/projects")
def list_projects():
    return _projects()


@app.post("/api/projects")
def create_project(payload: dict = Body(...)):
    name = str(payload.get("name") or "").strip()[:80]
    if not name:
        raise HTTPException(400, "Escreve o nome do projeto.")
    items = _projects()
    base = slug(name) or "projeto"
    pid, n = base, 2
    while any(p["id"] == pid for p in items):
        pid, n = f"{base}-{n}", n + 1
    proj = {"id": pid, "name": name, "total": 6, "created": time.time()}
    write_json(PROJECTS_FILE, items + [proj])
    return proj


@app.post("/api/episodes")
def create_episode(title: str = Form(...), audio: UploadFile = File(...), script: UploadFile = File(...), project: str = Form("")):
    if not API_KEY:
        raise HTTPException(400, "O servidor não tem a chave do Scribe configurada (ELEVENLABS_API_KEY).")
    eid = f"{time.strftime('%Y%m%d-%H%M%S')}-{slug(title)}"
    d = DATA / eid
    d.mkdir(parents=True)
    audio_name, script_name = safe_name(audio.filename), "guiao-" + safe_name(script.filename)
    for up, name in ((audio, audio_name), (script, script_name)):
        with open(d / name, "wb") as out:
            shutil.copyfileobj(up.file, out, length=8 * 1024 * 1024)
    meta = {"id": eid, "title": title.strip(), "created": time.time(),
            "audio_file": audio_name, "script_file": script_name,
            "project": project if any(p["id"] == project for p in _projects()) else DEFAULT_PROJECT["id"]}
    write_json(d / "meta.json", meta)
    set_state(d, status="na fila", message="")
    jobs.submit(run_autotake, d)
    return meta


SCRIPT_EXTS = {".docx", ".txt", ".md", ".pdf"}


def _save_script(d: Path, up: UploadFile) -> str:
    """Guarda o guião no episódio e confirma que se consegue ler (cenas e narração). Devolve o nome do ficheiro."""
    ext = Path(up.filename or "").suffix.lower()
    if ext not in SCRIPT_EXTS:
        raise HTTPException(400, "O guião tem de ser PDF, Word (.docx) ou texto (.txt).")
    name = "guiao-" + safe_name(up.filename)
    with open(d / name, "wb") as out:
        shutil.copyfileobj(up.file, out, length=8 * 1024 * 1024)
    try:
        items = script_parser.classify_items(d / name)
    except Exception:
        traceback.print_exc()
        items = []
    if not any(i["type"] == "narracao" for i in items):
        (d / name).unlink(missing_ok=True)
        raise HTTPException(400, "Não consegui ler texto neste guião. Se for um PDF digitalizado (imagem), exporta-o outra vez com texto.")
    return name


@app.post("/api/episodes/script")
def create_script_episode(ep: int = Form(0), title: str = Form(""), project: str = Form(""), script: UploadFile = File(...)):
    """Episódio só com o guião (a gravação vem depois): já dá para analisar cenas, planear sons e a Redação deixar indicações."""
    proj = project if any(p["id"] == project for p in _projects()) else DEFAULT_PROJECT["id"]
    pname = next((p["name"] for p in _projects() if p["id"] == proj), "")
    title = title.strip()[:120] or (f"{pname} EP {ep}" if ep else pname or "Episódio")
    eid = f"{time.strftime('%Y%m%d-%H%M%S')}-{slug(title)}"
    d = DATA / eid
    d.mkdir(parents=True)
    try:
        name = _save_script(d, script)
    except HTTPException:
        shutil.rmtree(d, ignore_errors=True)
        raise
    meta = {"id": eid, "title": title, "created": time.time(), "script_file": name, "project": proj, "ep": ep or None}
    write_json(d / "meta.json", meta)
    set_state(d, status="só guião", message="")
    return meta


def _match_items(old_items: list[dict], new_items: list[dict]) -> dict[int, int]:
    """Cada parágrafo do guião antigo → o parágrafo equivalente no novo (mesmo texto, ou o mais parecido). Os que sumiram ficam de fora."""
    from rapidfuzz import fuzz, process
    new_by = {it["id"]: it for it in new_items}
    pool = [it for it in new_items if it["type"] in analysis_tools.VISIBLE]
    texts = [it["text"] for it in pool]
    out: dict[int, int] = {}
    used: set[int] = set()
    for o in old_items:
        n = new_by.get(o["id"])
        if n and n["text"] == o["text"]:
            out[o["id"]] = n["id"]
            used.add(n["id"])
    for o in old_items:
        if o["id"] in out or o["type"] not in analysis_tools.VISIBLE:
            continue
        r = process.extractOne(o["text"], texts, scorer=fuzz.ratio, score_cutoff=62)
        if r:
            out[o["id"]] = pool[r[2]]["id"]
    return out


def _scene_of(scenes: list[dict], iid: int, fallback: int = 1) -> int:
    for sc in scenes:
        if sc["from"] <= iid <= sc["to"]:
            return sc["n"]
    return fallback


def _carry_over(d: Path, old_items: list[dict], old_an: dict | None) -> dict:
    """Depois de trocar o guião: indicações da Redação e sons escritos seguem para os parágrafos novos. Nada se apaga."""
    meta = read_json(d / "meta.json")
    new_items = analysis_tools.read_items(d / meta["script_file"])
    new_scenes = analysis_tools.local_scenes(new_items)
    mp = _match_items(old_items, new_items)
    old_scenes = analysis_tools.local_scenes(old_items)
    old_texts = {it["text"] for it in old_items}
    stats = {"indicacoes": 0, "movidas": 0, "sem_paragrafo": 0,
             "alterados": sum(1 for it in new_items if it["type"] == "narracao" and it["text"] not in old_texts)}
    ip = indic_path(d)
    if ip.exists():
        write_json(d / f"indications.backup-{int(time.time())}.json", read_json(ip))      # cópia de segurança
    def fix(ind):
        for i in ind["items"]:
            stats["indicacoes"] += 1
            iid = i.get("item")
            sc_old = i.get("scene") or 1
            if iid is None:
                i["scene"] = min(sc_old, max(1, len(new_scenes)))
                continue
            new_id = mp.get(iid)
            if new_id:
                i["item"], i["scene"] = new_id, _scene_of(new_scenes, new_id, min(sc_old, max(1, len(new_scenes))))
                i.pop("orphan", None)
                stats["movidas"] += 1
            else:                                          # o parágrafo desapareceu: a indicação fica na cena, marcada
                i["item"], i["orphan"] = None, True
                i["scene"] = min(_scene_of(old_scenes, iid, sc_old), max(1, len(new_scenes)))
                stats["sem_paragrafo"] += 1
    if ip.exists():
        update_indic(d, fix)
    if old_an:                                             # sons escritos, notas e resumos de cada cena
        lines = {}
        for k, txt in (old_an.get("lines") or {}).items():
            nid = mp.get(int(k))
            if nid:
                lines[str(nid)] = (lines.get(str(nid), "") + "\n" + txt).strip() if str(nid) in lines else txt
        briefs = {sc["n"]: sc.get("brief") for sc in old_an.get("scenes", []) if sc.get("brief")}
        def put(an):
            an["lines"] = {**(an.get("lines") or {}), **lines}
            an["notes"] = old_an.get("notes") or {}
            for sc in an["scenes"]:
                if briefs.get(sc["n"]):
                    sc["brief"] = briefs[sc["n"]]
        update_analysis(d, put)
    return stats


# ---------- versões do guião: cada guião carregado fica guardado, nunca se perde ----------
def script_versions(d: Path) -> dict:
    """Lista das versões (a primeira é criada na hora a partir do guião atual, para episódios antigos)."""
    with _lock:
        vp = d / "scripts.json"
        v = read_json(vp)
        if v is None:
            meta = read_json(d / "meta.json") or {}
            v = {"items": [], "next": 1}
            cur = meta.get("script_file")
            if cur and (d / cur).exists():
                _add_version(d, v, cur, "", None, meta.get("created"))
            write_json(vp, v)
        return v


def _add_version(d: Path, v: dict, filename: str, by: str, stats: dict | None, when: float | None = None) -> None:
    n = v["next"]
    v["next"] = n + 1
    (d / "scripts").mkdir(exist_ok=True)
    stored = f"s{n}-{filename}"
    shutil.copy2(d / filename, d / "scripts" / stored)
    try:
        paras = sum(1 for it in script_parser.classify_items(d / filename) if it["type"] == "narracao")
    except Exception:
        paras = None
    v["items"].append({"id": f"s{n}", "file": stored, "name": filename[6:] if filename.startswith("guiao-") else filename,
                       "uploaded": when or time.time(), "by": by or "", "paragraphs": paras, "stats": stats})


def _replace_script(d: Path, script: UploadFile, by: str = "") -> dict:
    """Troca o guião. As indicações da Redação e os sons escritos seguem para os parágrafos equivalentes; o guião antigo fica nas versões."""
    meta = read_json(d / "meta.json")
    script_versions(d)                                    # garante que o guião atual já está guardado como versão
    old = meta.get("script_file")
    old_items, old_an, keep = [], None, None
    if old and (d / old).exists():
        keep = d / (".anterior-" + old)
        shutil.copy2(d / old, keep)                        # se o novo ficheiro tiver o mesmo nome ou não se ler, o antigo não se perde
        try:
            old_items = analysis_tools.read_items(keep)
        except Exception:
            traceback.print_exc()
        old_an = read_json(analysis_path(d))
    try:
        meta["script_file"] = _save_script(d, script)
    except HTTPException:
        if keep:
            shutil.copy2(keep, d / old)
            keep.unlink(missing_ok=True)
        raise
    if old and old != meta["script_file"]:
        (d / old).unlink(missing_ok=True)
    write_json(d / "meta.json", meta)
    analysis_path(d).unlink(missing_ok=True)             # as cenas mudam com o guião: refazem-se e recebem de volta o que estava escrito
    stats = None
    try:
        stats = _carry_over(d, old_items, old_an) if old_items else None
    except Exception:
        traceback.print_exc()
    with _lock:
        v = read_json(d / "scripts.json", {"items": [], "next": 1})
        _add_version(d, v, meta["script_file"], by, stats)
        write_json(d / "scripts.json", v)
    if keep:
        keep.unlink(missing_ok=True)
    meta["carried"] = stats
    return meta


@app.post("/api/episodes/{eid}/script")
def replace_script(request: Request, eid: str, script: UploadFile = File(...)):
    return _replace_script(ep_dir(eid), script, session_email(request) or "")


@app.get("/api/episodes/{eid}/scripts")
def list_scripts(eid: str):
    d = ep_dir(eid)
    v = script_versions(d)
    cur = (read_json(d / "meta.json") or {}).get("script_file")
    out = [{**x, "current": False} for x in reversed(v["items"])]
    if out:
        out[0]["current"] = True                         # a mais recente é a que está em uso
    return {"items": out, "file": cur}


@app.get("/api/episodes/{eid}/scripts/{sid}/file")
def script_file(eid: str, sid: str):
    d = ep_dir(eid)
    if not re.fullmatch(r"s\d+", sid):
        raise HTTPException(404)
    ver = next((x for x in script_versions(d)["items"] if x["id"] == sid), None)
    if not ver or not (d / "scripts" / ver["file"]).exists():
        raise HTTPException(404, "Versão não encontrada")
    return FileResponse(d / "scripts" / ver["file"], media_type="application/octet-stream", filename=ver["name"])


@app.post("/api/episodes/{eid}/scripts/{sid}/restore")
def restore_script(request: Request, eid: str, sid: str):
    """Volta a uma versão anterior do guião. É uma troca como outra qualquer: as indicações seguem, e a versão atual fica guardada."""
    d = ep_dir(eid)
    if not re.fullmatch(r"s\d+", sid):
        raise HTTPException(404)
    ver = next((x for x in script_versions(d)["items"] if x["id"] == sid), None)
    f = d / "scripts" / ver["file"] if ver else None
    if not ver or not f.exists():
        raise HTTPException(404, "Versão não encontrada")
    with open(f, "rb") as fh:
        return _replace_script(d, UploadFile(file=fh, filename=ver["name"]), session_email(request) or "")


@app.post("/api/episodes/{eid}/audio")
def attach_audio(eid: str, audio: UploadFile = File(...)):
    """Junta a gravação a um episódio que só tinha o guião e arranca o AutoTake."""
    d = ep_dir(eid)
    meta = read_json(d / "meta.json")
    if meta.get("audio_file"):
        raise HTTPException(409, "Este episódio já tem gravação.")
    if not API_KEY:
        raise HTTPException(400, "O servidor não tem a chave do Scribe configurada (ELEVENLABS_API_KEY).")
    name = safe_name(audio.filename)
    with open(d / name, "wb") as out:
        shutil.copyfileobj(audio.file, out, length=8 * 1024 * 1024)
    meta["audio_file"] = name
    write_json(d / "meta.json", meta)
    set_state(d, status="na fila", message="", attempts=0)
    jobs.submit(run_autotake, d)
    return meta


def _montage_total(d: Path):
    try:
        result = read_json(d / "result.json")
        return sounddesign.timeline(result, read_json(d / "selections.json", {}), scenes_of(d, result))["total"] if result else None
    except Exception:
        return None


@app.get("/api/episodes/{eid}")
def get_episode(eid: str):
    d = ep_dir(eid)
    result = read_json(d / "result.json")
    try:
        scenes = [{"n": sc["n"], "subtitle": sc.get("subtitle", ""), "blocks": sc["blocks"]} for sc in scenes_of(d, result)] if result else []
    except Exception:
        traceback.print_exc()
        scenes = []
    return {
        "scenes": scenes,
        "meta": read_json(d / "meta.json"),
        "state": read_json(d / "state.json", {}),
        "result": result,
        "selections": read_json(d / "selections.json", {}),
        "reviewed": read_json(d / "reviewed.json", []),
        "montage": _montage_total(d),
    }


@app.get("/api/episodes/{eid}/map")
def episode_map(eid: str, bins: int = 1600):
    """Onda da gravação inteira (do envelope de energia) e o limiar acima do qual há voz, para o mapa do AutoTake."""
    d = ep_dir(eid)
    env_p = d / "work" / "envelope.npy"
    if not env_p.exists():
        raise HTTPException(404, "A gravação ainda não foi analisada")
    env = np.load(env_p)
    peaks = sounddesign._bins(env, max(300, min(4000, bins)))
    thr = int(min(60, max(28, float(np.percentile(peaks, 30)) + 14)))
    return {"duration": round(len(env) / 100, 2), "peaks": peaks, "thr": thr}


@app.post("/api/episodes/{eid}/blocks/{bid}")
async def update_block(eid: str, bid: str, request: Request):
    """Corpo: {"choice": {"mode": "take", "take": 2} | {"mode": "composite"} | null, "reviewed": bool}"""
    d = ep_dir(eid)
    body = await request.json()
    with _lock:
        if "choice" in body:
            sel = read_json(d / "selections.json", {})
            if body["choice"] is None:
                sel.pop(bid, None)
            else:
                sel[bid] = body["choice"]
            write_json(d / "selections.json", sel)
        if "reviewed" in body:
            rev = set(read_json(d / "reviewed.json", []))
            (rev.add if body["reviewed"] else rev.discard)(bid)
            write_json(d / "reviewed.json", sorted(rev))
    # qualquer alteração invalida a montagem já feita
    set_state(d, render=None)
    return {"ok": True}


def run_reprocess(d: Path) -> None:
    """Volta a alinhar e mantém as escolhas dos blocos cujo texto não mudou."""
    old = read_json(d / "result.json")
    old_texts = {b["id"]: b["text"] for b in old["blocks"]} if old else {}
    run_autotake(d)
    new = read_json(d / "result.json")
    if not old or not new:
        return
    key = lambda t: re.sub(r"\s+", " ", t).strip()
    by_text: dict[str, str] = {}
    for b in new["blocks"]:
        by_text.setdefault(key(b["text"]), b["id"])
    mapping = {oid: by_text.get(key(t)) for oid, t in old_texts.items()}
    with _lock:
        sel = read_json(d / "selections.json", {})
        write_json(d / "selections.json", {mapping[k]: v for k, v in sel.items() if mapping.get(k)})
        rev = read_json(d / "reviewed.json", [])
        write_json(d / "reviewed.json", sorted({mapping[k] for k in rev if mapping.get(k)}))
    if [key(b["text"]) for b in old["blocks"]] != [key(b["text"]) for b in new["blocks"]]:
        # os blocos mudaram: as posições da Estrutura Plus deixam de bater certo
        shutil.rmtree(d / "sd", ignore_errors=True)
        update_struct(d, lambda st: st.update(clips=[], status=None, done=0, total=0, batch=0,
                                              note="Os blocos do episódio mudaram ao voltar a alinhar o guião. Refaz o Create das cenas."))


@app.post("/api/episodes/{eid}/reprocess")
def reprocess(eid: str):
    """Volta a alinhar (usa a transcrição em cache, não gasta Scribe)."""
    d = ep_dir(eid)
    set_state(d, status="na fila", message="", attempts=0)
    jobs.submit(run_reprocess, d)
    return {"ok": True}


@app.get("/api/episodes/{eid}/audio")
def preview_audio(eid: str):
    p = ep_dir(eid) / "work" / "preview.mp3"
    if not p.exists():
        raise HTTPException(404, "Pré-visualização ainda não disponível")
    return FileResponse(p, media_type="audio/mpeg")


@app.post("/api/episodes/{eid}/render")
def start_render(eid: str):
    d = ep_dir(eid)
    if not (d / "result.json").exists():
        raise HTTPException(400, "O episódio ainda não foi processado")
    set_state(d, render="na fila")
    jobs.submit(run_render, d)
    return {"ok": True}


@app.get("/api/episodes/{eid}/export/wav")
def export_wav(eid: str):
    d = ep_dir(eid)
    p = d / "work" / "montagem.wav"
    if not p.exists():
        raise HTTPException(404, "Ainda não há montagem")
    return FileResponse(p, media_type="audio/wav", filename=f"{slug(read_json(d / 'meta.json')['title'])}-autotake.wav")


@app.get("/api/episodes/{eid}/blocks/{bid}/export")
def export_block(eid: str, bid: str):
    """WAV só com o take escolhido (ou a montagem composta) de um bloco."""
    d = ep_dir(eid)
    meta, result = read_json(d / "meta.json"), read_json(d / "result.json")
    if not result:
        raise HTTPException(400, "O episódio ainda não foi processado")
    block = next((b for b in result["blocks"] if b["id"] == bid), None)
    if not block:
        raise HTTPException(404, "Bloco não encontrado")
    cuts = [dict(c) for c in build_cuts(result, read_json(d / "selections.json", {})) if c["block"] == block["index"]]
    if not cuts:
        raise HTTPException(400, "Este bloco não tem take escolhido")
    cuts[-1]["gap_after"] = 0
    which = "composta" if len({c["take"] for c in cuts}) > 1 or len(cuts) > 1 else f"take-{cuts[0]['take']}"
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp) / "bloco.wav"
        audio_tools.render(d / meta["audio_file"], cuts, dst)
        data = dst.read_bytes()
    name = f"{slug(meta['title'])}-bloco-{block['index']}-{which}.wav"
    return Response(data, media_type="audio/wav", headers={"Content-Disposition": f'attachment; filename="{name}"'})


@app.get("/api/episodes/{eid}/export/reaper")
def export_reaper(eid: str):
    d = ep_dir(eid)
    meta, result = read_json(d / "meta.json"), read_json(d / "result.json")
    if not result:
        raise HTTPException(400, "O episódio ainda não foi processado")
    rpp = to_reaper(result, read_json(d / "selections.json", {}), meta["audio_file"], meta["title"], scenes=scenes_of(d, result))
    name = f"{slug(meta['title'])}-autotake.rpp"
    return PlainTextResponse(rpp, headers={"Content-Disposition": f'attachment; filename="{name}"'})


# ---------- Análise de Guião ----------
def analysis_path(d: Path) -> Path:
    return d / "analysis.json"


SEQ_RE = re.compile(r"^(depois|then)\s*:", re.I)


def _line_of(i: dict) -> str:
    """Uma indicação → uma linha de som (a que a Estrutura Plus entende): 'música: …', 'ambiente: …' ou 'efeito @ frase do guião'."""
    t = re.sub(r"\s+", " ", i.get("text", "")).strip()
    if i.get("seq") and not SEQ_RE.match(t):
        t = "depois: " + t
    if i.get("spot") and not re.match(r"^(pontual|spot)\s*:", t, re.I):
        t = "pontual: " + t
    if i.get("cat") == "musica":
        return "música: " + t
    if i.get("cat") == "ambiente":
        return "ambiente: " + t
    q = re.sub(r"\s+", " ", i.get("quote", "")).strip()
    return t + (f" @ {q}" if q else "")


def _derive_lines(d: Path, an: dict) -> dict:
    """As indicações de guião (da Redação, da Sonoplastia e do Claude) → linhas de som por parágrafo de narração."""
    items = {it["id"]: it for it in an.get("items", [])}
    out: dict[str, list[str]] = {}
    allv = read_indic(d)["items"]
    human_scenes = {i.get("scene") for i in allv if i.get("status") != "sugestao"}
    # prioridade às indicações humanas: as sugestões do Claude por aceitar só entram numa cena que não tenha mais nada
    use = [i for i in allv if i.get("status") != "sugestao" or i.get("scene") not in human_scenes]
    for i in sorted(use, key=lambda x: x.get("created", 0)):
        sc = next((s for s in an.get("scenes", []) if s["n"] == i.get("scene")), None)
        if not sc:
            continue
        nar = [k for k in range(sc["from"], sc["to"] + 1) if items.get(k, {}).get("type") == "narracao"]
        if not nar:
            continue
        it = i.get("item")
        if it not in nar:
            before = [k for k in nar if isinstance(it, int) and k <= it]
            it = before[-1] if before else nar[0]
        out.setdefault(str(it), []).append(_line_of(i))
    return {k: "\n".join(v) for k, v in out.items()}


def _migrate_lines(d: Path, an: dict) -> None:
    """Os sons escritos na antiga Análise de Guião passam a ser indicações (uma vez só)."""
    if not (an.get("lines") or {}):
        return
    with _lock:
        cur = read_json(analysis_path(d)) or {}
        lines = cur.get("lines") or {}
        if not lines:
            return
        ind = read_indic(d)
        items = {it["id"]: it for it in cur.get("items", [])}
        for iid, txt in lines.items():
            sc = next((s for s in cur.get("scenes", []) if s["from"] <= int(iid) <= s["to"]), None)
            if not sc:
                continue
            for l in analysis_tools.parse_lines(txt):
                n = ind.get("next", 1)
                ind["next"] = n + 1
                it = {"id": f"i{n}", "scene": sc["n"], "item": int(iid), "cat": {"music": "musica", "ambience": "ambiente"}.get(l["kind"], "efeitos"),
                      "text": l["text"], "author": "Sonoplastia", "created": time.time() + n / 1000, "status": "aberta", "reply": ""}
                if l["anchor"]:
                    it.update(quote=l["anchor"], occ=0, part=0)
                ind["items"].append(it)
        write_json(indic_path(d), ind)
        cur["lines"] = {}
        write_json(analysis_path(d), cur)


def load_analysis(d: Path) -> dict:
    """Cenas e parágrafos do guião com as linhas de som vindas das indicações de guião."""
    an = _load_analysis_raw(d)
    _migrate_lines(d, an)
    an = dict(_load_analysis_raw(d))
    an["lines"] = _derive_lines(d, an)
    return an


def _load_analysis_raw(d: Path) -> dict:
    """Cenas e parágrafos do guião, sempre prontos (sem Claude). Migra análises antigas."""
    with _lock:
        an = read_json(analysis_path(d))
        if not an or an.get("v") != 2:
            meta = read_json(d / "meta.json")
            items = analysis_tools.read_items(d / meta["script_file"])
            lines: dict[str, str] = {}
            for sc in (an or {}).get("scenes", []):
                for c in sc.get("cues", []):                  # sons da versão anterior → linhas
                    if c.get("kind") in ("sfx", "music"):
                        txt = (c.get("label") or c.get("description") or "").strip()
                        line = ("música: " if c["kind"] == "music" else "") + txt + (f" @ {c['anchor']}" if c.get("anchor") else "")
                        lines[str(c["item"])] = (lines.get(str(c["item"]), "") + "\n" + line).strip()
            an = {"v": 2, "status": None, "message": "", "done": 0, "total": 0, "items": items,
                  "scenes": analysis_tools.local_scenes(items), "lines": lines, "notes": (an or {}).get("notes", {})}
            write_json(analysis_path(d), an)
        return an


def update_analysis(d: Path, fn) -> None:
    _load_analysis_raw(d)
    with _lock:
        an = read_json(analysis_path(d))
        fn(an)
        write_json(analysis_path(d), an)


analysis_jobs = ThreadPoolExecutor(max_workers=1)


def _summarize(d: Path, force: bool) -> None:
    """Ficha de cada cena feita pelo Claude (uma chamada para o episódio todo). Não apaga fichas editadas pelo utilizador, salvo force."""
    an = read_json(analysis_path(d))
    got = analysis_tools.summarize_scenes(an, ANTHROPIC_KEY)

    def apply(a):
        for sc in a["scenes"]:
            new = got.get(sc["n"])
            if not new:
                continue
            old = sc.get("brief") or {}
            if old.get("edited") and not force:
                continue
            sc["brief"] = new
    update_analysis(d, apply)


def run_summaries(d: Path, force: bool) -> None:
    try:
        update_analysis(d, lambda an: an.update(status="a resumir cenas", message="", done=0, total=1, errors={}))
        _summarize(d, force)
        update_analysis(d, lambda an: an.update(status="pronto", done=1))
    except Exception as e:
        err = str(e)
        traceback.print_exc()
        update_analysis(d, lambda an: an.update(status="erro", message=err))


def run_suggest(d: Path, todo: list[int], notes: dict, density: str = "normal") -> None:
    """O Claude sugere as linhas de som de cada cena (3 de cada vez). Antes, resume as cenas se ainda não houver resumos."""
    try:
        guide = sounddesign.load_guide(GUIDE_PATH)
        if any(not sc.get("brief") for sc in read_json(analysis_path(d))["scenes"]):
            update_analysis(d, lambda an: an.update(status="a resumir cenas", message="", done=0, total=len(todo), errors={}))
            try:
                _summarize(d, False)
            except Exception:
                traceback.print_exc()                       # sem resumos continua a funcionar, só com menos contexto
        update_analysis(d, lambda an: an.update(status="a sugerir sons", message="", done=0, total=len(todo), errors={}))

        def work(n):
            an = load_analysis(d)
            try:
                got = analysis_tools.suggest_scene(an, n, ANTHROPIC_KEY, guide, notes.get(str(n), ""), density)
                err = ""
            except Exception as e:
                traceback.print_exc()
                got, err = None, str(e)
            if got is not None:                              # as sugestões do Claude entram como indicações (autor "Claude")
                norm = lambda t: re.sub(r"\s+", " ", t).strip().lower()

                def add(ind):
                    seen = {(i.get("item"), norm(i.get("text", ""))) for i in ind["items"] if i.get("scene") == n}
                    for iid, text in got.items():
                        for l in analysis_tools.parse_lines(text):
                            if (iid, norm(l["text"])) in seen:
                                continue
                            k = ind.get("next", 1)
                            ind["next"] = k + 1
                            it = {"id": f"i{k}", "scene": n, "item": iid, "text": l["text"], "author": "Claude", "created": time.time() + k / 1000,
                                  "cat": {"music": "musica", "ambience": "ambiente"}.get(l["kind"], "efeitos"), "status": "sugestao", "src": "claude", "reply": "",
                                  **({"seq": True} if l.get("seq") else {}), **({"spot": True} if l.get("spot") else {})}
                            if l["anchor"]:
                                it.update(quote=l["anchor"], occ=0, part=0)
                            ind["items"].append(it)
                update_indic(d, add)

            def apply(a):
                if got is None:
                    a.setdefault("errors", {})[str(n)] = err
                a["done"] += 1
            update_analysis(d, apply)
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(work, todo))
        update_analysis(d, lambda an: an.update(status="pronto"))
    except Exception as e:
        err = str(e)
        traceback.print_exc()
        update_analysis(d, lambda an: an.update(status="erro", message=err))


@app.get("/api/episodes/{eid}/analysis")
def get_analysis(eid: str):
    d = ep_dir(eid)
    return {"meta": read_json(d / "meta.json"), "analysis": load_analysis(d), "claude": bool(ANTHROPIC_KEY)}


@app.put("/api/episodes/{eid}/analysis/lines")
def put_lines(eid: str, body: dict = Body(...)):
    """Os sons de um parágrafo: texto livre, uma linha por som."""
    d = ep_dir(eid)
    text = str(body.get("text", ""))[:3000]
    iid = str(int(body.get("item")))

    def apply(an):
        if text.strip():
            an["lines"][iid] = text
        else:
            an["lines"].pop(iid, None)
    update_analysis(d, apply)
    return {"ok": True}


@app.post("/api/episodes/{eid}/analysis/clear")
def clear_analysis_scene(eid: str, body: dict = Body(...)):
    """Apaga os sons escritos de uma cena."""
    d = ep_dir(eid)
    n = int(body.get("scene") or 0)

    def apply(an):
        sc = next((s for s in an["scenes"] if s["n"] == n), None)
        if sc:
            for iid in range(sc["from"], sc["to"] + 1):
                an["lines"].pop(str(iid), None)
    update_analysis(d, apply)
    return {"ok": True}


@app.post("/api/episodes/{eid}/analysis/summaries")
def summaries_endpoint(eid: str, body: dict = Body(default={})):
    """O Claude resume cada cena (lugar, clima, fontes de som, camadas). Corpo: {"force": bool} para refazer também as editadas."""
    d = ep_dir(eid)
    if not ANTHROPIC_KEY:
        raise HTTPException(400, "O servidor não tem a chave da Anthropic configurada (ANTHROPIC_API_KEY).")
    an = load_analysis(d)
    if an.get("status") in ("a sugerir sons", "a resumir cenas"):
        raise HTTPException(409, "O Claude já está a trabalhar neste episódio")
    update_analysis(d, lambda a: a.update(status="a resumir cenas", message="", done=0, total=1))
    analysis_jobs.submit(run_summaries, d, bool(body.get("force")))
    return {"ok": True}


@app.put("/api/episodes/{eid}/analysis/brief")
def put_brief(eid: str, body: dict = Body(...)):
    """O utilizador corrige o resumo de uma cena: {"scene": n, "summary": "..."}. Fica marcado como editado."""
    d = ep_dir(eid)
    n = int(body.get("scene") or 0)
    text = str(body.get("summary", "")).strip()[:700]

    def apply(an):
        sc = next((x for x in an["scenes"] if x["n"] == n), None)
        if not sc:
            return
        b = dict(sc.get("brief") or {})
        b["summary"], b["edited"] = text, True
        sc["brief"] = b
    update_analysis(d, apply)
    return {"ok": True}


@app.post("/api/episodes/{eid}/analysis/run")
def suggest_endpoint(eid: str, body: dict = Body(default={})):
    """Corpo: {"scene": n | "all", "replace": bool, "notes": "...", "density": "seco" | "normal" | "rico"}. Sugere sons."""
    d = ep_dir(eid)
    if not ANTHROPIC_KEY:
        raise HTTPException(400, "O servidor não tem a chave da Anthropic configurada (ANTHROPIC_API_KEY).")
    an = load_analysis(d)
    if an.get("status") in ("a sugerir sons", "a resumir cenas"):
        raise HTTPException(409, "O Claude já está a trabalhar neste episódio")
    if body.get("scene") == "all":
        todo = [s["n"] for s in an["scenes"] if body.get("replace") or analysis_tools.count_lines(an, s) == 0]
    else:
        todo = [int(body.get("scene") or 0)]
        if not any(s["n"] == todo[0] for s in an["scenes"]):
            raise HTTPException(400, "Cena não encontrada")
    if not todo:
        raise HTTPException(400, "Todas as cenas já têm indicações")
    notes = dict(an.get("notes") or {})
    if body.get("scene") != "all" and "notes" in body:
        notes[str(todo[0])] = str(body["notes"])[:2000]
        update_analysis(d, lambda a: a.setdefault("notes", {}).__setitem__(str(todo[0]), notes[str(todo[0])]))
    update_analysis(d, lambda a: a.update(status="a sugerir sons", message="", done=0, total=len(todo)))
    density = body.get("density") if body.get("density") in ("seco", "normal", "rico") else "normal"
    analysis_jobs.submit(run_suggest, d, todo, notes, density)
    return {"ok": True, "scenes": todo}


# ---------- Maestro: músicas e stems por cena ----------
def maestro_path(d: Path) -> Path:
    return d / "maestro.json"


def read_maestro(d: Path) -> dict:
    return read_json(maestro_path(d), {"status": None, "message": "", "done": 0, "total": 0, "errors": {}, "next": 1, "scenes": {}})


def update_maestro(d: Path, fn) -> None:
    with _lock:
        mm = read_maestro(d)
        fn(mm)
        mm["ts"] = time.time()
        write_json(maestro_path(d), mm)


def maestro_busy(d: Path) -> bool:
    mm = read_maestro(d)
    return bool((mm.get("status") in {"a planear", "a gerar"} or mm.get("auto")) and time.time() - mm.get("ts", 0) < 900)


def _find_piece(mm: dict, pid: str):
    for n, sc in mm["scenes"].items():
        for p in sc["pieces"]:
            if p["id"] == pid:
                return n, p
    return None, None


def run_maestro_plan(d: Path, todo: list[int], notes: dict) -> None:
    """O Claude planeia as músicas de cada cena (3 de cada vez). Substitui as peças da cena."""
    try:
        update_maestro(d, lambda mm: mm.update(status="a planear", message="", done=0, total=len(todo), errors={}))
        an = load_analysis(d)

        def work(n):
            try:
                plan, err = maestro_tools.plan_scene(an, n, ANTHROPIC_KEY, notes.get(str(n), "")), ""
            except Exception as e:
                traceback.print_exc()
                plan, err = None, str(e)

            def apply(mm):
                if plan is not None:
                    for old in mm["scenes"].get(str(n), {}).get("pieces", []):
                        (d / "maestro" / f"{old['id']}.mp3").unlink(missing_ok=True)
                    nxt, pieces = mm.get("next", 1), []
                    for p in plan["pieces"]:
                        pieces.append({**p, "id": f"p{nxt}", "state": "novo", "message": "", "length": None})
                        nxt += 1
                    mm["next"] = nxt
                    mm["scenes"][str(n)] = {"direction": plan["direction"], "pieces": pieces}
                else:
                    mm["errors"][str(n)] = err
                mm["done"] += 1
            update_maestro(d, apply)
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(work, todo))
        update_maestro(d, lambda mm: mm.update(status="pronto"))
    except Exception as e:
        err = str(e)
        traceback.print_exc()
        update_maestro(d, lambda mm: mm.update(status="erro", message=err))


def run_maestro_generate(d: Path, ids: list[str]) -> None:
    """A ElevenLabs gera as músicas (3 de cada vez)."""
    try:
        (d / "maestro").mkdir(exist_ok=True)
        update_maestro(d, lambda mm: mm.update(status="a gerar", message="", done=0, total=len(ids)))

        def work(pid):
            piece = _find_piece(read_maestro(d), pid)[1]
            dst = d / "maestro" / f"{pid}.mp3"
            try:
                maestro_tools.generate_piece(piece, API_KEY, dst)
                try:
                    length = round(audio_tools.probe(dst)["duration"], 1)
                except Exception:
                    length = piece.get("duration")
                patch = {"state": "gerado", "message": "", "length": length}
            except Exception as e:
                traceback.print_exc()
                patch = {"state": "erro", "message": str(e)}

            def apply(mm):
                p = _find_piece(mm, pid)[1]
                if p:
                    p.update(patch)
                mm["done"] += 1
            update_maestro(d, apply)
        scenes = {n for n, _ in (_find_piece(read_maestro(d), i) for i in ids) if n}
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(work, ids))
        _try_sync(d, scenes)                       # as músicas geradas entram sozinhas na timeline da Estrutura Plus
        update_maestro(d, lambda mm: mm.update(status="pronto"))
    except Exception as e:
        err = str(e)
        traceback.print_exc()
        update_maestro(d, lambda mm: mm.update(status="erro", message=err))


def run_music_auto(d: Path, todo: list[int], replace: bool) -> None:
    """Faixa Música do Esqueleto num só passo: o Claude planeia as músicas de cada cena, a ElevenLabs gera-as e entram na faixa.
    Os erros de cada passo ficam guardados e aparecem no Esqueleto (nada falha em silêncio)."""
    try:
        update_maestro(d, lambda mm: mm.update(auto=True, status="a planear", message="", errors={}, done=0, total=len(todo)))
        mm = read_maestro(d)
        need = [n for n in todo if replace or not mm["scenes"].get(str(n), {}).get("pieces")]
        if need:
            run_maestro_plan(d, need, {})
            update_maestro(d, lambda m: m.update(auto=True))
        mm = read_maestro(d)
        problems = {n: f"Planear: {e}" for n, e in mm.get("errors", {}).items()}
        ids = [p["id"] for n in todo for p in mm["scenes"].get(str(n), {}).get("pieces", []) if p["state"] in ("novo", "erro")]
        if ids:
            update_maestro(d, lambda m: [p.update(state="a gerar", message="") for i in ids for p in [_find_piece(m, i)[1]] if p])
            run_maestro_generate(d, ids)
            update_maestro(d, lambda m: m.update(auto=True))
        mm = read_maestro(d)
        for n in todo:
            pcs = mm["scenes"].get(str(n), {}).get("pieces", [])
            bad = [p for p in pcs if p["state"] == "erro"]
            if bad:
                problems[str(n)] = "Gerar: " + (bad[0].get("message") or "erro")[:200] + (f" (+{len(bad) - 1})" if len(bad) > 1 else "")
            try:
                sync_maestro_scene(d, n)
            except Exception as e:
                problems[str(n)] = (problems[str(n)] + " · " if str(n) in problems else "") + f"Pôr na faixa: {e}"
        msg = " · ".join(f"Cena {n}: {m}" for n, m in sorted(problems.items(), key=lambda x: int(x[0])))
        update_maestro(d, lambda m: m.update(auto=False, status="pronto", message=msg[:1500], errors=problems))
    except Exception as e:
        err = str(e)
        traceback.print_exc()
        update_maestro(d, lambda mm: mm.update(auto=False, status="erro", message=err))


@app.post("/api/episodes/{eid}/structure/music")
def structure_music(eid: str, body: dict = Body(default={})):
    """{"scene": n | "all", "replace": bool}: o Claude planeia as músicas, a ElevenLabs gera-as e entram na faixa Música."""
    d = ep_dir(eid)
    if not ANTHROPIC_KEY or not API_KEY:
        raise HTTPException(400, "Faltam as chaves da Anthropic e da ElevenLabs no servidor.")
    if not read_json(d / "result.json"):
        raise HTTPException(400, "O episódio ainda não foi processado")
    if maestro_busy(d):
        raise HTTPException(409, "A música já está a ser gerada")
    an = load_analysis(d)
    if body.get("scene") == "all":
        todo = [s["n"] for s in an["scenes"]]
    else:
        todo = [int(body.get("scene") or 0)]
        if not any(s["n"] == todo[0] for s in an["scenes"]):
            raise HTTPException(400, "Cena não encontrada")
    replace = bool(body.get("replace"))
    update_maestro(d, lambda mm: mm.update(auto=True, status="a planear", message="", errors={}, done=0, total=len(todo)))
    structure_jobs.submit(run_music_auto, d, todo, replace)
    return {"ok": True, "scenes": todo}


@app.get("/api/episodes/{eid}/maestro")
def get_maestro(eid: str):
    d = ep_dir(eid)
    an = load_analysis(d)
    return {"meta": read_json(d / "meta.json"), "analysis": {"scenes": an["scenes"], "items": an["items"], "notes": an.get("notes", {})},
            "maestro": read_maestro(d), "claude": bool(ANTHROPIC_KEY), "eleven": bool(API_KEY)}


@app.post("/api/episodes/{eid}/maestro/plan")
def maestro_plan(eid: str, body: dict = Body(default={})):
    """{"scene": n | "all", "notes": "..."}: o Claude propõe as músicas. Substitui as peças das cenas pedidas."""
    d = ep_dir(eid)
    if not ANTHROPIC_KEY:
        raise HTTPException(400, "O servidor não tem a chave da Anthropic configurada (ANTHROPIC_API_KEY).")
    if maestro_busy(d):
        raise HTTPException(409, "O Maestro já está a trabalhar")
    an = load_analysis(d)
    if body.get("scene") == "all":
        mm = read_maestro(d)
        todo = [s["n"] for s in an["scenes"] if body.get("replace") or not mm["scenes"].get(str(s["n"]), {}).get("pieces")]
    else:
        todo = [int(body.get("scene") or 0)]
        if not any(s["n"] == todo[0] for s in an["scenes"]):
            raise HTTPException(400, "Cena não encontrada")
    if not todo:
        raise HTTPException(400, "Todas as cenas já têm músicas planeadas")
    notes = {str(todo[0]): str(body.get("notes", ""))[:2000]} if body.get("scene") != "all" else {}
    update_maestro(d, lambda mm: mm.update(status="a planear", message="", done=0, total=len(todo)))
    structure_jobs.submit(run_maestro_plan, d, todo, notes)
    return {"ok": True, "scenes": todo}


@app.post("/api/episodes/{eid}/maestro/generate")
def maestro_generate(eid: str, body: dict = Body(default={})):
    """{"scene": n | "all"} gera as peças ainda não geradas (ou com erro); {"ids": [...]} gera/regenera essas."""
    d = ep_dir(eid)
    if not API_KEY:
        raise HTTPException(400, "O servidor não tem a chave da ElevenLabs configurada (ELEVENLABS_API_KEY).")
    if maestro_busy(d):
        raise HTTPException(409, "O Maestro já está a trabalhar")
    mm = read_maestro(d)
    if body.get("ids"):
        ids = [i for i in body["ids"] if _find_piece(mm, i)[1]]
    else:
        scenes = mm["scenes"].keys() if body.get("scene") == "all" else [str(int(body.get("scene") or 0))]
        ids = [p["id"] for n in scenes for p in mm["scenes"].get(n, {}).get("pieces", []) if p["state"] in ("novo", "erro")]
    if not ids:
        raise HTTPException(400, "Não há músicas por gerar")

    def mark(m2):
        for i in ids:
            p = _find_piece(m2, i)[1]
            if p:
                p["state"], p["message"] = "a gerar", ""
        m2.update(status="a gerar", message="", done=0, total=len(ids))
    update_maestro(d, mark)
    structure_jobs.submit(run_maestro_generate, d, ids)
    return {"ok": True, "ids": ids}


@app.post("/api/episodes/{eid}/maestro/pieces")
def maestro_add_piece(eid: str, body: dict = Body(...)):
    """Peça acrescentada à mão: {"scene": n, "text": "...", "role": "bed|stem|stinger|transition", "duration": s}."""
    d = ep_dir(eid)
    an = load_analysis(d)
    n = int(body.get("scene") or 0)
    sc = next((s for s in an["scenes"] if s["n"] == n), None)
    text = str(body.get("text", "")).strip()[:500]
    if not sc or not text:
        raise HTTPException(400, "Escreve a música que queres")
    role = body.get("role") if body.get("role") in maestro_tools.ROLES else "bed"
    lo, hi = maestro_tools.DUR_LIMITS[role]
    try:
        dur = max(lo, min(hi, float(body.get("duration") or (lo + hi) / 2)))
    except (TypeError, ValueError):
        dur = (lo + hi) / 2
    nm = analysis_tools.normalize_lines([{"text": text, "kind": "music", "anchor": ""}], ANTHROPIC_KEY)[0]
    first = next((it["id"] for it in an["items"] if sc["from"] <= it["id"] <= sc["to"] and it["type"] == "narracao"), None)
    made = {}

    def apply(mm):
        nxt = mm.get("next", 1)
        piece = {"id": f"p{nxt}", "role": role, "label": nm["label"] or "Música", "description": text, "prompt": nm["prompt"], "item": first,
                 "duration": round(dur, 1), "gain": 0.4, "state": "novo", "message": "", "length": None}
        mm["next"] = nxt + 1
        mm["scenes"].setdefault(str(n), {"direction": "", "pieces": []})["pieces"].append(piece)
        made.update(piece)
    update_maestro(d, apply)
    return made


@app.patch("/api/episodes/{eid}/maestro/pieces/{pid}")
def maestro_patch_piece(eid: str, pid: str, body: dict = Body(...)):
    d = ep_dir(eid)
    out = {}

    def apply(mm):
        p = _find_piece(mm, pid)[1]
        if not p:
            return
        if "prompt" in body:
            p["prompt"] = str(body["prompt"])[:500]
            if p["state"] == "gerado":
                p["state"] = "novo"           # o prompt mudou: a música gerada já não corresponde
        if "label" in body:
            p["label"] = str(body["label"])[:40]
        if "duration" in body:
            lo, hi = maestro_tools.DUR_LIMITS[p["role"]]
            p["duration"] = round(max(lo, min(hi, float(body["duration"]))), 1)
        if "gain" in body:
            p["gain"] = max(0.05, min(1.0, float(body["gain"])))
        out.update(p)
    scene_n = _find_piece(read_maestro(d), pid)[0]
    update_maestro(d, apply)
    if not out:
        raise HTTPException(404)
    if "prompt" in body and scene_n:
        _try_sync(d, [scene_n])                  # a música com o prompt antigo sai da timeline
    return out


@app.delete("/api/episodes/{eid}/maestro/pieces/{pid}")
def maestro_delete_piece(eid: str, pid: str):
    d = ep_dir(eid)
    if not re.fullmatch(r"p\d+", pid):
        raise HTTPException(404)

    def apply(mm):
        for sc in mm["scenes"].values():
            sc["pieces"] = [p for p in sc["pieces"] if p["id"] != pid]
    scene_n = _find_piece(read_maestro(d), pid)[0]
    update_maestro(d, apply)
    for suffix in (".mp3", "-stems.zip"):
        (d / "maestro" / f"{pid}{suffix}").unlink(missing_ok=True)
    if scene_n:
        _try_sync(d, [scene_n])
    return {"ok": True}


@app.get("/api/episodes/{eid}/maestro/pieces/{pid}/audio")
def maestro_audio(eid: str, pid: str):
    if not re.fullmatch(r"p\d+", pid):
        raise HTTPException(404)
    p = ep_dir(eid) / "maestro" / f"{pid}.mp3"
    if not p.exists():
        raise HTTPException(404, "Ainda não foi gerada")
    return FileResponse(p, media_type="audio/mpeg", filename=f"{pid}.mp3")


@app.post("/api/episodes/{eid}/maestro/pieces/{pid}/stems")
def maestro_stems(eid: str, pid: str, body: dict = Body(default={})):
    """Separa a música gerada em stems (ElevenLabs). Pode demorar; guarda o ZIP."""
    d = ep_dir(eid)
    if not API_KEY:
        raise HTTPException(400, "O servidor não tem a chave da ElevenLabs configurada (ELEVENLABS_API_KEY).")
    if not re.fullmatch(r"p\d+", pid) or not (d / "maestro" / f"{pid}.mp3").exists():
        raise HTTPException(400, "Gera a música primeiro")
    variation = "two_stems_v1" if body.get("variation") == "two" else "six_stems_v1"
    try:
        maestro_tools.separate_stems(d / "maestro" / f"{pid}.mp3", API_KEY, d / "maestro" / f"{pid}-stems.zip", variation)
    except Exception as e:
        raise HTTPException(502, str(e))
    update_maestro(d, lambda mm: (_find_piece(mm, pid)[1] or {}).update(stems=variation))
    return {"ok": True}


@app.get("/api/episodes/{eid}/maestro/pieces/{pid}/stems.zip")
def maestro_stems_zip(eid: str, pid: str):
    if not re.fullmatch(r"p\d+", pid):
        raise HTTPException(404)
    p = ep_dir(eid) / "maestro" / f"{pid}-stems.zip"
    if not p.exists():
        raise HTTPException(404, "Ainda não há stems")
    return FileResponse(p, media_type="application/zip", filename=f"{pid}-stems.zip")


def sync_maestro_scene(d: Path, n: int) -> int:
    """Põe na faixa de Música da Estrutura Plus as músicas geradas de uma cena (substitui as do Maestro dessa cena).
    Cada peça entra no parágrafo escolhido: camas na faixa Música, stems/stingers/transições na Música 2."""
    result = read_json(d / "result.json")
    if not result:
        raise RuntimeError("O episódio ainda não foi processado (AutoTake)")
    mm = read_maestro(d)
    pieces = [p for p in mm["scenes"].get(str(n), {}).get("pieces", []) if p["state"] == "gerado" and (d / "maestro" / f"{p['id']}.mp3").exists()]
    an = load_analysis(d)
    analysis_tools.link_blocks(an["items"], result["blocks"])
    tl = sounddesign.timeline(result, read_json(d / "selections.json", {}), scenes_of(d, result))
    tsc = next((x for x in tl["scenes"] if x["n"] == n), None)
    if pieces and not tsc:
        raise RuntimeError("Esta cena não tem takes escolhidos no AutoTake")
    timed = {b["block"]: b for b in tl["blocks"]}
    block_of = {it["id"]: it.get("block") for it in an["items"]}
    (d / "sd").mkdir(exist_ok=True)
    made = []

    def apply(st):
        for old in [c for c in st["clips"] if c.get("src") == "maestro" and c.get("scene") == n]:
            (d / "sd" / f"{old['id']}.mp3").unlink(missing_ok=True)
            (d / "sd" / f"{old['id']}.alt.mp3").unlink(missing_ok=True)
        st["clips"] = [c for c in st["clips"] if not (c.get("src") == "maestro" and c.get("scene") == n)]
        nxt = st.get("next", 1 + max([int(c["id"][1:]) for c in st["clips"]] or [0]))
        for p in pieces:
            b = timed.get(block_of.get(p.get("item"))) or timed[tsc["blocks"][0]]
            length = float(p.get("length") or p.get("duration") or 30)
            clip = {"id": f"c{nxt}", "kind": "music", "label": p["label"], "prompt": p["prompt"], "block": b["block"], "scene": n,
                    "lane": sounddesign.MUSIC_LANE if p["role"] == "bed" else sounddesign.MUSIC_LANE2, "start": b["start"],
                    "dur": round(length, 2), "gain": p.get("gain", 0.4), "rel": 0.0, "desc": p.get("description", ""), "anchor": "",
                    "state": "gerado", "peaks": [], "message": "", "src": "maestro", "pid": p["id"]}
            shutil.copyfile(d / "maestro" / f"{p['id']}.mp3", d / "sd" / f"{clip['id']}.mp3")
            try:
                clip["peaks"] = sounddesign.audio_peaks(d / "sd" / f"{clip['id']}.mp3", max(8, min(160, round(length * 3))))
            except Exception:
                clip["peaks"] = [30] * 20
            st["clips"].append(clip)
            made.append(clip["id"])
            nxt += 1
        st["next"] = nxt
    update_struct(d, apply)
    return len(made)


def _try_sync(d: Path, scenes) -> None:
    for n in scenes:
        try:
            sync_maestro_scene(d, int(n))
        except Exception:
            traceback.print_exc()


@app.post("/api/episodes/{eid}/maestro/send")
def maestro_send(eid: str, body: dict = Body(...)):
    """Montar no Plus: põe na Estrutura Plus as músicas geradas de uma cena ({"scene": n}) ou de todas ({"scene": "all"})."""
    d = ep_dir(eid)
    mm = read_maestro(d)
    if body.get("scene") == "all":
        todo = [int(n) for n, sc in mm["scenes"].items() if any(p["state"] == "gerado" for p in sc.get("pieces", []))]
        if not todo:
            raise HTTPException(400, "Ainda não há músicas geradas")
    else:
        todo = [int(body.get("scene") or 0)]
    sent, skipped = 0, {}
    for n in sorted(todo):
        try:
            k = sync_maestro_scene(d, n)
            sent += k
            if not k and len(todo) == 1:
                raise HTTPException(400, "Esta cena não tem músicas geradas")
        except RuntimeError as e:
            if len(todo) == 1:
                raise HTTPException(400, str(e))
            skipped[str(n)] = str(e)
    return {"ok": True, "sent": sent, "scenes": len(todo) - len(skipped), "skipped": skipped}


# ---------- guia de sound design (editável) ----------
@app.get("/api/sound-guide")
def get_guide():
    return {"text": sounddesign.load_guide(GUIDE_PATH), "custom": GUIDE_PATH.exists()}


@app.put("/api/sound-guide")
async def put_guide(request: Request):
    body = await request.json()
    text = str(body.get("text", "")).strip()
    if not text:
        raise HTTPException(400, "O guia não pode ficar vazio")
    GUIDE_PATH.write_text(text[:30000], encoding="utf-8")
    return {"ok": True}


@app.delete("/api/sound-guide")
def reset_guide():
    GUIDE_PATH.unlink(missing_ok=True)
    return {"ok": True}


# ---------- Estrutura Plus ----------
@app.get("/api/episodes/{eid}/structure")
def get_structure(eid: str):
    d = ep_dir(eid)
    result = read_json(d / "result.json")
    if not result:
        raise HTTPException(400, "O episódio ainda não foi processado")
    tl = sounddesign.timeline(result, read_json(d / "selections.json", {}), scenes_of(d, result))
    env_p = d / "work" / "envelope.npy"
    peaks = sounddesign.narration_peaks(np.load(env_p), tl["blocks"], tl["segments"]) if env_p.exists() else {}
    for b in tl["blocks"]:
        b["peaks"] = peaks.get(b["block"], [])
    an = load_analysis(d)
    planned = {str(x["n"]): analysis_tools.count_lines(an, x) for x in an.get("scenes", [])}
    sigs = {str(x["n"]): analysis_tools.lines_sig(an, x) for x in an.get("scenes", [])}
    structure = read_struct(d)
    structure["clips"] = repositioned(structure["clips"], tl)
    analysis_tools.link_blocks(an["items"], result["blocks"])
    have = {b["block"] for b in tl["blocks"]}
    fate = {str(x["n"]): analysis_tools.lines_fate(an, x, have) for x in an.get("scenes", [])}
    lost = {"planned": sum(planned.values()), "ok": sum(f["ok"] for f in fate.values()), "nolink": sum(f["nolink"] for f in fate.values()),
            "notake": sum(f["notake"] for f in fate.values())}
    mm = read_maestro(d)
    music = {"busy": maestro_busy(d), "status": mm.get("status"), "message": mm.get("message", ""), "done": mm.get("done", 0), "total": mm.get("total", 0)}
    return {"meta": read_json(d / "meta.json"), "structure": structure, "timeline": tl, "planned": planned, "sigs": sigs, "has_analysis": True, "music": music, "fate": fate, "lost": lost,
            "ready": bool(API_KEY), "claude": bool(ANTHROPIC_KEY), "missing": [] if API_KEY else ["ELEVENLABS_API_KEY"]}


@app.post("/api/episodes/{eid}/structure/create")
async def create_structure(eid: str, request: Request):
    """Corpo: {"scene": 1}. Cria o sound design só dessa cena."""
    d = ep_dir(eid)
    result = read_json(d / "result.json")
    if not result:
        raise HTTPException(400, "O episódio ainda não foi processado")
    if not API_KEY:
        raise HTTPException(400, "O servidor não tem a chave da ElevenLabs configurada (ELEVENLABS_API_KEY).")
    body = await request.json() if (await request.body()) else {}
    notes = str(body.get("notes") or "")[:2000]
    all_scenes = scenes_of(d, result)
    if body.get("scene") == "all":
        have = {c.get("scene") for c in read_struct(d)["clips"]}
        todo = [sc["n"] for sc in all_scenes if not (body.get("missing_only") and sc["n"] in have)]
        if not todo:
            raise HTTPException(400, "Todas as cenas já têm sons")
        if struct_busy(d):
            raise HTTPException(409, "Já há sound design a ser criado")
        update_struct(d, lambda st: st.update(status="a planear", message="", done=0, total=0, scene=todo[0], batch=len(todo)))
        structure_jobs.submit(run_structure_all, d, todo)
        return {"ok": True, "scenes": todo}
    scene = int(body.get("scene") or 0)
    if not any(sc["n"] == scene for sc in all_scenes):
        raise HTTPException(400, "Escolhe uma cena")
    if struct_busy(d):
        raise HTTPException(409, "Já há sound design a ser criado")
    update_struct(d, lambda st: (st.update(status="a planear", message="", done=0, total=0, scene=scene),
                                 st.setdefault("notes", {}).__setitem__(str(scene), notes)))
    structure_jobs.submit(run_structure, d, scene)
    return {"ok": True}


@app.post("/api/episodes/{eid}/structure/clips")
def add_clip(eid: str, body: dict = Body(...)):
    """Som criado à mão: {"prompt": "...", "kind": "sfx|ambience|music", "start": s, "dur": s, "lane": n}."""
    d = ep_dir(eid)
    result = read_json(d / "result.json")
    if not result:
        raise HTTPException(400, "O episódio ainda não foi processado")
    if not API_KEY:
        raise HTTPException(400, "O servidor não tem a chave da ElevenLabs configurada (ELEVENLABS_API_KEY).")
    text = str(body.get("prompt", "")).strip()[:300]
    if not text:
        raise HTTPException(400, "Escreve o que queres ouvir")
    kind = body.get("kind") if body.get("kind") in ("sfx", "ambience", "music") else "sfx"
    try:
        start = max(0.0, float(body.get("start", 0)))
        dur = float(body.get("dur", 3))
    except (TypeError, ValueError):
        raise HTTPException(400, "Tempo inválido")
    dur = max(0.5, min(dur, {"sfx": 22.0, "ambience": 60.0, "music": 120.0}[kind]))
    tl = sounddesign.timeline(result, read_json(d / "selections.json", {}), scenes_of(d, result))
    blk = next((b["block"] for b in tl["blocks"] if b["start"] <= start <= b["end"] + GAP_BETWEEN_BLOCKS),
               max([b["block"] for b in tl["blocks"] if b["start"] <= start] or [1]))
    scene = next((x["n"] for x in tl["scenes"] if x["start"] - 1 <= start <= x["end"] + 3), 1)
    want = int(body.get("lane", 0))
    lane = (min(max(want, sounddesign.AMB_LANE), sounddesign.AMB_LANE + sounddesign.N_AMB_LANES - 1) if kind == "ambience"
            else sounddesign.MUSIC_LANE if kind == "music" else min(max(want, 0), sounddesign.N_SFX_LANES - 1))
    sp = sounddesign.simple_prompt(text, ANTHROPIC_KEY, kind)
    made = {}

    def apply(st):
        nxt = st.get("next", 1 + max([int(c["id"][1:]) for c in st["clips"]] or [0]))
        clip = {"id": f"c{nxt}", "kind": kind, "label": sp["label"], "prompt": sp["prompt"], "block": blk, "scene": scene,
                "lane": lane, "start": round(start, 2), "dur": round(dur, 2), "gain": sounddesign.DEFAULT_GAIN[kind],
                "rel": round(start - next((b["start"] for b in tl["blocks"] if b["block"] == blk), start), 2),
                "desc": text, "anchor": "", "state": "a gerar", "peaks": [], "message": ""}
        st["clips"].append(clip)
        st["next"] = nxt + 1
        made.update(clip)
    update_struct(d, apply)
    structure_jobs.submit(run_clip, d, made["id"])
    return made


@app.patch("/api/episodes/{eid}/structure/clips/{cid}")
def patch_clip(eid: str, cid: str, body: dict = Body(...)):
    d = ep_dir(eid)

    def apply(st):
        for c in st["clips"]:
            if c["id"] == cid and "gain" in body:
                c["gain"] = max(0.05, min(1.0, float(body["gain"])))
    update_struct(d, apply)
    return {"ok": True}


@app.post("/api/episodes/{eid}/structure/clear")
def clear_structure(eid: str, body: dict = Body(default={})):
    """Balde do lixo: apaga todos os sons de uma cena ({"scene": n}) ou do episódio todo ({"scene": "all"})."""
    d = ep_dir(eid)
    st = read_struct(d)
    if struct_busy(d):
        raise HTTPException(409, "Espera que acabe a criação dos sons")
    scene = None if body.get("scene") == "all" else int(body.get("scene") or 0)
    gone = []

    def apply(s):
        keep = []
        for c in s["clips"]:
            if scene is None or c.get("scene") == scene:
                gone.append(c["id"])
            else:
                keep.append(c)
        s["clips"] = keep
        sigs = s.setdefault("sigs", {})
        if scene is None:
            sigs.clear()
        else:
            sigs.pop(str(scene), None)
        if not keep:
            s.update(status=None, note="", done=0, total=0)
    update_struct(d, apply)
    for cid in gone:
        (d / "sd" / f"{cid}.mp3").unlink(missing_ok=True)
        (d / "sd" / f"{cid}.alt.mp3").unlink(missing_ok=True)
    return {"ok": True, "removed": len(gone)}


@app.post("/api/episodes/{eid}/structure/clips/{cid}/regenerate")
async def regenerate_clip(eid: str, cid: str, request: Request):
    d = ep_dir(eid)
    body = await request.json() if (await request.body()) else {}
    if not any(c["id"] == cid for c in read_struct(d)["clips"]):
        raise HTTPException(404)

    cur, alt = d / "sd" / f"{cid}.mp3", d / "sd" / f"{cid}.alt.mp3"

    def apply(st):
        for c in st["clips"]:
            if c["id"] == cid:
                if cur.exists() and c.get("state") == "gerado":       # guarda a versão anterior: dá para voltar a ela
                    shutil.copyfile(cur, alt)
                    c["alt"], c["alt_peaks"] = True, c.get("peaks", [])
                c["state"] = "a gerar"
                if body.get("prompt"):
                    c["prompt"] = str(body["prompt"])[:400]
    update_struct(d, apply)
    structure_jobs.submit(run_clip, d, cid)
    return {"ok": True}


@app.post("/api/episodes/{eid}/structure/clips/{cid}/swap")
def swap_clip(eid: str, cid: str):
    """Troca a versão atual do som pela anterior (e vice-versa): 'Outra versão' sem perder a que já havia."""
    d = ep_dir(eid)
    if not re.fullmatch(r"c\d+", cid):
        raise HTTPException(404)
    cur, alt = d / "sd" / f"{cid}.mp3", d / "sd" / f"{cid}.alt.mp3"
    if not alt.exists():
        raise HTTPException(400, "Este som não tem versão anterior")
    tmp = d / "sd" / f"{cid}.swap.mp3"
    cur.replace(tmp)
    alt.replace(cur)
    tmp.replace(alt)

    def apply(st):
        for c in st["clips"]:
            if c["id"] == cid:
                c["peaks"], c["alt_peaks"] = c.get("alt_peaks", []), c.get("peaks", [])
    update_struct(d, apply)
    return {"ok": True}


@app.delete("/api/episodes/{eid}/structure/clips/{cid}")
def delete_clip(eid: str, cid: str):
    d = ep_dir(eid)
    if not re.fullmatch(r"c\d+", cid):
        raise HTTPException(404)
    update_struct(d, lambda st: st.update(clips=[c for c in st["clips"] if c["id"] != cid]))
    (d / "sd" / f"{cid}.mp3").unlink(missing_ok=True)
    (d / "sd" / f"{cid}.alt.mp3").unlink(missing_ok=True)
    return {"ok": True}


@app.get("/api/episodes/{eid}/structure/clips/{cid}/audio")
def clip_audio(eid: str, cid: str, alt: int = 0):
    if not re.fullmatch(r"c\d+", cid):
        raise HTTPException(404)
    p = ep_dir(eid) / "sd" / (f"{cid}.alt.mp3" if alt else f"{cid}.mp3")
    if not p.exists():
        raise HTTPException(404, "Áudio ainda não disponível")
    return FileResponse(p, media_type="audio/mpeg")


TRACK_GROUPS = [((i,), name) for i, name in enumerate(sounddesign.LANE_NAMES[:sounddesign.MUSIC_LANE])] + [
    ((sounddesign.MUSIC_LANE, sounddesign.MUSIC_LANE2), "Música")]   # a faixa Música junta camas e stems


def _track_items(d: Path, lanes, tl: dict, scene: int | None):
    """Sons de uma faixa (ou de várias faixas juntas) e a janela de tempo a exportar (episódio todo, ou só a cena escolhida)."""
    lanes = (lanes,) if isinstance(lanes, int) else tuple(lanes)
    clips = repositioned([c for c in read_struct(d)["clips"] if c["state"] == "gerado" and c.get("lane") in lanes], tl)
    t0, t1 = 0.0, max([tl["total"]] + [c["start"] + c["dur"] for c in clips]) + 1.0
    if scene:
        sc = next((x for x in tl["scenes"] if x["n"] == scene), None)
        if not sc:
            raise HTTPException(404, "Cena não encontrada")
        t0, t1 = max(0.0, sc["start"] - 1.0), sc["end"] + 1.0
        clips = [c for c in clips if c["start"] + c["dur"] > t0 and c["start"] < t1]
    items = [{"file": d / "sd" / f"{c['id']}.mp3", "start": c["start"] - t0, "gain": c.get("gain") or 0.8,
              "fin": c.get("fin", 0), "fout": c.get("fout", 0)} for c in clips]
    return items, t1 - t0


def _structure_timeline(d: Path) -> dict:
    result = read_json(d / "result.json")
    if not result:
        raise HTTPException(400, "O episódio ainda não foi processado")
    return sounddesign.timeline(result, read_json(d / "selections.json", {}), scenes_of(d, result))


_TRK_JOBS: dict[str, dict] = {}
_TRK_POOL = ThreadPoolExecutor(max_workers=2)


def _track_spec(d: Path, lane: str, scene: int | None):
    if lane == "music":
        lanes, label = (sounddesign.MUSIC_LANE, sounddesign.MUSIC_LANE2), "Música"
    else:
        try:
            k = int(lane)
        except ValueError:
            raise HTTPException(404)
        if not 0 <= k < len(sounddesign.LANE_NAMES):
            raise HTTPException(404)
        lanes, label = (k,), sounddesign.LANE_NAMES[k]
    items, total = _track_items(d, lanes, _structure_timeline(d), scene)
    if not items:
        raise HTTPException(400, "Esta faixa não tem sons")
    name = f"{slug(read_json(d / 'meta.json')['title'])}-{slug(label)}{f'-cena-{scene}' if scene else ''}.wav"
    return items, total, name


def _track_job(jid: str, items, total, name):
    job = _TRK_JOBS[jid]
    try:
        tmp = Path(tempfile.mkdtemp()) / "faixa.wav"
        audio_tools.mix_track(items, total, tmp)
        job.update(status="pronto", path=str(tmp), name=name)
    except Exception as e:
        traceback.print_exc()
        job.update(status="erro", error=str(e)[:300])


@app.post("/api/episodes/{eid}/export/track/{lane}/prepare")
def export_track_prepare(eid: str, lane: str, scene: int | None = None):
    """Começa a montar a faixa em segundo plano (faixas longas demoram); devolve um id para ir vendo o estado."""
    items, total, name = _track_spec(ep_dir(eid), lane, scene)
    for k in [k for k, j in _TRK_JOBS.items() if time.time() - j["t"] > 3600]:        # limpa o que ficou por descarregar
        j = _TRK_JOBS.pop(k)
        if j.get("path"):
            shutil.rmtree(Path(j["path"]).parent, ignore_errors=True)
    jid = secrets.token_urlsafe(8)
    _TRK_JOBS[jid] = {"status": "a montar", "t": time.time()}
    _TRK_POOL.submit(_track_job, jid, items, total, name)
    return {"job": jid}


@app.get("/api/export/track-job/{jid}")
def export_track_job(jid: str, download: int = 0):
    j = _TRK_JOBS.get(jid)
    if not j:
        raise HTTPException(404, "Pedido expirado, tenta outra vez")
    if not download:
        return {"status": j["status"], "error": j.get("error")}
    if j["status"] != "pronto" or not Path(j["path"]).exists():
        raise HTTPException(409, "A faixa ainda não está pronta")
    return FileResponse(j["path"], media_type="audio/wav", filename=j["name"])


@app.get("/api/episodes/{eid}/export/track/{lane}")
def export_track(eid: str, lane: str, scene: int | None = None):
    """Uma faixa como WAV alinhado ao tempo: Efeitos 1 a 5, Ambiente, 'music' (toda a música: camas e stems), ou '7' (só os stems).
    Com ?scene=n, só essa cena; sem isso, o episódio todo."""
    items, total, name = _track_spec(ep_dir(eid), lane, scene)
    tmp = Path(tempfile.mkdtemp()) / "faixa.wav"
    audio_tools.mix_track(items, total, tmp)
    return FileResponse(tmp, media_type="audio/wav", filename=name,
                        background=BackgroundTask(shutil.rmtree, tmp.parent, ignore_errors=True))


@app.get("/api/episodes/{eid}/export/narration")
def export_narration(eid: str, scene: int):
    """A narração (takes escolhidos, com as pausas) de uma cena, alinhada com as faixas de sons da mesma cena."""
    d = ep_dir(eid)
    meta, result = read_json(d / "meta.json"), read_json(d / "result.json")
    tl = _structure_timeline(d)
    sc = next((x for x in tl["scenes"] if x["n"] == scene), None)
    if not sc:
        raise HTTPException(404, "Cena não encontrada")
    sel = read_json(d / "selections.json", {})
    cuts = [dict(c) for c in build_cuts(result, sel, scenes_of(d, result)) if c["block"] in set(sc["blocks"])]
    if not cuts:
        raise HTTPException(400, "Esta cena não tem takes escolhidos")
    cuts[-1]["gap_after"] = 1.0
    t0 = max(0.0, sc["start"] - 1.0)
    tmp = Path(tempfile.mkdtemp()) / "narracao.wav"
    audio_tools.render(d / meta["audio_file"], cuts, tmp, lead=sc["start"] - t0)
    return FileResponse(tmp, media_type="audio/wav", filename=f"{slug(meta['title'])}-narracao-cena-{scene}.wav",
                        background=BackgroundTask(shutil.rmtree, tmp.parent, ignore_errors=True))


# ---------- Indicações Sonoplastia: a Redação escreve, no guião e por cena, o que quer ouvir antes de a Sonoplastia editar ----------
INDIC_CATS = ("ambiente", "efeitos", "musica")      # as 3 colunas; as indicações antigas (sem categoria) contam como "efeitos"


def indic_path(d: Path) -> Path:
    return d / "indications.json"


def read_indic(d: Path) -> dict:
    return read_json(indic_path(d), {"items": [], "next": 1})


def update_indic(d: Path, fn) -> None:
    with _lock:
        ind = read_indic(d)
        fn(ind)
        write_json(indic_path(d), ind)


@app.get("/api/indications")
def indications_overview():
    """Episódios com guião e quantas indicações a Redação já deixou em cada um."""
    out = []
    for d in DATA.iterdir():
        meta = read_json(d / "meta.json")
        if not meta or meta.get("kind") == "review" or not meta.get("script_file"):
            continue
        its = [i for i in read_indic(d)["items"] if i.get("status") != "sugestao"]
        out.append({"id": meta["id"], "title": meta["title"], "project": meta.get("project"), "total": len(its),
                    "open": sum(1 for i in its if i.get("status") != "feita")})
    # Episódio 1 primeiro, depois o 2…: ordem natural do título (números como números)
    out.sort(key=lambda e: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", e["title"])])
    return out


@app.get("/api/episodes/{eid}/indications")
def get_indications(eid: str):
    d = ep_dir(eid)
    meta = read_json(d / "meta.json")
    if not meta.get("script_file"):
        raise HTTPException(400, "Este episódio não tem guião")
    an = load_analysis(d)
    return {"meta": meta, "directors": members(), "scenes": an.get("scenes", []), "script": an.get("items", []), "indications": read_indic(d)["items"],
            "analysis": {k: an.get(k) for k in ("status", "message", "done", "total", "errors")}, "claude": bool(ANTHROPIC_KEY)}


@app.post("/api/episodes/{eid}/indications")
def add_indication(eid: str, body: dict = Body(...)):
    d = ep_dir(eid)
    text = str(body.get("text", "")).strip()[:2000]
    if not text:
        raise HTTPException(400, "Escreve a indicação")
    try:
        scene = int(body.get("scene"))
    except (TypeError, ValueError):
        raise HTTPException(400, "Cena inválida")
    item = body.get("item")
    cat = body.get("cat") if body.get("cat") in INDIC_CATS else "efeitos"
    quote = {}
    if str(body.get("quote", "")).strip():           # frase ou palavra seleccionada no guião: fica com highlight
        def _n(k):
            try:
                return max(0, int(body.get(k) or 0))
            except (TypeError, ValueError):
                return 0
        quote = {"quote": str(body["quote"]).strip()[:400], "occ": _n("occ"), "part": _n("part")}
    made = {}

    def apply(ind):
        n = ind.get("next", 1)
        it = {"id": f"i{n}", "scene": scene, "item": int(item) if isinstance(item, int) or str(item or "").isdigit() else None, "cat": cat, "text": text, **quote,
              "author": str(body.get("author", ""))[:40], "created": time.time(), "status": "aberta", "reply": ""}
        ind["next"] = n + 1
        ind["items"].append(it)
        made.update(it)
    update_indic(d, apply)
    return made


@app.post("/api/episodes/{eid}/indications/clear-claude")
def clear_claude_indications(eid: str):
    """Apaga todas as indicações feitas pelo Claude (sugestões e as que já foram aceites), para pedir outras. As da Redação e da
    Sonoplastia ficam. Guarda antes uma cópia de segurança. Os sons já gerados no Esqueleto não se mexem."""
    d = ep_dir(eid)
    ip = indic_path(d)
    mine = lambda i: i.get("src") == "claude" or i.get("author") == "Claude"
    if ip.exists() and any(mine(i) for i in read_indic(d)["items"]):
        write_json(d / f"indications.backup-{int(time.time())}.json", read_json(ip))
    gone = {}

    def apply(ind):
        keep = [i for i in ind["items"] if not mine(i)]
        gone["n"] = len(ind["items"]) - len(keep)
        ind["items"] = keep
    update_indic(d, apply)
    return {"ok": True, "removed": gone["n"]}


@app.patch("/api/episodes/{eid}/indications/{iid}")
def patch_indication(eid: str, iid: str, body: dict = Body(...)):
    """Texto (a Redação) ou estado e resposta (a Sonoplastia)."""
    d = ep_dir(eid)
    out = {}

    def apply(ind):
        for it in ind["items"]:
            if it["id"] == iid:
                if "text" in body and str(body["text"]).strip():
                    it["text"] = str(body["text"]).strip()[:2000]
                if body.get("cat") in INDIC_CATS:
                    it["cat"] = body["cat"]
                if body.get("status") in ("aberta", "feita", "sugestao"):
                    it["status"] = body["status"]
                    it["done_by"] = str(body.get("by", ""))[:40] if body["status"] == "feita" else ""
                if "reply" in body:
                    it["reply"] = str(body["reply"])[:1000]
                    it["reply_by"] = str(body.get("by", ""))[:40]
                out.update(it)
    update_indic(d, apply)
    if not out:
        raise HTTPException(404)
    return out


@app.delete("/api/episodes/{eid}/indications/{iid}")
def delete_indication(eid: str, iid: str):
    d = ep_dir(eid)
    update_indic(d, lambda ind: ind.update(items=[i for i in ind["items"] if i["id"] != iid]))
    return {"ok": True}


# ---------- Revisão: a Redação ouve versões do episódio e deixa notas na timeline ----------
DEFAULT_MEMBERS = ["Miguel", "Sara", "Tânia", "João", "Raquel"]


def members() -> list[str]:
    """Quem faz parte da Redação (guardado em members.json, para sobreviver aos deploys)."""
    m = read_json(DATA / "members.json")
    return m if isinstance(m, list) else list(DEFAULT_MEMBERS)


def review_path(d: Path) -> Path:
    return d / "review.json"


def read_review(d: Path) -> dict:
    return read_json(review_path(d), {"versions": [], "notes": [], "next_v": 1, "next_n": 1})


def update_review(d: Path, fn) -> None:
    with _lock:
        rv = read_review(d)
        fn(rv)
        write_json(review_path(d), rv)


def _version(rv: dict, vid: str):
    return next((v for v in rv["versions"] if v["id"] == vid), None)


def _safe_peaks(path: Path, n: int = 240) -> list:
    """Forma de onda do episódio (n barras) para o player do telemóvel."""
    try:
        return sounddesign.audio_peaks(path, n)
    except Exception:
        return []


def _norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (t or "").lower())


def _link_by_title(d: Path) -> None:
    """Episódio de revisão sem guião ligado: procura no AutoTake um com o mesmo nome."""
    meta = read_json(d / "meta.json", {})
    if meta.get("kind") != "review" or meta.get("scenes_from"):
        return
    mine = _norm_title(meta.get("title", ""))
    for p in DATA.iterdir():
        m = read_json(p / "meta.json")
        if m and m.get("kind") != "review" and read_json(p / "result.json"):
            other = _norm_title(m.get("title", ""))
            if mine and other and (mine == other or mine in other or other in mine):
                meta["scenes_from"] = p.name
                write_json(d / "meta.json", meta)
                return


def _scenes_source(d: Path):
    """Pasta do episódio do AutoTake de onde vêm as cenas: o próprio, ou aquele a que este episódio de revisão está ligado."""
    _link_by_title(d)
    meta = read_json(d / "meta.json", {})
    cands = [c for c in (d, DATA / str(meta.get("scenes_from") or "-")) if c.is_dir()]
    for cand in cands:
        if read_json(cand / "result.json"):
            return cand
    for cand in cands:                                  # sem gravação no AutoTake: o texto do guião continua a servir
        name = read_json(cand / "meta.json", {}).get("script_file")
        if name and (cand / name).exists():
            return cand
    return None


def _scenes_from_script(d: Path) -> list[dict]:
    src = _scenes_source(d)
    result = read_json(src / "result.json") if src else None
    if not result:
        return []
    tl = sounddesign.timeline(result, read_json(src / "selections.json", {}), scenes_of(src, result))
    return [{"n": sc["n"], "title": sc["title"], "start": sc["start"]} for sc in tl["scenes"]]


_SYNC_RUNNING: set = set()


def _sync_path(d: Path, vid: str) -> Path:
    return d / "review" / f"{vid}.sync.json"


def run_review_sync(d: Path, vid: str) -> None:
    """Transcreve a versão carregada com o Scribe e liga cada parágrafo do guião ao momento em que é dito."""
    key = (d.name, vid)
    if key in _SYNC_RUNNING:
        return
    _SYNC_RUNNING.add(key)
    try:
        src = _scenes_source(d)
        if not src:
            return
        an = load_analysis(src)
        items = [{"id": it["id"], "text": it["text"]} for it in an["items"] if it["type"] in ("narracao", "entrevista")]
        raw = load_or_transcribe(d / "review" / f"{vid}.mp3", d / "review" / f"{vid}.scribe.json", API_KEY)
        res = review_sync.sync_items(items, raw)
        write_json(_sync_path(d, vid), {"state": "ok", **res})
    except Exception as e:
        err = str(e)
        traceback.print_exc()
        write_json(_sync_path(d, vid), {"state": "erro", "message": err})
    finally:
        _SYNC_RUNNING.discard(key)


def run_review_convert(d: Path, vid: str, src: Path) -> None:
    """Converte o ficheiro carregado para MP3 (leve e compatível com todos os browsers)."""
    try:
        dst = d / "review" / f"{vid}.mp3"
        audio_tools.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn", "-ac", "2", "-ar", "44100", "-c:a", "libmp3lame", "-b:a", "160k", str(dst)])
        dur = audio_tools.probe(dst)["duration"]
        src.unlink(missing_ok=True)
        peaks = _safe_peaks(dst)
        try:
            marks = _clean_scenes(_scenes_from_script(d), dur)
        except Exception:
            traceback.print_exc()
            marks = []
        update_review(d, lambda rv: (_version(rv, vid) or {}).update(state="pronto", file=dst.name, duration=round(dur, 1), message="", peaks=peaks, scenes=marks))
        if API_KEY and _scenes_source(d):
            structure_jobs.submit(run_review_sync, d, vid)
    except Exception as e:
        err = str(e)
        traceback.print_exc()
        update_review(d, lambda rv: (_version(rv, vid) or {}).update(state="erro", message=err))


def run_review_mix(d: Path, vid: str) -> None:
    """Versão gerada a partir do AutoTake + Estrutura Plus: narração e todas as faixas de sons, num MP3."""
    try:
        meta, result = read_json(d / "meta.json"), read_json(d / "result.json")
        sel, scenes = read_json(d / "selections.json", {}), scenes_of(d, result)
        tl = sounddesign.timeline(result, sel, scenes)
        work = Path(tempfile.mkdtemp())
        narr = work / "narracao.wav"
        render_episode(d, result, sel, narr, scenes)
        inputs = [narr]
        total = tl["total"] + 1.0
        for lanes, _name in TRACK_GROUPS:
            items, _t = _track_items(d, lanes, tl, None)
            if items:
                wav = work / f"faixa{len(inputs)}.wav"
                audio_tools.mix_track(items, total, wav)
                inputs.append(wav)
        dst = d / "review" / f"{vid}.mp3"
        cmd = ["ffmpeg", "-y", "-v", "error"]
        for p in inputs:
            cmd += ["-i", str(p)]
        parts = "".join(f"[{i}:a]aformat=sample_rates=44100:channel_layouts=stereo[a{i}];" for i in range(len(inputs)))
        flt = parts + "".join(f"[a{i}]" for i in range(len(inputs))) + f"amix=inputs={len(inputs)}:duration=longest:normalize=0,alimiter=limit=0.95[out]"
        audio_tools.run(cmd + ["-filter_complex", flt, "-map", "[out]", "-c:a", "libmp3lame", "-b:a", "160k", str(dst)])
        shutil.rmtree(work, ignore_errors=True)
        dur = audio_tools.probe(dst)["duration"]
        peaks = _safe_peaks(dst)
        marks = _clean_scenes([{"n": sc["n"], "title": sc["title"], "start": sc["start"]} for sc in tl["scenes"]], dur)
        update_review(d, lambda rv: (_version(rv, vid) or {}).update(state="pronto", file=dst.name, duration=round(dur, 1), message="", peaks=peaks, scenes=marks))
    except Exception as e:
        err = str(e)
        traceback.print_exc()
        update_review(d, lambda rv: (_version(rv, vid) or {}).update(state="erro", message=err))


def _clean_scenes(raw, dur: float) -> list[dict]:
    """Início de cada cena na versão: ordenados, dentro da duração, com número e nome."""
    out = []
    for i, x in enumerate(raw or []):
        try:
            start = float(x.get("start"))
        except (TypeError, ValueError):
            continue
        if 0 <= start <= (dur or 1e9):
            out.append({"n": x.get("n") or i + 1, "title": str(x.get("title") or "").strip()[:80], "start": round(start, 2)})
    out.sort(key=lambda m: m["start"])
    return out[:60]


def _new_version(d: Path, label: str, source: str, by: str, state: str) -> dict:
    made = {}

    def apply(rv):
        n = rv.get("next_v", 1)
        v = {"id": f"v{n}", "label": label.strip()[:60] or f"Versão {n}", "created": time.time(), "source": source, "by": by,
             "state": state, "file": None, "duration": None, "message": ""}
        rv["next_v"] = n + 1
        rv["versions"].append(v)
        made.update(v)
    update_review(d, apply)
    (d / "review").mkdir(exist_ok=True)
    return made


@app.get("/api/directors")
def list_directors():
    return members()


@app.post("/api/directors")
def add_director(body: dict = Body(...)):
    name = " ".join(str(body.get("name", "")).split())[:30]
    if not name:
        raise HTTPException(400, "Escreve o nome")
    with _lock:
        m = members()
        if any(x.lower() == name.lower() for x in m):
            raise HTTPException(409, "Já existe alguém com esse nome na Redação")
        m.append(name)
        write_json(DATA / "members.json", m)
    return m


@app.delete("/api/directors/{name}")
def remove_director(name: str):
    with _lock:
        m = [x for x in members() if x != name]
        write_json(DATA / "members.json", m)
    return m


@app.get("/api/review")
def review_overview():
    """Para cada episódio: versões e notas (para a lista inicial da Redação e da Sonoplastia)."""
    out = []
    for d in sorted(DATA.iterdir(), reverse=True):
        meta = read_json(d / "meta.json")
        if not meta:
            continue
        rv = read_review(d)
        ready = [v for v in rv["versions"] if v["state"] == "pronto"]
        out.append({"id": meta["id"], "title": meta["title"], "has_script": bool(read_json(d / "result.json")), "kind": meta.get("kind", "autotake"), "created": meta.get("created"), "project": meta.get("project") or DEFAULT_PROJECT["id"], "versions": len(ready),
                    "latest": ready[-1]["id"] if ready else None, "latest_label": ready[-1]["label"] if ready else None,
                    "notes": len(rv["notes"]), "open": sum(1 for n in rv["notes"] if n.get("status") != "feita")})
    return out


@app.post("/api/review/episodes")
def upload_review_episode(title: str = Form(...), label: str = Form(""), by: str = Form("Sonoplastia"), script_from: str = Form(""), project: str = Form(""), audio: UploadFile = File(...)):
    """A Sonoplastia carrega um episódio para a Redação ouvir. Se já existir um com o mesmo título, entra como nova versão."""
    title = title.strip()[:120]
    if not title:
        raise HTTPException(400, "Escreve o nome do episódio")
    d = None
    for p in DATA.iterdir():
        meta = read_json(p / "meta.json")
        if meta and meta.get("kind") == "review" and meta["title"].strip().lower() == title.lower():
            d = p
            break
    if d is None:
        eid = f"rev-{time.strftime('%Y%m%d-%H%M%S')}-{slug(title)}"
        d = DATA / eid
        d.mkdir(parents=True)
        write_json(d / "meta.json", {"id": eid, "title": title, "created": time.time(), "kind": "review",
                                      "project": project if any(p["id"] == project for p in _projects()) else DEFAULT_PROJECT["id"]})
    if script_from and re.fullmatch(r"[\w-]+", script_from) and (DATA / script_from).is_dir():
        meta = read_json(d / "meta.json")
        meta["scenes_from"] = script_from
        write_json(d / "meta.json", meta)
    v = _new_version(d, label, "upload", by, "a converter")
    src = d / "review" / f"{v['id']}-original{Path(audio.filename or 'x.wav').suffix.lower()}"
    with open(src, "wb") as out:
        shutil.copyfileobj(audio.file, out, length=8 * 1024 * 1024)
    structure_jobs.submit(run_review_convert, d, v["id"], src)
    return {"episode": d.name, "version": v}


@app.delete("/api/review/episodes/{eid}")
def delete_review_episode(eid: str):
    d = ep_dir(eid)
    if read_json(d / "meta.json", {}).get("kind") != "review":
        raise HTTPException(400, "Só se apagam aqui os episódios carregados para a Redação")
    move_to_trash(d)
    return {"ok": True}


@app.get("/api/episodes/{eid}/review")
def get_review(eid: str):
    d = ep_dir(eid)
    rv = read_review(d)
    for v in rv["versions"]:                       # versões antigas ainda sem forma de onda: calcula uma vez
        p = d / "review" / f"{v['id']}.mp3"
        if v["state"] == "pronto" and "peaks" not in v and p.exists():
            peaks = _safe_peaks(p)
            update_review(d, lambda r, vid=v["id"], pk=peaks: (_version(r, vid) or {}).update(peaks=pk))
            v["peaks"] = peaks
    for v in rv["versions"]:                       # versões carregadas antes de haver cenas: preenche uma vez, a partir do guião
        if v["state"] == "pronto" and not v.get("scenes"):
            marks = _clean_scenes(_scenes_from_script(d), v.get("duration") or 0)
            if not marks:
                continue
            update_review(d, lambda r, vid=v["id"], m=marks: (_version(r, vid) or {}).update(scenes=m))
            v["scenes"] = marks
    return {"meta": read_json(d / "meta.json"), "review": rv, "directors": members(),
            "can_mix": bool(read_json(d / "result.json")) and bool((read_json(d / "meta.json") or {}).get("audio_file")), "can_scenes": _scenes_source(d) is not None}


@app.post("/api/episodes/{eid}/review/versions")
def upload_version(eid: str, label: str = Form(""), by: str = Form("Sonoplastia"), audio: UploadFile = File(...)):
    """A Sonoplastia carrega o episódio final (por exemplo, o bounce do Pro Tools) para a Redação ouvir."""
    d = ep_dir(eid)
    v = _new_version(d, label, "upload", by, "a converter")
    src = d / "review" / f"{v['id']}-original{Path(audio.filename or 'x.wav').suffix.lower()}"
    with open(src, "wb") as out:
        shutil.copyfileobj(audio.file, out, length=8 * 1024 * 1024)
    structure_jobs.submit(run_review_convert, d, v["id"], src)
    return v


@app.post("/api/episodes/{eid}/review/versions/from-app")
def mix_version(eid: str, body: dict = Body(default={})):
    """Gera uma versão a partir do AutoTake e da Estrutura Plus (narração e sons)."""
    d = ep_dir(eid)
    if not read_json(d / "result.json"):
        raise HTTPException(400, "O episódio ainda não foi processado")
    v = _new_version(d, str(body.get("label", "")) or "", "app", str(body.get("by", "Sonoplastia")), "a gerar")
    structure_jobs.submit(run_review_mix, d, v["id"])
    return v


@app.get("/api/episodes/{eid}/review/versions/{vid}/audio")
def version_audio(eid: str, vid: str):
    if not re.fullmatch(r"v\d+", vid):
        raise HTTPException(404)
    p = ep_dir(eid) / "review" / f"{vid}.mp3"
    if not p.exists():
        raise HTTPException(404, "Versão ainda não está pronta")
    return FileResponse(p, media_type="audio/mpeg")


@app.get("/api/episodes/{eid}/review/versions/{vid}/peaks")
def version_peaks(eid: str, vid: str):
    """Forma de onda de alta resolução (para o zoom do player): cerca de 4 pontos por segundo, guardada em ficheiro."""
    if not re.fullmatch(r"v\d+", vid):
        raise HTTPException(404)
    d = ep_dir(eid)
    p = d / "review" / f"{vid}.mp3"
    if not p.exists():
        raise HTTPException(404, "Versão ainda não está pronta")
    cache = d / "review" / f"{vid}.peaks-hi.json"
    if cache.exists():
        return read_json(cache)
    dur = audio_tools.probe(p)["duration"]
    n = int(max(480, min(9000, dur * 4)))
    pk = _safe_peaks(p, n)
    out = {"n": len(pk), "peaks": pk}
    if pk:
        write_json(cache, out)
    return out


@app.get("/api/episodes/{eid}/review/script")
def review_script(eid: str, v: str = ""):
    """O guião do episódio de revisão (do episódio do AutoTake ligado), com a hora aproximada de cada parágrafo, para ler ao lado das notas."""
    d = ep_dir(eid)
    src = _scenes_source(d)
    if not src or not read_json(src / "meta.json", {}).get("script_file"):
        return {"available": False, "items": [], "scenes": []}
    result = read_json(src / "result.json")
    an = load_analysis(src)
    start, scenes = {}, [{"n": sc["n"], "title": sc["title"], "start": None, "from": sc["from"]} for sc in an.get("scenes", [])]
    if result:
        analysis_tools.link_blocks(an["items"], result["blocks"])
        tl = sounddesign.timeline(result, read_json(src / "selections.json", {}), scenes_of(src, result))
        start = {b["block"]: b["start"] for b in tl["blocks"]}
        scenes = [{"n": sc["n"], "title": sc["title"], "start": sc["start"], "from": a["from"]} for sc in tl["scenes"] for a in an["scenes"] if a["n"] == sc["n"]]
    sync, times, message = "none", {}, ""
    if re.fullmatch(r"v\d+", v):
        ver = _version(read_review(d), v)
        st = read_json(_sync_path(d, v), {})
        if (d.name, v) in _SYNC_RUNNING:
            sync = "pending"
        elif st.get("state") == "ok":
            sync, times = "ok", {str(k): t for k, t in st["times"].items()}
        elif st.get("state") == "erro":
            sync, message = "erro", st.get("message", "")
        elif ver and ver.get("source") != "app" and ver.get("state") == "pronto" and API_KEY:
            structure_jobs.submit(run_review_sync, d, v)
            sync = "pending"
    items = [{"id": it["id"], "type": it["type"], "text": it["text"], "speaker": it.get("speaker") or "",
              "t": times.get(str(it["id"])) if sync == "ok" else (round(start[it["block"]], 2) if it.get("block") in start else None)}
             for it in an["items"] if it["type"] in ("narracao", "entrevista")]
    return {"available": True, "sync": sync, "message": message, "items": items, "scenes": scenes}


@app.post("/api/episodes/{eid}/review/versions/{vid}/sync")
def resync_version(eid: str, vid: str):
    """Volta a ligar o guião ao áudio desta versão (a transcrição já feita é reaproveitada)."""
    if not re.fullmatch(r"v\d+", vid):
        raise HTTPException(404)
    d = ep_dir(eid)
    if not API_KEY:
        raise HTTPException(400, "O servidor não tem a chave do Scribe configurada (ELEVENLABS_API_KEY).")
    _sync_path(d, vid).unlink(missing_ok=True)
    structure_jobs.submit(run_review_sync, d, vid)
    return {"ok": True}


SCENE_EDITORS = {"Miguel", "João", "Tânia"}     # quem pode mudar onde começa cada cena na Revisão


@app.put("/api/episodes/{eid}/review/versions/{vid}/scenes")
def put_version_scenes_route(eid: str, vid: str, body: dict):
    if str(body.get("by") or "") not in SCENE_EDITORS:
        raise HTTPException(403, "Só o Miguel, o João e a Tânia podem mudar o início das cenas.")
    return put_version_scenes(eid, vid, body)


def put_version_scenes(eid: str, vid: str, body: dict):
    d = ep_dir(eid)
    if not re.fullmatch(r"v\d+", vid):
        raise HTTPException(404)
    got = {}

    def apply(rv):
        v = _version(rv, vid)
        if not v:
            raise HTTPException(404, "Versão não encontrada")
        v["scenes"] = got["s"] = _clean_scenes(body.get("scenes"), v.get("duration") or 0)
    update_review(d, apply)
    return got["s"]


@app.post("/api/episodes/{eid}/review/versions/{vid}/scenes/from-structure")
def scenes_from_structure(eid: str, vid: str):
    """Copia o início das cenas do guião (serve quando o áudio tem a mesma montagem do AutoTake)."""
    d = ep_dir(eid)
    marks = _scenes_from_script(d)
    if not marks:
        raise HTTPException(400, "Este episódio não tem guião processado no AutoTake")
    return put_version_scenes(eid, vid, {"scenes": marks})


@app.delete("/api/episodes/{eid}/review/versions/{vid}")
def delete_version(eid: str, vid: str):
    d = ep_dir(eid)
    if not re.fullmatch(r"v\d+", vid):
        raise HTTPException(404)
    cur = _version(read_review(d), vid)
    if cur and cur.get("state") != "erro":     # versões e notas guardam-se; só se apaga o episódio inteiro
        raise HTTPException(400, "As versões e as notas guardam-se. Para as apagar, apaga o episódio.")

    def apply(rv):
        rv["versions"] = [v for v in rv["versions"] if v["id"] != vid]
        rv["notes"] = [n for n in rv["notes"] if n["version"] != vid]
    update_review(d, apply)
    for p in (d / "review").glob(f"{vid}*"):
        p.unlink(missing_ok=True)
    return {"ok": True}


@app.post("/api/episodes/{eid}/review/notes")
def add_note(eid: str, body: dict = Body(...)):
    """Nota na timeline: {"version": "v1", "t": segundos, "text": "...", "author": "Miguel"}."""
    d = ep_dir(eid)
    text = str(body.get("text", "")).strip()[:2000]
    if not text:
        raise HTTPException(400, "Escreve a nota")
    try:
        t = max(0.0, float(body.get("t", 0)))
    except (TypeError, ValueError):
        raise HTTPException(400, "Tempo inválido")
    made = {}

    def apply(rv):
        if not _version(rv, str(body.get("version"))):
            raise HTTPException(404, "Versão não encontrada")
        n = rv.get("next_n", 1)
        note = {"id": f"n{n}", "version": str(body["version"]), "t": round(t, 1), "text": text, "author": str(body.get("author", ""))[:40],
                "created": time.time(), "status": "aberta", "reply": ""}
        rv["next_n"] = n + 1
        rv["notes"].append(note)
        made.update(note)
    update_review(d, apply)
    return made


@app.patch("/api/episodes/{eid}/review/notes/{nid}")
def patch_note(eid: str, nid: str, body: dict = Body(...)):
    """Texto e hora (a Redação) ou estado e resposta (a Sonoplastia)."""
    d = ep_dir(eid)
    out = {}

    def apply(rv):
        for n in rv["notes"]:
            if n["id"] == nid:
                if "text" in body and str(body["text"]).strip():
                    n["text"] = str(body["text"]).strip()[:2000]
                if "t" in body:
                    n["t"] = round(max(0.0, float(body["t"])), 1)
                if body.get("status") in ("aberta", "feita"):
                    n["status"] = body["status"]
                    n["done_by"] = str(body.get("by", ""))[:40] if body["status"] == "feita" else ""
                if "reply" in body:
                    n["reply"] = str(body["reply"])[:1000]
                    n["reply_by"] = str(body.get("by", ""))[:40]
                if isinstance(body.get("agree"), dict):          # "Também reparei": evita notas repetidas
                    who = str(body["agree"].get("name", ""))[:40]
                    people = [p for p in n.get("agree", []) if p != who]
                    if body["agree"].get("on") and who and who != n.get("author"):
                        people.append(who)
                    n["agree"] = people
                out.update(n)
    update_review(d, apply)
    if not out:
        raise HTTPException(404)
    return out


@app.delete("/api/episodes/{eid}/review/notes/{nid}")
def delete_note(eid: str, nid: str):
    d = ep_dir(eid)
    update_review(d, lambda rv: rv.update(notes=[n for n in rv["notes"] if n["id"] != nid]))
    return {"ok": True}


# ---------- AAF para o Pro Tools ----------
_aaf_live: set[str] = set()              # exportações realmente a correr neste processo (o ficheiro export.json pode ficar velho)


def export_state(d: Path) -> dict:
    return read_json(d / "export.json", {"status": None, "message": "", "done": 0, "total": 0, "file": None, "scene": None})


def update_export(d: Path, **kw) -> None:
    with _lock:
        st = export_state(d)
        st.update(kw, ts=time.time())
        write_json(d / "export.json", st)


def _aaf_tracks(d: Path, scene: int | None, narration_only: bool = False) -> tuple[list[dict], str]:
    """Faixas do AAF: narração (um clip por take) e uma faixa por tipo de som, no tempo da Estrutura Plus."""
    meta, result = read_json(d / "meta.json"), read_json(d / "result.json")
    tl = _structure_timeline(d)
    t0, t1, blocks = 0.0, 1e9, None
    if scene:
        sc = next((x for x in tl["scenes"] if x["n"] == scene), None)
        if not sc:
            raise RuntimeError("Cena não encontrada")
        t0, t1, blocks = max(0.0, sc["start"] - 1.0), sc["end"] + 1.0, set(sc["blocks"])
    raw, seen, narr = d / meta["audio_file"], {}, []
    for s in tl["segments"]:
        if blocks is not None and s["block"] not in blocks:
            continue
        seen[s["block"]] = seen.get(s["block"], 0) + 1
        narr.append({"name": f"Bloco {s['block']}" + (f" · parte {seen[s['block']]}" if seen[s["block"]] > 1 else ""), "src": raw,
                     "start": s["src"], "dur": s["end"] - s["start"], "pos": s["start"] - t0, "gain": 1.0, "handle": aaf_export.HANDLE})
    tracks = [{"name": "Narração", "clips": narr}]
    if narration_only:
        if not narr:
            raise RuntimeError("Não há narração para exportar")
        return tracks, slug(meta["title"]) + "-narracao"
    clips = repositioned([c for c in read_struct(d)["clips"] if c["state"] == "gerado"], tl)
    for lane, lname in enumerate(sounddesign.LANE_NAMES):
        mine = [{"name": c["label"] or "Som", "src": d / "sd" / f"{c['id']}.mp3", "start": 0.0, "dur": c["dur"], "pos": c["start"] - t0,
                 "gain": c.get("gain") or 0.8, "fin": c.get("fin", 0), "fout": c.get("fout", 0)} for c in clips
                if c.get("lane") == lane and c["start"] + c["dur"] > t0 and c["start"] < t1 and (d / "sd" / f"{c['id']}.mp3").exists()]
        if mine:
            tracks.append({"name": lname, "clips": [x for x in mine if x["pos"] >= 0]})
    if not narr and len(tracks) == 1:
        raise RuntimeError("Não há nada para exportar")
    return tracks, slug(meta["title"])


def run_aaf(d: Path, scene: int | None, bits: int = 16, big_endian: bool = True, fmt: str = "linked", narration_only: bool = False) -> None:
    _aaf_live.add(d.name)
    try:
        update_export(d, status="a preparar", message="", done=0, total=0, file=None, scene=scene)
        tracks, base = _aaf_tracks(d, scene, narration_only)
        out = d / "export"
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir()
        prog = lambda a, b: update_export(d, done=a, total=b)
        if fmt == "linked":
            dst = out / f"{base}-protools-aaf{f'-cena-{scene}' if scene else ''}-{bits}bit.zip"
            aaf_export.build_aaf_linked(dst, f"{base}{f' cena {scene}' if scene else ''}", tracks, prog, bits=bits)
        elif fmt == "bwf":
            dst = out / f"{base}-protools-bwf{f'-cena-{scene}' if scene else ''}.zip"
            aaf_export.build_bwf_zip(dst, base, tracks, prog, bits=bits)
        else:
            tag = f"-{bits}bit" + ("-be" if big_endian else "-le")
            dst = out / f"{base}-estrutura-plus{f'-cena-{scene}' if scene else ''}{tag}.aaf"
            aaf_export.build_aaf(dst, f"{base}{f' cena {scene}' if scene else ''}", tracks, prog, bits=bits, big_endian=big_endian)
        update_export(d, status="pronto", file=dst.name)
    except Exception as e:
        traceback.print_exc()
        full = "No space left" in str(e) or getattr(e, "errno", None) == 28
        update_export(d, status="erro", message="O disco do servidor está cheio. Apaga episódios antigos ou aumenta o disco na Render." if full else str(e))
    finally:
        _aaf_live.discard(d.name)


@app.post("/api/episodes/{eid}/export/aaf")
def start_aaf(eid: str, body: dict = Body(default={})):
    """Prepara o AAF (episódio todo, ou só a cena {"scene": n}). Corre em segundo plano."""
    d = ep_dir(eid)
    if not read_json(d / "result.json"):
        raise HTTPException(400, "O episódio ainda não foi processado")
    if d.name in _aaf_live:
        raise HTTPException(409, "O AAF já está a ser preparado")
    for o in DATA.iterdir():                              # só fica a exportação deste episódio
        if o.is_dir() and o != d:
            shutil.rmtree(o / "export", ignore_errors=True)
    if 0 <= free_mb() < 1500:
        raise HTTPException(507, f"O disco do servidor está quase cheio ({free_mb()} MB livres). Apaga episódios antigos ou aumenta o disco na Render.")
    _aaf_live.add(d.name)
    update_export(d, status="a preparar", message="", done=0, total=0, file=None, scene=body.get("scene") or None)
    bits = 24 if int(body.get("bits") or 16) == 24 else 16
    structure_jobs.submit(run_aaf, d, int(body["scene"]) if body.get("scene") else None, bits, body.get("endian", "be") != "le",
                          body.get("format") if body.get("format") in ("linked", "bwf", "aaf") else "linked", bool(body.get("narration_only")))
    return {"ok": True}


@app.get("/api/episodes/{eid}/export/aaf/status")
def aaf_status(eid: str):
    d = ep_dir(eid)
    st = export_state(d)
    if st.get("status") == "a preparar" and d.name not in _aaf_live:
        st = {**st, "status": "erro", "message": "A preparação do AAF foi interrompida (o servidor reiniciou ou ficou sem memória). Tenta outra vez."}
    return st


@app.get("/api/episodes/{eid}/export/aaf/file")
def aaf_file(eid: str):
    d = ep_dir(eid)
    st = export_state(d)
    p = d / "export" / (st.get("file") or "")
    if st.get("status") != "pronto" or not st.get("file") or not p.exists():
        raise HTTPException(404, "O AAF ainda não está pronto")
    return FileResponse(p, media_type="application/octet-stream", filename=p.name)


@app.get("/api/episodes/{eid}/export/tracks")
def export_tracks(eid: str, scene: int | None = None):
    """ZIP com uma WAV por faixa que tenha sons (episódio todo, ou só a cena escolhida)."""
    d = ep_dir(eid)
    tl = _structure_timeline(d)
    base = slug(read_json(d / "meta.json")["title"])
    work = Path(tempfile.mkdtemp())
    zpath = work / "faixas.zip"
    n = 0
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:
        for lane, (lanes, lname) in enumerate(TRACK_GROUPS):
            items, total = _track_items(d, lanes, tl, scene)
            if not items:
                continue
            wav = work / f"{lane}.wav"
            audio_tools.mix_track(items, total, wav)
            z.write(wav, f"{slug(lname)}{f'-cena-{scene}' if scene else ''}.wav")
            wav.unlink()
            n += 1
    if not n:
        shutil.rmtree(work, ignore_errors=True)
        raise HTTPException(400, "Ainda não há sons para exportar")
    return FileResponse(zpath, media_type="application/zip", filename=f"{base}-faixas{f'-cena-{scene}' if scene else ''}.zip",
                        background=BackgroundTask(shutil.rmtree, work, ignore_errors=True))


@app.get("/api/episodes/{eid}/export/structure")
def export_structure(eid: str):
    """ZIP com o projeto Reaper (takes + faixas de sound design) e os áudios gerados."""
    d = ep_dir(eid)
    meta, result = read_json(d / "meta.json"), read_json(d / "result.json")
    if not result:
        raise HTTPException(400, "O episódio ainda não foi processado")
    clips = [c for c in read_struct(d)["clips"] if c["state"] == "gerado"]
    tl = sounddesign.timeline(result, read_json(d / "selections.json", {}), scenes_of(d, result))
    rpp = to_reaper(result, read_json(d / "selections.json", {}), meta["audio_file"], meta["title"],
                    sound=repositioned(clips, tl), scenes=tl["scenes"])
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        z.writestr(f"{slug(meta['title'])}-estrutura-plus.rpp", rpp)
        for c in clips:
            z.write(d / "sd" / f"{c['id']}.mp3", f"sd/{c['id']}.mp3")
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{slug(meta["title"])}-estrutura-plus.zip"'})


@app.delete("/api/episodes/{eid}")
def delete_episode(eid: str):
    """Apaga só o que é pesado e se refaz: a gravação, os sons e músicas gerados e a montagem. O guião, as indicações e a revisão
    (notas e áudios das versões) guardam-se sempre, no sítio: o episódio volta a ser só guião e pode receber outra gravação."""
    d = ep_dir(eid)
    if struct_busy(d) or maestro_busy(d) or d.name in _aaf_live:
        raise HTTPException(409, "Há sons, músicas ou um AAF a serem preparados neste episódio. Espera que acabem.")
    meta = read_json(d / "meta.json", {}) or {}
    for n in ("sd", "maestro", "export", "work"):
        shutil.rmtree(d / n, ignore_errors=True)
    if meta.get("audio_file"):
        (d / meta["audio_file"]).unlink(missing_ok=True)
        meta.pop("audio_file", None)
        write_json(d / "meta.json", meta)
    # result.json e selections.json ficam: são pequenos e a Revisão vai lá buscar o guião, as cenas e as horas
    for f in ("state.json", "export.json", "maestro.json", "structure.json", "verify.json"):
        (d / f).unlink(missing_ok=True)
    set_state(d, status="só guião", message="")
    return {"ok": True}


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html", headers={"Cache-Control": "no-cache"})
