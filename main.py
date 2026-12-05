"""
Kitobxon — PDF kitobni o'zbek tilida ovoz chiqarib o'qib beruvchi dastur.
Bitta fayl: FastAPI backend + ichiga joylangan veb-sahifa.

Ishga tushirish:
    pip install -r requirements.txt
    uvicorn main:app --host 0.0.0.0 --port 8000

Sozlamalar (muhit o'zgaruvchilari, hammasi ixtiyoriy):
    TRANSLATOR       google | llm  (standart: google — bepul, kalitsiz Google Translate)
    LLM_PROVIDER     gemini | groq | openrouter | cerebras | none  (standart: gemini)
                     LLM «Fikr va savollar» uchun va Google ishlamaganda zaxira tarjimon sifatida ishlatiladi
    GEMINI_API_KEY   https://aistudio.google.com yoki Google Cloud kaliti (bepul)
    GEMINI_MODEL     standart: gemini-3.5-flash-lite (bepul)
    LLM_API_KEY      Groq / OpenRouter / Cerebras kaliti
    LLM_MODEL        standart: openai/gpt-oss-120b
    GOOGLE_FALLBACK  true — TRANSLATOR=llm bo'lib, LLM ishlamasa Google Translate
    JWT_SECRET       tokenlarni imzolash kaliti (kamida 32 belgi). Bo'lmasa bazada avtomatik yaratiladi
    JWT_DAYS         foydalanuvchi tokeni muddati, kun (standart: 30)
    ADMIN_TOKEN_HOURS  admin tokeni muddati, soat (standart: 12)
    REGISTER_PER_HOUR  butun server bo'yicha soatiga yangi hisoblar chegarasi (standart: 100)
    MAX_AUDIO_CACHE_MB audio kesh chegarasi (standart: 300)
    DATA_DIR         ma'lumotlar papkasi (standart: data)
    REVIEW_MAX_CHARS tahlil uchun matn hajmi (standart: 25000)
    DEMO_MODE        true — internetsiz sinov
    DATABASE_URL     Postgres manzili (Neon). Bo'lmasa — SQLite (server qayta ishga tushsa o'chadi)
    ADMIN_LOGIN, ADMIN_PASSWORD, ADMIN_KEY — admin paneliga kirish (faqat Render sozlamalarida saqlang!)

    TTS_PROVIDER     gemini | neuronai | edge (standart: GEMINI_API_KEY bo'lsa gemini)
    GEMINI_TTS_MODEL vergul bilan ro'yxat; standart: gemini-3.8-flash-tts,gemini-3.1-flash-tts-preview,gemini-2.5-flash-preview-tts
    GEMINI_TTS_VOICE_F / GEMINI_TTS_VOICE_M  standart: Sulafat (ayol), Sadaltager (erkak).
                     O'z ovozingiz: AI Studio -> Generate speech -> Voice replication'da yaratilgan voice_... ID ni yozing
    GEMINI_TTS_STYLE ovoz ohangi (standart: iliq, tabiiy audiokitob hikoyachisi)
    NEURONAI_API_KEY NeuronAI (my.neuronai.uz) kaliti — jonli o'zbekcha ovoz
    NEURONAI_QUALITY standart: standard

Ovoz: Gemini TTS (inson ovozidek, his-tuyg'u bilan) -> NeuronAI (kalit bo'lsa) -> Microsoft Edge (bepul, Madina/Sardor).
Birinchisi ishlamasa yoki limiti tugasa, o'qish to'xtamaydi — keyingisiga avtomatik o'tiladi.
"""

import asyncio
import base64
import contextlib
import hashlib
import hmac
import secrets
import sys
import json
import logging
import os
import re
import threading
import time
import unicodedata
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, suppress
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
from fastapi import Depends, FastAPI, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import (JSON, Boolean, DateTime, ForeignKey, Integer, String, Text, UniqueConstraint,
                        create_engine, delete, event, select)
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

log = logging.getLogger("kitobxon")
logging.basicConfig(level=logging.INFO)

# =====================================================================  SOZLAMALAR


def env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def env_bool(name: str, default: bool) -> bool:
    v = env(name)
    return default if not v else v.lower() in ("1", "true", "yes", "on")


def env_int(name: str, default: int, maximum: int = 10**9) -> int:
    """Noto'g'ri qiymat serverni to'xtatib qo'ymaydi — standart qiymat olinadi."""
    try:
        return min(maximum, max(1, int(env(name) or default)))
    except ValueError:
        log.error("%s butun son bo'lishi kerak. Standart qiymat (%s) ishlatiladi.", name, default)
        return default


# .env fayli bo'lsa, o'qib olamiz (python-dotenv shart emas)
if Path(".env").exists():
    for line in Path(".env").read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

LLM_PROVIDER = env("LLM_PROVIDER", "gemini").lower()
GEMINI_API_KEY = env("GEMINI_API_KEY")
GEMINI_MODEL = env("GEMINI_MODEL", "gemini-3.5-flash-lite")
LLM_API_KEY = env("LLM_API_KEY")
LLM_MODEL = env("LLM_MODEL", "openai/gpt-oss-120b")
GOOGLE_FALLBACK = env_bool("GOOGLE_FALLBACK", True)
DEMO_MODE = env_bool("DEMO_MODE", False)
REVIEW_MAX_CHARS = env_int("REVIEW_MAX_CHARS", 25000)
MAX_UPLOAD_MB = env_int("MAX_UPLOAD_MB", 60)
TRANSLATOR = "llm" if env("TRANSLATOR").lower() == "llm" else "google"
GOOGLE_TIMEOUT = 20.0
JWT_DAYS = env_int("JWT_DAYS", 30, maximum=3650)
ADMIN_TOKEN_HOURS = env_int("ADMIN_TOKEN_HOURS", 12, maximum=720)
REGISTER_PER_HOUR = env_int("REGISTER_PER_HOUR", 100)
MAX_AUDIO_CACHE_MB = env_int("MAX_AUDIO_CACHE_MB", 300)
# Neon "psql 'postgresql://...'" ko'rinishida nusxalansa ham to'g'ri manzilni ajratib olamiz
_db = re.search(r"postgres(?:ql)?://[^\s'\"]+", env("DATABASE_URL"))
DATABASE_URL = _db.group(0) if _db else ""
if env("DATABASE_URL") and not DATABASE_URL:
    log.error("DATABASE_URL noto'g'ri: postgresql:// bilan boshlanishi kerak. Vaqtincha SQLite ishlatiladi.")
ADMIN_LOGIN = env("ADMIN_LOGIN").lower()
ADMIN_PASSWORD = env("ADMIN_PASSWORD")
ADMIN_KEY = env("ADMIN_KEY")
NEURONAI_API_KEY = env("NEURONAI_API_KEY")
NEURONAI_QUALITY = env("NEURONAI_QUALITY", "standard")
TTS_PROVIDER = env("TTS_PROVIDER", "gemini" if GEMINI_API_KEY else "neuronai" if NEURONAI_API_KEY else "edge").lower()
USE_GEMINI_TTS = TTS_PROVIDER == "gemini" and bool(GEMINI_API_KEY)
USE_NEURON = bool(NEURONAI_API_KEY) and TTS_PROVIDER in ("neuronai", "gemini")  # gemini'dan keyin zaxira
GEMINI_TTS_MODELS = [m.strip() for m in env("GEMINI_TTS_MODEL", "gemini-3.8-flash-tts,gemini-3.1-flash-tts-preview,"
                                             "gemini-2.5-flash-preview-tts").split(",") if m.strip()]
GEMINI_TTS_VOICES = (env("GEMINI_TTS_VOICE_F", "Sulafat"), env("GEMINI_TTS_VOICE_M", "Sadaltager"))
GEMINI_FAST_WAIT = float(env("GEMINI_FAST_WAIT", "4"))  # birinchi gap Gemini'ni shuncha soniya kutadi, keyin Edge
GEMINI_TTS_STYLE = env("GEMINI_TTS_STYLE", "warm, natural audiobook narrator; calm, clear and expressive, unhurried pace")

DATA_DIR = Path(env("DATA_DIR", "data"))
PDF_DIR, AUDIO_DIR = DATA_DIR / "pdf", DATA_DIR / "audio"
for d in (DATA_DIR, PDF_DIR, AUDIO_DIR):
    d.mkdir(parents=True, exist_ok=True)


class AppError(Exception):
    """Foydalanuvchiga tushunarli xabar bilan qaytariladigan xato."""

    def __init__(self, code: str, detail: str, status: int = 400):
        self.code, self.detail, self.status = code, detail, status


# =====================================================================  MA'LUMOTLAR BAZASI

if DATABASE_URL:
    # Neon / boshqa Postgres — ma'lumotlar doimiy saqlanadi
    engine = create_engine(re.sub(r"^postgres(ql)?://", "postgresql+psycopg://", DATABASE_URL),
                           pool_pre_ping=True, pool_recycle=240, pool_size=5, max_overflow=5,
                           connect_args={"connect_timeout": 15})
else:
    engine = create_engine(f"sqlite:///{DATA_DIR / 'kitobxon.db'}", connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def _pragmas(conn, _):
        cur = conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.execute("PRAGMA journal_mode=WAL")
        cur.close()


SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "kx_users"
    id: Mapped[int] = mapped_column(primary_key=True)
    first_name: Mapped[str] = mapped_column(String(60))
    last_name: Mapped[str] = mapped_column(String(60))
    phone: Mapped[str] = mapped_column(String(30))
    login: Mapped[str] = mapped_column(String(60), unique=True, index=True)
    pw_hash: Mapped[str] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    last_login: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class AuthToken(Base):
    """Kirish tokeni: foydalanuvchi yoki admin."""
    __tablename__ = "kx_tokens"
    token: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("kx_users.id", ondelete="CASCADE"), nullable=True, index=True)
    is_admin: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Book(Base):
    __tablename__ = "kx_books"
    __table_args__ = (UniqueConstraint("user_id", "file_hash"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("kx_users.id", ondelete="CASCADE"), index=True)
    title: Mapped[str] = mapped_column(String(300))
    file_name: Mapped[str] = mapped_column(String(300))
    file_hash: Mapped[str] = mapped_column(String(64), index=True)
    pages: Mapped[int] = mapped_column(Integer)
    seg_count: Mapped[int] = mapped_column(Integer)
    src_lang: Mapped[str] = mapped_column(String(10), default="")
    src_name: Mapped[str] = mapped_column(String(60), default="")
    pos_seg: Mapped[int] = mapped_column(Integer, default=0)
    pos_sent: Mapped[int] = mapped_column(Integer, default=0)
    finished: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    segments: Mapped[list["Segment"]] = relationship(cascade="all, delete-orphan", passive_deletes=True)
    translations: Mapped[list["Translation"]] = relationship(cascade="all, delete-orphan", passive_deletes=True)
    reviews: Mapped[list["Review"]] = relationship(cascade="all, delete-orphan", passive_deletes=True)


class Segment(Base):
    """Kitob matnining ~800 belgilik bo'lagi."""
    __tablename__ = "kx_segments"
    __table_args__ = (UniqueConstraint("book_id", "idx"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    book_id: Mapped[int] = mapped_column(ForeignKey("kx_books.id", ondelete="CASCADE"), index=True)
    idx: Mapped[int] = mapped_column(Integer)
    page: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)


class Translation(Base):
    __tablename__ = "kx_translations"
    __table_args__ = (UniqueConstraint("book_id", "idx", "lang"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    book_id: Mapped[int] = mapped_column(ForeignKey("kx_books.id", ondelete="CASCADE"), index=True)
    idx: Mapped[int] = mapped_column(Integer)
    lang: Mapped[str] = mapped_column(String(10))
    sentences: Mapped[list] = mapped_column(JSON)


class Review(Base):
    __tablename__ = "kx_reviews"
    __table_args__ = (UniqueConstraint("book_id", "lang"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    book_id: Mapped[int] = mapped_column(ForeignKey("kx_books.id", ondelete="CASCADE"), index=True)
    lang: Mapped[str] = mapped_column(String(10), default="uz")
    data: Mapped[dict] = mapped_column(JSON)
    upto: Mapped[int] = mapped_column(Integer)
    partial: Mapped[bool] = mapped_column(Boolean)
    answers: Mapped[dict] = mapped_column(JSON, default=dict)


class Setting(Base):
    """Server sozlamalari (yangi jadval — mavjud jadvallar o'zgarmaydi)."""
    __tablename__ = "kx_settings"
    name: Mapped[str] = mapped_column(String(40), primary_key=True)
    value: Mapped[str] = mapped_column(String(200))


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# =====================================================================  HISOBLAR (LOGIN / PAROL)

def hash_password(pw: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", pw.encode(), salt, 200_000)
    return f"pbkdf2${salt.hex()}${dk.hex()}"


def check_password(pw: str, stored: str) -> bool:
    try:
        _, salt, digest = stored.split("$")
        dk = hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(salt), 200_000)
        return hmac.compare_digest(dk.hex(), digest)
    except ValueError:
        return False


def same(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode(), b.encode())


_hits: dict[str, list[float]] = {}
_hits_lock = threading.Lock()
TOO_MANY_LOGINS = "Juda ko'p noto'g'ri urinish. 10 daqiqadan keyin qayta urinib ko'ring."


def client_ip(request: Request) -> str:
    # X-Forwarded-For ni mijoz soxtalashtirishi mumkin, shuning uchun login bo'yicha ham cheklov bor
    return request.headers.get("x-forwarded-for", request.client.host if request.client else "?").split(",")[0].strip()[:64]


def take_attempt(rules: list[tuple[str, int]], window: int, message: str) -> float:
    """Urinishni oldindan band qiladi (parallel so'rovlar chegaradan o'tib ketmaydi). Chegara to'lsa — 429."""
    now = time.time()
    with _hits_lock:
        if len(_hits) > 20_000:  # xotira to'lib ketmasin: avval eski IP yozuvlari o'chiriladi
            victims = sorted(_hits, key=lambda k: (not k.startswith("ip:"), max(_hits[k], default=0)))
            for k in victims[:10_000]:
                del _hits[k]
        for key, limit in rules:
            _hits[key] = [t for t in _hits.get(key, []) if now - t < window]
            if len(_hits[key]) >= limit:
                raise AppError("too_many", message, 429)
        for key, _ in rules:
            _hits[key].append(now)
    return now


def release_attempt(keys: list[str], stamp: float) -> None:
    with _hits_lock:
        for key in keys:
            if stamp in _hits.get(key, []):
                _hits[key].remove(stamp)


# ---------- JWT (HS256) — standart kutubxona bilan, yangi paket o'rnatish shart emas ----------

def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64_json(part: str):
    return json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))


def jwt_encode(claims: dict, secret: bytes) -> str:
    head = _b64(b'{"alg":"HS256","typ":"JWT"}')
    body = _b64(json.dumps(claims, separators=(",", ":")).encode())
    sig = _b64(hmac.new(secret, f"{head}.{body}".encode(), hashlib.sha256).digest())
    return f"{head}.{body}.{sig}"


def jwt_decode(token: str, secret: bytes) -> dict | None:
    """Imzo va muddat to'g'ri bo'lsa — claims, aks holda None."""
    if not token or len(token) > 2048:
        return None
    try:
        head, body, sig = token.split(".")
        expected = _b64(hmac.new(secret, f"{head}.{body}".encode("ascii"), hashlib.sha256).digest())
        if not hmac.compare_digest(expected.encode(), sig.encode("ascii")):
            return None
        if _unb64_json(head).get("alg") != "HS256":
            return None
        claims = _unb64_json(body)
        return claims if int(claims["exp"]) > time.time() else None
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
        return None


def load_jwt_secret() -> bytes:
    """JWT_SECRET berilsa — shu; aks holda bazada bir marta yaratiladi va keyingi ishga tushishlarda qayta o'qiladi."""
    given = env("JWT_SECRET")
    if len(given) >= 32:
        return given.encode()
    if given:
        log.error("JWT_SECRET juda qisqa (kamida 32 belgi kerak). Bazadagi avtomatik kalit ishlatiladi.")
    with SessionLocal() as db:
        if db.get(Setting, "jwt_secret") is None:
            db.add(Setting(name="jwt_secret", value=secrets.token_hex(32)))
            try:
                db.commit()
            except IntegrityError:  # boshqa jarayon avvalroq yaratgan
                db.rollback()
        return db.get(Setting, "jwt_secret").value.encode()


def new_token(db: Session, secret: bytes, user_id: int | None = None, is_admin: bool = False) -> str:
    """JWT beradi. Uning jti qiymati bazada saqlanadi — «Chiqish» tokenni darhol bekor qiladi."""
    now, jti = int(time.time()), secrets.token_urlsafe(32)
    ttl = ADMIN_TOKEN_HOURS * 3600 if is_admin else JWT_DAYS * 86400
    longest = max(timedelta(days=JWT_DAYS), timedelta(hours=ADMIN_TOKEN_HOURS))
    db.execute(delete(AuthToken).where(AuthToken.created_at < utcnow() - longest)
               .execution_options(synchronize_session=False))  # muddati o'tganlarni tozalash
    db.add(AuthToken(token=jti, user_id=user_id, is_admin=is_admin))
    db.commit()
    return jwt_encode({"sub": "admin" if is_admin else str(user_id), "role": "admin" if is_admin else "user",
                       "jti": jti, "iat": now, "exp": now + ttl}, secret)


def bearer(request: Request) -> str:
    h = request.headers.get("authorization", "")
    return h[7:].strip() if h.lower().startswith("bearer ") else ""


def auth_row(request: Request, db: Session) -> AuthToken | None:
    """So'rovdagi JWT tekshiriladi: imzo, muddat, bekor qilinmaganligi va roli."""
    claims = jwt_decode(bearer(request), request.app.state.jwt_secret)
    if claims is None:
        return None
    row = db.get(AuthToken, str(claims.get("jti", "")))
    if row is None:
        return None
    role, sub = ("admin", "admin") if row.is_admin else ("user", str(row.user_id))
    return row if claims.get("role") == role and claims.get("sub") == sub else None


def current_user(request: Request, db: Session = Depends(get_db)) -> "User":
    row = auth_row(request, db)
    user = db.get(User, row.user_id) if row and row.user_id else None
    db.commit()  # baza ulanishini darhol bo'shatamiz
    if user is None:
        raise AppError("auth", "Iltimos, hisobingizga kiring.", 401)
    return user


def require_admin(request: Request, db: Session = Depends(get_db)) -> None:
    row = auth_row(request, db)
    db.commit()
    if row is None or not row.is_admin:
        raise AppError("auth", "Admin sifatida kiring.", 401)


def get_book(book_id: int, user: "User" = Depends(current_user), db: Session = Depends(get_db)) -> Book:
    book = db.get(Book, book_id)
    db.commit()
    if book is None or book.user_id != user.id:
        raise AppError("not_found", "Kitob topilmadi.", 404)
    return book


# =====================================================================  MATN BILAN ISHLASH

# Gap tugashi: tinish belgisidan keyin bo'sh joy yoki matn oxiri (3.14 va www.example.com bo'linmaydi),
# yoxud PDFda bo'sh joy tushib qolgan holat: "tugadi.Keyin"
_SENT_END_RE = re.compile(r"(?<![.!?…])[.!?…]+[\"»”’')\]]*(?=\s|$)|(?<=[a-zа-яёўқғҳʻ]{2})[.!?…]+(?=[A-ZА-ЯЁЎҚҒҲ][a-zа-яёўқғҳʻ])")
# Ismning bosh harfi gapni tugatmaydi: "A. Qodiriy", "Sh. Rashidov", "Oʻ. Hoshimov"
_INITIAL_RE = re.compile(r"(?<!\w)(?:Sh|Ch|[OG][ʻ'‘’`]|[A-ZА-ЯЁЎҚҒҲ])\Z")
_END_RE = re.compile(r"[.!?…\"»”’')\]]$")
_PAGE_NUM_RE = re.compile(r"^[-–—\s]*\d{1,4}[-–—\s]*$")


def split_sentences(text: str) -> list[str]:
    parts, start = [], 0
    for m in _SENT_END_RE.finditer(text):
        if m.group() == "." and _INITIAL_RE.search(text, max(0, m.start() - 3), m.start()):
            continue
        parts.append(text[start:m.end()])
        start = m.end()
    parts.append(text[start:])
    out, lead = [], ""
    for p in filter(None, (x.strip() for x in parts)):
        if re.search(r"\w", p):
            out.append(f"{lead} {p}".strip())
            lead = ""
        elif out:  # yolg'iz tinish belgisi alohida gap bo'lmaydi (ovozga aylantirib bo'lmaydi)
            out[-1] += f" {p}"
        else:
            lead = f"{lead} {p}".strip()
    return out


def split_long(sentence: str, max_len: int = 240) -> list[str]:
    if len(sentence) <= max_len:
        return [sentence]
    out, cur = [], ""
    for w in re.split(r"(?<=[,;:])\s+|\s+", sentence):
        if cur and len(cur) + 1 + len(w) > max_len:
            out.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}" if cur else w
    return out + ([cur] if cur else [])


def to_sentences(text: str) -> list[str]:
    return [p for s in split_sentences(text) for p in split_long(s)]


_WORD = r"[^\W_](?:[^\W_]|['‘’`])*"
_WORDS_RE = re.compile(rf"{_WORD}(?:-{_WORD})*")
_HYPHEN_BREAK_RE = re.compile(rf"(?<![^\W_])(?<![^\W_]['‘’`])({_WORD})-\n({_WORD})")
# Doim chiziqcha bilan yoziladigan ko'p uchraydigan juft so'zlar
_PAIRS = frozenset("asta-sekin ota-ona aka-uka opa-singil bola-chaqa kecha-kunduz yaxshi-yomon katta-kichik "
                   "uy-joy kiyim-kechak oziq-ovqat ora-sira baxt-saodat qozon-tovoq".split())


def _join_hyphen(m: re.Match, vocab: set[str]) -> str:
    """Qator oxiridagi chiziqcha: so'z ko'chirilganmi (qo'shamiz) yoki haqiqiy defismi (saqlaymiz)."""
    left, right = m.group(1), m.group(2)
    kept, joined = f"{left}-{right}", left + right
    if left[-1].isdigit() or right[0].isdigit() or kept.lower() in vocab:
        return kept
    if joined.lower() in vocab:
        return joined
    if kept.lower() in _PAIRS or (len(left) >= 3 and left.lower() == right.lower()):
        return kept
    if right[0].isupper() and not right.isupper():
        return kept
    return joined


def page_vocab(raw_pages: list[str]) -> set[str]:
    """Kitobda qator o'rtasida uchragan so'zlar — defis haqida qaror qilishga yordam beradi."""
    return {w.lower() for raw in raw_pages for w in _WORDS_RE.findall(_HYPHEN_BREAK_RE.sub(" ", raw))}


def clean_page(raw: str, vocab: set[str] = frozenset()) -> str:
    lines = [ln.strip() for ln in raw.splitlines()]
    text = "\n".join(ln for ln in lines if ln and not _PAGE_NUM_RE.match(ln))
    text = re.sub("­\n?", "", text)  # yumshoq ko'chirish belgisi
    text = _HYPHEN_BREAK_RE.sub(lambda m: _join_hyphen(m, vocab), text)
    return re.sub(r"\s{2,}", " ", re.sub(r"\s*\n\s*", " ", text)).strip()


def build_segments(pages: list[str]) -> list[tuple[int, str]]:
    """Sahifalardan (sahifa, bo'lak) ro'yxati. Tugamagan gap keyingi sahifaga o'tadi."""
    segs, carry = [], ""
    for no, text in enumerate(pages, 1):
        sents = split_sentences(f"{carry} {text}".strip())
        carry = ""
        if sents and not _END_RE.search(sents[-1]) and no < len(pages):
            carry = sents.pop()
        cur = ""
        for s in sents:
            for part in split_long(s, 700):
                if cur and len(cur) + 1 + len(part) > 800:
                    segs.append((no, cur))
                    cur = part
                else:
                    cur = f"{cur} {part}" if cur else part
        if cur:
            segs.append((no, cur))
    if carry:
        segs.append((len(pages), carry))
    return segs


def extract_pdf(path: Path, fallback_title: str) -> tuple[str, int, list[tuple[int, str]]]:
    import pymupdf

    try:
        doc = pymupdf.open(path)
    except Exception as exc:
        raise AppError("bad_pdf", "PDF faylni ochib bo'lmadi. Fayl buzilgan bo'lishi mumkin.") from exc
    with doc:
        if doc.needs_pass:
            raise AppError("encrypted", "PDF parol bilan himoyalangan.")
        title = (doc.metadata or {}).get("title", "").strip()
        if len(title) < 3 or any(w in title.lower() for w in ("untitled", "microsoft", ".doc")):
            title = fallback_title
        raw = [p.get_text("text") for p in doc]
        vocab = page_vocab(raw)
        pages = [clean_page(r, vocab) for r in raw]
    if sum(len(p) for p in pages) < 300:
        raise AppError("scanned", "Bu PDF rasm ko'rinishida (skaner qilingan), unda matn yo'q. Matnli PDF yuklang.", 422)
    return title[:300], len(pages), build_segments(pages)


# =====================================================================  O'ZBEK TILI: ANIQLASH VA KIRILL -> LOTIN

_UZ_LATIN_WORDS = {"va", "bilan", "uchun", "edi", "ham", "emas", "deb", "lekin", "yoki", "uning", "ekan",
                   "menga", "ular", "qildi", "dedi", "kerak", "hamma", "keyin", "shunday", "bor", "yoʻq", "boʻlib",
                   "nima", "qanday", "endi", "yana", "juda", "katta", "kichik", "yaxshi", "ekan", "bilmayman"}
_UZ_CYR_WORDS = {"ва", "билан", "учун", "бу", "эди", "ҳам", "эмас", "деб", "бир", "лекин", "ёки", "унинг",
                 "менга", "сен", "биз", "сиз", "улар", "қилди", "деди", "керак", "ҳамма", "кейин", "шундай",
                 "нима", "қандай", "энди", "яна", "жуда", "катта", "яхши", "экан"}


def detect_uzbek(text: str) -> str | None:
    """Matn o'zbekcha bo'lsa: "latn" yoki "cyrl", aks holda None."""
    t = text[:6000]
    cyr = sum(1 for c in t if "Ѐ" <= c <= "ӿ")
    lat = sum(1 for c in t if c.isascii() and c.isalpha())
    if cyr > lat:
        # ў, қ, ғ, ҳ — o'zbek kirilining belgilari; tojik/qozoq harflari bo'lsa — o'zbekcha emas
        uz_marks = sum(t.count(c) for c in "ўЎқҚғҒҳҲ")
        other = sum(t.count(c) for c in "ҷҶӣӢәӘөӨұҰүҮіІңҢ")
        words = re.findall(r"[а-яёўқғҳ]+", t.lower())
        hits = sum(1 for w in words if w in _UZ_CYR_WORDS)
        if other * 3 < uz_marks and (uz_marks >= 3 or (words and hits / len(words) > 0.06)):
            return "cyrl"
        return None
    words = re.findall(r"[a-zʻʼ'‘’`]+", t.lower())
    if not words:
        return None
    # turk, nemis va boshqa lotin yozuvli tillarning harflari — o'zbekcha emas
    if sum(t.count(c) for c in "çşğıöüÇŞĞİÖÜäßéèàñ") > len(words) * 0.03:
        return None
    hits = sum(1 for w in words if w in _UZ_LATIN_WORDS)
    marks = len(re.findall(r"[og][ʻ'‘’`]", t.lower()))
    if hits / len(words) > 0.05 or (marks >= 5 and hits / len(words) > 0.02):
        return "latn"
    return None


_CYR2LAT = {"а": "a", "б": "b", "в": "v", "г": "g", "ғ": "gʻ", "д": "d", "ё": "yo", "ж": "j", "з": "z", "и": "i",
            "й": "y", "к": "k", "қ": "q", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s",
            "т": "t", "у": "u", "ў": "oʻ", "ф": "f", "х": "x", "ҳ": "h", "ч": "ch", "ш": "sh", "щ": "sh",
            "ъ": "ʼ", "ь": "", "ы": "i", "э": "e", "ю": "yu", "я": "ya"}
_VOWELS = set("аеёиоуўэюяaeiou")


def cyr_to_latin(text: str) -> str:
    """O'zbek kirill yozuvini rasmiy lotin yozuviga o'giradi."""
    out = []
    for i, ch in enumerate(text):
        low = ch.lower()
        prev = text[i - 1].lower() if i else " "
        nxt = text[i + 1] if i + 1 < len(text) else " "
        if low == "е":
            lat = "ye" if (not prev.isalpha() or prev in _VOWELS or prev in "ъь") else "e"
        elif low == "ц":
            lat = "ts" if prev in _VOWELS else "s"
        elif low == "ъ":  # "объект" -> obyekt, "мўъжиза" -> moʻjiza; lekin "санъат" -> sanʼat
            lat = "" if prev == "ў" or (nxt.lower() in "еёюя" and prev not in _VOWELS) else "ʼ"
        elif low == "ь":  # "бульон" -> bulyon; boshqa joyda yozilmaydi
            lat = "y" if nxt.lower() in "ои" else ""
        elif low in _CYR2LAT:
            lat = _CYR2LAT[low]
        else:
            out.append(ch)
            continue
        if ch != low and lat:  # bosh harf
            lat = lat.upper() if (nxt.isupper() and len(lat) > 1) else lat[0].upper() + lat[1:]
        out.append(lat)
    return "".join(out)


def normalize_uz_speech(text: str) -> str:
    """Ovoz uchun: kirill -> lotin, oʻ/gʻ va tutuq belgisini rasmiy shaklga keltirish."""
    if re.search(r"[Ѐ-ӿ]", text):
        text = cyr_to_latin(text)
    text = re.sub(r"([OoGg])[ʻ'‘’`´]", lambda m: m.group(1) + "ʻ", text)
    return re.sub(r"(?<=\w)['’`´](?=\w)", "ʼ", text)


_TR_LETTERS = set("çşğıöüÇŞĞİÖÜ")


def looks_turkish(text: str) -> bool:
    letters = [c for c in text[:4000] if c.isalpha()]
    return bool(letters) and sum(c in _TR_LETTERS for c in letters) / len(letters) > 0.01


def fix_src(src: str, text: str) -> str:
    """Til aniqlagichlar (langdetect, LLM) o'zbekcha lotin matnni ko'pincha "turkcha" deb adashtiradi.
    Shunda "Türkçe" tanlanganda tarjima qilinmay, o'zbekcha matn turkcha ovozda o'qilardi."""
    if src == "uz" or detect_uzbek(text):
        return "uz"
    if src in ("tr", "az", "tk") and not looks_turkish(text):
        letters = [c for c in text[:4000].lower() if c.isalpha()]
        uzbekish = sum(c in "qx" for c in letters) + len(re.findall(r"[og][ʻ'‘’`]", text.lower()))
        if letters and uzbekish / len(letters) > 0.006:
            return "uz"  # ç ş ğ ı ö ü yo'q, o'zbekcha q / x / oʻ bor
    return src


class KeyedLocks:
    """Bir xil ish bir vaqtda ikki marta bajarilmasligi uchun."""

    def __init__(self):
        # ishlatilmay qolgan qulflar o'zi o'chadi — xotira to'lib bormaydi
        self._locks: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()

    def __call__(self, key: str) -> asyncio.Lock:
        lock = self._locks.get(key)
        if lock is None:
            lock = self._locks[key] = asyncio.Lock()
        return lock


# =====================================================================  TARJIMA VA TAHLIL

LANG_NAMES = {"uz": "Uzbek (Latin script, modern literary standard)", "ru": "Russian", "en": "English", "tr": "Turkish"}
LANG_UZ = {"en": "Ingliz tili", "ru": "Rus tili", "uz": "O‘zbek tili", "tr": "Turk tili", "de": "Nemis tili",
           "fr": "Fransuz tili", "es": "Ispan tili", "ar": "Arab tili", "fa": "Fors tili", "kk": "Qozoq tili",
           "tg": "Tojik tili", "zh-cn": "Xitoy tili", "ja": "Yapon tili", "ko": "Koreys tili", "uk": "Ukrain tili"}

TRANSLATE_PROMPT = """You are the translator of an audiobook. Translate the PASSAGE into {lang} so it reads smoothly and naturally aloud, like a professional narrator reading a published translation. Keep the meaning, tone, names and dialogue. Silently repair PDF artifacts (broken words, running headers, stray page numbers, footnote marks). No notes or comments.{extra}
Return JSON only: {{"src": "ISO 639-1 code of the passage's language", "srcName": "that language's name in Uzbek, e.g. Ingliz tili", "s": ["sentence 1", "sentence 2", ...]}} — the translation split into sentences, each under 240 characters.

{hint}
PREVIOUS CONTEXT (do not translate): {prev}

PASSAGE:
{text}

REMEMBER: every sentence in "s" must be written in {lang} only. Never return the passage in its original language."""

REVIEW_PROMPT = """You are a thoughtful literature teacher. Below are {scope} the book "{title}". Write everything in Uzbek (Latin script), warm and clear.
Return JSON only:
{{"xulosa": "short summary, 1-2 paragraphs", "fikr": "honest opinion: strengths, weaknesses, who should read it, 1 paragraph", "goyalar": ["5 key ideas or lessons"], "savollar": [8 items {{"q": "multiple-choice question testing understanding", "v": ["4 options"], "t": index of the correct option 0-3, "izoh": "one-sentence explanation"}}], "muhokama": ["4 open questions to discuss"]}}
{guard}

BOOK TEXT:
{text}"""


def _cyr_share(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return sum("\u0400" <= c <= "\u04ff" for c in letters) / len(letters) if letters else 0.0


def translation_ok(src_text: str, sents: list[str], lang: str) -> bool:
    """Tarjima haqiqatan bajarilganmi? Google bloklansa yoki LLM adashsa, asl matnni o'zini qaytaradi —
    shunda masalan ruscha matn o'zbek ovozida "Eto bila..." deb buzilib o'qilardi."""
    out = " ".join(sents)
    if len([c for c in out if c.isalpha()]) < 25:
        return True
    cyr = _cyr_share(out)
    if lang == "ru" and cyr < 0.5:
        return False
    if lang in ("uz", "en", "tr") and cyr > 0.3:
        return False
    a, b = set(re.findall(r"\w{4,}", src_text.lower()[:3000])), set(re.findall(r"\w{4,}", out.lower()[:3000]))
    if len(a) >= 6 and len(b) >= 6 and len(a & b) / min(len(a), len(b)) > 0.6:
        return False  # deyarli bir xil so'zlar — tarjima qilinmagan
    return True


class LLMUnavailable(Exception):
    """LLM vaqtincha ishlamayapti — zaxira tarjimonga o'tamiz."""


def extract_json(text: str) -> dict:
    m = re.search(r"\{[\s\S]*\}", text or "")
    if not m:
        raise LLMUnavailable("JSON topilmadi")
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError as exc:
        raise LLMUnavailable("JSON buzuq") from exc


_google_pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="gtr")


class Translator:
    OPENAI_URLS = {"groq": "https://api.groq.com/openai/v1", "openrouter": "https://openrouter.ai/api/v1",
                   "cerebras": "https://api.cerebras.ai/v1"}

    def __init__(self):
        self.http = httpx.AsyncClient(timeout=httpx.Timeout(45.0, connect=10.0))
        self.paused_until = 0.0
        self.google_paused_until = 0.0  # Google bloklasa, har bo'lakda 20 soniya kutmaslik uchun
        self.gemini_thinking = True  # "thinkingLevel: low" — tezroq javob; model bilmasa o'chiramiz
        if LLM_PROVIDER == "gemini" and GEMINI_API_KEY:
            self.llm = "gemini"
        elif LLM_PROVIDER in self.OPENAI_URLS and LLM_API_KEY:
            self.llm = LLM_PROVIDER
        else:
            self.llm = None

    async def ask_json(self, prompt: str, max_tokens: int, timeout: float = 45.0) -> dict:
        """LLMdan JSON javob. Tez ishlamasa — LLMUnavailable."""
        for attempt in range(3):
            t0 = time.monotonic()
            try:
                if self.llm == "gemini":
                    cfg = {"responseMimeType": "application/json", "maxOutputTokens": max_tokens, "temperature": 0.3}
                    if self.gemini_thinking:
                        cfg["thinkingConfig"] = {"thinkingLevel": "low"}
                    r = await self.http.post(
                        f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent",
                        headers={"x-goog-api-key": GEMINI_API_KEY}, timeout=timeout,
                        json={"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": cfg})
                else:
                    r = await self.http.post(
                        f"{self.OPENAI_URLS[self.llm]}/chat/completions",
                        headers={"Authorization": f"Bearer {LLM_API_KEY}"}, timeout=timeout,
                        json={"model": LLM_MODEL, "messages": [{"role": "user", "content": prompt}],
                              "max_tokens": max_tokens, "temperature": 0.3})
            except httpx.HTTPError as exc:
                log.warning("%s: tarmoq xatosi %.1fs: %r", self.llm, time.monotonic() - t0, exc)
                raise LLMUnavailable(f"javob {timeout:.0f} soniyada kelmadi" if isinstance(exc, httpx.TimeoutException) else "tarmoq xatosi") from exc
            log.info("%s javobi: %s, %.1f soniya", self.llm, r.status_code, time.monotonic() - t0)
            if r.status_code == 200:
                j = r.json()
                if self.llm == "gemini":
                    parts = (j.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
                    return extract_json("".join(p.get("text", "") for p in parts if not p.get("thought")))
                return extract_json(((j.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
            if r.status_code == 400 and self.llm == "gemini" and self.gemini_thinking and "thinking" in r.text.lower():
                self.gemini_thinking = False  # bu model thinkingLevel ni bilmaydi
                continue
            if r.status_code in (401, 403) or (r.status_code == 400 and "API_KEY" in r.text):
                log.error("%s kalit xatosi: %s", self.llm, r.text[:300])
                raise AppError("bad_key", f"{self.llm} kaliti ishlamadi: {r.text[:150]}", 502)
            if r.status_code == 404:
                raise AppError("bad_model", "Model topilmadi. GEMINI_MODEL yoki LLM_MODEL ni tekshiring.", 502)
            if r.status_code in (500, 502, 503) and attempt == 0:
                await asyncio.sleep(2)
                continue
            log.warning("%s xatosi %s: %s", self.llm, r.status_code, r.text[:300])
            try:
                msg = (r.json().get("error") or {}).get("message", "")
            except Exception:
                msg = r.text
            raise LLMUnavailable(f"{r.status_code}: {msg[:160]}")
        raise LLMUnavailable("javob yo'q")

    async def translate(self, text: str, prev: str, lang: str) -> dict:
        if DEMO_MODE:
            return {"src": "en", "src_name": "Ingliz tili (demo)", "sentences": [f"[{lang}] {s}" for s in to_sentences(text)]}
        if not re.search(r"\w", text):
            return {"src": "", "src_name": "", "sentences": []}
        llm = ["llm"] if self.llm and time.monotonic() >= self.paused_until else []
        google = ["google"] if time.monotonic() >= self.google_paused_until or not llm else []
        if TRANSLATOR == "llm":
            order = llm + (google if GOOGLE_FALLBACK else [])
        else:  # standart: Google Translate, u ishlamasa — LLM (kalit bo'lsa)
            order = google + llm
        if not order:
            order = ["google"]
        error = AppError("no_translator", "Tarjimon ishlamayapti. Kalitni tekshiring.", 502)
        for name in order:
            try:
                res = await (self.llm_translate(text, prev, lang) if name == "llm" else self.google(text, lang))
                if res["src"] == lang or translation_ok(text, res["sentences"], lang):
                    return res
                log.warning("%s tarjima qilmadi (asl matn qaytdi), keyingi tarjimon sinanadi", name)
                error = AppError("translate_failed", "Tarjima qilib bo'lmadi. Birozdan keyin qayta urinib ko'ring.", 502)
                if name == "google":
                    self.google_paused_until = time.monotonic() + 300
            except LLMUnavailable as exc:
                log.warning("LLM ishlamadi, 10 daqiqa tanaffus: %s", exc)
                self.paused_until = time.monotonic() + 600
            except AppError as exc:  # noto'g'ri kalit/model ham keyingi tarjimonga o'tkazadi
                log.warning("%s tarjimasi ishlamadi: %s", name, exc.detail)
                error = exc
                if name == "llm":
                    self.paused_until = time.monotonic() + 600
                else:
                    self.google_paused_until = time.monotonic() + 300
        raise error

    async def llm_translate(self, text: str, prev: str, lang: str) -> dict:
        extra = " Use correct official Uzbek Latin spelling (oʻ, gʻ with the ʻ sign) and natural Uzbek word order." if lang == "uz" else ""
        hint = ""
        if detect_uzbek(text):
            hint = f"The passage is in Uzbek. Translate it fully from Uzbek into {LANG_NAMES[lang]}.\n"
        sents, d = [], {}
        for attempt in range(2):  # kichik model ba'zan asl tilda qayta yozib beradi — bir marta qattiqroq so'raymiz
            d = await self.ask_json(TRANSLATE_PROMPT.format(lang=LANG_NAMES[lang], extra=extra, prev=prev[-400:],
                                                            text=text, hint=hint), 8192)
            raw = d.get("s")
            sents = [p for s in raw if str(s).strip() for p in split_long(str(s).strip())] if isinstance(raw, list) else []
            if not sents:
                raise LLMUnavailable("bo'sh javob")
            if lang == "uz" and detect_uzbek(text) or translation_ok(text, sents, lang):
                break
            hint += (f"WARNING: your previous answer was NOT in {LANG_NAMES[lang]}. "
                     f"Output the translation in {LANG_NAMES[lang]} only.\n")
        src = fix_src(str(d.get("src", ""))[:5].lower(), text)
        return {"src": src, "src_name": str(d.get("srcName") or LANG_UZ.get(src, src))[:60], "sentences": sents}

    async def google(self, text: str, lang: str) -> dict:
        def detect() -> str:
            try:
                from langdetect import DetectorFactory, detect as ld
                DetectorFactory.seed = 0
                return ld(text[:1500]).lower()
            except Exception:
                return ""

        def tr() -> str:
            from deep_translator import GoogleTranslator
            return GoogleTranslator(source="auto", target=lang).translate(text[:4900]) or ""

        src = fix_src(await run_in_threadpool(detect), text)
        if src == lang:
            return {"src": src, "src_name": LANG_UZ.get(src, src), "sentences": to_sentences(text)}
        try:  # osilib qolgan so'rov foydalanuvchini cheksiz kuttirmaydi
            out = await asyncio.wait_for(asyncio.get_running_loop().run_in_executor(_google_pool, tr), GOOGLE_TIMEOUT)
        except Exception as exc:
            log.warning("Google Translate xatosi: %r", exc)
            raise AppError("translate_failed", "Tarjima qilib bo'lmadi. Birozdan keyin qayta urinib ko'ring.", 502) from exc
        sents = to_sentences(out)
        if not sents:  # asl matnni "tarjima" deb saqlab qo'ymaymiz
            raise AppError("translate_failed", "Google Translate bo'sh javob qaytardi. Qayta urinib ko'ring.", 502)
        return {"src": src, "src_name": LANG_UZ.get(src, src), "sentences": sents}

    async def review(self, title: str, text: str, partial: bool) -> dict:
        if DEMO_MODE:
            return {"xulosa": f"«{title}» mazmuni (demo).", "fikr": "Demo fikr.", "goyalar": ["G'oya"],
                    "savollar": [{"q": "Demo savol?", "v": ["To'g'ri", "B", "C", "D"], "t": 0, "izoh": "Izoh."}],
                    "muhokama": ["Siz nima deysiz?"]}
        if not self.llm:
            raise AppError("no_llm", "Fikr va savollar uchun GEMINI_API_KEY (bepul) kerak.", 400)
        try:
            return await self.ask_json(REVIEW_PROMPT.format(
                scope="the parts read so far of" if partial else "excerpts spread across", title=title,
                guard="Do not reveal or guess events beyond the read part." if partial else "", text=text), 8192, timeout=150)
        except LLMUnavailable as exc:
            raise AppError("llm_failed", f"Tahlil qilib bo'lmadi. Sabab: {exc}. Birozdan keyin qayta urinib ko'ring.", 502) from exc


# =====================================================================  OVOZ (NeuronAI yoki bepul Edge)

EDGE_VOICES = {
    "uz": ("uz-UZ-MadinaNeural", "uz-UZ-SardorNeural"),
    "ru": ("ru-RU-SvetlanaNeural", "ru-RU-DmitryNeural"),
    "en": ("en-US-JennyNeural", "en-US-GuyNeural"),
    "tr": ("tr-TR-EmelNeural", "tr-TR-AhmetNeural"),
    "de": ("de-DE-KatjaNeural", "de-DE-ConradNeural"), "fr": ("fr-FR-DeniseNeural", "fr-FR-HenriNeural"),
    "es": ("es-ES-ElviraNeural", "es-ES-AlvaroNeural"), "it": ("it-IT-ElsaNeural", "it-IT-DiegoNeural"),
    "ar": ("ar-SA-ZariyahNeural", "ar-SA-HamedNeural"), "fa": ("fa-IR-DilaraNeural", "fa-IR-FaridNeural"),
    "kk": ("kk-KZ-AigulNeural", "kk-KZ-DauletNeural"), "az": ("az-AZ-BanuNeural", "az-AZ-BabekNeural"),
    "uk": ("uk-UA-PolinaNeural", "uk-UA-OstapNeural"), "zh-cn": ("zh-CN-XiaoxiaoNeural", "zh-CN-YunxiNeural"),
    "ja": ("ja-JP-NanamiNeural", "ja-JP-KeitaNeural"), "ko": ("ko-KR-SunHiNeural", "ko-KR-InJoonNeural"),
    "multi": ("en-US-AvaMultilingualNeural", "en-US-AndrewMultilingualNeural"),
}
# NeuronAI ovozlari (ayol, erkak) — my.neuronai.uz/api/v1/tts/voices
NEURON_VOICES = {
    "uz": ("madina", "kamron"), "ru": ("olga", "ivan"), "en": ("sophia", "james"), "tr": ("zeynep", "emre"),
    "kk": ("aigerim", "yerlan"), "ky": ("begimai", "chyngyz"), "tg": ("tahmina", "bahrom"),
    "az": ("gunay", "tural"), "tk": ("jeren", "myrat"),
}


def voice_chain(lang: str, gender: str) -> list[tuple[str, str]]:
    """Ovoz provayderlari tartibi: [(provayder, ovoz), ...]. Oxirgisi doim bepul Edge."""
    g = 1 if gender == "m" else 0
    chain = []
    if not DEMO_MODE:
        if USE_GEMINI_TTS:
            chain.append(("gemini", GEMINI_TTS_VOICES[g]))
        if USE_NEURON and lang in NEURON_VOICES:
            chain.append(("neuron", NEURON_VOICES[lang][g]))
    chain.append(("edge", EDGE_VOICES.get(lang, EDGE_VOICES["multi"])[g]))
    return chain


def pick_voice(lang: str, gender: str) -> tuple[str, str]:
    return voice_chain(lang, gender)[0]


def demo_wav() -> bytes:
    import io, math, struct, wave
    buf, rate = io.BytesIO(), 16000
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
        n = int(rate * 0.8)
        w.writeframes(b"".join(struct.pack("<h", int(1500 * math.sin(2 * math.pi * 440 * i / rate) * min(1, i / 800, (n - i) / 800))) for i in range(n)))
    return buf.getvalue()


def trim_pcm(frames: bytes, ch: int, rate: int, lead: float = 0.06, tail: float = 0.18) -> bytes:
    """16-bit PCM ning boshi va oxiridagi jimlikni kesadi — gaplar orasidagi pauza tabiiy bo'ladi."""
    import array
    a = array.array("h")
    a.frombytes(frames[: len(frames) // 2 * 2])
    if sys.byteorder == "big":
        a.byteswap()
    n, thr = len(a), 700  # ~ -33 dB
    i = 0
    while i < n and abs(a[i]) < thr:
        i += 1
    j = n - 1
    while j > i and abs(a[j]) < thr:
        j -= 1
    if i >= j:
        return frames
    start = max(0, i - int(lead * rate) * ch) // ch * ch
    stop = min(n, j + int(tail * rate) * ch) // ch * ch + ch
    return frames[start * 2: stop * 2]


def wav_to_mp3(data: bytes) -> tuple[bytes, str]:
    """NeuronAI WAV beradi — u MP3 dan ~8 barobar katta. Sekin internet uchun MP3 ga siqamiz."""
    if not data.startswith(b"RIFF"):
        return data, "mp3"
    try:
        import io, wave
        import lameenc
        with wave.open(io.BytesIO(data)) as w:
            ch, sw, rate, frames = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.readframes(w.getnframes())
        if sw != 2:
            return data, "wav"
        frames = trim_pcm(frames, ch, rate)
        enc = lameenc.Encoder()
        enc.set_bit_rate(64); enc.set_in_sample_rate(rate); enc.set_channels(ch); enc.set_quality(2)
        return enc.encode(frames) + enc.flush(), "mp3"
    except Exception as exc:
        log.warning("WAV->MP3 bo'lmadi, WAV beriladi: %r", exc)
        return data, "wav"


class NeuronUnavailable(Exception):
    pass


class TTSUnavailable(Exception):
    pass


def pcm_to_wav(pcm: bytes, rate: int = 24000) -> bytes:
    import io, wave
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(pcm)
    return buf.getvalue()


def _find_audio(obj) -> list[tuple[str, str]]:
    """Gemini javobidan base64 audio topadi (generateContent ham, interactions ham)."""
    found = []
    if isinstance(obj, dict):
        inline = obj.get("inlineData") or obj.get("inline_data")
        if isinstance(inline, dict) and inline.get("data"):
            found.append((inline["data"], str(inline.get("mimeType") or inline.get("mime_type") or "")))
        elif obj.get("type") == "audio" and isinstance(obj.get("data"), str):
            found.append((obj["data"], str(obj.get("mime_type") or obj.get("mimeType") or "")))
        else:
            for v in obj.values():
                found += _find_audio(v)
    elif isinstance(obj, list):
        for v in obj:
            found += _find_audio(v)
    return found


ACCENT = {"uz": "Uzbek (Tashkent)", "ru": "Russian (Moscow)", "en": "English (American)", "tr": "Turkish (Istanbul)",
          "de": "German", "fr": "French (Paris)", "es": "Spanish (Spain)", "it": "Italian", "ar": "Arabic",
          "fa": "Persian", "kk": "Kazakh", "az": "Azerbaijani", "uk": "Ukrainian", "zh-cn": "Mandarin Chinese",
          "ja": "Japanese", "ko": "Korean", "tg": "Tajik", "ky": "Kyrgyz", "tk": "Turkmen"}


def gemini_style(lang: str) -> str:
    accent = ACCENT.get(lang)
    native = f"native {accent} speaker with an authentic native accent and natural intonation; " if accent else ""
    return native + GEMINI_TTS_STYLE


class GeminiTTS:
    """Gemini ovozi. Har bir model uchun alohida "tanaffus": limit tugasa yoki model yo'q bo'lsa,
    keyingi modelga, hammasi band bo'lsa — keyingi provayderga (NeuronAI/Edge) o'tiladi."""

    def __init__(self):
        self.bad_until: dict[str, float] = {}
        self.last_err: dict[str, str] = {}
        self.sem = asyncio.Semaphore(3)  # oldindan tayyorlash: bepul tarifning daqiqalik limitiga urilmaslik uchun

    def available(self) -> list[str]:
        now = time.monotonic()
        return [m for m in GEMINI_TTS_MODELS if self.bad_until.get(m, 0) <= now]

    def status(self) -> str:
        return "gemini" if self.available() else "gemini (limit — vaqtincha zaxira ovoz)"

    def details(self) -> dict:
        now = time.monotonic()
        return {m: ("ishlayapti" if self.bad_until.get(m, 0) <= now else
                    f"{int(self.bad_until[m] - now)} s tanaffus — {self.last_err.get(m, '')}") for m in GEMINI_TTS_MODELS}

    @staticmethod
    def _request(model: str, text: str, voice: str, lang: str = "") -> tuple[str, dict]:
        style = gemini_style(lang)
        base = "https://generativelanguage.googleapis.com/v1beta"
        if model.startswith("gemini-3.8") or "-3.8-" in model:
            return f"{base}/interactions", {
                "model": model,
                "input": [{"type": "user_input", "content": [{
                    "type": "text", "text": text,
                    "annotations": [{"type": "speech_metadata", "style": style}]}]}],
                "response_format": {"type": "audio"},
                "generation_config": {"speech_config": [{"voice": voice}]},
            }
        return f"{base}/models/{model}:generateContent", {
            "contents": [{"parts": [{"text": f"Read aloud in the voice of a {style}:\n{text}"}]}],
            "generationConfig": {"responseModalities": ["AUDIO"],
                                 "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}}},
        }

    def _penalize(self, model: str, status: int, body: str) -> None:
        low = body.lower()
        if status == 429:
            if "perday" in low or "per_day" in low or "daily" in low:
                secs = 3600  # kunlik limit tugagan
            elif m := re.search(r'"retrydelay"\s*:\s*"(\d+)', low):
                secs = min(max(int(m.group(1)), 10), 300)  # Google aytgan vaqtcha kutamiz
            else:
                secs = 60
        elif status in (403, 404) or (status == 400 and any(
                w in low for w in ("not found", "not supported", "billing", "free tier", "is not available"))):
            secs = 6 * 3600  # model yo'q yoki ruxsat yo'q
        else:
            secs = 30  # vaqtinchalik xato
        self.bad_until[model] = time.monotonic() + secs
        self.last_err[model] = f"{status}: {body[:160]}"
        log.warning("Gemini TTS %s: %s — %d soniya tanaffus. %s", model, status, secs, body[:200])

    async def audio(self, text: str, voice: str, lang: str = "", priority: bool = False) -> bytes:
        models = self.available()
        if not models:
            raise TTSUnavailable("hamma modellar tanaffusda")
        # hozir o'qilayotgan gap navbat kutmaydi; oldindan tayyorlanayotganlar navbat bilan
        async with (contextlib.nullcontext() if priority else self.sem):
            async with httpx.AsyncClient(timeout=httpx.Timeout(45.0, connect=10.0)) as c:
                custom = voice.startswith(("voice_", "voicekey_"))  # o'zingizning (nusxalangan) ovozingiz
                for model in models:
                    if custom and "-3.8-" not in model:
                        continue  # nusxalangan ovozni faqat Gemini 3.8 modellari biladi
                    url, body = self._request(model, text, voice, lang)
                    try:
                        r = await c.post(url, headers={"x-goog-api-key": GEMINI_API_KEY}, json=body)
                    except httpx.HTTPError as exc:
                        log.warning("Gemini TTS tarmoq xatosi: %r", exc)
                        continue
                    if r.status_code != 200:
                        self._penalize(model, r.status_code, r.text)
                        continue
                    try:
                        parts = _find_audio(r.json())
                    except ValueError:
                        parts = []
                    if not parts:  # xavfsizlik filtri va h.k. — faqat shu gap zaxira ovozda o'qiladi
                        raise TTSUnavailable(f"{model}: audio yo'q: {r.text[:200]}")
                    data, mime = parts[-1]
                    raw = base64.b64decode(data)
                    if raw.startswith(b"RIFF"):
                        return raw
                    rate = int(m.group(1)) if (m := re.search(r"rate=(\d+)", mime)) else 24000
                    return pcm_to_wav(raw, rate)
        raise TTSUnavailable("Gemini TTS ishlamadi")


gemini_tts = GeminiTTS()


async def neuron_audio(text: str, voice: str, lang: str) -> bytes:
    async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0)) as c:
        for attempt in range(2):
            try:
                r = await c.post("https://my.neuronai.uz/api/v1/tts/synthesize",
                                 headers={"Authorization": f"Bearer {NEURONAI_API_KEY}",
                                          "Idempotency-Key": hashlib.sha256(f"{voice}|{text}".encode()).hexdigest()[:40]},
                                 json={"voice_id": voice, "text": text, "language": lang, "quality": NEURONAI_QUALITY})
            except httpx.HTTPError as exc:
                if attempt == 0:
                    continue
                raise NeuronUnavailable(f"tarmoq: {exc!r}") from exc
            if r.status_code == 200 and r.content:
                return r.content
            if r.status_code in (429, 500, 502, 503) and attempt == 0:
                await asyncio.sleep(2)
                continue
            raise NeuronUnavailable(f"{r.status_code}: {r.text[:200]}")
    raise NeuronUnavailable("javob yo'q")


tts_locks = KeyedLocks()


def touch(path: Path) -> bool:
    """Fayl bor bo'lsa, "yaqinda ishlatilgan" deb belgilaydi."""
    try:
        os.utime(path)
        return True
    except OSError:
        return False


def prune_audio_cache(limit: int = MAX_AUDIO_CACHE_MB * 1024 * 1024, min_age: float = 600) -> int:
    """Kesh chegaradan oshsa, eng uzoq ishlatilmagan fayllarni o'chiradi (oxirgi 10 daqiqadagilarga tegmaydi)."""
    files = []
    for p in AUDIO_DIR.glob("*"):
        with suppress(OSError):
            st = p.stat()
            files.append((st.st_mtime, st.st_size, p))
    total, removed = sum(size for _, size, _ in files), 0
    for mtime, size, p in sorted(files):
        if total <= limit or time.time() - mtime < min_age:
            break
        with suppress(OSError):
            p.unlink()
            total, removed = total - size, removed + 1
    return removed


async def housekeeping() -> None:
    while True:
        try:
            await run_in_threadpool(prune_audio_cache)
        except Exception:
            log.exception("Audio keshni tozalashda xato")
        await asyncio.sleep(600)


_MP3_BR = {1: [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320],
           2: [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160]}
_MP3_SR = {3: [44100, 48000, 32000], 2: [22050, 24000, 16000], 0: [11025, 12000, 8000]}


def trim_mp3(data: bytes, keep: float) -> bytes:
    """MP3 ni `keep` soniyadan keyin kesadi (oxiridagi jimlik). Kadrlar bo'yicha — sifat buzilmaydi.
    Tushunarsiz fayl bo'lsa, o'zgarishsiz qaytaradi."""
    try:
        pos = 0
        if data[:3] == b"ID3":
            pos = 10 + ((data[6] & 0x7F) << 21 | (data[7] & 0x7F) << 14 | (data[8] & 0x7F) << 7 | (data[9] & 0x7F))
        t = 0.0
        while pos + 4 <= len(data):
            b1, b2 = data[pos + 1], data[pos + 2]
            if data[pos] != 0xFF or (b1 & 0xE0) != 0xE0 or ((b1 >> 1) & 3) != 1:
                return data
            ver = (b1 >> 3) & 3
            br = _MP3_BR[1 if ver == 3 else 2][b2 >> 4] * 1000
            sr = _MP3_SR[ver][(b2 >> 2) & 3]
            pad = (b2 >> 1) & 1
            size = (144 if ver == 3 else 72) * br // sr + pad
            if size <= 4:
                return data
            if t >= keep:
                return data[:pos]
            t += (1152 if ver == 3 else 576) / sr
            pos += size
        return data
    except (IndexError, KeyError):
        return data


async def edge_audio(text: str, voice: str) -> bytes:
    import edge_tts
    buf, end = bytearray(), 0
    async for chunk in edge_tts.Communicate(text, voice).stream():
        if chunk["type"] == "audio":
            buf.extend(chunk["data"])
        elif "offset" in chunk and "duration" in chunk:
            end = max(end, chunk["offset"] + chunk["duration"])
    # Edge har gap oxiriga ~0.8 soniya jimlik qo'shadi — gaplar orasida "robotdek" uzun pauza bo'lardi
    return trim_mp3(bytes(buf), end / 1e7 + 0.18) if end else bytes(buf)


def edge_alternates(lang: str, gender: str) -> list[str]:
    """Edge ovozi ishlamasa (masalan, Microsoft biror ovozni o'chirsa) — o'qish to'xtamasin:
    avval shu jinsdagi ko'p tilli ovoz, keyin boshqa jinsdagi ovoz."""
    g = 1 if gender == "m" else 0
    own = EDGE_VOICES.get(lang, EDGE_VOICES["multi"])
    return [EDGE_VOICES["multi"][g], own[1 - g], EDGE_VOICES["multi"][1 - g]]


async def edge_with_retry(text: str, voice: str, alternates: list[str] | None = None) -> bytes:
    err = None
    for v in dict.fromkeys([voice] + (alternates or [])):
        for attempt in range(2):
            try:
                if audio := await asyncio.wait_for(edge_audio(text, v), 30):
                    if v != voice:
                        log.warning("Edge ovozi %s ishlamadi, %s ishlatildi", voice, v)
                    return audio
            except Exception as exc:
                err = exc
                log.warning("edge-tts %s: %r", v, exc)
            await asyncio.sleep(0.7)
    log.error("edge-tts xatosi: %r", err)
    raise AppError("tts_failed", "Ovoz yaratib bo'lmadi. Internetni tekshiring yoki edge-tts ni yangilang.", 502)


def _cached(key: str) -> tuple[Path, str] | None:
    for ext, media in (("mp3", "audio/mpeg"), ("wav", "audio/wav")):
        if touch(p := AUDIO_DIR / f"{key}.{ext}"):
            return p, media
    return None


def _tts_key(provider: str, voice: str, text: str, lang: str = "") -> str:
    extra = f"|{gemini_style(lang)}" if provider == "gemini" else ""
    # "t2" — jimlik kesiladigan bo'ldi; eski (uzun pauzali) fayllar qayta ishlatilmaydi
    return hashlib.sha256(f"t2|{provider}|{voice}{extra}|{text}".encode()).hexdigest()


_gemini_jobs: dict[str, asyncio.Task] = {}
TTS_STATS = {"gemini": 0, "neuron": 0, "edge": 0, "gemini_kechikdi": 0, "gemini_xato": 0}


def _save_audio(key: str, audio: bytes, ext: str) -> tuple[Path, str]:
    path = AUDIO_DIR / f"{key}.{ext}"
    tmp = path.with_suffix(f".{secrets.token_hex(4)}.tmp")
    tmp.write_bytes(audio)
    tmp.replace(path)
    return path, "audio/mpeg" if ext == "mp3" else "audio/wav"


def gemini_job(key: str, text: str, voice: str, lang: str, priority: bool) -> asyncio.Task:
    """Gemini ovozini fonda tayyorlaydi. Foydalanuvchi kutib o'tirmasa ham natija keshga yoziladi —
    keyingi safar shu gap darhol Gemini ovozida chiqadi. Bir gap uchun bitta so'rov."""
    if (t := _gemini_jobs.get(key)) is not None and not t.done():
        return t

    async def run():
        try:
            raw = await gemini_tts.audio(text, voice, lang, priority)
            audio, ext = await run_in_threadpool(wav_to_mp3, raw)
            return await run_in_threadpool(_save_audio, key, audio, ext)
        finally:
            _gemini_jobs.pop(key, None)

    t = asyncio.create_task(run())
    t.add_done_callback(lambda x: x.cancelled() or x.exception())  # "exception never retrieved" bo'lmasin
    _gemini_jobs[key] = t
    return t


async def synthesize(text: str, lang: str, gender: str, fast: bool = False) -> tuple[Path, str]:
    """Gap ovozini yaratadi va diskda keshlaydi. Qaytaradi: (fayl, media turi).
    Provayderlar navbat bilan: Gemini -> NeuronAI -> Edge. Oxirgisi bepul va doim bor.
    fast=True — hozir o'qilishi kerak bo'lgan gap: Gemini GEMINI_FAST_WAIT soniyada ulgurmasa,
    shu gap Edge'da o'qiladi (o'qish to'xtamaydi), Gemini esa fonda tayyorlashda davom etadi."""
    for provider, voice in voice_chain(lang, gender):
        key = _tts_key(provider, voice, text, lang)
        if found := _cached(key):
            return found
        if provider == "gemini" and not DEMO_MODE:
            if not gemini_tts.available():
                continue
            task = gemini_job(key, text, voice, lang, fast)
            try:
                res = await (asyncio.wait_for(asyncio.shield(task), GEMINI_FAST_WAIT) if fast else asyncio.shield(task))
                TTS_STATS["gemini"] += 1
                return res
            except asyncio.TimeoutError:
                TTS_STATS["gemini_kechikdi"] += 1
                log.info("Gemini %.0f soniyada ulgurmadi — bu gap Edge'da, Gemini fonda davom etadi", GEMINI_FAST_WAIT)
                continue
            except (TTSUnavailable, NeuronUnavailable) as exc:
                TTS_STATS["gemini_xato"] += 1
                log.warning("gemini ovozi ishlamadi, keyingisi sinanadi: %s", exc)
                continue
        async with tts_locks(key):
            if found := _cached(key):
                return found
            try:
                if DEMO_MODE:
                    audio, ext = demo_wav(), "wav"
                elif provider == "neuron":
                    audio, ext = await run_in_threadpool(wav_to_mp3, await neuron_audio(text, voice, lang))
                else:
                    audio, ext = await edge_with_retry(text, voice, edge_alternates(lang, gender)), "mp3"
            except (TTSUnavailable, NeuronUnavailable) as exc:
                log.warning("%s ovozi ishlamadi, keyingisi sinanadi: %s", provider, exc)
                continue
            TTS_STATS["edge" if provider == "edge" else "neuron"] += 1
            return _save_audio(key, audio, ext)
    raise AppError("tts_failed", "Ovoz yaratib bo'lmadi.", 502)


# =====================================================================  O'QISH MANTIG'I

tr_locks = KeyedLocks()


def segment_of(db: Session, book_id: int, idx: int) -> Segment:
    seg = db.scalar(select(Segment).where(Segment.book_id == book_id, Segment.idx == idx))
    if seg is None:
        raise AppError("not_found", "Bo'lak topilmadi.", 404)
    return seg


async def in_db(db: Session, work):
    """Baza amalini alohida oqimda bajaradi (server boshqa so'rovlarni kuttirmaydi) va ulanishni darhol bo'shatadi."""
    def run():
        try:
            result = work()
            db.commit()
            return result
        except Exception:
            db.rollback()
            raise
    return await run_in_threadpool(run)


def mark_uzbek(book: Book, script: str) -> None:
    book.src_lang, book.src_name = "uz", "O‘zbek tili (" + ("kirill" if script == "cyrl" else "lotin") + ")"


async def sentences_of(db: Session, tr: Translator, book: Book, idx: int, lang: str) -> list[str]:
    book_id = book.id

    def prepare():
        seg = segment_of(db, book_id, idx)
        if book.src_lang == "uz":
            pass
        elif script := detect_uzbek(seg.text):
            was = book.src_lang
            mark_uzbek(book, script)
            if was:  # avval boshqa til deb adashtirilgan — eski "tarjima"lar o'chiriladi
                db.execute(delete(Translation).where(Translation.book_id == book_id, Translation.lang != "uz"))
        elif book.src_lang in ("tr", "az", "tk") and len(seg.text) > 300 and fix_src(book.src_lang, seg.text) == "uz":
            # "turkcha" deb adashtirilgan o'zbekcha kitob — o'zi tuzaladi
            mark_uzbek(book, "cyrl" if re.search(r"[Ѐ-ӿ]", seg.text) else "latn")
            db.execute(delete(Translation).where(Translation.book_id == book_id, Translation.lang != "uz"))
        return seg.text, book.src_lang

    text, src_lang = await in_db(db, prepare)
    if lang == "orig" or src_lang == lang:
        return to_sentences(text)

    def cached():
        found = db.scalar(select(Translation.sentences).where(Translation.book_id == book_id, Translation.idx == idx,
                                                              Translation.lang == lang))
        if found is not None and not translation_ok(text, found, lang):
            # avval saqlangan buzuq "tarjima" (asl matn) — o'chirib, qaytadan tarjima qilamiz
            db.execute(delete(Translation).where(Translation.book_id == book_id, Translation.idx == idx,
                                                 Translation.lang == lang))
            return None
        return found

    if (c := await in_db(db, cached)) is not None:
        return c
    async with tr_locks(f"{book_id}:{idx}:{lang}"):
        def check():
            found = cached()
            prev_text = segment_of(db, book_id, idx - 1).text if found is None and idx > 0 else ""
            return found, prev_text

        found, prev = await in_db(db, check)
        if found is not None:
            return found
        res = await tr.translate(text, prev, lang)  # bu paytda baza ulanishi band qilinmaydi

        def store():
            if not book.src_lang and res["src"]:
                book.src_lang, book.src_name = res["src"], res["src_name"]
            db.add(Translation(book_id=book_id, idx=idx, lang=lang, sentences=res["sentences"]))
            try:
                db.commit()
            except IntegrityError:
                db.rollback()
                if db.get(Book, book_id) is None:
                    raise AppError("not_found", "Kitob topilmadi.", 404)
            return book.src_lang

        return to_sentences(text) if await in_db(db, store) == lang else res["sentences"]


# ---- Oldindan tarjima: o'qilayotgan betdan keyingi PREFETCH_PAGES betni fonda tarjima qilib qo'yadi,
# shunda keyingi betga o'tganda kutish bo'lmaydi. Har kitob+til uchun bitta ishchi, ketma-ket (limitga urilmaslik uchun).
PREFETCH_PAGES = int(env("PREFETCH_PAGES", "5"))
PREFETCH_MAX_SEGS = 40
_prefetch: dict[tuple[int, str], dict] = {}
_prefetch_sem = asyncio.Semaphore(2)  # butun server bo'yicha bir vaqtda 2 tadan ortiq fon tarjimasi yo'q


def schedule_prefetch(tr: "Translator", book_id: int, idx: int, lang: str) -> None:
    if lang == "orig":
        return
    key = (book_id, lang)
    if (st := _prefetch.get(key)) is not None:
        st["from"] = max(st["from"], idx)  # ishchi allaqachon bor — yangi joydan davom etadi
        return
    st = _prefetch[key] = {"from": idx}
    st["task"] = asyncio.create_task(_prefetch_worker(tr, book_id, lang, key))


def _prefetch_plan(book_id: int, lang: str, start: int) -> list[int] | None:
    with SessionLocal() as db:
        book = db.get(Book, book_id)
        if book is None or book.src_lang == lang:
            return None  # kitob o'chirilgan yoki tarjima kerak emas
        page = db.scalar(select(Segment.page).where(Segment.book_id == book_id, Segment.idx == start))
        if page is None:
            return None
        rows = db.execute(select(Segment.idx, Segment.page).where(
            Segment.book_id == book_id, Segment.idx > start, Segment.idx <= start + PREFETCH_MAX_SEGS)
            .order_by(Segment.idx)).all()
        todo = [i for i, p in rows if p <= page + PREFETCH_PAGES]
        done = set(db.scalars(select(Translation.idx).where(
            Translation.book_id == book_id, Translation.lang == lang, Translation.idx.in_(todo or [-1]))))
        return [i for i in todo if i not in done]


async def _prefetch_worker(tr: "Translator", book_id: int, lang: str, key: tuple[int, str]) -> None:
    try:
        while True:
            start = _prefetch[key]["from"]
            todo = await run_in_threadpool(_prefetch_plan, book_id, lang, start)
            if not todo:
                return
            for i in todo:
                if _prefetch[key]["from"] != start:
                    break  # foydalanuvchi boshqa joyga o'tdi — rejani yangilaymiz
                async with _prefetch_sem:
                    db = SessionLocal()
                    try:
                        if (book := await in_db(db, lambda: db.get(Book, book_id))) is None:
                            return
                        await sentences_of(db, tr, book, i, lang)
                    except Exception as exc:  # limit yoki tarmoq — fon ishini to'xtatamiz, o'qish o'zi davom etadi
                        log.warning("Oldindan tarjima to'xtadi (%s, %s-bo'lak): %r", lang, i, exc)
                        return
                    finally:
                        db.close()
                await asyncio.sleep(0.3)
            else:
                if _prefetch[key]["from"] == start:
                    return
    finally:
        _prefetch.pop(key, None)


def book_version(b: Book) -> str:
    # .2 — gap bo'lish qoidasi o'zgardi; n/e — ovoz provayderi. O'zgarsa, brauzerdagi eski audio ishlatilmaydi
    return f"{b.file_hash[:12]}.3{TTS_PROVIDER[:1]}"


def book_json(b: Book) -> dict:
    return {"id": b.id, "v": book_version(b),"title": b.title, "pages": b.pages, "seg_count": b.seg_count, "src_lang": b.src_lang,
            "src_name": b.src_name, "pos_seg": b.pos_seg, "pos_sent": b.pos_sent, "finished": b.finished}


def excerpts(texts: list[str], limit: int) -> str:
    total = sum(len(t) for t in texts)
    if total <= limit:
        return "\n".join(texts)
    step, parts, acc, nxt = total / limit, [], 0, 0.0
    for t in texts:
        acc += len(t)
        if acc >= nxt:
            parts.append(t)
            nxt += len(t) * step
    return "\n…\n".join(parts)


# =====================================================================  API

@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        Base.metadata.create_all(engine)
        app.state.jwt_secret = load_jwt_secret()
    except Exception as exc:
        log.error("Bazaga ulanib bo'lmadi (DATABASE_URL ni tekshiring): %r", exc)
        raise
    app.state.tr = Translator()
    cleaner = asyncio.create_task(housekeeping())
    yield
    cleaner.cancel()
    with suppress(asyncio.CancelledError):
        await cleaner
    await app.state.tr.http.aclose()


app = FastAPI(title="Kitobxon", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def _no_cache(request: Request, call_next):
    resp = await call_next(request)
    path = request.url.path
    if path == "/" or (path.startswith("/api/") and "/audio/" not in path and path != "/api/library/cover"):
        resp.headers["Cache-Control"] = "no-store"
    return resp


@app.exception_handler(AppError)
async def _app_error(_: Request, exc: AppError):
    return JSONResponse(status_code=exc.status, content={"code": exc.code, "detail": exc.detail})


FIELD_UZ = {"first_name": "Ism", "last_name": "Familiya", "login": "Login", "password": "Parol", "phone": "Telefon raqami",
            "key": "Kalit", "file": "Fayl"}


@app.exception_handler(RequestValidationError)
async def _validation_error(_: Request, exc: RequestValidationError):
    errors = exc.errors()
    # validatorlarimizning o'zbekcha xabarlari bo'lsa, aynan shularni ko'rsatamiz
    own = [str(e["ctx"]["error"]) for e in errors if e.get("type") == "value_error" and "error" in e.get("ctx", {})]
    if own:
        detail = " ".join(dict.fromkeys(own))
    else:
        fields = sorted({FIELD_UZ.get(str(e["loc"][-1]), str(e["loc"][-1])) for e in errors})
        detail = "Tekshiring: " + ", ".join(fields) + " to'g'ri to'ldirilmagan."
    return JSONResponse(status_code=422, content={"code": "invalid", "detail": detail})


def get_tr(request: Request) -> Translator:
    return request.app.state.tr


class PositionIn(BaseModel):
    seg: int = Field(ge=0, le=1_000_000)
    sent: int = Field(ge=0, le=100_000)


class AnswersIn(BaseModel):
    answers: dict[str, int] = Field(max_length=50)

    @field_validator("answers")
    @classmethod
    def _answers(cls, v: dict[str, int]) -> dict[str, int]:
        if not all(re.fullmatch(r"[0-9]{1,3}", k) and 0 <= a <= 3 for k, a in v.items()):
            raise ValueError("Javoblar noto'g'ri yuborildi.")
        return v


@app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse)
def index():
    return HTML


@app.get("/api/health")
def health(tr: Translator = Depends(get_tr)):
    return {"ok": True, "demo_mode": DEMO_MODE, "translator": TRANSLATOR, "llm": tr.llm,
            "model": GEMINI_MODEL if tr.llm == "gemini" else LLM_MODEL,
            "google_fallback": GOOGLE_FALLBACK, "tts": gemini_tts.status() if USE_GEMINI_TTS else "neuronai" if USE_NEURON else "edge",
            "gemini_tts": gemini_tts.details() if USE_GEMINI_TTS else None,
            "ovoz_hisobi": TTS_STATS, "db": "postgres" if DATABASE_URL else "sqlite",
            "auth": "jwt", "admin": bool(ADMIN_LOGIN and ADMIN_PASSWORD and ADMIN_KEY)}


# ---------- autentifikatsiya validatorlari ----------

_LOGIN_RE = re.compile(r"[a-z0-9_.@-]{3,60}")
_NAME_RE = re.compile(r"[^\W\d_](?:[^\W\d_]|[ '‘’`´-])*")  # ʻ ʼ harf hisoblanadi


def password_problem(pw: str, login: str = "") -> str:
    """Yangi parol qoidalari. Muammo bo'lmasa — bo'sh satr."""
    if len(pw) < 8:
        return "Parol kamida 8 ta belgidan iborat bo'lsin."
    if not re.search(r"[^\W\d_]", pw) or not re.search(r"\d", pw):
        return "Parolda kamida bitta harf va bitta raqam bo'lsin."
    if login and pw.lower() == login:
        return "Parol login bilan bir xil bo'lmasin."
    return ""


class RegisterIn(BaseModel):
    first_name: str = Field(max_length=60)
    last_name: str = Field(max_length=60)
    login: str = Field(max_length=60)
    password: str = Field(max_length=100)
    phone: str = Field(max_length=30)

    @field_validator("first_name", "last_name")
    @classmethod
    def _name(cls, v: str, info) -> str:
        v = " ".join(unicodedata.normalize("NFC", v).split())
        if not _NAME_RE.fullmatch(v):
            raise ValueError(f"{FIELD_UZ[info.field_name]}: faqat harflar, bo'sh joy, apostrof va chiziqcha bo'lishi mumkin.")
        return v

    @field_validator("login")
    @classmethod
    def _login(cls, v: str) -> str:
        v = v.strip().lower()
        if not _LOGIN_RE.fullmatch(v):
            raise ValueError("Login 3–60 ta belgi bo'lsin: lotin harflari, raqamlar va _ . @ - belgilari.")
        return v

    @field_validator("password")
    @classmethod
    def _password(cls, v: str, info) -> str:
        if problem := password_problem(v, info.data.get("login", "")):
            raise ValueError(problem)
        return v

    @field_validator("phone")
    @classmethod
    def _phone(cls, v: str) -> str:
        v = v.strip()
        digits = re.sub(r"\D", "", v)
        if not re.fullmatch(r"\+?[\d\s().-]+", v) or not 7 <= len(digits) <= 15:
            raise ValueError("Telefon raqamini to'g'ri kiriting, masalan +998901234567.")
        return ("+" if v.startswith("+") else "") + digits


class LoginIn(BaseModel):
    """Kirishda yangi parol qoidalari tekshirilmaydi — eski hisoblar ham kira oladi."""
    login: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=100)

    @field_validator("login")
    @classmethod
    def _clean_login(cls, v: str) -> str:
        if not (v := v.strip().lower()):
            raise ValueError("Loginni kiriting.")
        return v


class AdminLoginIn(LoginIn):
    key: str = Field(min_length=1, max_length=100)


def user_json(u: User) -> dict:
    return {"id": u.id, "first_name": u.first_name, "last_name": u.last_name, "login": u.login, "phone": u.phone}


@app.post("/api/auth/register", status_code=201)
def register(body: RegisterIn, request: Request, db: Session = Depends(get_db)):
    stamp = take_attempt([(f"reg-ip:{client_ip(request)}", 20), ("reg-all", REGISTER_PER_HOUR)], 3600,
                         "Juda ko'p ro'yxatdan o'tish urinishi. Birozdan keyin qayta urinib ko'ring.")
    taken = AppError("login_taken", "Bu login band. Boshqa login tanlang.", 409)
    if body.login == ADMIN_LOGIN or db.scalar(select(User).where(User.login == body.login)):
        release_attempt(["reg-all"], stamp)
        raise taken
    user = User(first_name=body.first_name, last_name=body.last_name, phone=body.phone,
                login=body.login, pw_hash=hash_password(body.password), last_login=utcnow())
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        release_attempt(["reg-all"], stamp)
        raise taken
    return {"token": new_token(db, request.app.state.jwt_secret, user.id), "user": user_json(user)}


@app.post("/api/auth/login")
def login(body: LoginIn, request: Request, db: Session = Depends(get_db)):
    keys = [f"ip:{client_ip(request)}", f"login:{body.login}"]
    stamp = take_attempt([(k, 10) for k in keys], 600, TOO_MANY_LOGINS)
    user = db.scalar(select(User).where(User.login == body.login))
    if user is None or not check_password(body.password, user.pw_hash):
        raise AppError("bad_credentials", "Login yoki parol noto'g'ri.", 401)
    release_attempt(keys, stamp)
    user.last_login = utcnow()
    db.commit()
    return {"token": new_token(db, request.app.state.jwt_secret, user.id), "user": user_json(user)}


@app.post("/api/auth/logout", status_code=204)
def logout(request: Request, db: Session = Depends(get_db)):
    claims = jwt_decode(bearer(request), request.app.state.jwt_secret)
    if claims and (row := db.get(AuthToken, str(claims.get("jti", "")))):
        db.delete(row)
        db.commit()


@app.get("/api/auth/me")
def me(user: User = Depends(current_user)):
    return user_json(user)


@app.post("/api/admin/login")
def admin_login(body: AdminLoginIn, request: Request, db: Session = Depends(get_db)):
    if not (ADMIN_LOGIN and ADMIN_PASSWORD and ADMIN_KEY):
        raise AppError("no_admin", "Admin sozlanmagan: Render'da ADMIN_LOGIN, ADMIN_PASSWORD, ADMIN_KEY ni kiriting.", 503)
    keys = [f"ip:{client_ip(request)}", "admin-all"]
    stamp = take_attempt([(keys[0], 10), (keys[1], 30)], 600, TOO_MANY_LOGINS)
    ok = same(body.login, ADMIN_LOGIN) & same(body.password, ADMIN_PASSWORD) & same(body.key, ADMIN_KEY)
    if not ok:
        raise AppError("bad_credentials", "Admin ma'lumotlari noto'g'ri.", 401)
    release_attempt(keys, stamp)
    return {"token": new_token(db, request.app.state.jwt_secret, is_admin=True)}


@app.get("/api/admin/users", dependencies=[Depends(require_admin)])
def admin_users(db: Session = Depends(get_db)):
    from sqlalchemy import func
    counts = dict(db.execute(select(Book.user_id, func.count(Book.id)).group_by(Book.user_id)).all())
    users = db.scalars(select(User).order_by(User.created_at.desc())).all()
    iso = lambda d: (d if d.tzinfo else d.replace(tzinfo=timezone.utc)).isoformat() if d else None
    return {
        "total_users": len(users),
        "total_books": sum(counts.values()),
        "users": [{**user_json(u), "books": counts.get(u.id, 0), "created_at": iso(u.created_at), "last_login": iso(u.last_login)}
                  for u in users],
    }


@app.get("/api/books")
def list_books(user: User = Depends(current_user), db: Session = Depends(get_db)):
    return [book_json(b) for b in db.scalars(select(Book).where(Book.user_id == user.id).order_by(Book.updated_at.desc()))]


@app.post("/api/books", status_code=201)
async def upload_book(file: UploadFile, user: User = Depends(current_user), db: Session = Depends(get_db)):
    # Faylni bo'laklab diskka yozamiz — katta PDF xotirani to'ldirib yubormaydi
    user_id = user.id

    def existing():
        return db.scalar(select(Book).where(Book.user_id == user_id, Book.file_hash == digest))

    path = PDF_DIR / f"up-{secrets.token_hex(8)}.pdf"
    h, size, head = hashlib.sha256(), 0, b""
    try:
        with open(path, "wb") as f:
            while chunk := await file.read(1024 * 1024):
                head = head or chunk[:5]
                size += len(chunk)
                if size > MAX_UPLOAD_MB * 1024 * 1024:
                    raise AppError("too_big", f"Fayl juda katta (ko'pi bilan {MAX_UPLOAD_MB} MB).", 413)
                h.update(chunk)
                f.write(chunk)
        if not head.startswith(b"%PDF"):
            raise AppError("not_pdf", "Bu fayl PDF emas.")
        digest = h.hexdigest()
        if (old := await in_db(db, existing)) is not None:
            return book_json(old)  # shu kitob avval yuklangan — joyi saqlangan
        name = file.filename or "kitob.pdf"
        fallback = re.sub(r"\.pdf$", "", name, flags=re.I).replace("_", " ").strip() or "Nomsiz kitob"
        title, pages, segs = await run_in_threadpool(extract_pdf, path, fallback)
    finally:
        path.unlink(missing_ok=True)  # PDF kerak emas: matn bazada saqlanadi
    book = Book(user_id=user_id, title=title, file_name=name[:300], file_hash=digest, pages=pages, seg_count=len(segs))
    # O'zbekcha kitob (lotin yoki kirill) — tarjima qilinmaydi, to'g'ridan-to'g'ri o'qiladi
    sample = " ".join(t for _, t in segs[2:30]) or " ".join(t for _, t in segs)
    if script := detect_uzbek(sample):
        mark_uzbek(book, script)
    book.segments = [Segment(idx=i, page=p, text=t) for i, (p, t) in enumerate(segs)]

    def save():
        db.add(book)
        try:
            db.commit()
        except IntegrityError:  # shu fayl parallel yuklangan
            db.rollback()
            if (other := existing()) is None:
                raise
            return other
        return book

    return book_json(await in_db(db, save))


# =====================================================================  DUNYO KUTUBXONASI (bepul, ochiq kitoblar)
# English/Русский: Project Gutenberg (75 000+ ochiq kitob) — Gutendex API, u ishlamasa Gutenberg OPDS.
# Русский/O'zbekcha: Wikisource (ochiq matnlar kutubxonasi). Faqat mualliflik huquqi tugagan asarlar.

UA = {"User-Agent": "Kitobxon/1.0 (bepul audiokitob o'quvchi; https://kitobxon-06kl.onrender.com)"}

LIB_TOPICS = {
    "en": [("Eng mashhur", ""), ("Romanlar", "fiction"), ("Sarguzasht", "adventure"), ("Detektiv", "detective"),
           ("Fantastika", "science fiction"), ("Bolalar uchun", "children"), ("She'riyat", "poetry"),
           ("Drama va pyesalar", "drama"), ("Falsafa", "philosophy"), ("Psixologiya", "psychology"),
           ("Shaxsiy rivojlanish", "conduct of life"), ("Tarix", "history"), ("Biografiyalar", "biography"),
           ("Ilm-fan", "science"), ("Matematika", "mathematics"), ("Iqtisod va biznes", "economics"),
           ("Texnika va ixtirolar", "technology"), ("Til o'rganish", "language"), ("Din", "religion"),
           ("Rus adabiyoti (inglizcha)", "russian")],
    "ru": [("Eng sara asarlar", "best"), ("Gutenberg: ruscha matnlar", "gutenberg")],
    "uz": [("Barcha asarlar (A–Z)", "all")],
}
LIB_AUTHORS = {
    "en": [],
    "ru": ["Пушкин", "Толстой", "Достоевский", "Чехов", "Гоголь", "Лермонтов", "Тургенев", "Гончаров",
           "Куприн", "Бунин", "Есенин", "Крылов", "Островский", "Некрасов", "Тютчев", "Салтыков-Щедрин"],
    "uz": ["Alisher Navoiy", "Bobur", "Nodira", "Uvaysiy", "Ogahiy", "Furqat", "Muqimiy", "Mashrab",
           "Abdulla Qodiriy", "Choʻlpon", "Fitrat", "Avloniy", "Hamza", "Behbudiy", "Ajziy", "Zavqiy"],
}
# Rus klassikasining eng sara asarlari (Vikiteka). Qo'shilganda Vikitekadan eng mos sahifa topiladi.
RU_BEST = [("Война и мир", "Лев Толстой"), ("Анна Каренина", "Лев Толстой"), ("Преступление и наказание", "Фёдор Достоевский"),
           ("Братья Карамазовы", "Фёдор Достоевский"), ("Идиот", "Фёдор Достоевский"), ("Белые ночи", "Фёдор Достоевский"),
           ("Евгений Онегин", "Александр Пушкин"), ("Капитанская дочка", "Александр Пушкин"), ("Пиковая дама", "Александр Пушкин"),
           ("Мёртвые души", "Николай Гоголь"), ("Ревизор", "Николай Гоголь"), ("Тарас Бульба", "Николай Гоголь"),
           ("Шинель", "Николай Гоголь"), ("Герой нашего времени", "Михаил Лермонтов"), ("Мцыри", "Михаил Лермонтов"),
           ("Отцы и дети", "Иван Тургенев"), ("Муму", "Иван Тургенев"), ("Записки охотника", "Иван Тургенев"),
           ("Обломов", "Иван Гончаров"), ("Горе от ума", "Александр Грибоедов"), ("Вишнёвый сад", "Антон Чехов"),
           ("Чайка", "Антон Чехов"), ("Палата № 6", "Антон Чехов"), ("Дама с собачкой", "Антон Чехов"),
           ("Каштанка", "Антон Чехов"), ("Гроза", "Александр Островский"), ("Кому на Руси жить хорошо", "Николай Некрасов"),
           ("Кавказский пленник", "Лев Толстой"), ("Хаджи-Мурат", "Лев Толстой"), ("Детство", "Лев Толстой"),
           ("Гранатовый браслет", "Александр Куприн"), ("Олеся", "Александр Куприн"), ("Басни", "Иван Крылов"),
           ("Бедная Лиза", "Николай Карамзин"), ("Господа Головлёвы", "Михаил Салтыков-Щедрин"), ("Левша", "Николай Лесков")]
_lib_cache: dict[str, tuple[float, dict]] = {}


def _cache_get(key: str):
    hit = _lib_cache.get(key)
    return hit[1] if hit and time.monotonic() - hit[0] < 3600 else None


def _cache_put(key: str, val: dict) -> dict:
    if len(_lib_cache) > 500:
        _lib_cache.clear()
    _lib_cache[key] = (time.monotonic(), val)
    return val


def _person(name: str) -> str:
    """ "Tolstoy, Leo, graf" -> "Leo Tolstoy" """
    parts = [p.strip() for p in name.split(",")]
    return f"{parts[1]} {parts[0]}" if len(parts) >= 2 and parts[1] else parts[0]


def gb_cover(gid: int) -> str:
    return f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.cover.medium.jpg"


async def gutendex_list(c: httpx.AsyncClient, lang: str, topic: str, q: str, page: int) -> dict:
    params = {"languages": lang, "page": page, "mime_type": "text/plain"}
    if topic:
        params["topic"] = topic
    if q:
        params["search"] = q
    r = await c.get("https://gutendex.com/books/", params=params)
    r.raise_for_status()
    d = r.json()
    items = []
    for b in d.get("results", []):
        if b.get("copyright") is True or b.get("media_type", "Text") != "Text":
            continue
        gid = int(b["id"])
        items.append({"source": "gutenberg", "id": str(gid), "title": str(b.get("title", ""))[:300],
                      "author": ", ".join(_person(a.get("name", "")) for a in b.get("authors", [])[:2]),
                      "lang": lang, "cover": (b.get("formats") or {}).get("image/jpeg") or gb_cover(gid),
                      "downloads": b.get("download_count", 0)})
    return {"items": items, "next": bool(d.get("next"))}


async def gutenberg_opds_list(c: httpx.AsyncClient, lang: str, topic: str, q: str, page: int) -> dict:
    """Zaxira: Gutendex ishlamasa — Gutenberg'ning o'z qidiruvi (OPDS)."""
    import xml.etree.ElementTree as ET
    query = " ".join(x for x in (q, f"s.{topic}" if topic else "", f"l.{lang}") if x)
    r = await c.get("https://www.gutenberg.org/ebooks/search.opds/",
                    params={"query": query, "sort_order": "downloads", "start_index": (page - 1) * 25 + 1})
    r.raise_for_status()
    ns = {"a": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(r.content)
    items = []
    for e in root.findall("a:entry", ns):
        m = re.search(r"/ebooks/(\d+)", e.findtext("a:id", "", ns))
        if not m:
            continue
        gid = int(m.group(1))
        author = e.findtext("a:author/a:name", "", ns) or e.findtext("a:content", "", ns)
        items.append({"source": "gutenberg", "id": str(gid), "title": e.findtext("a:title", "", ns)[:300],
                      "author": _person(author.strip())[:120], "lang": lang, "cover": gb_cover(gid), "downloads": 0})
    nxt = any(l.get("rel") == "next" for l in root.findall("a:link", ns))
    return {"items": items, "next": nxt}


def ws_api(lang: str) -> str:
    # O'zbekcha Vikimanba alohida sayt emas — umumiy wikisource.org ichida, sahifalari "Uz/..." bilan boshlanadi
    return "https://wikisource.org/w/api.php" if lang == "uz" else f"https://{lang}.wikisource.org/w/api.php"


def ws_display(title: str) -> str:
    return title[3:] if title.startswith("Uz/") else title


def ws_skip(title: str) -> bool:
    t = title.lower()
    return ("(до)" in t or "/до" in t or t.endswith(" до") or ":" in title
            or t.startswith(("викитека", "vikimanba", "wikisource", "uz/vikimanba", "uz/bosh sahifa")))


def ws_items(titles: list[str], lang: str, limit: int = 40) -> list[dict]:
    seen, items = set(), []
    for t in titles:
        base = t.split("/")[0] if lang != "uz" else "/".join(t.split("/")[:2])
        if not base or base in seen or ws_skip(base) or (lang == "uz" and not base.startswith("Uz/")):
            continue
        seen.add(base)
        items.append({"source": "wikisource", "id": base, "title": ws_display(base), "author": "", "lang": lang,
                      "cover": "", "downloads": 0})
    return items[:limit]


async def ws_get(c: httpx.AsyncClient, lang: str, **params) -> dict:
    r = await c.get(ws_api(lang), params={**params, "format": "json", "formatversion": 2})
    r.raise_for_status()
    return r.json()


async def wikisource_search(c: httpx.AsyncClient, lang: str, q: str, page: int) -> dict:
    off = (page - 1) * 50
    query = f"{q} prefix:Uz/" if lang == "uz" else q
    d = await ws_get(c, lang, action="query", list="search", srsearch=query, srnamespace=0, srlimit=50, sroffset=off)
    hits = [h["title"] for h in d.get("query", {}).get("search", [])]
    if lang == "uz" and not hits:  # prefix: ishlamasa — oddiy qidiruv, keyin "Uz/" bo'yicha saralash
        d = await ws_get(c, lang, action="query", list="search", srsearch=q, srnamespace=0, srlimit=50, sroffset=off)
        hits = [h["title"] for h in d.get("query", {}).get("search", [])]
    return {"items": ws_items(hits, lang), "next": "continue" in d}


async def wikisource_author(c: httpx.AsyncClient, lang: str, author: str) -> list[dict]:
    """O'zbekcha: muallif toifasidagi asarlar (Category:Uz/Nodira)."""
    if lang != "uz":
        return []
    d = await ws_get(c, lang, action="query", list="categorymembers", cmtitle=f"Category:Uz/{author}",
                     cmnamespace=0, cmlimit=200)
    return ws_items([m["title"] for m in d.get("query", {}).get("categorymembers", [])], lang, 200)


async def wikisource_all(c: httpx.AsyncClient, lang: str, page: int) -> dict:
    """O'zbekcha barcha asarlar, alifbo tartibida (sahifalab)."""
    cont, titles = None, []
    for _ in range(page):
        params = {"action": "query", "list": "allpages", "apprefix": "Uz/", "apnamespace": 0, "aplimit": 200}
        if cont:
            params["apcontinue"] = cont
        d = await ws_get(c, lang, **params)
        titles = [p["title"] for p in d.get("query", {}).get("allpages", []) if p["title"].count("/") == 1]
        cont = d.get("continue", {}).get("apcontinue")
        if not cont:
            break
    return {"items": ws_items(titles, lang, 200), "next": bool(cont)}


@app.get("/api/library")
async def library(lang: str = Query("en", pattern="^(en|ru|uz)$"), topic: str = Query("", max_length=40),
                  q: str = Query("", max_length=120), page: int = Query(1, ge=1, le=200),
                  user: User = Depends(current_user)):
    q, topic = q.strip(), topic.strip()
    if lang == "ru" and not q and not topic:
        topic = "best"
    if lang == "uz" and not q and not topic:
        topic = "all"
    authors = list(LIB_AUTHORS[lang])
    meta = {"topics": [{"name": n, "topic": t} for n, t in LIB_TOPICS[lang]], "authors": authors, "q": q, "topic": topic}
    key = f"{lang}|{topic}|{q.lower()}|{page}"
    if (hit := _cache_get(key)) is not None:
        return {**meta, **hit}
    if DEMO_MODE:
        demo = [{"source": "gutenberg", "id": str(1342 + i), "title": f"Demo kitob {i + 1} {q}".strip(),
                 "author": "Muallif", "lang": lang, "cover": "", "downloads": 100 - i} for i in range(6)]
        return {**meta, "items": demo, "next": False}
    if lang == "ru" and topic == "best" and not q:
        items = [{"source": "wikisource", "id": f"?{t}|{a}", "title": t, "author": a, "lang": "ru", "cover": "",
                  "downloads": 0} for t, a in RU_BEST]
        return {**meta, **_cache_put(key, {"items": items, "next": False})}
    items, nxt, errors = [], False, []
    async with httpx.AsyncClient(timeout=httpx.Timeout(20.0, connect=8.0), headers=UA, follow_redirects=True) as c:
        if lang == "en" or (lang == "ru" and topic == "gutenberg"):
            gt = "" if topic == "gutenberg" else topic
            gl = "en" if topic == "russian" else lang
            for fn in (gutendex_list, gutenberg_opds_list):
                try:
                    res = await fn(c, gl, gt, q, page)
                    items, nxt = res["items"], res["next"]
                    break
                except Exception as exc:
                    errors.append(f"{fn.__name__}: {exc!r}")
        if lang == "uz" or (lang == "ru" and topic != "gutenberg"):
            try:
                if lang == "uz" and topic == "all" and not q:
                    res = await wikisource_all(c, lang, page)
                else:
                    res = {"items": [], "next": False}
                    if lang == "uz" and q in LIB_AUTHORS["uz"] and page == 1:
                        res["items"] = await wikisource_author(c, lang, q)
                    if not res["items"]:
                        res = await wikisource_search(c, lang, q, page)
                have = {i["title"].lower() for i in items}
                items += [i for i in res["items"] if i["title"].lower() not in have]
                nxt = nxt or res["next"]
            except Exception as exc:
                errors.append(f"wikisource: {exc!r}")
    if not items and errors:
        log.warning("Kutubxona ishlamadi: %s", "; ".join(errors))
        raise AppError("library_down", "Kutubxonaga ulanib bo'lmadi. Birozdan keyin qayta urinib ko'ring.", 502)
    return {**meta, **_cache_put(key, {"items": items, "next": nxt})}


_cover_cache: dict[str, str | None] = {}


@app.get("/api/library/cover")
async def library_cover(lang: str = Query("ru", pattern="^(en|ru|uz)$"), title: str = Query("", max_length=200),
                        author: str = Query("", max_length=120)):
    """Kitob muqovasi yoki muallif surati — Vikipediyadan (faqat erkin litsenziyali rasmlar)."""
    key = f"{lang}|{title.lower()}|{author.lower()}"
    if key not in _cover_cache and not DEMO_MODE:
        if len(_cover_cache) > 3000:
            _cover_cache.clear()
        url = None
        queries = [q for q in (f"{title} {author}".strip(), author) if q]
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(10.0, connect=5.0), headers=UA) as c:
                for wiki in dict.fromkeys((lang, "ru" if lang == "uz" else lang, "en")):
                    for q in queries:
                        r = await c.get(f"https://{wiki}.wikipedia.org/w/api.php", params={
                            "action": "query", "generator": "search", "gsrsearch": q, "gsrlimit": 3,
                            "prop": "pageimages", "piprop": "thumbnail", "pithumbsize": 320, "pilicense": "free",
                            "format": "json", "formatversion": 2})
                        pages = sorted(r.json().get("query", {}).get("pages", []), key=lambda p: p.get("index", 99))
                        url = next((p["thumbnail"]["source"] for p in pages if p.get("thumbnail")), None)
                        if url:
                            break
                    if url:
                        break
        except Exception as exc:
            log.warning("Muqova topilmadi (%s): %r", key, exc)
            return JSONResponse({"detail": "cover"}, status_code=404)  # vaqtinchalik xato — keshlamaymiz
        _cover_cache[key] = url
    url = _cover_cache.get(key)
    if not url:
        return JSONResponse({"detail": "cover"}, status_code=404, headers={"Cache-Control": "public, max-age=86400"})
    return RedirectResponse(url, status_code=302, headers={"Cache-Control": "public, max-age=604800"})


def strip_gutenberg(text: str) -> str:
    text = text.replace("\r\n", "\n").lstrip("﻿")
    if m := re.search(r"^\*{3}\s*START OF (THE|THIS) PROJECT GUTENBERG.*?\*{3}\s*$", text, re.M | re.I):
        text = text[m.end():]
    if m := re.search(r"^\*{3}\s*END OF (THE|THIS) PROJECT GUTENBERG", text, re.M | re.I):
        text = text[:m.start()]
    text = re.sub(r"^\s*(Produced by|Transcribed by|E-text prepared by)[^\n]*(\n[^\n]+)*", "", text.strip(), flags=re.I)
    return text.strip()


def text_to_pages(text: str, size: int = 2500) -> list[str]:
    """Oddiy matnni "sahifa"larga bo'ladi: qatorlarni xatboshiga yig'ib, ~2500 belgidan."""
    paras = []
    for p in re.split(r"\n\s*\n", text):
        p = re.sub(r"[ \t]*\n[ \t]*", " ", p).strip()
        p = re.sub(r"_([^_]+)_", r"\1", p)  # _kursiv_ belgilari
        if p and not re.fullmatch(r"[\W\d_]+", p):
            paras.append(p)
    pages, cur = [], ""
    for p in paras:
        if cur and len(cur) + len(p) > size:
            pages.append(cur)
            cur = ""
        cur = f"{cur} {p}".strip()
    if cur:
        pages.append(cur)
    return pages


async def fetch_gutenberg(c: httpx.AsyncClient, gid: str) -> str:
    for url in (f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt",
                f"https://www.gutenberg.org/ebooks/{gid}.txt.utf-8"):
        try:
            r = await c.get(url)
            if r.status_code == 200 and len(r.content) > 500:
                return strip_gutenberg(r.content.decode("utf-8", errors="replace"))
        except httpx.HTTPError as exc:
            log.warning("Gutenberg %s: %r", url, exc)
    raise AppError("download_failed", "Kitobni yuklab bo'lmadi. Birozdan keyin qayta urinib ko'ring.", 502)


def _natural(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


async def ws_resolve(c: httpx.AsyncClient, lang: str, title: str, author: str) -> str:
    """ "Eng sara" ro'yxatidagi nomdan Vikitekadagi haqiqiy sahifani topadi."""
    surname = author.split()[-1] if author else ""
    for query in (f'intitle:"{title}" {surname}', f"{title} {surname}", title):
        d = await ws_get(c, lang, action="query", list="search", srsearch=query, srnamespace=0, srlimit=20)
        bases = [i["id"] for i in ws_items([h["title"] for h in d.get("query", {}).get("search", [])], lang)]
        exact = [b for b in bases if b.lower().startswith(title.lower())]
        if exact or bases:
            return (exact or bases)[0]
    raise AppError("not_found", "Bu asar kutubxonada topilmadi. Qidiruv orqali boshqa nashrini tanlang.", 404)


def html_to_text(html: str) -> str:
    html = re.sub(r"(?is)<(script|style|table|sup)[^>]*>.*?</\1>", " ", html)
    html = re.sub(r"""(?is)<div[^>]*class=["'][^"']*(ws-noexport|noprint|mw-references)[^"']*["'][^>]*>.*?</div>""", " ", html)
    html = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</h\d>|</li>", "\n\n", html)
    text = re.sub(r"<[^>]+>", "", html)
    import html as _h
    return _h.unescape(text)


async def fetch_wikisource(c: httpx.AsyncClient, lang: str, title: str) -> str:
    r = await ws_get(c, lang, action="query", list="allpages", apprefix=f"{title}/", apnamespace=0, aplimit=500)
    subs = [p["title"] for p in r.get("query", {}).get("allpages", []) if not ws_skip(p["title"])]
    subs = sorted(subs, key=_natural)[:600]
    sem = asyncio.Semaphore(8)

    async def extract(t: str) -> str:
        async with sem:
            try:
                d = await ws_get(c, lang, action="query", prop="extracts", explaintext=1, exsectionformat="plain",
                                 titles=t, redirects=1)
                pages = d.get("query", {}).get("pages", [])
                text = (pages[0].get("extract") or "") if pages else ""
                if len(text.strip()) < 40:  # extracts ishlamasa — sahifa HTML'idan matn
                    d = await ws_get(c, lang, action="parse", page=t, prop="text", redirects=1)
                    text = html_to_text(str(d.get("parse", {}).get("text", "")))
                return text
            except Exception as exc:
                log.warning("Wikisource %s: %r", t, exc)
                return ""

    parts = await asyncio.gather(*(extract(t) for t in [title] + subs))
    return "\n\n".join(p.strip() for p in parts if p and p.strip())


class ImportIn(BaseModel):
    source: str = Field(pattern="^(gutenberg|wikisource)$")
    id: str = Field(min_length=1, max_length=255)
    lang: str = Field("en", pattern="^(en|ru|uz)$")
    title: str = Field("", max_length=300)
    author: str = Field("", max_length=200)


@app.post("/api/library/import", status_code=201)
async def library_import(body: ImportIn, user: User = Depends(current_user), db: Session = Depends(get_db)):
    user_id = user.id
    if body.source == "gutenberg" and not body.id.isdigit():
        raise AppError("bad_id", "Noto'g'ri kitob raqami.")
    digest = hashlib.sha256(f"lib|{body.source}|{body.lang}|{body.id}".encode()).hexdigest()

    def existing():
        return db.scalar(select(Book).where(Book.user_id == user_id, Book.file_hash == digest))

    if (old := await in_db(db, existing)) is not None:
        return book_json(old)  # avval qo'shilgan — joyi saqlangan
    if DEMO_MODE:
        text = ("It was a quiet night. The old man sat by the window and looked at the street. " * 40 + "\n\n") * 6
    else:
        async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0), headers=UA, follow_redirects=True) as c:
            if body.source == "gutenberg":
                text = await fetch_gutenberg(c, body.id)
            else:
                page_title = body.id
                if page_title.startswith("?"):  # "Eng sara" ro'yxatidan — haqiqiy sahifani topamiz
                    t, _, a = page_title[1:].partition("|")
                    page_title = await ws_resolve(c, body.lang, t, a)
                text = await fetch_wikisource(c, body.lang, page_title)
    text = text[:6_000_000]
    pages = await run_in_threadpool(text_to_pages, text)
    if sum(len(p) for p in pages) < 300:
        raise AppError("empty_book", "Bu kitobda o'qiladigan matn topilmadi. Boshqasini tanlang.", 422)
    segs = await run_in_threadpool(build_segments, pages)
    title = body.title.strip() or body.id
    if body.author.strip():
        title = f"{title} — {body.author.strip()}"
    book = Book(user_id=user_id, title=title[:300], file_name=f"{body.source}:{body.id}"[:300], file_hash=digest,
                pages=len(pages), seg_count=len(segs))
    sample = " ".join(t for _, t in segs[2:30]) or " ".join(t for _, t in segs)
    if script := detect_uzbek(sample):
        mark_uzbek(book, script)
    book.segments = [Segment(idx=i, page=p, text=t) for i, (p, t) in enumerate(segs)]

    def save():
        db.add(book)
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            if (other := existing()) is None:
                raise
            return other
        return book

    return book_json(await in_db(db, save))


@app.delete("/api/books/{book_id}", status_code=204)
def delete_book(book: Book = Depends(get_book), db: Session = Depends(get_db)):
    db.delete(book)
    db.commit()


@app.put("/api/books/{book_id}/position")
def save_position(body: PositionIn, book: Book = Depends(get_book), db: Session = Depends(get_db)):
    book.pos_seg, book.pos_sent = min(body.seg, book.seg_count), body.sent
    if book.pos_seg >= book.seg_count:
        book.finished = True
    book.updated_at = utcnow()
    db.commit()
    return book_json(book)


@app.get("/api/books/{book_id}/segments/{idx}")
async def read_segment(idx: int, lang: str = Query("uz", pattern="^(uz|ru|en|tr|orig)$"), book: Book = Depends(get_book),
                       db: Session = Depends(get_db), tr: Translator = Depends(get_tr)):
    book_id = book.id
    sents = await sentences_of(db, tr, book, idx, lang)
    schedule_prefetch(tr, book_id, idx, lang)  # keyingi 5 bet fonda tarjima qilinadi
    seg = await in_db(db, lambda: segment_of(db, book_id, idx))
    return {"idx": idx, "page": seg.page, "original": seg.text, "lang": lang, "sentences": sents,
            "src_lang": book.src_lang, "src_name": book.src_name}


@app.get("/api/books/{book_id}/segments/{idx}/audio/{sent}")
async def read_audio(idx: int, sent: int, lang: str = Query("uz", pattern="^(uz|ru|en|tr|orig)$"),
                     gender: str = Query("f", pattern="^(f|m)$"), v: str = Query(""), fast: bool = Query(False),
                     book: Book = Depends(get_book),
                     db: Session = Depends(get_db), tr: Translator = Depends(get_tr)):
    sents = await sentences_of(db, tr, book, idx, lang)
    if not 0 <= sent < len(sents):
        raise AppError("not_found", "Gap topilmadi.", 404)
    speak_lang = book.src_lang if lang == "orig" else lang
    text = normalize_uz_speech(sents[sent]) if speak_lang == "uz" else sents[sent]
    path, media = await synthesize(text, speak_lang, gender, fast)
    # Brauzer faqat shu kitobning (v = fayl belgisi) audiosini xotirada saqlaydi
    cache = "private, max-age=86400" if v == book_version(book) else "no-store"
    return FileResponse(path, media_type=media, headers={"Cache-Control": cache})


def find_review(db: Session, book_id: int) -> Review | None:
    return db.scalar(select(Review).where(Review.book_id == book_id, Review.lang == "uz"))


def review_json(r: Review) -> dict:
    return {"upto": r.upto, "partial": r.partial, "data": r.data, "answers": r.answers or {}}


@app.get("/api/books/{book_id}/review")
def get_review(book: Book = Depends(get_book), db: Session = Depends(get_db)):
    if (r := find_review(db, book.id)) is None:
        raise AppError("not_found", "Tahlil hali yo'q.", 404)
    return review_json(r)


@app.post("/api/books/{book_id}/review")
async def make_review(book: Book = Depends(get_book), db: Session = Depends(get_db), tr: Translator = Depends(get_tr)):
    book_id, title = book.id, book.title
    partial = not book.finished
    upto = book.seg_count if book.finished else min(book.seg_count, book.pos_seg + 1)
    texts = await in_db(db, lambda: list(db.scalars(
        select(Segment.text).where(Segment.book_id == book_id, Segment.idx < upto).order_by(Segment.idx))))
    raw = await tr.review(title, excerpts(texts, REVIEW_MAX_CHARS), partial)
    try:
        data = {
            "xulosa": str(raw["xulosa"]), "fikr": str(raw.get("fikr", "")),
            "goyalar": [str(x) for x in raw.get("goyalar", [])][:8],
            "savollar": [{"q": str(q["q"]), "v": [str(v) for v in q["v"]][:4], "t": int(q["t"]), "izoh": str(q.get("izoh", ""))}
                         for q in raw.get("savollar", []) if isinstance(q, dict) and len(q.get("v", [])) >= 2
                         and 0 <= int(q.get("t", -1)) < len(q["v"][:4])][:10],
            "muhokama": [str(x) for x in raw.get("muhokama", [])][:6],
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise AppError("bad_answer", "Tahlil javobi buzuq keldi. Qaytadan urinib ko'ring.", 502) from exc

    def save():
        for _ in range(2):  # parallel so'rov avvalroq yozgan bo'lsa, o'shani yangilaymiz
            r = find_review(db, book_id) or Review(book_id=book_id, lang="uz")
            r.data, r.upto, r.partial, r.answers = data, upto, partial, {}
            db.add(r)
            try:
                db.commit()
                return review_json(r)
            except IntegrityError:
                db.rollback()
        raise AppError("not_found", "Kitob topilmadi.", 404)

    return await in_db(db, save)


@app.put("/api/books/{book_id}/review/answers")
def save_answers(body: AnswersIn, book: Book = Depends(get_book), db: Session = Depends(get_db)):
    if (r := find_review(db, book.id)) is None:
        raise AppError("not_found", "Tahlil hali yo'q.", 404)
    r.answers = body.answers
    db.commit()
    return review_json(r)


# =====================================================================  VEB-SAHIFA

HTML = r"""<!DOCTYPE html>
<html lang="uz"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Kitobxon</title>
<link href="https://fonts.googleapis.com/css2?family=Literata:opsz,wght@7..72,400;7..72,600&family=Manrope:wght@400;700;800&display=swap" rel="stylesheet">
<style>
:root{color-scheme:light dark;--bg:light-dark(#fff,#0e1416);--ink:light-dark(#16201f,#e8efed);--mute:light-dark(#5b6967,#9aaba8);
--bind:light-dark(#0f4f55,#0b3d42);--bind2:light-dark(#e6f1f0,#15252a);--line:light-dark(#dbe5e3,#24353a);--hi:light-dark(#ffd9cf,#5a2b22);--acc:#ff6a4d;--card:light-dark(#f6f9f8,#141e21)}
*{box-sizing:border-box;min-width:0}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Manrope,system-ui,sans-serif;overflow-x:clip}
button,select,input{font:inherit;color:inherit}button{cursor:pointer;border:0;border-radius:12px;min-height:44px;padding:0 16px;background:var(--bind2);font-weight:700}
button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid var(--acc);outline-offset:2px}.pri{background:var(--acc);color:#fff}.ghost{background:rgba(255,255,255,.14);color:#fff}
.band{padding:clamp(24px,4vw,56px) max(5vw,16px)}.wrap{max-width:1040px;margin:0 auto}.meta{color:var(--mute);font-size:13px}.hide{display:none!important}
header.top{background:var(--bind);color:#fff}.brand{display:flex;align-items:center;gap:10px;font-weight:800;font-size:18px;margin-bottom:22px}.brand b{width:28px;height:28px;border-radius:8px;background:var(--acc)}
.brand .sp{flex:1}.brand .who{font-weight:600;font-size:14px;opacity:.9}
h1.t{font-size:clamp(30px,5vw,48px);line-height:1.05;margin:0 0 12px;max-width:18ch}.lead{margin:0 0 22px;max-width:58ch;opacity:.9;font-size:17px}
.drop label{display:inline-flex;align-items:center;background:var(--acc);color:#fff;border-radius:14px;padding:0 22px;min-height:52px;font-weight:800;cursor:pointer}.drop input{position:absolute;opacity:0;width:1px}
.drop{display:flex;gap:10px;flex-wrap:wrap;align-items:center}.drop .world{min-height:52px;border-radius:14px;padding:0 22px;font-weight:800;background:rgba(255,255,255,.16);color:#fff}
.wsearch{display:flex;gap:8px;margin-bottom:14px}.wsearch input{flex:1;min-height:50px;border:1px solid var(--line);border-radius:12px;background:var(--card);padding:0 14px;font-size:16px}
.chips{display:flex;gap:8px;flex-wrap:wrap;margin:6px 0 18px}.chips button{min-height:38px;border-radius:999px;padding:0 14px;font-size:14px;font-weight:700;background:var(--card);border:1px solid var(--line)}.chips button.on{background:var(--bind);color:#fff;border-color:var(--bind)}
@media (max-width:700px){.chips{flex-wrap:nowrap;overflow-x:auto;scrollbar-width:none;margin-left:calc(-1*max(5vw,16px));margin-right:calc(-1*max(5vw,16px));padding:0 max(5vw,16px)}.chips button{flex:none}}
.wgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:16px}.wb{display:flex;flex-direction:column;gap:6px}
.wb .wc{aspect-ratio:2/3;border-radius:4px 10px 10px 4px;overflow:hidden;display:flex;align-items:flex-end;padding:8px;color:#fff;font:600 12px/1.25 Literata,serif;box-shadow:inset 6px 0 0 rgba(0,0,0,.18)}
.wb .wc{position:relative;flex-direction:column;justify-content:space-between;align-items:stretch;background-image:linear-gradient(160deg,rgba(255,255,255,.16),rgba(0,0,0,.28))}
.wb .wc .ct{font:700 15px/1.2 Literata,Georgia,serif;overflow:hidden;display:-webkit-box;-webkit-line-clamp:5;-webkit-box-orient:vertical;border-top:2px solid rgba(255,255,255,.55);padding-top:8px;margin-top:6px}
.wb .wc .ca{font:600 11px/1.3 Manrope,sans-serif;opacity:.85;text-transform:uppercase;letter-spacing:.04em}
.wb .wc img{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;display:block;background:#222}
.wb h3{font-size:14px;line-height:1.3;margin:0;overflow-wrap:anywhere}.wb .meta{font-size:12px}.wb button{min-height:38px;font-size:14px;margin-top:auto}
.shelf{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:16px}.book{display:grid;grid-template-columns:64px minmax(0,1fr);gap:14px;background:var(--card);border:1px solid var(--line);border-radius:16px;padding:14px}
.cover{height:92px;border-radius:4px 8px 8px 4px;box-shadow:inset 6px 0 0 rgba(0,0,0,.18);display:flex;align-items:flex-end;padding:6px;color:#fff;font:600 10px/1.2 Literata,serif;overflow:hidden}
.book h3{margin:0 0 4px;font-size:16px;line-height:1.25;overflow-wrap:anywhere}.bar{height:6px;border-radius:6px;background:var(--line);overflow:hidden;margin:8px 0 4px}.bar i{display:block;height:100%;background:var(--acc)}
.row{display:flex;gap:8px;margin-top:10px;flex-wrap:wrap}.empty{border:2px dashed var(--line);border-radius:16px;padding:28px;color:var(--mute);text-align:center}
.warn{background:#fff1ec;color:#5a1d10;border:1px solid #ffc6b8;border-radius:14px;padding:14px 16px;margin-bottom:18px}
.rtop{display:flex;gap:10px;align-items:center;flex-wrap:wrap;padding:12px max(5vw,16px);background:var(--bind);color:#fff;position:sticky;top:0;z-index:5}.rtop button{background:rgba(255,255,255,.14);color:#fff}.rtop h1{font-size:17px;margin:0;flex:1 1 140px;overflow:hidden;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;line-height:1.3;word-break:break-word}
.page{max-width:720px;margin:0 auto;padding:28px max(5vw,16px) 240px}.where{color:var(--mute);font-size:13px;display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap}
.text{font:19px/1.75 Literata,Georgia,serif;margin:14px 0}.text span{border-radius:4px;cursor:pointer;transition:background .25s}.text .on{background:var(--hi);box-shadow:0 0 0 3px var(--hi)}.text .done{color:var(--mute)}
.orig{font:15px/1.6 Literata,serif;color:var(--mute);border-left:3px solid var(--line);padding-left:14px}.status{font-size:14px;color:var(--mute);min-height:22px}
.player{position:fixed;left:0;right:0;bottom:0;background:var(--bg);border-top:1px solid var(--line);padding:12px max(4vw,12px) calc(12px + env(safe-area-inset-bottom));z-index:6}.pin{max-width:720px;margin:0 auto}
.pbar{height:4px;background:var(--line);border-radius:4px;margin-bottom:10px;overflow:hidden}.pbar i{display:block;height:100%;background:var(--bind)}
.ctrl{display:flex;align-items:center;justify-content:center;gap:14px}.big{width:68px;height:68px;border-radius:50%;background:var(--acc);color:#fff;display:grid;place-items:center;padding:0}.big svg{width:28px;height:28px;fill:currentColor}
.sm{width:48px;height:48px;border-radius:50%;padding:0;display:grid;place-items:center}.sm svg{width:20px;height:20px;fill:currentColor}
.opts{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;margin-top:10px}.opts label,.opts .lab{display:flex;flex-direction:column;font-size:12px;color:var(--mute);gap:2px}
select{min-height:44px;border:1px solid var(--line);border-radius:10px;background:var(--card);padding:0 8px;font-size:16px;width:100%}
.seg{display:flex;border:1px solid var(--line);border-radius:10px;overflow:hidden}.seg button{flex:1;border-radius:0;background:var(--card);font-size:14px;color:var(--ink)}.seg button.on{background:var(--bind);color:#fff}
.rev p{font:17px/1.7 Literata,serif}.q{border:1px solid var(--line);border-radius:14px;padding:16px;margin:12px 0;background:var(--card)}
.q button{display:block;width:100%;text-align:left;margin:6px 0;background:var(--bg);border:1px solid var(--line);padding:10px 14px}.q .ok{background:#d8f3e4;border-color:#2e9b5f;color:#0d3b22}.q .no{background:#fde0db;border-color:#d4553c;color:#4a120a}
.modal{position:fixed;inset:0;background:rgba(0,0,0,.45);display:grid;place-items:center;z-index:20;padding:16px}.box{background:var(--bg);border-radius:18px;padding:22px;max-width:420px;width:100%}.box h3{margin:0 0 8px}
/* kirish */
.auth{max-width:440px;margin:0 auto;padding:0 max(5vw,16px) 60px}.card{background:var(--card);border:1px solid var(--line);border-radius:18px;padding:22px;margin-top:-34px;position:relative}
.tabs{display:flex;border:1px solid var(--line);border-radius:12px;overflow:hidden;margin-bottom:16px}.tabs button{flex:1;border-radius:0;background:transparent}.tabs button.on{background:var(--bind);color:#fff}
.f label{display:block;font-size:14px;font-weight:700;margin:12px 0 4px}.f input{width:100%;min-height:48px;border:1px solid var(--line);border-radius:10px;background:var(--bg);padding:0 12px;font-size:16px}
.f .hint{font-size:13px;color:var(--mute);margin-top:4px}.f .err{color:#d4553c;font-weight:700;font-size:14px;min-height:20px;margin-top:10px}.f .pri{width:100%;margin-top:14px;min-height:50px}
.creds{background:var(--bg);border:2px dashed var(--acc);border-radius:14px;padding:16px;margin:14px 0;font-size:18px}.creds b{font-family:ui-monospace,monospace;overflow-wrap:anywhere}
/* admin */
.stats{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin-bottom:20px}.stat{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:16px}.stat b{display:block;font-size:34px;line-height:1.1}
table{width:100%;border-collapse:collapse;font-size:15px}th,td{text-align:left;padding:10px 8px;border-bottom:1px solid var(--line);vertical-align:top}th{font-size:13px;color:var(--mute)}td.n{text-align:right;white-space:nowrap}
@media(max-width:600px){.opts{grid-template-columns:repeat(2,minmax(0,1fr))}.text{font-size:18px}
 .stack thead{display:none}.stack tr{display:grid;padding:10px 0;border-bottom:1px solid var(--line)}.stack td{border:0;padding:3px 0 3px 8.5em;text-align:left}.stack td::before{content:attr(data-l);float:left;width:8em;margin-left:-8.5em;color:var(--mute);font-size:13px}}
</style></head><body>

<!-- ===== KIRISH / RO'YXATDAN O'TISH ===== -->
<section id="authV" class="hide">
 <header class="top band"><div class="wrap"><div class="brand"><b></b>Kitobxon<span class="sp"></span><button class="ghost" id="toAdmin" style="min-height:36px;font-size:14px">Admin</button></div>
  <h1 class="t">Har qanday kitobni o'zbek tilida tinglang</h1><p class="lead">Hisobingizga kiring — kitoblaringiz va to'xtagan joyingiz doim saqlanadi.</p></div></header>
 <div class="auth"><div class="card">
  <div class="tabs"><button id="tabIn" class="on">Kirish</button><button id="tabUp">Yangi hisob yaratish</button></div>
  <form id="fIn" class="f">
   <label for="inLogin">Login</label><input id="inLogin" autocomplete="username" autocapitalize="none" required>
   <label for="inPass">Parol</label><input id="inPass" type="password" autocomplete="current-password" required>
   <div class="err" id="inErr"></div><button class="pri" type="submit">Kirish</button>
   <p class="meta" style="text-align:center">Hisobingiz yo'qmi? <a href="#" id="goUp">Yangi hisob yarating</a></p>
  </form>
  <form id="fUp" class="f hide">
   <label for="upFirst">Ism</label><input id="upFirst" autocomplete="given-name" required>
   <label for="upLast">Familiya</label><input id="upLast" autocomplete="family-name" required>
   <label for="upLogin">Login</label><input id="upLogin" autocomplete="username" autocapitalize="none" required><div class="hint">Istalgan login: lotin harflari va raqamlar, masalan tohir2004</div>
   <label for="upPass">Parol</label><input id="upPass" type="text" autocomplete="new-password" required><div class="hint">Kamida 8 ta belgi, ichida harf va raqam bo'lsin</div>
   <label for="upPhone">Telefon raqami</label><input id="upPhone" type="tel" placeholder="+998 90 123 45 67" autocomplete="tel" required>
   <div class="err" id="upErr"></div><button class="pri" type="submit">Hisob yaratish</button>
  </form>
 </div></div>
</section>

<!-- ===== YANGI HISOB: LOGIN/PAROLNI SAQLANG ===== -->
<section id="credsV" class="hide">
 <header class="top band"><div class="wrap"><div class="brand"><b></b>Kitobxon</div><h1 class="t">Hisobingiz yaratildi! 🎉</h1></div></header>
 <div class="auth"><div class="card">
  <p><b>Bu login va parolni saqlab qo'ying</b> — shu orqali hisobingizga kirasiz.</p>
  <div class="creds">Login: <b id="cLogin"></b><br>Parol: <b id="cPass"></b></div>
  <p class="meta">Skrinshot qilib oling yoki nusxalab, xavfsiz joyga yozib qo'ying.</p>
  <div class="row"><button id="cCopy">Nusxalash</button><button class="pri" id="cGo">Kutubxonaga o'tish</button></div>
 </div></div>
</section>

<!-- ===== ADMIN ===== -->
<section id="adminLoginV" class="hide">
 <header class="top band"><div class="wrap"><div class="brand"><b></b>Kitobxon · Admin<span class="sp"></span><button class="ghost" id="admBack" style="min-height:36px;font-size:14px">← Orqaga</button></div><h1 class="t">Admin panelga kirish</h1></div></header>
 <div class="auth"><div class="card"><form id="fAdm" class="f">
  <label for="aLogin">Login</label><input id="aLogin" autocapitalize="none" autocomplete="username" required>
  <label for="aPass">Parol</label><input id="aPass" type="password" autocomplete="current-password" required>
  <label for="aKey">Kalit</label><input id="aKey" type="password" autocomplete="off" required>
  <div class="err" id="aErr"></div><button class="pri" type="submit">Kirish</button>
 </form></div></div>
</section>
<section id="adminV" class="hide">
 <div class="rtop"><h1>Admin panel</h1><button id="admRefresh">Yangilash</button><button id="admOut">Chiqish</button></div>
 <div class="band"><div class="wrap">
  <div class="stats"><div class="stat"><span class="meta">Foydalanuvchilar</span><b id="sUsers">–</b></div><div class="stat"><span class="meta">Yuklangan kitoblar</span><b id="sBooks">–</b></div></div>
  <table class="stack"><thead><tr><th>#</th><th>Ism</th><th>Familiya</th><th>Telefon</th><th>Login</th><th>Kitoblar</th><th>Ro'yxatdan o'tgan</th><th>Oxirgi kirish</th></tr></thead><tbody id="admRows"></tbody></table>
 </div></div>
</section>

<!-- ===== KUTUBXONA ===== -->
<section id="lib" class="hide">
 <header class="top band"><div class="wrap">
  <div class="brand"><b></b>Kitobxon<span class="sp"></span><span class="who" id="who"></span><button class="ghost" id="logout" style="min-height:36px;font-size:14px">Chiqish</button></div>
  <h1 class="t">Har qanday kitobni o'zbek tilida tinglang</h1>
  <p class="lead">PDF kitobni yuklang — dastur uni o'zbekchaga o'girib, jonli ovozda (Madina yoki Sardor) o'qib beradi. To'xtatsangiz, joyi saqlanadi. Oxirida fikr va savollar.</p>
  <div class="drop"><label for="file">⬆ PDF kitob yuklash</label><input id="file" type="file" accept="application/pdf,.pdf"><button class="world" id="openWorld">🌍 Dunyo kutubxonasi</button></div>
 </div></header>
 <main class="band"><div class="wrap"><div id="note"></div><h2>Mening kitoblarim</h2><div id="shelf" class="shelf"></div></div></main>
</section>

<section id="world" class="hide">
 <div class="rtop"><button id="wBack">← Kitoblarim</button><h1>Dunyo kutubxonasi</h1></div>
 <main class="band"><div class="wrap">
  <form class="wsearch" id="wForm"><input id="wQ" type="search" placeholder="Kitob yoki muallif nomi…" enterkeyhint="search" aria-label="Kitob qidirish"><button class="pri" type="submit">Qidirish</button></form>
  <div class="tabs" id="wLang"><button data-l="en" class="on">English</button><button data-l="ru">Русский</button><button data-l="uz">Oʻzbekcha</button></div>
  <p class="meta" id="wHint"></p>
  <div class="chips" id="wTopics"></div>
  <div id="wNote"></div>
  <div class="wgrid" id="wList"></div>
  <div style="text-align:center;margin-top:18px"><button id="wMore" class="hide">Yana koʻrsatish</button></div>
 </div></main>
</section>

<section id="reader" class="hide">
 <div class="rtop"><button id="back">← Kitoblar</button><h1 id="rtitle"></h1><button id="toRev">Fikr va savollar</button></div>
 <div class="page"><div class="where"><span id="where"></span><span id="srcl"></span></div>
  <div id="text" class="text"></div><div id="orig" class="orig hide"></div><div id="status" class="status"></div></div>
 <div class="player"><div class="pin"><div class="pbar"><i id="pfill"></i></div>
  <div class="ctrl">
   <button class="sm" id="prev" aria-label="Oldingi"><svg viewBox="0 0 24 24"><path d="M6 6h2v12H6zm3.5 6 8.5 6V6z"/></svg></button>
   <button class="big" id="play" aria-label="Boshlash"><svg viewBox="0 0 24 24" id="pico"><path d="M8 5v14l11-7z"/></svg></button>
   <button class="sm" id="next" aria-label="Keyingi"><svg viewBox="0 0 24 24"><path d="M16 6h2v12h-2zM6 18l8.5-6L6 6z"/></svg></button>
  </div>
  <div class="opts">
   <div class="lab">Ovoz<div class="seg" id="gender"><button data-g="f">Ayol</button><button data-g="m">Erkak</button></div></div>
   <label>O'qish tili<select id="lang"><option value="uz">O'zbekcha</option><option value="ru">Русский</option><option value="en">English</option><option value="tr">Türkçe</option><option value="orig">Asl tilida</option></select></label>
   <label>Tezlik<select id="rate"><option value="0.8">Sekin</option><option value="0.9">Biroz sekin</option><option value="1">Oddiy</option><option value="1.15">Tez</option><option value="1.3">Juda tez</option></select></label>
  </div>
  <div style="display:flex;justify-content:center;margin-top:8px"><button id="showOrig" style="min-height:36px;font-size:14px">Asl matnni ko'rsatish</button></div>
 </div></div>
</section>

<section id="review" class="hide">
 <div class="rtop"><button id="back2">← O'qishga qaytish</button><h1 id="revTitle"></h1></div>
 <div class="page rev" id="revBody" style="padding-bottom:60px"></div>
</section>

<div id="modal" class="modal hide"><div class="box"><h3 id="mT"></h3><div id="mX"></div><div class="bar hide" id="mB"><i id="mF"></i></div><div class="row" id="mR" style="justify-content:flex-end"></div></div></div>

<script>
{
const $=s=>document.querySelector(s);
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const SILENT='data:audio/wav;base64,UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YQAAAAA=';
const ls={get:k=>{try{return localStorage.getItem(k)}catch(e){return null}},set:(k,v)=>{try{v==null?localStorage.removeItem(k):localStorage.setItem(k,v)}catch(e){}}};
const P=Object.assign({lang:'uz',gender:'f',rate:1},(()=>{try{return JSON.parse(ls.get('kx'))||{}}catch(e){return{}}})());
const saveP=()=>ls.set('kx',JSON.stringify(P));
/* faqat JWT ko'rinishidagi token qabul qilinadi (eski turdagi tokenlar o'chiriladi); haqiqiyligini server tekshiradi */
const jwtOnly=k=>{const t=ls.get(k);if(t&&t.split('.').length===3)return t;if(t)ls.set(k,null);return null};
let TOKEN=jwtOnly('kx_token'),ADM=jwtOnly('kx_admin'),ME=null;
const sleep=ms=>new Promise(r=>setTimeout(r,ms));

/* ---------- API ---------- */
function hdr(path){const t=path.startsWith('/api/admin/')?ADM:TOKEN;return t?{'Authorization':'Bearer '+t}:{}}
async function api(path,opt={}){let r;const o=Object.assign({cache:'no-store'},opt);o.headers=Object.assign({},hdr(path),opt.headers||{});
 try{r=await fetch(path,o)}catch(e){throw new Error("Serverga ulanib bo'lmadi. Internetni tekshiring.")}
 if(r.status===401&&!/^\/api\/(auth\/(login|register)|admin\/login)$/.test(path)){path.startsWith('/api/admin/')?adminOut():logout(true);throw new Error('Qaytadan kiring.')}
 if(!r.ok){let d={};try{d=await r.json()}catch(e){}const e=new Error(d.detail||('Server xatosi ('+r.status+')'));e.status=r.status;throw e}
 return r.status===204?null:r.json()}
const jsend=(m,p,b,k)=>api(p,{method:m,headers:{'Content-Type':'application/json'},body:JSON.stringify(b),keepalive:!!k});
const AUDIO_AC=new Map();
async function audioBlob(url,fetchUrl){let r;const ac=new AbortController();AUDIO_AC.set(url,ac);
 try{r=await fetch(fetchUrl||url,{headers:hdr(url),signal:ac.signal})}catch(e){throw new Error(ac.signal.aborted?'bekor qilindi':"Serverga ulanib bo'lmadi.")}finally{AUDIO_AC.delete(url)}
 if(r.status===401){logout(true);throw new Error('Qaytadan kiring.')}
 if(!r.ok){let d={};try{d=await r.json()}catch(e){}throw new Error(d.detail||'Ovoz xatosi')}return URL.createObjectURL(await r.blob())}
/* Bepul server uxlab qolgan bo'lsa — uyg'onguncha kutamiz */
async function wake(){for(let i=0;i<24;i++){try{const r=await fetch('/api/health',{cache:'no-store'});if(r.ok)return true}catch(e){}
 if(i===1)modal("Server uyg'onmoqda…","Bir daqiqagacha kuting, server ishga tushyapti.",[],null);await sleep(5000)}return false}

/* ---------- UI ---------- */
function modal(t,x,btns,bar){$('#mT').textContent=t;$('#mX').textContent=x||'';$('#mB').classList.toggle('hide',bar==null);if(bar!=null)$('#mF').style.width=Math.round(bar*100)+'%';
 $('#mR').innerHTML='';(btns||[]).forEach(([l,f,c])=>{const b=document.createElement('button');b.textContent=l;if(c)b.className=c;b.onclick=()=>{hideModal();f&&f()};$('#mR').appendChild(b)});$('#modal').classList.remove('hide')}
const hideModal=()=>$('#modal').classList.add('hide');
const VIEWS=['authV','credsV','adminLoginV','adminV','lib','world','reader','review'];
const show=v=>{for(const id of VIEWS)$('#'+id).classList.toggle('hide',id!==v);scrollTo(0,0)};
const status=t=>$('#status').textContent=t||'';
const hue=s=>{let h=0;for(const c of s)h=(h*31+c.charCodeAt(0))%360;return h};

/* ---------- kirish / ro'yxatdan o'tish ---------- */
function tab(up){$('#tabIn').classList.toggle('on',!up);$('#tabUp').classList.toggle('on',up);$('#fIn').classList.toggle('hide',up);$('#fUp').classList.toggle('hide',!up)}
$('#tabIn').onclick=()=>tab(false);$('#tabUp').onclick=()=>tab(true);$('#goUp').onclick=e=>{e.preventDefault();tab(true)};
function signedIn(d){TOKEN=d.token;ls.set('kx_token',TOKEN);ME=d.user}
$('#fIn').onsubmit=async e=>{e.preventDefault();$('#inErr').textContent='';const b=e.submitter;b&&(b.disabled=true);
 try{await wake();hideModal();signedIn(await jsend('POST','/api/auth/login',{login:$('#inLogin').value,password:$('#inPass').value}));$('#inPass').value='';loadLib()}
 catch(x){$('#inErr').textContent=x.message}finally{b&&(b.disabled=false)}};
/* serverdagi validatorlar bilan bir xil qoidalar — xato darhol ko'rinadi */
function regError(b){const name=/^\p{L}[\p{L}\p{M} '‘’`´ʻʼ-]*$/u,login=b.login.toLowerCase(),digits=b.phone.replace(/\D/g,'').length;
 if(!name.test(b.first_name))return "Ism: faqat harflar, bo'sh joy, apostrof va chiziqcha bo'lishi mumkin.";
 if(!name.test(b.last_name))return "Familiya: faqat harflar, bo'sh joy, apostrof va chiziqcha bo'lishi mumkin.";
 if(!/^[a-z0-9_.@-]{3,60}$/.test(login))return "Login 3–60 ta belgi bo'lsin: lotin harflari, raqamlar va _ . @ - belgilari.";
 if(b.password.length<8)return "Parol kamida 8 ta belgidan iborat bo'lsin.";
 if(!/\p{L}/u.test(b.password)||!/\p{Nd}/u.test(b.password))return "Parolda kamida bitta harf va bitta raqam bo'lsin.";
 if(b.password.toLowerCase()===login)return "Parol login bilan bir xil bo'lmasin.";
 if(!/^\+?[\d\s().-]+$/.test(b.phone)||digits<7||digits>15)return "Telefon raqamini to'g'ri kiriting, masalan +998901234567.";
 return ''}
$('#fUp').onsubmit=async e=>{e.preventDefault();$('#upErr').textContent='';
 const body={first_name:$('#upFirst').value.trim(),last_name:$('#upLast').value.trim(),login:$('#upLogin').value.trim(),password:$('#upPass').value,phone:$('#upPhone').value.trim()};
 const bad=regError(body);if(bad){$('#upErr').textContent=bad;return}
 const b=e.submitter;b&&(b.disabled=true);
 try{await wake();hideModal();signedIn(await jsend('POST','/api/auth/register',body));$('#cLogin').textContent=ME.login;$('#cPass').textContent=body.password;$('#upPass').value='';show('credsV')}
 catch(x){$('#upErr').textContent=x.message}finally{b&&(b.disabled=false)}};
$('#cCopy').onclick=async()=>{try{await navigator.clipboard.writeText('Kitobxon\nLogin: '+$('#cLogin').textContent+'\nParol: '+$('#cPass').textContent);$('#cCopy').textContent='Nusxalandi ✓'}catch(e){$('#cCopy').textContent="Skrinshot qilib oling"}};
$('#cGo').onclick=()=>{$('#cPass').textContent='';loadLib()};
async function logout(silent){const had=!!TOKEN;try{if(TOKEN&&!silent)await api('/api/auth/logout',{method:'POST'})}catch(e){}TOKEN=null;ME=null;ls.set('kx_token',null);kill();clearAud();hideModal();tab(false);show('authV');
 if(silent&&had)$('#inErr').textContent='Sessiya tugadi. Qaytadan kiring.'}
$('#logout').onclick=()=>modal('Chiqasizmi?','Qayta kirish uchun login va parolingiz kerak bo\'ladi.',[['Bekor qilish'],['Chiqish',()=>logout(false),'pri']]);

/* ---------- admin ---------- */
$('#toAdmin').onclick=()=>ADM?loadAdmin():show('adminLoginV');
$('#admBack').onclick=()=>show('authV');
$('#fAdm').onsubmit=async e=>{e.preventDefault();$('#aErr').textContent='';
 try{await wake();hideModal();const d=await jsend('POST','/api/admin/login',{login:$('#aLogin').value,password:$('#aPass').value,key:$('#aKey').value});
  ADM=d.token;ls.set('kx_admin',ADM);$('#aPass').value='';$('#aKey').value='';loadAdmin()}catch(x){$('#aErr').textContent=x.message}};
function adminOut(){ADM=null;ls.set('kx_admin',null);show(TOKEN?'lib':'authV')}
$('#admOut').onclick=()=>{if(ADM)fetch('/api/auth/logout',{method:'POST',headers:{'Authorization':'Bearer '+ADM}}).catch(()=>{});adminOut()};$('#admRefresh').onclick=()=>loadAdmin();
const dt=s=>s?new Date(s).toLocaleString('uz-UZ',{dateStyle:'short',timeStyle:'short'}):'—';
async function loadAdmin(){show('adminV');$('#admRows').innerHTML='<tr><td colspan="8" class="meta">Yuklanmoqda…</td></tr>';
 try{const d=await api('/api/admin/users');$('#sUsers').textContent=d.total_users;$('#sBooks').textContent=d.total_books;
  $('#admRows').innerHTML=d.users.length?d.users.map((u,i)=>`<tr><td data-l="#">${i+1}</td><td data-l="Ism">${esc(u.first_name)}</td><td data-l="Familiya">${esc(u.last_name)}</td><td data-l="Telefon">${esc(u.phone)}</td><td data-l="Login">${esc(u.login)}</td><td data-l="Kitoblar" class="n">${u.books}</td><td data-l="Ro'yxatdan o'tgan">${dt(u.created_at)}</td><td data-l="Oxirgi kirish">${dt(u.last_login)}</td></tr>`).join(''):'<tr><td colspan="8" class="meta">Hali foydalanuvchi yo\'q.</td></tr>'}
 catch(e){$('#admRows').innerHTML='<tr><td colspan="8">'+esc(e.message)+'</td></tr>'}}

/* ---------- kutubxona ---------- */
let books=[];
async function loadLib(){show('lib');$('#note').innerHTML='';
 try{if(!ME)ME=await api('/api/auth/me');$('#who').textContent=ME.first_name+' '+ME.last_name;books=await api('/api/books')}
 catch(e){if(TOKEN)$('#note').innerHTML='<div class="warn">'+esc(e.message)+'</div>';return}renderShelf();
 api('/api/health').then(h=>{if(h.demo_mode)$('#note').innerHTML='<div class="warn">Demo rejim: tarjima soxta, ovoz o\'rniga signal.</div>'}).catch(()=>{})}
function renderShelf(){const el=$('#shelf');if(!books.length){el.innerHTML='<div class="empty">Hali kitob yo\'q. PDF yuklang yoki «Dunyo kutubxonasi»dan tanlang.</div>';return}
 el.innerHTML=books.map(b=>{const p=b.seg_count?Math.min(100,Math.round((b.finished?b.seg_count:b.pos_seg)/b.seg_count*100)):0;
  return `<div class="book"><div class="cover" style="background:hsl(${hue(b.title)} 45% 34%)">${esc(b.title.slice(0,40))}</div><div><h3>${esc(b.title)}</h3>
  <div class="meta">${esc(b.src_name||'Til aniqlanmagan')} · ${b.pages} bet</div><div class="bar"><i style="width:${p}%"></i></div>
  <div class="meta">${b.finished?"O'qib bo'lindi ✓":p+"% o'qildi"}</div><div class="row"><button class="pri" data-open="${b.id}">${b.pos_seg||b.pos_sent?'Davom etish':'Boshlash'}</button><button data-del="${b.id}">O'chirish</button></div></div></div>`}).join('')}
$('#shelf').onclick=e=>{const o=e.target.closest('[data-open]'),d=e.target.closest('[data-del]');
 if(o)openBook(books.find(b=>b.id==o.dataset.open));
 if(d){const b=books.find(x=>x.id==d.dataset.del);modal("Kitobni o'chirasizmi?",'"'+b.title+'" va saqlangan joyi o\'chadi.',[['Bekor qilish'],["O'chirish",async()=>{try{await api('/api/books/'+b.id,{method:'DELETE'});books=books.filter(x=>x!==b);renderShelf()}catch(e){modal('Xatolik',e.message,[['Yaxshi']])}},'pri']])}};
function sendFile(f){return new Promise((res,rej)=>{const fd=new FormData();fd.append('file',f);const x=new XMLHttpRequest();x.open('POST','/api/books');x.timeout=600000;
 if(TOKEN)x.setRequestHeader('Authorization','Bearer '+TOKEN);
 x.upload.onprogress=ev=>{if(ev.lengthComputable){const p=ev.loaded/ev.total;modal('Kitob tayyorlanmoqda',p<1?'Yuborilmoqda: '+Math.round(p*100)+'%':'Matn ajratilmoqda… (katta kitobda 1–2 daqiqa)',[],p)}};
 x.onload=()=>{let d={};try{d=JSON.parse(x.responseText)}catch(e){}x.status<300?res(d):rej(Object.assign(new Error(d.detail||('Xato '+x.status)),{status:x.status}))};
 x.onerror=x.ontimeout=()=>rej(Object.assign(new Error("Aloqa uzildi."),{net:true}));x.send(fd)})}
$('#file').onchange=async e=>{const f=e.target.files[0];e.target.value='';if(!f)return;
 if(f.size>60*1024*1024){modal('Fayl juda katta','Ko\'pi bilan 60 MB bo\'lgan PDF yuklang.',[['Yaxshi']]);return}
 modal('Kitob tayyorlanmoqda','Server tekshirilmoqda…',[],0);
 for(let attempt=0;attempt<2;attempt++){
  if(!(await wake())){modal('Xatolik',"Serverga ulanib bo'lmadi. Internetni tekshirib, qayta urinib ko'ring.",[['Yaxshi']]);return}
  try{const b=await sendFile(f);hideModal();openBook(b);return}
  catch(err){if(err.status===401){logout(true);return}if(!err.net||attempt===1){modal("Yuklab bo'lmadi",err.message+(err.net?" Internetni tekshirib, qayta urinib ko'ring.":''),[['Yaxshi']]);return}
   modal('Kitob tayyorlanmoqda','Aloqa uzildi, qayta urinilmoqda…',[],0)}}};

/* ---------- dunyo kutubxonasi ---------- */
const W={lang:'en',topic:'',q:'',page:1,items:[],next:false,busy:0};
const W_HINT={en:"Project Gutenberg — 75 000+ bepul klassik kitob. Inglizcha kitobni dastur oʻzbekchaga oʻgirib oʻqiydi.",
 ru:"Rus klassikasi (Vikiteka — yuz minglab ochiq matn). Muallifni tanlang yoki nomidan qidiring. Dastur ruschani oʻzbekchaga oʻgirib ham oʻqiydi.",
 uz:"Oʻzbek mumtoz adabiyoti (Vikimanba, ~3 700 sahifa): Navoiy, Bobur, Nodira, Furqat, Qodiriy… Muallifni tanlang yoki qidiring."};
function wChips(d){const t=d.topics.map(x=>`<button type="button" data-t="${esc(x.topic)}" class="${!W.q&&W.topic===x.topic?'on':''}">${esc(x.name)}</button>`);
 const a=d.authors.map(x=>`<button type="button" data-a="${esc(x)}" class="${W.q===x?'on':''}">${esc(x)}</button>`);$('#wTopics').innerHTML=t.concat(a).join('')}
const coverUrl=b=>'/api/library/cover?'+new URLSearchParams({lang:b.lang,title:b.title,author:b.author||(W.lang!=='en'?W.q:'')});
function wRender(){const el=$('#wList');
 if(!W.items.length){el.innerHTML='<div class="empty" style="grid-column:1/-1">Hech narsa topilmadi. Boshqa soʻz bilan qidirib koʻring.</div>'}
 else el.innerHTML=W.items.map((b,i)=>`<div class="wb"><div class="wc" style="background-color:hsl(${hue(b.title)} 42% 30%)"><div class="ct">${esc(b.title.slice(0,90))}</div><div class="ca">${esc(b.author||(W.q&&W.lang!=='en'?W.q:''))}</div>
  <img src="${esc(b.cover||coverUrl(b))}" alt="" loading="lazy" onerror="this.remove()"></div>
  <h3>${esc(b.title)}</h3><div class="meta">${esc(b.author||'')}</div><button class="pri" data-add="${i}">+ Qoʻshish</button></div>`).join('');
 $('#wMore').classList.toggle('hide',!W.next)}
async function wLoad(more){const k=++W.busy;W.page=more?W.page+1:1;$('#wNote').innerHTML=more?'':'<p class="meta">Yuklanmoqda…</p>';if(!more)$('#wList').innerHTML='';
 const qs=new URLSearchParams({lang:W.lang,topic:W.topic,q:W.q,page:W.page});
 try{const d=await api('/api/library?'+qs);if(k!==W.busy)return;W.items=more?W.items.concat(d.items):d.items;W.next=d.next;if(d.q&&!W.q)W.q=d.q;if(d.topic&&!W.q&&!W.topic)W.topic=d.topic;$('#wNote').innerHTML='';wChips(d);wRender()}
 catch(e){if(k!==W.busy)return;if(e.status===401){logout(true);return}$('#wNote').innerHTML='<div class="warn">'+esc(e.message)+'</div>'}}
function openWorld(){show('world');$('#wHint').textContent=W_HINT[W.lang];if(!W.items.length)wLoad()}
$('#openWorld').onclick=openWorld;$('#wBack').onclick=()=>loadLib();
$('#wLang').onclick=e=>{const b=e.target.closest('[data-l]');if(!b)return;W.lang=b.dataset.l;W.topic='';W.q='';$('#wQ').value='';
 for(const x of $('#wLang').children)x.classList.toggle('on',x===b);$('#wHint').textContent=W_HINT[W.lang];wLoad()};
$('#wTopics').onclick=e=>{const t=e.target.closest('[data-t]'),a=e.target.closest('[data-a]');
 if(t){W.topic=t.dataset.t;W.q='';$('#wQ').value='';wLoad()}if(a){W.topic='';W.q=a.dataset.a;$('#wQ').value=W.q;wLoad()}};
$('#wForm').onsubmit=e=>{e.preventDefault();W.q=$('#wQ').value.trim();W.topic='';wLoad()};
$('#wMore').onclick=()=>wLoad(true);
$('#wList').onclick=async e=>{const b=e.target.closest('[data-add]');if(!b)return;const it=W.items[+b.dataset.add];
 modal('Kitob qoʻshilmoqda','"'+it.title+'" yuklab olinmoqda… (katta kitobda 1 daqiqagacha)',[],null);
 try{await wake();const bk=await jsend('POST','/api/library/import',{source:it.source,id:it.id,lang:it.lang,title:it.title,author:it.author});
  hideModal();books=books.filter(x=>x.id!==bk.id).concat([bk]);openBook(bk)}
 catch(err){if(err.status===401){logout(true);return}modal("Qoʻshib boʻlmadi",err.message,[['Yaxshi']])}};

/* ---------- o'quvchi ---------- */
const A=new Audio();
const R={book:null,seg:null,pos:{seg:0,sent:0},st:'idle',tk:0,ended:null,waiter:null,segC:new Map(),audC:new Map(),saveT:null};
const setSt=s=>{R.st=s;const a=s==='playing'||s==='loading';$('#pico').innerHTML=a?'<path d="M7 5h4v14H7zm6 0h4v14h-4z"/>':'<path d="M8 5v14l11-7z"/>';$('#play').setAttribute('aria-label',a?"To'xtatish":'Boshlash')};
const saveNow=k=>{clearTimeout(R.saveT);return R.book&&TOKEN?jsend('PUT','/api/books/'+R.book.id+'/position',R.pos,k).catch(()=>{}):Promise.resolve()};
function setPos(p){R.pos=p;clearTimeout(R.saveT);R.saveT=setTimeout(()=>saveNow(),1500);paint()}
function loadSeg(i){const k=P.lang+'|'+i;if(!R.segC.has(k)){const p=api(`/api/books/${R.book.id}/segments/${i}?lang=${P.lang}`);p.catch(()=>R.segC.delete(k));R.segC.set(k,p)}return R.segC.get(k)}
const aurl=(i,k)=>`/api/books/${R.book.id}/segments/${i}/audio/${k}?lang=${P.lang}&gender=${P.gender}&v=${R.book.v||''}`;
function loadAud(i,k,fast){const u=aurl(i,k);if(!R.audC.has(u)){const p=audioBlob(u,fast?u+'&fast=1':u);p.catch(()=>R.audC.delete(u));R.audC.set(u,p)}return R.audC.get(u)}
/* Hozirgi gap: oldindan boshlangan so'rov 3 soniyada kelmasa, parallel tezkor so'rov — qaysi biri birinchi */
function loadNow(i,k){const u=aurl(i,k),p=loadAud(i,k,true);let done=false;p.then(()=>done=true,()=>done=true);
 const backup=new Promise(r=>setTimeout(r,3000)).then(()=>done?p:audioBlob(u+'#fast',u+'&fast=1').then(x=>{R.audC.set(u,Promise.resolve(x));return x}).catch(()=>p));
 return Promise.race([p,backup])}
function dropAud(u){const p=R.audC.get(u);R.audC.delete(u);const ac=AUDIO_AC.get(u);ac&&ac.abort();p&&p.then(x=>URL.revokeObjectURL(x)).catch(()=>{})}
const clearAud=()=>[...R.audC.keys()].forEach(dropAud);
function paint(){const b=R.book;if(!b)return;const i=R.pos.seg,n=b.seg_count;$('#pfill').style.width=Math.min(100,i/n*100)+'%';
 if(i>=n){$('#where').textContent='Kitob tugadi';$('#text').textContent='Kitob oxiriga yetdingiz. «Fikr va savollar» tugmasini bosing.';return}
 const s=R.seg&&R.seg.idx===i?R.seg:null;
 $('#where').textContent=s?`${s.page}-bet · ${i+1}/${n}-bo'lak`:'';$('#srcl').textContent=s&&s.src_name?'Kitob tili: '+s.src_name:'';
 if(!s){$('#text').innerHTML='<span class="meta">Tayyorlanmoqda…</span>';return}
 $('#orig').textContent=s.original;
 $('#text').innerHTML=s.sentences.map((t,k)=>`<span data-k="${k}" class="${k===R.pos.sent?'on':k<R.pos.sent?'done':''}">${esc(t)}</span> `).join('');
 const on=$('#text .on');if(on){const r=on.getBoundingClientRect();if(r.bottom>innerHeight-240||r.top<70)on.scrollIntoView({block:'center',behavior:'smooth'})}}
async function showSeg(){if(R.pos.seg>=R.book.seg_count){paint();return}try{const s=await loadSeg(R.pos.seg);if(s.idx===R.pos.seg){R.seg=s;paint()}}catch(e){status(e.message)}}
const playUrl=u=>new Promise(res=>{R.ended=res;A.onended=()=>res(true);A.onerror=()=>res('err');A.src=u;A.playbackRate=P.rate;A.play().catch(()=>res('blocked'))});
const waitResume=()=>new Promise(r=>R.waiter=r);
function kill(){R.tk++;A.pause();R.ended&&R.ended(false);R.waiter&&R.waiter(false);R.ended=R.waiter=null;setSt('idle')}
function fail(e){setSt('idle');status(e.message||"Xatolik. Qaytadan urinib ko'ring.");saveNow()}
async function run(){const tk=++R.tk;status('');setSt('loading');const b=R.book;
 while(tk===R.tk){const i=R.pos.seg;
  if(i>=b.seg_count){kill();setPos({seg:b.seg_count,sent:0});saveNow();b.finished=true;
   modal('Kitob tugadi! 🎉',"Kitob haqida fikr va savollarni tayyorlab beraymi?",[['Keyinroq'],['Ha, tayyorla',openReview,'pri']]);return}
  const sT=setTimeout(()=>tk===R.tk&&status(P.lang==='orig'?'Tayyorlanmoqda…':'Tarjima qilinmoqda…'),700);
  let s;try{s=await loadSeg(i)}catch(e){clearTimeout(sT);if(tk===R.tk)fail(e);return}clearTimeout(sT);if(tk!==R.tk)return;status('');
  R.seg=s;for(const d of[1,2])if(i+d<b.seg_count)loadSeg(i+d).catch(()=>{});
  const n=s.sentences.length;
  for(let k=Math.min(R.pos.sent,Math.max(0,n-1));k<n;k++){if(tk!==R.tk)return;setPos({seg:i,sent:k});
   const cur=loadNow(i,k);for(const d of[1,2,3])if(k+d<n)loadAud(i,k+d).catch(()=>{});
   if(k>=n-3&&i+1<b.seg_count)loadSeg(i+1).then(ns=>{if(tk===R.tk)for(let j=0;j<Math.min(2,ns.sentences.length);j++)loadAud(i+1,j).catch(()=>{})}).catch(()=>{});
   const aT=setTimeout(()=>tk===R.tk&&R.st==='loading'&&status('Ovoz tayyorlanmoqda…'),1500);
   let u;try{if(R.st!=='paused')setSt('loading');u=await cur}catch(e){clearTimeout(aT);if(tk===R.tk)fail(e);return}clearTimeout(aT);if(tk!==R.tk)return;
   if(R.st!=='paused')status('');
   if(R.st==='paused'){if(!(await waitResume())||tk!==R.tk)return}
   setSt('playing');const r=await playUrl(u);R.ended=null;if(r===false||tk!==R.tk)return;
   if(r==='blocked'){setSt('paused');status('Davom etish uchun ▶ tugmasini bosing.');if(!(await waitResume())||tk!==R.tk)return;k--;continue}
   dropAud(aurl(i,k))}
  if(tk!==R.tk)return;setPos({seg:i+1,sent:0})}}
const unlock=()=>{try{A.src=SILENT;A.play().catch(()=>{})}catch(e){}};
$('#play').onclick=()=>{if(R.st==='playing'||R.st==='loading'){A.pause();setSt('paused');status("To'xtatildi. Joy saqlandi.");saveNow();return}
 if(R.st==='paused'){status('');if(R.waiter){const w=R.waiter;R.waiter=null;w(true)}else{setSt('playing');A.play().catch(()=>setSt('paused'))}return}
 unlock();run()};
function jump(seg,sent=0){const was=R.st!=='idle';kill();setPos({seg:Math.max(0,Math.min(R.book.seg_count-1,seg)),sent});saveNow();if(was){unlock();run()}else showSeg()}
$('#next').onclick=()=>jump(R.pos.seg+1);
$('#prev').onclick=()=>R.pos.sent>0?jump(R.pos.seg,0):jump(R.pos.seg-1);
$('#text').onclick=e=>{const s=e.target.closest('span[data-k]');if(s)jump(R.pos.seg,+s.dataset.k)};
/* Til yoki ovoz almashsa: o'qish pauzaga o'tadi, yangi matn va ovoz oldindan tayyorlanadi,
   foydalanuvchi ▶ bosganda darhol boshlanadi */
async function restart(){kill();clearAud();const tk=R.tk,i=R.pos.seg;if(!R.book||i>=R.book.seg_count){showSeg();return}
 status(P.lang==='orig'?'Tayyorlanmoqda…':'Tarjima qilinmoqda…');
 try{const s=await loadSeg(i);if(tk!==R.tk)return;R.seg=s;paint();status('Ovoz tayyorlanmoqda…');
  const k=Math.min(R.pos.sent,Math.max(0,s.sentences.length-1));await loadAud(i,k,true);if(tk!==R.tk)return;
  if(k+1<s.sentences.length)loadAud(i,k+1).catch(()=>{});status('Tayyor. Davom etish uchun ▶ tugmasini bosing.')}
 catch(e){if(tk===R.tk)status(e.message)}}
function syncOpts(){document.querySelectorAll('#gender button').forEach(b=>b.classList.toggle('on',b.dataset.g===P.gender));$('#lang').value=P.lang;$('#rate').value=String(P.rate)}
$('#gender').onclick=e=>{const b=e.target.closest('button');if(!b)return;P.gender=b.dataset.g;saveP();syncOpts();restart()};
$('#lang').onchange=e=>{P.lang=e.target.value;saveP();R.seg=null;R.segC.clear();restart()};
$('#rate').onchange=e=>{P.rate=+e.target.value;saveP();A.playbackRate=P.rate};
$('#showOrig').onclick=()=>{const o=$('#orig');o.classList.toggle('hide');$('#showOrig').textContent=o.classList.contains('hide')?"Asl matnni ko'rsatish":'Asl matnni yashirish'};
$('#back').onclick=()=>{kill();clearAud();saveNow();loadLib()};
addEventListener('pagehide',()=>saveNow(true));document.addEventListener('visibilitychange',()=>document.hidden&&saveNow(true));
function openBook(b){kill();clearAud();R.book=b;R.seg=null;R.segC.clear();R.pos=b.pos_seg>=b.seg_count?{seg:0,sent:0}:{seg:b.pos_seg,sent:b.pos_sent};
 $('#rtitle').textContent=b.title;status('');show('reader');syncOpts();paint();showSeg()}

/* ---------- tahlil ---------- */
$('#toRev').onclick=()=>{if(R.st!=='idle'){A.pause();setSt('paused')}saveNow();openReview()};
$('#back2').onclick=()=>{show('reader');paint()};
let REV=null;
async function openReview(){const b=R.book;$('#revTitle').textContent=b.title;show('review');const upto=b.finished?b.seg_count:Math.min(b.seg_count,R.pos.seg+1);
 try{REV=await api('/api/books/'+b.id+'/review');if(REV.partial&&(b.finished||REV.upto!==upto))return gen();renderRev()}catch(e){e.status===404?gen():$('#revBody').innerHTML='<p>'+esc(e.message)+'</p>'}}
async function gen(){const b=R.book;$('#revBody').innerHTML='<p>Kitob tahlil qilinmoqda… bir daqiqacha kuting.</p>'+(b.finished?'':'<p class="meta">Kitob hali tugamagan — o\'qilgan qism bo\'yicha.</p>');
 try{await saveNow();REV=await api('/api/books/'+b.id+'/review',{method:'POST'});renderRev()}catch(e){$('#revBody').innerHTML='<p>'+esc(e.message)+'</p><button class="pri" id="retry">Qaytadan urinish</button>';$('#retry').onclick=gen}}
function renderRev(){const d=REV.data,a=REV.answers||{};const sc=d.savollar.filter((q,i)=>a[i]===q.t).length;const ps=t=>t.split(/\n+/).filter(Boolean).map(p=>'<p>'+esc(p)+'</p>').join('');
 $('#revBody').innerHTML=(REV.partial?'<p class="meta">Hozirgacha o\'qilgan qism bo\'yicha.</p>':'')+'<h2>Qisqacha mazmuni</h2>'+ps(d.xulosa)+'<h2>Kitob haqida fikr</h2>'+ps(d.fikr)+
 '<h2>Asosiy g\'oyalar</h2><ul>'+d.goyalar.map(g=>'<li>'+esc(g)+'</li>').join('')+'</ul><h2>O\'zingizni sinang <span class="meta">'+sc+' / '+d.savollar.length+'</span></h2>'+
 d.savollar.map((q,i)=>{const x=a[i],done=x!==undefined;return '<div class="q"><b>'+(i+1)+'. '+esc(q.q)+'</b>'+q.v.map((v,j)=>`<button data-q="${i}" data-a="${j}" ${done?'disabled':''} class="${done?(j===q.t?'ok':j===x?'no':''):''}">${esc(v)}</button>`).join('')+(done?'<div class="meta">'+esc(q.izoh)+'</div>':'')+'</div>'}).join('')+
 '<h2>O\'ylab ko\'ring</h2><ul>'+d.muhokama.map(g=>'<li>'+esc(g)+'</li>').join('')+'</ul><button id="regen">Qaytadan tayyorlash</button>';$('#regen').onclick=gen}
$('#revBody').addEventListener('click',e=>{const b=e.target.closest('button[data-q]');if(!b)return;REV.answers=Object.assign({},REV.answers,{[b.dataset.q]:+b.dataset.a});renderRev();
 jsend('PUT','/api/books/'+R.book.id+'/review/answers',{answers:REV.answers}).catch(()=>{})});

/* ---------- boshlash ---------- */
(async()=>{if(!TOKEN){show('authV');return}show('lib');$('#shelf').innerHTML='<p class="meta">Yuklanmoqda…</p>';await wake();hideModal();loadLib()})();
}
</script></body></html>"""