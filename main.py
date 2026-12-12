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
import tempfile
import concurrent.futures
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
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import (JSON, Boolean, DateTime, ForeignKey, Integer, LargeBinary, String, Text, UniqueConstraint,
                        create_engine, delete, event, func, select)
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
GEMINI_FAST_WAIT = float(env("GEMINI_FAST_WAIT", "4"))
# Bitta Gemini so'rovida butun bet o'qiladi va gaplarga kesiladi: kunlik limit 15-20 barobar uzoqqa yetadi.
GEMINI_BATCH = env("GEMINI_BATCH", "1") != "0"
GEMINI_BATCH_CHARS = env_int("GEMINI_BATCH_CHARS", 2400, 6000)  # birinchi gap Gemini'ni shuncha soniya kutadi, keyin Edge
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
    highlights: Mapped[list["Highlight"]] = relationship(cascade="all, delete-orphan", passive_deletes=True)
    scan: Mapped["Scan | None"] = relationship(cascade="all, delete-orphan", passive_deletes=True, uselist=False)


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


class Highlight(Base):
    """Hoshiya — kitobdan belgilab saqlangan satr (iqtibos)."""
    __tablename__ = "kx_highlights"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("kx_users.id", ondelete="CASCADE"), index=True)
    book_id: Mapped[int] = mapped_column(ForeignKey("kx_books.id", ondelete="CASCADE"), index=True)
    seg: Mapped[int] = mapped_column(Integer)
    sent: Mapped[int] = mapped_column(Integer)
    page: Mapped[int] = mapped_column(Integer)
    lang: Mapped[str] = mapped_column(String(10))
    text: Mapped[str] = mapped_column(Text)
    note: Mapped[str] = mapped_column(String(500), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Share(Base):
    """Hoshiyani ulashish havolasi: /q/<token> — hamma ko'ra oladi, faqat iqtibosning o'zi."""
    __tablename__ = "kx_shares"
    token: Mapped[str] = mapped_column(String(24), primary_key=True)
    highlight_id: Mapped[int] = mapped_column(ForeignKey("kx_highlights.id", ondelete="CASCADE"), index=True, unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class AudioBlob(Base):
    """Tayyor ovozlar bazada saqlanadi: server qayta yonsa ham yo'qolmaydi va hamma telefonlarga ochiladi.
    Har yozuvda: kitob nomi, beti, gap matni (tarjimasi), tili va ovoz — kalit esa matn+ovozdan (umumiy kesh)."""
    __tablename__ = "kx_audio"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    ext: Mapped[str] = mapped_column(String(4))
    size: Mapped[int] = mapped_column(Integer, default=0)
    data: Mapped[bytes] = mapped_column(LargeBinary, deferred=True)
    used_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    title: Mapped[str | None] = mapped_column(String(300), nullable=True)
    file_hash: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    page: Mapped[int | None] = mapped_column(Integer, nullable=True)
    seg: Mapped[int | None] = mapped_column(Integer, nullable=True)
    lang: Mapped[str | None] = mapped_column(String(10), nullable=True)
    voice: Mapped[str | None] = mapped_column(String(80), nullable=True)
    text: Mapped[str | None] = mapped_column(Text, nullable=True)


class SharedTranslation(Base):
    """Umumiy tarjima keshi: bir xil matnli bo'lak (qaysi foydalanuvchi yuklagan bo'lmasin) bir marta tarjima qilinadi.
    Kalit — asl matn xeshi + til; yonida kitob nomi va beti (ko'rish uchun)."""
    __tablename__ = "kx_tr_shared"
    src_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    lang: Mapped[str] = mapped_column(String(10), primary_key=True)
    sentences: Mapped[list] = mapped_column(JSON)
    title: Mapped[str | None] = mapped_column(String(300), nullable=True)
    page: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class QuoteTheme(Base):
    """Iqtibos sahifasining kayfiyati: mos surat va musiqa (bir marta topiladi, keyin keshdan)."""
    __tablename__ = "kx_quote_themes"
    token: Mapped[str] = mapped_column(ForeignKey("kx_shares.token", ondelete="CASCADE"), primary_key=True)
    data: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Listen(Base):
    """Kunlik tinglash vaqti (statistika uchun)."""
    __tablename__ = "kx_listen"
    __table_args__ = (UniqueConstraint("user_id", "day"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("kx_users.id", ondelete="CASCADE"), index=True)
    day: Mapped[str] = mapped_column(String(10))  # YYYY-MM-DD (foydalanuvchi vaqti bo'yicha)
    seconds: Mapped[int] = mapped_column(Integer, default=0)


class Scan(Base):
    """Skaner qilingan PDF: matni hali tanib bo'linmagan bo'lsa, fayl shu yerda turadi (keyin o'chiriladi)."""
    __tablename__ = "kx_scans"
    book_id: Mapped[int] = mapped_column(ForeignKey("kx_books.id", ondelete="CASCADE"), primary_key=True)
    data: Mapped[bytes] = mapped_column(LargeBinary, deferred=True)  # katta — faqat kerak bo'lganda o'qiladi
    total: Mapped[int] = mapped_column(Integer)
    done: Mapped[int] = mapped_column(Integer, default=0)
    failed: Mapped[str] = mapped_column(String(300), default="")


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


MAX_SCAN_PAGES = env_int("MAX_SCAN_PAGES", 400)
MAX_SCAN_MB = env_int("MAX_SCAN_MB", 25)
NO_TEXT_PAGE = "(Bu sahifada matn topilmadi.)"


class Extracted(dict):
    """title, pages, segs va (skaner bo'lsa) scan — PDF fayl baytlari."""


def _good_title(title: str, fallback: str) -> str:
    title = (title or "").strip()
    if len(title) < 3 or any(w in title.lower() for w in ("untitled", "microsoft", ".doc", "unknown")):
        return fallback
    return title[:300]


def extract_pdf(path: Path, fallback_title: str) -> Extracted:
    import pymupdf

    try:
        doc = pymupdf.open(path)
    except Exception as exc:
        raise AppError("bad_pdf", "PDF faylni ochib bo'lmadi. Fayl buzilgan bo'lishi mumkin.") from exc
    with doc:
        if doc.needs_pass:
            raise AppError("encrypted", "PDF parol bilan himoyalangan.")
        title = _good_title((doc.metadata or {}).get("title", ""), fallback_title)
        raw = [p.get_text("text") for p in doc]
        vocab = page_vocab(raw)
        pages = [clean_page(r, vocab) for r in raw]
    if sum(len(p) for p in pages) >= 300:
        return Extracted(title=title, pages=len(pages), segs=build_segments(pages))
    # Matn yo'q — skaner qilingan kitob: sahifalarni Gemini "ko'rib" o'qiydi (OCR)
    if not (GEMINI_API_KEY or DEMO_MODE):
        raise AppError("scanned", "Bu PDF rasm ko'rinishida (skaner qilingan). Uni o'qish uchun serverda Gemini kaliti kerak.", 422)
    if len(pages) > MAX_SCAN_PAGES:
        raise AppError("scan_big", f"Skaner qilingan kitob juda katta ({len(pages)} bet). Ko'pi bilan {MAX_SCAN_PAGES} bet.", 422)
    if path.stat().st_size > MAX_SCAN_MB * 1024 * 1024:
        raise AppError("scan_big", f"Skaner qilingan PDF juda katta (ko'pi bilan {MAX_SCAN_MB} MB).", 413)
    return Extracted(title=title, pages=len(pages), segs=[(n, "") for n in range(1, len(pages) + 1)],
                     scan=path.read_bytes())


def extract_reflow(path: Path, kind: str, fallback_title: str) -> Extracted:
    """EPUB, FB2, MOBI — PyMuPDF o'zi ochadi."""
    import pymupdf

    try:
        doc = pymupdf.open(path, filetype=kind)
    except Exception as exc:
        raise AppError("bad_file", f"{kind.upper()} faylni ochib bo'lmadi. Fayl buzilgan bo'lishi mumkin.") from exc
    with doc:
        if doc.needs_pass:
            raise AppError("encrypted", "Fayl himoyalangan (DRM). Himoyasiz nusxasini yuklang.")
        title = _good_title((doc.metadata or {}).get("title", ""), fallback_title)
        raw = [p.get_text("text") for p in doc]
    vocab = page_vocab(raw)
    pages = [t for t in (clean_page(r, vocab) for r in raw) if t]
    return Extracted(title=title, pages=len(pages), segs=build_segments(pages))


def extract_docx(path: Path, fallback_title: str) -> Extracted:
    import html as _html
    import zipfile

    try:
        with zipfile.ZipFile(path) as z:
            xml = z.read("word/document.xml").decode("utf-8", "replace")
            core = z.read("docProps/core.xml").decode("utf-8", "replace") if "docProps/core.xml" in z.namelist() else ""
    except (zipfile.BadZipFile, KeyError) as exc:
        raise AppError("bad_file", "DOCX faylni ochib bo'lmadi. Fayl buzilgan bo'lishi mumkin.") from exc
    paras = []
    for p in re.findall(r"<w:p[ >].*?</w:p>", xml, re.S):
        p = re.sub(r"<w:tab/>", " ", p)
        p = re.sub(r"<w:br[^>]*/>", " ", p)
        t = "".join(re.findall(r"<w:t(?: [^>]*)?>(.*?)</w:t>", p, re.S))
        if t.strip():
            paras.append(_html.unescape(t).strip())
    m = re.search(r"<dc:title>(.*?)</dc:title>", core, re.S)
    title = _good_title(_html.unescape(m.group(1)) if m else "", fallback_title)
    pages = text_to_pages("\n\n".join(paras))
    return Extracted(title=title, pages=len(pages), segs=build_segments(pages))


def extract_txt(path: Path, fallback_title: str) -> Extracted:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-16"):
        if enc == "utf-16" and not raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
            continue
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            pass
    else:
        text = raw.decode("cp1251", "replace")  # eski kirill matnlar
    pages = text_to_pages(text.replace("\r\n", "\n"))
    return Extracted(title=fallback_title, pages=len(pages), segs=build_segments(pages))


def sniff_kind(head: bytes, name: str) -> str | None:
    low = name.lower()
    if head.startswith(b"%PDF"):
        return "pdf"
    if head.startswith(b"PK"):
        if low.endswith(".docx"):
            return "docx"
        if low.endswith(".epub"):
            return "epub"
        return "zip"  # ichini qarab aniqlaymiz
    if low.endswith(".fb2") or b"<FictionBook" in head:
        return "fb2"
    if low.endswith((".mobi", ".azw", ".azw3")) or head[60:68] == b"BOOKMOBI":
        return "mobi"
    if low.endswith(".txt"):
        return "txt"
    return None


def extract_document(path: Path, name: str) -> Extracted:
    import zipfile

    fallback = re.sub(r"\.(pdf|epub|fb2|mobi|azw3?|docx|txt)$", "", name, flags=re.I).replace("_", " ").strip() or "Nomsiz kitob"
    with open(path, "rb") as f:
        head = f.read(4096)
    kind = sniff_kind(head, name)
    if kind == "zip":
        try:
            with zipfile.ZipFile(path) as z:
                names = set(z.namelist())
        except zipfile.BadZipFile as exc:
            raise AppError("bad_file", "Faylni ochib bo'lmadi.") from exc
        kind = "docx" if "word/document.xml" in names else "epub" if "META-INF/container.xml" in names else None
    if kind is None:
        raise AppError("bad_format", "Bu format qo'llab-quvvatlanmaydi. PDF, EPUB, FB2, MOBI, DOCX yoki TXT yuklang.", 415)
    if kind == "pdf":
        ex = extract_pdf(path, fallback)
    elif kind == "docx":
        ex = extract_docx(path, fallback)
    elif kind == "txt":
        ex = extract_txt(path, fallback)
    else:
        ex = extract_reflow(path, kind, fallback)
    if not ex.get("scan") and sum(len(t) for _, t in ex["segs"]) < 100:
        raise AppError("empty_book", "Bu faylda o'qiladigan matn topilmadi.", 422)
    return ex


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
    def _request(model: str, text: str, voice: str, lang: str = "", batch: bool = False) -> tuple[str, dict]:
        style = gemini_style(lang)
        if batch:
            style += "; read each line as a separate sentence and pause for about one second between sentences (lines)"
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

    async def audio(self, text: str, voice: str, lang: str = "", priority: bool = False, batch: bool = False) -> bytes:
        models = self.available()
        if not models:
            raise TTSUnavailable("hamma modellar tanaffusda")
        # hozir o'qilayotgan gap navbat kutmaydi; oldindan tayyorlanayotganlar navbat bilan
        async with (contextlib.nullcontext() if priority else self.sem):
            async with httpx.AsyncClient(timeout=httpx.Timeout(180.0 if batch else 45.0, connect=10.0)) as c:
                custom = voice.startswith(("voice_", "voicekey_"))  # o'zingizning (nusxalangan) ovozingiz
                for model in models:
                    if custom and "-3.8-" not in model:
                        continue  # nusxalangan ovozni faqat Gemini 3.8 modellari biladi
                    url, body = self._request(model, text, voice, lang, batch)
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
TTS_STATS = {"gemini": 0, "neuron": 0, "edge": 0, "gemini_kechikdi": 0, "gemini_xato": 0,
             "gemini_bet_sorov": 0, "gemini_bet_gap": 0, "gemini_bet_kesilmadi": 0}


_audio_meta: dict[tuple[str, str], dict] = {}


def note_meta(text: str, lang: str, title: str, file_hash: str, page: int | None, seg: int) -> None:
    """Qaysi kitobning qaysi beti ekanini eslab qoladi — ovoz bazaga shu ma'lumot bilan yoziladi."""
    _audio_meta[(lang, text)] = {"title": (title or "")[:300], "file_hash": file_hash, "page": page, "seg": seg,
                                 "lang": lang, "text": text}
    if len(_audio_meta) > 30000:
        for k in list(_audio_meta)[:5000]:
            _audio_meta.pop(k, None)


def _save_audio(key: str, audio: bytes, ext: str, text: str = "", lang: str = "", voice: str = "") -> tuple[Path, str]:
    path = AUDIO_DIR / f"{key}.{ext}"
    tmp = path.with_suffix(f".{secrets.token_hex(4)}.tmp")
    tmp.write_bytes(audio)
    tmp.replace(path)
    if AUDIO_DB and key not in _db_keys:
        _db_keys.add(key)
        meta = dict(_audio_meta.get((lang, text)) or {"lang": lang or None, "text": text or None})
        meta["voice"] = voice or None
        _db_pool.submit(_db_put, key, audio, ext, meta)
    return path, "audio/mpeg" if ext == "mp3" else "audio/wav"


# ---- Ovozlarni bazada saqlash (umumiy kesh): disk Render'da har deployda tozalanadi, baza esa qoladi.
AUDIO_DB = env("AUDIO_DB", "1") != "0"
AUDIO_DB_MB = env_int("AUDIO_DB_MB", 250, 5000)  # bepul Neon 0.5 GB — kitoblarga ham joy qolsin
_db_keys: set[str] = set()
_db_bytes = [0]
_db_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="audiodb")


def _db_put(key: str, audio: bytes, ext: str, meta: dict | None = None) -> None:
    try:
        with SessionLocal() as db:
            if db.get(AudioBlob, key) is None:
                db.add(AudioBlob(key=key, ext=ext, size=len(audio), data=audio, **(meta or {})))
                db.commit()
                _db_bytes[0] += len(audio)
        if _db_bytes[0] > AUDIO_DB_MB * 1024 * 1024:
            _db_evict()
    except Exception as exc:
        _db_keys.discard(key)
        log.warning("Ovoz bazaga yozilmadi: %r", exc)


def _db_evict() -> None:
    """Eng uzoq ishlatilmagan ovozlarni o'chiradi (limitning 85% igacha)."""
    target = int(AUDIO_DB_MB * 1024 * 1024 * 0.85)
    with SessionLocal() as db:
        rows = db.execute(select(AudioBlob.key, AudioBlob.size).order_by(AudioBlob.used_at)).all()
        total, drop = sum(s for _, s in rows), []
        for k, s in rows:
            if total <= target:
                break
            drop.append(k)
            total -= s
        for i in range(0, len(drop), 500):
            db.execute(delete(AudioBlob).where(AudioBlob.key.in_(drop[i:i + 500])))
        db.commit()
    for k in drop:
        _db_keys.discard(k)
    _db_bytes[0] = total
    log.info("Ovoz keshi: %d ta eski ovoz o'chirildi, qoldi %.1f MB", len(drop), total / 1048576)


def migrate_columns() -> None:
    """Mavjud jadvallarga yangi ustunlarni qo'shadi (create_all buni qilmaydi)."""
    from sqlalchemy import inspect as sa_inspect, text as sa_text
    want = {"kx_audio": {"title": "VARCHAR(300)", "file_hash": "VARCHAR(64)", "page": "INTEGER", "seg": "INTEGER",
                         "lang": "VARCHAR(10)", "voice": "VARCHAR(80)", "text": "TEXT"}}
    insp = sa_inspect(engine)
    for table, cols in want.items():
        if not insp.has_table(table):
            continue
        have = {c["name"] for c in insp.get_columns(table)}
        for name, typ in cols.items():
            if name not in have:
                with engine.begin() as conn:
                    conn.execute(sa_text(f"ALTER TABLE {table} ADD COLUMN {name} {typ}"))
                log.info("Bazaga ustun qo'shildi: %s.%s", table, name)


def _db_load_keys() -> None:
    if not AUDIO_DB:
        return
    with SessionLocal() as db:
        rows = db.execute(select(AudioBlob.key, AudioBlob.size)).all()
    _db_keys.update(k for k, _ in rows)
    _db_bytes[0] = sum(s for _, s in rows)
    log.info("Bazadagi ovozlar: %d ta, %.1f MB", len(rows), _db_bytes[0] / 1048576)


def _db_restore(key: str) -> tuple[Path, str] | None:
    with SessionLocal() as db:
        row = db.get(AudioBlob, key)
        if row is None:
            _db_keys.discard(key)
            return None
        data, ext = row.data, row.ext
        row.used_at = utcnow()
        db.commit()
    path = AUDIO_DIR / f"{key}.{ext}"
    tmp = path.with_suffix(f".{secrets.token_hex(4)}.tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    return path, "audio/mpeg" if ext == "mp3" else "audio/wav"


async def cached_any(key: str) -> tuple[Path, str] | None:
    """Avval diskdan, bo'lmasa bazadan (va diskka qaytaradi)."""
    if found := _cached(key):
        return found
    if key in _db_keys:
        try:
            return await run_in_threadpool(_db_restore, key)
        except Exception as exc:
            log.warning("Ovoz bazadan o'qilmadi: %r", exc)
    return None


def has_audio(key: str) -> bool:
    return key in _db_keys or _cached(key) is not None


def gemini_job(key: str, text: str, voice: str, lang: str, priority: bool) -> asyncio.Task:
    """Gemini ovozini fonda tayyorlaydi. Foydalanuvchi kutib o'tirmasa ham natija keshga yoziladi —
    keyingi safar shu gap darhol Gemini ovozida chiqadi. Bir gap uchun bitta so'rov."""
    if (t := _gemini_jobs.get(key)) is not None and not t.done():
        return t

    async def run():
        try:
            raw = await gemini_tts.audio(text, voice, lang, priority)
            audio, ext = await run_in_threadpool(wav_to_mp3, raw)
            return await run_in_threadpool(_save_audio, key, audio, ext, text, lang, voice)
        finally:
            _gemini_jobs.pop(key, None)

    t = asyncio.create_task(run())
    t.add_done_callback(lambda x: x.cancelled() or x.exception())  # "exception never retrieved" bo'lmasin
    _gemini_jobs[key] = t
    return t


def split_speech(pcm: bytes, rate: int, sents: list[str]) -> list[bytes] | None:
    """Bir nechta gapdan iborat nutqni gaplarga kesadi: jimliklarni topib, gaplar uzunligiga qarab
    eng mos jimliklarni tanlaydi (dinamik dasturlash). Ishonchsiz bo'lsa None — o'sha gaplar zaxira ovozda."""
    import array
    import math
    import operator
    n = len(sents)
    if n <= 1:
        return [pcm]
    a = array.array("h")
    a.frombytes(pcm[: len(pcm) // 2 * 2])
    if sys.byteorder == "big":
        a.byteswap()
    win = max(1, int(rate * 0.02))  # 20 ms
    m = len(a) // win
    if m < 20:
        return None
    rms = []
    for i in range(m):
        ch = a[i * win:(i + 1) * win]
        rms.append(math.sqrt(sum(map(operator.mul, ch, ch)) / win))
    voiced = sorted(r for r in rms if r > 250)
    if len(voiced) < 10:
        return None
    thr = max(110.0, 0.1 * voiced[len(voiced) // 2])
    f0 = next(i for i, r in enumerate(rms) if r >= thr)
    f1 = m - 1 - next(i for i, r in enumerate(reversed(rms)) if r >= thr)
    span = f1 - f0
    if span < n * 10:
        return None
    cands, i = [], f0
    while i <= f1:  # jimlik bo'laklari (kamida 140 ms)
        if rms[i] < thr:
            j = i
            while j <= f1 and rms[j] < thr:
                j += 1
            if j - i >= 7:
                cands.append(((i + j) / 2, (j - i) * 0.02))
            i = j
        else:
            i += 1
    if len(cands) < n - 1:
        return None
    w = [len(s) + 12 for s in sents]
    tot = float(sum(w))
    exp_t, acc = [], 0.0
    for k in range(n - 1):
        acc += w[k]
        exp_t.append(f0 + span * acc / tot)
    sigma = max(15.0, 0.35 * span / n)
    M, NEG = len(cands), float("-inf")
    best = [[NEG] * M for _ in range(n - 1)]
    back = [[-1] * M for _ in range(n - 1)]
    for b in range(n - 1):
        run_best, run_idx = NEG, -1
        for j, (mid, ln) in enumerate(cands):
            if b > 0 and j > 0 and best[b - 1][j - 1] > run_best:
                run_best, run_idx = best[b - 1][j - 1], j - 1
            prev = 0.0 if b == 0 else run_best
            if prev == NEG:
                continue
            best[b][j] = prev + 3.0 * min(ln, 1.2) - ((mid - exp_t[b]) / sigma) ** 2
            back[b][j] = run_idx
    j = max(range(M), key=lambda x: best[n - 2][x])
    if best[n - 2][j] == NEG:
        return None
    picks = []
    for b in range(n - 2, -1, -1):
        picks.append(cands[j][0])
        j = back[b][j]
    picks.reverse()
    bounds = [f0] + picks + [f1]
    for k in range(n):  # har bir bo'lak kutilgan uzunlikka yaqinmi
        got, exp = bounds[k + 1] - bounds[k], span * w[k] / tot
        lo, hi = (0.4, 2.5) if exp >= 75 else (0.2, 4.0)
        if not lo <= got / max(exp, 1.0) <= hi:
            return None
    cuts = [0] + [int(p) * win for p in picks] + [len(a)]
    return [pcm[cuts[k] * 2: cuts[k + 1] * 2] for k in range(n)]


_batch_jobs: dict[str, asyncio.Task] = {}
_batch_skip: dict[str, float] = {}
_batch_pages: dict[tuple, float] = {}
_batch_sem = asyncio.Semaphore(2)


def gemini_batch(items: list[tuple[str, str]], voice: str, lang: str) -> None:
    """items: [(kesh kaliti, gap)]. Gaplarni ~GEMINI_BATCH_CHARS lik bo'laklarga yig'ib, har biri uchun
    bitta Gemini so'rovi yuboradi; natijani gaplarga kesib, har gapni o'z kaliti bilan keshlaydi."""
    now = time.time()
    todo = [(k, t) for k, t in items if k not in _batch_jobs and _batch_skip.get(k, 0) < now and not has_audio(k)]
    chunks, cur, size = [], [], 0
    for k, t in todo:
        if cur and size + len(t) > GEMINI_BATCH_CHARS:
            chunks.append(cur)
            cur, size = [], 0
        cur.append((k, t))
        size += len(t) + 1
    if cur:
        chunks.append(cur)

    async def run(chunk: list[tuple[str, str]]):
        try:
            async with _batch_sem:
                raw = await gemini_tts.audio("\n".join(t for _, t in chunk), voice, lang, batch=True)
            TTS_STATS["gemini_bet_sorov"] += 1

            def cut_and_save() -> bool:
                import io
                import wave
                with wave.open(io.BytesIO(raw)) as wf:
                    ch, sw, rate, frames = wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.readframes(wf.getnframes())
                if sw != 2 or ch != 1:
                    return False
                parts = split_speech(frames, rate, [t for _, t in chunk])
                if parts is None:
                    return False
                for (k, t), p in zip(chunk, parts):
                    audio, ext = wav_to_mp3(pcm_to_wav(p, rate))
                    _save_audio(k, audio, ext, t, lang, voice)
                return True

            if await run_in_threadpool(cut_and_save):
                TTS_STATS["gemini_bet_gap"] += len(chunk)
            else:
                TTS_STATS["gemini_bet_kesilmadi"] += 1
                log.warning("Gemini bet ovozi gaplarga kesilmadi (%d gap) — bu gaplar zaxira ovozda", len(chunk))
                for k, _ in chunk:
                    _batch_skip[k] = time.time() + 6 * 3600
        except TTSUnavailable as exc:
            log.info("Gemini bet ovozi: %s", exc)
        except Exception as exc:
            log.warning("Gemini bet ovozi xatosi: %r", exc)
        finally:
            for k, _ in chunk:
                _batch_jobs.pop(k, None)

    for chunk in chunks:
        t = asyncio.create_task(run(chunk))
        t.add_done_callback(lambda x: x.cancelled() or x.exception())
        for k, _ in chunk:
            _batch_jobs[k] = t


def schedule_page_voice(tr: "Translator", book_id: int, idx: int, lang: str, gender: str) -> None:
    """Shu bet va keyingi betning ovozini fonda, bet-bet qilib Gemini'da tayyorlaydi."""
    if not (GEMINI_BATCH and USE_GEMINI_TTS) or DEMO_MODE or not gemini_tts.available():
        return
    sig = (book_id, idx, lang, gender)
    now = time.time()
    if _batch_pages.get(sig, 0) > now:
        return
    _batch_pages[sig] = now + 300
    if len(_batch_pages) > 5000:
        for k in [k for k, t in _batch_pages.items() if t < now]:
            _batch_pages.pop(k, None)

    async def work():
        db = SessionLocal()
        try:
            def plan():
                book = db.get(Book, book_id)
                page = db.scalar(select(Segment.page).where(Segment.book_id == book_id, Segment.idx == idx))
                if book is None or page is None:
                    return None, []
                rows = db.execute(select(Segment.idx, Segment.page).where(
                    Segment.book_id == book_id, Segment.idx >= idx, Segment.idx <= idx + 12,
                    Segment.page <= page + 1).order_by(Segment.idx)).all()
                return book, [(i, p) for i, p in rows]
            book, idxs = await run_in_threadpool(plan)
            if book is None:
                return
            speak = book.src_lang if lang == "orig" else lang
            provider, voice = voice_chain(speak, gender)[0]
            if provider != "gemini":
                return
            items = []
            for i, pg in idxs:
                try:
                    sents = await sentences_of(db, tr, book, i, lang)
                except Exception as exc:
                    log.info("Bet ovozi uchun tarjima kutilmoqda (%s): %r", i, exc)
                    break
                for s in sents:
                    text = normalize_uz_speech(s) if speak == "uz" else s
                    note_meta(text, speak, book.title, book.file_hash, pg, i)
                    items.append((_tts_key("gemini", voice, text, speak), text))
            if items:
                gemini_batch(items, voice, speak)
        except Exception as exc:
            log.warning("Bet ovozini rejalash xatosi: %r", exc)
        finally:
            db.close()

    t = asyncio.create_task(work())
    t.add_done_callback(lambda x: x.cancelled() or x.exception())


async def synthesize(text: str, lang: str, gender: str, fast: bool = False) -> tuple[Path, str]:
    """Gap ovozini yaratadi va diskda keshlaydi. Qaytaradi: (fayl, media turi).
    Provayderlar navbat bilan: Gemini -> NeuronAI -> Edge. Oxirgisi bepul va doim bor.
    fast=True — hozir o'qilishi kerak bo'lgan gap: Gemini GEMINI_FAST_WAIT soniyada ulgurmasa,
    shu gap Edge'da o'qiladi (o'qish to'xtamaydi), Gemini esa fonda tayyorlashda davom etadi."""
    for provider, voice in voice_chain(lang, gender):
        key = _tts_key(provider, voice, text, lang)
        if found := await cached_any(key):
            return found
        if provider == "gemini" and not DEMO_MODE:
            if GEMINI_BATCH:
                task = _batch_jobs.get(key)
                if task is None and not fast and gemini_tts.available() and _batch_skip.get(key, 0) < time.time():
                    await asyncio.sleep(0.6)  # bet rejasi endi tuzilayotgan bo'lishi mumkin
                    task = _batch_jobs.get(key)
                if task is None:
                    continue  # bet so'rovi yo'q yoki kesilmadi — limitni gapma-gap sarflamaymiz, zaxira ovoz
                try:
                    await (asyncio.wait_for(asyncio.shield(task), GEMINI_FAST_WAIT) if fast else asyncio.shield(task))
                except asyncio.TimeoutError:
                    TTS_STATS["gemini_kechikdi"] += 1
                    continue
                except Exception:
                    continue
                if found := _cached(key):
                    TTS_STATS["gemini"] += 1
                    return found
                continue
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
            return _save_audio(key, audio, ext, text, lang, voice)
    raise AppError("tts_failed", "Ovoz yaratib bo'lmadi.", 502)


# =====================================================================  O'QISH MANTIG'I

tr_locks = KeyedLocks()
_page_cache: dict[tuple[int, int], int | None] = {}


async def page_of(db: Session, book_id: int, idx: int) -> int | None:
    k = (book_id, idx)
    if k not in _page_cache:
        if len(_page_cache) > 50000:
            _page_cache.clear()
        _page_cache[k] = await in_db(db, lambda: db.scalar(
            select(Segment.page).where(Segment.book_id == book_id, Segment.idx == idx)))
    return _page_cache[k]


TR_STATS = {"tarjima_qilindi": 0, "umumiy_keshdan": 0, "oldindan_tarjima_xato": 0}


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
    await ensure_text(db, book_id, idx)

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
        src_hash = hashlib.sha256(f"{lang}|{text}".encode()).hexdigest()

        def shared():  # shu matn (boshqa foydalanuvchi yuklagan xuddi shu kitobda) allaqachon tarjima qilinganmi
            row = db.get(SharedTranslation, (src_hash, lang))
            if row is None or not translation_ok(text, row.sentences, lang):
                return None
            db.add(Translation(book_id=book_id, idx=idx, lang=lang, sentences=row.sentences))
            try:
                db.commit()
            except IntegrityError:
                db.rollback()
            return row.sentences

        if (sh := await in_db(db, shared)) is not None:
            TR_STATS["umumiy_keshdan"] += 1
            return sh
        res = await tr.translate(text, prev, lang)  # bu paytda baza ulanishi band qilinmaydi
        TR_STATS["tarjima_qilindi"] += 1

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
            if book.src_lang != lang and res["sentences"] and translation_ok(text, res["sentences"], lang):
                try:
                    page = db.scalar(select(Segment.page).where(Segment.book_id == book_id, Segment.idx == idx))
                    db.merge(SharedTranslation(src_hash=src_hash, lang=lang, sentences=res["sentences"],
                                               title=(book.title or "")[:300], page=page))
                    db.commit()
                except Exception as exc:
                    db.rollback()
                    log.info("Umumiy tarjima keshiga yozilmadi: %r", exc)
            return book.src_lang

        return to_sentences(text) if await in_db(db, store) == lang else res["sentences"]


# =====================================================================  SKANER QILINGAN KITOB (OCR, Gemini)
OCR_MODEL = env("GEMINI_OCR_MODEL", GEMINI_MODEL)
OCR_DELAY = float(env("OCR_DELAY", "4"))  # bepul limitga urilmaslik uchun sahifalar orasidagi pauza
OCR_PROMPT = ("This is a scanned page of a book. Transcribe ALL of its text exactly as printed, in the original "
              "language and script. Do not translate, do not summarise, do not add comments. Join words broken by "
              "hyphens at line ends. Separate paragraphs with a blank line. Skip page numbers and running "
              "headers/footers. If the page has no text, output nothing. Output only the text.")
ocr_locks = KeyedLocks()
_ocr_tasks: dict[int, asyncio.Task] = {}


def render_page(pdf: bytes, page_no: int) -> bytes:
    import pymupdf

    with pymupdf.open(stream=pdf, filetype="pdf") as doc:
        pix = doc[page_no - 1].get_pixmap(dpi=130, colorspace=pymupdf.csGRAY)
        return pix.tobytes("jpeg", jpg_quality=70)


async def gemini_ocr(jpeg: bytes) -> str:
    if DEMO_MODE:
        return "Bu skaner qilingan sahifaning matni. Dastur uni rasmdan tanib oldi. Endi uni ovoz bilan o'qish mumkin."
    if not GEMINI_API_KEY:
        raise AppError("ocr_failed", "Skaner sahifani o'qish uchun serverda Gemini kaliti kerak.", 503)
    body = {"contents": [{"parts": [{"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(jpeg).decode()}},
                                    {"text": OCR_PROMPT}]}],
            "generationConfig": {"temperature": 0, "maxOutputTokens": 4096}}
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{OCR_MODEL}:generateContent"
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(90.0, connect=10.0)) as c:
            r = await c.post(url, headers={"x-goog-api-key": GEMINI_API_KEY}, json=body)
    except httpx.HTTPError as exc:
        raise AppError("ocr_failed", "Skaner sahifani o'qib bo'lmadi: internet xatosi.", 502) from exc
    if r.status_code == 429:
        raise AppError("ocr_limit", "Skaner sahifani o'qib bo'lmadi: Gemini limiti tugadi. Birozdan keyin qayta urinib ko'ring.", 429)
    if r.status_code != 200:
        log.warning("OCR xatosi %s: %s", r.status_code, r.text[:300])
        raise AppError("ocr_failed", "Skaner sahifani o'qib bo'lmadi. Birozdan keyin qayta urinib ko'ring.", 502)
    try:
        parts = r.json()["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    except (KeyError, IndexError, ValueError):
        text = ""  # bo'sh sahifa yoki xavfsizlik filtri
    text = re.sub(r"[ \t]*\n[ \t]*\n\s*", "\n\n", text.strip())
    return re.sub(r"(?<!\n)\n(?!\n)", " ", text)


async def ocr_page(book_id: int, idx: int) -> None:
    """Bitta sahifani taniydi va bazaga yozadi (allaqachon tanilgan bo'lsa — hech narsa qilmaydi)."""
    async with ocr_locks(f"{book_id}:{idx}"):
        def load():
            with SessionLocal() as db:
                seg = db.scalar(select(Segment).where(Segment.book_id == book_id, Segment.idx == idx))
                if seg is None or seg.text:
                    return None, None
                return seg.page, db.scalar(select(Scan.data).where(Scan.book_id == book_id))

        page, data = await run_in_threadpool(load)
        if page is None:
            return
        text = ""
        if data is not None:
            jpeg = await run_in_threadpool(render_page, data, page)
            text = await gemini_ocr(jpeg)

        def save():
            with SessionLocal() as db:
                seg = db.scalar(select(Segment).where(Segment.book_id == book_id, Segment.idx == idx))
                if seg is None:
                    return
                seg.text = text or NO_TEXT_PAGE
                if (sc := db.get(Scan, book_id)) is not None:
                    sc.done = min(sc.total, sc.done + 1)
                    sc.failed = ""
                    if sc.done >= sc.total:
                        db.delete(sc)  # hammasi tanildi — PDF faylni bazadan o'chiramiz
                db.commit()

        await run_in_threadpool(save)


async def ensure_text(db: Session, book_id: int, idx: int) -> None:
    """O'qishdan oldin: skaner sahifa hali tanilmagan bo'lsa — darhol taniymiz."""
    if await in_db(db, lambda: segment_of(db, book_id, idx).text) == "":
        await ocr_page(book_id, idx)
        await in_db(db, db.expire_all)


async def _ocr_worker(book_id: int) -> None:
    fails = 0
    try:
        while True:
            def next_idx():
                with SessionLocal() as db:
                    if db.get(Scan, book_id) is None:
                        return None
                    return db.scalar(select(Segment.idx).where(Segment.book_id == book_id, Segment.text == "")
                                     .order_by(Segment.idx).limit(1))

            idx = await run_in_threadpool(next_idx)
            if idx is None:
                return
            try:
                await ocr_page(book_id, idx)
                fails = 0
                await asyncio.sleep(OCR_DELAY)
            except AppError as exc:
                fails += 1
                def note():
                    with SessionLocal() as db:
                        if (sc := db.get(Scan, book_id)) is not None:
                            sc.failed = exc.detail[:300]
                            db.commit()
                await run_in_threadpool(note)
                if fails >= 12:
                    log.warning("OCR to'xtatildi (kitob %s): %s", book_id, exc.detail)
                    return
                await asyncio.sleep(min(600, 30 * fails))  # limit — kutib, qayta urinamiz
    except Exception as exc:
        log.error("OCR ishchi xatosi (kitob %s): %r", book_id, exc)
    finally:
        _ocr_tasks.pop(book_id, None)


def start_ocr(book_id: int) -> None:
    if (t := _ocr_tasks.get(book_id)) is None or t.done():
        _ocr_tasks[book_id] = asyncio.create_task(_ocr_worker(book_id))


def resume_ocr() -> None:
    with SessionLocal() as db:
        for bid in db.scalars(select(Scan.book_id)):
            start_ocr(bid)


# ---- Oldindan tarjima: o'qilayotgan betdan keyingi PREFETCH_PAGES betni fonda tarjima qilib qo'yadi,
# shunda keyingi betga o'tganda kutish bo'lmaydi. Har kitob+til uchun bitta ishchi, ketma-ket (limitga urilmaslik uchun).
PREFETCH_PAGES = int(env("PREFETCH_PAGES", "8"))
PREFETCH_MAX_SEGS = 80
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
                        for attempt in range(4):  # tarmoq/limit xatosida biroz kutib qayta urinadi
                            try:
                                await sentences_of(db, tr, book, i, lang)
                                break
                            except AppError as exc:
                                if exc.status == 404:
                                    return
                                err = exc
                            except Exception as exc:
                                err = exc
                            TR_STATS["oldindan_tarjima_xato"] += 1
                            if attempt == 3:
                                log.warning("Oldindan tarjima to'xtadi (%s, %s-bo'lak): %r", lang, i, err)
                                return
                            await asyncio.sleep((5, 15, 40)[attempt])
                    finally:
                        db.close()
                await asyncio.sleep(0.3)
            else:
                if _prefetch[key]["from"] == start:
                    return
    finally:
        _prefetch.pop(key, None)


# ---- Oldindan OVOZ: o'qilayotgan betdan keyingi VOICE_PAGES betning ovozi serverda fonda tayyorlanib,
# bazada saqlanadi. Bir bet tugab keyingisiga o'tilganda oyna yana bir bet oldinga suriladi.
# Tayyor ovoz umumiy: shu kitobni (shu til va ovozda) boshqa telefonda ochgan ham darhol eshitadi.
VOICE_PAGES = int(env("VOICE_PAGES", "8"))
_vprefetch: dict[tuple, dict] = {}
_vprefetch_sem = asyncio.Semaphore(2)
VOICE_STATS = {"tayyorlandi": 0, "bor_edi": 0, "xato": 0}


def schedule_voice_prefetch(tr: "Translator", book_id: int, idx: int, lang: str, gender: str) -> None:
    if VOICE_PAGES <= 0 or DEMO_MODE:
        return
    key = (book_id, lang, gender)
    if (st := _vprefetch.get(key)) is not None:
        st["from"] = max(st["from"], idx)
        return
    st = _vprefetch[key] = {"from": idx}
    t = st["task"] = asyncio.create_task(_voice_worker(tr, book_id, lang, gender, key))
    t.add_done_callback(lambda x: x.cancelled() or x.exception())


def _voice_plan(book_id: int, start: int) -> tuple[Book | None, list[tuple[int, int]]]:
    with SessionLocal() as db:
        book = db.get(Book, book_id)
        page = db.scalar(select(Segment.page).where(Segment.book_id == book_id, Segment.idx == start))
        if book is None or page is None:
            return None, []
        rows = db.execute(select(Segment.idx, Segment.page).where(
            Segment.book_id == book_id, Segment.idx >= start, Segment.idx <= start + 120,
            Segment.page <= page + VOICE_PAGES).order_by(Segment.idx)).all()
        db.expunge(book)
        return book, [(i, p) for i, p in rows]


_vcovered: dict[tuple, set[int]] = {}


async def _voice_worker(tr: "Translator", book_id: int, lang: str, gender: str, key: tuple) -> None:
    try:
        while True:
            start = _vprefetch[key]["from"]
            book, idxs = await run_in_threadpool(_voice_plan, book_id, start)
            if book is None:
                return
            cov = _vcovered.setdefault(key, set())
            idxs = [(i, pg) for i, pg in idxs if i not in cov]  # allaqachon tayyorlangan bo'laklarni qayta ko'rmaymiz
            if not idxs:
                return
            speak = book.src_lang if lang == "orig" else lang
            provider, voice = voice_chain(speak, gender)[0]
            use_batch = provider == "gemini" and GEMINI_BATCH and USE_GEMINI_TTS
            pending: list[str] = []
            moved = False

            async def flush():
                if not pending:
                    return
                if use_batch and gemini_tts.available():  # bet usuli: ~1 bet = 1 so'rov
                    gemini_batch([(_tts_key("gemini", voice, t, speak), t) for t in pending], voice, speak)
                for t in pending:
                    if has_audio(_tts_key(provider, voice, t, speak)):
                        VOICE_STATS["bor_edi"] += 1
                        continue
                    async with _vprefetch_sem:
                        try:
                            await synthesize(t, speak, gender, fast=False)
                            VOICE_STATS["tayyorlandi"] += 1
                        except Exception as exc:
                            VOICE_STATS["xato"] += 1
                            log.info("Oldindan ovoz xatosi: %r", exc)
                            await asyncio.sleep(3)
                    await asyncio.sleep(0.05)
                pending.clear()

            for i, pg in idxs:
                if _vprefetch[key]["from"] > start + 2:
                    moved = True  # o'quvchi oldinga ketdi — oynani suramiz
                    break
                db = SessionLocal()
                try:
                    bk = await in_db(db, lambda: db.get(Book, book_id))
                    if bk is None:
                        return
                    sents = await sentences_of(db, tr, bk, i, lang)
                except Exception as exc:
                    log.info("Oldindan ovoz: tarjima kutilmoqda (%s): %r", i, exc)
                    await flush()
                    return
                finally:
                    db.close()
                for s in sents:
                    t = normalize_uz_speech(s) if speak == "uz" else s
                    note_meta(t, speak, book.title, book.file_hash, pg, i)
                    pending.append(t)
                if sum(len(t) for t in pending) >= GEMINI_BATCH_CHARS - 400:
                    await flush()
                cov.add(i)
            await flush()
            if not moved and _vprefetch[key]["from"] <= start + 2:
                return
    finally:
        _vprefetch.pop(key, None)


def warm_book(book_id: int, lang: str = "uz") -> None:
    """Kitob yuklanishi bilan birinchi betlar o'zbekchaga fonda tarjima qilinadi (umumiy keshda bo'lsa — darhol),
    shunda ▶ bosilganda "Tarjima qilinmoqda…" kutilmaydi."""
    tr = THEME_CTX.get("tr")
    if tr is None:
        return

    async def work():
        db = SessionLocal()
        try:
            book = await in_db(db, lambda: db.get(Book, book_id))
            if book is None:
                return
            await sentences_of(db, tr, book, 0, lang)
            if book.src_lang != lang:
                schedule_prefetch(tr, book_id, 0, lang)
        except Exception as exc:
            log.info("Kitobni oldindan tayyorlash: %r", exc)
        finally:
            db.close()

    t = asyncio.create_task(work())
    t.add_done_callback(lambda x: x.cancelled() or x.exception())


def book_version(b: Book) -> str:
    # .2 — gap bo'lish qoidasi o'zgardi; n/e — ovoz provayderi. O'zgarsa, brauzerdagi eski audio ishlatilmaydi
    return f"{b.file_hash[:12]}.3{TTS_PROVIDER[:1]}"


def _ocr_info(b: Book) -> dict | None:
    try:
        sc = b.scan
    except Exception:
        return None
    return {"done": sc.done, "total": sc.total, "failed": sc.failed} if sc is not None else None


def book_json(b: Book) -> dict:
    return {"id": b.id, "v": book_version(b),"title": b.title, "pages": b.pages, "seg_count": b.seg_count, "src_lang": b.src_lang,
            "src_name": b.src_name, "pos_seg": b.pos_seg, "pos_sent": b.pos_sent, "finished": b.finished,
            "ocr": _ocr_info(b)}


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
        migrate_columns()
        app.state.jwt_secret = load_jwt_secret()
    except Exception as exc:
        log.error("Bazaga ulanib bo'lmadi (DATABASE_URL ni tekshiring): %r", exc)
        raise
    app.state.tr = Translator()
    THEME_CTX["tr"] = app.state.tr
    cleaner = asyncio.create_task(housekeeping())
    try:
        await run_in_threadpool(resume_ocr)  # server qayta yonsa — skaner kitoblar davom etadi
        asyncio.create_task(tg_setup())
        asyncio.create_task(quote_music_path())
        asyncio.create_task(asyncio.to_thread(_db_load_keys))
    except Exception as exc:
        log.warning("OCR davom ettirilmadi: %r", exc)
    yield
    cleaner.cancel()
    with suppress(asyncio.CancelledError):
        await cleaner
    await app.state.tr.http.aclose()


app = FastAPI(title="Kitobxon", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


ISOLATE = env("ISOLATE", "0") == "1"


@app.middleware("http")
async def _no_cache(request: Request, call_next):
    resp = await call_next(request)
    path = request.url.path
    if path == "/" or (path.startswith("/api/") and "/audio/" not in path and path != "/api/library/cover"):
        resp.headers["Cache-Control"] = "no-store"
    if ISOLATE and (path == "/" or path.startswith("/gp/")):
        # "cross-origin isolated" sahifa: telefon ovozi bir nechta yadroda ishlaydi. Ba'zi telefon brauzerlarida
        # bu sarlavhalar ovoz dasturini (worker) umuman to'xtatib qo'ydi — shuning uchun standart holatda o'chiq.
        resp.headers["Cross-Origin-Opener-Policy"] = "same-origin"
        resp.headers["Cross-Origin-Embedder-Policy"] = "credentialless"
        resp.headers["Cross-Origin-Resource-Policy"] = "same-origin"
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


# =====================================================================  ILOVA (PWA / APK)
# Telefonga o'rnatiladigan ilova: manifest, service worker, belgilar. APK — pwabuilder.com orqali shu saytdan.
ICON_PNG = {
    192: base64.b64decode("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"),
    512: base64.b64decode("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"),
}
ICON_TYPE = {n: "image/png" if b[:4] == b"\x89PNG" else "image/jpeg" for n, b in ICON_PNG.items()}
ASSETLINKS_SHA256 = env("ASSETLINKS_SHA256")  # PWABuilder bergan SHA-256 barmoq izi (APK'da manzil qatori chiqmasin)
ANDROID_PACKAGE = env("ANDROID_PACKAGE", "uz.kitobxon.app")

MANIFEST = {
    "id": "/", "name": "Kitobxon — ovozli kitoblar", "short_name": "Kitobxon",
    "description": "PDF va dunyo kitoblarini o'zbekcha va boshqa tillarda ovoz bilan o'qib beradi.",
    "start_url": "/?source=app", "scope": "/", "display": "standalone", "orientation": "portrait",
    "background_color": "#0b1a3a", "theme_color": "#0f4f55", "lang": "uz", "dir": "ltr",
    "categories": ["books", "education"],
    "icons": [{"src": f"/icon-{n}.png", "sizes": f"{n}x{n}", "type": ICON_TYPE[n], "purpose": p}
              for n in (192, 512) for p in ("any", "maskable")],
}

SW_JS = r"""
const C='kitobxon-v3';
self.addEventListener('install',e=>{e.waitUntil(caches.open(C).then(c=>c.addAll(['/','/icon-192.png','/icon-512.png'])).then(()=>self.skipWaiting()))});
self.addEventListener('activate',e=>{e.waitUntil(caches.keys().then(ks=>Promise.all(ks.filter(k=>k.startsWith('kitobxon-')&&k!==C).map(k=>caches.delete(k)))).then(()=>self.clients.claim()))});
self.addEventListener('fetch',e=>{const r=e.request,u=new URL(r.url);
 if(r.method!=='GET'||u.origin!==location.origin||u.pathname.startsWith('/api/'))return;
 // sahifa: avval internetdan (doim yangi versiya), internet yo'q bo'lsa — saqlangan nusxa
 e.respondWith(fetch(r).then(res=>{if(res.ok&&(u.pathname==='/'||u.pathname.startsWith('/icon-')||u.pathname.startsWith('/gp/'))){const cp=res.clone();caches.open(C).then(c=>c.put(u.pathname==='/'?'/':r,cp))}return res})
  .catch(()=>caches.match(u.pathname==='/'?'/':r).then(m=>m||new Response('Internet yo\'q',{status:503,headers:{'Content-Type':'text/plain; charset=utf-8'}}))))});
"""


@app.get("/manifest.webmanifest", include_in_schema=False)
def manifest():
    return JSONResponse(MANIFEST, media_type="application/manifest+json", headers={"Cache-Control": "public, max-age=3600"})



# ---------- o'zbekcha ovoz telefonda: Gapiring (kod — MIT, model — CC BY 4.0, Gapi; Kyutai Pocket TTS asosida) ----------
GP_FILES = {'index.js': '// Gapiring: Uzbek text-to-speech in the browser and in Node, on the CPU (onnxruntime-web, WebAssembly).\n//\n//   import { Gapiring } from "gapiring";\n//   const tts = await Gapiring.load();                                   // Edge model, fetched once\n//   for await (const chunk of tts.stream("Assalomu alaykum!", { voice: "f1", role: "assistant", manner: "warm" })) play(chunk);\nimport * as ort from "/gp/ort/ort.wasm.min.mjs";\nimport { UnigramTokenizer, pocketText, splitText, tagsFor, ROLES, MANNERS, ROLE_MANNERS, PACES, PACE_MANNERS, PIECE } from "./text.js";\nimport { GapiringNano, NANO_REPO } from "./nano.js";\n\nexport { ROLES, ROLE_MANNERS, PACES, PACE_MANNERS, tagsFor, splitText };\nexport const REPO = "islomov/gapi-uz-gapiring-v2";\nexport const MODELS = ["edge", "large", "nano"];\nexport { NANO_REPO };\nexport const VOICES = ["f1", "m1"];\nexport const SAMPLE_RATE = 24000;\nexport const manners = (role) => ROLE_MANNERS[role];\nconst GRAPHS = ["text_conditioner", "flow_lm_main", "flow_lm_flow", "mimi_decoder"];\nconst isNode = typeof process !== "undefined" && !!process.versions?.node && typeof window === "undefined";\n\nfunction mulberry32(seed) {\n  return () => { seed |= 0; seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);\n    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };\n}\n\n// A reader of the model files: an https base is fetched, anything else is a folder on disk (Node).\nasync function reader(base) {\n  if (/^https?:/.test(base)) {\n    return async (name, onProgress) => {\n      const r = await fetch(base + name);\n      if (!r.ok) throw new Error(`${base + name}: HTTP ${r.status}`);\n      if (!onProgress || !r.body) return new Uint8Array(await r.arrayBuffer());\n      const total = Number(r.headers.get("content-length")) || 0, parts = [];\n      let got = 0;\n      for (const rd = r.body.getReader(); ;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); got += value.length; onProgress(name, got, total); }\n      const buf = new Uint8Array(got); let o = 0; for (const p of parts) { buf.set(p, o); o += p.length; }\n      return buf;\n    };\n  }\n  if (!isNode) throw new Error(`base ${base}: a folder path works only in Node; give an https URL`);\n  const fs = await import(/* webpackIgnore: true */ "node:fs/promises"), path = await import(/* webpackIgnore: true */ "node:path");\n  return async (name) => new Uint8Array(await fs.readFile(path.join(base, name)));\n}\n\nexport class Gapiring {\n  // model: "edge" (Gapiring Edge v2, int8), "large" (Gapiring Large v2, int8) or "nano" (Gapiring Nano: one voice, no\n  // roles or manners, see nano.js). base: where the model folder is, an https URL ending in "/" or,\n  // in Node, a folder; the default is the public repository. threads: WebAssembly threads (a browser page must be\n  // cross-origin isolated for more than one). onProgress(file, bytes, total) while downloading.\n  static async load({ model = "edge", base, threads, onProgress } = {}) {\n    if (!MODELS.includes(model)) throw new Error(`model ${model}: choose from ${MODELS}`);\n    const cores = isNode ? (await import(/* webpackIgnore: true */ "node:os")).cpus().length : globalThis.navigator?.hardwareConcurrency || 2;\n    ort.env.wasm.numThreads = threads ?? (isNode || globalThis.crossOriginIsolated ? Math.min(4, cores) : 1);\n    if (model === "nano") return GapiringNano.load(await reader(base ?? `https://huggingface.co/${NANO_REPO}/resolve/main/`), onProgress);\n    const read = await reader(base ?? `https://huggingface.co/${REPO}/resolve/main/${model}/`);\n    const text = (u8) => new TextDecoder().decode(u8);\n    const tts = new Gapiring();\n    tts.model = model;\n    tts.meta = JSON.parse(text(await read("bundle.json")));\n    tts.tok = new UnigramTokenizer(JSON.parse(text(await read("tokenizer.json"))));\n    tts.s = {};\n    for (const n of GRAPHS) tts.s[n] = await ort.InferenceSession.create(await read(`${n}_int8.onnx`, onProgress), { executionProviders: ["wasm"], graphOptimizationLevel: "all" });\n    tts.voices = {};\n    for (const [v, shape] of Object.entries(tts.meta.voice_shapes)) {\n      const u8 = await read(`voices/${v}.bin`);\n      tts.voices[v] = { emb: new ort.Tensor("float32", new Float32Array(u8.buffer, u8.byteOffset, u8.byteLength / 4), shape), state: null };\n    }\n    tts.ldim = tts.meta.latent_dim; tts.dim = tts.meta.conditioning_dim;\n    return tts;\n  }\n\n  #state(manifest) {\n    return manifest.map((m) => {\n      const size = m.shape.reduce((a, b) => a * b, 1);\n      if (m.dtype === "int64") return new ort.Tensor("int64", new BigInt64Array(size), m.shape);\n      if (m.dtype === "bool") return new ort.Tensor("bool", new Uint8Array(size).fill(m.fill === "ones" ? 1 : 0), m.shape);\n      return new ort.Tensor("float32", new Float32Array(size), m.shape);\n    });\n  }\n\n  async #main(sequence, textEmb, states) {\n    const feed = { sequence, text_embeddings: textEmb }, man = this.meta.flow_lm_state_manifest;\n    man.forEach((m, i) => { feed[m.input_name] = states[i]; });\n    const out = await this.s.flow_lm_main.run(feed);\n    return [out.conditioning, out.eos_logit.data[0], man.map((m) => out[m.output_name])];\n  }\n\n  async #voice(v) {\n    const voice = this.voices[v];\n    if (!voice) throw new Error(`voice ${v}: choose from ${Object.keys(this.voices)}`);\n    voice.state ??= (await this.#main(new ort.Tensor("float32", new Float32Array(0), [1, 0, this.ldim]), voice.emb, this.#state(this.meta.flow_lm_state_manifest)))[2];\n    return voice.state;\n  }\n\n  // The token ids the model reads for a line (role and manner by name; pace, serious, hesitant as in tagsFor).\n  tokens(text, { role = "assistant", manner, pace, serious, hesitant } = {}) {\n    let t = pocketText(text, tagsFor(role, manner, { pace, serious, hesitant }));\n    if (!".!?…".includes(t[t.length - 1])) t += ".";\n    return this.tok.encode(t);\n  }\n\n  // Float32Array chunks (24 kHz mono) of one sentence or short paragraph, as they are made: the first after one\n  // frame (80 ms of audio), then every chunkFrames frames. signal: an AbortSignal stops the line.\n  // A text of any length: a longer one is spoken piece by piece (splitText), `pause` seconds of silence apart.\n  async *stream(text, options = {}) {\n    tagsFor(options.role ?? "assistant", options.manner, options);   // a wrong name fails before any audio\n    const pieces = splitText(text, ...(PIECE[options.role] ?? [])), gap = Math.round((options.pause ?? 0.25) * SAMPLE_RATE);\n    for (let i = 0; i < pieces.length && !options.signal?.aborted; i++) {\n      if (i && gap) yield new Float32Array(gap);\n      yield* this.#line(pieces[i], options);\n    }\n  }\n\n  // One sentence or a short paragraph.\n  async *#line(text, { voice = "f1", role = "assistant", manner, pace, serious, hesitant, seed = 1, chunkFrames = 3, signal } = {}) {\n    const m = this.meta, rand = mulberry32(seed), std = Math.sqrt(m.temperature);\n    const ids = this.tokens(text, { role, manner, pace, serious, hesitant });\n    const emb = (await this.s.text_conditioner.run({ token_ids: new ort.Tensor("int64", BigInt64Array.from(ids.map(BigInt)), [1, ids.length]) })).text_embeddings;\n    let st = (await this.#main(new ort.Tensor("float32", new Float32Array(0), [1, 0, this.ldim]), emb, await this.#voice(voice)))[2];\n    const maxGen = Math.floor((ids.length / m.tokens_per_second_estimate + m.gen_seconds_padding) * m.frame_rate);\n    const after = (text.split(/\\s+/).filter(Boolean).length <= 4 ? 3 : 1) + 2;\n    let dstate = this.#state(m.mimi_state_manifest);\n    let seq = new ort.Tensor("float32", new Float32Array(this.ldim).fill(NaN), [1, 1, this.ldim]);\n    const emptyTxt = new ort.Tensor("float32", new Float32Array(0), [1, 0, this.dim]);\n    const s0 = new ort.Tensor("float32", new Float32Array([0]), [1, 1]), s1 = new ort.Tensor("float32", new Float32Array([1]), [1, 1]);\n    let pending = [], eosStep = null, first = true;\n    const decode = async (lat) => {\n      const data = new Float32Array(lat.length * this.ldim); lat.forEach((l, i) => data.set(l, i * this.ldim));\n      const feed = { latent: new ort.Tensor("float32", data, [1, lat.length, this.ldim]) };\n      m.mimi_state_manifest.forEach((x, i) => { feed[x.input_name] = dstate[i]; });\n      const out = await this.s.mimi_decoder.run(feed);\n      dstate = m.mimi_state_manifest.map((x) => out[x.output_name]);\n      const audio = new Float32Array(out.audio.data);\n      if (first) { const n = Math.min(m.fade_in_samples, audio.length); for (let i = 0; i < n; i++) audio[i] *= i / m.fade_in_samples; first = false; }\n      return audio;\n    };\n    for (let step = 0; step < maxGen && !signal?.aborted; step++) {\n      const [cond, eos, ns] = await this.#main(seq, emptyTxt, st);\n      st = ns;\n      if (eos > m.eos_threshold && eosStep === null && step >= m.min_frames_before_eos) eosStep = step;\n      if (eosStep !== null && step >= eosStep + after) break;\n      const noise = new Float32Array(this.ldim);\n      for (let i = 0; i < this.ldim; i += 2) {   // Box-Muller pairs\n        const u = Math.max(rand(), 1e-12), v = rand(), r = Math.sqrt(-2 * Math.log(u)) * std;\n        noise[i] = r * Math.cos(2 * Math.PI * v); if (i + 1 < this.ldim) noise[i + 1] = r * Math.sin(2 * Math.PI * v);\n      }\n      const flow = (await this.s.flow_lm_flow.run({ c: cond, s: s0, t: s1, x: new ort.Tensor("float32", noise, [1, this.ldim]) })).flow_dir.data;\n      const latent = new Float32Array(this.ldim); for (let i = 0; i < this.ldim; i++) latent[i] = noise[i] + flow[i];\n      seq = new ort.Tensor("float32", latent, [1, 1, this.ldim]);\n      pending.push(latent);\n      if (first || pending.length >= chunkFrames) { const a = await decode(pending); pending = []; yield a; }\n    }\n    if (pending.length) yield await decode(pending);\n  }\n\n  // The whole line as one Float32Array.\n  async speak(text, options) {\n    const parts = []; let n = 0;\n    for await (const c of this.stream(text, options)) { parts.push(c); n += c.length; }\n    const out = new Float32Array(n); let o = 0; for (const p of parts) { out.set(p, o); o += p.length; }\n    return out;\n  }\n}\n\n// A 16-bit mono WAV file (Uint8Array) of Float32Array audio.\nexport function wav(audio, sampleRate = SAMPLE_RATE) {\n  const buf = new ArrayBuffer(44 + audio.length * 2), v = new DataView(buf);\n  const str = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };\n  str(0, "RIFF"); v.setUint32(4, 36 + audio.length * 2, true); str(8, "WAVEfmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true);\n  v.setUint16(22, 1, true); v.setUint32(24, sampleRate, true); v.setUint32(28, sampleRate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);\n  str(36, "data"); v.setUint32(40, audio.length * 2, true);\n  for (let i = 0; i < audio.length; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, audio[i])) * 32767, true);\n  return new Uint8Array(buf);\n}\n', 'text.js': '// Text front and tokenizer of Gapiring: punctuation, sound tags, role and manner by name, and a Unigram tokenizer\n// that gives the same ids as the Python runtime (test/tokens.mjs).\nconst EVENTS = { "[laugh]": "§", "[pause]": "¦", "[breath]": "¶", "[sigh]": "¤" };\n// roles and manners by name (the symbols stay in the code): operator, the two assistants, emotional mode, narrator\n// assistant: a lively helper (with { hesitant: true } it hesitates a little, as people do); assistant_formal: the same\n// helper in an even, measured delivery; narrator: reads a longer text aloud, its manner is the genre\nexport const ROLES = { operator: "\\u2460", assistant: "\\u2462", assistant_formal: "\\u2463", emotional: "\\u2461", narrator: "\\u247a" };\nexport const MANNERS = { calm: "\\u2464", neutral: "\\u2472", warm: "\\u2473", cheerful: "\\u2474", empathetic: "\\u2475",\n  dictation: "\\u2476", persuasive: "\\u2477", brisk: "\\u2478", soothing: "\\u2479", angry: "\\u246c", upset: "\\u246e", irritated: "\\u246b", worried: "\\u246d", tired: "\\u2470", sceptical: "\\u246f", confused: "\\u2469", hurried: "\\u246a", joking: "\\u2466", grateful: "\\u2467", curious: "\\u2468", friendly: "\\u2465", elderly: "\\u2471",\n  serious: "\\u247b", book: "\\u247c", article: "\\u247d", news: "\\u247e", tale: "\\u247f" };\nexport const ROLE_MANNERS = { operator: ["neutral", "warm", "cheerful", "empathetic", "calm", "dictation", "persuasive", "brisk", "serious"],\n  assistant: ["neutral", "warm", "cheerful", "empathetic", "calm", "dictation", "soothing", "serious"],\n  assistant_formal: ["neutral", "warm", "cheerful", "empathetic", "calm", "dictation", "soothing", "serious"],\n  narrator: ["book", "article", "news", "tale"],\n  emotional: ["angry", "upset", "irritated", "worried", "tired", "sceptical", "confused", "hurried", "joking", "grateful", "curious", "friendly", "calm", "elderly"] };\nexport const DEFAULT_MANNER = { narrator: "book" };   // every other role: neutral\nexport const PACES = { slow: "\\u2480", fast: "\\u2481" };\n// the manners a pace goes with, by role (the narrator: a slow article, fast news)\nconst PACED = ["neutral", "warm", "cheerful", "calm"];\nexport const PACE_MANNERS = { operator: { slow: [...PACED, "persuasive"], fast: [...PACED, "persuasive"] },\n  assistant: { slow: PACED, fast: PACED }, assistant_formal: { slow: PACED, fast: PACED }, narrator: { slow: ["article"], fast: ["news"] } };\nconst SERIOUS = "\\u247b", HESITANT = "\\u2482", SERIOUS_GENRES = ["article", "news"];\nconst HESITANT_MANNERS = ["neutral", "warm", "cheerful", "empathetic", "calm", "dictation", "soothing"];\n// a piece of a longer text, in characters [limit, hard] (splitText): a short paragraph for the narrator\nexport const PIECE = { narrator: [280, 340] };\n// The symbols the model reads before the text: role, manner (the narrator\'s genre), then one optional mark.\n// pace: "slow" | "fast"; serious: the narrator\'s article and news in a serious tone (the other roles have the manner\n// "serious"); hesitant: the lively assistant with small hesitations.\nexport function tagsFor(role, manner, { pace, serious = false, hesitant = false } = {}) {\n  manner = manner ?? DEFAULT_MANNER[role] ?? "neutral";\n  if (!ROLE_MANNERS[role] || !ROLE_MANNERS[role].includes(manner)) throw new Error(`role/manner ${role}/${manner}: see ROLE_MANNERS`);\n  if ((pace != null) + !!serious + !!hesitant > 1) throw new Error("pace, serious and hesitant do not combine: give one of them");\n  let tags = ROLES[role] + MANNERS[manner];\n  if (pace != null) {\n    if (!PACE_MANNERS[role]?.[pace]?.includes(manner)) throw new Error(`pace ${pace} with ${role}/${manner}: see PACE_MANNERS`);\n    tags += PACES[pace];\n  }\n  if (serious) {\n    if (role !== "narrator" || !SERIOUS_GENRES.includes(manner)) throw new Error("serious: true is for the narrator\'s article and news; the other roles take manner \'serious\'");\n    tags += SERIOUS;\n  }\n  if (hesitant) {\n    if (role !== "assistant" || !HESITANT_MANNERS.includes(manner)) throw new Error("hesitant: true is for role \'assistant\'");\n    tags += HESITANT;\n  }\n  return tags;\n}\nconst MAP = { "…": "...", "«": "", "»": "", \'"\': "", "“": "", "”": "", "„": "", "(": "", ")": "", ":": ",", ";": "," };\n// Uzbek o\' and g\' as phone keyboards and editors write them (U+02BB, U+02BC, curly quotes, a prime, a backtick)\nconst APOSTROPHES = /[\\u02bb\\u02bc\\u2018\\u2019\\u2032\\u02b9`]/g;\n\nexport function pocketText(text, tags = "") {\n  let t = Array.from(text.replace(APOSTROPHES, "\'")).map((c) => (c in MAP ? MAP[c] : c)).join("");\n  t = t.replace(/\\s+[—–-]\\s+|[—–]/g, ", ");\n  t = t.replace(/,(\\s*,)+/g, ",").replace(/\\s+([,.!?])/g, "$1");\n  t = t.split(/\\s+/).filter(Boolean).join(" ");\n  t = t.replace(/\\s*(\\[(?:laugh|pause|breath|sigh)\\])\\s*/g, (_, m) => EVENTS[m]);\n  return tags + t.trim();\n}\n\n// The pieces a longer text is spoken in: the model speaks one sentence or a short paragraph well and loses the thread on\n// more. Sentences are packed into pieces of at most `limit` characters (code points); a text within the limit stays\n// whole; one sentence longer than `hard` is cut at its commas. The same rules, white space included, as the Python,\n// Kotlin and Swift runtimes (test/split.mjs).\nconst WS = "[ \\\\t\\\\n\\\\x0b\\\\f\\\\r\\\\x85\\\\xa0\\\\u1680\\\\u2000-\\\\u200a\\\\u2028\\\\u2029\\\\u202f\\\\u205f\\\\u3000]";\nconst SENTENCE = new RegExp(`([.!?\\\\u2026])["\\\\u201d\\\\u00bb)]*${WS}+|\\\\n+`, "g");\nconst CLAUSE = new RegExp(`([,;:])${WS}+|${WS}+[\\\\u2014\\\\u2013-]${WS}+`, "g");\nconst TRIM = new RegExp(`^${WS}+|${WS}+$`, "g");\nconst TAIL = /[,;:]+$/;\nconst size = (s) => Array.from(s).length;\nfunction cut(pattern, text) {   // the text between the matches; a closing mark stays with what it closes\n  const out = [];\n  let start = 0;\n  for (const m of text.matchAll(pattern)) {\n    out.push(text.slice(start, m.index + (m[1] ? 1 : 0)));\n    start = m.index + m[0].length;\n  }\n  out.push(text.slice(start));\n  return out;\n}\n\nexport function splitText(text, limit = 150, hard = 240) {\n  text = text.replace(TRIM, "");\n  if (size(text) <= limit) return text ? [text] : [];\n  const sentences = [];\n  for (const raw of cut(SENTENCE, text)) {\n    const s = raw.replace(TRIM, "");\n    if (!s) continue;\n    if (size(s) <= hard) { sentences.push(s); continue; }\n    const clauses = cut(CLAUSE, s).map((c) => c.replace(TRIM, "")).filter(Boolean);\n    let part = "";\n    clauses.forEach((c, i) => {\n      const clause = i < clauses.length - 1 ? c.replace(TAIL, "") : c;\n      if (part && size(part) + 2 + size(clause) > limit) { sentences.push(part); part = clause; }\n      else part = part ? `${part}, ${clause}` : clause;\n    });\n    if (part) sentences.push(part);\n  }\n  const pieces = [];\n  for (const s of sentences) {\n    if (pieces.length && size(pieces[pieces.length - 1]) + 1 + size(s) <= limit) pieces[pieces.length - 1] += " " + s;\n    else pieces.push(s);\n  }\n  return pieces;\n}\n\nexport class UnigramTokenizer {\n  constructor(json) {\n    const m = json.model;\n    this.pieces = new Map();\n    let min = Infinity, maxLen = 1;\n    m.vocab.forEach(([p, s], i) => { this.pieces.set(p, [i, s]); if (s < min) min = s; maxLen = Math.max(maxLen, Array.from(p).length); });\n    this.unkScore = min - 10;\n    this.maxLen = maxLen;\n    this.unkId = m.unk_id;\n    this.added = json.added_tokens.map((t) => [t.content, t.id]).sort((a, b) => b[0].length - a[0].length);\n    this.bytes = new Map();\n    for (let b = 0; b < 256; b++) {\n      const p = `<0x${b.toString(16).toUpperCase().padStart(2, "0")}>`;\n      if (this.pieces.has(p)) this.bytes.set(b, this.pieces.get(p)[0]);\n    }\n  }\n\n  viterbi(word) {\n    const chars = Array.from(word), n = chars.length;\n    const best = new Array(n + 1).fill(-Infinity), back = new Array(n + 1);\n    best[0] = 0;\n    for (let i = 0; i < n; i++) {\n      if (best[i] === -Infinity) continue;\n      let any = false, piece = "";\n      for (let j = i; j < Math.min(n, i + this.maxLen); j++) {\n        piece += chars[j];\n        const hit = this.pieces.get(piece);\n        if (hit) {\n          any = any || j === i;\n          const s = best[i] + hit[1];\n          if (s > best[j + 1]) { best[j + 1] = s; back[j + 1] = [i, hit[0]]; }\n        }\n      }\n      if (!any) {   // no piece starts with this character: unknown, later byte fallback\n        const s = best[i] + this.unkScore;\n        if (s > best[i + 1]) { best[i + 1] = s; back[i + 1] = [i, -1]; }\n      }\n    }\n    const out = [];\n    for (let k = n; k > 0; k = back[k][0]) {\n      const [i, id] = back[k];\n      if (id === -1) {\n        const enc = new TextEncoder().encode(chars.slice(i, k).join(""));\n        const ids = Array.from(enc, (b) => this.bytes.get(b) ?? this.unkId);\n        out.push(...ids.reverse());\n      } else out.push(id);\n    }\n    return out.reverse();\n  }\n\n  encodeSegment(seg) {\n    if (!seg) return [];\n    let s = "▁" + seg;                    // Prepend normalizer\n    s = s.replace(/ /g, "▁");              // Metaspace replacement (prepend_scheme always: already starts with ▁)\n    const words = s.split(/(?=▁)/).filter(Boolean);   // split=true: each ▁ starts a new pre-token\n    return words.flatMap((w) => this.viterbi(w));\n  }\n\n  encode(text) {\n    const ids = [];\n    let rest = text;\n    while (rest.length) {\n      let pos = -1, tok = null;\n      for (const [content, id] of this.added) {\n        const p = rest.indexOf(content);\n        if (p !== -1 && (pos === -1 || p < pos || (p === pos && content.length > tok[0].length))) { pos = p; tok = [content, id]; }\n      }\n      if (pos === -1) { ids.push(...this.encodeSegment(rest)); break; }\n      ids.push(...this.encodeSegment(rest.slice(0, pos)), tok[1]);\n      rest = rest.slice(pos + tok[0].length);\n    }\n    return ids;\n  }\n}\n', 'nano.js': '// Gapiring Nano in the gapiring package: one small ONNX graph, one voice (f1), no roles or manners. The text front\n// (nano_text.js) is the file of the Nano repository. Nano reads Uzbek letters only: write numbers as words and\n// English words the way they sound (the Python package has the normaliser and the dictionary that do this).\nimport * as ort from "/gp/ort/ort.wasm.min.mjs";\nimport { NanoText } from "./nano_text.js";\n\nexport const NANO_REPO = "islomov/gapi-uz-gapiring-nano-v1";\nconst SPEED = { slow: 0.85, fast: 1.2 };   // pace maps onto Nano\'s speed setting\n\nexport class GapiringNano {\n  static async load(read, onProgress) {\n    const nano = new GapiringNano();\n    nano.model = "nano";\n    nano.meta = JSON.parse(new TextDecoder().decode(await read("nano.json")));\n    nano.text = new NanoText(nano.meta.symbols);\n    nano.session = await ort.InferenceSession.create(await read("nano.onnx", onProgress), { executionProviders: ["wasm"], graphOptimizationLevel: "all" });\n    return nano;\n  }\n\n  // The token ids of one utterance, or null when the text has nothing to pronounce.\n  tokens(text) { return this.text.tokens(text); }\n\n  // Float32Array chunks (24 kHz mono), one per utterance (a sentence or two): Nano makes an utterance in one pass.\n  // Options: pace "slow" | "fast" or speed (1 = as it is, larger is faster), signal. voice, role, manner, serious and\n  // hesitant belong to the other models and are ignored with a warning.\n  async *stream(text, { voice, role, manner, pace, serious, hesitant, speed, signal } = {}) {\n    const ignored = Object.entries({ voice: voice && voice !== "f1", role: role && role !== "assistant", manner: manner != null, serious, hesitant })\n      .filter(([, given]) => given).map(([name]) => name);\n    if (ignored.length) console.warn(`gapiring: Gapiring Nano has one voice and no roles or manners: ${ignored.join(", ")} ignored`);\n    if (pace != null && !(pace in SPEED)) throw new Error(`pace ${pace}: slow or fast`);\n    const one = (value) => new ort.Tensor("float32", Float32Array.of(value), [1]);\n    for (const ids of this.text.utterances(text)) {\n      if (signal?.aborted) return;\n      const out = await this.session.run({\n        tokens: new ort.Tensor("int64", BigInt64Array.from(ids.map(BigInt)), [1, ids.length]),\n        stress: new ort.Tensor("int64", new BigInt64Array(ids.length), [1, ids.length]),\n        voice: new ort.Tensor("int64", BigInt64Array.of(0n), [1]),\n        speed: one(speed ?? SPEED[pace] ?? 1), pitch_shift: one(0), pitch_range: one(1),\n      });\n      yield new Float32Array(out.audio.data);\n    }\n  }\n\n  // The whole text as one Float32Array.\n  async speak(text, options) {\n    const parts = []; let n = 0;\n    for await (const c of this.stream(text, options)) { parts.push(c); n += c.length; }\n    const out = new Float32Array(n); let o = 0; for (const p of parts) { out.set(p, o); o += p.length; }\n    return out;\n  }\n}\n', 'nano_text.js': '// Uzbek letter front end of Gapiring Nano: text to the token ids of the symbols listed in nano.json.\nconst PUNCTUATION = [",", ".", "?", "!", ";", ":", \'"\', "(", ")", "—", "…"];\nconst LETTERS = /o\'|g\'|sh|ch|ng|[a-z\']/g;\n\nexport class NanoText {\n  constructor(symbols) {\n    this.ids = new Map(symbols.map((symbol, index) => [symbol, index]));\n    this.phones = new Set(symbols.slice(5 + PUNCTUATION.length));\n    this.punctuation = new Set(PUNCTUATION);\n  }\n\n  normalize(text) {\n    return text.normalize("NFKC").replace(/[ʻʼ‘’′ʹ`´]/g, "\'").replace(/[“”«»„]/g, \'"\').toLowerCase()\n      .replace(/\\.{3,}/g, "…").replace(/-{2,}|\\s[-–]\\s|–/g, "—")\n      .replace(/w/g, "v").replace(/c(?=[eiy])/g, "s").replace(/c(?!h)/g, "k")\n      .replace(/\\s+/g, " ").trim();\n  }\n\n  // Token ids of one utterance, or null when the text has nothing to pronounce.\n  tokens(text) {\n    const symbols = ["<bos>"];\n    for (const piece of this.normalize(text).match(/[a-z\']+|[^a-z\'\\s]/g) || []) {\n      if (this.punctuation.has(piece)) {\n        if (symbols[symbols.length - 1] !== piece) symbols.push(piece);\n        continue;\n      }\n      const word = /^[a-z\']/.test(piece) ? piece.replace(/^\'+|\'+$/g, "").match(LETTERS) || [] : [];\n      if (!word.length) continue;\n      if (this.phones.has(symbols[symbols.length - 1])) symbols.push("<sp>");\n      symbols.push(...word);\n    }\n    symbols.push("<eos>");\n    return symbols.some((symbol) => this.phones.has(symbol)) ? symbols.map((symbol) => this.ids.get(symbol)) : null;\n  }\n\n  // A text cut into utterances the model takes in one pass: sentences, and clauses where a sentence is too long.\n  utterances(text, limit = 200) {\n    const fit = (part) => {\n      const ids = this.tokens(part);\n      if (!ids) return [];\n      if (ids.length <= limit) return [ids];\n      const clauses = part.split(/(?<=[,;:—])\\s+/);\n      if (clauses.length > 1) return clauses.flatMap(fit);\n      const words = part.split(" ");\n      if (words.length < 2) return [];\n      const half = Math.ceil(words.length / 2);\n      return [...fit(words.slice(0, half).join(" ")), ...fit(words.slice(half).join(" "))];\n    };\n    // Neighbouring sentences go together while they fit, as in the training clips: the model then makes the pause.\n    const packed = [];\n    for (const sentence of text.replace(/\\s+/g, " ").trim().split(/(?<=[.!?…]["»”)]?)\\s+/)) {\n      const joined = packed.length ? packed[packed.length - 1] + " " + sentence : null;\n      if (joined && (this.tokens(joined) || []).length <= limit) packed[packed.length - 1] = joined;\n      else packed.push(sentence);\n    }\n    return packed.flatMap(fit);\n  }\n}\n', 'worker.js': '// Kitobxon: o\'zbekcha ovoz telefonning o\'zida (Gapiring Edge v2, CC BY 4.0 — Gapi; Kyutai Pocket TTS asosida)\n// Modullar dinamik yuklanadi: biror narsa ishlamasa, aniq xato matni ilovaga yetib boradi.\n// Avval o\'z serverimizdan (ko\'p yadro uchun), bo\'lmasa CDN dan.\nlet ort = null, Gapiring = null, wav = null;\nasync function boot() {\n  const errs = [];\n  for (const [o, g, wp] of [["/gp/ort/ort.wasm.min.mjs", "/gp/index.js", "/gp/ort/"],\n      ["https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.2/dist/ort.wasm.min.mjs", "/gp/index_cdn.js",\n       "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.2/dist/"]]) {\n    try {\n      ort = await import(o); const m = await import(g);\n      Gapiring = m.Gapiring; wav = m.wav; ort.env.wasm.wasmPaths = wp; return;\n    } catch (e) { errs.push((o.startsWith("/") ? "server" : "cdn") + ": " + (e && e.message || e)); }\n  }\n  throw new Error("modul yuklanmadi — " + errs.join(" | "));\n}\nconst BASE = "https://huggingface.co/islomov/gapi-uz-gapiring-v2/resolve/main/edge/";\nconst CN = "kx-gapiring-v2";\nconst net = self.fetch.bind(self);\n// Model fayllari bir marta yuklanadi va telefonda saqlanadi (keyin internetsiz ham ishlaydi)\nself.fetch = async (u, o) => {\n  u = String(u);\n  if (!u.startsWith(BASE)) return net(u, o);\n  let c = null;\n  try { c = await caches.open(CN); const hit = await c.match(u); if (hit) return hit; } catch (e) {}\n  const r = await net(u, o);\n  if (r.ok && c) { const b = await r.arrayBuffer(); try { await c.put(u, new Response(b, { headers: { "content-length": String(b.byteLength) } })); } catch (e) {}\n    return new Response(b, { headers: { "content-length": String(b.byteLength) } }); }\n  return r;\n};\nlet tts = null, busy = false, cur = null;\nconst Q = [];\nconst TOTAL = 117e6;\nconst seen = {};\nasync function load(threads) {\n  try {\n    if (!Gapiring) await boot();\n    tts = await Gapiring.load({ model: "edge", threads, onProgress: (f, got) => { seen[f] = got; let s = 0; for (const k in seen) s += seen[k];\n      postMessage({ t: "prog", p: Math.min(99, Math.round(s / TOTAL * 100)) }); } });\n    postMessage({ t: "ready", threads: ort.env.wasm.numThreads, iso: !!self.crossOriginIsolated });\n    pump();\n  } catch (e) { postMessage({ t: "fail", msg: String(e && e.message || e) }); }\n}\nasync function pump() {\n  if (busy || !tts) return;\n  busy = true;\n  while (Q.length) {\n    const j = Q.shift();\n    cur = j; j.ac = new AbortController();\n    const t0 = performance.now();\n    try {\n      const a = await tts.speak(j.text, { voice: j.voice, role: "narrator", manner: "book", signal: j.ac.signal });\n      if (j.ac.signal.aborted) { if (!j.dropped) Q.splice(j.prio ? 0 : Q.findIndex(x => !x.prio) < 0 ? Q.length : Q.findIndex(x => !x.prio), 0, j); continue; }\n      const w = wav(a);\n      postMessage({ t: "wav", id: j.id, buf: w.buffer, ms: performance.now() - t0, dur: a.length / 24000 }, [w.buffer]);\n    } catch (e) { postMessage({ t: "err", id: j.id, msg: String(e && e.message || e) }); }\n    finally { cur = null; }\n  }\n  busy = false;\n}\nonmessage = (e) => {\n  const d = e.data;\n  if (d.t === "load") { if (!tts) load(d.threads); }\n  else if (d.t === "say") {\n    const j = { id: d.id, text: d.text, voice: d.voice, prio: !!d.prio };\n    if (j.prio) { Q.unshift(j); if (cur && !cur.prio) cur.ac.abort(); }  // hozirgi gap navbat kutmaydi\n    else Q.push(j);\n    pump();\n  }\n  else if (d.t === "clear") { for (const j of Q.splice(0)) postMessage({ t: "err", id: j.id, msg: "bekor qilindi" });\n    if (cur) { cur.dropped = true; cur.ac.abort(); postMessage({ t: "err", id: cur.id, msg: "bekor qilindi" }); } }\n};\n', 'index_cdn.js': '// Gapiring: Uzbek text-to-speech in the browser and in Node, on the CPU (onnxruntime-web, WebAssembly).\n//\n//   import { Gapiring } from "gapiring";\n//   const tts = await Gapiring.load();                                   // Edge model, fetched once\n//   for await (const chunk of tts.stream("Assalomu alaykum!", { voice: "f1", role: "assistant", manner: "warm" })) play(chunk);\nimport * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.2/dist/ort.wasm.min.mjs";\nimport { UnigramTokenizer, pocketText, splitText, tagsFor, ROLES, MANNERS, ROLE_MANNERS, PACES, PACE_MANNERS, PIECE } from "./text.js";\nimport { GapiringNano, NANO_REPO } from "./nano_cdn.js";\n\nexport { ROLES, ROLE_MANNERS, PACES, PACE_MANNERS, tagsFor, splitText };\nexport const REPO = "islomov/gapi-uz-gapiring-v2";\nexport const MODELS = ["edge", "large", "nano"];\nexport { NANO_REPO };\nexport const VOICES = ["f1", "m1"];\nexport const SAMPLE_RATE = 24000;\nexport const manners = (role) => ROLE_MANNERS[role];\nconst GRAPHS = ["text_conditioner", "flow_lm_main", "flow_lm_flow", "mimi_decoder"];\nconst isNode = typeof process !== "undefined" && !!process.versions?.node && typeof window === "undefined";\n\nfunction mulberry32(seed) {\n  return () => { seed |= 0; seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);\n    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };\n}\n\n// A reader of the model files: an https base is fetched, anything else is a folder on disk (Node).\nasync function reader(base) {\n  if (/^https?:/.test(base)) {\n    return async (name, onProgress) => {\n      const r = await fetch(base + name);\n      if (!r.ok) throw new Error(`${base + name}: HTTP ${r.status}`);\n      if (!onProgress || !r.body) return new Uint8Array(await r.arrayBuffer());\n      const total = Number(r.headers.get("content-length")) || 0, parts = [];\n      let got = 0;\n      for (const rd = r.body.getReader(); ;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); got += value.length; onProgress(name, got, total); }\n      const buf = new Uint8Array(got); let o = 0; for (const p of parts) { buf.set(p, o); o += p.length; }\n      return buf;\n    };\n  }\n  if (!isNode) throw new Error(`base ${base}: a folder path works only in Node; give an https URL`);\n  const fs = await import(/* webpackIgnore: true */ "node:fs/promises"), path = await import(/* webpackIgnore: true */ "node:path");\n  return async (name) => new Uint8Array(await fs.readFile(path.join(base, name)));\n}\n\nexport class Gapiring {\n  // model: "edge" (Gapiring Edge v2, int8), "large" (Gapiring Large v2, int8) or "nano" (Gapiring Nano: one voice, no\n  // roles or manners, see nano.js). base: where the model folder is, an https URL ending in "/" or,\n  // in Node, a folder; the default is the public repository. threads: WebAssembly threads (a browser page must be\n  // cross-origin isolated for more than one). onProgress(file, bytes, total) while downloading.\n  static async load({ model = "edge", base, threads, onProgress } = {}) {\n    if (!MODELS.includes(model)) throw new Error(`model ${model}: choose from ${MODELS}`);\n    const cores = isNode ? (await import(/* webpackIgnore: true */ "node:os")).cpus().length : globalThis.navigator?.hardwareConcurrency || 2;\n    ort.env.wasm.numThreads = threads ?? (isNode || globalThis.crossOriginIsolated ? Math.min(4, cores) : 1);\n    if (model === "nano") return GapiringNano.load(await reader(base ?? `https://huggingface.co/${NANO_REPO}/resolve/main/`), onProgress);\n    const read = await reader(base ?? `https://huggingface.co/${REPO}/resolve/main/${model}/`);\n    const text = (u8) => new TextDecoder().decode(u8);\n    const tts = new Gapiring();\n    tts.model = model;\n    tts.meta = JSON.parse(text(await read("bundle.json")));\n    tts.tok = new UnigramTokenizer(JSON.parse(text(await read("tokenizer.json"))));\n    tts.s = {};\n    for (const n of GRAPHS) tts.s[n] = await ort.InferenceSession.create(await read(`${n}_int8.onnx`, onProgress), { executionProviders: ["wasm"], graphOptimizationLevel: "all" });\n    tts.voices = {};\n    for (const [v, shape] of Object.entries(tts.meta.voice_shapes)) {\n      const u8 = await read(`voices/${v}.bin`);\n      tts.voices[v] = { emb: new ort.Tensor("float32", new Float32Array(u8.buffer, u8.byteOffset, u8.byteLength / 4), shape), state: null };\n    }\n    tts.ldim = tts.meta.latent_dim; tts.dim = tts.meta.conditioning_dim;\n    return tts;\n  }\n\n  #state(manifest) {\n    return manifest.map((m) => {\n      const size = m.shape.reduce((a, b) => a * b, 1);\n      if (m.dtype === "int64") return new ort.Tensor("int64", new BigInt64Array(size), m.shape);\n      if (m.dtype === "bool") return new ort.Tensor("bool", new Uint8Array(size).fill(m.fill === "ones" ? 1 : 0), m.shape);\n      return new ort.Tensor("float32", new Float32Array(size), m.shape);\n    });\n  }\n\n  async #main(sequence, textEmb, states) {\n    const feed = { sequence, text_embeddings: textEmb }, man = this.meta.flow_lm_state_manifest;\n    man.forEach((m, i) => { feed[m.input_name] = states[i]; });\n    const out = await this.s.flow_lm_main.run(feed);\n    return [out.conditioning, out.eos_logit.data[0], man.map((m) => out[m.output_name])];\n  }\n\n  async #voice(v) {\n    const voice = this.voices[v];\n    if (!voice) throw new Error(`voice ${v}: choose from ${Object.keys(this.voices)}`);\n    voice.state ??= (await this.#main(new ort.Tensor("float32", new Float32Array(0), [1, 0, this.ldim]), voice.emb, this.#state(this.meta.flow_lm_state_manifest)))[2];\n    return voice.state;\n  }\n\n  // The token ids the model reads for a line (role and manner by name; pace, serious, hesitant as in tagsFor).\n  tokens(text, { role = "assistant", manner, pace, serious, hesitant } = {}) {\n    let t = pocketText(text, tagsFor(role, manner, { pace, serious, hesitant }));\n    if (!".!?…".includes(t[t.length - 1])) t += ".";\n    return this.tok.encode(t);\n  }\n\n  // Float32Array chunks (24 kHz mono) of one sentence or short paragraph, as they are made: the first after one\n  // frame (80 ms of audio), then every chunkFrames frames. signal: an AbortSignal stops the line.\n  // A text of any length: a longer one is spoken piece by piece (splitText), `pause` seconds of silence apart.\n  async *stream(text, options = {}) {\n    tagsFor(options.role ?? "assistant", options.manner, options);   // a wrong name fails before any audio\n    const pieces = splitText(text, ...(PIECE[options.role] ?? [])), gap = Math.round((options.pause ?? 0.25) * SAMPLE_RATE);\n    for (let i = 0; i < pieces.length && !options.signal?.aborted; i++) {\n      if (i && gap) yield new Float32Array(gap);\n      yield* this.#line(pieces[i], options);\n    }\n  }\n\n  // One sentence or a short paragraph.\n  async *#line(text, { voice = "f1", role = "assistant", manner, pace, serious, hesitant, seed = 1, chunkFrames = 3, signal } = {}) {\n    const m = this.meta, rand = mulberry32(seed), std = Math.sqrt(m.temperature);\n    const ids = this.tokens(text, { role, manner, pace, serious, hesitant });\n    const emb = (await this.s.text_conditioner.run({ token_ids: new ort.Tensor("int64", BigInt64Array.from(ids.map(BigInt)), [1, ids.length]) })).text_embeddings;\n    let st = (await this.#main(new ort.Tensor("float32", new Float32Array(0), [1, 0, this.ldim]), emb, await this.#voice(voice)))[2];\n    const maxGen = Math.floor((ids.length / m.tokens_per_second_estimate + m.gen_seconds_padding) * m.frame_rate);\n    const after = (text.split(/\\s+/).filter(Boolean).length <= 4 ? 3 : 1) + 2;\n    let dstate = this.#state(m.mimi_state_manifest);\n    let seq = new ort.Tensor("float32", new Float32Array(this.ldim).fill(NaN), [1, 1, this.ldim]);\n    const emptyTxt = new ort.Tensor("float32", new Float32Array(0), [1, 0, this.dim]);\n    const s0 = new ort.Tensor("float32", new Float32Array([0]), [1, 1]), s1 = new ort.Tensor("float32", new Float32Array([1]), [1, 1]);\n    let pending = [], eosStep = null, first = true;\n    const decode = async (lat) => {\n      const data = new Float32Array(lat.length * this.ldim); lat.forEach((l, i) => data.set(l, i * this.ldim));\n      const feed = { latent: new ort.Tensor("float32", data, [1, lat.length, this.ldim]) };\n      m.mimi_state_manifest.forEach((x, i) => { feed[x.input_name] = dstate[i]; });\n      const out = await this.s.mimi_decoder.run(feed);\n      dstate = m.mimi_state_manifest.map((x) => out[x.output_name]);\n      const audio = new Float32Array(out.audio.data);\n      if (first) { const n = Math.min(m.fade_in_samples, audio.length); for (let i = 0; i < n; i++) audio[i] *= i / m.fade_in_samples; first = false; }\n      return audio;\n    };\n    for (let step = 0; step < maxGen && !signal?.aborted; step++) {\n      const [cond, eos, ns] = await this.#main(seq, emptyTxt, st);\n      st = ns;\n      if (eos > m.eos_threshold && eosStep === null && step >= m.min_frames_before_eos) eosStep = step;\n      if (eosStep !== null && step >= eosStep + after) break;\n      const noise = new Float32Array(this.ldim);\n      for (let i = 0; i < this.ldim; i += 2) {   // Box-Muller pairs\n        const u = Math.max(rand(), 1e-12), v = rand(), r = Math.sqrt(-2 * Math.log(u)) * std;\n        noise[i] = r * Math.cos(2 * Math.PI * v); if (i + 1 < this.ldim) noise[i + 1] = r * Math.sin(2 * Math.PI * v);\n      }\n      const flow = (await this.s.flow_lm_flow.run({ c: cond, s: s0, t: s1, x: new ort.Tensor("float32", noise, [1, this.ldim]) })).flow_dir.data;\n      const latent = new Float32Array(this.ldim); for (let i = 0; i < this.ldim; i++) latent[i] = noise[i] + flow[i];\n      seq = new ort.Tensor("float32", latent, [1, 1, this.ldim]);\n      pending.push(latent);\n      if (first || pending.length >= chunkFrames) { const a = await decode(pending); pending = []; yield a; }\n    }\n    if (pending.length) yield await decode(pending);\n  }\n\n  // The whole line as one Float32Array.\n  async speak(text, options) {\n    const parts = []; let n = 0;\n    for await (const c of this.stream(text, options)) { parts.push(c); n += c.length; }\n    const out = new Float32Array(n); let o = 0; for (const p of parts) { out.set(p, o); o += p.length; }\n    return out;\n  }\n}\n\n// A 16-bit mono WAV file (Uint8Array) of Float32Array audio.\nexport function wav(audio, sampleRate = SAMPLE_RATE) {\n  const buf = new ArrayBuffer(44 + audio.length * 2), v = new DataView(buf);\n  const str = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };\n  str(0, "RIFF"); v.setUint32(4, 36 + audio.length * 2, true); str(8, "WAVEfmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true);\n  v.setUint16(22, 1, true); v.setUint32(24, sampleRate, true); v.setUint32(28, sampleRate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);\n  str(36, "data"); v.setUint32(40, audio.length * 2, true);\n  for (let i = 0; i < audio.length; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, audio[i])) * 32767, true);\n  return new Uint8Array(buf);\n}\n', 'nano_cdn.js': '// Gapiring Nano in the gapiring package: one small ONNX graph, one voice (f1), no roles or manners. The text front\n// (nano_text.js) is the file of the Nano repository. Nano reads Uzbek letters only: write numbers as words and\n// English words the way they sound (the Python package has the normaliser and the dictionary that do this).\nimport * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.2/dist/ort.wasm.min.mjs";\nimport { NanoText } from "./nano_text.js";\n\nexport const NANO_REPO = "islomov/gapi-uz-gapiring-nano-v1";\nconst SPEED = { slow: 0.85, fast: 1.2 };   // pace maps onto Nano\'s speed setting\n\nexport class GapiringNano {\n  static async load(read, onProgress) {\n    const nano = new GapiringNano();\n    nano.model = "nano";\n    nano.meta = JSON.parse(new TextDecoder().decode(await read("nano.json")));\n    nano.text = new NanoText(nano.meta.symbols);\n    nano.session = await ort.InferenceSession.create(await read("nano.onnx", onProgress), { executionProviders: ["wasm"], graphOptimizationLevel: "all" });\n    return nano;\n  }\n\n  // The token ids of one utterance, or null when the text has nothing to pronounce.\n  tokens(text) { return this.text.tokens(text); }\n\n  // Float32Array chunks (24 kHz mono), one per utterance (a sentence or two): Nano makes an utterance in one pass.\n  // Options: pace "slow" | "fast" or speed (1 = as it is, larger is faster), signal. voice, role, manner, serious and\n  // hesitant belong to the other models and are ignored with a warning.\n  async *stream(text, { voice, role, manner, pace, serious, hesitant, speed, signal } = {}) {\n    const ignored = Object.entries({ voice: voice && voice !== "f1", role: role && role !== "assistant", manner: manner != null, serious, hesitant })\n      .filter(([, given]) => given).map(([name]) => name);\n    if (ignored.length) console.warn(`gapiring: Gapiring Nano has one voice and no roles or manners: ${ignored.join(", ")} ignored`);\n    if (pace != null && !(pace in SPEED)) throw new Error(`pace ${pace}: slow or fast`);\n    const one = (value) => new ort.Tensor("float32", Float32Array.of(value), [1]);\n    for (const ids of this.text.utterances(text)) {\n      if (signal?.aborted) return;\n      const out = await this.session.run({\n        tokens: new ort.Tensor("int64", BigInt64Array.from(ids.map(BigInt)), [1, ids.length]),\n        stress: new ort.Tensor("int64", new BigInt64Array(ids.length), [1, ids.length]),\n        voice: new ort.Tensor("int64", BigInt64Array.of(0n), [1]),\n        speed: one(speed ?? SPEED[pace] ?? 1), pitch_shift: one(0), pitch_range: one(1),\n      });\n      yield new Float32Array(out.audio.data);\n    }\n  }\n\n  // The whole text as one Float32Array.\n  async speak(text, options) {\n    const parts = []; let n = 0;\n    for await (const c of this.stream(text, options)) { parts.push(c); n += c.length; }\n    const out = new Float32Array(n); let o = 0; for (const p of parts) { out.set(p, o); o += p.length; }\n    return out;\n  }\n}\n'}


GP_ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.2/dist/"
GP_ORT_FILES = {"ort.wasm.min.mjs": "text/javascript", "ort-wasm-simd-threaded.mjs": "text/javascript",
                "ort-wasm-simd-threaded.wasm": "application/wasm"}
_GP_DIR = Path(tempfile.gettempdir()) / "kx_ort"
_gp_lock = asyncio.Lock()


@app.get("/gp/ort/{name}", include_in_schema=False)
async def gapiring_ort(name: str):
    """ONNX Runtime fayllari o'z domenimizdan: shunda brauzer ovozni bir nechta yadroda (threads) hisoblay oladi."""
    if name not in GP_ORT_FILES:
        raise AppError("not_found", "Topilmadi.", 404)
    p = _GP_DIR / name
    if not p.is_file():
        async with _gp_lock:
            if not p.is_file():
                _GP_DIR.mkdir(parents=True, exist_ok=True)
                try:
                    async with httpx.AsyncClient(timeout=httpx.Timeout(90.0, connect=10.0), follow_redirects=True) as c:
                        r = await c.get(GP_ORT_URL + name)
                    r.raise_for_status()
                except Exception as exc:
                    log.warning("ONNX Runtime yuklanmadi (%s): %r", name, exc)
                    raise AppError("unavailable", "Vaqtincha mavjud emas.", 503)
                tmp = p.with_suffix(".part")
                tmp.write_bytes(r.content)
                tmp.replace(p)
    return FileResponse(p, media_type=GP_ORT_FILES[name], headers={"Cache-Control": "public, max-age=2592000"})


@app.get("/gp/{name}", include_in_schema=False)
def gapiring_file(name: str):
    if name not in GP_FILES:
        raise AppError("not_found", "Topilmadi.", 404)
    return Response(GP_FILES[name], media_type="text/javascript",
                    headers={"Cache-Control": "public, max-age=86400"})


@app.get("/sw.js", include_in_schema=False)
def service_worker():
    return Response(SW_JS, media_type="text/javascript", headers={"Cache-Control": "no-cache", "Service-Worker-Allowed": "/"})


@app.get("/icon-{size}.png", include_in_schema=False)
def app_icon(size: int):
    if size not in ICON_PNG:
        raise AppError("not_found", "Topilmadi.", 404)
    return Response(ICON_PNG[size], media_type=ICON_TYPE[size], headers={"Cache-Control": "public, max-age=604800"})


APK_FILE = Path(__file__).resolve().with_name("Kitobxon.apk")  # GitHub'da main.py yonida turadi


@app.api_route("/app.apk", methods=["GET", "HEAD"], include_in_schema=False)
def download_apk():
    """Android ilovasini yuklab olish: https://.../app.apk"""
    if not APK_FILE.is_file():
        return HTMLResponse("<h3 style='font-family:sans-serif'>Ilova fayli hali joylanmagan.</h3>", status_code=404)
    return FileResponse(APK_FILE, media_type="application/vnd.android.package-archive", filename="Kitobxon.apk",
                        headers={"Cache-Control": "no-cache"})


@app.get("/.well-known/assetlinks.json", include_in_schema=False)
def assetlinks():
    """APK (Trusted Web Activity) sayt egasi ekanini tasdiqlaydi — shunda ilovada brauzer manzil qatori chiqmaydi."""
    fps = [f.strip() for f in ASSETLINKS_SHA256.split(",") if f.strip()]
    return JSONResponse([{"relation": ["delegate_permission/common.handle_all_urls"],
                          "target": {"namespace": "android_app", "package_name": ANDROID_PACKAGE,
                                     "sha256_cert_fingerprints": fps}}] if fps else [])


@app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse)
def index():
    return HTML


@app.get("/api/health")
def health(tr: Translator = Depends(get_tr)):
    return {"ok": True, "demo_mode": DEMO_MODE, "translator": TRANSLATOR, "llm": tr.llm,
            "model": GEMINI_MODEL if tr.llm == "gemini" else LLM_MODEL,
            "google_fallback": GOOGLE_FALLBACK, "tts": gemini_tts.status() if USE_GEMINI_TTS else "neuronai" if USE_NEURON else "edge",
            "gemini_tts": gemini_tts.details() if USE_GEMINI_TTS else None,
            "ovoz_hisobi": TTS_STATS, "oldindan_ovoz": VOICE_STATS, "tarjima_hisobi": TR_STATS,
            "ovoz_bazada": {"soni": len(_db_keys), "mb": round(_db_bytes[0] / 1048576, 1), "limit_mb": AUDIO_DB_MB},
            "db": "postgres" if DATABASE_URL else "sqlite",
            "auth": "jwt", "admin": bool(ADMIN_LOGIN and ADMIN_PASSWORD and ADMIN_KEY),
            "telegram_bot": ({"bot": TG["username"], "webhook": TG["webhook"], "xato": TG["error"]} if TG_TOKEN else None)}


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

    path = PDF_DIR / f"up-{secrets.token_hex(8)}.bin"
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
        if size == 0:
            raise AppError("empty", "Fayl bo'sh.")
        digest = h.hexdigest()
        if (old := await in_db(db, existing)) is not None:
            return book_json(old)  # shu kitob avval yuklangan — joyi saqlangan
        name = file.filename or "kitob.pdf"
        ex = await run_in_threadpool(extract_document, path, name)
    finally:
        path.unlink(missing_ok=True)  # fayl kerak emas: matn bazada saqlanadi
    title, pages, segs = ex["title"], ex["pages"], ex["segs"]
    book = Book(user_id=user_id, title=title, file_name=name[:300], file_hash=digest, pages=pages, seg_count=len(segs))
    if ex.get("scan"):
        book.scan = Scan(data=ex["scan"], total=pages, done=0)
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

    saved = await in_db(db, save)
    if ex.get("scan"):
        start_ocr(saved.id)  # skaner: sahifalar fonda tanib boriladi
    else:
        warm_book(saved.id)
    return book_json(saved)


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

    saved = await in_db(db, save)
    warm_book(saved.id)
    return book_json(saved)


# =====================================================================  HOSHIYALAR (iqtiboslar)
class HighlightIn(BaseModel):
    seg: int = Field(ge=0)
    sent: int = Field(ge=0)
    lang: str = Field("uz", pattern="^(uz|ru|en|tr|orig)$")
    text: str = Field(min_length=1, max_length=3000)
    note: str = Field("", max_length=500)


def iso(d: datetime | None) -> str | None:
    return (d if d.tzinfo else d.replace(tzinfo=timezone.utc)).isoformat() if d else None


def highlight_json(h: Highlight) -> dict:
    return {"id": h.id, "book_id": h.book_id, "seg": h.seg, "sent": h.sent, "page": h.page, "lang": h.lang,
            "text": h.text, "note": h.note, "created_at": iso(h.created_at)}


@app.post("/api/books/{book_id}/highlights", status_code=201)
def add_highlight(body: HighlightIn, book: Book = Depends(get_book), db: Session = Depends(get_db)):
    if body.seg >= book.seg_count:
        raise AppError("bad_pos", "Noto'g'ri joy.")
    page = db.scalar(select(Segment.page).where(Segment.book_id == book.id, Segment.idx == body.seg)) or 1
    text = re.sub(r"\s+", " ", body.text).strip()
    dup = db.scalar(select(Highlight).where(Highlight.book_id == book.id, Highlight.seg == body.seg,
                                            Highlight.sent == body.sent, Highlight.lang == body.lang, Highlight.text == text))
    if dup is not None:
        return highlight_json(dup)
    if db.scalar(select(func.count()).select_from(Highlight).where(Highlight.user_id == book.user_id)) >= 5000:
        raise AppError("too_many", "Hoshiyalar juda ko'p (5000 tagacha).")
    h = Highlight(user_id=book.user_id, book_id=book.id, seg=body.seg, sent=body.sent, page=page, lang=body.lang,
                  text=text, note=body.note.strip())
    db.add(h)
    db.commit()
    return highlight_json(h)


@app.get("/api/books/{book_id}/highlights")
def book_highlights(book: Book = Depends(get_book), db: Session = Depends(get_db)):
    rows = db.scalars(select(Highlight).where(Highlight.book_id == book.id).order_by(Highlight.seg, Highlight.sent, Highlight.id))
    return [highlight_json(h) for h in rows]


@app.get("/api/highlights")
def my_highlights(user: User = Depends(current_user), db: Session = Depends(get_db)):
    """Barcha hoshiyalar, kitoblar bo'yicha guruhlangan (oxirgi hoshiya qilingan kitob birinchi)."""
    rows = db.execute(select(Highlight, Book.title).join(Book, Book.id == Highlight.book_id)
                      .where(Highlight.user_id == user.id).order_by(Highlight.created_at.desc(), Highlight.id.desc())).all()
    groups: dict[int, dict] = {}
    for h, title in rows:
        g = groups.setdefault(h.book_id, {"book_id": h.book_id, "title": title, "items": []})
        g["items"].append(highlight_json(h))
    for g in groups.values():
        g["items"].sort(key=lambda x: (x["seg"], x["sent"], x["id"]))
    return list(groups.values())


@app.delete("/api/highlights/{hid}", status_code=204)
def delete_highlight(hid: int, user: User = Depends(current_user), db: Session = Depends(get_db)):
    h = db.get(Highlight, hid)
    if h is None or h.user_id != user.id:
        raise AppError("not_found", "Hoshiya topilmadi.", 404)
    db.delete(h)
    db.commit()


# =====================================================================  HOSHIYANI ULASHISH (/q/<token>)
SHARE_OG_JPG = base64.b64decode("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")
SHARE_PAGE = '<!doctype html><html lang="uz"><head><meta charset="utf-8">\n<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">\n<title>__TITLE__</title>\n<meta name="description" content="__DESC__">\n<meta property="og:type" content="website"><meta property="og:site_name" content="Kitobxon">\n<meta property="og:title" content="__OGT__"><meta property="og:description" content="__DESC__">\n<meta property="og:image" content="__IMG__"><meta property="og:image:width" content="1200"><meta property="og:image:height" content="630">\n<meta property="og:url" content="__URL__"><meta name="twitter:card" content="summary_large_image">\n<meta name="theme-color" content="#0d0b2a"><link rel="icon" href="/icon-192.png">\n<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,600;1,500;1,600&display=swap">\n<style>\n*{box-sizing:border-box}html,body{margin:0;height:100%}\nbody{min-height:100svh;overflow-x:hidden;color:#f6efe0;font-family:Georgia,\'Times New Roman\',serif;\n background:radial-gradient(120% 80% at 50% 40%,#2a1f5e 0%,#14103a 45%,#07061a 100%);\n display:flex;flex-direction:column;align-items:center;justify-content:center;padding:20px 10px calc(20px + env(safe-area-inset-bottom))}\n:root{--acc:#a8741f;--acc2:255,200,110;--ink:#3a2a18}\nbody.m-calm{--acc:#5d6f9e;--acc2:190,210,255}body.m-joy{--acc:#c07a12;--acc2:255,205,110}\nbody.m-sad{--acc:#5c6b80;--acc2:180,200,230}body.m-love{--acc:#b04a5a;--acc2:255,170,180}\nbody.m-adventure{--acc:#2f7a6a;--acc2:170,240,210}body.m-magic{--acc:#7a4fb0;--acc2:215,180,255}\nbody.m-wisdom{--acc:#94631f;--acc2:255,210,140}\n#bg{position:fixed;inset:-5%;z-index:0;background:#07061a center/cover no-repeat;opacity:0;transform:scale(1.14);\n transition:opacity 1.9s ease .55s,transform 16s cubic-bezier(.2,.6,.2,1) .55s;will-change:opacity,transform;pointer-events:none}\n#shade{position:fixed;inset:0;z-index:1;pointer-events:none;opacity:0;transition:opacity 1.9s ease .55s;\n background:radial-gradient(ellipse 75% 60% at 50% 45%,rgba(6,5,20,.18) 0,rgba(6,5,20,.55) 60%,rgba(4,3,14,.88) 100%)}\n.opened #bg.ok{opacity:1;transform:scale(1)}.opened #shade.ok{opacity:1}\n#root{position:relative;z-index:2}\n.hasbg .rays{mix-blend-mode:screen}.hasbg.opened .glow{opacity:.75}\n.credit{position:fixed;left:0;right:0;bottom:calc(6px + env(safe-area-inset-bottom));z-index:3;text-align:center;font:11px/1.5 system-ui,sans-serif;color:rgba(255,255,255,.6);opacity:0;transition:opacity 1s;padding:0 12px}\n.credit a{color:inherit}.done .credit{opacity:1}\n#fx{position:fixed;inset:0;width:100%;height:100%;pointer-events:none;z-index:5}\n:root{--pw:min(44vw,240px);--ph:calc(var(--pw) * 1.48)}\n.float{animation:float 4.5s ease-in-out infinite}@keyframes float{50%{transform:translateY(-10px)}}\n.opened .float{animation:none}\n.stage{position:relative;width:calc(var(--pw) * 2);height:var(--ph);perspective:1900px;margin:10px auto}\n.tilt{position:absolute;inset:0;transform-style:preserve-3d;transform:rotateX(14deg) rotateZ(-3deg);transition:transform 1.4s cubic-bezier(.2,.8,.2,1)}\n.opened .tilt{transform:none}\n/* nur */\n.glow{position:absolute;left:50%;top:50%;width:150vmax;height:150vmax;margin:-75vmax 0 0 -75vmax;pointer-events:none;opacity:0;transform:scale(.3);will-change:opacity,transform;\n background:radial-gradient(closest-side,rgba(255,246,220,.9) 0,rgba(var(--acc2),.5) 12%,rgba(var(--acc2),.18) 32%,rgba(var(--acc2),.05) 60%,transparent 100%);\n transition:opacity 1s ease .45s,transform 1.6s cubic-bezier(.2,.8,.2,1) .45s}\n.rays{position:absolute;left:50%;top:50%;width:110vmax;height:110vmax;margin:-55vmax 0 0 -55vmax;pointer-events:none;opacity:0;will-change:transform,opacity;\n background:repeating-conic-gradient(from 0deg,rgba(255,226,160,.2) 0 3deg,transparent 3deg 11deg);\n -webkit-mask:radial-gradient(closest-side,#000 0,rgba(0,0,0,.55) 30%,transparent 100%);mask:radial-gradient(closest-side,#000 0,rgba(0,0,0,.55) 30%,transparent 100%);\n transition:opacity 1.4s ease .6s}\n.opened .glow{opacity:1;transform:scale(1)}.opened .rays{opacity:1;animation:spin 90s linear infinite}@keyframes spin{to{transform:rotate(360deg)}}\n.flash{will-change:transform,opacity;position:absolute;left:50%;top:45%;width:20px;height:20px;margin:-10px;border-radius:50%;background:radial-gradient(circle,rgba(255,248,220,.95) 0,rgba(255,226,160,.5) 35%,transparent 70%);opacity:0;pointer-events:none}\n.opened .flash{animation:flash 1.6s ease-out .55s}@keyframes flash{0%{opacity:0;transform:scale(1)}25%{opacity:.9}100%{opacity:0;transform:scale(45)}}\n/* kitob */\n.book{position:absolute;top:0;left:calc(var(--pw) * .5);width:var(--pw);height:var(--ph);transform-style:preserve-3d;transition:transform 1.3s cubic-bezier(.45,.05,.25,1);cursor:pointer}\n.opened .book{transform:translateX(calc(var(--pw) * .5));cursor:default}\n.leaf{position:absolute;inset:0;border-radius:2px 10px 10px 2px;overflow:hidden;\n background:radial-gradient(120% 90% at 30% 20%,#fffaf0 0,#f6ead0 60%,#ecdcb8 100%);color:#3a2a18;\n box-shadow:0 30px 60px rgba(0,0,0,.55),inset 14px 0 22px -10px rgba(80,50,20,.45)}\n.block{position:absolute;inset:3px -9px -7px 3px;border-radius:3px 9px 9px 3px;transform:translateZ(-12px);\n background:repeating-linear-gradient(90deg,#efe1bf 0 1px,#fff8e6 1px 3px);box-shadow:0 26px 50px rgba(0,0,0,.6);transition:opacity .6s .9s}\n.opened .block{opacity:0}\n.cover{position:absolute;inset:0;transform-origin:left center;transform-style:preserve-3d;z-index:3;will-change:transform;transform:rotateY(0deg) translateZ(3px);transition:transform 1.25s cubic-bezier(.45,.05,.3,1) .05s}\n.opened .cover{transform:rotateY(-180deg) translateZ(3px)}\n/* varaqlar */\n.pg{position:absolute;inset:3px 2px 3px 0;transform-origin:left center;transform-style:preserve-3d;will-change:transform,opacity;transform:rotateY(0deg) translateZ(var(--z));\n transition:transform .95s cubic-bezier(.45,.05,.3,1) var(--d),opacity .45s linear calc(var(--d) + .85s)}\n.pg i{position:absolute;inset:0;backface-visibility:hidden;-webkit-backface-visibility:hidden;border-radius:2px 8px 8px 2px;\n background:linear-gradient(90deg,#e6d3ac 0,#fbf3e1 9%,#fffaf0 55%,#f3e5c6 100%)}\n.pg i+i{transform:rotateY(180deg);border-radius:8px 2px 2px 8px;background:linear-gradient(270deg,#e6d3ac 0,#fbf3e1 9%,#fffaf0 55%,#f3e5c6 100%)}\n.pg{}\n.opened .pg{transform:rotateY(-180deg) translateZ(var(--z));opacity:0}\n.front,.inner{position:absolute;inset:0;backface-visibility:hidden;-webkit-backface-visibility:hidden;border-radius:3px 12px 12px 3px}\n.front{background:radial-gradient(130% 100% at 30% 20%,#8f2236 0,#6c1528 55%,#4a0c1b 100%);\n box-shadow:inset 18px 0 20px -8px rgba(0,0,0,.55),inset -2px 0 0 rgba(255,255,255,.06),0 26px 50px rgba(0,0,0,.6);\n display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:16% 14%}\n.front::before{content:"";position:absolute;inset:7% 7% 7% 11%;border:2px solid #e3b866;border-radius:8px;box-shadow:inset 0 0 0 5px rgba(227,184,102,.15),0 0 0 1px rgba(227,184,102,.35)}\n.corner{position:absolute;width:16px;height:16px;color:#f1cc7c}.c1{left:calc(11% - 8px);top:calc(7% - 8px)}.c2{right:calc(7% - 8px);top:calc(7% - 8px)}.c3{left:calc(11% - 8px);bottom:calc(7% - 8px)}.c4{right:calc(7% - 8px);bottom:calc(7% - 8px)}\n.emb{width:42%;color:#f3d48c;filter:drop-shadow(0 0 10px rgba(255,210,120,.7))}\n.ftitle{margin-top:9%;font-weight:700;font-size:calc(var(--pw) * .075);line-height:1.25;color:#f6d995;text-shadow:0 1px 0 #5a1020,0 0 12px rgba(255,200,110,.35);\n display:-webkit-box;-webkit-line-clamp:4;-webkit-box-orient:vertical;overflow:hidden}\n.fbrand{margin-top:6%;font:600 calc(var(--pw) * .045) system-ui,sans-serif;letter-spacing:.25em;color:#e7bf73;text-transform:uppercase}\n.ribbon{position:absolute;right:22%;bottom:-18px;width:12px;height:30px;background:linear-gradient(#e0b25a,#b8852e);clip-path:polygon(0 0,100% 0,100% 100%,50% 75%,0 100%);transform:translateZ(1px)}\n.inner{transform:rotateY(180deg);border-radius:12px 2px 2px 12px;overflow:hidden;\n background:radial-gradient(circle at 25% 25%,rgba(150,90,40,.1) 0 2px,transparent 3px) 0 0/18px 18px,\n  radial-gradient(120% 90% at 70% 20%,#fffaf0 0,#f4e6c8 65%,#e9d6ae 100%);color:#4a3520;\n box-shadow:inset -16px 0 24px -10px rgba(80,50,20,.45);display:flex;align-items:center;justify-content:center;padding:12%}\n.panel{width:100%;height:100%;border:1.5px solid rgba(170,120,50,.55);border-radius:10px;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:10% 8%;\n box-shadow:inset 0 0 0 4px rgba(170,120,50,.12)}\n.panel .lt{font-size:calc(var(--pw) * .052);letter-spacing:.18em;text-transform:uppercase;color:#a0733a;font-family:system-ui,sans-serif;font-weight:700}\n.panel .lb{margin:9% 0;font-size:calc(var(--pw) * .078);font-weight:700;line-height:1.3;color:#3a2a18;display:-webkit-box;-webkit-line-clamp:5;-webkit-box-orient:vertical;overflow:hidden}\n.panel .lp{font-size:calc(var(--pw) * .058);color:#7a5a32;font-style:italic}\n.panel svg{width:30%;color:#c89a4a;margin:4% 0}\n/* iqtibos sahifasi */\n.qpage{position:absolute;inset:0;padding:12% 11% 15% 13%;display:flex;flex-direction:column}\n.flour{width:46%;margin:0 auto 6%;color:var(--acc);opacity:0;transition:opacity 1s 1.4s}.opened .flour{opacity:1}\n.qt{flex:1;overflow:auto;font-family:\'Cormorant Garamond\',Georgia,serif;font-style:italic;font-weight:500;line-height:1.45;letter-spacing:.005em;font-size:var(--fs,16px);scrollbar-width:none;text-wrap:pretty;hyphens:auto;color:var(--ink)}.qt::-webkit-scrollbar{display:none}\n.qt .w{opacity:0;display:inline;transition:opacity .6s ease,color 1.1s ease;color:var(--acc)}\n.qt .w.v{opacity:1;color:var(--ink)}\n.qt .cap{float:left;font-size:3.3em;line-height:.8;margin:.04em .08em 0 0;font-style:normal;font-weight:600;color:var(--acc);\n text-shadow:0 0 12px rgba(var(--acc2),.7);opacity:0;transition:opacity 1s,text-shadow 2s}\n.qt .cap.v{opacity:1}\n.pno{position:absolute;left:0;right:0;bottom:6%;text-align:center;font-size:calc(var(--pw) * .055);color:var(--acc);font-family:\'Cormorant Garamond\',Georgia,serif;letter-spacing:.08em;opacity:0;transition:opacity 1s}\n.pno.v{opacity:1}\n.hint{margin:26px 0 0;font:600 15px/1.4 system-ui,sans-serif;color:#d7d2ff;text-align:center;animation:pulse 2s ease-in-out infinite}\n@keyframes pulse{50%{opacity:.45}}.opened .hint{display:none}\n.under{margin-top:18px;text-align:center;opacity:0;transition:opacity 1s;font-size:14px;color:#d8cfff}.under b{color:#ffe2a0}\n.acts{display:flex;gap:10px;justify-content:center;flex-wrap:wrap;margin-top:14px;opacity:0;pointer-events:none;transition:opacity 1s}\n.done .under,.done .acts{opacity:1;pointer-events:auto}\n.acts a,.acts button{font:700 15px system-ui,sans-serif;border:0;border-radius:999px;padding:13px 20px;cursor:pointer;text-decoration:none}\n.acts button{background:rgba(255,255,255,.12);color:#fff}.acts a{background:linear-gradient(#f6d27e,#e0a948);color:#2b1a08;box-shadow:0 6px 20px rgba(240,180,80,.35)}\n#snd{position:fixed;top:calc(12px + env(safe-area-inset-top));right:12px;z-index:9;width:44px;height:44px;border-radius:50%;border:0;background:rgba(255,255,255,.12);font-size:20px;cursor:pointer;opacity:0;transition:opacity .6s}\n.opened #snd{opacity:1}\n@media (prefers-reduced-motion:reduce){*{transition-duration:.01s!important;transition-delay:0s!important;animation:none!important}}\n</style></head><body>\n<div id="bg"></div><div id="shade"></div>\n<canvas id="fx"></canvas>\n<button id="snd" aria-label="Ovoz">🔊</button>\n<div id="root">\n <div class="float"><div class="stage" id="stage">\n  <div class="glow"></div><div class="rays"></div><div class="flash"></div>\n  <div class="tilt">\n   <div class="book" id="book" role="button" tabindex="0" aria-label="Kitobni ochish">\n    <div class="block"></div>\n    <div class="leaf"><div class="qpage">\n     <svg class="flour" viewBox="0 0 120 20" fill="none" stroke="currentColor" stroke-width="1.4"><path d="M2 10h40M78 10h40"/><path d="M60 3c-6 0-9 7-15 7 6 0 9 7 15 7s9-7 15-7c-6 0-9-7-15-7z" fill="currentColor"/><circle cx="46" cy="10" r="1.6" fill="currentColor"/><circle cx="74" cy="10" r="1.6" fill="currentColor"/></svg>\n     <div class="qt" id="qt"></div>\n    </div><div class="pno" id="pno"></div></div>\n    <div class="pg" style="--z:.4px;--d:.30s"><i></i><i></i></div><div class="pg" style="--z:.8px;--d:.42s"><i></i><i></i></div><div class="pg" style="--z:1.2px;--d:.54s"><i></i><i></i></div><div class="pg" style="--z:1.6px;--d:.66s"><i></i><i></i></div><div class="pg" style="--z:2px;--d:.78s"><i></i><i></i></div>\n    <div class="cover">\n     <div class="front">\n      <svg class="corner c1" viewBox="0 0 20 20"><path d="M10 0l2.5 7.5L20 10l-7.5 2.5L10 20l-2.5-7.5L0 10l7.5-2.5z" fill="currentColor"/></svg>\n      <svg class="corner c2" viewBox="0 0 20 20"><path d="M10 0l2.5 7.5L20 10l-7.5 2.5L10 20l-2.5-7.5L0 10l7.5-2.5z" fill="currentColor"/></svg>\n      <svg class="corner c3" viewBox="0 0 20 20"><path d="M10 0l2.5 7.5L20 10l-7.5 2.5L10 20l-2.5-7.5L0 10l7.5-2.5z" fill="currentColor"/></svg>\n      <svg class="corner c4" viewBox="0 0 20 20"><path d="M10 0l2.5 7.5L20 10l-7.5 2.5L10 20l-2.5-7.5L0 10l7.5-2.5z" fill="currentColor"/></svg>\n      <svg class="emb" viewBox="0 0 100 100"><circle cx="50" cy="50" r="46" fill="none" stroke="currentColor" stroke-width="3"/><circle cx="50" cy="50" r="39" fill="none" stroke="currentColor" stroke-width="1" opacity=".6"/>\n       <path d="M50 10l6 28 28-6-22 18 22 18-28-6-6 28-6-28-28 6 22-18-22-18 28 6z" fill="currentColor"/><circle cx="50" cy="50" r="7" fill="#9b1b3a" stroke="currentColor" stroke-width="2"/></svg>\n      <div class="ftitle" id="ft"></div><div class="fbrand">✦ Kitobxon ✦</div>\n      <div class="ribbon"></div>\n     </div>\n     <div class="inner"><div class="panel">\n      <div class="lt">Siz uchun iqtibos</div>\n      <svg viewBox="0 0 100 30" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M5 15c15-12 25 12 45 0 20-12 30 12 45 0"/><circle cx="50" cy="15" r="3" fill="currentColor"/></svg>\n      <div class="lb" id="lb"></div><div class="lp" id="lp"></div>\n     </div></div>\n    </div>\n   </div>\n  </div>\n </div></div>\n <p class="hint" id="hint">✨ Sehrli kitobni ochish uchun ustiga bosing</p>\n <div class="under" id="under">Bu iqtibos <b>Kitobxon</b>da saqlangan hoshiyadan</div>\n <div class="acts" id="acts"><button id="again">↺ Yopib, qayta ochish</button><a href="/">📚 Kitobxon’ni ochish</a></div>\n</div>\n<div class="credit" id="credit"></div>\n<noscript><style>.cover,.pg{display:none}.qt .w,.qt .cap,.pno{opacity:1!important;filter:none!important;color:#3a2a18!important}.hint{display:none}</style></noscript>\n<script>\nconst D=__DATA__;\nconst $=id=>document.getElementById(id);\nconst esc=s=>s.replace(/[&<>]/g,c=>({\'&\':\'&amp;\',\'<\':\'&lt;\',\'>\':\'&gt;\'}[c]));\n$(\'ft\').textContent=D.t;$(\'lb\').textContent=D.t;$(\'lp\').textContent=D.p+\'-betdan\';$(\'pno\').textContent=\'— \'+D.p+\' —\';\nconst q=D.q.trim(),first=q.charAt(0),rest=q.slice(1);\n$(\'qt\').innerHTML=\'<span class="cap">\'+esc(first)+\'</span>\'+rest.split(/(\\s+)/).map(w=>/^\\s*$/.test(w)?w:\'<span class="w">\'+esc(w)+\'</span>\').join(\'\');\n/* matn sahifaga sig\'sin */\nfunction fit(){const el=$(\'qt\'),pw=$(\'book\').clientWidth;let fs=Math.max(12,Math.min(25,pw*.1));el.style.setProperty(\'--fs\',fs+\'px\');\n for(let i=0;i<20&&el.scrollHeight>el.clientHeight+2&&fs>11;i++){fs-=.6;el.style.setProperty(\'--fs\',fs+\'px\')}}\nfit();addEventListener(\'resize\',fit);\n/* uchqunlar */\nconst cv=$(\'fx\'),cx=cv.getContext(\'2d\');let W,H,P=[],emit=0;const dpr=1;\nfunction rs(){W=innerWidth;H=innerHeight;cv.width=W*dpr;cv.height=H*dpr;cx.setTransform(dpr,0,0,dpr,0,0)}rs();addEventListener(\'resize\',rs);\nfor(let i=0;i<40;i++)P.push({x:Math.random()*W,y:Math.random()*H,vx:0,vy:-.05-Math.random()*.1,r:.6+Math.random()*1.6,a:Math.random(),tw:Math.random()*6,life:1e9,amb:1});\nfunction burst(n,spread){const b=$(\'stage\').getBoundingClientRect(),ox=b.left+b.width/2,oy=b.top+b.height*.45;\n for(let i=0;i<n;i++){const ang=-Math.PI/2+(Math.random()-.5)*spread,sp=1+Math.random()*5;\n  P.push({x:ox+(Math.random()-.5)*30,y:oy+(Math.random()-.5)*b.height*.6,vx:Math.cos(ang)*sp,vy:Math.sin(ang)*sp,r:1+Math.random()*2.6,a:1,tw:Math.random()*6,life:60+Math.random()*90,star:Math.random()<.35})}}\nfunction drawStar(x,y,r){cx.beginPath();for(let i=0;i<8;i++){const rr=i%2?r*.3:r*2.2,a=i*Math.PI/4;cx.lineTo(x+rr*Math.cos(a),y+rr*Math.sin(a))}cx.closePath();cx.fill()}\nfunction tick(){cx.clearRect(0,0,W,H);if(emit>0&&Math.random()<.35)burst(1,1.6);\n P=P.filter(p=>p.life>0);for(const p of P){p.tw+=.06;p.x+=p.vx;p.y+=p.vy;\n  if(p.amb){if(p.y<-5){p.y=H+5;p.x=Math.random()*W}cx.globalAlpha=.25+.45*Math.abs(Math.sin(p.tw))}\n  else{p.vx*=.985;p.vy=p.vy*.985-.015;p.life--;cx.globalAlpha=Math.max(0,Math.min(1,p.life/60))*(.6+.4*Math.sin(p.tw*2))}\n  cx.fillStyle=p.amb?\'#fff1cf\':\'#ffd98a\';if(p.star)drawStar(p.x,p.y,p.r);else{cx.beginPath();cx.arc(p.x,p.y,p.r,0,7);cx.fill()}}\n cx.globalAlpha=1;requestAnimationFrame(tick)}\nif(!matchMedia(\'(prefers-reduced-motion: reduce)\').matches)tick();\n/* sehrli qo\'ng\'iroqcha + musiqa qutisi kuyi (o\'zimizniki) */\nlet AC=null,MG=null,muted=false;\nfunction ac(){if(!AC){AC=new (window.AudioContext||window.webkitAudioContext)();MG=AC.createGain();MG.gain.value=1;MG.connect(AC.destination)}if(AC.state===\'suspended\')AC.resume();return AC}\nfunction bell(f,t,v,len){const A=AC,o=A.createOscillator(),o2=A.createOscillator(),g=A.createGain();o.type=\'sine\';o2.type=\'triangle\';o.frequency.value=f;o2.frequency.value=f*2.01;\n const g2=A.createGain();g2.gain.value=.18;o2.connect(g2);g2.connect(g);o.connect(g);g.connect(MG);\n g.gain.setValueAtTime(0,t);g.gain.linearRampToValueAtTime(v,t+.012);g.gain.exponentialRampToValueAtTime(.0001,t+len);\n o.start(t);o2.start(t);o.stop(t+len+.05);o2.stop(t+len+.05)}\nfunction chime(){try{const A=ac(),t=A.currentTime;[1046.5,1318.5,1568,2093,2637].forEach((f,i)=>bell(f,t+i*.11,.05,1.6))}catch(e){}}\nconst hz=n=>440*Math.pow(2,(n-69)/12);\n/* kuy: [nota, davomiylik(zarb)], 0 = pauza */\nconst MEL=[[76,1],[79,1],[81,1],[84,2],[81,1],[79,2],[76,1],[74,3],\n [72,1],[74,1],[76,1],[79,2],[76,1],[74,2],[72,1],[74,3],\n [76,1],[79,1],[81,1],[84,2],[86,1],[88,2],[86,1],[84,3],\n [81,1],[79,1],[76,1],[79,2],[74,1],[72,6]];\nconst BAS=[48,55,52,55,45,52,48,52,43,50,47,50,48,55,52,55,53,57,60,57,48,55,52,55,45,52,50,55,48,55,48,48];\nlet tuneT=[];\nfunction tune(){try{const A=ac(),b=.36;let t=A.currentTime+1.2;const t0=t;\n for(const [n,d] of MEL){if(n)bell(hz(n),t,.07,Math.min(2.4,d*b*2.2));t+=d*b}\n BAS.forEach((n,i)=>bell(hz(n),t0+i*b*1.5,.035,1.4));\n }catch(e){}}\nfunction stopTune(){if(MG&&AC){const t=AC.currentTime;MG.gain.cancelScheduledValues(t);MG.gain.setValueAtTime(MG.gain.value,t);MG.gain.linearRampToValueAtTime(0,t+.3);\n const old=MG;setTimeout(()=>{try{old.disconnect()}catch(e){}},400);MG=AC.createGain();MG.gain.value=muted?0:1;MG.connect(AC.destination)}}\nfunction setMute(m){muted=m;MUS.muted=m;$(\'snd\').textContent=m?\'🔇\':\'🔊\';if(MG&&AC)MG.gain.setTargetAtTime(m?0:1,AC.currentTime,.05)}\n/* fon musiqasi: Debussy «Clair de Lune» (public domain yozuv), tinmay aylanadi */\nconst MUS=new Audio();MUS.preload=\'auto\';MUS.loop=true;let musOK=true,fadeI=0,TR=[{u:\'/q/music.mp3\',s:D.ms||0,n:\'Debussy — «Clair de Lune»\'}];MUS.src=TR[0].u;\nfunction setTracks(list){if(!list||!list.length||busy)return;TR=list.map(t=>({u:t.u,s:t.s==null?(D.ms||0):t.s,n:t.n}));MUS.src=TR[0].u;musOK=true}\nMUS.onerror=()=>{TR.shift();credit();if(TR.length){MUS.src=TR[0].u;if(busy){MUS.currentTime=0;const p=MUS.play();p&&p.catch&&p.catch(()=>{})}}\n else if(musOK){musOK=false;if(busy)tune()}};\nfunction fadeTo(v,ms,done){clearInterval(fadeI);const s=MUS.volume,t0=performance.now();\n fadeI=setInterval(()=>{const k=Math.min(1,(performance.now()-t0)/ms);MUS.volume=Math.max(0,Math.min(1,s+(v-s)*k));if(k>=1){clearInterval(fadeI);done&&done()}},50)}\nfunction music(){if(!musOK){tune();return}\n try{MUS.volume=0;MUS.muted=muted;const st=TR[0]?TR[0].s:0;\n  if(MUS.readyState>0){try{MUS.currentTime=st}catch(e){}}else MUS.addEventListener(\'loadedmetadata\',()=>{try{MUS.currentTime=st}catch(e){}},{once:true});\n  const p=MUS.play();if(p&&p.catch)p.catch(()=>{musOK=false;tune()});fadeTo(.8,2500)}catch(e){musOK=false;tune()}}\nfunction stopMusic(){fadeTo(0,600,()=>MUS.pause())}\n/* kayfiyat: mos surat, rang va musiqa */\nlet TH=null;\nfunction credit(){const c=$(\'credit\');if(!c)return;const a=[];if(TR[0])a.push(\'🎵 \'+esc(TR[0].n));\n const p=TH&&TH.photo;if(p&&p.by){const by=p.by_url?\'<a href="\'+esc(p.by_url)+\'" target="_blank" rel="noopener">\'+esc(p.by)+\'</a>\':esc(p.by);\n  const sr=p.src_url?\'<a href="\'+esc(p.src_url)+\'" target="_blank" rel="noopener">\'+esc(p.src)+\'</a>\':esc(p.src);a.push(\'📷 \'+by+\' / \'+sr)}\n c.innerHTML=a.join(\' &nbsp;·&nbsp; \')}\nfetch(\'/q/\'+encodeURIComponent(D.k)+\'/theme\').then(r=>r.ok?r.json():null).then(t=>{if(!t)return;TH=t;\n if(t.mood)document.body.classList.add(\'m-\'+t.mood);setTracks(t.music);credit();\n const p=t.photo;if(p&&p.url){const im=new Image();im.decoding=\'async\';im.onload=()=>{const b=$(\'bg\');b.style.backgroundImage=\'url("\'+p.url.replace(/"/g,\'%22\')+\'")\';\n  if(p.color)b.style.backgroundColor=p.color;b.classList.add(\'ok\');$(\'shade\').classList.add(\'ok\');document.body.classList.add(\'hasbg\')};im.src=p.url}\n}).catch(()=>{});\ncredit();\n/* ochish */\nlet busy=false,timers=[];\nfunction later(f,ms){timers.push(setTimeout(f,ms))}\nfunction openBook(){if(busy)return;busy=true;document.body.classList.add(\'opened\');stopTune();if(MG)MG.gain.value=muted?0:1;chime();music();\n later(()=>{burst(60,2.4);emit=1},600);later(()=>{emit=0},4000);\n const ws=[$(\'qt\').querySelector(\'.cap\'),...$(\'qt\').querySelectorAll(\'.w\')],step=Math.max(25,Math.min(110,3000/Math.max(1,ws.length)));\n ws.forEach((w,i)=>later(()=>w.classList.add(\'v\'),1650+i*step));\n later(()=>$(\'pno\').classList.add(\'v\'),1750+ws.length*step);\n later(()=>document.body.classList.add(\'done\'),2050+ws.length*step)}\nfunction closeBook(){stopTune();stopMusic();timers.forEach(clearTimeout);timers=[];emit=0;document.body.classList.remove(\'done\',\'opened\');\n for(const w of $(\'qt\').querySelectorAll(\'.v\'))w.classList.remove(\'v\');$(\'pno\').classList.remove(\'v\');\n busy=false;setTimeout(openBook,1500)}\ndocument.body.addEventListener(\'click\',e=>{if(!busy&&!e.target.closest(\'.acts\'))openBook()});$(\'book\').onkeydown=e=>{if(e.key===\'Enter\'||e.key===\' \')openBook()};$(\'again\').onclick=closeBook;$(\'snd\').onclick=e=>{e.stopPropagation();setMute(!muted)};\n</script></body></html>\n'


def public_base(request: Request) -> str:
    proto = request.headers.get("x-forwarded-proto", request.url.scheme).split(",")[0].strip()
    host = request.headers.get("x-forwarded-host") or request.headers.get("host") or request.url.netloc
    return f"{proto}://{host}"


@app.post("/api/highlights/{hid}/share")
def share_highlight(hid: int, request: Request, user: User = Depends(current_user), db: Session = Depends(get_db)):
    h = db.get(Highlight, hid)
    if h is None or h.user_id != user.id:
        raise AppError("not_found", "Hoshiya topilmadi.", 404)
    sh = db.scalar(select(Share).where(Share.highlight_id == hid))
    if sh is None:
        sh = Share(token=secrets.token_urlsafe(9), highlight_id=hid)
        db.add(sh)
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            sh = db.scalar(select(Share).where(Share.highlight_id == hid))
    return {"url": f"{public_base(request)}/q/{sh.token}", "token": sh.token}


# ---------- iqtibos sahifasi musiqasi ----------
# Standart: Debussy «Clair de Lune», 1927-yil yozuvi (Project Gutenberg, AQShda public domain).
# O'zingiznikini qo'ymoqchi bo'lsangiz: main.py yoniga iqtibos.mp3 qo'ying yoki QUOTE_MUSIC_URL bering.
QUOTE_MUSIC_URL = env("QUOTE_MUSIC_URL") or "https://www.gutenberg.org/files/10181/10181-m/10181-m-001.mp3"
QUOTE_MUSIC_FILE = Path(__file__).with_name("iqtibos.mp3")
try:
    QUOTE_MUSIC_START = max(0.0, float(env("QUOTE_MUSIC_START") or 0))
except ValueError:
    QUOTE_MUSIC_START = 0.0
_MUSIC_CACHE = Path(tempfile.gettempdir()) / "kx_quote_music.mp3"
_music_lock = asyncio.Lock()


async def quote_music_path() -> Path | None:
    if QUOTE_MUSIC_FILE.is_file():
        return QUOTE_MUSIC_FILE
    if _MUSIC_CACHE.is_file() and _MUSIC_CACHE.stat().st_size > 10_000:
        return _MUSIC_CACHE
    if not QUOTE_MUSIC_URL:
        return None
    async with _music_lock:
        if _MUSIC_CACHE.is_file() and _MUSIC_CACHE.stat().st_size > 10_000:
            return _MUSIC_CACHE
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0), follow_redirects=True,
                                         headers={"User-Agent": "Kitobxon/1.0"}) as c:
                r = await c.get(QUOTE_MUSIC_URL)
            r.raise_for_status()
            if not (10_000 < len(r.content) < 20_000_000):
                raise ValueError(f"hajm {len(r.content)}")
            tmp = _MUSIC_CACHE.with_suffix(".part")
            tmp.write_bytes(r.content)
            tmp.replace(_MUSIC_CACHE)
            return _MUSIC_CACHE
        except Exception as exc:
            log.warning("Iqtibos musiqasi yuklanmadi: %r", exc)
            return None


@app.get("/q/music.mp3", include_in_schema=False)
async def quote_music():
    p = await quote_music_path()
    if p is None:
        return Response(status_code=404)
    return FileResponse(p, media_type="audio/mpeg", headers={"Cache-Control": "public, max-age=604800"})


# ---------- iqtibos kayfiyati: mos haqiqiy surat + mos musiqa ----------
# Surat: Unsplash (UNSPLASH_ACCESS_KEY bo'lsa), aks holda Openverse (kalitsiz, CC litsenziyali).
# Musiqa: Musopen yozuvlari (archive.org, Public Domain Mark 1.0) — kayfiyatga qarab tanlanadi.
UNSPLASH_KEY = env("UNSPLASH_ACCESS_KEY")
_IA = "https://archive.org/download/MusopenCollectionAsFlac/"
MOODS = ("calm", "joy", "sad", "love", "adventure", "magic", "wisdom")
MOOD_MUSIC = {
    "calm": [("/q/music.mp3", None, "Debussy — «Clair de Lune»")],
    "joy": [(_IA + "Greig_PeerGynt/EdvardGrieg-PeerGyntSuiteNo.1Op.46-01-Morning.mp3", 0, "Grieg — «Tong»")],
    "sad": [(_IA + "Greig_PeerGynt/EdvardGrieg-PeerGyntSuiteNo.1Op.46-02-AasesDeath.mp3", 0, "Grieg — «Ozening o'limi»"),
            (_IA + "Suk_Meditation/JosefSuk-Meditation.mp3", 0, "Suk — «Meditatsiya»")],
    "love": [(_IA + "Dvorak_StringQuartetNo.12inFMajorOp.96/AntonnDvorak-StringQuartetNo.12InFMajorOp.96American-02-Lento.mp3",
              0, "Dvořák — «Lento»")],
    "adventure": [(_IA + "Smetana_Vltava/BedichSmetana-MVlast-Vltava.mp3", 0, "Smetana — «Vltava»")],
    "magic": [(_IA + "Greig_PeerGynt/EdvardGrieg-PeerGyntSuiteNo.1Op.46-03-AnitrasDream.mp3", 0, "Grieg — «Anitra raqsi»")],
    "wisdom": [(_IA + "Bach_GoldbergVariations/JohannSebastianBach-01-GoldbergVariationsBwv.988-Aria.mp3", 0,
                "Bach — «Aria»")],
}
MOOD_QUERY = {
    "calm": "moonlight lake night calm", "joy": "sunrise golden meadow light", "sad": "rain window melancholy",
    "love": "warm candle light roses", "adventure": "mountain river journey", "magic": "enchanted forest light rays",
    "wisdom": "old library books warm light",
}
_MOOD_WORDS = {
    "sad": ["o'lim", "g'am", "qayg'u", "yig'", "ayriliq", "yolg'iz", "hijron", "alam", "dard", "smert", "смерт", "груст",
            "печал", "слез", "одино", "тоск", "death", "sad", "tear", "lonely", "grief", "sorrow"],
    "love": ["sevgi", "sevaman", "muhabbat", "yor", "ishq", "oshiq", "yurak", "любов", "люблю", "сердц", "love", "heart"],
    "joy": ["baxt", "quvonch", "kulgi", "quyosh", "tong", "bahor", "shodlik", "счаст", "радост", "солнц", "утр", "весн",
            "happy", "joy", "sun", "morning", "spring", "smile"],
    "adventure": ["yo'l", "sayohat", "kurash", "jasorat", "g'alaba", "dengiz", "tog'", "ot ", "путь", "дорог", "борьб",
                  "мор", "гор", "journey", "sea", "fight", "brave", "mountain", "road"],
    "magic": ["sehr", "ertak", "mo'jiza", "pari", "dev ", "tush", "orzu", "сказ", "чуд", "волшеб", "мечт", "magic",
              "fairy", "wonder", "dream"],
    "wisdom": ["hikmat", "bilim", "aql", "vaqt", "hayot", "ilm", "kitob", "dono", "мудр", "жизн", "время", "знан",
               "wisdom", "life", "time", "knowledge"],
}
THEME_CTX: dict = {}
_theme_locks: dict[str, asyncio.Lock] = {}


def guess_mood(text: str) -> str:
    t = " " + re.sub(r"[ʻʼ‘’`´]", "'", text.lower()) + " "
    best, score = "calm", 0
    for mood, words in _MOOD_WORDS.items():
        s = sum(t.count(w) for w in words)
        if s > score:
            best, score = mood, s
    return best


async def theme_mood(text: str, title: str) -> tuple[str, str]:
    tr = THEME_CTX.get("tr")
    if tr is not None and tr.llm:
        prompt = ("You design a cinematic background for a book quote card.\n"
                  f"Book: {title[:120]}\nQuote: {text[:700]}\n\n"
                  f"Pick the mood (exactly one of: {', '.join(MOODS)}) and write a short English photo search query "
                  "(3-5 words) for a REAL atmospheric landscape/nature/object photo that matches the quote's feeling and imagery. "
                  "No people's faces, no text, no brands. "
                  'Answer only JSON: {"mood": "...", "query": "..."}')
        try:
            d = await tr.ask_json(prompt, 120, timeout=20.0)
            mood = str(d.get("mood", "")).strip().lower()
            query = re.sub(r"[^A-Za-z ,-]", " ", str(d.get("query", ""))).strip()[:80]
            if mood in MOODS and len(query) >= 3:
                return mood, query
        except Exception as exc:
            log.info("Iqtibos kayfiyati LLM: %r", exc)
    mood = guess_mood(text + " " + title)
    return mood, MOOD_QUERY[mood]


async def theme_photo(query: str, seed: str) -> dict | None:
    pick = int(hashlib.sha256(seed.encode()).hexdigest(), 16)
    async with httpx.AsyncClient(timeout=httpx.Timeout(12.0, connect=6.0), headers={"User-Agent": "Kitobxon/1.0"}) as c:
        if UNSPLASH_KEY:
            try:
                r = await c.get("https://api.unsplash.com/search/photos",
                                params={"query": query, "orientation": "portrait", "per_page": 8, "content_filter": "high"},
                                headers={"Authorization": f"Client-ID {UNSPLASH_KEY}", "Accept-Version": "v1"})
                res = r.json().get("results", []) if r.status_code == 200 else []
                if r.status_code != 200:
                    log.warning("Unsplash %s: %s", r.status_code, r.text[:200])
                if res:
                    p = res[pick % min(5, len(res))]
                    utm = "?utm_source=kitobxon&utm_medium=referral"
                    with contextlib.suppress(Exception):  # Unsplash qoidasi: ishlatilgan suratni "yuklandi" deb bildirish
                        await c.get(p["links"]["download_location"], headers={"Authorization": f"Client-ID {UNSPLASH_KEY}"})
                    return {"url": p["urls"]["regular"], "color": p.get("color") or "",
                            "by": (p.get("user") or {}).get("name", ""),
                            "by_url": ((p.get("user") or {}).get("links") or {}).get("html", "https://unsplash.com") + utm,
                            "src": "Unsplash", "src_url": "https://unsplash.com/" + utm}
            except Exception as exc:
                log.warning("Unsplash xatosi: %r", exc)
        try:
            r = await c.get("https://api.openverse.org/v1/images/",
                            params={"q": query, "license_type": "all-cc", "aspect_ratio": "tall", "page_size": 10,
                                    "mature": "false"})
            res = [x for x in (r.json().get("results", []) if r.status_code == 200 else [])
                   if (x.get("width") or 0) >= 900 and x.get("url", "").startswith("https://")]
            if res:
                p = res[pick % min(5, len(res))]
                return {"url": p["url"], "color": "", "by": p.get("creator") or "",
                        "by_url": p.get("foreign_landing_url") or p.get("creator_url") or "",
                        "src": f"CC {str(p.get('license', '')).upper()}", "src_url": p.get("license_url") or ""}
        except Exception as exc:
            log.warning("Openverse xatosi: %r", exc)
    return None


async def quote_theme(token: str) -> dict | None:
    if not re.fullmatch(r"[A-Za-z0-9_-]{6,24}", token or ""):
        return None

    def load():
        with SessionLocal() as db:
            row = db.get(QuoteTheme, token)
            return row.data if row is not None else None

    cached = await run_in_threadpool(load)
    if cached and (cached.get("photo") or time.time() - cached.get("ts", 0) < 3600):
        return cached
    lock = _theme_locks.setdefault(token, asyncio.Lock())
    async with lock:
        cached = await run_in_threadpool(load)
        if cached and (cached.get("photo") or time.time() - cached.get("ts", 0) < 3600):
            return cached
        info = await run_in_threadpool(share_info, token)
        if info is None:
            return None
        mood, query = await theme_mood(info["text"], info["title"])
        photo = await theme_photo(query, token)
        tracks = MOOD_MUSIC[mood] + ([] if mood == "calm" else MOOD_MUSIC["calm"])
        data = {"mood": mood, "query": query, "photo": photo, "ts": int(time.time()),
                "music": [{"u": u, "s": s, "n": n} for u, s, n in tracks]}

        def save():
            with SessionLocal() as db:
                row = db.get(QuoteTheme, token)
                if row is None:
                    db.add(QuoteTheme(token=token, data=data))
                else:
                    row.data = data
                with contextlib.suppress(IntegrityError):
                    db.commit()

        await run_in_threadpool(save)
        _theme_locks.pop(token, None)
        return data


@app.get("/q/{token}/theme", include_in_schema=False)
async def quote_theme_api(token: str):
    d = await quote_theme(token)
    if d is None:
        return JSONResponse({"mood": "calm", "photo": None, "music": []}, status_code=404)
    return JSONResponse(d, headers={"Cache-Control": "public, max-age=3600"})


@app.get("/q/preview.jpg", include_in_schema=False)
def share_image():
    return Response(SHARE_OG_JPG, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=604800"})


@app.get("/q/{token}", include_in_schema=False, response_class=HTMLResponse)
def share_page(token: str, request: Request, db: Session = Depends(get_db)):
    import html as _h
    import json as _json

    row = None
    if re.fullmatch(r"[A-Za-z0-9_-]{6,24}", token):
        row = db.execute(select(Highlight.text, Highlight.page, Book.title).join(Share, Share.highlight_id == Highlight.id)
                         .join(Book, Book.id == Highlight.book_id).where(Share.token == token)).first()
    if row is None:
        return HTMLResponse("<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width'>"
                            "<body style='font-family:sans-serif;text-align:center;padding:60px 20px;background:#0b1230;color:#eee'>"
                            "<h2>Bu iqtibos topilmadi</h2><p>Ehtimol, egasi uni o'chirib yuborgan.</p><p><a style='color:#f0c070' href='/'>Kitobxon</a></p>",
                            status_code=404)
    text, page, title = row
    base = public_base(request)
    short = text if len(text) <= 140 else text[:137].rsplit(" ", 1)[0] + "…"
    data = (_json.dumps({"q": text, "t": title, "p": page, "ms": QUOTE_MUSIC_START, "k": token}, ensure_ascii=False)
            .replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026"))
    out = (SHARE_PAGE.replace("__TITLE__", _h.escape(f"«{short}» — {title}"))
           .replace("__OGT__", _h.escape(f"«{short}»"))
           .replace("__DESC__", _h.escape(f"📖 {title} · {page}-bet · Kitobxon"))
           .replace("__IMG__", _h.escape(f"{base}/q/preview.jpg"))
           .replace("__URL__", _h.escape(f"{base}/q/{token}"))
           .replace("__DATA__", data))
    return HTMLResponse(out, headers={"Cache-Control": "public, max-age=300"})


# =====================================================================  TELEGRAM BOT (iqtibosni yashirin havolali matn qilib yuborish)
# Sozlash: @BotFather -> /newbot -> token; /setinline -> yoqish. Render: TELEGRAM_BOT_TOKEN = token.
TG_TOKEN = env("TELEGRAM_BOT_TOKEN")
PUBLIC_URL = (env("PUBLIC_URL") or env("RENDER_EXTERNAL_URL")).rstrip("/")
TG_SECRET = hashlib.sha256(f"kx-tg|{TG_TOKEN}".encode()).hexdigest()[:40] if TG_TOKEN else ""
TG = {"username": "", "webhook": False, "error": ""}


async def tg_call(method: str, **payload) -> dict:
    async with httpx.AsyncClient(timeout=httpx.Timeout(15.0, connect=8.0)) as c:
        r = await c.post(f"https://api.telegram.org/bot{TG_TOKEN}/{method}", json=payload)
    d = r.json()
    if not d.get("ok"):
        raise RuntimeError(f"{method}: {d.get('description', r.status_code)}")
    return d.get("result")


async def tg_setup() -> None:
    """Server yonganda: bot nomini bilib oladi va webhook o'rnatadi."""
    if not TG_TOKEN:
        return
    try:
        TG["username"] = (await tg_call("getMe"))["username"]
        if PUBLIC_URL:
            await tg_call("setWebhook", url=f"{PUBLIC_URL}/tg/webhook/{TG_SECRET}", secret_token=TG_SECRET,
                          allowed_updates=["message", "inline_query"], drop_pending_updates=True)
            TG["webhook"] = True
        else:
            TG["error"] = "PUBLIC_URL yo'q"
    except Exception as exc:
        TG["error"] = str(exc)[:200]
        log.warning("Telegram bot sozlanmadi: %r", exc)


def share_info(token: str) -> dict | None:
    if not re.fullmatch(r"[A-Za-z0-9_-]{6,24}", token or ""):
        return None
    with SessionLocal() as db:
        row = db.execute(select(Highlight.text, Highlight.page, Book.title).join(Share, Share.highlight_id == Highlight.id)
                         .join(Book, Book.id == Highlight.book_id).where(Share.token == token)).first()
    if row is None:
        return None
    text, page, title = row
    return {"text": text, "page": page, "title": title, "url": f"{PUBLIC_URL}/q/{token}"}


def tg_quote_message(info: dict) -> tuple[str, dict]:
    import html as _h
    t = info["title"].split(" — ")[0].strip() or info["title"]
    msg = f'📙 <a href="{_h.escape(info["url"])}">«{_h.escape(t)}» kitobidan iqtibos</a>'
    kb = {"inline_keyboard": [[{"text": "✨ Kitobni ochish", "url": info["url"]}]]}
    return msg, kb


@app.post("/tg/webhook/{secret}", include_in_schema=False)
async def tg_webhook(secret: str, request: Request):
    if not TG_TOKEN or not secrets.compare_digest(secret, TG_SECRET) or \
            not secrets.compare_digest(request.headers.get("x-telegram-bot-api-secret-token", ""), TG_SECRET):
        raise AppError("not_found", "Topilmadi.", 404)
    try:
        upd = await request.json()
    except ValueError:
        return {"ok": True}
    try:
        if q := upd.get("inline_query"):
            await tg_inline(q)
        elif (m := upd.get("message")) and isinstance(m.get("text"), str):
            await tg_message(m)
    except Exception as exc:  # Telegram qayta-qayta yubormasligi uchun doim 200
        log.warning("Telegram update xatosi: %r", exc)
    return {"ok": True}


async def tg_message(m: dict) -> None:
    chat = m["chat"]["id"]
    text = m["text"].strip()
    arg = text.split(maxsplit=1)[1] if text.startswith("/start") and " " in text else ""
    info = await run_in_threadpool(share_info, arg[2:]) if arg.startswith("q_") else None
    if info is None:
        await tg_call("sendMessage", chat_id=chat, parse_mode="HTML",
                      text="📚 <b>Kitobxon</b> — kitoblarni ovoz bilan tinglang.\n\nIlovada hoshiyangiz yonidagi "
                           "<b>📤 Ulashish → Telegram</b> tugmasini bosing — iqtibosni shu yerdan chiroyli qilib yuborasiz.",
                      reply_markup={"inline_keyboard": [[{"text": "📚 Kitobxon'ni ochish", "url": PUBLIC_URL or "https://t.me"}]]})
        return
    asyncio.create_task(quote_theme(arg[2:]))  # do'st ochguncha surat va musiqa tayyor bo'ladi
    msg, kb = tg_quote_message(info)
    kb = {"inline_keyboard": [[{"text": "📤 Do'stga yuborish", "switch_inline_query": arg}]] + kb["inline_keyboard"]}
    await tg_call("sendMessage", chat_id=chat, parse_mode="HTML", text=msg, reply_markup=kb,
                  link_preview_options={"is_disabled": True})
    await tg_call("sendMessage", chat_id=chat,
                  parse_mode="HTML",
                  text="👆 Ikki usulda yuborishingiz mumkin:\n\n"
                       "1️⃣ <b>«📤 Do'stga yuborish»</b> — tez, lekin xabar tepasida «bot orqali» yozuvi chiqadi.\n\n"
                       "2️⃣ <b>Yozuvsiz, toza ko'rinishda:</b> yuqoridagi xabarni bosib turing → <b>Uzatish</b> → "
                       "<b>«Yuboruvchi ismini yashirish»</b> ni yoqing → do'stingizni tanlang.\n\n"
                       "Ustiga bossa, sehrli kitob ochiladi ✨")


async def tg_inline(q: dict) -> None:
    query = (q.get("query") or "").strip()
    info = await run_in_threadpool(share_info, query[2:]) if query.startswith("q_") else None
    results = []
    if info is not None:
        msg, kb = tg_quote_message(info)
        short = info["text"] if len(info["text"]) <= 100 else info["text"][:97] + "…"
        results.append({"type": "article", "id": query[:64], "title": f"📙 «{info['title'].split(' — ')[0]}» kitobidan iqtibos",
                        "description": short, "thumbnail_url": f"{PUBLIC_URL}/q/preview.jpg",
                        "input_message_content": {"message_text": msg, "parse_mode": "HTML",
                                                  "link_preview_options": {"is_disabled": True}},
                        "reply_markup": kb})
    await tg_call("answerInlineQuery", inline_query_id=q["id"], results=results, cache_time=60, is_personal=False)


@app.get("/api/config")
def app_config():
    return {"tg_bot": TG["username"] if TG_TOKEN and TG["webhook"] else ""}


# =====================================================================  STATISTIKA
class ListenIn(BaseModel):
    seconds: int = Field(ge=1, le=600)
    day: str = Field("", max_length=10)


def user_day(day: str) -> str:
    """Foydalanuvchi telefonidagi sana (vaqt mintaqasi uchun); shubhali bo'lsa — UTC sanasi."""
    today = utcnow().date()
    try:
        d = datetime.strptime(day, "%Y-%m-%d").date()
        if abs((d - today).days) <= 1:
            return d.isoformat()
    except ValueError:
        pass
    return today.isoformat()


@app.post("/api/stats/listen", status_code=204)
def add_listen(body: ListenIn, user: User = Depends(current_user), db: Session = Depends(get_db)):
    day = user_day(body.day)
    row = db.scalar(select(Listen).where(Listen.user_id == user.id, Listen.day == day))
    if row is None:
        db.add(Listen(user_id=user.id, day=day, seconds=body.seconds))
    else:
        row.seconds = min(86400, row.seconds + body.seconds)
    try:
        db.commit()
    except IntegrityError:  # bir vaqtda ikki so'rov
        db.rollback()
        row = db.scalar(select(Listen).where(Listen.user_id == user.id, Listen.day == day))
        row.seconds = min(86400, row.seconds + body.seconds)
        db.commit()


@app.get("/api/stats")
def my_stats(today: str = Query("", max_length=10), user: User = Depends(current_user), db: Session = Depends(get_db)):
    from datetime import date, timedelta

    t = date.fromisoformat(user_day(today))
    days = {r.day: r.seconds for r in db.scalars(select(Listen).where(Listen.user_id == user.id))}
    week = [{"day": (t - timedelta(days=i)).isoformat(), "min": round(days.get((t - timedelta(days=i)).isoformat(), 0) / 60)}
            for i in range(6, -1, -1)]
    streak, d = 0, t
    if days.get(d.isoformat(), 0) < 60:
        d -= timedelta(days=1)  # bugun hali tinglamagan bo'lsa — kechagidan sanaymiz
    while days.get(d.isoformat(), 0) >= 60:
        streak += 1
        d -= timedelta(days=1)
    total_books = db.scalar(select(func.count()).select_from(Book).where(Book.user_id == user.id)) or 0
    finished = db.scalar(select(func.count()).select_from(Book).where(Book.user_id == user.id, Book.finished.is_(True))) or 0
    hl = db.scalar(select(func.count()).select_from(Highlight).where(Highlight.user_id == user.id)) or 0
    return {"today_min": round(days.get(t.isoformat(), 0) / 60), "today_sec": days.get(t.isoformat(), 0),
            "total_min": round(sum(days.values()) / 60), "total_sec": sum(days.values()),
            "streak": streak, "best_day_min": round(max(days.values(), default=0) / 60), "week": week,
            "books": total_books, "finished": finished, "highlights": hl}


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
    note_meta(text, speak_lang, book.title, book.file_hash, await page_of(db, book.id, idx), idx)
    schedule_page_voice(tr, book.id, idx, lang, gender)
    schedule_voice_prefetch(tr, book.id, idx, lang, gender)  # keyingi 8 bet ovozi fonda, bazaga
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
<link rel="manifest" href="/manifest.webmanifest"><meta name="theme-color" content="#0f4f55">
<link rel="icon" href="/icon-192.png"><link rel="apple-touch-icon" href="/icon-192.png">
<meta name="apple-mobile-web-app-capable" content="yes"><meta name="mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-title" content="Kitobxon"><meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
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
.text .hl{background:linear-gradient(transparent 55%,rgba(255,196,0,.55) 55%)}.text .on.hl{background:var(--hi)}
.tools{display:flex;gap:6px;justify-content:center;flex-wrap:wrap;margin-top:8px}.tools button{min-height:36px;font-size:13px;padding:0 12px}.tools button.on{background:var(--acc);color:#fff}
#hlFab{position:fixed;left:50%;transform:translateX(-50%);bottom:calc(230px + env(safe-area-inset-bottom));z-index:9;background:#ffc400;color:#222;font-weight:800;border-radius:999px;padding:0 20px;min-height:46px;box-shadow:0 6px 20px rgba(0,0,0,.3)}
.toast{position:fixed;left:50%;transform:translateX(-50%);top:18px;z-index:20;background:#16201f;color:#fff;border-radius:12px;padding:10px 18px;font-weight:700;box-shadow:0 6px 20px rgba(0,0,0,.25)}
.ptabs{display:flex;gap:8px;margin:4px 0 18px}.ptabs button{flex:1;min-height:46px;font-weight:800}.ptabs button.on{background:var(--bind);color:#fff}
.stats{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:12px}.stat{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:14px}.stat b{display:block;font-size:28px;line-height:1.1}.stat span{font-size:13px;color:var(--mute)}
.week{display:flex;align-items:flex-end;gap:8px;height:140px;margin:18px 0 6px;padding:10px;background:var(--card);border:1px solid var(--line);border-radius:16px}.week div{flex:1;display:flex;flex-direction:column;align-items:center;gap:4px;height:100%;justify-content:flex-end;font-size:11px;color:var(--mute)}.week i{width:100%;max-width:34px;background:var(--bind);border-radius:6px 6px 2px 2px;min-height:3px}
.hgroup{background:var(--card);border:1px solid var(--line);border-radius:16px;margin-bottom:12px;overflow:hidden}.hgroup>button{width:100%;display:flex;justify-content:space-between;align-items:center;gap:10px;background:none;border:0;padding:16px;text-align:left;font-weight:800;font-size:16px;min-height:56px;color:inherit}.hgroup>button small{color:var(--mute);font-weight:600;white-space:nowrap}
.hitem{border-top:1px solid var(--line);padding:14px 16px}.hitem q{display:block;font:italic 17px/1.6 Literata,Georgia,serif;quotes:"«" "»"}.hitem .meta{margin-top:6px}.hitem .row{margin-top:8px}.hitem .row button{min-height:36px;font-size:13px}
.ocrnote{font-size:12px;color:var(--acc);margin-top:4px}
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
  <div class="brand"><b></b>Kitobxon<span class="sp"></span><span class="who" id="who"></span><button class="ghost" id="toProf" style="min-height:36px;font-size:14px">👤 Profil</button><button class="ghost" id="logout" style="min-height:36px;font-size:14px">Chiqish</button></div>
  <h1 class="t">Har qanday kitobni o'zbek tilida tinglang</h1>
  <p class="lead">Kitob yuklang (PDF, EPUB, FB2, DOCX, TXT yoki skaner qilingan PDF) — dastur uni o'zbekchaga o'girib, jonli ovozda (Madina yoki Sardor) o'qib beradi. To'xtatsangiz, joyi saqlanadi. Oxirida fikr va savollar.</p>
  <div class="drop"><label for="file">⬆ Kitob yuklash</label><input id="file" type="file" accept=".pdf,.epub,.fb2,.mobi,.azw3,.docx,.txt,application/pdf,application/epub+zip,text/plain,application/vnd.openxmlformats-officedocument.wordprocessingml.document"><button class="world" id="openWorld">🌍 Dunyo kutubxonasi</button><button class="world hide" id="installBtn">📲 Ilovani oʻrnatish</button><a class="world hide" id="apkBtn" href="/app.apk" download style="display:inline-flex;align-items:center;text-decoration:none;min-height:52px;border-radius:14px;padding:0 22px;font-weight:800;background:rgba(255,255,255,.16);color:#fff">📥 Android ilova (APK)</a></div>
 </div></header>
 <main class="band"><div class="wrap"><div id="note"></div><h2>Mening kitoblarim</h2><div id="shelf" class="shelf"></div></div></main>
</section>

<section id="prof" class="hide">
 <div class="rtop"><button id="pBack">← Kitoblarim</button><h1 id="pName">Profil</h1></div>
 <main class="band"><div class="wrap">
  <div class="ptabs"><button data-pt="hl" class="on">🖍 Mening hoshiyalarim</button><button data-pt="st">📊 Statistika</button></div>
  <div id="pHl"></div><div id="pSt" class="hide"></div>
 </div></main>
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
  <div class="tools"><button id="hlBtn" title="Hozirgi gapni hoshiyaga saqlash">🖍 Hoshiya</button><button id="sleepBtn">⏾ Taymer</button><button id="offBtn">📥 Oflayn</button><button id="ltBtn" title="Oʻzbekcha ovoz telefonning oʻzida — cheksiz va bepul">📱 Telefon ovozi</button><button id="showOrig">Asl matn</button></div>
 </div></div>
</section>

<section id="review" class="hide">
 <div class="rtop"><button id="back2">← O'qishga qaytish</button><h1 id="revTitle"></h1></div>
 <div class="page rev" id="revBody" style="padding-bottom:60px"></div>
</section>

<button id="hlFab" class="hide">🖍 Hoshiyaga saqlash</button>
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
/* ---------- oflayn xotira (Cache Storage) ---------- */
const OFF='kx-offline';
const offMatch=async u=>{try{return 'caches' in window?await (await caches.open(OFF)).match(u):null}catch(e){return null}};
const offPut=async(u,r)=>{try{if('caches' in window)await (await caches.open(OFF)).put(u,r)}catch(e){}};
const OFF_KEEP=/^\/api\/(books|auth\/me)$/;
async function api(path,opt={}){let r;const o=Object.assign({cache:'no-store'},opt);o.headers=Object.assign({},hdr(path),opt.headers||{});
 const isGet=!o.method||o.method==='GET';
 try{r=await fetch(path,o)}catch(e){if(isGet){const c=await offMatch(path);if(c)return c.json()}
  throw new Error(navigator.onLine?"Serverga ulanib bo'lmadi. Internetni tekshiring.":"📴 Internet yoʻq, bu qism esa oflayn saqlanmagan. Internetga ulaning yoki saqlangan boʻlakni tanlang.")}
 if(isGet&&r.status>=500){const c=await offMatch(path);if(c)return c.json()}
 if(isGet&&r.ok&&OFF_KEEP.test(path))offPut(path,r.clone());
 if(r.status===401&&!/^\/api\/(auth\/(login|register)|admin\/login)$/.test(path)){path.startsWith('/api/admin/')?adminOut():logout(true);throw new Error('Qaytadan kiring.')}
 if(!r.ok){let d={};try{d=await r.json()}catch(e){}const e=new Error(d.detail||('Server xatosi ('+r.status+')'));e.status=r.status;throw e}
 return r.status===204?null:r.json()}
const jsend=(m,p,b,k)=>api(p,{method:m,headers:{'Content-Type':'application/json'},body:JSON.stringify(b),keepalive:!!k});
const AUDIO_AC=new Map();
async function audioBlob(url,fetchUrl){let r;const ac=new AbortController();AUDIO_AC.set(url,ac);
 try{r=await fetch(fetchUrl||url,{headers:hdr(url),signal:ac.signal})}catch(e){
  if(!ac.signal.aborted){const c=await offMatch(url.split('#')[0]);if(c)return URL.createObjectURL(await c.blob())}
  throw new Error(ac.signal.aborted?'bekor qilindi':navigator.onLine?"Serverga ulanib bo'lmadi.":"📴 Bu gapning ovozi oflayn saqlanmagan.")}finally{AUDIO_AC.delete(url)}
 if(r.status===401){logout(true);throw new Error('Qaytadan kiring.')}
 if(!r.ok){let d={};try{d=await r.json()}catch(e){}throw new Error(d.detail||'Ovoz xatosi')}return URL.createObjectURL(await r.blob())}
/* Bepul server uxlab qolgan bo'lsa — uyg'onguncha kutamiz */
async function wake(){for(let i=0;i<24;i++){if(!navigator.onLine)return false;try{const r=await fetch('/api/health',{cache:'no-store'});if(r.ok)return true}catch(e){}
 if(i===1)modal("Server uyg'onmoqda…","Bir daqiqagacha kuting, server ishga tushyapti.",[],null);await sleep(5000)}return false}

/* ---------- UI ---------- */
function modal(t,x,btns,bar){$('#mT').textContent=t;$('#mX').textContent=x||'';$('#mB').classList.toggle('hide',bar==null);if(bar!=null)$('#mF').style.width=Math.round(bar*100)+'%';
 $('#mR').innerHTML='';(btns||[]).forEach(([l,f,c])=>{const b=document.createElement('button');b.textContent=l;if(c)b.className=c;b.onclick=()=>{hideModal();f&&f()};$('#mR').appendChild(b)});$('#modal').classList.remove('hide')}
const hideModal=()=>$('#modal').classList.add('hide');
const VIEWS=['authV','credsV','adminLoginV','adminV','lib','prof','world','reader','review'];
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
async function logout(silent){const had=!!TOKEN;try{if(TOKEN&&!silent)await api('/api/auth/logout',{method:'POST'})}catch(e){}TOKEN=null;ME=null;ls.set('kx_token',null);ls.set('kx_me',null);try{caches.delete(OFF)}catch(e){}kill();clearAud();hideModal();tab(false);show('authV');
 if(silent&&had)$('#inErr').textContent='Sessiya tugadi. Qaytadan kiring.'}
$('#logout').onclick=()=>modal('Chiqasizmi?','Qayta kirish uchun login va parolingiz kerak bo\'ladi.',[['Bekor qilish'],['Chiqish',()=>logout(false),'pri']]);

/* ---------- admin ---------- */
$('#toAdmin').onclick=()=>ADM?loadAdmin():show('adminLoginV');
$('#admBack').onclick=()=>show('authV');
$('#fAdm').onsubmit=async e=>{e.preventDefault();$('#aErr').textContent='';
 try{await wake();hideModal();const d=await jsend('POST','/api/admin/login',{login:$('#aLogin').value,password:$('#aPass').value,key:$('#aKey').value});
  ADM=d.token;ls.set('kx_admin',ADM);$('#aPass').value='';$('#aKey').value='';loadAdmin()}catch(x){$('#aErr').textContent=x.message}};
addEventListener('online',()=>{if(!$('#lib').classList.contains('hide'))$('#note').innerHTML=''});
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
 try{if(!ME){try{ME=await api('/api/auth/me');ls.set('kx_me',JSON.stringify(ME))}catch(e){ME=JSON.parse(ls.get('kx_me')||'null');if(!ME)throw e}}
  ls.set('kx_me',JSON.stringify(ME));$('#who').textContent=ME.first_name+' '+ME.last_name;books=await api('/api/books');
  if(!navigator.onLine)$('#note').innerHTML='<div class="warn">📴 Internet yoʻq — oflayn rejim. Oldindan saqlangan boʻlaklarni tinglash mumkin.</div>'}
 catch(e){if(TOKEN)$('#note').innerHTML='<div class="warn">'+esc(e.message)+'</div>';return}renderShelf();
 api('/api/health').then(h=>{if(h.demo_mode)$('#note').innerHTML='<div class="warn">Demo rejim: tarjima soxta, ovoz o\'rniga signal.</div>'}).catch(()=>{})}
function renderShelf(){const el=$('#shelf');if(!books.length){el.innerHTML='<div class="empty">Hali kitob yo\'q. PDF yuklang yoki «Dunyo kutubxonasi»dan tanlang.</div>';return}
 el.innerHTML=books.map(b=>{const p=b.seg_count?Math.min(100,Math.round((b.finished?b.seg_count:b.pos_seg)/b.seg_count*100)):0;
  return `<div class="book"><div class="cover" style="background:hsl(${hue(b.title)} 45% 34%)">${esc(b.title.slice(0,40))}</div><div><h3>${esc(b.title)}</h3>
  <div class="meta">${esc(b.src_name||'Til aniqlanmagan')} · ${b.pages} bet</div><div class="bar"><i style="width:${p}%"></i></div>
  <div class="meta">${b.finished?"O'qib bo'lindi ✓":p+"% o'qildi"}</div>${b.ocr?`<div class="ocrnote">🔎 Skaner: ${b.ocr.done}/${b.ocr.total} bet tanildi${b.ocr.failed?' — '+esc(b.ocr.failed):''}</div>`:''}<div class="row"><button class="pri" data-open="${b.id}">${b.pos_seg||b.pos_sent?'Davom etish':'Boshlash'}</button><button data-del="${b.id}">O'chirish</button></div></div></div>`}).join('')}
$('#shelf').onclick=e=>{const o=e.target.closest('[data-open]'),d=e.target.closest('[data-del]');
 if(o)openBook(books.find(b=>b.id==o.dataset.open));
 if(d){const b=books.find(x=>x.id==d.dataset.del);modal("Kitobni o'chirasizmi?",'"'+b.title+'" va saqlangan joyi o\'chadi.',[['Bekor qilish'],["O'chirish",async()=>{try{await api('/api/books/'+b.id,{method:'DELETE'});books=books.filter(x=>x!==b);renderShelf()}catch(e){modal('Xatolik',e.message,[['Yaxshi']])}},'pri']])}};
function sendFile(f){return new Promise((res,rej)=>{const fd=new FormData();fd.append('file',f);const x=new XMLHttpRequest();x.open('POST','/api/books');x.timeout=600000;
 if(TOKEN)x.setRequestHeader('Authorization','Bearer '+TOKEN);
 x.upload.onprogress=ev=>{if(ev.lengthComputable){const p=ev.loaded/ev.total;modal('Kitob tayyorlanmoqda',p<1?'Yuborilmoqda: '+Math.round(p*100)+'%':'Matn ajratilmoqda… (katta kitobda 1–2 daqiqa)',[],p)}};
 x.onload=()=>{let d={};try{d=JSON.parse(x.responseText)}catch(e){}x.status<300?res(d):rej(Object.assign(new Error(d.detail||('Xato '+x.status)),{status:x.status}))};
 x.onerror=x.ontimeout=()=>rej(Object.assign(new Error("Aloqa uzildi."),{net:true}));x.send(fd)})}
$('#file').onchange=async e=>{const f=e.target.files[0];e.target.value='';if(!f)return;
 if(f.size>60*1024*1024){modal('Fayl juda katta','Ko\'pi bilan 60 MB bo\'lgan kitob yuklang.',[['Yaxshi']]);return}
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
const R={book:null,seg:null,pos:{seg:0,sent:0},st:'idle',tk:0,ended:null,waiter:null,segC:new Map(),audC:new Map(),saveT:null,hl:new Map()};
const setSt=s=>{R.st=s;const a=s==='playing'||s==='loading';mediaState(s);$('#pico').innerHTML=a?'<path d="M7 5h4v14H7zm6 0h4v14h-4z"/>':'<path d="M8 5v14l11-7z"/>';$('#play').setAttribute('aria-label',a?"To'xtatish":'Boshlash')};
const saveNow=k=>{clearTimeout(R.saveT);return R.book&&TOKEN?jsend('PUT','/api/books/'+R.book.id+'/position',R.pos,k).catch(()=>{}):Promise.resolve()};
function setPos(p){R.pos=p;if(R.book)ls.set('kx_pos_'+R.book.id,JSON.stringify({seg:p.seg,sent:p.sent,t:Date.now()}));clearTimeout(R.saveT);R.saveT=setTimeout(()=>saveNow(),1500);paint()}
function loadSeg(i){const k=P.lang+'|'+i;if(!R.segC.has(k)){const p=api(`/api/books/${R.book.id}/segments/${i}?lang=${P.lang}`);p.catch(()=>R.segC.delete(k));R.segC.set(k,p)}return R.segC.get(k)}
const aurl=(i,k)=>`/api/books/${R.book.id}/segments/${i}/audio/${k}?lang=${P.lang}&gender=${P.gender}&v=${R.book.v||''}`;
/* ---------- o'zbekcha ovoz telefonning o'zida (Gapiring, CC BY 4.0 — Gapi) ---------- */
const LT={w:null,ready:false,failed:false,p:0,pend:new Map(),seq:0,rtf:0,thr:1,local:0,srv:0,err:'',try1:false,n:0,slow:false};
const ltMode=()=>ls.get('kx_lt')||'ask';  // on | off | ask
const ltLang=()=>!!R.book&&(P.lang==='uz'||(P.lang==='orig'&&R.book.src_lang==='uz'));
const ltUse=()=>LT.ready&&!LT.failed&&!LT.slow&&ltMode()==='on'&&ltLang();
function ltUI(){const b=$('#ltBtn');if(!b)return;const m=ltMode();b.classList.toggle('on',m==='on'&&LT.ready);
 b.textContent=m!=='on'?'📱 Telefon ovozi':LT.slow?'📱 Sekin — server':LT.failed?'📱 Ovoz: server':LT.ready?'📱 Telefon ovozi ✓':'📱 Yuklanmoqda '+LT.p+'%'}
function ltStart(threads){if(LT.w||LT.failed||ltMode()!=='on')return;
 try{LT.w=new Worker('/gp/worker.js',{type:'module'})}catch(e){LT.failed=true;LT.err=String(e&&e.message||e);ltUI();return}
 LT.w.onmessage=e=>{const d=e.data;
  if(d.t==='prog'){LT.p=d.p;ltUI()}
  else if(d.t==='ready'){LT.ready=true;LT.p=100;LT.thr=d.threads||1;ltUI();if(ltLang()&&R.st!=='idle')status('📱 Endi oʻzbekcha ovoz telefonning oʻzida — cheksiz.')}
  else if(d.t==='fail'){console.warn('Gapiring:',d.msg);LT.err=d.msg||'';
   // ko'p yadroda xotira yetmasligi mumkin — bitta yadroda qayta urinib ko'ramiz
   if(!LT.try1){LT.try1=true;try{LT.w.terminate()}catch(e){}LT.w=null;ltStart(1);return}
   LT.failed=true;ltUI()}
  else if(d.t==='wav'||d.t==='err'){const p=LT.pend.get(d.id);LT.pend.delete(d.id);if(!p)return;
   if(d.t==='wav'&&d.ms>0){const r=d.dur/(d.ms/1000);LT.rtf=LT.rtf?LT.rtf*.6+r*.4:r;LT.n++;
    // telefon gapni o'qilishidan sekinroq tayyorlasa — jimlik bo'lmasin: telefon ovozini to'xtatib, serverga o'tamiz
    if(LT.n>=2&&LT.rtf<0.9&&!LT.slow){LT.slow=true;setTimeout(()=>{try{LT.w&&LT.w.terminate()}catch(e){}LT.w=null;
     for(const q of LT.pend.values())q.rej(new Error('sekin'));LT.pend.clear();ltUI();
     status('📱 Telefoningiz bu ovoz uchun sekin ('+LT.rtf.toFixed(2)+'×) — server ovoziga oʻtildi.')},0)}}
   d.t==='wav'?p.res(URL.createObjectURL(new Blob([d.buf],{type:'audio/wav'}))):p.rej(new Error(d.msg))}};
 LT.w.onerror=e=>{console.warn('Gapiring worker',e.message);LT.err='worker: '+(e.message||'yuklanmadi')+(e.filename?' ('+e.filename.split('/').pop()+':'+e.lineno+')':'')+' · iso='+crossOriginIsolated;
  if(!LT.try1&&!LT.ready){LT.try1=true;try{LT.w.terminate()}catch(x){}LT.w=null;ltStart(1);return}
  LT.failed=true;for(const p of LT.pend.values())p.rej(new Error('ovoz'));LT.pend.clear();ltUI()};
 LT.w.postMessage({t:'load',threads});ltUI()}
const ltSay=(text,prio)=>new Promise((res,rej)=>{const id=++LT.seq;LT.pend.set(id,{res,rej});
 LT.w.postMessage({t:'say',id,text,voice:P.gender==='m'?'m1':'f1',prio:!!prio})});
function ltClear(){if(LT.w)LT.w.postMessage({t:'clear'})}
function ltAsk(){if(ltMode()!=='ask'||!ltLang())return;
 modal('📱 Cheksiz oʻzbekcha ovoz',"Oʻzbekcha kitoblarni telefonning oʻzi tabiiy ovozda oʻqiydi: limitsiz, bepul, internetsiz ham. Buning uchun bir marta ~117 MB model yuklanadi (Wi-Fi tavsiya qilinadi). Yuklanguncha server ovozi ishlaydi.",
  [['Keyinroq',()=>{ls.set('kx_lt','off');ltUI()}],['Ha, yuklash',()=>{ls.set('kx_lt','on');ltStart()},'pri']])}
$('#ltBtn').onclick=()=>{const m=ltMode();
 if(m==='on'){modal('📱 Telefon ovozi',(LT.slow?'Telefon sekin ishladi ('+LT.rtf.toFixed(2)+'× — kamida 1× kerak), shuning uchun server ovozi ishlatilmoqda.':LT.ready?'Ishlayapti ✓':LT.failed?"Bu telefonda ishlamadi — server ovozi ishlatilmoqda.\nSabab: "+(LT.err||'nomaʼlum'):'Model yuklanmoqda: '+LT.p+'%')+
  (LT.rtf?'\nTezlik: '+LT.rtf.toFixed(2)+'× (1 dan katta boʻlsa — toʻxtamay oʻqiydi) · yadrolar: '+LT.thr+'\nTelefonda: '+LT.local+' gap · serverdan (zaxira): '+LT.srv+' gap':'')+
  "\n\nOʻzbekcha ovoz: Gapiring (Gapi), CC BY 4.0 — Kyutai Pocket TTS asosida.",[['Oʻchirish',()=>{ls.set('kx_lt','off');ltClear();clearAud();ltUI()}],
   (LT.failed||LT.slow)?['Qayta urinish',()=>{try{LT.w&&LT.w.terminate()}catch(e){}Object.assign(LT,{w:null,failed:false,slow:false,ready:false,try1:false,err:'',p:0,n:0,rtf:0});ltStart()},'pri']:['Yaxshi',null,'pri']]);return}
 ls.set('kx_lt','ask');ltAsk()};
function loadAud(i,k,fast){const u=aurl(i,k);if(ltMode()==='on'&&ltLang())ltStart();if(!R.audC.has(u)){
  const srv=()=>audioBlob(u,fast?u+'&fast=1':u);
  let p;
  if(ltUse()){const loc=loadSeg(i).then(s=>ltSay(s.sentences[k],fast)).then(x=>{LT.local++;return x});
   if(!fast)p=loc.catch(e=>e&&e.message==='bekor qilindi'?Promise.reject(e):(LT.srv++,srv()));
   else p=new Promise((res,rej)=>{let done=false,errs=0;const ok=x=>{if(done){x&&x.startsWith('blob:')&&setTimeout(()=>URL.revokeObjectURL(x),1000);return}done=true;res(x)};
    const bad=e=>{if(++errs>=2&&!done)rej(e)};let backup=false;
    const go=()=>{if(done||backup)return;backup=true;LT.srv++;srv().then(ok,bad)};
    // telefon 6 soniyada ulgurmasa — shu gap server ovozida, telefon esa keyingi gaplarni tayyorlashda davom etadi
    const t=setTimeout(go,3500);loc.then(x=>{clearTimeout(t);ok(x)},e=>{clearTimeout(t);if(e&&e.message==='bekor qilindi'){done=true;rej(e)}else{errs++;go()}})})}
  else p=srv();
  p.catch(()=>R.audC.delete(u));R.audC.set(u,p)}return R.audC.get(u)}
/* Hozirgi gap: oldindan boshlangan so'rov 3 soniyada kelmasa, parallel tezkor so'rov — qaysi biri birinchi */
function loadNow(i,k){const u=aurl(i,k),p=loadAud(i,k,true);
 if(ltUse()){/* telefon oldindan tayyorlayotgan gap 6 soniyada kelmasa — server ovozi, o'qish to'xtamaydi */
  let settled=false;p.then(()=>settled=true,()=>settled=true);
  return Promise.race([p,new Promise(r=>setTimeout(r,3500)).then(()=>settled?p:(LT.srv++,audioBlob(u+'#lt',u+'&fast=1').catch(()=>p)))])}
 let done=false;p.then(()=>done=true,()=>done=true);
 const backup=new Promise(r=>setTimeout(r,3000)).then(()=>done?p:audioBlob(u+'#fast',u+'&fast=1').then(x=>{R.audC.set(u,Promise.resolve(x));return x}).catch(()=>p));
 return Promise.race([p,backup])}
function dropAud(u){const p=R.audC.get(u);R.audC.delete(u);const ac=AUDIO_AC.get(u);ac&&ac.abort();p&&p.then(x=>URL.revokeObjectURL(x)).catch(()=>{})}
const clearAud=()=>{ltClear();[...R.audC.keys()].forEach(dropAud)};
function paint(){const b=R.book;if(!b)return;const i=R.pos.seg,n=b.seg_count;$('#pfill').style.width=Math.min(100,i/n*100)+'%';
 if(i>=n){$('#where').textContent='Kitob tugadi';$('#text').textContent='Kitob oxiriga yetdingiz. «Fikr va savollar» tugmasini bosing.';return}
 const s=R.seg&&R.seg.idx===i?R.seg:null;
 $('#where').textContent=s?`${s.page}-bet · ${i+1}/${n}-bo'lak`:'';$('#srcl').textContent=s&&s.src_name?'Kitob tili: '+s.src_name:'';
 if(!s){$('#text').innerHTML='<span class="meta">Tayyorlanmoqda…</span>';return}
 $('#orig').textContent=s.original;
 $('#text').innerHTML=s.sentences.map((t,k)=>`<span data-k="${k}" class="${k===R.pos.sent?'on':k<R.pos.sent?'done':''}${R.hl.has(i+'|'+k+'|'+P.lang)?' hl':''}">${esc(t)}</span> `).join('');
 const on=$('#text .on');if(on){const r=on.getBoundingClientRect();if(r.bottom>innerHeight-240||r.top<70)on.scrollIntoView({block:'center',behavior:'smooth'})}}
async function showSeg(){if(R.pos.seg>=R.book.seg_count){paint();return}try{const s=await loadSeg(R.pos.seg);if(s.idx===R.pos.seg){R.seg=s;paint()}}catch(e){status(e.message)}}
const playUrl=u=>new Promise(res=>{R.ended=res;A.onended=()=>res(true);A.onerror=()=>res('err');A.src=u;A.playbackRate=P.rate;A.play().catch(()=>res('blocked'))});
const waitResume=()=>new Promise(r=>R.waiter=r);
function kill(){flushL();R.tk++;A.pause();R.ended&&R.ended(false);R.waiter&&R.waiter(false);R.ended=R.waiter=null;setSt('idle')}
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
  if(tk!==R.tk)return;setPos({seg:i+1,sent:0});
  if(SL.seg){SL.seg=false;sleepLabel();saveNow();kill();status('⏾ Uxlash taymeri: boʻlak oxirida toʻxtatildi. Yaxshi dam oling!');return}}}
const unlock=()=>{try{A.src=SILENT;A.play().catch(()=>{})}catch(e){}};
$('#play').onclick=()=>{if(R.st==='playing'||R.st==='loading'){A.pause();setSt('paused');status("To'xtatildi. Joy saqlandi.");saveNow();flushL();return}
 if(R.st==='paused'){status('');if(R.waiter){const w=R.waiter;R.waiter=null;w(true)}else{setSt('playing');A.play().catch(()=>setSt('paused'))}return}
 unlock();run();ltAsk()};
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
$('#showOrig').onclick=()=>{const o=$('#orig');o.classList.toggle('hide');$('#showOrig').textContent=o.classList.contains('hide')?"Asl matn":'Asl matnni yashirish'};
$('#back').onclick=()=>{kill();clearAud();saveNow();loadLib()};
addEventListener('pagehide',()=>saveNow(true));document.addEventListener('visibilitychange',()=>document.hidden&&saveNow(true));
/* ---------- ilova: o'rnatish, qulf ekranidagi boshqaruv ---------- */
if('serviceWorker' in navigator)addEventListener('load',()=>navigator.serviceWorker.register('/sw.js').catch(()=>{}));
let installEv=null;const isIOS=/iphone|ipad|ipod/i.test(navigator.userAgent),standalone=matchMedia('(display-mode: standalone)').matches||navigator.standalone;
addEventListener('beforeinstallprompt',e=>{e.preventDefault();installEv=e;$('#installBtn').classList.remove('hide')});
addEventListener('appinstalled',()=>{installEv=null;$('#installBtn').classList.add('hide')});
if(isIOS&&!standalone)$('#installBtn').classList.remove('hide');
if(/android/i.test(navigator.userAgent)&&!standalone)fetch('/app.apk',{method:'HEAD'}).then(r=>{if(r.ok){$('#apkBtn').classList.remove('hide');$('#installBtn').classList.add('hide')}}).catch(()=>{});
$('#installBtn').onclick=async()=>{if(installEv){installEv.prompt();const r=await installEv.userChoice;if(r.outcome==='accepted')$('#installBtn').classList.add('hide');installEv=null;return}
 modal("Ilovani o'rnatish",isIOS?"Safari'da pastdagi «Ulashish» (□↑) tugmasini bosing, so'ng «Bosh ekranga qo'shish»ni tanlang.":"Brauzer menyusidan (⋮) «Ilovani o'rnatish» yoki «Bosh ekranga qo'shish»ni tanlang.",[['Tushunarli']])};
const MS='mediaSession' in navigator?navigator.mediaSession:null;
function mediaState(s){if(!MS)return;try{MS.playbackState=s==='playing'||s==='loading'?'playing':s==='paused'?'paused':'none';
 if(R.book&&s!=='idle')MS.metadata=new MediaMetadata({title:R.book.title,artist:'Kitobxon',album:(R.pos.seg+1)+'-bo\'lak',
  artwork:[{src:'/icon-192.png',sizes:'192x192',type:'image/png'},{src:'/icon-512.png',sizes:'512x512',type:'image/png'}]})}catch(e){}}
if(MS)try{MS.setActionHandler('play',()=>{if(R.st!=='playing'&&R.st!=='loading')$('#play').click()});
 MS.setActionHandler('pause',()=>{if(R.st==='playing'||R.st==='loading')$('#play').click()});
 MS.setActionHandler('nexttrack',()=>$('#next').click());MS.setActionHandler('previoustrack',()=>$('#prev').click())}catch(e){}


/* ---------- kichik xabar ---------- */
function toast(t){const d=document.createElement('div');d.className='toast';d.textContent=t;document.body.appendChild(d);setTimeout(()=>d.remove(),2200)}
const localDay=()=>{const d=new Date();return d.getFullYear()+'-'+String(d.getMonth()+1).padStart(2,'0')+'-'+String(d.getDate()).padStart(2,'0')};
const LANGN={uz:"O'zbekcha",ru:'Русский',en:'English',tr:'Türkçe',orig:'Asl tilida'};

/* ---------- tinglash statistikasi ---------- */
let LSEC=0;
function flushL(keep){if(LSEC<1||!TOKEN)return;const sec=Math.min(600,LSEC);LSEC=0;jsend('POST','/api/stats/listen',{seconds:sec,day:localDay()},keep).catch(()=>{})}
setInterval(()=>{if(R.st==='playing'&&!A.paused){LSEC++;if(LSEC>=60)flushL()}sleepTick()},1000);
document.addEventListener('visibilitychange',()=>{if(document.visibilityState==='hidden')flushL(true)});

/* ---------- uxlash taymeri ---------- */
const SL={end:0,seg:false};
function sleepLabel(){const b=$('#sleepBtn');if(SL.end){const r=Math.max(0,SL.end-Date.now()),m=Math.floor(r/60000),s=Math.floor(r/1000)%60;b.textContent='⏾ '+m+':'+String(s).padStart(2,'0');b.classList.add('on')}
 else if(SL.seg){b.textContent="⏾ Bo'lak oxirida";b.classList.add('on')}else{b.textContent='⏾ Taymer';b.classList.remove('on')}}
function setSleep(m){SL.end=m>0?Date.now()+m*60000:0;SL.seg=m==='seg';A.volume=1;sleepLabel();if(m)toast(m==='seg'?"⏾ Bo'lak tugagach to'xtaydi":'⏾ '+m+' daqiqadan keyin to\'xtaydi')}
function sleepTick(){if(!SL.end)return;const r=SL.end-Date.now();sleepLabel();
 if(r<=10000&&r>0)A.volume=Math.max(0.05,r/10000);
 if(r<=0){SL.end=0;A.volume=1;sleepLabel();if(R.st==='playing'||R.st==='loading'){A.pause();setSt('paused');saveNow();flushL();status("⏾ Uxlash taymeri: to'xtatildi. Yaxshi dam oling!")}}}
$('#sleepBtn').onclick=()=>modal('⏾ Uxlash taymeri',"Tinglash qachon to'xtasin?",[['15 daq',()=>setSleep(15)],['30 daq',()=>setSleep(30)],['60 daq',()=>setSleep(60)],["Bo'lak oxirida",()=>setSleep('seg')],["O'chirish",()=>setSleep(0)]]);

/* ---------- hoshiyalar: o'quvchida ---------- */
async function saveHl(seg,sent,text){if(!R.book||!text)return;
 try{const h=await jsend('POST','/api/books/'+R.book.id+'/highlights',{seg,sent,lang:P.lang,text:text.slice(0,3000)});
  R.hl.set(seg+'|'+sent+'|'+P.lang,h.id);paint();toast('🖍 Hoshiyaga saqlandi')}catch(e){toast(e.message)}}
$('#hlBtn').onclick=()=>{const s=R.seg;if(!s||s.idx!==R.pos.seg){toast('Avval matn yuklansin');return}const k=Math.min(R.pos.sent,s.sentences.length-1);saveHl(s.idx,k,s.sentences[k])};
const selInText=()=>{const sel=getSelection();if(!sel||sel.isCollapsed||!sel.rangeCount)return null;const t=sel.toString().replace(/\s+/g,' ').trim();
 if(t.length<3||$('#reader').classList.contains('hide'))return null;const n=sel.anchorNode;const el=n&&(n.nodeType===1?n:n.parentElement);
 if(!el||!$('#text').contains(el))return null;const sp=el.closest('span[data-k]');return{text:t,k:sp?+sp.dataset.k:R.pos.sent}};
document.addEventListener('selectionchange',()=>$('#hlFab').classList.toggle('hide',!selInText()));
$('#hlFab').addEventListener('pointerdown',e=>e.preventDefault());
$('#hlFab').onclick=()=>{const x=selInText();$('#hlFab').classList.add('hide');if(!x||!R.seg)return;saveHl(R.seg.idx,x.k,x.text);getSelection().removeAllRanges()};

/* ---------- profil: hoshiyalar va statistika ---------- */
let HLG=[];
async function openProf(tab){show('prof');$('#pName').textContent=ME?ME.first_name+' '+ME.last_name:'Profil';pTab(tab||'hl')}
function pTab(t){for(const b of document.querySelectorAll('[data-pt]'))b.classList.toggle('on',b.dataset.pt===t);
 $('#pHl').classList.toggle('hide',t!=='hl');$('#pSt').classList.toggle('hide',t!=='st');t==='hl'?loadHlList():loadStats()}
document.querySelector('.ptabs').onclick=e=>{const b=e.target.closest('[data-pt]');if(b)pTab(b.dataset.pt)};
$('#toProf').onclick=()=>openProf('hl');$('#pBack').onclick=()=>loadLib();
async function loadHlList(){const el=$('#pHl');el.innerHTML='<p class="meta">Yuklanmoqda…</p>';
 try{HLG=await api('/api/highlights')}catch(e){el.innerHTML='<div class="warn">'+esc(e.message)+'</div>';return}
 if(!HLG.length){el.innerHTML='<div class="empty">Hali hoshiya yoʻq.<br><br>Kitob oʻqiyotganda kerakli qatorni barmoq bilan belgilang va <b>🖍 Hoshiyaga saqlash</b> ni bosing yoki pastdagi <b>🖍 Hoshiya</b> tugmasi bilan hozirgi gapni saqlang.</div>';return}
 el.innerHTML=HLG.map((g,gi)=>`<div class="hgroup"><button data-g="${gi}"><span>📖 ${esc(g.title)}</span><small>${g.items.length} ta hoshiya ▾</small></button>
  <div class="${gi?'hide':''}" id="hg${gi}">${g.items.map(h=>`<div class="hitem" id="hi${h.id}"><q>${esc(h.text)}</q>
  <div class="meta">📄 ${h.page}-bet · ${LANGN[h.lang]||h.lang} · ${dt(h.created_at)}</div>
  <div class="row"><button class="pri" data-go="${gi}:${h.id}">Kitobda ochish</button><button data-share="${gi}:${h.id}">📤 Ulashish</button><button data-hdel="${h.id}">Oʻchirish</button></div></div>`).join('')}</div></div>`).join('')}
let CFG=null;
async function shareHl(grp,h){let url,token;
 try{await wake();hideModal();const r=await jsend('POST','/api/highlights/'+h.id+'/share',{});url=r.url;token=r.token;if(!CFG)CFG=await api('/api/config')}catch(e){modal("Ulashib bo'lmadi",e.message,[['Yaxshi']]);return}
 if(CFG&&CFG.tg_bot){const bot='https://t.me/'+CFG.tg_bot+'?start=q_'+token;
  modal('📤 Iqtibosni ulashish',"Telegram ochiladi: «Start» → «📤 Do'stga yuborish» → kimga yuborishni tanlang. Do'stingizga havolasiz chiroyli matn boradi, bossa sehrli kitob ochiladi.",
   [['✈️ Telegram',()=>{location.href=bot}],['🔗 Havolani nusxalash',async()=>{try{await navigator.clipboard.writeText(url);toast('Havola nusxalandi')}catch(e){prompt('Havolani nusxalang:',url)}}]]);return}
 const text='🖍 «'+grp.title+'» kitobidan iqtibos. Ochib koʻring ✨';
 const tg='https://t.me/share/url?url='+encodeURIComponent(url)+'&text='+encodeURIComponent(text);
 const btns=[['✈️ Telegram',()=>{location.href=tg}]];
 if(navigator.share)btns.push(['Boshqa ilova',()=>navigator.share({title:'Kitobxon — iqtibos',text,url}).catch(()=>{})]);
 btns.push(['🔗 Nusxalash',async()=>{try{await navigator.clipboard.writeText(url);toast('Havola nusxalandi')}catch(e){prompt('Havolani nusxalang:',url)}}]);
 modal('📤 Iqtibosni ulashish',"Do'stingiz havolani ochganda kitob ochilib, ichidan nur taraladi va iqtibos chiroyli koʻrinishda paydo boʻladi.",btns)}
$('#pHl').onclick=async e=>{const g=e.target.closest('button[data-g]'),go=e.target.closest('[data-go]'),del=e.target.closest('[data-hdel]'),sh=e.target.closest('[data-share]');
 if(sh){const[gi,id]=sh.dataset.share.split(':');const grp=HLG[+gi];shareHl(grp,grp.items.find(x=>x.id==id));return}
 if(g){$('#hg'+g.dataset.g).classList.toggle('hide');return}
 if(go){const[gi,id]=go.dataset.go.split(':');const grp=HLG[+gi],h=grp.items.find(x=>x.id==id);
  try{if(!books.length)books=await api('/api/books')}catch(x){}
  const b=books.find(x=>x.id===grp.book_id);if(!b){modal('Topilmadi','Kitob topilmadi.',[['Yaxshi']]);return}
  if(P.lang!==h.lang){P.lang=h.lang;saveP()}openBook(b,{seg:h.seg,sent:h.sent});return}
 if(del){const id=+del.dataset.hdel;modal("Hoshiyani o'chirasizmi?",'',[['Bekor qilish'],["O'chirish",async()=>{try{await api('/api/highlights/'+id,{method:'DELETE'});
  for(const[k,v]of R.hl)if(v===id)R.hl.delete(k);loadHlList()}catch(x){modal('Xatolik',x.message,[['Yaxshi']])}},'pri']])}};
const WD=['Ya','Du','Se','Ch','Pa','Ju','Sh'];
async function loadStats(){const el=$('#pSt');flushL();el.innerHTML='<p class="meta">Yuklanmoqda…</p>';await sleep(300);
 let d;try{d=await api('/api/stats?today='+localDay())}catch(e){el.innerHTML='<div class="warn">'+esc(e.message)+'</div>';return}
 const hm=m=>m>=60?Math.floor(m/60)+' soat '+(m%60)+' daq':m+' daq',mx=Math.max(1,...d.week.map(w=>w.min));
 const hs=(m,sec)=>sec>0&&sec<60?'<1 daq':hm(m);
 el.innerHTML=`<div class="stats"><div class="stat"><b>${hs(d.today_min,d.today_sec)}</b><span>Bugun tinglandi</span></div>
  <div class="stat"><b>🔥 ${d.streak}</b><span>Ketma-ket kunlar</span></div><div class="stat"><b>${hs(d.total_min,d.total_sec)}</b><span>Jami tinglangan</span></div>
  <div class="stat"><b>${d.finished}/${d.books}</b><span>Tugatilgan kitoblar</span></div><div class="stat"><b>🖍 ${d.highlights}</b><span>Hoshiyalar</span></div>
  <div class="stat"><b>${hm(d.best_day_min)}</b><span>Eng koʻp tinglangan kun</span></div></div>
  <div class="week">${d.week.map(w=>`<div><span>${w.min||''}</span><i style="height:${Math.round(w.min/mx*100)}%"></i>${WD[new Date(w.day+'T12:00').getDay()]}</div>`).join('')}</div>
  <p class="meta">Oxirgi 7 kun (daqiqa). Har kuni kamida 1 daqiqa tinglasangiz, 🔥 seriya oʻsib boradi.</p>`}

/* ---------- oflayn tinglash ---------- */
async function offDl(n){if(!R.book)return;if(!('caches' in window)){modal('Imkoni yoʻq','Bu brauzer oflayn saqlashni qoʻllamaydi.',[['Yaxshi']]);return}
 const b=R.book,from=R.pos.seg,to=Math.min(b.seg_count,from+n);let done=0,secs=0,stop=false;
 modal('📥 Oflayn saqlanmoqda',"Internetsiz tinglash uchun yuklanmoqda…",[['Toʻxtatish',()=>{stop=true}]],0);
 try{await wake();const cache=await caches.open(OFF);
  for(let i=from;i<to&&!stop;i++){const su=`/api/books/${b.id}/segments/${i}?lang=${P.lang}`;
   const r=await fetch(su,{headers:hdr(su),cache:'no-store'});if(!r.ok)throw new Error((await r.json().catch(()=>({}))).detail||'Xato '+r.status);
   await cache.put(su,r.clone());const s=await r.json();
   for(let k=0;k<s.sentences.length&&!stop;k++){const au=aurl(i,k);if(await cache.match(au))continue;
    const a=await fetch(au,{headers:hdr(au)});if(a.ok){await cache.put(au,a.clone());secs+=s.sentences[k].length/14}}
   done++;if(!stop)modal('📥 Oflayn saqlanmoqda',`${done}/${to-from} boʻlak saqlandi…`,[['Toʻxtatish',()=>{stop=true}]],done/(to-from))}
  modal('Tayyor ✓',`${done} boʻlak (taxminan ${Math.max(1,Math.round(secs/60))} daqiqa) internetsiz tinglash uchun saqlandi. Internet boʻlmasa ham shu joydan tinglay olasiz.`,[['Yaxshi']])}
 catch(e){modal("Saqlab bo'lmadi",(done?done+' boʻlak saqlandi. ':'')+e.message,[['Yaxshi']])}}
$('#offBtn').onclick=()=>modal('📥 Oflayn tinglash',"Hozirgi joydan boshlab nechta boʻlakni telefonga saqlaymiz? (1 boʻlak ≈ 1 daqiqa). Tanlangan til va ovoz bilan saqlanadi.",
 [['5',()=>offDl(5)],['10',()=>offDl(10)],['20',()=>offDl(20)],['Xotirani tozalash',async()=>{try{await caches.delete(OFF)}catch(e){}toast('Oflayn xotira tozalandi')}]]);

function openBook(b,at){kill();clearAud();R.book=b;setTimeout(()=>{if(ltMode()==='on'&&ltLang())ltStart();ltUI()},0);R.seg=null;R.segC.clear();R.hl=new Map();
 R.pos=at?{seg:at.seg,sent:at.sent}:b.pos_seg>=b.seg_count?{seg:0,sent:0}:{seg:b.pos_seg,sent:b.pos_sent};if(at)saveNow();
 if(!at&&!navigator.onLine){try{const lp=JSON.parse(ls.get('kx_pos_'+b.id));if(lp&&lp.seg<b.seg_count)R.pos={seg:lp.seg,sent:lp.sent}}catch(e){}}
 $('#rtitle').textContent=b.title;status('');show('reader');syncOpts();paint();showSeg();
 api('/api/books/'+b.id+'/highlights').then(l=>{if(R.book!==b)return;for(const h of l)R.hl.set(h.seg+'|'+h.sent+'|'+h.lang,h.id);paint()}).catch(()=>{})}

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