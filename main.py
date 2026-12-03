"""
Kitobxon — PDF kitobni o'zbek tilida ovoz chiqarib o'qib beruvchi dastur.
Bitta fayl: FastAPI backend + ichiga joylangan veb-sahifa.

Ishga tushirish:
    pip install -r requirements.txt
    uvicorn main:app --host 0.0.0.0 --port 8000

Sozlamalar (muhit o'zgaruvchilari, hammasi ixtiyoriy):
    LLM_PROVIDER     gemini | groq | openrouter | none     (standart: gemini)
    GEMINI_API_KEY   https://aistudio.google.com yoki Google Cloud kaliti (bepul)
    GEMINI_MODEL     standart: gemini-3.5-flash-lite (bepul)
    LLM_API_KEY      Groq / OpenRouter kaliti
    LLM_MODEL        standart: openai/gpt-oss-120b
    GOOGLE_FALLBACK  true — LLM ishlamasa bepul Google Translate
    DATA_DIR         ma'lumotlar papkasi (standart: data)
    REVIEW_MAX_CHARS tahlil uchun matn hajmi (standart: 25000)
    DEMO_MODE        true — internetsiz sinov
    DATABASE_URL     Postgres manzili (Neon). Bo'lmasa — SQLite (server qayta ishga tushsa o'chadi)
    ADMIN_LOGIN, ADMIN_PASSWORD, ADMIN_KEY — admin paneliga kirish (faqat Render sozlamalarida saqlang!)

Ovoz: Microsoft Edge (edge-tts), bepul, kalitsiz — Madina (ayol) va Sardor (erkak).
"""

import asyncio
import hashlib
import hmac
import secrets
import json
import logging
import os
import re
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import httpx
from fastapi import Depends, FastAPI, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy import (JSON, Boolean, DateTime, ForeignKey, Integer, String, Text, UniqueConstraint,
                        create_engine, event, select)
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
REVIEW_MAX_CHARS = int(env("REVIEW_MAX_CHARS", "25000"))
MAX_UPLOAD_MB = int(env("MAX_UPLOAD_MB", "60"))
# Neon "psql 'postgresql://...'" ko'rinishida nusxalansa ham to'g'ri manzilni ajratib olamiz
_db = re.search(r"postgres(?:ql)?://[^\s'\"]+", env("DATABASE_URL"))
DATABASE_URL = _db.group(0) if _db else ""
if env("DATABASE_URL") and not DATABASE_URL:
    log.error("DATABASE_URL noto'g'ri: postgresql:// bilan boshlanishi kerak. Vaqtincha SQLite ishlatiladi.")
ADMIN_LOGIN = env("ADMIN_LOGIN").lower()
ADMIN_PASSWORD = env("ADMIN_PASSWORD")
ADMIN_KEY = env("ADMIN_KEY")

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


_fails: dict[str, list[float]] = defaultdict(list)


def throttle(request: Request) -> None:
    """Parolni taxmin qilishga urinishlarni sekinlatish: 10 daqiqada 10 ta xato."""
    ip = request.headers.get("x-forwarded-for", request.client.host if request.client else "?").split(",")[0]
    now = time.time()
    _fails[ip] = [t for t in _fails[ip] if now - t < 600]
    if len(_fails[ip]) >= 10:
        raise AppError("too_many", "Juda ko'p noto'g'ri urinish. 10 daqiqadan keyin qayta urinib ko'ring.", 429)


def note_fail(request: Request) -> None:
    ip = request.headers.get("x-forwarded-for", request.client.host if request.client else "?").split(",")[0]
    _fails[ip].append(time.time())


def bearer(request: Request) -> str:
    h = request.headers.get("authorization", "")
    return h[7:].strip() if h.lower().startswith("bearer ") else ""


def current_user(request: Request, db: Session = Depends(get_db)) -> "User":
    tok = db.get(AuthToken, bearer(request)) if bearer(request) else None
    user = db.get(User, tok.user_id) if tok and tok.user_id else None
    if user is None:
        raise AppError("auth", "Iltimos, hisobingizga kiring.", 401)
    return user


def require_admin(request: Request, db: Session = Depends(get_db)) -> None:
    tok = db.get(AuthToken, bearer(request)) if bearer(request) else None
    if tok is None or not tok.is_admin:
        raise AppError("auth", "Admin sifatida kiring.", 401)


def get_book(book_id: int, user: "User" = Depends(current_user), db: Session = Depends(get_db)) -> Book:
    book = db.get(Book, book_id)
    if book is None or book.user_id != user.id:
        raise AppError("not_found", "Kitob topilmadi.", 404)
    return book


# =====================================================================  MATN BILAN ISHLASH

_SENT_RE = re.compile(r"[^.!?…]+(?:[.!?…]+[\"»”’')\]]*|$)\s*")
_END_RE = re.compile(r"[.!?…\"»”’')\]]$")
_PAGE_NUM_RE = re.compile(r"^[-–—\s]*\d{1,4}[-–—\s]*$")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_RE.findall(text) if s.strip()]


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


def clean_page(raw: str) -> str:
    lines = [ln.strip() for ln in raw.splitlines()]
    text = "\n".join(ln for ln in lines if ln and not _PAGE_NUM_RE.match(ln))
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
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
        pages = [clean_page(p.get_text("text")) for p in doc]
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


class KeyedLocks:
    """Bir xil ish bir vaqtda ikki marta bajarilmasligi uchun."""

    def __init__(self):
        self._locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    def __call__(self, key: str) -> asyncio.Lock:
        return self._locks[key]


# =====================================================================  TARJIMA VA TAHLIL

LANG_NAMES = {"uz": "Uzbek (Latin script, modern literary standard)", "ru": "Russian", "en": "English", "tr": "Turkish"}
LANG_UZ = {"en": "Ingliz tili", "ru": "Rus tili", "uz": "O‘zbek tili", "tr": "Turk tili", "de": "Nemis tili",
           "fr": "Fransuz tili", "es": "Ispan tili", "ar": "Arab tili", "fa": "Fors tili", "kk": "Qozoq tili",
           "tg": "Tojik tili", "zh-cn": "Xitoy tili", "ja": "Yapon tili", "ko": "Koreys tili", "uk": "Ukrain tili"}

TRANSLATE_PROMPT = """You are the translator of an audiobook. Translate the PASSAGE into {lang} so it reads smoothly and naturally aloud, like a professional narrator reading a published translation. Keep the meaning, tone, names and dialogue. Silently repair PDF artifacts (broken words, running headers, stray page numbers, footnote marks). No notes or comments.{extra}
Return JSON only: {{"src": "ISO 639-1 code of the passage's language", "srcName": "that language's name in Uzbek, e.g. Ingliz tili", "s": ["sentence 1", "sentence 2", ...]}} — the translation split into sentences, each under 240 characters.

PREVIOUS CONTEXT (do not translate): {prev}

PASSAGE:
{text}"""

REVIEW_PROMPT = """You are a thoughtful literature teacher. Below are {scope} the book "{title}". Write everything in Uzbek (Latin script), warm and clear.
Return JSON only:
{{"xulosa": "short summary, 1-2 paragraphs", "fikr": "honest opinion: strengths, weaknesses, who should read it, 1 paragraph", "goyalar": ["5 key ideas or lessons"], "savollar": [8 items {{"q": "multiple-choice question testing understanding", "v": ["4 options"], "t": index of the correct option 0-3, "izoh": "one-sentence explanation"}}], "muhokama": ["4 open questions to discuss"]}}
{guard}

BOOK TEXT:
{text}"""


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


class Translator:
    OPENAI_URLS = {"groq": "https://api.groq.com/openai/v1", "openrouter": "https://openrouter.ai/api/v1",
                   "cerebras": "https://api.cerebras.ai/v1"}

    def __init__(self):
        self.http = httpx.AsyncClient(timeout=httpx.Timeout(45.0, connect=10.0))
        self.paused_until = 0.0
        self.gemini_thinking = True  # "thinkingLevel: low" — tezroq javob; model bilmasa o'chiramiz
        if LLM_PROVIDER == "gemini" and GEMINI_API_KEY:
            self.llm = "gemini"
        elif LLM_PROVIDER in self.OPENAI_URLS and LLM_API_KEY:
            self.llm = LLM_PROVIDER
        else:
            self.llm = None

    async def ask_json(self, prompt: str, max_tokens: int, timeout: float = 45.0) -> dict:
        """LLMdan JSON javob. Tez ishlamasa — LLMUnavailable (zaxira tarjimonga o'tiladi)."""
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
        if self.llm and time.monotonic() >= self.paused_until:
            try:
                extra = " Use correct official Uzbek Latin spelling (oʻ, gʻ with the ʻ sign) and natural Uzbek word order." if lang == "uz" else ""
                d = await self.ask_json(TRANSLATE_PROMPT.format(lang=LANG_NAMES[lang], extra=extra, prev=prev[-400:], text=text), 8192)
                sents = [p for s in d.get("s", []) if str(s).strip() for p in split_long(str(s).strip())]
                if sents:
                    src = str(d.get("src", ""))[:5].lower()
                    return {"src": src, "src_name": str(d.get("srcName") or LANG_UZ.get(src, src))[:60], "sentences": sents}
            except LLMUnavailable as exc:
                log.warning("LLM ishlamadi, 10 daqiqa Google Translate: %s", exc)
                self.paused_until = time.monotonic() + 600
        if not GOOGLE_FALLBACK:
            raise AppError("no_translator", "Tarjimon ishlamayapti. Kalitni tekshiring.", 502)
        return await self.google(text, lang)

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

        src = "uz" if detect_uzbek(text) else await run_in_threadpool(detect)
        if src == lang:
            return {"src": src, "src_name": LANG_UZ.get(src, src), "sentences": to_sentences(text)}
        try:
            out = await run_in_threadpool(tr)
        except Exception as exc:
            raise AppError("translate_failed", "Tarjima qilib bo'lmadi. Internetni tekshiring.", 502) from exc
        return {"src": src, "src_name": LANG_UZ.get(src, src), "sentences": to_sentences(out) or to_sentences(text)}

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


# =====================================================================  OVOZ (edge-tts, bepul)

VOICES = {
    "uz": ("uz-UZ-MadinaNeural", "uz-UZ-SardorNeural"),
    "ru": ("ru-RU-SvetlanaNeural", "ru-RU-DmitryNeural"),
    "en": ("en-US-JennyNeural", "en-US-GuyNeural"),
    "tr": ("tr-TR-EmelNeural", "tr-TR-AhmetNeural"),
    "multi": ("en-US-AvaMultilingualNeural", "en-US-AndrewMultilingualNeural"),
}


def pick_voice(lang: str, gender: str) -> str:
    f, m = VOICES.get(lang, VOICES["multi"])
    return m if gender == "m" else f


def demo_wav() -> bytes:
    import io, math, struct, wave
    buf, rate = io.BytesIO(), 16000
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
        n = int(rate * 0.8)
        w.writeframes(b"".join(struct.pack("<h", int(1500 * math.sin(2 * math.pi * 440 * i / rate) * min(1, i / 800, (n - i) / 800))) for i in range(n)))
    return buf.getvalue()


tts_locks = KeyedLocks()


async def synthesize(text: str, voice: str) -> Path:
    ext = "wav" if DEMO_MODE else "mp3"
    key = hashlib.sha256(f"{voice}|{text}".encode()).hexdigest()
    path = AUDIO_DIR / f"{key}.{ext}"
    if path.exists():
        return path
    async with tts_locks(key):
        if path.exists():
            return path
        if DEMO_MODE:
            audio = demo_wav()
        else:
            import edge_tts
            audio, err = b"", None
            for attempt in range(3):
                try:
                    buf = bytearray()
                    async for chunk in edge_tts.Communicate(text, voice).stream():
                        if chunk["type"] == "audio":
                            buf.extend(chunk["data"])
                    if buf:
                        audio = bytes(buf)
                        break
                except Exception as exc:
                    err = exc
                await asyncio.sleep(1 + attempt)
            if not audio:
                log.error("edge-tts xatosi: %r", err)
                raise AppError("tts_failed", "Ovoz yaratib bo'lmadi. Internetni tekshiring yoki edge-tts ni yangilang.", 502)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(audio)
        tmp.replace(path)
    return path


# =====================================================================  O'QISH MANTIG'I

tr_locks = KeyedLocks()


def segment_of(db: Session, book_id: int, idx: int) -> Segment:
    seg = db.scalar(select(Segment).where(Segment.book_id == book_id, Segment.idx == idx))
    if seg is None:
        raise AppError("not_found", "Bo'lak topilmadi.", 404)
    return seg


async def sentences_of(db: Session, tr: Translator, book: Book, idx: int, lang: str) -> list[str]:
    seg = segment_of(db, book.id, idx)
    if not book.src_lang and (script := detect_uzbek(seg.text)):
        book.src_lang, book.src_name = "uz", "O‘zbek tili (" + ("kirill" if script == "cyrl" else "lotin") + ")"
        db.commit()
    if lang == "orig" or book.src_lang == lang:
        return to_sentences(seg.text)

    def cached():
        t = db.scalar(select(Translation).where(Translation.book_id == book.id, Translation.idx == idx, Translation.lang == lang))
        return t.sentences if t else None

    if (c := cached()) is not None:
        return c
    async with tr_locks(f"{book.id}:{idx}:{lang}"):
        if (c := cached()) is not None:
            return c
        prev = segment_of(db, book.id, idx - 1).text if idx > 0 else ""
        res = await tr.translate(seg.text, prev, lang)
        if not book.src_lang and res["src"]:
            book.src_lang, book.src_name = res["src"], res["src_name"]
        db.add(Translation(book_id=book.id, idx=idx, lang=lang, sentences=res["sentences"]))
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
        return to_sentences(seg.text) if book.src_lang == lang else res["sentences"]


def book_json(b: Book) -> dict:
    return {"id": b.id, "v": b.file_hash[:12], "title": b.title, "pages": b.pages, "seg_count": b.seg_count, "src_lang": b.src_lang,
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
    except Exception as exc:
        log.error("Bazaga ulanib bo'lmadi (DATABASE_URL ni tekshiring): %r", exc)
        raise
    app.state.tr = Translator()
    yield
    await app.state.tr.http.aclose()


app = FastAPI(title="Kitobxon", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def _no_cache(request: Request, call_next):
    resp = await call_next(request)
    if request.url.path == "/" or (request.url.path.startswith("/api/") and "/audio/" not in request.url.path):
        resp.headers["Cache-Control"] = "no-store"
    return resp


@app.exception_handler(AppError)
async def _app_error(_: Request, exc: AppError):
    return JSONResponse(status_code=exc.status, content={"code": exc.code, "detail": exc.detail})


FIELD_UZ = {"first_name": "Ism", "last_name": "Familiya", "login": "Login", "password": "Parol", "phone": "Telefon raqami",
            "key": "Kalit", "file": "Fayl"}


@app.exception_handler(RequestValidationError)
async def _validation_error(_: Request, exc: RequestValidationError):
    fields = sorted({FIELD_UZ.get(str(e["loc"][-1]), str(e["loc"][-1])) for e in exc.errors()})
    return JSONResponse(status_code=422, content={"code": "invalid", "detail": "Tekshiring: " + ", ".join(fields) + " to'g'ri to'ldirilmagan."})


def get_tr(request: Request) -> Translator:
    return request.app.state.tr


class PositionIn(BaseModel):
    seg: int = Field(ge=0)
    sent: int = Field(ge=0)


class AnswersIn(BaseModel):
    answers: dict[str, int]


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML


@app.get("/api/health")
def health(tr: Translator = Depends(get_tr)):
    return {"ok": True, "demo_mode": DEMO_MODE, "llm": tr.llm, "model": GEMINI_MODEL if tr.llm == "gemini" else LLM_MODEL,
            "google_fallback": GOOGLE_FALLBACK, "tts": "edge", "db": "postgres" if DATABASE_URL else "sqlite",
            "admin": bool(ADMIN_LOGIN and ADMIN_PASSWORD and ADMIN_KEY)}


class RegisterIn(BaseModel):
    first_name: str = Field(min_length=1, max_length=60)
    last_name: str = Field(min_length=1, max_length=60)
    login: str = Field(min_length=3, max_length=60)
    password: str = Field(min_length=4, max_length=100)
    phone: str = Field(min_length=7, max_length=30)


class LoginIn(BaseModel):
    login: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=100)


class AdminLoginIn(LoginIn):
    key: str = Field(min_length=1, max_length=100)


def user_json(u: User) -> dict:
    return {"id": u.id, "first_name": u.first_name, "last_name": u.last_name, "login": u.login, "phone": u.phone}


def new_token(db: Session, user_id: int | None = None, is_admin: bool = False) -> str:
    t = secrets.token_urlsafe(32)
    db.add(AuthToken(token=t, user_id=user_id, is_admin=is_admin))
    db.commit()
    return t


@app.post("/api/auth/register", status_code=201)
def register(body: RegisterIn, db: Session = Depends(get_db)):
    login = body.login.strip().lower()
    if not re.fullmatch(r"[a-z0-9_.@-]{3,60}", login):
        raise AppError("bad_login", "Login faqat lotin harflari, raqamlar va _ . @ - belgilaridan iborat bo'lsin (kamida 3 ta).")
    phone = re.sub(r"[^\d+]", "", body.phone)
    if len(re.sub(r"\D", "", phone)) < 7:
        raise AppError("bad_phone", "Telefon raqamini to'g'ri kiriting, masalan +998901234567.")
    if login == ADMIN_LOGIN or db.scalar(select(User).where(User.login == login)):
        raise AppError("login_taken", "Bu login band. Boshqa login tanlang.", 409)
    user = User(first_name=body.first_name.strip(), last_name=body.last_name.strip(), phone=phone,
                login=login, pw_hash=hash_password(body.password), last_login=utcnow())
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise AppError("login_taken", "Bu login band. Boshqa login tanlang.", 409)
    return {"token": new_token(db, user.id), "user": user_json(user)}


@app.post("/api/auth/login")
def login(body: LoginIn, request: Request, db: Session = Depends(get_db)):
    throttle(request)
    user = db.scalar(select(User).where(User.login == body.login.strip().lower()))
    if user is None or not check_password(body.password, user.pw_hash):
        note_fail(request)
        raise AppError("bad_credentials", "Login yoki parol noto'g'ri.", 401)
    user.last_login = utcnow()
    db.commit()
    return {"token": new_token(db, user.id), "user": user_json(user)}


@app.post("/api/auth/logout", status_code=204)
def logout(request: Request, db: Session = Depends(get_db)):
    if (tok := db.get(AuthToken, bearer(request))) if bearer(request) else None:
        db.delete(tok)
        db.commit()


@app.get("/api/auth/me")
def me(user: User = Depends(current_user)):
    return user_json(user)


@app.post("/api/admin/login")
def admin_login(body: AdminLoginIn, request: Request, db: Session = Depends(get_db)):
    throttle(request)
    if not (ADMIN_LOGIN and ADMIN_PASSWORD and ADMIN_KEY):
        raise AppError("no_admin", "Admin sozlanmagan: Render'da ADMIN_LOGIN, ADMIN_PASSWORD, ADMIN_KEY ni kiriting.", 503)
    ok = same(body.login.strip().lower(), ADMIN_LOGIN) & same(body.password, ADMIN_PASSWORD) & same(body.key, ADMIN_KEY)
    if not ok:
        note_fail(request)
        raise AppError("bad_credentials", "Admin ma'lumotlari noto'g'ri.", 401)
    return {"token": new_token(db, is_admin=True)}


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
        if (old := db.scalar(select(Book).where(Book.user_id == user.id, Book.file_hash == digest))) is not None:
            return book_json(old)  # shu kitob avval yuklangan — joyi saqlangan
        name = file.filename or "kitob.pdf"
        fallback = re.sub(r"\.pdf$", "", name, flags=re.I).replace("_", " ").strip() or "Nomsiz kitob"
        title, pages, segs = await run_in_threadpool(extract_pdf, path, fallback)
    finally:
        path.unlink(missing_ok=True)  # PDF kerak emas: matn bazada saqlanadi
    book = Book(user_id=user.id, title=title, file_name=name[:300], file_hash=digest, pages=pages, seg_count=len(segs))
    # O'zbekcha kitob (lotin yoki kirill) — tarjima qilinmaydi, to'g'ridan-to'g'ri o'qiladi
    sample = " ".join(t for _, t in segs[2:30]) or " ".join(t for _, t in segs)
    if script := detect_uzbek(sample):
        book.src_lang, book.src_name = "uz", "O‘zbek tili (" + ("kirill" if script == "cyrl" else "lotin") + ")"
    book.segments = [Segment(idx=i, page=p, text=t) for i, (p, t) in enumerate(segs)]
    db.add(book)
    db.commit()
    return book_json(book)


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
    seg = segment_of(db, book.id, idx)
    sents = await sentences_of(db, tr, book, idx, lang)
    return {"idx": idx, "page": seg.page, "original": seg.text, "lang": lang, "sentences": sents,
            "src_lang": book.src_lang, "src_name": book.src_name}


@app.get("/api/books/{book_id}/segments/{idx}/audio/{sent}")
async def read_audio(idx: int, sent: int, lang: str = Query("uz", pattern="^(uz|ru|en|tr|orig)$"),
                     gender: str = Query("f", pattern="^(f|m)$"), v: str = Query(""), book: Book = Depends(get_book),
                     db: Session = Depends(get_db), tr: Translator = Depends(get_tr)):
    sents = await sentences_of(db, tr, book, idx, lang)
    if not 0 <= sent < len(sents):
        raise AppError("not_found", "Gap topilmadi.", 404)
    speak_lang = book.src_lang if lang == "orig" else lang
    voice = pick_voice(speak_lang, gender)
    text = normalize_uz_speech(sents[sent]) if speak_lang == "uz" else sents[sent]
    path = await synthesize(text, voice)
    # Brauzer faqat shu kitobning (v = fayl belgisi) audiosini xotirada saqlaydi
    cache = "private, max-age=86400" if v == book.file_hash[:12] else "no-store"
    return FileResponse(path, media_type="audio/wav" if DEMO_MODE else "audio/mpeg", headers={"Cache-Control": cache})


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
    partial = not book.finished
    upto = book.seg_count if book.finished else min(book.seg_count, book.pos_seg + 1)
    texts = list(db.scalars(select(Segment.text).where(Segment.book_id == book.id, Segment.idx < upto).order_by(Segment.idx)))
    raw = await tr.review(book.title, excerpts(texts, REVIEW_MAX_CHARS), partial)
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
    r = find_review(db, book.id) or Review(book_id=book.id, lang="uz")
    r.data, r.upto, r.partial, r.answers = data, upto, partial, {}
    db.add(r)
    db.commit()
    return review_json(r)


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
.shelf{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:16px}.book{display:grid;grid-template-columns:64px minmax(0,1fr);gap:14px;background:var(--card);border:1px solid var(--line);border-radius:16px;padding:14px}
.cover{height:92px;border-radius:4px 8px 8px 4px;box-shadow:inset 6px 0 0 rgba(0,0,0,.18);display:flex;align-items:flex-end;padding:6px;color:#fff;font:600 10px/1.2 Literata,serif;overflow:hidden}
.book h3{margin:0 0 4px;font-size:16px;line-height:1.25;overflow-wrap:anywhere}.bar{height:6px;border-radius:6px;background:var(--line);overflow:hidden;margin:8px 0 4px}.bar i{display:block;height:100%;background:var(--acc)}
.row{display:flex;gap:8px;margin-top:10px;flex-wrap:wrap}.empty{border:2px dashed var(--line);border-radius:16px;padding:28px;color:var(--mute);text-align:center}
.warn{background:#fff1ec;color:#5a1d10;border:1px solid #ffc6b8;border-radius:14px;padding:14px 16px;margin-bottom:18px}
.rtop{display:flex;gap:10px;align-items:center;flex-wrap:wrap;padding:12px max(5vw,16px);background:var(--bind);color:#fff;position:sticky;top:0;z-index:5}.rtop button{background:rgba(255,255,255,.14);color:#fff}.rtop h1{font-size:17px;margin:0;flex:1;overflow-wrap:anywhere}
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
   <label for="upPass">Parol</label><input id="upPass" type="text" autocomplete="new-password" required><div class="hint">Kamida 4 ta belgi</div>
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
  <div class="drop"><label for="file">⬆ PDF kitob yuklash</label><input id="file" type="file" accept="application/pdf,.pdf"></div>
 </div></header>
 <main class="band"><div class="wrap"><div id="note"></div><h2>Mening kitoblarim</h2><div id="shelf" class="shelf"></div></div></main>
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
let TOKEN=ls.get('kx_token'),ADM=ls.get('kx_admin'),ME=null;
const sleep=ms=>new Promise(r=>setTimeout(r,ms));

/* ---------- API ---------- */
function hdr(path){const t=path.startsWith('/api/admin/')?ADM:TOKEN;return t?{'Authorization':'Bearer '+t}:{}}
async function api(path,opt={}){let r;const o=Object.assign({cache:'no-store'},opt);o.headers=Object.assign({},hdr(path),opt.headers||{});
 try{r=await fetch(path,o)}catch(e){throw new Error("Serverga ulanib bo'lmadi. Internetni tekshiring.")}
 if(r.status===401&&!path.startsWith('/api/auth/')&&!path.startsWith('/api/admin/login')){path.startsWith('/api/admin/')?adminOut():logout(true);throw new Error('Qaytadan kiring.')}
 if(!r.ok){let d={};try{d=await r.json()}catch(e){}const e=new Error(d.detail||('Server xatosi ('+r.status+')'));e.status=r.status;throw e}
 return r.status===204?null:r.json()}
const jsend=(m,p,b,k)=>api(p,{method:m,headers:{'Content-Type':'application/json'},body:JSON.stringify(b),keepalive:!!k});
async function audioBlob(url){let r;try{r=await fetch(url,{headers:hdr(url)})}catch(e){throw new Error("Serverga ulanib bo'lmadi.")}
 if(!r.ok){let d={};try{d=await r.json()}catch(e){}throw new Error(d.detail||'Ovoz xatosi')}return URL.createObjectURL(await r.blob())}
/* Bepul server uxlab qolgan bo'lsa — uyg'onguncha kutamiz */
async function wake(){for(let i=0;i<24;i++){try{const r=await fetch('/api/health',{cache:'no-store'});if(r.ok)return true}catch(e){}
 if(i===1)modal("Server uyg'onmoqda…","Bir daqiqagacha kuting, server ishga tushyapti.",[],null);await sleep(5000)}return false}

/* ---------- UI ---------- */
function modal(t,x,btns,bar){$('#mT').textContent=t;$('#mX').textContent=x||'';$('#mB').classList.toggle('hide',bar==null);if(bar!=null)$('#mF').style.width=Math.round(bar*100)+'%';
 $('#mR').innerHTML='';(btns||[]).forEach(([l,f,c])=>{const b=document.createElement('button');b.textContent=l;if(c)b.className=c;b.onclick=()=>{hideModal();f&&f()};$('#mR').appendChild(b)});$('#modal').classList.remove('hide')}
const hideModal=()=>$('#modal').classList.add('hide');
const VIEWS=['authV','credsV','adminLoginV','adminV','lib','reader','review'];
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
$('#fUp').onsubmit=async e=>{e.preventDefault();$('#upErr').textContent='';const b=e.submitter;b&&(b.disabled=true);
 const body={first_name:$('#upFirst').value.trim(),last_name:$('#upLast').value.trim(),login:$('#upLogin').value.trim(),password:$('#upPass').value,phone:$('#upPhone').value.trim()};
 try{await wake();hideModal();signedIn(await jsend('POST','/api/auth/register',body));$('#cLogin').textContent=ME.login;$('#cPass').textContent=body.password;$('#upPass').value='';show('credsV')}
 catch(x){$('#upErr').textContent=x.message}finally{b&&(b.disabled=false)}};
$('#cCopy').onclick=async()=>{try{await navigator.clipboard.writeText('Kitobxon\nLogin: '+$('#cLogin').textContent+'\nParol: '+$('#cPass').textContent);$('#cCopy').textContent='Nusxalandi ✓'}catch(e){$('#cCopy').textContent="Skrinshot qilib oling"}};
$('#cGo').onclick=()=>{$('#cPass').textContent='';loadLib()};
async function logout(silent){try{if(TOKEN&&!silent)await api('/api/auth/logout',{method:'POST'})}catch(e){}TOKEN=null;ME=null;ls.set('kx_token',null);kill();tab(false);show('authV')}
$('#logout').onclick=()=>modal('Chiqasizmi?','Qayta kirish uchun login va parolingiz kerak bo\'ladi.',[['Bekor qilish'],['Chiqish',()=>logout(false),'pri']]);

/* ---------- admin ---------- */
$('#toAdmin').onclick=()=>ADM?loadAdmin():show('adminLoginV');
$('#admBack').onclick=()=>show('authV');
$('#fAdm').onsubmit=async e=>{e.preventDefault();$('#aErr').textContent='';
 try{await wake();hideModal();const d=await jsend('POST','/api/admin/login',{login:$('#aLogin').value,password:$('#aPass').value,key:$('#aKey').value});
  ADM=d.token;ls.set('kx_admin',ADM);$('#aPass').value='';$('#aKey').value='';loadAdmin()}catch(x){$('#aErr').textContent=x.message}};
function adminOut(){ADM=null;ls.set('kx_admin',null);show(TOKEN?'lib':'authV')}
$('#admOut').onclick=adminOut;$('#admRefresh').onclick=()=>loadAdmin();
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
function renderShelf(){const el=$('#shelf');if(!books.length){el.innerHTML='<div class="empty">Hali kitob yo\'q. Yuqoridagi tugma orqali PDF yuklang.</div>';return}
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
  catch(err){if(err.status===401)return;if(!err.net||attempt===1){modal("Yuklab bo'lmadi",err.message+(err.net?" Internetni tekshirib, qayta urinib ko'ring.":''),[['Yaxshi']]);return}
   modal('Kitob tayyorlanmoqda','Aloqa uzildi, qayta urinilmoqda…',[],0)}}};

/* ---------- o'quvchi ---------- */
const A=new Audio();
const R={book:null,seg:null,pos:{seg:0,sent:0},st:'idle',tk:0,ended:null,waiter:null,segC:new Map(),audC:new Map(),saveT:null};
const setSt=s=>{R.st=s;const a=s==='playing'||s==='loading';$('#pico').innerHTML=a?'<path d="M7 5h4v14H7zm6 0h4v14h-4z"/>':'<path d="M8 5v14l11-7z"/>';$('#play').setAttribute('aria-label',a?"To'xtatish":'Boshlash')};
const saveNow=k=>{clearTimeout(R.saveT);return R.book&&TOKEN?jsend('PUT','/api/books/'+R.book.id+'/position',R.pos,k).catch(()=>{}):Promise.resolve()};
function setPos(p){R.pos=p;clearTimeout(R.saveT);R.saveT=setTimeout(()=>saveNow(),1500);paint()}
function loadSeg(i){const k=P.lang+'|'+i;if(!R.segC.has(k)){const p=api(`/api/books/${R.book.id}/segments/${i}?lang=${P.lang}`);p.catch(()=>R.segC.delete(k));R.segC.set(k,p)}return R.segC.get(k)}
const aurl=(i,k)=>`/api/books/${R.book.id}/segments/${i}/audio/${k}?lang=${P.lang}&gender=${P.gender}&v=${R.book.v||''}`;
function loadAud(i,k){const u=aurl(i,k);if(!R.audC.has(u)){const p=audioBlob(u);p.catch(()=>R.audC.delete(u));R.audC.set(u,p)}return R.audC.get(u)}
function dropAud(u){const p=R.audC.get(u);R.audC.delete(u);p&&p.then(x=>URL.revokeObjectURL(x)).catch(()=>{})}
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
  let s;try{s=await loadSeg(i)}catch(e){if(tk===R.tk)fail(e);return}if(tk!==R.tk)return;
  R.seg=s;if(i+1<b.seg_count)loadSeg(i+1).catch(()=>{});
  const n=s.sentences.length;
  for(let k=Math.min(R.pos.sent,Math.max(0,n-1));k<n;k++){if(tk!==R.tk)return;setPos({seg:i,sent:k});
   const cur=loadAud(i,k);for(const d of[1,2])if(k+d<n)loadAud(i,k+d).catch(()=>{});if(k>=n-2&&i+1<b.seg_count)loadAud(i+1,0).catch(()=>{});
   let u;try{if(R.st!=='paused')setSt('loading');u=await cur}catch(e){if(tk===R.tk)fail(e);return}if(tk!==R.tk)return;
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
function restart(){const was=R.st!=='idle';kill();clearAud();if(was){unlock();run()}else showSeg()}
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
