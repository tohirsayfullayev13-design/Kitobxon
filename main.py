"""
Kitobxon — PDF kitobni o'zbek tilida ovoz chiqarib o'qib beruvchi dastur.
Bitta fayl: FastAPI backend + ichiga joylangan veb-sahifa.

Ishga tushirish:
    pip install -r requirements.txt
    uvicorn main:app --host 0.0.0.0 --port 8000

Sozlamalar (muhit o'zgaruvchilari, hammasi ixtiyoriy):
    LLM_PROVIDER     gemini | groq | openrouter | none     (standart: gemini)
    GEMINI_API_KEY   https://aistudio.google.com yoki Google Cloud kaliti (bepul)
    GEMINI_MODEL     standart: gemini-3.5-flash
    LLM_API_KEY      Groq / OpenRouter kaliti
    LLM_MODEL        standart: openai/gpt-oss-120b
    GOOGLE_FALLBACK  true — LLM ishlamasa bepul Google Translate
    DATA_DIR         ma'lumotlar papkasi (standart: data)
    REVIEW_MAX_CHARS tahlil uchun matn hajmi (standart: 25000)
    DEMO_MODE        true — internetsiz sinov

Ovoz: Microsoft Edge (edge-tts), bepul, kalitsiz — Madina (ayol) va Sardor (erkak).
"""

import asyncio
import hashlib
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
GEMINI_MODEL = env("GEMINI_MODEL", "gemini-3.5-flash")
LLM_API_KEY = env("LLM_API_KEY")
LLM_MODEL = env("LLM_MODEL", "openai/gpt-oss-120b")
GOOGLE_FALLBACK = env_bool("GOOGLE_FALLBACK", True)
DEMO_MODE = env_bool("DEMO_MODE", False)
REVIEW_MAX_CHARS = int(env("REVIEW_MAX_CHARS", "25000"))
MAX_UPLOAD_MB = int(env("MAX_UPLOAD_MB", "100"))

DATA_DIR = Path(env("DATA_DIR", "data"))
PDF_DIR, AUDIO_DIR = DATA_DIR / "pdf", DATA_DIR / "audio"
for d in (DATA_DIR, PDF_DIR, AUDIO_DIR):
    d.mkdir(parents=True, exist_ok=True)


class AppError(Exception):
    """Foydalanuvchiga tushunarli xabar bilan qaytariladigan xato."""

    def __init__(self, code: str, detail: str, status: int = 400):
        self.code, self.detail, self.status = code, detail, status


# =====================================================================  MA'LUMOTLAR BAZASI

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


class Book(Base):
    __tablename__ = "books"
    id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str] = mapped_column(String(300))
    file_name: Mapped[str] = mapped_column(String(300))
    file_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    pages: Mapped[int] = mapped_column(Integer)
    seg_count: Mapped[int] = mapped_column(Integer)
    src_lang: Mapped[str] = mapped_column(String(10), default="")
    src_name: Mapped[str] = mapped_column(String(60), default="")
    pos_seg: Mapped[int] = mapped_column(Integer, default=0)
    pos_sent: Mapped[int] = mapped_column(Integer, default=0)
    finished: Mapped[bool] = mapped_column(Boolean, default=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    segments: Mapped[list["Segment"]] = relationship(cascade="all, delete-orphan", passive_deletes=True)
    translations: Mapped[list["Translation"]] = relationship(cascade="all, delete-orphan", passive_deletes=True)
    reviews: Mapped[list["Review"]] = relationship(cascade="all, delete-orphan", passive_deletes=True)


class Segment(Base):
    """Kitob matnining ~800 belgilik bo'lagi."""
    __tablename__ = "segments"
    __table_args__ = (UniqueConstraint("book_id", "idx"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    book_id: Mapped[int] = mapped_column(ForeignKey("books.id", ondelete="CASCADE"), index=True)
    idx: Mapped[int] = mapped_column(Integer)
    page: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)


class Translation(Base):
    __tablename__ = "translations"
    __table_args__ = (UniqueConstraint("book_id", "idx", "lang"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    book_id: Mapped[int] = mapped_column(ForeignKey("books.id", ondelete="CASCADE"), index=True)
    idx: Mapped[int] = mapped_column(Integer)
    lang: Mapped[str] = mapped_column(String(10))
    sentences: Mapped[list] = mapped_column(JSON)


class Review(Base):
    __tablename__ = "reviews"
    __table_args__ = (UniqueConstraint("book_id", "lang"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    book_id: Mapped[int] = mapped_column(ForeignKey("books.id", ondelete="CASCADE"), index=True)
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


def get_book(book_id: int, db: Session = Depends(get_db)) -> Book:
    book = db.get(Book, book_id)
    if book is None:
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
    Base.metadata.create_all(engine)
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
    return {"ok": True, "demo_mode": DEMO_MODE, "llm": tr.llm, "google_fallback": GOOGLE_FALLBACK, "tts": "edge"}


@app.get("/api/books")
def list_books(db: Session = Depends(get_db)):
    return [book_json(b) for b in db.scalars(select(Book).order_by(Book.updated_at.desc()))]


@app.post("/api/books", status_code=201)
async def upload_book(file: UploadFile, db: Session = Depends(get_db)):
    data = await file.read()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise AppError("too_big", f"Fayl juda katta (ko'pi bilan {MAX_UPLOAD_MB} MB).", 413)
    if not data.startswith(b"%PDF"):
        raise AppError("not_pdf", "Bu fayl PDF emas.")
    h = hashlib.sha256(data).hexdigest()
    if (old := db.scalar(select(Book).where(Book.file_hash == h))) is not None:
        return book_json(old)
    path = PDF_DIR / f"{h}.pdf"
    path.write_bytes(data)
    name = file.filename or "kitob.pdf"
    fallback = re.sub(r"\.pdf$", "", name, flags=re.I).replace("_", " ").strip() or "Nomsiz kitob"
    try:
        title, pages, segs = await run_in_threadpool(extract_pdf, path, fallback)
    except AppError:
        path.unlink(missing_ok=True)
        raise
    book = Book(title=title, file_name=name[:300], file_hash=h, pages=pages, seg_count=len(segs))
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
    (PDF_DIR / f"{book.file_hash}.pdf").unlink(missing_ok=True)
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
button,select{font:inherit;color:inherit}button{cursor:pointer;border:0;border-radius:12px;min-height:44px;padding:0 16px;background:var(--bind2);font-weight:700}
button:focus-visible,select:focus-visible{outline:3px solid var(--acc);outline-offset:2px}.pri{background:var(--acc);color:#fff}
.band{padding:clamp(24px,4vw,56px) max(5vw,16px)}.wrap{max-width:1040px;margin:0 auto}.meta{color:var(--mute);font-size:13px}.hide{display:none!important}
header.top{background:var(--bind);color:#fff}.brand{display:flex;align-items:center;gap:10px;font-weight:800;font-size:18px;margin-bottom:22px}.brand b{width:28px;height:28px;border-radius:8px;background:var(--acc)}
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
@media(max-width:600px){.opts{grid-template-columns:repeat(2,minmax(0,1fr))}.text{font-size:18px}}
</style></head><body>

<section id="lib">
 <header class="top band"><div class="wrap">
  <div class="brand"><b></b>Kitobxon</div>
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
const P=Object.assign({lang:'uz',gender:'f',rate:1},(()=>{try{return JSON.parse(localStorage.getItem('kx'))||{}}catch(e){return{}}})());
const saveP=()=>{try{localStorage.setItem('kx',JSON.stringify(P))}catch(e){}};

/* ---------- API ---------- */
async function api(path,opt={}){let r;try{r=await fetch(path,Object.assign({cache:'no-store'},opt))}catch(e){throw new Error("Serverga ulanib bo'lmadi.")}
 if(!r.ok){let d={};try{d=await r.json()}catch(e){}const e=new Error(d.detail||('Server xatosi ('+r.status+')'));e.status=r.status;throw e}
 return r.status===204?null:r.json()}
const jput=(p,b,k)=>api(p,{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify(b),keepalive:!!k});
async function audioBlob(url){let r;try{r=await fetch(url)}catch(e){throw new Error("Serverga ulanib bo'lmadi.")}
 if(!r.ok){let d={};try{d=await r.json()}catch(e){}throw new Error(d.detail||'Ovoz xatosi')}return URL.createObjectURL(await r.blob())}

/* ---------- UI ---------- */
function modal(t,x,btns,bar){$('#mT').textContent=t;$('#mX').textContent=x||'';$('#mB').classList.toggle('hide',bar==null);if(bar!=null)$('#mF').style.width=Math.round(bar*100)+'%';
 $('#mR').innerHTML='';(btns||[]).forEach(([l,f,c])=>{const b=document.createElement('button');b.textContent=l;if(c)b.className=c;b.onclick=()=>{hideModal();f&&f()};$('#mR').appendChild(b)});$('#modal').classList.remove('hide')}
const hideModal=()=>$('#modal').classList.add('hide');
const show=v=>{for(const id of['lib','reader','review'])$('#'+id).classList.toggle('hide',id!==v);scrollTo(0,0)};
const status=t=>$('#status').textContent=t||'';
const hue=s=>{let h=0;for(const c of s)h=(h*31+c.charCodeAt(0))%360;return h};

/* ---------- kutubxona ---------- */
let books=[];
async function loadLib(){show('lib');try{books=await api('/api/books')}catch(e){$('#note').innerHTML='<div class="warn">'+esc(e.message)+'</div>';return}renderShelf()}
function renderShelf(){const el=$('#shelf');if(!books.length){el.innerHTML='<div class="empty">Hali kitob yo\'q. Yuqoridagi tugma orqali PDF yuklang.</div>';return}
 el.innerHTML=books.map(b=>{const p=b.seg_count?Math.min(100,Math.round((b.finished?b.seg_count:b.pos_seg)/b.seg_count*100)):0;
  return `<div class="book"><div class="cover" style="background:hsl(${hue(b.title)} 45% 34%)">${esc(b.title.slice(0,40))}</div><div><h3>${esc(b.title)}</h3>
  <div class="meta">${esc(b.src_name||'Til aniqlanmagan')} · ${b.pages} bet</div><div class="bar"><i style="width:${p}%"></i></div>
  <div class="meta">${b.finished?"O'qib bo'lindi ✓":p+"% o'qildi"}</div><div class="row"><button class="pri" data-open="${b.id}">${b.pos_seg||b.pos_sent?'Davom etish':'Boshlash'}</button><button data-del="${b.id}">O'chirish</button></div></div></div>`}).join('')}
$('#shelf').onclick=e=>{const o=e.target.closest('[data-open]'),d=e.target.closest('[data-del]');
 if(o)openBook(books.find(b=>b.id==o.dataset.open));
 if(d){const b=books.find(x=>x.id==d.dataset.del);modal("Kitobni o'chirasizmi?",'"'+b.title+'" va saqlangan joyi o\'chadi.',[['Bekor qilish'],["O'chirish",async()=>{try{await api('/api/books/'+b.id,{method:'DELETE'});books=books.filter(x=>x!==b);renderShelf()}catch(e){modal('Xatolik',e.message,[['Yaxshi']])}},'pri']])}};
$('#file').onchange=e=>{const f=e.target.files[0];e.target.value='';if(!f)return;
 const fd=new FormData();fd.append('file',f);const x=new XMLHttpRequest();x.open('POST','/api/books');modal('Kitob tayyorlanmoqda','Fayl yuborilmoqda…',[],0);
 x.upload.onprogress=ev=>{if(ev.lengthComputable){const p=ev.loaded/ev.total;modal('Kitob tayyorlanmoqda',p<1?'Yuborilmoqda: '+Math.round(p*100)+'%':'Matn ajratilmoqda…',[],p)}};
 x.onload=()=>{let d={};try{d=JSON.parse(x.responseText)}catch(e){}if(x.status<300){hideModal();openBook(d)}else modal("Yuklab bo'lmadi",d.detail||('Xato '+x.status),[['Yaxshi']])};
 x.onerror=()=>modal('Xatolik',"Serverga ulanib bo'lmadi.",[['Yaxshi']]);x.send(fd)};

/* ---------- o'quvchi ---------- */
const A=new Audio();
const R={book:null,seg:null,pos:{seg:0,sent:0},st:'idle',tk:0,ended:null,waiter:null,segC:new Map(),audC:new Map(),saveT:null};
const setSt=s=>{R.st=s;const a=s==='playing'||s==='loading';$('#pico').innerHTML=a?'<path d="M7 5h4v14H7zm6 0h4v14h-4z"/>':'<path d="M8 5v14l11-7z"/>';$('#play').setAttribute('aria-label',a?"To'xtatish":'Boshlash')};
const saveNow=k=>{clearTimeout(R.saveT);return R.book?jput('/api/books/'+R.book.id+'/position',R.pos,k).catch(()=>{}):Promise.resolve()};
function setPos(p){R.pos=p;clearTimeout(R.saveT);R.saveT=setTimeout(()=>saveNow(),1500);paint()}
function loadSeg(i){const k=P.lang+'|'+i;if(!R.segC.has(k)){const p=api(`/api/books/${R.book.id}/segments/${i}?lang=${P.lang}`);p.catch(()=>R.segC.delete(k));R.segC.set(k,p)}return R.segC.get(k)}
const aurl=(i,k)=>`/api/books/${R.book.id}/segments/${i}/audio/${k}?lang=${P.lang}&gender=${P.gender}&v=${R.book.v||''}`;
function loadAud(i,k){const u=aurl(i,k);if(!R.audC.has(u)){const p=audioBlob(u);p.catch(()=>R.audC.delete(u));R.audC.set(u,p)}return R.audC.get(u)}
function dropAud(u){const p=R.audC.get(u);R.audC.delete(u);p&&p.then(x=>URL.revokeObjectURL(x)).catch(()=>{})}
const clearAud=()=>[...R.audC.keys()].forEach(dropAud);
function paint(){const b=R.book,i=R.pos.seg,n=b.seg_count;$('#pfill').style.width=Math.min(100,i/n*100)+'%';
 if(i>=n){$('#where').textContent='Kitob tugadi';$('#text').textContent='Kitob oxiriga yetdingiz. «Fikr va savollar» tugmasini bosing.';return}
 const s=R.seg&&R.seg.idx===i?R.seg:null;
 $('#where').textContent=s?`${s.page}-bet · ${i+1}/${n}-bo'lak`:'';$('#srcl').textContent=s&&s.src_name?'Kitob tili: '+s.src_name:'';
 if(!s){$('#text').innerHTML='<span class="meta">Tarjima qilinmoqda…</span>';return}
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
$('#lang').onchange=e=>{P.lang=e.target.value;saveP();R.seg=null;restart()};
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
 jput('/api/books/'+R.book.id+'/review/answers',{answers:REV.answers}).catch(()=>{})});

/* ---------- boshlash ---------- */
api('/api/health').then(h=>{if(h.demo_mode)$('#note').innerHTML='<div class="warn">Demo rejim: tarjima soxta, ovoz o\'rniga signal.</div>';
 else if(!h.llm)$('#note').innerHTML='<div class="warn">Tarjima bepul Google Translate orqali. Sifatli tarjima va «Fikr va savollar» uchun GEMINI_API_KEY qo\'shing.</div>'}).catch(()=>{});
loadLib();
}
</script></body></html>"""
