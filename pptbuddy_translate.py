#!/usr/bin/env python3
"""
PPTBuddy - offline English -> Bangla PDF translator that keeps the original layout.

Pipeline
  1. Extract text blocks with position / size / colour   (PyMuPDF)
     (scanned pages -> offline OCR with RapidOCR)
  2. Split into paragraphs, bullets and sentences
  3. Protect glossary terms, URLs, e-mails, code words    (placeholders)
  4. Translate offline                                    (NLLB-200 via CTranslate2)
  5. Restore protected terms, clean up Bangla punctuation
  6. Erase the English text (flat fill or OpenCV inpaint), keep all images
  7. Write the Bangla text into the SAME box with correct shaping
     (PyMuPDF insert_htmlbox + Hind Siliguri font), auto-shrinking to fit

First run downloads the model, tokenizer and fonts into ./models and ./fonts.
After that everything works without internet.

Usage
  python pptbuddy_translate.py lecture1.pdf lecture2.pdf -o translated
  python pptbuddy_translate.py slides.pdf --time-limit 30      # minutes
  python pptbuddy_translate.py slides.pdf --engine mock        # layout test, no model
"""
from __future__ import annotations

import argparse
import csv
import html
import logging
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pymupdf as fitz  # PyMuPDF >= 1.24.3 (insert_htmlbox)

log = logging.getLogger("pptbuddy")

APP_DIR = Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "models"
FONTS_DIR = APP_DIR / "fonts"
CACHE_DB = APP_DIR / "cache" / "translations.sqlite"
DEFAULT_GLOSSARY = APP_DIR / "glossary.csv"
OUT_PREFIX = "PPTBUDDY"

# --------------------------------------------------------------------------- #
# 0. Model + font management (downloads on first run)
# --------------------------------------------------------------------------- #
MODELS = {
    "600M": {
        "original": "facebook/nllb-200-distilled-600M",
        # pre-converted CTranslate2 int8 copies (tried in order)
        "ct2": [
            "JustFrederik/nllb-200-distilled-600M-ct2-int8",
            "entai2965/nllb-200-distilled-600M-ctranslate2",
        ],
    },
    "1.3B": {
        "original": "facebook/nllb-200-distilled-1.3B",
        "ct2": ["JustFrederik/nllb-200-distilled-1.3B-ct2-int8"],
    },
}

FONT_URLS = {
    "HindSiliguri-Regular.ttf": "https://github.com/google/fonts/raw/main/ofl/hindsiliguri/HindSiliguri-Regular.ttf",
    "HindSiliguri-Bold.ttf": "https://github.com/google/fonts/raw/main/ofl/hindsiliguri/HindSiliguri-Bold.ttf",
}


def ensure_fonts() -> None:
    FONTS_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in FONT_URLS.items():
        dst = FONTS_DIR / name
        if dst.exists() and dst.stat().st_size > 50_000:
            continue
        log.info("Downloading font %s ...", name)
        try:
            urllib.request.urlretrieve(url, dst)
        except Exception as e:  # fall back to a system font (Windows: Nirmala UI)
            log.warning("Font download failed (%s).", e)
            win = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
            fallback = {"HindSiliguri-Regular.ttf": "Nirmala.ttf", "HindSiliguri-Bold.ttf": "NirmalaB.ttf"}[name]
            if (win / fallback).exists():
                shutil.copy(win / fallback, dst)
            else:
                raise RuntimeError(
                    f"No Bangla font available. Put {name} (any Bangla TTF) into {FONTS_DIR}"
                ) from e


def ensure_model(size: str = "600M") -> tuple[Path, Path]:
    """Return (ct2_model_dir, tokenizer_dir); download/convert on first run."""
    from huggingface_hub import snapshot_download

    spec = MODELS[size]
    ct2_dir = MODELS_DIR / f"nllb-{size}-ct2"
    tok_dir = MODELS_DIR / f"nllb-{size}-tokenizer"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if not (ct2_dir / "model.bin").exists():
        done = False
        for repo in spec["ct2"]:
            try:
                log.info("Downloading translation model %s (first run only) ...", repo)
                snapshot_download(repo, local_dir=str(ct2_dir))
                done = (ct2_dir / "model.bin").exists()
                if done:
                    break
            except Exception as e:
                log.warning("  could not use %s: %s", repo, e)
        if not done:
            log.info("Pre-converted model unavailable -> converting %s locally (needs torch + transformers)",
                     spec["original"])
            try:
                from ctranslate2.converters import TransformersConverter

                TransformersConverter(spec["original"]).convert(str(ct2_dir), quantization="int8", force=True)
            except ImportError as e:
                raise RuntimeError(
                    "Model download failed and local conversion needs: pip install torch transformers"
                ) from e

    if not (tok_dir / "sentencepiece.bpe.model").exists():
        log.info("Downloading tokenizer files ...")
        snapshot_download(
            spec["original"],
            local_dir=str(tok_dir),
            allow_patterns=["sentencepiece.bpe.model", "tokenizer*", "special_tokens_map.json", "config.json"],
        )
    return ct2_dir, tok_dir


# --------------------------------------------------------------------------- #
# 1. Glossary
# --------------------------------------------------------------------------- #
class Glossary:
    """CSV with two columns: english,bangla.  Empty bangla = keep the English term."""

    def __init__(self) -> None:
        self.terms: dict[str, str] = {}
        self._rx: Optional[re.Pattern] = None

    def load(self, path: Path) -> "Glossary":
        if not path.exists():
            log.warning("Glossary %s not found - continuing without it", path)
            return self
        with open(path, encoding="utf-8-sig", newline="") as f:
            for row in csv.reader(f):
                if not row or not row[0].strip() or row[0].lstrip().startswith("#"):
                    continue
                en = row[0].strip()
                bn = row[1].strip() if len(row) > 1 else ""
                self.terms[en.lower()] = bn or en  # keep-English when bangla empty
        self._rx = None
        log.info("Glossary: %d terms", len(self.terms))
        return self

    def exact(self, text: str) -> Optional[str]:
        return self.terms.get(re.sub(r"[\s:.]+$", "", text.strip()).lower())

    def _regex(self) -> Optional[re.Pattern]:
        if self._rx is None and self.terms:
            keys = sorted(self.terms, key=len, reverse=True)
            self._rx = re.compile(
                r"(?<![\w])(" + "|".join(re.escape(k) for k in keys) + r")(?:s|es)?(?![\w])", re.I
            )
        return self._rx


_URL = re.compile(r"(https?://\S+|www\.\S+|[\w.+-]+@[\w-]+\.[\w.-]+)")
_CODE = re.compile(r"\b(?:[A-Za-z_]+\(\)|[a-z]+(?:[A-Z][a-z0-9]+)+|[A-Za-z]+_[A-Za-z0-9_]+)\b")
_PH = re.compile(r"\[\s*T\s*(\d+)\s*\]")


def protect(text: str, gl: Glossary) -> tuple[str, dict[int, str]]:
    """Replace glossary terms / URLs / code-words with [T1] placeholders."""
    mapping: dict[int, str] = {}

    def sub_with(value_fn):
        def _f(m: re.Match) -> str:
            n = len(mapping) + 1
            mapping[n] = value_fn(m)
            return f"[T{n}]"
        return _f

    text = _URL.sub(sub_with(lambda m: m.group(0)), text)
    text = _CODE.sub(sub_with(lambda m: m.group(0)), text)
    rx = gl._regex()
    if rx:
        text = rx.sub(sub_with(lambda m: gl.terms[m.group(1).lower()]), text)
    return text, mapping


def restore(text: str, mapping: dict[int, str]) -> Optional[str]:
    """Put protected values back. Returns None if the model lost a placeholder."""
    found = [int(n) for n in _PH.findall(text)]
    if sorted(found) != sorted(mapping):
        return None
    return _PH.sub(lambda m: mapping[int(m.group(1))], text)


# --------------------------------------------------------------------------- #
# 2. Translation engines + cache
# --------------------------------------------------------------------------- #
class Cache:
    def __init__(self, path: Path = CACHE_DB) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS t (engine TEXT, src TEXT, bn TEXT, PRIMARY KEY(engine, src))")

    def get(self, engine: str, src: str) -> Optional[str]:
        r = self.db.execute("SELECT bn FROM t WHERE engine=? AND src=?", (engine, src)).fetchone()
        return r[0] if r else None

    def put(self, engine: str, src: str, bn: str) -> None:
        self.db.execute("INSERT OR REPLACE INTO t VALUES (?,?,?)", (engine, src, bn))

    def commit(self) -> None:
        self.db.commit()


class NLLBTranslator:
    name = "nllb"

    def __init__(self, size: str = "600M", device: str = "auto", threads: int = 0) -> None:
        import ctranslate2
        import transformers

        ct2_dir, tok_dir = ensure_model(size)
        self.name = f"nllb-{size}"
        self.tok = transformers.AutoTokenizer.from_pretrained(str(tok_dir), src_lang="eng_Latn")
        self.tr = ctranslate2.Translator(
            str(ct2_dir), device=device, compute_type="auto",
            intra_threads=threads or max(1, (os.cpu_count() or 4) // 2),
        )

    def translate(self, sentences: list[str], beam: int = 4, batch: int = 16) -> list[str]:
        toks = [self.tok.convert_ids_to_tokens(self.tok.encode(s, truncation=True, max_length=300)) for s in sentences]
        order = sorted(range(len(toks)), key=lambda i: len(toks[i]))  # similar lengths together = faster
        out = [""] * len(toks)
        for k in range(0, len(order), batch):
            idx = order[k:k + batch]
            src = [toks[i] for i in idx]
            maxlen = min(512, max(64, int(max(len(s) for s in src) * 2.2) + 10))
            res = self.tr.translate_batch(
                src, target_prefix=[["ben_Beng"]] * len(src), beam_size=beam,
                max_decoding_length=maxlen, repetition_penalty=1.1, max_batch_size=batch,
            )
            for i, r in zip(idx, res):
                ids = self.tok.convert_tokens_to_ids(r.hypotheses[0][1:])  # drop language tag
                out[i] = self.tok.decode(ids, skip_special_tokens=True).strip()
        return out


class MockTranslator:
    """Layout testing without any model: returns Bangla text of similar length."""
    name = "mock"
    _w = ["এটি", "একটি", "পরীক্ষামূলক", "অনুবাদ", "যেখানে", "বাংলা", "লেখা", "স্লাইডের", "নকশা", "ঠিক", "থাকে"]

    def translate(self, sentences: list[str], **_) -> list[str]:
        res = []
        for s in sentences:
            n = max(1, round(len(s.split()) * 1.1))
            res.append(" ".join(self._w[i % len(self._w)] for i in range(n)) + "।")
        return res


_SENT = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"“(\[])')
_BN_DIGITS = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")


class Engine:
    def __init__(self, translator, glossary: Glossary, cache: Optional[Cache], bn_digits: bool = False):
        self.t, self.gl, self.cache, self.bn_digits = translator, glossary, cache, bn_digits

    def _post(self, s: str) -> str:
        s = re.sub(r"\s+", " ", s).strip()
        s = re.sub(r"\s+([,;:!?।])", r"\1", s)
        s = re.sub(r"(?<=[\u0980-\u09FF])\.(?=\s|$)", "।", s)  # Bangla full stop
        return s.translate(_BN_DIGITS) if self.bn_digits else s

    def _raw(self, srcs: list[str]) -> list[str]:
        """Translate (cache-aware) a list of already-protected sentences."""
        res: dict[str, str] = {}
        todo: list[str] = []
        for s in dict.fromkeys(srcs):
            hit = self.cache.get(self.t.name, s) if self.cache else None
            if hit is not None:
                res[s] = hit
            else:
                todo.append(s)
        if todo:
            for s, bn in zip(todo, self.t.translate(todo)):
                res[s] = bn
                if self.cache:
                    self.cache.put(self.t.name, s, bn)
            if self.cache:
                self.cache.commit()
        return [res[s] for s in srcs]

    @staticmethod
    def _prep(text: str) -> str:
        words = text.split()
        if len(words) > 1 and text.isupper():  # ALL CAPS headings confuse the model
            return text.capitalize()
        return text

    def translate_texts(self, texts: list[str]) -> list[str]:
        results: list[Optional[str]] = [None] * len(texts)
        jobs: list[tuple[int, int, str, dict]] = []  # (text idx, sentence idx, protected, mapping)
        n_sent = [0] * len(texts)
        for i, t in enumerate(texts):
            ex = self.gl.exact(t)
            if ex:
                results[i] = ex
                continue
            sents = [s for s in _SENT.split(self._prep(t)) if s.strip()]
            n_sent[i] = len(sents)
            for j, s in enumerate(sents):
                p, m = protect(s, self.gl)
                jobs.append((i, j, p, m))

        raw = self._raw([j[2] for j in jobs])
        out: dict[tuple[int, int], str] = {}
        retry: list[tuple[int, int, str]] = []
        for (i, j, p, m), r in zip(jobs, raw):
            fixed = restore(r, m)
            if fixed is None:  # model damaged a placeholder -> retry without protection
                retry.append((i, j, _PH.sub(lambda mm: m[int(mm.group(1))], p)))
            else:
                out[(i, j)] = fixed
        if retry:
            for (i, j, _), r in zip(retry, self._raw([x[2] for x in retry])):
                out[(i, j)] = r
        for i in range(len(texts)):
            if results[i] is None:
                results[i] = self._post(" ".join(out.get((i, j), "") for j in range(n_sent[i])))
        return results  # type: ignore[return-value]


# --------------------------------------------------------------------------- #
# 3. Extraction
# --------------------------------------------------------------------------- #
_BULLET = re.compile(r"^\s*([•●▪◦○■□▶►‣·*\-–—]|\(?\d{1,2}[.)]|\(?[a-zA-Z][.)])\s+")
_BULLET_CHARS = set("•●▪◦○■□▶►‣·*-–—")
_BN = re.compile(r"[\u0980-\u09FF]")

# Mathematical expressions are content, not prose. Keep them exactly as authored.
_MATH_CHARS = set("=+*/^_≤≥≠≈∑∫∏√∞→↔⊕⊗¬′'")
def _is_math_or_formula(text: str) -> bool:
    """Return True only for compact symbolic expressions, not ordinary prose."""
    t = re.sub(r"\s+", "", text)
    if not t:
        return False
    # A real equation/Boolean expression has a symbolic operator. Do not treat
    # apostrophes in ordinary English (it's, gate's) as mathematical operators.
    if re.search(r"[=+*/^_≤≥≠≈∑∫∏√∞→↔⊕⊗¬]", t):
        return bool(re.search(r"[A-Za-z0-9]", t))
    # Compact Boolean complements such as A'B, A' + B, or A̅B.
    if len(t) <= 32 and re.fullmatch(r"[A-Z0-9()'.·̅]+", t):
        return bool(re.search(r"[A-Z]", t) and re.search(r"['̅·.]", t))
    return False


def _table_regions(page: fitz.Page) -> list[fitz.Rect]:
    """Return detected table bounds so cell contents/grid data are never flattened."""
    try:
        finder = page.find_tables()
        return [fitz.Rect(t.bbox) for t in finder.tables]
    except Exception:
        return []


def _remove_table_units(units: list[Unit], page: fitz.Page) -> list[Unit]:
    regions = _table_regions(page)
    if not regions:
        return units
    kept = []
    for u in units:
        area = max(u.bbox.get_area(), 1)
        covered = max((u.bbox & r).get_area() / area for r in regions)
        if covered < 0.15:
            kept.append(u)
    return kept


@dataclass
class Unit:
    bbox: fitz.Rect
    text: str
    size: float
    color: int = 0
    bold: bool = False
    italic: bool = False
    align: str = "left"
    bullet: str = ""
    ocr: bool = False


def _line_text(line: dict) -> str:
    return "".join(s["text"] for s in line["spans"]).strip()


def extract_units(page: fitz.Page) -> list[Unit]:
    d = page.get_text("dict", flags=fitz.TEXT_MEDIABOX_CLIP)
    units: list[Unit] = []
    pw = page.rect.width
    for b in d["blocks"]:
        if b["type"] != 0:
            continue
        lines = [l for l in b["lines"] if abs(l["dir"][1]) < 0.1 and l["dir"][0] > 0 and _line_text(l)]
        if not lines:
            continue
        # --- split block into paragraphs ------------------------------------
        paras: list[list[dict]] = [[lines[0]]]
        bw = b["bbox"][2] - b["bbox"][0]
        for prev, cur in zip(lines, lines[1:]):
            size = max(s["size"] for s in cur["spans"])
            gap = cur["bbox"][1] - prev["bbox"][3]
            new_bullet = bool(_BULLET.match(_line_text(cur))) or _line_text(cur)[:1] in _BULLET_CHARS
            short_end = (_line_text(prev)[-1:] in ".!?:") and (prev["bbox"][2] - prev["bbox"][0] < 0.8 * bw)
            if new_bullet or gap > 0.55 * size or short_end:
                paras.append([cur])
            else:
                paras[-1].append(cur)
        for pl in paras:
            parts = []
            for l in pl:
                t = _line_text(l)
                if parts and parts[-1].endswith("-") and t[:1].islower():
                    parts[-1] = parts[-1][:-1] + t
                else:
                    parts.append(t)
            text = " ".join(parts)
            bullet = ""
            m = _BULLET.match(text)
            if m or text[:1] in _BULLET_CHARS:
                bullet = (m.group(1) if m else text[0]).strip()
                text = text[m.end():] if m else text[1:].strip()
            letters = re.findall(r"[A-Za-z]", text)
            if len(letters) < 2 or _BN.search(text) or _is_math_or_formula(text):
                continue
            spans = [s for l in pl for s in l["spans"] if s["text"].strip() and s["text"].strip() not in _BULLET_CHARS]
            if not spans:
                continue
            dom = max(spans, key=lambda s: len(s["text"].strip()))
            rect = fitz.Rect(pl[0]["bbox"])
            for l in pl[1:]:
                rect |= fitz.Rect(l["bbox"])
            align = "left"
            centers = [(l["bbox"][0] + l["bbox"][2]) / 2 for l in pl]
            lefts = [l["bbox"][0] for l in pl]
            if len(pl) >= 2 and max(centers) - min(centers) < 0.03 * rect.width and max(lefts) - min(lefts) > 0.04 * rect.width:
                align = "center"
            elif len(pl) == 1 and abs((rect.x0 + rect.x1) / 2 - pw / 2) < 0.02 * pw and rect.width < 0.85 * pw:
                align = "center"
            units.append(Unit(rect, text, dom["size"], dom["color"], bool(dom["flags"] & 16) or "bold" in dom["font"].lower(),
                              bool(dom["flags"] & 2), align, bullet))
    return units


def ocr_units(page: fitz.Page, dpi: int = 200) -> list[Unit]:
    """Offline OCR for scanned pages (RapidOCR ships its ONNX models inside the wheel)."""
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        from rapidocr import RapidOCR  # newer package name
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, 3)
    res = RapidOCR()(img)
    items = res[0] if isinstance(res, tuple) else getattr(res, "to_json", lambda: [])()
    z = dpi / 72
    raw = []
    for box, text, score in items or []:
        xs, ys = [p[0] for p in box], [p[1] for p in box]
        r = fitz.Rect(min(xs) / z, min(ys) / z, max(xs) / z, max(ys) / z)
        if float(score) > 0.5 and re.search(r"[A-Za-z]{2}", text):
            raw.append((r, text.strip()))
    raw.sort(key=lambda a: (round(a[0].y0 / 4), a[0].x0))
    merged: list[list] = []
    for r, t in raw:  # merge consecutive lines of one paragraph
        if merged:
            pr, pt = merged[-1]
            h = r.height
            if 0 <= r.y0 - pr.y1 < 0.6 * h and abs(r.x0 - pr.x0) < 1.5 * h and 0.7 < r.height / max(pr.height / pt.count("\n").__add__(1), 1) < 1.4:
                merged[-1] = [pr | r, pt + "\n" + t]
                continue
        merged.append([r, t])
    return [Unit(r, t.replace("\n", " "), max(6.0, r.height / (t.count("\n") + 1) * 0.8), ocr=True) for r, t in merged]


# --------------------------------------------------------------------------- #
# 4. Rendering
# --------------------------------------------------------------------------- #
FONT_CSS = (
    "@font-face{font-family:bn;src:url('HindSiliguri-Regular.ttf');}"
    "@font-face{font-family:bn;font-weight:bold;src:url('HindSiliguri-Bold.ttf');}"
    "p{font-family:bn;margin:0;padding:0;}"
)


def _sample_bg(img: np.ndarray, r: fitz.Rect, z: float) -> tuple[tuple[float, float, float], float]:
    H, W, _ = img.shape
    x0, y0, x1, y1 = (int(v * z) for v in (r.x0, r.y0, r.x1, r.y1))
    pad = max(2, int(3 * z))
    X0, Y0, X1, Y1 = max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad, W), min(y1 + pad, H)
    reg = img[Y0:Y1, X0:X1]
    if reg.size == 0:
        return (1, 1, 1), 0.0
    mask = np.ones(reg.shape[:2], bool)
    mask[max(y0 - Y0, 0):max(y1 - Y0, 0), max(x0 - X0, 0):max(x1 - X0, 0)] = False
    ring = reg[mask]
    if len(ring) == 0:
        return (1, 1, 1), 0.0
    med = np.median(ring, axis=0) / 255.0
    return (float(med[0]), float(med[1]), float(med[2])), float(ring.std(axis=0).mean())


def _inpaint_patch(img: np.ndarray, r: fitz.Rect, z: float) -> tuple[fitz.Rect, bytes]:
    import cv2

    H, W, _ = img.shape
    pad = int(4 * z)
    x0, y0 = max(int(r.x0 * z) - pad, 0), max(int(r.y0 * z) - pad, 0)
    x1, y1 = min(int(r.x1 * z) + pad, W), min(int(r.y1 * z) + pad, H)
    reg = np.ascontiguousarray(img[y0:y1, x0:x1])
    mask = np.zeros(reg.shape[:2], np.uint8)
    inner = fitz.Rect(r.x0 * z - x0 - 2, r.y0 * z - y0 - 2, r.x1 * z - x0 + 2, r.y1 * z - y0 + 2)
    mask[max(int(inner.y0), 0):int(inner.y1), max(int(inner.x0), 0):int(inner.x1)] = 255
    out = cv2.inpaint(reg, mask, 5, cv2.INPAINT_TELEA)
    ok, png = cv2.imencode(".png", cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    return fitz.Rect(x0 / z, y0 / z, x1 / z, y1 / z), png.tobytes()


def _free_rect(u: Unit, others: list[fitz.Rect], page: fitz.Rect, grow_w: float, grow_h: float) -> fitz.Rect:
    r = fitz.Rect(u.bbox)
    right_lim, left_lim = page.x1 - 14, page.x0 + 14
    for o in others:
        vo = min(r.y1, o.y1) - max(r.y0, o.y0)
        if vo > 0.3 * min(r.height, o.height):
            if o.x0 >= r.x1 - 1:
                right_lim = min(right_lim, o.x0 - 4)
            elif o.x1 <= r.x0 + 1:
                left_lim = max(left_lim, o.x1 + 4)
    extra = grow_w * r.width
    if u.align == "center":
        half = min(extra / 2, r.x0 - left_lim, right_lim - r.x1)
        r.x0, r.x1 = r.x0 - max(half, 0), r.x1 + max(half, 0)
    else:
        r.x1 = max(r.x1, min(r.x1 + extra, right_lim))
    bottom_lim = page.y1 - 10
    for o in others:
        if o.y0 >= r.y1 - 1 and min(r.x1, o.x1) - max(r.x0, o.x0) > 0.3 * min(r.width, o.width):
            bottom_lim = min(bottom_lim, o.y0 - 2)
    r.y1 = max(r.y1, min(r.y1 + grow_h * r.height + 0.6 * u.size, bottom_lim))
    return r


def _html(u: Unit, bn: str, size: float) -> str:
    col = "#%06x" % u.color
    bullet = ""
    if u.bullet:
        bullet = ("• " if u.bullet in _BULLET_CHARS else u.bullet + " ")
    return (
        f'<p style="text-align:{u.align};color:{col};font-size:{size:.2f}pt;line-height:1.3;'
        f'font-weight:{"bold" if u.bold else "normal"};font-style:{"italic" if u.italic else "normal"}">'
        f"{html.escape(bullet + bn)}</p>"
    )


# A translated text block must remain readable. If it cannot fit on its source
# page at this scale, it is moved to a normal-sized continuation page.
MIN_SOURCE_SCALE = 0.68
CONTINUATION_SCALE = 0.72
CONT_MARGIN_X = 42.0
CONT_MARGIN_TOP = 62.0
CONT_MARGIN_BOTTOM = 42.0


def render_page(page: fitz.Page, units: list[Unit], bn_texts: list[str], arch: fitz.Archive,
                inpaint: str = "auto") -> list[tuple[Unit, str]]:
    """Translate the source page in-place and return complete blocks that need continuation pages.

    The page media box is never changed. Every returned block is rendered on a
    separate standard-size page by ``render_continuations``.
    """
    z = 1.5
    pix = page.get_pixmap(matrix=fitz.Matrix(z, z), alpha=False)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, 3)
    try:
        import cv2  # noqa: F401
        have_cv = True
    except ImportError:
        have_cv = False

    patches: list[tuple[fitz.Rect, bytes]] = []
    for u in units:
        bg, std = _sample_bg(img, u.bbox, z)
        if u.ocr:
            u.color = 0xFFFFFF if (0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2]) < 0.5 else 0
        complex_bg = inpaint == "always" or (inpaint == "auto" and std > 14) or u.ocr
        if complex_bg and have_cv:
            patches.append(_inpaint_patch(img, u.bbox, z))
            if not u.ocr:
                page.add_redact_annot(u.bbox, fill=False)
        else:
            if u.ocr:
                page.draw_rect(u.bbox, color=None, fill=bg)
            else:
                page.add_redact_annot(u.bbox, fill=bg)

    try:
        page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_NONE)
    except TypeError:
        page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE)
    for r, png in patches:
        page.insert_image(r, stream=png)

    scratch = fitz.open()
    sp = scratch.new_page(width=page.rect.width, height=page.rect.height)
    boxes = [u.bbox for u in units]
    overflow: list[tuple[Unit, str]] = []
    for k, (u, bn) in enumerate(zip(units, bn_texts)):
        others = boxes[:k] + boxes[k + 1:]
        size = max(6.0, u.size * 0.92)
        cands = [
            fitz.Rect(u.bbox.x0, u.bbox.y0, min(page.rect.x1 - 8, u.bbox.x1 + 1.5), u.bbox.y1),
            _free_rect(u, others, page.rect, 0.35, 0.0),
            _free_rect(u, others, page.rect, 0.35, 0.45),
        ]
        chosen = None
        best_scale = -1.0
        best_rect = None
        for r in cands:
            r = fitz.Rect(max(page.rect.x0 + 6, r.x0), max(page.rect.y0 + 6, r.y0),
                          min(page.rect.x1 - 6, r.x1), min(page.rect.y1 - 6, r.y1))
            if r.width < 8 or r.height < 5:
                continue
            spare, scale = sp.insert_htmlbox(r, _html(u, bn, size), css=FONT_CSS,
                                             archive=arch, scale_low=MIN_SOURCE_SCALE)
            if spare >= 0 and scale >= MIN_SOURCE_SCALE:
                chosen = r
                break
            if spare >= 0 and scale > best_scale:
                best_scale, best_rect = scale, r

        if chosen is None and best_rect is not None and best_scale >= MIN_SOURCE_SCALE:
            chosen = best_rect
        if chosen is not None:
            spare, scale = page.insert_htmlbox(chosen, _html(u, bn, size), css=FONT_CSS,
                                               archive=arch, scale_low=MIN_SOURCE_SCALE)
            if spare >= 0 and scale >= MIN_SOURCE_SCALE:
                continue

        # If the complete paragraph does not fit, put the largest word-boundary
        # prefix that can fit on this page and flow only the remainder forward.
        words = bn.split()
        prefix_best, prefix_rect = 0, None
        for r in cands:
            r = fitz.Rect(max(page.rect.x0 + 6, r.x0), max(page.rect.y0 + 6, r.y0),
                          min(page.rect.x1 - 6, r.x1), min(page.rect.y1 - 6, r.y1))
            if r.width < 8 or r.height < 5:
                continue
            count = _largest_fitting_prefix(words, r.width, r.height, u, size, arch,
                                            bool(u.bullet), MIN_SOURCE_SCALE)
            if count > prefix_best:
                prefix_best, prefix_rect = count, r
        if prefix_best > 0 and prefix_rect is not None:
            first_text = " ".join(words[:prefix_best])
            spare, scale = page.insert_htmlbox(prefix_rect, _html(u, first_text, size),
                                               css=FONT_CSS, archive=arch,
                                               scale_low=MIN_SOURCE_SCALE)
            if spare >= 0 and scale >= MIN_SOURCE_SCALE:
                remainder = " ".join(words[prefix_best:])
                if remainder:
                    remainder_unit = Unit(u.bbox, u.text, u.size, u.color, u.bold,
                                          u.italic, u.align, "", u.ocr)
                    overflow.append((remainder_unit, remainder))
                continue

        # Do not shrink the text to an unreadable size or silently discard it.
        overflow.append((u, bn))

    scratch.close()
    return overflow


def _continuation_page(doc: fitz.Document, width: float, height: float,
                       source_page_number: int) -> fitz.Page:
    """Create a clean continuation sheet with the same page dimensions."""
    pg = doc.new_page(width=width, height=height)
    pg.draw_rect(pg.rect, color=None, fill=(1, 1, 1), overlay=False)
    pg.insert_text((CONT_MARGIN_X, 30), f"Continued from original page {source_page_number}",
                   fontname="helv", fontsize=10, color=(0.35, 0.35, 0.35))
    pg.draw_line((CONT_MARGIN_X, 42), (width - CONT_MARGIN_X, 42),
                 color=(0.78, 0.78, 0.78), width=0.6)
    return pg


def _measure_html_fit(width: float, height: float, unit: Unit, text: str,
                      size: float, arch: fitz.Archive, bullet: bool,
                      min_scale: float = CONTINUATION_SCALE) -> bool:
    """Measure a chunk in an isolated page so failed attempts do not leave marks."""
    tmp = fitz.open()
    tp = tmp.new_page(width=width, height=height)
    u = Unit(unit.bbox, unit.text, unit.size, unit.color, unit.bold, unit.italic,
             unit.align, unit.bullet if bullet else "", unit.ocr)
    spare, scale = tp.insert_htmlbox(fitz.Rect(0, 0, width, height), _html(u, text, size),
                                     css=FONT_CSS, archive=arch,
                                     scale_low=min_scale)
    tmp.close()
    return spare >= 0 and scale >= min_scale


def _largest_fitting_prefix(words: list[str], width: float, height: float,
                             unit: Unit, size: float, arch: fitz.Archive,
                             bullet: bool, min_scale: float = CONTINUATION_SCALE) -> int:
    """Find the largest word-boundary chunk that fits into one continuation box."""
    lo, hi, best = 1, len(words), 0
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = " ".join(words[:mid])
        if _measure_html_fit(width, height, unit, candidate, size, arch, bullet, min_scale):
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def render_continuations(doc: fitz.Document, source_width: float, source_height: float,
                         overflow: list[tuple[Unit, str]], arch: fitz.Archive,
                         source_page_number: int) -> list[fitz.Page]:
    """Place overflow text on one or more new pages of the source page's exact size."""
    made: list[fitz.Page] = []
    current: fitz.Page | None = None
    y = CONT_MARGIN_TOP
    x0, x1 = CONT_MARGIN_X, source_width - CONT_MARGIN_X
    usable_w = x1 - x0
    bottom = source_height - CONT_MARGIN_BOTTOM
    gap = 10.0

    def new_page() -> fitz.Page:
        nonlocal y
        pg = _continuation_page(doc, source_width, source_height, source_page_number)
        made.append(pg)
        y = CONT_MARGIN_TOP
        return pg

    for unit, translated in overflow:
        words = translated.split()
        if not words:
            continue
        size = max(9.0, min(18.0, unit.size * 0.92))
        first_chunk = True
        while words:
            if current is None:
                current = new_page()
            remaining_h = bottom - y
            if remaining_h < max(24.0, size * 1.8):
                current = new_page()
                remaining_h = bottom - y

            chunk_count = _largest_fitting_prefix(
                words, usable_w, remaining_h, unit, size, arch, first_chunk
            )
            if chunk_count == 0:
                # The current sheet may have only a small tail left; retry on a fresh sheet.
                if y > CONT_MARGIN_TOP + 1:
                    current = new_page()
                    continue
                # Extremely long unbroken tokens: split by characters rather than lose content.
                token = words[0]
                lo, hi, best_chars = 1, len(token), 0
                while lo <= hi:
                    mid = (lo + hi) // 2
                    piece = token[:mid]
                    if _measure_html_fit(usable_w, bottom - y, unit, piece, size, arch, first_chunk):
                        best_chars = mid
                        lo = mid + 1
                    else:
                        hi = mid - 1
                if best_chars == 0:
                    raise RuntimeError("A translated word could not fit on a standard-size continuation page")
                chunk_text = token[:best_chars]
                words[0] = token[best_chars:]
                if not words[0]:
                    words.pop(0)
            else:
                chunk_text = " ".join(words[:chunk_count])
                del words[:chunk_count]

            u = Unit(unit.bbox, unit.text, unit.size, unit.color, unit.bold, unit.italic,
                     unit.align, unit.bullet if first_chunk else "", unit.ocr)
            box = fitz.Rect(x0, y, x1, bottom)
            spare, scale = current.insert_htmlbox(box, _html(u, chunk_text, size), css=FONT_CSS,
                                                  archive=arch, scale_low=CONTINUATION_SCALE)
            if spare < 0 or scale < CONTINUATION_SCALE:
                # Retry the chunk on a fresh sheet if the insertion result differs from measurement.
                current = new_page()
                box = fitz.Rect(x0, y, x1, bottom)
                spare, scale = current.insert_htmlbox(box, _html(u, chunk_text, size), css=FONT_CSS,
                                                      archive=arch, scale_low=CONTINUATION_SCALE)
                if spare < 0 or scale < CONTINUATION_SCALE:
                    raise RuntimeError("Could not place translated content on a continuation page")
            used = max(1.0, box.height - spare)
            y += used + gap
            first_chunk = False
            if words and y >= bottom - size:
                current = new_page()

    return made


# --------------------------------------------------------------------------- #
# 5. Document-level driver
# --------------------------------------------------------------------------- #
def pptx_to_pdf(src: Path, out_dir: Path) -> Path:
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice:
        raise RuntimeError("PPTX input needs LibreOffice (soffice) installed, or export the PPTX to PDF first")
    subprocess.run([soffice, "--headless", "--convert-to", "pdf", "--outdir", str(out_dir), str(src)], check=True)
    return out_dir / (src.stem + ".pdf")


def output_name(src: Path) -> str:
    stem = src.stem
    return f"{stem}.pdf" if stem.upper().startswith(OUT_PREFIX) else f"{OUT_PREFIX}_{stem}.pdf"


def translate_pdf(src: Path, out_dir: Path, engine: Engine, ocr: str = "auto", inpaint: str = "auto",
                  time_limit_min: float = 0, progress: Optional[Callable[[int, int], None]] = None,
                  on_page: Optional[Callable[[int, list[fitz.Page]], None]] = None,
                  should_stop: Optional[Callable[[], bool]] = None) -> Optional[Path]:
    """Translate source pages, adding normal-sized continuation pages only when needed.

    Output order is grouped by source page: source page 1, its continuations, source
    page 2, its continuations, and so on. ``on_page`` receives each original page's
    translated page group and its output page indices for the side-by-side viewer.
    """
    src, out_dir = Path(src), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if src.suffix.lower() in (".ppt", ".pptx"):
        src = pptx_to_pdf(src, out_dir)
    ensure_fonts()
    arch = fitz.Archive(str(FONTS_DIR))
    source_doc = fitz.open(src)
    output_doc = fitz.open()
    deadline = time.time() + time_limit_min * 60 if time_limit_min else None
    done_pages: list[int] = []
    selected_output_indices: list[int] = []
    total = source_doc.page_count

    for pno in range(total):
        if (deadline and time.time() > deadline) or (should_stop and should_stop()):
            log.warning("Stopped - saving only the %d fully translated source pages", len(done_pages))
            break

        # Append the source page to a separate output document. This avoids changing
        # source page indices when continuation sheets are inserted into the result.
        output_doc.insert_pdf(source_doc, from_page=pno, to_page=pno)
        base_index = output_doc.page_count - 1
        page = output_doc[base_index]
        units: list[Unit] = []
        try:
            scanned = len(page.get_text().strip()) < 15 and bool(page.get_images())
            units = ocr_units(page) if (ocr == "force" or (ocr == "auto" and scanned)) else extract_units(page)
            # Keep equations and table geometry/data unchanged in this iteration.
            units = _remove_table_units(units, page)
            units = [u for u in units if not _is_math_or_formula(u.text)]

            continuation_pages: list[fitz.Page] = []
            if units:
                bn = engine.translate_texts([u.text for u in units])
                overflow = render_page(page, units, bn, arch, inpaint)
                if overflow:
                    continuation_pages = render_continuations(
                        output_doc, page.rect.width, page.rect.height,
                        overflow, arch, pno + 1,
                    )

            # The base page plus any continuation pages are one logical source-page group.
            group_indices = list(range(base_index, output_doc.page_count))
            group_pages = [output_doc[i] for i in group_indices]
            done_pages.append(pno)
            selected_output_indices.extend(group_indices)
            if on_page:
                on_page(pno, group_pages)
        except Exception:
            log.exception("Page %d failed - it will be omitted from the output", pno + 1)
        if progress:
            progress(pno + 1, total)
        log.info("page %d/%d  (%d text blocks, %d output page(s))",
                 pno + 1, total, len(units), max(0, output_doc.page_count - base_index))

    source_doc.close()
    if not done_pages:
        output_doc.close()
        return None

    if len(selected_output_indices) != output_doc.page_count:
        output_doc.select(selected_output_indices)

    out = out_dir / output_name(src)
    if out.resolve() == src.resolve():
        output_doc.close()
        raise RuntimeError("Output folder must differ from the source folder")
    try:
        output_doc.subset_fonts()
    except Exception:
        pass
    output_doc.save(out, garbage=3, deflate=True)
    output_doc.close()
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Offline English->Bangla PDF translator (keeps layout)")
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=Path("translated"))
    ap.add_argument("--glossary", type=Path, action="append", default=None, help="extra glossary CSV (repeatable)")
    ap.add_argument("--engine", choices=["nllb", "mock"], default="nllb")
    ap.add_argument("--model", choices=list(MODELS), default="600M", help="NLLB size (1.3B = better, slower)")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    ap.add_argument("--ocr", choices=["auto", "off", "force"], default="auto")
    ap.add_argument("--inpaint", choices=["auto", "always", "never"], default="auto")
    ap.add_argument("--bn-digits", action="store_true", help="convert 0-9 to ০-৯")
    ap.add_argument("--time-limit", type=float, default=0, help="minutes; saves only fully translated pages")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    gl = Glossary()
    gl.load(DEFAULT_GLOSSARY)
    for g in args.glossary or []:
        gl.load(g)
    tr = MockTranslator() if args.engine == "mock" else NLLBTranslator(args.model, args.device)
    eng = Engine(tr, gl, None if args.no_cache else Cache(), args.bn_digits)
    for f in args.files:
        out = translate_pdf(f, args.out, eng, args.ocr, args.inpaint, args.time_limit)
        log.info("-> %s", out if out else "nothing translated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
