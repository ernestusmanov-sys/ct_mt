"""
Усеинов С. Крымскотатарско-русский словарь (1994), текстовый слой, один шрифт.
Статья: «ЗАГЛАВНОЕ — перевод; пример кт — пример ру; …». Примеры — куски между «;» с « — ».
Русский текст распознан с ошибками (е→с, и→н, ь→ъ …): незнакомое pymorphy3 слово пробуем
с заменой одной-двух букв, принимаем, если вариант словарный.

  python build/parse_useinov.py <pdf> <выход.tsv>
"""
import csv
import itertools
import re
import sys
from functools import lru_cache

import pymorphy3
import pymupdf

pdf, out = sys.argv[1], sys.argv[2]
MORPH = pymorphy3.MorphAnalyzer()
sys.path.insert(0, "D:/Claude/ct_morph")
from build.ocr_fix import fix as kt_fix_word  # noqa: E402  (ct_morph: и↔н, с↔е … по анализатору)

JUNK = re.compile(r"[^А-Яа-яЁё\s\-,.!?()'ʼ’]")


def fix_kt(s):
    return re.sub(r"[А-Яа-яЁё]+", lambda m: kt_fix_word(m.group(0)), s)
CONF = {"с": "е", "н": "и", "ъ": "ь", "о": "е", "и": "н", "е": "с", "п": "н", "ы": "ь"}
DASH = re.compile(r"\s[—–-]\s")


@lru_cache(maxsize=None)
def ru_known(w):
    return MORPH.word_is_known(w)


@lru_cache(maxsize=None)
def fix_word(w):
    lw = w.lower()
    if len(lw) < 3 or ru_known(lw):
        return w
    pos = [i for i, c in enumerate(lw) if c in CONF]
    for k in (1, 2):
        for idx in itertools.combinations(pos, k):
            cand = list(lw)
            for i in idx:
                cand[i] = CONF[cand[i]]
            c = "".join(cand)
            if ru_known(c):
                return c if w.islower() else c.capitalize()
    return w


def fix_ru(s):
    return re.sub(r"[А-Яа-яЁё]+", lambda m: fix_word(m.group(0)), s)


doc = pymupdf.open(pdf)
text = []
for page in doc:
    mid = page.rect.width / 2
    lines = []
    for b in page.get_text("dict")["blocks"]:
        for ln in b.get("lines", []):
            t = "".join(s["text"] for s in ln["spans"]).strip()
            if t and not re.fullmatch(r"[\d\s\-—]+", t):
                lines.append((0 if ln["bbox"][0] < mid else 1, ln["bbox"][1], t))
    lines.sort()
    if lines and len(lines[0][2]) < 25 and lines[0][2].islower():
        lines = lines[1:]  # колонтитул: первое слово страницы строчными
    text += [t for _, _, t in lines]

blob = ""
for t in text:
    if blob.endswith("-") and t[:1].islower():
        blob = blob[:-1] + t
    else:
        blob += "\n" + t
HEAD = re.compile(r"\n([А-ЯЁЪI][А-ЯЁЪI\-]+(?:\s[А-ЯЁЪI\-]+)?(?:\s?\([^)]*\))?(?:\s(?:I{1,3}|IV))?)\s[—–]\s")
parts = HEAD.split(blob)
rows = []
for head, body in zip(parts[1::2], parts[2::2]):
    hw = re.sub(r"\s*\(.*?\)|\s+I{1,3}$", "", head).strip().lower()
    body = re.sub(r"\s+", " ", body).strip()
    segs = [s.strip(" .") for s in re.split(r";|\s\d+\.\s?", body) if s.strip(" .")]
    if not segs:
        continue
    first = re.sub(r"^\d+\.\s*", "", segs[0])
    first = re.sub(r"\([^)]*\)|\bср\..*$", "", first).strip(" ,")
    if first and not DASH.search(first) and not re.match(r"(диал\.\s*)?см\.", first):
        tr = first.split(",")[0].strip()
        if not JUNK.search(hw + tr):
            rows.append((fix_kt(hw), fix_ru(tr), "head"))
    for s in segs[1:]:
        if s.startswith("ср.") or not DASH.search(s):
            continue
        kt, ru = DASH.split(s, 1)
        kt, ru = kt.strip(" ,:"), re.sub(r"\([^)]*\)", "", ru).strip(" ,")
        if kt and ru and not JUNK.search(kt + ru) and not re.search(r"[а-яё]{3,}", kt) is None:
            rows.append((fix_kt(kt), fix_ru(ru), "example"))

with open(out, "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(["kt", "ru", "kind"])
    w.writerows(rows)
print(len(rows), "пар;", sum(r[2] == "example" for r in rows), "примеров →", out)
