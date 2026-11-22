"""
Пары из художественных переводов (sources/lit/pairs/*.tsv, build/align_lit.py) → data/pairs_lit.tsv для обучения.

КТ-сторона — из распознанных книг: слова, которые анализатор не узнаёт, но одной правкой становятся частым словом
корпуса, исправляются (бнр → бир, снз → сиз; ocr_suggest). Отбор:
  - оценка выравнивания ≥ MIN_SCORE (по просмотру выборок 22.11: ниже — заметная доля сдвигов на предложение,
    особенно в Андерсене 1941 — плохой скан и вольный перевод);
  - анализатор узнаёт ≥ 75% слов КТ, pymorphy — ≥ 85% слов РУ; отношение длины 0.5–2.2; не длиннее 70 слов;
  - не совпадает с КТ- или РУ-стороной dev/test (проверка остаётся честной).
Все пары — split=train, source=lit_<книга>, group=lit:<книга>:<номер предложения>.

  python build/lit_pairs.py [MIN_SCORE=0.5]
"""
import csv
import collections
import glob
import os
import re
import sys
from pathlib import Path

import pymorphy3

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, "D:/Claude/ct_morph")
from ct_morph.analyzer import default, is_known  # noqa: E402

MIN_SCORE = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
AN, MORPH = default(), pymorphy3.MorphAnalyzer()
WORD = re.compile(r"[а-яёъьА-ЯЁ]+")
csv.field_size_limit(10 ** 9)
_kt, _ru, _fix = {}, {}, {}


def known_kt(w):
    if w not in _kt:
        a = AN.analyze(w, 1)
        _kt[w] = bool(a) and is_known(a[0])
    return _kt[w]


HOMO = str.maketrans("ABCEHKMOPTXaceopxyb", "АВСЕНКМОРТХасеорхуь")
BOOK_MIN = {"andersen_masallar_1941": 1.5}   # плохой скан + вольный перевод: при 0.5 около половины пар неверны (22.11)


def fix_ocr(s):
    # латинские буквы-двойники внутри кириллических слов (Be → Ве, KOpbreH): OCR путает алфавиты
    s = re.sub(r"(?=\w*[а-яёъь])(?=\w*[A-Za-z])\w+", lambda m: m.group(0).translate(HOMO), s)
    s = re.sub(r"[A-Z][a-z]?(?=\s+[а-яё])", lambda m: m.group(0).translate(HOMO), s)   # отдельное «Be», «Ha»
    def rep(m):
        w = m.group(0)
        lw = w.lower()
        if known_kt(lw):
            return w
        if lw not in _fix:
            _fix[lw] = AN.ocr_suggest(lw, min_freq=20) if len(lw) >= 3 else None
        f = _fix[lw]
        return (f[0].upper() + f[1:] if w[0].isupper() else f) if f else w
    s = re.sub(r"[|_©@<>=*\\{}\[\]]+", " ", s)
    s = WORD.sub(rep, s)
    return re.sub(r"\s{2,}", " ", s).strip()


def ratio(s, fn):
    ws = [w.lower() for w in WORD.findall(s)]
    return sum(fn(w) for w in ws) / len(ws) if ws else 0


def known_ru(w):
    if w not in _ru:
        _ru[w] = MORPH.word_is_known(w)
    return _ru[w]


held = set()
for r in csv.DictReader(open(ROOT / "data/pairs_v2.tsv", encoding="utf-8"), delimiter="\t"):
    if r["split"] in ("dev", "test"):
        held |= {r["kt"].lower().strip(), r["ru"].lower().strip()}

out, stat = [], collections.Counter()
for path in sorted(glob.glob(str(ROOT / "sources/lit/pairs/*.tsv"))):
    book = os.path.splitext(os.path.basename(path))[0]
    for r in csv.DictReader(open(path, encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE):
        stat[(book, "всего")] += 1
        if r.get("score") is None or r.get("kt_idx") is None:   # битая строка
            stat[(book, "битые")] += 1
            continue
        if float(r["score"]) < BOOK_MIN.get(book, MIN_SCORE):
            stat[(book, "оценка")] += 1
            continue
        kt, ru = fix_ocr(r["kt"]), re.sub(r"\s{2,}", " ", r["ru"]).strip()
        nk, nr = len(WORD.findall(kt)), len(WORD.findall(ru))
        if not nk or not nr or nk > 70 or not 0.5 <= len(kt) / max(1, len(ru)) <= 2.2:
            stat[(book, "длина")] += 1
            continue
        if ratio(kt, known_kt) < 0.75 or ratio(ru, known_ru) < 0.85 or (len(re.findall(r"\w*[A-Za-z]\w*", kt)) >= 2 and not re.search(r"[A-Za-z]{2,}", ru)):   # ≥2 нераспознанных латиницей слова — шум
            stat[(book, "шум")] += 1
            continue
        if kt.lower() in held or ru.lower() in held:
            stat[(book, "в dev/test")] += 1
            continue
        out.append((kt, ru, f"lit_{book}", f"lit:{book}:{r['kt_idx']}", "train"))
        stat[(book, "взято")] += 1

with open(ROOT / "data/pairs_lit.tsv", "w", encoding="utf-8", newline="\n") as f:
    f.write("kt\tru\tsource\tgroup\tsplit\n")
    for row in out:
        f.write("\t".join(x.replace("\t", " ") for x in row) + "\n")
books = sorted({b for b, _ in stat})
with open(ROOT / "data/stats_lit.txt", "w", encoding="utf-8", newline="\n") as f:
    f.write(f"Порог оценки выравнивания: {MIN_SCORE}\n")
    for b in books:
        f.write(f"{b}: " + ", ".join(f"{k} {stat[(b, k)]}" for k in ("всего", "взято", "оценка", "длина", "шум", "в dev/test")) + "\n")
    f.write(f"ИТОГО взято: {len(out)}; исправлений OCR (разных слов): {sum(1 for v in _fix.values() if v)}\n")
print(open(ROOT / "data/stats_lit.txt", encoding="utf-8").read())
