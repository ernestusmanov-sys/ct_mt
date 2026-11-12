"""
Уроки Сейрана оджа (sources/seyran_dersleri/txt, выгрузка .doc в текст) → пары для переводчика.
Берём два файла, где есть строки «оборот – перевод»:
  «Козюме ве … + Крт.-рус Фразеол.» — фразеологический словарь КТ – РУ (продолжение строки — с отступом);
  «Seyran ocanin dersleri (1-42) kir» — словарики уроков: «рус – крт – укр», «крт – рус», пословицы с переводом
                                        (статья — с отступом, продолжение — от края).
Сторону КТ/РУ и место разреза (тире бывает и внутри оборота) определяем по словам: pymorphy3 и ct_morph.

Выход: sources/parsed/seyran_dersleri.tsv (kt, ru, kind) — дальше отбирает build/merge_sources.py.

  python -X utf8 build/parse_seyran_dersleri.py
"""
import csv
import re
import sys
from pathlib import Path

import pymorphy3

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "sources/seyran_dersleri/txt"
sys.path.insert(0, "D:/Claude/ct_morph")
from ct_morph.analyzer import default, is_known  # noqa: E402

AN, MORPH = default(), pymorphy3.MorphAnalyzer()
WORD = re.compile(r"[А-Яа-яЁё]+(?:-[А-Яа-яЁё]+)*")
SEP = re.compile(r"(?:^|\s)(?:[–—]|//)(?=\s|$)")
KT_MARK = re.compile(r"къ|гъ|нъ|дж", re.I)
UKR = re.compile(r"[іїєґ’'i]", re.I)  # в выгрузке укр. «і» часто латинская
LABEL = re.compile(r"\b(?:ирон|уст|разг|шутл|прост|груб|книжн|презр|неодобр|перен|досл|бран|высок|шиведе)\.\s*"
                   r"|в знач\.\s*(?:вводн\.\s*сл\.|сказ\.)\s*", re.I)
GOV = re.compile(r"(?:[\s,]+(?:(?:у|на|за|к|от|в|во|с|со|по|о|об|для|из|до|над|перед|при|про)\s+)?"
                 r"(?:кого|кому|кем|ком|чего|чему|чем|чём|что)(?:-либо)?)+$", re.I)
_ru, _kt = {}, {}


def ru_ratio(s):
    ws = [w.lower() for w in WORD.findall(s)]
    for w in ws:
        if w not in _ru:
            _ru[w] = not KT_MARK.search(w) and MORPH.word_is_known(w)
    return sum(_ru[w] for w in ws) / len(ws) if ws else 0


def kt_ratio(s):
    ws = [w.lower() for w in WORD.findall(s)]
    for w in ws:
        if w not in _kt:
            a = AN.analyze(w, 1)
            _kt[w] = bool(KT_MARK.search(w)) or (bool(a) and is_known(a[0]))
    return sum(_kt[w] for w in ws) / len(ws) if ws else 0


def lean(s):
    """>0 — похоже на крымскотатарский, <0 — на русский."""
    return kt_ratio(s) - ru_ratio(s)


def join(lines, deep):
    """Строки → статьи. deep: продолжение с отступом (словарь); иначе статья с отступом, продолжение от края."""
    out, cur = [], None
    for raw in lines:
        s = raw.strip()
        if not s:
            if not deep:  # в уроках пустая строка — конец статьи; в словаре пустые строки бывают внутри статьи
                out.append(cur)
                cur = None
            continue
        ind = len(raw) - len(raw.lstrip(" "))
        if deep:
            cont = cur is not None and (ind >= 5 or not SEP.search(cur)
                                        or (not SEP.search(s) and ru_ratio(s) >= 0.6 and not KT_MARK.search(s)))
        else:
            cont = cur is not None and ind == 0
        if cont:
            # «оборот ⏎ отступ + русский перевод» без тире — тире пропущено в рукописи, иначе статья склеится со следующей
            lost = deep and ind >= 5 and not SEP.search(cur) and not SEP.search(s) \
                and not KT_MARK.search(s) and ru_ratio(s) >= 0.8
            cur += (" – " if lost else " ") + s
        else:
            out.append(cur)
            cur = s
    out.append(cur)
    return [re.sub(r"\s+", " ", e) for e in out if e and SEP.search(e)]


def unparen(s):
    s = re.sub(r"(?<=\w)\(\w{1,4}\)", "", s)                    # эйилигинъ(из) → эйилигинъ
    if ")" in s and "(" not in s.split(")")[0]:                 # «бирининъ) бойнуна…» — скобка открылась раньше
        s = s.split(")", 1)[1]
    s = re.sub(r"\([^()]*\)", " ", s)
    return "" if "(" in s or ")" in s else s


def clean_kt(s):
    vs = (re.sub(r"\s+ве ил\.?$", "", re.sub(r"\s+", " ", unparen(p)).strip(" ,.:…!?")) for p in s.split(";"))
    return [v.replace(" ,", ",") for v in vs if v]


def clean_ru(s):
    out = []
    for p in re.sub(r"\b\d\)\s*", ";", s).split(";"):
        p = re.sub(r"\s+", " ", unparen(LABEL.sub("", p))).strip(" ,.:…")
        p = GOV.sub("", p).strip(" ,")
        if p:
            out.append(p)
    return out


def split_entry(e):
    """Статья → (кт, рус) по лучшему разрезу; None, если стороны не различить."""
    parts = [p.strip() for p in SEP.split(e)]
    if any(not p for p in parts):
        return None
    n = lambda s: len(WORD.findall(s))
    # словарик урока: рус – крт – укр
    if len(parts) == 3 and all(n(p) <= 5 for p in parts) and ru_ratio(parts[0]) == 1 and \
            (UKR.search(parts[2]) or parts[2].lower() == parts[0].lower() or ru_ratio(parts[2]) < 1 or lean(parts[1]) > 0):
        if not UKR.search(parts[1]) and parts[1].lower() != parts[0].lower():
            return parts[1], parts[0], "term"
        return None
    best = None
    for i in range(1, len(parts)):
        left, right = " – ".join(parts[:i]), " – ".join(parts[i:])
        d = lean(left) - lean(right)
        if best is None or abs(d) > abs(best[0]):
            best = (d, left, right)
    if best is None:
        return None
    d, left, right = best
    if abs(d) < 0.8:
        return None
    kt, ru = (left, right) if d > 0 else (right, left)
    if ru_ratio(ru) < 0.8 or ru_ratio(kt) > 0.5 or UKR.search(kt):
        return None
    return kt, ru, ("proverb" if re.search(r"[.!?]$", left) else "phrase")


def pairs(entries):
    rows = []
    for e in entries:
        if e.startswith(("–", "—")) or len(WORD.findall(e)) > 40:  # реплика диалога, абзац текста
            continue
        r = split_entry(e)
        if not r:
            continue
        kts, rus = clean_kt(r[0]), clean_ru(r[1])
        if r[2] == "term" and kts:  # «бурун делиги, танав» — два названия
            kts = [x.strip() for k in kts for x in k.split(",") if x.strip()]
        if not kts or not rus:
            continue
        rows += [(k, rus[0], r[2]) for k in kts] + [(kts[0], x, r[2]) for x in rus[1:]]
    return rows


FILES = [("Козюме ве ... + Крт.-рус Фразеол..txt", True), ("Seyran ocanin dersleri (1-42) kir.txt", False)]
rows = []
for name, deep in FILES:
    es = join((SRC / name).read_text(encoding="utf-8").split("\n"), deep)
    got = pairs(es)
    print(f"{name}: статей с тире {len(es)}, пар {len(got)}")
    rows += got
rows = list(dict.fromkeys((k, r, t) for k, r, t in rows if k.lower() != r.lower()))
with open(ROOT / "sources/parsed/seyran_dersleri.tsv", "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(["kt", "ru", "kind"])
    w.writerows(rows)
print("всего", len(rows))
