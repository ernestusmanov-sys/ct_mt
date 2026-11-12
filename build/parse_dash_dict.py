"""
Словари с текстовым слоем вида «русское — крымскотатарское» (одна статья — строка, перенос — на следующую
строку) → пары для переводчика. Второй заход на Ана Юрт (2026-11-12):
  4437 — Усеинов, русско-крымскотатарский словарь (~7 тыс. слов, 1992);
  4435 — Усеинов, русско-крымскотатарский терминологический: анатомия, ботаника, геология, зоология (1991);
  4436 — Усеинов, то же: политика, религия, спорт (1992).
Текстовый слой с огрехами распознавания (н↔и, м↔н, латиница вместо кириллицы) — грязь отсеивает
build/merge_sources.py (узнаваемость слов обеих сторон).

  python -X utf8 build/parse_dash_dict.py
"""
import csv
import glob
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT = ROOT / "sources/text"
OUT = ROOT / "sources/parsed"
LAT = str.maketrans("ABCEHKMOPTXYaceopxyiI", "АВСЕНКМОРТХУасеорхуіІ")
DASH = re.compile(r"\s+[—–]\s*|\s*[—–]\s+|\s*[—–]{2}\s*")
FILES = {"useinov_ru_kt_4437": "4437_*.txt", "useinov_terms_4435": "4435_*.txt", "useinov_terms_4436": "4436_*.txt"}


def entries(text):
    """Только однострочные статьи. Порядок строк в текстовом слое местами перемешан (две колонки), поэтому
    строки-продолжения не приклеиваются: из статьи с переносом берётся то, что стоит в строке с тире, а
    оборванный последний вариант («трам-», «о-») отбрасывается."""
    out = []
    for raw in text.split("\n"):
        s = raw.translate(LAT).strip()
        if not DASH.search(s) or s.endswith(("—", "–")):
            continue
        if re.search(r"[-‐]$", s):                             # перенос по слогу: последний вариант оборван
            s = re.split(r"[;,]", s)[:-1]
            s = ",".join(s)
            if not DASH.search(s):
                continue
        if s.count("(") != s.count(")"):                      # скобка уходит на следующую строку
            s = s[:s.rfind("(")] if s.count("(") > s.count(")") else s[s.find(")") + 1:]
        out.append(s)
    return out


def clean(s):
    s = re.sub(r"\([^)]*\)", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" ,;:.!")
    return s


def pairs(es):
    rows = []
    for e in es:
        parts = DASH.split(e, maxsplit=1)
        if len(parts) != 2:
            continue
        ru, kt = clean(parts[0]), parts[1]
        if not ru or not re.search("[а-яё]", ru.lower()):
            continue
        for k in re.split(r"[;,]", kt):                       # варианты перевода: «бассейн, хавуз», «дюнья; тынчлыкъ»
            k = clean(k)
            if k and k.lower() != ru.lower() and len(k.split()) <= 6:
                rows.append((k, ru))
    return rows


for name, pat in FILES.items():
    f = glob.glob(str(TEXT / pat))[0]
    es = entries(open(f, encoding="utf-8").read())
    rows = list(dict.fromkeys(pairs(es)))
    with open(OUT / f"{name}.tsv", "w", encoding="utf-8", newline="") as fo:
        w = csv.writer(fo, delimiter="\t")
        w.writerow(["kt", "ru"])
        w.writerows(rows)
    print(f"{name}: статей {len(es)}, пар {len(rows)}")
