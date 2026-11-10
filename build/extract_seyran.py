"""
Словари Сейрана оджа (Сейран Усеинов), разобранные в Qırım Tilim (фаза 0), → пары для переводчика.
Только чтение из D:/новая темка/phase0/parsed (разрешение владельца 2026-11-10). Берём самые поздние
редакции, как для базы: крт-рус 2017, рус-крт 2015, фразеология 2015, терминология (корень папки).

Выход: sources/parsed/seyran_<словарь>.tsv (kt, ru, kind) — дальше их отбирает build/merge_sources.py.

  python build/extract_seyran.py
"""
import csv
import glob
import json
import re
from pathlib import Path

P0 = Path("D:/новая темка/phase0/parsed")
OUT = Path(__file__).resolve().parents[1] / "sources/parsed"


def clean(s):
    if not s:
        return ""
    s = re.sub(r"\(\w{1,3}\)", "", s)  # туткъансынъ(ыз) → туткъансынъ
    s = re.sub(r"\s*\([^)]*\)", "", s)
    s = re.sub(r"^\s*(\d+[.)]|[а-я]\))\s*", "", s)  # нумерация значений: «1.», «а)»
    s = re.sub(r"\s+", " ", s).strip(" ,;:")
    return "" if "(" in s or ")" in s else s  # непарная скобка — обрывок разбора


def first(s):
    return clean(re.split(r";", s or "")[0])


def tr_text(t):
    return t["text"] if isinstance(t, dict) else t


def load(pattern):
    for f in sorted(glob.glob(str(P0 / pattern))):
        yield from json.load(open(f, encoding="utf-8"))


def write(name, rows):
    with open(OUT / f"seyran_{name}.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["kt", "ru", "kind"])
        w.writerows(r for r in rows if r[0] and r[1])
    print(name, len(rows))


# крымскотатарско-русский 2017: заглавие → первый перевод; примеры и фразеология с раскрытой «~»
rows = []
for e in load("krt-rus/2017/*.json"):
    hw = clean((e.get("headword") or {}).get("lemma") or e.get("headword_raw", ""))
    hw = re.sub(r"\d+$", "", hw)
    for i, s in enumerate(e.get("senses") or []):
        trs = [tr_text(t) for t in s.get("translations") or []]
        if trs and i == 0:
            rows.append((hw, clean(trs[0]), "head"))
        for ex in s.get("examples") or []:
            rows.append((first(ex.get("kt")), first((ex.get("ru") or [""])[0]), "example"))
    for ex in e.get("phraseology") or []:
        rows.append((first(ex.get("kt")), first((ex.get("ru") or [""])[0]), "phrase"))
write("krt_rus", rows)

# русско-крымскотатарский 2015: заглавие (рус.) ↔ первый перевод; примеры
rows = []
for e in load("rus-krt/2015/*.json"):
    hw = clean((e.get("headword") or {}).get("lemma") or e.get("headword_raw", ""))
    for i, s in enumerate(e.get("senses") or []):
        trs = [tr_text(t) for t in s.get("translations") or []]
        if trs and i == 0:
            rows.append((clean(trs[0]), hw, "head"))
        for ex in s.get("examples") or []:
            rows.append((first(ex.get("kt")), first(ex.get("ru")), "example"))
    for ex in e.get("phraseology") or []:
        kt = ex.get("kt") if isinstance(ex.get("kt"), str) else first(str(ex.get("kt") or ""))
        rows.append((first(kt), first(ex.get("ru") if isinstance(ex.get("ru"), str) else (ex.get("ru") or [""])[0]), "phrase"))
write("rus_krt", rows)

# фразеологический 2015
rows = []
for e in load("phraseology/фраз-сл-2015.json"):
    kt = ((e.get("kt") or {}).get("senses") or [{}])[0].get("variants") or [{}]
    ru = (e.get("ru") or {}).get("variants") or [{}]
    rows.append((clean(kt[0].get("text")), clean(ru[0].get("text")), "phrase"))
write("phraseology", rows)

# терминологический (последняя редакция — файлы в корне папки)
rows = []
for e in load("terminology/*.json"):
    hw = clean((e.get("headword") or {}).get("lemma") or e.get("headword_raw", ""))
    for s in (e.get("senses") or [])[:1]:
        trs = [tr_text(t) for t in s.get("translations") or []]
        if trs:
            rows.append((clean(trs[0]), hw, "term"))
write("terminology", rows)
