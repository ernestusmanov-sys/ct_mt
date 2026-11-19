"""
Новые источники (sources/parsed/*.tsv) → data/pairs_v2.tsv = data/pairs.tsv + отобранные новые пары.

Отбор по качеству (текстовые слои словарей с ошибками распознавания):
  - КТ: доля слов, которые узнаёт ct_morph, ≥ порога источника; РУ: доля слов, известных pymorphy3, ≥ 0.85;
  - мусорные символы, «~», латиница, цифры — вон; несоразмерные длины — вон.
Новые пары идут только в train. Пары, чья КТ- или РУ-сторона совпадает с dev/test, выкидываются —
набор проверки остаётся прежним, чтобы сравнивать модели честно.

  python build/merge_sources.py
"""
import collections
import csv
import re
import sys
from pathlib import Path

import pymorphy3

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, "D:/Claude/ct_morph")
from ct_morph.analyzer import default, is_known  # noqa: E402
from clean_eval import clean  # noqa: E402

AN, MORPH = default(), pymorphy3.MorphAnalyzer()
WORD = re.compile(r"[А-Яа-яЁё]+(?:-[А-Яа-яЁё]+)*")
JUNK = re.compile(r"[^А-Яа-яЁё\s\-,.!?()'ʼ’:;«»\"—…]|~")
# источник: (файл, порог узнаваемости КТ)
SOURCES = {
    # исходники Сейрана оджа (phase0 Qırım Tilim) — чистые, идут первыми, чтобы при повторе оставались они
    "seyran_phraseology": 0.6,
    "seyran_krt_rus": 0.6,
    "seyran_rus_krt": 0.6,
    "seyran_terminology": 0.6,
    "seyran_dersleri": 0.6,   # уроки Сейрана оджа: фразеология и словарики уроков (parse_seyran_dersleri.py)
    # useinov_ru_kt_4437, useinov_terms_4435/4436 (parse_dash_dict.py) не берём: эти словари Сейрана оджа уже есть
    # в чистом виде (Word, phase0 → seyran_*), а текстовый слой сканов грязный (решение владельца 12.11.2026)
    "phrasebook_2019": 0.6,   # чистый текст разговорника
    "velief_3636": 0.6,       # разговорник Велиева, эл. версия (таблица с текстовым слоем)
    "emirova_frazeo": 0.6,    # фразеологический словарь Эмировой (распознан, обороты РУ ↔ КТ)
    "ocr_phrase_4926": 0.7,   # распознанные сканы разговорников (колонки РУ | КТ)
    "ocr_phrase_3551": 0.7,
    "ocr_phrase_4993": 0.7,   # Меметов 1991 — тот же, что phrasebook ct_morph; в основном повторы
    "ka_memkurt": 0.7,        # Меметов–Куртсеитов, фразеол. словарь 2009 (kirimakademiyasi): обороты и примеры
    "ka_emirova_osn": 0.7,    # Эмирова, Основы фразеологии 2012: примеры с переводом
    "ka_kurkchi": 1.0,        # Куркчи, фразеол. словарь 2011: текстовый слой с огрехами — только пары, где узнаётся каждое слово
    "ka_berberova": 0.75,     # Берберова, Чифт сёзлер 2012: парные слова и названия растений из текста
    "ka_glosses": 0.75,       # Риза Фазыл 2004, Керимов 2006: заглавное слово — русский перевод из толкования
    "kru2002": 0.7,
    "d2007_kt_ru": 0.75,
    "d2007_ru_kt": 0.75,
    "useinov1994": 0.9,       # плохой текстовый слой — строго
    # 19.11: термины и учебный словарь Ана Юрт (build/parse_terms.py, build/parse_ozenbashli.py)
    "ozenbashli_4427": 0.9,   # Озенбашлы, учебный РУ–КТ: примеры; текстовый слой починен по словарю
    "sohtayev_econ_4317": 0.8,  # Сохтаев, экономические термины
    # lumanov_med_4667, lumanov_mil_4669 (parse_terms.py) не берём: выборка 40 пар — около половины авторские
    # составные неологизмы (эшитювольчев «аудиометрия») или сдвиг строк (багъан «аборт») (19.11.2026)
}
_kt, _ru = {}, {}


def kt_ratio(s):
    ws = [w.lower() for w in WORD.findall(s)]
    if not ws:
        return 0
    for w in ws:
        if w not in _kt:
            a = AN.analyze(w, 1)
            _kt[w] = bool(a) and is_known(a[0])
    return sum(_kt[w] for w in ws) / len(ws)


def ru_ratio(s):
    ws = [w.lower() for w in WORD.findall(s)]
    if not ws:
        return 0
    for w in ws:
        if w not in _ru:
            _ru[w] = MORPH.word_is_known(w)
    return sum(_ru[w] for w in ws) / len(ws)


def norm(s):
    return re.sub(r"\s+", " ", s.replace("\xa0", " ")).strip(" ,;:—–-.")


base = list(csv.DictReader(open(ROOT / "data/pairs.tsv", encoding="utf-8"), delimiter="\t"))
held = {r["kt"].lower() for r in base if r["split"] != "train"} | {r["ru"].lower() for r in base if r["split"] != "train"}
# чистка проверочных наборов (build/clean_eval.py): огрехи разбора словаря исправляются или выбывают (split = bad)
n_bad = 0
for r in base:
    if r["split"] != "train":
        c = clean(r["kt"], r["ru"])
        if c is None:
            r["split"], n_bad = "bad", n_bad + 1
        else:
            r["kt"], r["ru"] = c
            held |= {c[0].lower(), c[1].lower()}
seen = {(r["kt"].lower(), r["ru"].lower()) for r in base}
new, stat = [], collections.Counter()
for name, thr in SOURCES.items():
    path = ROOT / f"sources/parsed/{name}.tsv"
    if not path.exists():
        continue
    for r in csv.DictReader(open(path, encoding="utf-8"), delimiter="\t"):
        kt, ru = norm(r["kt"]), norm(r["ru"])
        nk, nr = len(WORD.findall(kt)), len(WORD.findall(ru))
        why = None
        if not nk or not nr or JUNK.search(kt + ru):
            why = "мусор"
        elif max(nk, nr) > 3 * min(nk, nr) + 2:
            why = "длины"
        elif kt.lower() in held or ru.lower() in held:
            why = "совпадает с проверкой"
        elif (kt.lower(), ru.lower()) in seen:
            why = "повтор"
        elif kt_ratio(kt) < thr:
            why = "КТ не узнаётся"
        elif ru_ratio(ru) < 0.85:
            why = "РУ не узнаётся"
        if why:
            stat[(name, why)] += 1
            continue
        seen.add((kt.lower(), ru.lower()))
        new.append({"kt": kt, "ru": ru, "source": name, "group": f"{name}:{kt.lower()}", "split": "train"})
        stat[(name, "взято")] += 1

with open(ROOT / "data/pairs_v2.tsv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, ["kt", "ru", "source", "group", "split"], delimiter="\t")
    w.writeheader()
    w.writerows(base + new)
lines = [f"было {len(base)}, добавлено {len(new)}, всего {len(base) + len(new)}"]
by = collections.Counter(r["split"] for r in base)
lines.append(f"  проверка после чистки: dev {by['dev']}, test {by['test']}, убрано {n_bad}")
for name in SOURCES:
    row = {k[1]: v for k, v in stat.items() if k[0] == name}
    if row:
        lines.append(f"  {name}: " + ", ".join(f"{k} {v}" for k, v in sorted(row.items(), key=lambda kv: -kv[1])))
(ROOT / "data/stats_v2.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
