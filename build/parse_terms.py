"""
Терминологические словари Ана Юрт (текстовый слой) → пары РУ–КТ (sources/parsed/*.tsv):
  4667 — Люманов, русско-крымскотатарский медицинский словарь;
  4669 — Люманов, русско-крымскотатарский военный словарь;
  4317 — Сохтаев, русско-крымскотатарский словарь экономических терминов (термин — ТЕРМИН (толкование)).
У Люманова много авторских неологизмов (айдавджы «автомат») — их отсеивает build/merge_sources.py
строгим порогом узнаваемости КТ: остаются статьи из общеупотребительных слов.

  python -X utf8 build/parse_terms.py
"""
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT, OUT = ROOT / "sources/text", ROOT / "sources/parsed"
SEP = re.compile(r"\s[—–-]\s?|\s?[—–]\s|[—–]")
HEAD = re.compile(r"^[А-ЯЁ][а-яё]")                  # новая статья: «Мышь (- и) — сычан»
SUB = re.compile(r"^([а-яё])\.\s")                    # подстатья: «м. бедренной кости — …»
PAREN = re.compile(r"\s*[\(\[][^\)\]]*[\)\]]")
_M = None


def natural(ru):
    """Словарный порядок «поле зрения бинокулярное» → «бинокулярное поле зрения»: прилагательные/причастия
    в хвосте подстатьи переносятся вперёд."""
    global _M
    if _M is None:
        import pymorphy3
        _M = pymorphy3.MorphAnalyzer()
    ws = ru.split()
    k = len(ws)
    while k > 1 and _M.parse(ws[k - 1])[0].tag.POS in ("ADJF", "PRTF"):
        k -= 1
    return " ".join(ws[k:] + ws[:k]) if 0 < k < len(ws) else ru


def kt_fix(k):
    return re.sub(r"([кгКГ])ь", lambda m: m.group(1) + "ъ", k)   # огрех распознавания: кьа, гьа → къа, гъа


def lumanov(path):
    lines = [l.strip() for l in path.read_text(encoding="utf-8").splitlines()]
    ents, cur = [], ""
    for l in lines:
        if not l or l.isdigit():
            continue
        if HEAD.match(l) or SUB.match(l):
            if cur:
                ents.append(cur)
            cur = l
        else:                                          # перенос строки: приклеиваем (с переносом слова)
            cur = cur[:-1] + l if re.search(r"[а-яёъ]-$", cur) else f"{cur} {l}"
    ents.append(cur)
    head, out = "", []
    for e in ents:
        m = SEP.search(e)
        if not m:
            continue
        ru, kt = e[:m.start()], e[m.end():]
        if HEAD.match(e):
            head = PAREN.sub("", ru).split(",")[0].strip().lower()
        elif (s := SUB.match(ru)) and head and head[0] == s.group(1):
            ru = natural(head + " " + ru[s.end():])
        else:
            continue
        ru = PAREN.sub("", ru).strip(" ,;.")
        for k in re.split(r"[;,]\s*", PAREN.sub("", kt).strip(" ;.")):   # варианты через запятую — отдельные пары
            k = k.strip(" .")
            if k and not SEP.search(k):
                out.append((kt_fix(k), ru.split(",")[0].strip().lower()))
    return out


def sohtayev(path):
    t = path.read_text(encoding="utf-8")
    t = re.sub(r"-\s*\n\s*", "", t)
    t = re.sub(r"\s+", " ", t)
    out = []
    for m in re.finditer(r"([А-ЯЁ][А-ЯЁ\-]+(?: [А-ЯЁ\-]+){0,4}) - ([А-ЯЁЪ][А-ЯЁЪ\-]+(?: [А-ЯЁЪ\-]+){0,5})\s*\(", t):
        ru, kt = m.group(1).lower(), m.group(2).lower()
        if ru != kt:
            out.append((kt_fix(kt), ru))
    return out


def save(name, pairs):
    seen, rows = set(), []
    for kt, ru in pairs:
        if (kt, ru) not in seen:
            seen.add((kt, ru))
            rows.append({"kt": kt, "ru": ru})
    with open(OUT / f"{name}.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["kt", "ru"], delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(name, len(rows))


if __name__ == "__main__":
    save("lumanov_med_4667", lumanov(next(TEXT.glob("4667_*.txt"))))
    save("lumanov_mil_4669", lumanov(next(TEXT.glob("4669_*.txt"))))
    save("sohtayev_econ_4317", sohtayev(next(TEXT.glob("4317_*.txt"))))
