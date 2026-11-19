"""
Озенбашлы, «Русча — къырымджа окъув лугъаты» (Ана Юрт 4427, текстовый слой) → пары РУ–КТ.

Текстовый слой грязный: в КТ «и» читается как «п»/«н» (мпллпп марш = миллий марш), в РУ ударные гласные
стали «й», «б» (глббус, взбры). Поэтому:
  1. статья режется на куски по «;» и «:» (пример от примера), служебные пометы выбрасываются;
  2. каждое слово чинится: КТ — перебор замен п/н → и, пока ct_morph не узнает слово; РУ — й → и, б → о,
     ё → е, пока не узнает pymorphy3;
  3. кусок делится на русскую и крымскотатарскую части в точке, где слева больше всего русских слов,
     а справа — крымскотатарских; кусок без чистого деления отбрасывается.
Строгий отбор по узнаваемости — в build/merge_sources.py.

  python -X utf8 build/parse_ozenbashli.py
"""
import csv
import itertools
import re
import sys
from functools import lru_cache
from pathlib import Path

import pymorphy3

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, "D:/Claude/ct_morph")
from ct_morph.analyzer import default, is_known  # noqa: E402
from ct_morph.translator import check_meaning  # noqa: E402

AN, MORPH = default(), pymorphy3.MorphAnalyzer()
SRC = next((ROOT / "sources/text").glob("4427_*.txt"))
OUT = ROOT / "sources/parsed/ozenbashli_4427.tsv"
ENTRY = re.compile(r"^[а-яё]+(?:\|[а-яё]*)?(?:\s+I{1,3})?[,.]")
NOISE = re.compile(r"^(?:РУСЧА|РУССКО|КЬЫРЫМ|КЪЫРЫМ|\d+$|[а-яё]{2,3}$)")
MARK = re.compile(r"\b(?:перен|грам|лингв|разг|прост|мн|ед|ч|м|ж|с|сов|несов|безл|кратк|ф|сравн|ст|прич|прош|повел|"
                  r"нареч|мест|знач|сущ|в|разн|и т|п|напр|спец|офиц|устар|книжн|ирон|бран|мат|физ|хим|биол|анат|"
                  r"бот|зоол|мед|муз|спорт|тех|ист|экон|юр|воен|полит|эл|ж\.-д|мор|геогр|астр|дип)\.")
WORD = re.compile(r"[А-Яа-яЁё]+(?:-[А-Яа-яЁё]+)*")
FREQ = {}
for _l in open("D:/Claude/ct_morph/data/corpus.tsv", encoding="utf-8"):
    _w, _, _n = _l.rstrip("\n").partition("\t")
    FREQ[_w] = int(_n or 0)
GRAM = {"а", "я", "ы", "и", "о", "е", "у", "ю", "ая", "ое", "ые", "ие", "ий", "ой", "ей", "ешь", "ишь", "ет", "ит",
        "ут", "ют", "ят", "ат", "что", "кого", "кому", "чему", "чем", "кем", "куда", "где", "ого", "его", "ов", "ев"}


def kt_likely(t, ru, kt):
    """Слово скорее крымскотатарское: узнаётся ct_morph и либо не русское, либо частое в корпусе КТ."""
    return kt is not None and (ru is None or FREQ.get(kt, 0) >= 200)


def ru_likely(t, ru, kt):
    return ru is not None and (kt is None or FREQ.get(kt, 0) < 200)


@lru_cache(maxsize=None)
def kt_fix(w):
    lw = w.lower()
    if _kt(lw):
        return lw
    pos = [i for i, c in enumerate(lw) if c in "пн"]
    if len(pos) > 6:
        return None
    for r in range(1, len(pos) + 1):
        for comb in itertools.combinations(pos, r):
            c = list(lw)
            for i in comb:
                c[i] = "и"
            v = "".join(c)
            if _kt(v):
                return v
    return None


@lru_cache(maxsize=None)
def _kt(w):
    a = AN.analyze(w, 1)
    return bool(a) and is_known(a[0])


@lru_cache(maxsize=None)
def ru_fix(w):
    lw = w.lower()
    if MORPH.word_is_known(lw):
        return lw
    pos = [i for i, c in enumerate(lw) if c in "йбёнп"]
    if len(pos) > 5:
        return None
    rep = {"й": "и", "б": "о", "ё": "е", "н": "и", "п": "и"}
    for r in range(1, len(pos) + 1):
        for comb in itertools.combinations(pos, r):
            c = list(lw)
            for i in comb:
                c[i] = rep[c[i]]
            v = "".join(c)
            if MORPH.word_is_known(v):
                return v
    return None


def entries():
    lines, cur, out = SRC.read_text(encoding="utf-8").splitlines(), "", []
    for l in lines:
        l = l.strip()
        if not l or NOISE.match(l):
            continue
        if ENTRY.match(l):
            if cur:
                out.append(cur)
            cur = l
        elif cur:
            cur = cur[:-1] + l if re.search(r"[а-яё]-$", cur) else f"{cur} {l}"
    out.append(cur)
    return out


def split(seg):
    toks = WORD.findall(seg)
    if len(toks) < 2:
        return None
    ru = [ru_fix(t) for t in toks]
    kt = [kt_fix(t) for t in toks]
    best = None
    for k in range(1, len(toks)):
        if any(x is None for x in ru[:k]):
            break                                       # русская часть должна узнаваться целиком
        if any(x is None for x in kt[k:]):
            continue                                    # и крымскотатарская тоже
        score = sum(ru_likely(*z) for z in zip(toks[:k], ru[:k], kt[:k])) +             sum(kt_likely(*z) for z in zip(toks[k:], ru[k:], kt[k:]))
        if best is None or score > best[0]:
            best = (score, k)
    if not best or best[0] < len(toks) - 1:            # не больше одного спорного слова
        return None
    k = best[1]
    return " ".join(kt[k:]), " ".join(ru[:k])


def head_lemma(e):
    m = re.match(r"([а-яё]+)(?:\|([а-яё]*))?", e)
    w = m.group(1) + (m.group(2) or "")
    return ru_fix(w)


def kt_only(seg):
    """Кусок из одних крымскотатарских слов (эквиваленты заглавного слова): первый вариант до запятой/точки."""
    first = re.split(r"[,.]", seg.strip(" ."))[0]
    toks = [t for t in WORD.findall(first) if t.lower() not in GRAM]
    if not toks or len(toks) > 4:
        return None
    kt = [kt_fix(t) for t in toks]
    ru = [ru_fix(t) for t in toks]
    if all(kt_likely(*z) for z in zip(toks, ru, kt)):
        return " ".join(kt)
    return None


def main():
    pairs, seen = [], set()
    for e in entries():
        head = head_lemma(e)
        body = re.sub(r"\([^)]*\)", " ", e)             # грамматические скобки, пометы-пояснения
        body = re.sub(r"<>|◊|//", " ", body)
        segs = re.split(r"[;:]|\s\d\.\s", body)
        for i, seg in enumerate(segs):
            seg = MARK.sub(" ", seg)
            if i == 0:                                   # «гимн. -а м. мпллпп марш»: заглавное слово → эквивалент
                seg = re.sub(r"^\S+\s*", "", seg)
                seg = re.sub(r"^(?:\s*(?:I{1,3}|[а-яё]+\|?[а-яё]*)?[,.]?\s*-[а-яё]+[,.]?)+", " ", seg)
            r = None
            if head and (k := kt_only(seg)) and k != head:
                r = (k, head)
            elif i > 0 and "|" not in seg:
                r = split(seg)
            if r and len(r[1].split()) < 2 and check_meaning(r[0], r[1]):
                r = None                                 # однословная пара: только если словари согласны
            if r and r not in seen and len(r[0].split()) <= 12:
                seen.add(r)
                pairs.append({"kt": r[0], "ru": r[1]})
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["kt", "ru"], delimiter="\t")
        w.writeheader()
        w.writerows(pairs)
    print("пар", len(pairs))


if __name__ == "__main__":
    main()
