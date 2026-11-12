"""
Чистка проверочных наборов (dev/test) из data/pairs.tsv: словарные примеры попали туда с огрехами разбора —
оборванный русский перевод («довести до»), хвост из соседней статьи («хозяйство захирело хозяйство»), номер
значения («2.: бреющий полёт»), заглавное слово перед оборотом («банк акъчаны банккъа къоймакъ»), пометы,
два варианта через «;», опечатки распознавания. Пара либо исправляется, либо выбывает из проверки (split = bad;
в обучение она тоже не идёт). Опечатки, которые правилом не поймать, — в data/eval_drop.tsv (просмотрены вручную).

Вызывается из build/merge_sources.py; отдельно — показать, что изменится:
  python -X utf8 build/clean_eval.py
"""
import csv
import re
from pathlib import Path

import pymorphy3

ROOT = Path(__file__).resolve().parents[1]
MORPH = pymorphy3.MorphAnalyzer()
WORD = re.compile(r"[А-Яа-яЁё]+(?:-[А-Яа-яЁё]+)*")
LABEL = re.compile(r"(?:^|(?<=\s))(?:диал|перен|погов|посл|псих|лингв|био|ирон|фольк|геол|бот|означ|разг|уст)\.\s*", re.I)
PREP = {"не", "на", "до", "в", "с", "к", "по", "и", "от", "за", "у", "о", "из", "или", "а", "но", "ни", "бы", "же",
        "для", "при", "под", "над", "без"}
FIX_KT = {"Кыч кйтап алмакъ мумкюн?": "Къач китап алмакъ мумкюн?",
          "Меним апайым мектепте чадыша, ана тилинден дерс бере.": "Меним апайым мектепте чалыша, ана тилинден дерс бере."}
_drop = None


def manual_drop():
    global _drop
    if _drop is None:
        p = ROOT / "data/eval_drop.tsv"
        _drop = {r["kt"] for r in csv.DictReader(open(p, encoding="utf-8"), delimiter="\t")} if p.exists() else set()
    return _drop


def ru_known(w):
    return MORPH.word_is_known(w.lower())


def clean(kt, ru):
    """(kt, ru) проверочной пары → исправленная пара или None, если пару нельзя оставить в проверке."""
    if kt in manual_drop():
        return None
    kt = FIX_KT.get(kt, kt)
    kt, ru = (re.sub(r"[­​]", "", s) for s in (kt, ru))
    ru = re.sub(r"^\d+\.:\s*", "", ru)
    kt, ru = LABEL.sub("", kt), LABEL.sub("", ru)
    kt = re.sub(r"^\d+\.:\s*", "", kt).split(";")[0]
    kt, ru = (re.sub(r"\s+", " ", s).strip(" ,;:…") for s in (kt, ru))
    kw, rw = WORD.findall(kt), WORD.findall(ru)
    if len(kw) < 2 or not rw or re.search(r"\d|~", kt + ru):
        return None
    if kt.count("«") != kt.count("»") or any(s.count("(") != s.count(")") for s in (kt, ru)) or "„" in kt or "“" in kt:
        return None
    low_r, low_k = [w.lower() for w in rw], [w.lower() for w in kw]
    if low_r[-1] in PREP:                                   # «довести до», «…народ эти спортсмены! не»
        return None
    if len(rw) == 1 and len(kw) >= 3:                       # от перевода осталось одно слово: «заправить», «Национальный»
        tag = MORPH.parse(low_r[0])[0].tag                  # «сноска», «старшеклассник» — настоящий перевод, остаются
        if not ("NOUN" in tag and "nomn" in tag) or ru_known(low_k[0]):
            return None
    if len(rw) >= 2 and low_r[0] == low_r[1]:               # «моё Моё молодое сердце»
        return None
    if len(rw) >= 3 and low_r[-1] in low_k:                 # хвост — слово из оборота: «заштриховать чертёж сызманы»
        return None
    if len(rw) >= 3 and len(low_r[-1]) > 4 and any(w[:5] == low_r[-1][:5] for w in low_r[:-2]) \
            and not re.search(r"(,| и) \S*\s*" + re.escape(rw[-1]) + r"\W*$", ru):   # «…хозяйство захирело хозяйство»
        return None
    if len(kw) >= 3 and len(low_k[0]) > 3 and low_k[1].startswith(low_k[0][:-1]) and low_k[0] != low_k[1] \
            and ru_known(low_k[0]):                         # «банк акъчаны банккъа…» — заглавное русское слово
        return None
    if any(len(w) > 2 and not w[0].isupper() and not w.endswith("-л") and not ru_known(w) for w in rw):
        return None                                         # опечатка в русском: «случитья», «прижки»
    return kt, ru


if __name__ == "__main__":
    rows = [r for r in csv.DictReader(open(ROOT / "data/pairs.tsv", encoding="utf-8"), delimiter="\t") if r["split"] != "train"]
    out = [(r, clean(r["kt"], r["ru"])) for r in rows]
    gone = [r for r, c in out if c is None]
    fixed = [(r, c) for r, c in out if c and c != (r["kt"], r["ru"])]
    print(f"проверочных пар {len(rows)}: убрано {len(gone)}, исправлено {len(fixed)}, без изменений {len(rows) - len(gone) - len(fixed)}")
    for sp in ("dev", "test"):
        print(f"  {sp}: было {sum(r['split'] == sp for r in rows)}, осталось {sum(r['split'] == sp and c is not None for r, c in out)}")
