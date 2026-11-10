"""
Параллельные пары КТ ↔ РУ для дообучения переводчика.

Источники (только чтение):
  - Lügat:   D:/Claude/ВАЙБ/lugat_restored_backup/data/dictionary.db, таблица examples (~66 тыс.)
  - ct_morph: data/dict.json → phrases (фразеология, ~10 тыс.), kt2ru (слова, ~31 тыс.)
  - ct_morph: data/phrasebook.json (разговорник, только checked)

Выход: data/pairs.tsv (kt, ru, source, group, split) и data/stats.txt.
split: train / dev / test — по группам (статья словаря / первая лемма), чтобы примеры одной
статьи не попадали и в обучение, и в проверку. В dev/test — только пары от 3 слов (осмысленный перевод).

Запуск:  python build/build_data.py
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import re
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CT_MORPH = Path("D:/Claude/ct_morph")
LUGAT_DB = Path("D:/Claude/ВАЙБ/lugat_restored_backup/data/dictionary.db")
sys.path.insert(0, str(CT_MORPH))
from ct_morph.analyzer import default  # noqa: E402

AN = default()
CYR = re.compile(r"[А-Яа-яЁё]")
LAT = re.compile(r"[A-Za-z]")
KT_ONLY = re.compile(r"(къ|гъ|нъ|Къ|Гъ|Нъ)")  # в русском тексте этого не бывает
PAREN = re.compile(r"\s*\([^()]*\)")
ABBR = re.compile(r"^(отриц|понуд|страд|взаимн|возвр|см|ср|то же|уст|разг|диал)\.?\s", re.I)
WORD = re.compile(r"[А-Яа-яЁё]+(?:-[А-Яа-яЁё]+)*")


def norm(s: str) -> str:
    s = s.replace("\u00a0", " ").replace("\u0301", "")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def drop_parens(s: str) -> str:
    prev = None
    while prev != s:  # вложенные скобки — снаружи внутрь
        prev, s = s, PAREN.sub("", s)
    return norm(s.replace("(", "").replace(")", "")).strip(" ,;:")


def first_ru(s: str) -> str:
    return norm(s.split(";")[0]).strip(" ,;:")


_known: dict[str, bool] = {}


def known(w: str) -> bool:
    w = w.lower()
    if w not in _known:
        a = AN.analyze(w, 1)
        _known[w] = bool(a) and a[0].lemma is not None and not a[0].notes
    return _known[w]


def kt_ok(kt: str) -> bool:
    ws = WORD.findall(kt)
    if not ws or LAT.search(kt) or not CYR.search(kt):
        return False
    if len(ws) < 3:
        return True
    return sum(known(w) for w in ws) / len(ws) >= 0.5


def ru_ok(ru: str) -> bool:
    return bool(WORD.findall(ru)) and not KT_ONLY.search(ru) and not LAT.search(ru)


def bucket(group: str) -> str:
    h = int(hashlib.md5(group.encode("utf-8")).hexdigest(), 16) % 1000
    return "test" if h < 15 else "dev" if h < 30 else "train"


def main() -> None:
    out: list[dict] = []
    seen: set[tuple[str, str]] = set()
    drop = collections.Counter()

    def add(kt: str, ru: str, source: str, group: str, eval_ok: bool = True) -> None:
        kt, ru = drop_parens(norm(kt)), first_ru(drop_parens(norm(ru)))
        if not kt or not ru:
            drop["пусто"] += 1; return
        if not kt_ok(kt):
            drop["КТ-сторона сомнительна"] += 1; return
        if not ru_ok(ru):
            drop["РУ-сторона сомнительна"] += 1; return
        nk, nr = len(WORD.findall(kt)), len(WORD.findall(ru))
        if max(nk, nr) > 3 * min(nk, nr) + 2:
            drop["длины несоразмерны"] += 1; return
        key = (kt.lower(), ru.lower())
        if key in seen:
            drop["повтор"] += 1; return
        seen.add(key)
        split = bucket(group) if (eval_ok and nk >= 3) else "train"
        out.append({"kt": kt, "ru": ru, "source": source, "group": group, "split": split})

    db = sqlite3.connect(f"file:{LUGAT_DB.as_posix()}?mode=ro", uri=True)
    for wid, kt, ru in db.execute("SELECT word_id, crimean_tatar, russian FROM examples ORDER BY id"):
        add(kt, ru, "lugat_examples", f"lugat:{wid}")

    d = json.loads((CT_MORPH / "data/dict.json").read_text(encoding="utf-8"))
    for p in d["phrases"]:
        g = (p.get("kt_lemmas") or [p["kt"]])[0]
        add(p["kt"], p["ru"], "phrases", f"lemma:{g}")

    for p in json.loads((CT_MORPH / "data/phrasebook.json").read_text(encoding="utf-8")):
        if p.get("checked") and not re.search(r"\d+\s*$", p["ru"]):  # оглавление со страницами — мимо
            add(p["kt"], p["ru"], "phrasebook", f"pb:{p['kt'].lower()}")

    for kt, rus in d["kt2ru"].items():
        ru = next((r for r in rus if not ABBR.match(r)), None)
        if ru and not re.search(r"\d", kt):
            add(kt, ru, "lexicon", f"lex:{kt}", eval_ok=False)

    (ROOT / "data").mkdir(exist_ok=True)
    with open(ROOT / "data/pairs.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["kt", "ru", "source", "group", "split"], delimiter="\t", quoting=csv.QUOTE_MINIMAL)
        w.writeheader(); w.writerows(out)

    by = collections.Counter((r["source"], r["split"]) for r in out)
    lines = [f"пар всего: {len(out)}"]
    for s in sorted({r["source"] for r in out}):
        lines.append(f"  {s}: " + ", ".join(f"{sp} {by[(s, sp)]}" for sp in ("train", "dev", "test")))
    lines.append("отброшено: " + ", ".join(f"{k} {v}" for k, v in drop.most_common()))
    (ROOT / "data/stats.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
