"""
Подбор весов check_translate.py и замер.

  python build/tune_check.py dump dev ru 200 cache_dev_ru.json      кандидаты+проверки для 200 пар dev (РУ→КТ)
  python build/tune_check.py dump55 ru cache55_ru.json               то же для 55 предложений гибрида
  python build/tune_check.py tune cache_dev_ru.json cache_dev_kt.json  перебор весов по chrF → check_weights.json
  python build/tune_check.py score cache55_ru.json [--no-tm]        chrF: первый кандидат модели vs с проверкой
"""
from __future__ import annotations

import csv
import itertools
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import sacrebleu  # noqa: E402

import check_translate as C  # noqa: E402

SAMPLE55 = Path("D:/Claude/ct_morph/eval/local/sample.json")


def dump(items: list[tuple[str, str]], src: str, out: str):
    res = []
    for i, (s, ref) in enumerate(items):
        cs = C.candidates([s], src)[0]
        res.append({"src": s, "ref": ref, "cands": [asdict(c) for c in cs]})
        if i % 10 == 0:
            print(i, len(items), flush=True)
            Path(out).write_text(json.dumps({"dir": src, "items": res}, ensure_ascii=False), encoding="utf-8")
    Path(out).write_text(json.dumps({"dir": src, "items": res}, ensure_ascii=False), encoding="utf-8")


def load(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    for it in d["items"]:
        it["cands"] = [C.Cand(**c) for c in it["cands"]]
    return d


def pick(d, w, use_tm=True):
    hyps = []
    for it in d["items"]:
        cs = [c for c in it["cands"] if use_tm or c.origin == "модель"]
        hyps.append(C.rank(it["src"], cs, w)[0].text)
    return hyps


def chrf(hyps, refs):
    return sacrebleu.corpus_chrf(hyps, [refs]).score


def baseline(d):
    return [next(c for c in it["cands"] if c.origin == "модель").text for it in d["items"]]


GRID = {"lp": [1.0], "back": [0, 0.5, 1, 2, 3, 5], "spell": [0, 0.1, 0.3, 0.6, 1.0],
        "meaning": [0, 0.05, 0.1, 0.2, 0.4], "len": [0, 0.3, 1.0]}


def tune(paths):
    ds = [load(p) for p in paths]
    refs = [[it["ref"] for it in d["items"]] for d in ds]
    for d, r in zip(ds, refs):
        print(f"{d['dir']}: первый кандидат модели chrF {chrf(baseline(d), r):.2f}")
    best = None
    keys = list(GRID)
    for vals in itertools.product(*(GRID[k] for k in keys)):
        w = dict(zip(keys, vals))
        s = sum(chrf(pick(d, w), r) for d, r in zip(ds, refs)) / len(ds)
        if best is None or s > best[0]:
            best = (s, w)
    s, w = best
    for d, r in zip(ds, refs):
        print(f"{d['dir']}: с проверкой chrF {chrf(pick(d, w), r):.2f}  (без памяти {chrf(pick(d, w, False), r):.2f})")
    print("веса:", w)
    C.WEIGHTS_FILE.write_text(json.dumps(w, ensure_ascii=False, indent=1), encoding="utf-8")


def score(path, use_tm=True):
    d = load(path)
    refs = [it["ref"] for it in d["items"]]
    w = C.weights()
    h = pick(d, w, use_tm)
    print(f"{d['dir']} n={len(refs)}: модель {chrf(baseline(d), refs):.1f} → с проверкой {chrf(h, refs):.1f}"
          f"  BLEU {sacrebleu.corpus_bleu(baseline(d), [refs]).score:.1f} → {sacrebleu.corpus_bleu(h, [refs]).score:.1f}")
    return h


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    a = sys.argv[1:]
    if a[0] == "dump":
        split, src, n, out = a[1], a[2], int(a[3]), a[4]
        rows = [r for r in csv.DictReader(open(HERE / "data/pairs_v2.tsv", encoding="utf-8"), delimiter="\t")
                if r["split"] == split]
        random.Random(1).shuffle(rows)
        other = "kt" if src == "ru" else "ru"
        dump([(r[src], r[other]) for r in rows[:n]], src, out)
    elif a[0] == "dump55":
        src, out = a[1], a[2]
        key = "ru_kt" if src == "ru" else "kt_ru"
        other = "kt" if src == "ru" else "ru"
        dump([(x[src], x[other]) for x in json.loads(SAMPLE55.read_text(encoding="utf-8"))[key]], src, out)
    elif a[0] == "recheck":                       # заново только проверки написания/смысла (после правок ct_morph)
        from ct_morph.translator import check_kt, check_meaning
        d = load(a[1])
        for it in d["items"]:
            for c in it["cands"]:
                if d["dir"] == "ru":
                    c.spell, c.meaning = check_kt(c.text), check_meaning(c.text, it["src"])
                else:
                    c.meaning = check_meaning(it["src"], c.text)
        for it in d["items"]:
            it["cands"] = [asdict(c) for c in it["cands"]]
        Path(a[1]).write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        print("перепроверено", len(d["items"]))
    elif a[0] == "tune":
        tune(a[1:])
    elif a[0] == "score":
        score(a[1], "--no-tm" not in a)


if __name__ == "__main__":
    main()
