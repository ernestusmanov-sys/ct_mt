"""
Сборка pairs_v4: pairs_v3 + пары обратного перевода (bt_out/part_*.tsv: kt<TAB>ru) с фильтрами.
Запускается в Colab после bt_translate.py (или локально, если bt_out скачан).

Фильтры синтетического РУ: не пустой; кириллица без латиницы; длина РУ / длина КТ в символах 0.5–2.0;
нет слова, повторённого 3+ раза подряд (зацикливание); РУ не совпадает с КТ (непереведённое).
В обучении такие пары идут только РУ→КТ (train_nllb.py: source == "bt").

  python bt_merge.py <pairs_v3.tsv> <bt_out_dir> <pairs_v4.tsv>
"""
import csv
import glob
import re
import sys

src, bt_dir, out = sys.argv[1:4]
rows = list(csv.DictReader(open(src, encoding="utf-8"), delimiter="\t"))
fields = list(rows[0].keys())
test_kt = {re.sub(r"\W+", " ", r["kt"].lower()).strip() for r in rows if r["split"] != "train"}

kept = dropped = 0
why = {}
bt = []
for f in sorted(glob.glob(f"{bt_dir}/part_*.tsv")):
    for line in open(f, encoding="utf-8"):
        kt, _, ru = line.rstrip("\n").partition("\t")
        reason = None
        if not ru.strip():
            reason = "пусто"
        elif re.search(r"[A-Za-z]", ru):
            reason = "латиница"
        elif not 0.5 <= len(ru) / max(1, len(kt)) <= 2.0:
            reason = "длина"
        elif re.search(r"\b(\w+)(?:\W+\1\b){2,}", ru.lower()):
            reason = "повтор"
        elif ru.strip().lower() == kt.strip().lower():
            reason = "не переведено"
        elif re.sub(r"\W+", " ", kt.lower()).strip() in test_kt:
            reason = "в dev/test"
        if reason:
            dropped += 1
            why[reason] = why.get(reason, 0) + 1
            continue
        kept += 1
        r = dict.fromkeys(fields, "")
        r.update(kt=kt, ru=ru, source="bt", group=f"bt:{kept}", split="train")
        bt.append(r)

with open(out, "w", encoding="utf-8", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=fields, delimiter="\t", lineterminator="\n")
    w.writeheader()
    w.writerows(rows + bt)
print(f"pairs_v3 {len(rows)}; обратный перевод: взято {kept}, отброшено {dropped} {why}; итого {len(rows) + len(bt)}")
