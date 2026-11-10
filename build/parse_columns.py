"""
Двухколоночные PDF с текстовым слоем (слева русский, справа крымскотатарский) → пары.
Новая пара начинается там, где строки начинаются в обеих колонках на одной высоте;
строки-продолжения доклеиваются к своей колонке. Заголовки (крупный/жирный шрифт) пропускаются.

  python build/parse_columns.py <pdf> <выход.tsv> [первая_стр] [x_границы]
"""
import csv
import re
import sys

import pymupdf

pdf, out = sys.argv[1], sys.argv[2]
first = int(sys.argv[3]) if len(sys.argv) > 3 else 0
split_x = float(sys.argv[4]) if len(sys.argv) > 4 else None

pairs = []
doc = pymupdf.open(pdf)
for pno in range(first, len(doc)):
    page = doc[pno]
    blocks = page.get_text("dict")["blocks"]
    xs = [ln["bbox"][0] for b in blocks for ln in b.get("lines", [])]
    # граница — посередине между началами левой и правой колонок (а не середина страницы)
    mid = split_x or ((min(xs) + max(xs)) / 2 if xs and max(xs) - min(xs) > 100 else page.rect.width / 2)
    rows = []  # (y, col, text)
    for b in blocks:
        for ln in b.get("lines", []):
            spans = [s for s in ln["spans"] if s["text"].strip()]
            if not spans:
                continue
            if max(s["size"] for s in spans) > 12.5 or all(s["flags"] & 16 for s in spans):
                rows.append((ln["bbox"][1], "H", ""))  # заголовок раздела — граница пар
                continue
            text = " ".join(s["text"].strip() for s in spans)
            if re.fullmatch(r"[\d\s\-–]+", text):
                continue
            rows.append((ln["bbox"][1], "L" if ln["bbox"][0] < mid else "R", text))
    rows.sort()
    starts_l = {round(y) for y, c, _ in rows if c == "L"}
    starts_r = {round(y) for y, c, _ in rows if c == "R"}
    both = {y for y in starts_l if any(abs(y - r) <= 2 for r in starts_r)}
    cur = None
    for y, c, t in rows:
        if c == "H":
            if cur: pairs.append(cur)
            cur = None
            continue
        if c == "L" and round(y) in both:
            if cur: pairs.append(cur)
            cur = {"ru": [], "kt": [], "page": pno + 1}
        if cur is None:
            continue
        cur["ru" if c == "L" else "kt"].append(t)
    if cur: pairs.append(cur)


def join(parts):
    s = " ".join(parts)
    s = re.sub(r"(\w)- (\w)", r"\1\2", s)  # перенос слова
    return re.sub(r"\s+", " ", s).strip()


rows = [(join(p["kt"]), join(p["ru"]), p["page"]) for p in pairs if p["kt"] and p["ru"]]
with open(out, "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(["kt", "ru", "page"])
    w.writerows(rows)
print(len(rows), "пар →", out)
