"""
PDF с текстовым слоем, вёрстка «таблица РУ | КТ» (разговорник Велиева, эл. версия 3636) → пары.
Строки собираются по высоте, колонка — по положению относительно середины страницы.
  python -X utf8 build/parse_table_pdf.py <pdf> <out.tsv>
"""
import csv, re, sys
import pymupdf

doc = pymupdf.open(sys.argv[1])
pairs = []
for pno, page in enumerate(doc):
    W = page.rect.width
    import collections
    xs = collections.Counter(round(w[0]) for w in page.get_text("words") if 0.35 * W < w[0] < 0.65 * W)
    mid = (xs.most_common(1)[0][0] - 3) if xs else W / 2  # левый край второй колонки
    rows = []  # (y, side, text)
    for x0, y0, x1, y1, t, *_ in page.get_text("words"):
        rows.append((round((y0 + y1) / 2), 0 if x0 < mid else 1, x0, t))
    rows.sort()
    lines = {}
    for y, side, x, t in rows:
        key = next((k for k in lines if abs(k[0] - y) <= 3 and k[1] == side), (y, side))
        lines.setdefault(key, []).append((x, t))
    L = sorted((k[0], k[1], " ".join(t for _, t in sorted(v))) for k, v in lines.items())
    ys = sorted({y for y, _, _ in L})
    left = [(y, t) for y, s, t in L if s == 0]
    right = [(y, t) for y, s, t in L if s == 1]
    if len(left) < 3 or len(right) < 3:
        continue
    # пара = левая строка + правые строки до следующей левой строки
    for i, (y, t) in enumerate(left):
        ny = left[i + 1][0] if i + 1 < len(left) else 1e9
        kt = " ".join(rt for ry, rt in right if y - 4 <= ry < ny - 4)
        if kt:
            pairs.append((kt.strip(), t.strip(), pno + 1))
with open(sys.argv[2], "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f, delimiter="\t"); w.writerow(["kt", "ru", "page"]); w.writerows(pairs)
print(len(pairs))
