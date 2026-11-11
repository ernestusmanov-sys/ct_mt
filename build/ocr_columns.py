"""
Скан разговорника в колонках (РУ | КТ) → пары по строкам.

Tesseract в режиме TSV даёт строки с координатами; на каждой полосе (половина разворота или страница)
строки делятся на колонки по левому краю, колонки — на РУ и КТ (по узнаваемости слов ct_morph/pymorphy3),
строки РУ и КТ сводятся по высоте. Строки без пары — продолжение предыдущей записи своей колонки.

  python -X utf8 build/ocr_columns.py <pdf> <out.tsv> [p_from p_to]
"""
import csv, os, re, subprocess, sys, tempfile
from pathlib import Path
import pymupdf, pymorphy3

sys.path.insert(0, "D:/Claude/ct_morph")
from ct_morph.analyzer import default  # noqa: E402

T = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
TD = "D:/Claude/ct_morph/data/raw/tessdata"
AN, MORPH = default(), pymorphy3.MorphAnalyzer()
WORD = re.compile(r"[А-Яа-яЁё]+")
KT_MARK = re.compile(r"къ|гъ|нъ|дж|[ыо]м[ыу]з|лар|лер|ымыз|ине|ини|ö|ü|ç|ğ|ñ", re.I)


def lines_of(png):
    out = subprocess.run([T, png, "-", "--tessdata-dir", TD, "-l", "rus+tat", "--psm", "6", "-c", "tessedit_create_tsv=1"],
                         capture_output=True, text=True, encoding="utf-8").stdout
    ls = {}
    for row in csv.DictReader(out.splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE):
        if row["level"] != "5" or not row["text"].strip() or float(row["conf"]) < 20:
            continue
        k = (row["block_num"], row["par_num"], row["line_num"])
        x, y, w, h = (int(row[c]) for c in ("left", "top", "width", "height"))
        l = ls.setdefault(k, {"x": x, "y": y, "x2": x + w, "y2": y + h, "w": []})
        l["x"], l["y"] = min(l["x"], x), min(l["y"], y)
        l["x2"], l["y2"] = max(l["x2"], x + w), max(l["y2"], y + h)
        l["w"].append(row["text"])
    res = [dict(l, t=" ".join(l["w"])) for l in ls.values()]
    # tesseract порой склеивает соседние колонки в одну строку — режем по большим пробелам не будем, а
    # отбрасываем слишком широкие строки (их мало)
    return res


def is_kt(text):
    ws = [w.lower() for w in WORD.findall(text)]
    if not ws:
        return 0.5
    kt = sum(bool((a := AN.analyze(w, 1)) and a[0].lemma and not a[0].notes) for w in ws)
    ru = sum(MORPH.word_is_known(w) and not KT_MARK.search(w) for w in ws)
    return (kt + 0.5) / (kt + ru + 1)


def columns(ls, width):
    """Разбить строки на колонки по левому краю: края, между которыми разрыв > 12% ширины."""
    xs = sorted(l["x"] for l in ls)
    starts, prev = [], None
    for x in xs:
        if prev is None or x - prev > 0.12 * width:
            starts.append(x)
        prev = x
    # колонка = все строки, левый край которых ≥ начала колонки и < начала следующей
    cols = [[] for _ in starts]
    for l in ls:
        i = max(j for j, s in enumerate(starts) if l["x"] >= s - 1)
        cols[i].append(l)
    return [sorted(c, key=lambda l: l["y"]) for c in cols if len(c) >= 3]


def pair(ru, kt):
    """Свести строки двух колонок по высоте: монотонное выравнивание (DP) с поправкой на перекос скана."""
    if not ru or not kt:
        return []
    h = sorted(l["y2"] - l["y"] for l in ru + kt)[len(ru + kt) // 2] or 30
    # перекос: dy(y) ≈ a + b*y по ближайшим соседям
    pts = []
    for r in ru:
        k = min(kt, key=lambda k: abs(k["y"] - r["y"]))
        if abs(k["y"] - r["y"]) < 1.5 * h:
            pts.append((r["y"], k["y"] - r["y"]))
    if len(pts) >= 4:
        import numpy as np
        b_, a_ = np.polyfit([p[0] for p in pts], [p[1] for p in pts], 1)
    else:
        a_, b_ = (sorted(p[1] for p in pts)[len(pts) // 2] if pts else 0), 0
    off = lambda y: a_ + b_ * y
    n, m, SKIP = len(ru), len(kt), 0.8
    INF = float("inf")
    D = [[INF] * (m + 1) for _ in range(n + 1)]
    B = [[None] * (m + 1) for _ in range(n + 1)]
    D[0][0] = 0
    for i in range(n + 1):
        for j in range(m + 1):
            if D[i][j] == INF:
                continue
            if i < n and j < m:
                c = D[i][j] + min(3, abs(kt[j]["y"] - ru[i]["y"] - off(ru[i]["y"])) / h)
                if c < D[i + 1][j + 1]:
                    D[i + 1][j + 1], B[i + 1][j + 1] = c, "m"
            if i < n and D[i][j] + SKIP < D[i + 1][j]:
                D[i + 1][j], B[i + 1][j] = D[i][j] + SKIP, "r"
            if j < m and D[i][j] + SKIP < D[i][j + 1]:
                D[i][j + 1], B[i][j + 1] = D[i][j] + SKIP, "k"
    ops, i, j = [], n, m
    while i or j:
        op = B[i][j]
        ops.append((op, i - 1, j - 1))
        i, j = (i - 1, j - 1) if op == "m" else (i - 1, j) if op == "r" else (i, j - 1)
    entries = []
    for op, i, j in reversed(ops):
        if op == "m":
            entries.append([ru[i]["t"], kt[j]["t"]])
        elif entries:  # строка без пары — продолжение предыдущей записи
            entries[-1][0 if op == "r" else 1] += " " + (ru[i]["t"] if op == "r" else kt[j]["t"])
    return [tuple(e) for e in entries]


EDGE = re.compile(r"^(?:[^А-Яа-яЁё(«\"….]+\s+|[A-Za-zЁЕЛРЬБЪ|]\s+)+|\s+(?:[^А-Яа-яЁё).!?»…]+|[A-Za-z|=>;:]+)$")


def fix_hyph(s):
    s = re.sub(r"(\w)[-¬] +(\w)", r"\1\2", s).strip()
    for _ in range(3):
        s = EDGE.sub("", s).strip()
    return s


def join_wrapped(ps):
    """Запись, перенесённая на несколько строк в обеих колонках, — склеить."""
    out = []
    for r, k in ps:
        if out:
            pr, pk = out[-1]
            hy = pr.rstrip().endswith("-") or pk.rstrip().endswith("-")
            cont = (r[:1].islower() and k[:1].islower() and pr[:1].isupper() and pk[:1].isupper()
                    and not re.search(r"[.?!…:»)]$", pr.strip()) )
            if hy or cont:
                out[-1] = (pr + " " + r, pk + " " + k)
                continue
        out.append((r, k))
    return out


def ink_columns(img, x0, x1):
    """Колонки текста на полосе [x0, x1) по вертикальной проекции тёмных пикселей."""
    import numpy as np
    a = img[:, x0:x1]
    H = a.shape[0]
    band = a[int(H * 0.05):int(H * 0.93)]
    prof = (band < 110).mean(axis=0)
    k = max(3, (x1 - x0) // 150)
    prof = np.convolve(prof, np.ones(k) / k, mode="same")
    ink = prof > 0.008
    segs, i, n = [], 0, len(ink)
    while i < n:
        if ink[i]:
            j = i
            while j < n and ink[j]:
                j += 1
            segs.append([i, j])
            i = j
        else:
            i += 1
    # слить сегменты с узкими промежутками (пробелы между словами)
    gap = 0.025 * (x1 - x0)
    merged = []
    for s_ in segs:
        if merged and s_[0] - merged[-1][1] < gap:
            merged[-1][1] = s_[1]
        else:
            merged.append(s_)
    return [(x0 + a_, x0 + b_) for a_, b_ in merged if b_ - a_ > 0.12 * (x1 - x0)]


def ocr_lines(img, xa, xb, tmp):
    import numpy as np
    png = os.path.join(tmp, "c.png")
    crop = np.ascontiguousarray(img[:, max(0, xa - 15):xb + 15])
    pymupdf.Pixmap(pymupdf.csGRAY, crop.shape[1], crop.shape[0], crop.tobytes(), False).save(png)
    ls = lines_of(png)
    return sorted(ls, key=lambda l: l["y"])


def main():
    import numpy as np
    pdf, out = sys.argv[1], sys.argv[2]
    doc = pymupdf.open(pdf)
    a, b = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (1, len(doc))
    tmp = tempfile.mkdtemp()
    pairs = []
    for pno in range(a - 1, b):
        page = doc[pno]
        dpi = int(min(600, max(300, 3000 * 72 / page.rect.width)))  # мелкие страницы — крупнее
        pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
        W = pix.width
        cols_all = ink_columns(img, 0, W)
        # 2 колонки — страница (РУ | КТ); 4 — разворот; иначе пробуем половины
        if len(cols_all) in (2, 4):
            groups = [cols_all[i:i + 2] for i in range(0, len(cols_all), 2)]
        else:
            groups = [ink_columns(img, 0, W // 2), ink_columns(img, W // 2, W)]
        for cols in groups:
            if len(cols) < 2:
                continue
            cl = [ocr_lines(img, xa, xb, tmp) for xa, xb in cols]
            cl = [c for c in cl if len(c) >= 2]
            if len(cl) < 2:
                continue
            scored = sorted(cl, key=lambda c: is_kt(" ".join(l["t"] for l in c)))
            ru, kt = scored[0], scored[-1]
            for r, k in join_wrapped(pair(ru, kt)):
                r, k = fix_hyph(r), fix_hyph(k)
                if WORD.search(r) and WORD.search(k):
                    pairs.append((k, r, pno + 1))
        print(f"стр {pno + 1}: всего пар {len(pairs)}", flush=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="	")
        w.writerow(["kt", "ru", "page"])
        w.writerows(pairs)


if __name__ == "__main__":
    main()
