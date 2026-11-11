"""
Скан-разворот, где половины могут быть перевёрнуты (Эмирова 3462) → текст.
Каждая половина распознаётся как есть и повёрнутой на 180°, берётся вариант с большей уверенностью.
  python -X utf8 build/ocr_halves_rot.py <pdf> <out.txt>
"""
import csv, os, subprocess, sys, tempfile
import numpy as np, pymupdf

T = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
TD = "D:/Claude/ct_morph/data/raw/tessdata"
tmp = tempfile.mkdtemp()


def ocr(arr):
    png = os.path.join(tmp, "h.png")
    a = np.ascontiguousarray(arr)
    pymupdf.Pixmap(pymupdf.csGRAY, a.shape[1], a.shape[0], a.tobytes(), False).save(png)
    out = subprocess.run([T, png, "-", "--tessdata-dir", TD, "-l", "rus+tat", "--psm", "4", "-c",
                          "tessedit_create_tsv=1"], capture_output=True, text=True, encoding="utf-8").stdout
    rows = [r for r in csv.DictReader(out.splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE)
            if r.get("level") == "5" and r["text"].strip()]
    conf = np.mean([float(r["conf"]) for r in rows]) if rows else 0
    lines = {}
    for r in rows:
        lines.setdefault((int(r["block_num"]), int(r["par_num"]), int(r["line_num"])), []).append(r["text"])
    return conf, "\n".join(" ".join(v) for k, v in sorted(lines.items()))


doc = pymupdf.open(sys.argv[1])
def orient(page):
    """Поворот (0..3 четверти), при котором текст читается лучше всего — по грубому рендеру."""
    pix = page.get_pixmap(dpi=120, colorspace=pymupdf.csGRAY)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    h = img[:, img.shape[1] // 4: 3 * img.shape[1] // 4] if False else img
    return max(range(4), key=lambda r: ocr(np.rot90(h, r))[0])


with open(sys.argv[2], "w", encoding="utf-8") as fo:
    rng = range(int(sys.argv[3]) - 1, int(sys.argv[4])) if len(sys.argv) > 4 else range(len(doc))
    rot = None
    for pno in rng:
        page = doc[pno]
        if rot is None or pno % 10 == 0:
            rot = orient(page)
        pix = page.get_pixmap(dpi=300, colorspace=pymupdf.csGRAY)
        img = np.rot90(np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width), rot)
        H, W = img.shape
        halves = [img[:, :W // 2], img[:, W // 2:]] if W > H else [img]
        outs = []
        for h in halves:
            c0, t0 = ocr(h)
            if c0 < 65:  # страница могла быть повёрнута иначе, чем соседние
                alt = max((ocr(np.rot90(h, r)) for r in (1, 2, 3)), key=lambda ct: ct[0])
                if alt[0] > c0:
                    c0, t0 = alt
            outs.append(t0)
        fo.write("\n\n".join(outs) + "\n\n")
        print(pno + 1, rot, flush=True)
