"""
Текст книги (PDF с текстовым слоем или результат OCR .txt) → чистый текст по абзацам для выравнивания:
склейка переносов (кель-\nгенде → кельгенде), строки книги в абзацы, без номеров страниц, колонтитулов и маркеров
сносок (Петровичнинъ1 → Петровичнинъ).

  python build/lit_text.py sources/anayurt/books/4417_….pdf sources/lit/kt/lermontov_geroy.txt [--pages 5-186]
"""
import argparse
import re

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("out")
ap.add_argument("--pages", help="диапазон страниц PDF, с 1: 5-186")
a = ap.parse_args()

if a.src.lower().endswith(".pdf"):
    import pymupdf
    d = pymupdf.open(a.src)
    lo, hi = (int(x) for x in a.pages.split("-")) if a.pages else (1, len(d))
    pages = [d[i].get_text() for i in range(lo - 1, min(hi, len(d)))]
else:
    pages = re.split(r"\f|\n(?=-{0,2}\s*\d{1,3}\s*\n)", open(a.src, encoding="utf-8", errors="replace").read())

lines = []
for p in pages:
    for ln in p.split("\n"):
        s = ln.strip()
        if re.fullmatch(r"[-–—\s\d•*=_|.]*", s):          # номер страницы, мусор OCR
            lines.append("")
            continue
        lines.append(s)

text = "\n".join(lines)
text = re.sub(r"([а-яёъьa-z])[-‐­]\s*\n\s*([а-яёъьa-z])", r"\1\2", text)   # перенос
text = re.sub(r"(?<=[а-яёъь])\d{1,2}(?=[\s,.;:!?—])", "", text)            # маркер сноски
# новая строка, начинающаяся с тире или после конца предложения с заглавной — новый абзац
text = re.sub(r"\n(?=\s*[—–-]\s)", "\n\n", text)
text = re.sub(r"(?<=[.!?…»”])\n(?=[А-ЯЁ])", "\n\n", text)
paras = [re.sub(r"\s*\n\s*", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
paras = [re.sub(r"\s{2,}", " ", p) for p in paras if len(p) > 1]
open(a.out, "w", encoding="utf-8", newline="\n").write("\n\n".join(paras) + "\n")
print(a.out, "абзацев", len(paras), "знаков", sum(map(len, paras)))
