"""Книги kirimakademiyasi (sources/kirimakademiyasi/pdf): текстовый слой или скан, язык по признакам КТ.
Пишет classify.tsv: файл, страниц, знаков/стр, доля кириллицы, доля КТ-сочетаний (къ гъ нъ дж), вид (text/scan/mixed).
Заодно nolink.txt — книги из sel.json, которых нет в pdf/."""
import json, re, sys
from pathlib import Path
import fitz
D = Path(__file__).resolve().parents[1] / "sources/kirimakademiyasi"
rows = []
for f in sorted((D / "pdf").glob("*.pdf")):
    try:
        doc = fitz.open(f)
    except Exception as e:
        rows.append((f.name, 0, 0, 0, 0, "err")); continue
    n = doc.page_count
    idx = range(0, n, max(1, n // 12))
    txt = "".join(doc[i].get_text() for i in idx)
    per = len(txt) / max(1, len(idx))
    cyr = len(re.findall(r"[а-яёА-ЯЁ]", txt)); lat = len(re.findall(r"[a-zA-Z]", txt))
    words = re.findall(r"[а-яё]+", txt.lower())
    kt = sum(1 for w in words if re.search(r"къ|гъ|нъ|дж|ö|ü", w)) / max(1, len(words))
    kind = "text" if per > 500 else ("scan" if per < 50 else "mixed")
    rows.append((f.name, n, round(per), round(cyr / max(1, cyr + lat), 2), round(kt, 3), kind))
(D / "classify.tsv").write_text("файл\tстр\tзнаков_стр\tкир\tкт\tвид\n" + "".join("\t".join(map(str, r)) + "\n" for r in rows), encoding="utf-8")
have = {r[0][3:-4] for r in rows}
sel = [u.rstrip("/").rsplit("/", 1)[1] for u in json.load(open(D / "sel.json", encoding="utf-8"))]
(D / "nolink.txt").write_text("\n".join(s for s in sel if s not in have) + "\n", encoding="utf-8")
from collections import Counter
print(Counter(r[5] for r in rows), "| КТ-текст (kt>0.03, text):", sum(1 for r in rows if r[5] == "text" and r[4] > 0.03),
      "| без ссылки:", sum(1 for s in sel if s not in have))
