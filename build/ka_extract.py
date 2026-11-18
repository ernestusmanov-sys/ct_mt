"""Книги kirimakademiyasi → корпус ct_morph.

Порядок: 01 учебники, 02 словари, затем 03 худлит КТ, 05 фольклор, 06 филология, 07 история, 08 искусство, 04, 09, 10.
Пропуск: книги, уже обработанные в другом месте (DUP — сверено по числу страниц с файлами Ана Юрт), и книги без
крымскотатарского текста (по названию не «кт» и доля КТ-сочетаний < 0.02).
Текстовый слой годен (кириллица ≥ 0.7, ≥ 300 знаков/стр) → sources/text/ka_<slug>.txt (берёт build/corpus.py, CT_TEXT).
Иначе (скан, смешанный, битая кодировка) → в список sources/text/scans_ka.txt для build/ocr_queue2.sh
(Tesseract → ct_morph/data/raw/books/tess/<имя>.txt).
"""
import re
import sys
from pathlib import Path

import pymupdf

R = Path(__file__).resolve().parents[1]
KA = R / "sources/kirimakademiyasi"
OUT = R / "sources/text"
ORDER = ["01", "02", "03", "05", "06", "07", "08", "04", "09", "10"]
DUP = {   # уже обработаны (номер Ана Юрт) — сверено по числу страниц
    "ka_alieva-la-kirimtatar-tili-usulshinasligi-istilalarinin-izaat-lugati-1999.pdf": "4429",
    "ka_kurkchi-uo-kirimtatar-tilinde-karshiliklari-ile-grammatika-terminleri-lugati-2008.pdf": "4450",
    "ka_bekirova-vi-kaybullaev-she-ve-dig-kirimtatar-tilinin-resimli-lugati-1992.pdf": "3582",
    "ka_abu-bakr-kalandar-rumi-kalandar-name-izbrannoe-2017.pdf": "3300",
    "ka_elmaz-bakhshish-efkyarli-darechik-balalar-ichyun-masal-2017.pdf": "4745",
    "ka_bakharevich-z-odabash-kh-krimskotatarskie-detskie-pesni-1926.pdf": "5020",
    "ka_shefika-abduramanova-geroy-voyni-i-geniy-tantsa-2019.pdf": "3722",
    "ka_emil-amit-alaya-chalma-povest-1976.pdf": "4872",
}


def main():
    lang = {}
    for line in (KA / "candidates_cyr.tsv").read_text(encoding="utf-8").splitlines()[1:]:
        lg, _, url = line.split("\t")
        lang[url.rstrip("/").rsplit("/", 1)[1]] = lg
    rows = [l.split("\t") for l in (KA / "sorted.tsv").read_text(encoding="utf-8").splitlines()[1:]]
    rows.sort(key=lambda r: ORDER.index(r[0][:2]))
    text, scans, skip = [], [], []
    for cat, fn, name, kind in rows:
        if fn in DUP:
            skip.append((fn, f"дубль Ана Юрт {DUP[fn]}"))
            continue
        pdf = KA / "pdf" / cat / fn
        doc = pymupdf.open(pdf)
        t = "\n".join(p.get_text() for p in doc)
        cyr = len(re.findall(r"[а-яёА-ЯЁ]", t))
        letters = len(re.findall(r"[^\W\d_]", t))
        words = re.findall(r"[а-яё]+", t.lower())
        kt = sum(1 for w in words if re.search(r"къ|гъ|нъ|дж", w)) / max(1, len(words))
        slug = fn[3:-4]
        lg = lang.get(slug) or lang.get(slug.rsplit("_", 1)[0], "?")
        good = letters and cyr / letters >= 0.7 and len(t) / max(1, doc.page_count) >= 300
        if good and kt < 0.02 and lg != "кт":
            skip.append((fn, f"без КТ-текста (кт {kt:.3f})"))
            continue
        if good:
            (OUT / (fn[:-4] + ".txt")).write_text(t, encoding="utf-8")
            text.append((cat, fn, len(words), round(kt, 3)))
        else:
            scans.append((cat, str(pdf).replace("/", "\\")))
    (OUT / "scans_ka.txt").write_text("".join(p + "\n" for _, p in scans), encoding="utf-8")
    (KA / "extract_report.tsv").write_text(
        "".join(f"text\t{c}\t{f}\t{w}\t{k}\n" for c, f, w, k in text)
        + "".join(f"ocr\t{c}\t{Path(p).name}\n" for c, p in scans)
        + "".join(f"skip\t\t{f}\t{why}\n" for f, why in skip), encoding="utf-8")
    from collections import Counter
    print("текст:", len(text), dict(Counter(c[:2] for c, *_ in text)), "слов", sum(w for _, _, w, _ in text))
    print("в OCR:", len(scans), dict(Counter(c[:2] for c, _ in scans)))
    print("пропуск:", len(skip), dict(Counter(w.split()[0] for _, w in skip)))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
