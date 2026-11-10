"""
Словари с текстовым слоем, где роль текста видна по шрифту:
  жирный  — язык статьи (заглавное слово, примеры с «~»),
  обычный — перевод,
  курсив  — пометы (гл. имя от, ср., понуд. от, разг. …).
Статья начинается со строки, которая стоит в начале колонки (без отступа) и открывается жирным.

Выход TSV: kt, ru, kind (head | example), page. «~» раскрывается заглавным словом:
  КТ: «~» → слово, «~си» → слово+си;  РУ с косой чертой «холост/ой»: «~ая» → холост+ая, «~» → холостой.
Ссылочные жирные слова после «ср./см./от» — не примеры, пропускаются. У перевода берётся
первый вариант до «;» и до «|» (дальше украинский).

  python build/parse_dict_fonts.py <pdf> <выход.tsv> <src: kt|ru> <стр_с> <стр_по>
"""
import csv
import re
import sys

import pymupdf

pdf, out, src, p_from, p_to = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
REF = re.compile(r"(ср|см|от|т\.\s*ж|то же|понуд|страд|возвр|взаимн|гл\.\s*имя от|мн\.\s*от)\.?\s*$", re.I)
NUM = re.compile(r"^\s*(\d+[.)]|[IVX]+\.|[а-я]\))\s*")


def role(span):
    f = span["font"].lower()
    if span["flags"] & 16 or "bold" in f:
        return "B"
    if span["flags"] & 2 or "italic" in f:
        return "I"
    return "R"


def entries(doc):
    for pno in range(p_from - 1, min(p_to, len(doc))):
        page = doc[pno]
        mid = page.rect.width / 2
        lines = []
        for b in page.get_text("dict")["blocks"]:
            for ln in b.get("lines", []):
                sp = [s for s in ln["spans"] if s["text"].strip()]
                if not sp:
                    continue
                txt = "".join(s["text"] for s in sp).strip()
                if re.fullmatch(r"[-\s\d]+", txt) or max(s["size"] for s in sp) > 13:  # колонтитул, номер стр.
                    continue
                x = ln["bbox"][0]
                lines.append((0 if x < mid else 1, ln["bbox"][1], x, sp))
        lines.sort(key=lambda t: (t[0], t[1]))
        colmin = {c: min(x for cc, _, x, _ in lines if cc == c) for c in {l[0] for l in lines}}
        for col, y, x, sp in lines:
            start = x <= colmin[col] + 3 and role(sp[0]) == "B"
            yield pno + 1, start, [(role(s), s["text"]) for s in sp]  # \xad в конце строки = перенос, снимаем позже


def segments(parts):
    segs = []
    for r, t in parts:
        if segs and segs[-1][0] == r:
            segs[-1][1] += t
        else:
            segs.append([r, t])
    out = []
    for r, t in segs:
        t = re.sub(r"[\x00-\x1f\xad]", "", t)
        t = re.sub(r"\s+", " ", t).strip()
        if not t:
            continue
        if out and out[-1][0] == r:  # пробел между строками больше не рвёт кусок одного шрифта
            out[-1] = (r, out[-1][1] + " " + t)
        else:
            out.append((r, t))
    # «~» обычным шрифтом в конце перевода относится к следующему жирному примеру: «незакетсиз; ~» + «поступок»
    for i in range(len(out) - 1):
        r, t = out[i]
        m = re.search(r"\s*(~[А-Яа-яЁё]*)$", t)
        if r != "B" and m and out[i + 1][0] == "B":
            out[i] = (r, t[:m.start()].strip())
            out[i + 1] = ("B", m.group(1) + " " + out[i + 1][1])
    return [(r, t) for r, t in out if t]


def first_tr(t):
    t = t.split("|")[0]
    t = NUM.sub("", t)
    t = re.split(r";|\s\d+[.)]\s", t)[0]
    t = re.sub(r"\([^)]*\)", "", t)
    return re.sub(r"\s+", " ", t).strip(" ,.:;")


def head_forms(h):
    h = NUM.sub("", h).strip(" ,;:")
    h = re.sub(r"\s*\([^)]*\)", "", h)  # (ги), (-ны)
    h = re.sub(r"\d+$", "", h).strip()  # омонимы: акъ1
    if "/" in h:
        stem, end = h.split("/", 1)
        return stem, stem + end
    return h, h


def expand(t, stem, full):
    t = re.sub(r"~(?=[А-Яа-яЁёъь])", lambda m: stem, t)  # функция: в слове может быть «\»
    return t.replace("~", full)


rows = []
doc = pymupdf.open(pdf)
cur, page = [], 0


def flush():
    if not cur:
        return
    segs = segments(cur)
    if not segs or segs[0][0] != "B":
        return
    stem, full = head_forms(segs[0][1])
    if not full or len(full) > 40:
        return
    for i, (r, t) in enumerate(segs):
        if r != "B":
            continue
        prev = segs[i - 1][1] if i else ""
        if i and REF.search(prev):
            continue
        tr = next((tt for rr, tt in segs[i + 1:i + 3] if rr == "R"), None)
        if not tr or (i + 1 < len(segs) and segs[i + 1][0] == "B"):
            continue
        s = expand(NUM.sub("", t), stem, full).strip(" ,;:.")
        s = re.sub(r"\s*\([^)]*\)", "", s).strip()
        tgt = first_tr(tr)
        if not s or not tgt or re.fullmatch(r"[IVX\d.\s]+", s):
            continue
        kind = "head" if i == 0 else "example"
        kt, ru = (s, tgt) if src == "kt" else (tgt, s)
        if any(BAD.search(x) for x in (kt, ru)):
            continue
        rows.append((kt, ru, kind, page))


# мусор текстового слоя: «~» не раскрылась, р а з р я д к а, латиница/цифры, обрывки с дефиса
BAD = re.compile(r"~|(?:^|\s)(?:\w\s){3,}|[A-Za-z|\d]|^[-–]|\s[-–]$|^\w$")


HYPH = "\x03\x19\xad-"  # знаки переноса в конце строки (в этих PDF — служебные \x03 и \x19)
for pno, start, parts in entries(doc):
    if start:
        flush()
        cur, page = [], pno
    parts = [(r, t.replace("\x03", "").replace("\x19", "") if i < len(parts) - 1 else t) for i, (r, t) in enumerate(parts)]
    r, t = parts[-1]
    t = t.rstrip(" \t")
    if t and t[-1] in HYPH:
        parts[-1] = (r, t[:-1])  # слово продолжится на следующей строке — без пробела
    else:
        parts[-1] = (r, t + " ")
    cur.extend(parts)
flush()

with open(out, "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(["kt", "ru", "kind", "page"])
    w.writerows(rows)
print(len(rows), "пар;", sum(r[2] == "example" for r in rows), "примеров →", out)
