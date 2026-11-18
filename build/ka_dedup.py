"""Какие книги kirimakademiyasi уже есть у нас: сравнение названий с файлами Ана Юрт, sources/text,
книгами корпуса ct_morph и словарями phase0. Нормализация: кириллица→латиница, только слова ≥4 букв.
Пишет dedup.tsv: категория, файл, название, лучшее совпадение, доля общих слов."""
import re, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]
TR = dict(zip("абвгдеёжзийклмнопрстуфхцчшщъыьэюяәҳ", "abvgdeejziiklmnoprstufhcchs'y'euaah"))
SUB = [("ı", "i"), ("ş", "sh"), ("ç", "ch"), ("ğ", "g"), ("ñ", "n"), ("ö", "o"), ("ü", "u"), ("â", "a"), ("q", "k"),
       ("dzh", "j"), ("dj", "j"), ("kh", "h"), ("x", "h"), ("sh", "s"), ("ch", "c"), ("w", "v")]
def norm(s):
    s = "".join(TR.get(c, c) for c in s.lower())
    for a, b in SUB: s = s.replace(a, b)
    s = re.sub(r"(.)\1", r"\1", s)
    return {w for w in re.findall(r"[a-z]{4,}", s) if w not in {"slovar", "lugat", "lugati", "izdanie", "tom", "chast", "pdf", "txt"}}
roots = [R / "sources/anayurt", R / "sources/text", Path("D:/Claude/ct_morph/data/raw/books"), Path("D:/новая темка/phase0/parsed")]
have = []
for r in roots:
    for f in r.rglob("*"):
        if f.is_file() and f.suffix.lower() in {".pdf", ".txt", ".json", ".djvu", ".doc", ".docx"}:
            have.append((f, norm(f.stem)))
rows = []
for l in (R / "sources/kirimakademiyasi/sorted.tsv").read_text(encoding="utf-8").splitlines()[1:]:
    cat, fn, name, kind = l.split("\t")
    a = norm(re.sub(r"\d{4}", "", name))
    best, sc = None, 0.0
    for f, b in have:
        if not b: continue
        s = len(a & b) / max(1, min(len(a), len(b)))
        if s > sc: best, sc = f, s
    rows.append((cat, fn, name, str(best.relative_to(best.anchor)) if best else "", round(sc, 2)))
(R / "sources/kirimakademiyasi/dedup.tsv").write_text("категория\tфайл\tназвание\tсовпадение\tдоля\n" +
    "".join("\t".join(map(str, r)) + "\n" for r in rows), encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")
for r in rows:
    if r[4] >= 0.5: print(r[4], r[0][:6], r[2][:70], "<=>", r[3][-80:])
