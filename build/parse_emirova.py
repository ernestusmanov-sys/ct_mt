"""
Эмирова, учебный фразеологический словарь (распознан ocr_halves_rot.py) → пары оборотов РУ ↔ КТ.
Статья: «РУССКИЙ ОБОРОТ заглавными [помета]. Толкование. – КЪЫРЫМТАТАР ОБОРОТЫ. Лакъ. □ пример».
  python -X utf8 build/parse_emirova.py sources/text/3462_emirova_rot.txt sources/parsed/emirova_frazeo.tsv
"""
import csv, re, sys

LAT = str.maketrans("ABCEHKMOPTXYaceopxy", "АВСЕНКМОРТХУасеорху")
t = open(sys.argv[1], encoding="utf-8").read()
t = re.sub(r"[-‐¬]\s*\n\s*", "", t)            # переносы (в заглавных тоже: ЭКЕ-/НИНИ)
t = re.sub(r"\s*\n\s*", " ", t)
UP = r"[А-ЯЁA-Z][А-ЯЁA-Z]+"
RUN = rf"{UP}(?:[\s,]+(?:\[[^\]]*\]|\([^)]*\)|{UP}|-))*"
clean = lambda s: re.sub(r"\s+", " ", re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", s.translate(LAT))).strip(" ,-").lower()
# все заглавные обороты; перед КТ-оборотом стоит тире, перед русским — нет
runs = []
for m in re.finditer(RUN, t):
    words = re.findall(UP, m[0])
    if len(words) < 2 and len(words[0]) < 4:
        continue
    is_kt = bool(re.search(r"[-—–]\s*$", t[max(0, m.start() - 3):m.start()]))
    runs.append((is_kt, m[0]))
pairs = []
for i, (is_kt, ru) in enumerate(runs):
    if is_kt:
        continue
    nxt = runs[i + 1] if i + 1 < len(runs) else None
    if nxt and nxt[0]:
        r, k = clean(ru), clean(nxt[1])
        if r and k and r != k and re.search("[а-я]", k):
            pairs.append((k[0].upper() + k[1:], r[0].upper() + r[1:]))
with open(sys.argv[2], "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f, delimiter="\t"); w.writerow(["kt", "ru"]); w.writerows(dict.fromkeys(pairs))
print(len(set(pairs)))
