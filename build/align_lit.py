"""
Выравнивание художественного перевода КТ ↔ русский оригинал по предложениям (для пар обучения ct_mt).

Предложения обеих сторон → динамика по полосе вокруг диагонали; шаги 1-1, 1-2, 2-1, 2-2, 1-0, 0-1.
Оценка пары = совпадения по словарю ct_morph (лемма КТ анализатором → переводы kt2ru → леммы pymorphy) +
совпадение имён/чисел + штраф за несоответствие длины (Гейл–Чёрч по знакам). Пропуски (0-1, 1-0) — с штрафом:
в переводах выпадают и добавляются куски, обложка/выходные данные не выравниваются.

  python build/align_lit.py sources/lit/kt/X.txt sources/lit/ru/X.txt sources/lit/pairs/X.tsv
  → TSV: kt, ru, score, lex (доля слов с словарным соответствием), kt_idx, ru_idx
"""
import math
import re
import sys

sys.path.insert(0, "D:/Claude/ct_morph")
import pymorphy3  # noqa: E402

from ct_morph.analyzer import analyze  # noqa: E402

KT_PATH, RU_PATH, OUT = sys.argv[1:4]
BAND = int(sys.argv[4]) if len(sys.argv) > 4 else 400

morph = pymorphy3.MorphAnalyzer()
import json  # noqa: E402

D = json.load(open("D:/Claude/ct_morph/data/dict.json", encoding="utf-8"))["kt2ru"]

SENT_END = re.compile(r"(?<=[.!?…])[»”\"]?\s+(?=[—–-]?\s*[«„\"]?[А-ЯЁ])")


def sentences(path):
    out = []
    for p in open(path, encoding="utf-8").read().split("\n\n"):
        p = p.strip()
        if p.startswith("## "):
            continue
        for s in SENT_END.split(p):
            s = re.sub(r"\s+", " ", s).strip()   # и невидимые разрывы строк из OCR
            if len(s) >= 2:
                out.append(s)
    return out


ru_cache, kt_cache = {}, {}


def ru_lemmas(s):
    out = set()
    for w in re.findall(r"[а-яё]+", s.lower()):
        if w not in ru_cache:
            ru_cache[w] = morph.parse(w)[0].normal_form
        out.add(ru_cache[w])
    return out


def kt_trans(s):
    """Множество русских лемм — переводов слов предложения КТ, и число слов, у которых перевод есть."""
    sets = []
    for w in re.findall(r"[а-яёъь]+", s.lower()):
        if len(w) < 3:
            continue
        if w not in kt_cache:
            lem = analyze(w)[0].lemma or w
            tr = set()
            for g in D.get(lem, [])[:4]:
                for x in re.findall(r"[а-яё]{3,}", g.lower()):
                    if x not in ru_cache:
                        ru_cache[x] = morph.parse(x)[0].normal_form
                    tr.add(ru_cache[x])
            kt_cache[w] = tr
        if kt_cache[w]:
            sets.append(kt_cache[w])
    return sets


def names(s):
    return {w.lower()[:4] for w in re.findall(r"(?<![.!?]\s)(?<!^)\b[А-ЯЁ][а-яё]{2,}", s)} | set(re.findall(r"\d+", s))


kt = sentences(KT_PATH)
ru = sentences(RU_PATH)
KT = [(len(s), kt_trans(s), names(s)) for s in kt]
RU = [(len(s), ru_lemmas(s), names(s)) for s in ru]
ratio = sum(len(s) for s in kt) / max(1, sum(len(s) for s in ru))
print(f"КТ предложений {len(kt)}, РУ {len(ru)}, отношение длины {ratio:.2f}", flush=True)


def merge(items, i, k):
    ln = sum(items[x][0] for x in range(i, i + k))
    a = [z for x in range(i, i + k) for z in (items[x][1] if isinstance(items[x][1], list) else [items[x][1]])]
    nm = set().union(*(items[x][2] for x in range(i, i + k)))
    return ln, a, nm


def score(i, a, j, b):
    kl, ksets, kn = merge(KT, i, a)
    rl, rsets, rn = merge(RU, j, b)
    rlem = set().union(*rsets) if rsets else set()
    hit = sum(1 for t in ksets if t & rlem)
    lex = hit / max(1, len(ksets))
    nm = len(kn & rn)
    d = (kl - rl * ratio) / math.sqrt(max(1.0, (kl + rl * ratio) / 2) * 6.8)   # Гейл–Чёрч
    return 2.5 * lex + 0.8 * min(nm, 3) - 0.5 * d * d - (0.3 if (a, b) != (1, 1) else 0), lex


SKIP = -0.6
n, m = len(kt), len(ru)
NEG = -1e9
best = {(0, 0): (0.0, None, 0)}
for i in range(n + 1):
    c = i * m / max(1, n)
    for j in range(max(0, int(c - BAND)), min(m, int(c + BAND)) + 1):
        if (i, j) == (0, 0):
            continue
        cand = (NEG, None, 0)
        for a, b in ((1, 1), (1, 2), (2, 1), (2, 2), (1, 0), (0, 1)):
            pi, pj = i - a, j - b
            if pi < 0 or pj < 0 or (pi, pj) not in best:
                continue
            if a and b:
                s, lx = score(pi, a, pj, b)
            else:
                s, lx = SKIP, 0
            v = best[(pi, pj)][0] + s
            if v > cand[0]:
                cand = (v, (pi, pj, a, b, s), lx)
        if cand[1]:
            best[(i, j)] = cand
    if i % 500 == 0:
        print("…", i, "/", n, flush=True)

end = (n, m) if (n, m) in best else max((k for k in best if k[0] == n), key=lambda k: best[k][0])
pairs = []
cur = end
while cur != (0, 0) and best[cur][1]:
    pi, pj, a, b, s = best[cur][1]
    if a and b:
        pairs.append((" ".join(kt[pi:pi + a]), " ".join(ru[pj:pj + b]), s, best[cur][2], pi, pj))
    cur = (pi, pj)
pairs.reverse()
with open(OUT, "w", encoding="utf-8", newline="\n") as f:
    f.write("kt\tru\tscore\tlex\tkt_idx\tru_idx\n")
    for p in pairs:
        f.write("\t".join([p[0].replace("\t", " "), p[1].replace("\t", " "), f"{p[2]:.2f}", f"{p[3]:.2f}",
                           str(p[4]), str(p[5])]) + "\n")
good = sum(1 for p in pairs if p[2] >= 1.0)
print(OUT, "пар", len(pairs), "с оценкой ≥1.0:", good)
