"""
Отбор крымскотатарских предложений корпуса ct_morph для обратного перевода (КТ→РУ моделью,
потом пары «синтетический РУ → настоящий КТ» идут в обучение РУ→КТ).

Фильтры: 5–30 слов; только кириллица КТ; все слова — частые формы корпуса (≥ 8 раз; отсекает мусор OCR); без заголовков капсом; мало цифр; без повторов; нет среди КТ-стороны пар (в т.ч. dev/test — чтобы не подсматривать).

  python build/bt_select.py [сколько=300000]
Выход: data/bt/kt_src.txt
"""
import csv
import os
import random
import re
import sys

N = int(sys.argv[1]) if len(sys.argv) > 1 else 300000
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
MORPH = os.path.join(ROOT, "..", "ct_morph", "data")
random.seed(19)

freq = {}
for line in open(os.path.join(MORPH, "corpus.tsv"), encoding="utf-8"):
    w, _, n = line.rstrip("\n").partition("\t")
    if n.isdigit():
        freq[w] = int(n)


def norm(s):
    return re.sub(r"[^\w]+", " ", s.lower()).strip()


seen = set()
for r in csv.DictReader(open(os.path.join(ROOT, "data", "pairs_v2.tsv"), encoding="utf-8"), delimiter="\t"):
    seen.add(norm(r["kt"]))

WORD = re.compile(r"[а-яёъьңñгъкъ]+(?:-[а-яё]+)*", re.I)
BAD = re.compile(r"[a-zA-Z@#$%^&*_=+<>{}\[\]|\\/]")
out = []
total = 0
for line in open(os.path.join(MORPH, "sentences.txt"), encoding="utf-8"):
    total += 1
    s = line.strip()
    if not (25 <= len(s) <= 250) or BAD.search(s):
        continue
    if sum(c.isdigit() for c in s) > 3:
        continue
    words = WORD.findall(s.lower())
    if not 5 <= len(words) <= 30:
        continue
    if any(freq.get(w, 0) < 8 for w in words):   # каждое слово — частая форма: мусор OCR редок
        continue
    if len(re.findall(r"[А-ЯЁ]{3,}", s)) >= 2:   # заголовки капсом
        continue
    if not re.search(r"(къ|гъ|нъ)", s.lower()):   # грубая проверка, что это КТ, а не русский
        continue
    k = norm(s)
    if k in seen:
        continue
    seen.add(k)
    out.append(s)
print("строк", total, "прошли фильтр", len(out), flush=True)
random.shuffle(out)
out = out[:N]
os.makedirs(os.path.join(ROOT, "data", "bt"), exist_ok=True)
with open(os.path.join(ROOT, "data", "bt", "kt_src.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
print("записано", len(out))
