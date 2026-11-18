"""
Остальные словари kirimakademiyasi → пары КТ–РУ (sources/parsed/):

  ka_berberova.tsv  Берберова Р. Къырымтатар тилинде чифт сёзлер (2012): в тексте списки «байыр-къыр — горы,
                    къан-тер — с кровью и потом, къайнана тили — кактус»
  ka_glosses.tsv    Риза Фазыл (2004) и Керимов (2006): заглавное слово, у толкования которого есть русский перевод
                    — в скобках («ЗЕВДЖ — къоджа, эш (супруг)») или после «рус(ча):» («Балавуз — русча: «воск»»)

Асанов (2013) — пословицы без перевода, Полканова (2012) — караимские имена: пар из них нет.
Русская сторона берётся, только если каждое её слово знает pymorphy3; КТ-сторону проверяет merge_sources.py.
"""
import csv
import re
import sys
from pathlib import Path

import pymorphy3

ROOT = Path(__file__).resolve().parents[1]
TXT, OUT = ROOT / "sources/text", ROOT / "sources/parsed"
MORPH = pymorphy3.MorphAnalyzer()


def ru_ok(s):
    ws = re.findall(r"[а-яё]+", s.lower())
    return bool(ws) and len(ws) <= 8 and all(MORPH.word_is_known(w) for w in ws)


def fix(s):
    return s.replace("кь", "къ").replace("гь", "гъ").replace("ьг", "ы").replace("лъ ", "ль ")


def join(text):
    text = re.sub(r"(?<=[а-яёъь])[-‐¬]\s*\n\s*(?=[а-яёъь])", "", text.replace("\xad", ""))
    return re.sub(r"\s+", " ", text)


def berberova():
    t = fix(join((TXT / "ka_berberova-r-kirimtatar-tilinde-chift-syozler-2012.txt").read_text(encoding="utf-8")))
    out = []
    pat = re.compile(r"(?:^|[,;:(]\s*)([а-яёъь]+(?:[- ][а-яёъь]+){0,2})\s*[—–]\s*([а-яё][а-яё ,/\-]*?)(?=\s*[,;.)]\s|\s*$)")
    for m in pat.finditer(t):
        kt, ru = m.group(1).strip(), m.group(2).strip(" ,/-")
        if "/" in ru:
            ru = ru.split("/")[0].strip()
        if re.search("къ|гъ|нъ|дж|-", kt) and ru_ok(ru) and not ru_ok(kt.replace("-", " ")):
            out.append((kt, ru))
    return out


def glosses():
    out = []
    for fn, caps in [("ka_riza-fazyl-diniy-sezler-ve-anlatuvlar-lugaty-2004.txt", True),
                     ("ka_kerimov-i-kirimtatardzha-kiyin-syozler-takhallyusler-lugati-2006.txt", False)]:
        text = (TXT / fn).read_text(encoding="utf-8")
        text = re.sub(r"(?<=[а-яёъь])[-‐¬]\s*\n\s*(?=[а-яёъь])", "", text.replace("\xad", ""))
        head = re.compile(r"^([А-ЯЁЪЬ][А-ЯЁЪЬ’'\- ]+)\s*[—–-]\s+" if caps else r"^([А-ЯЁ][а-яёъь’'\-]+)\s*[—–]\s*")
        cur = []
        entries = []
        for ln in text.splitlines():
            if head.match(ln.strip()):
                if cur:
                    entries.append(" ".join(cur))
                cur = [ln.strip()]
            elif cur:
                cur.append(ln.strip())
        entries.append(" ".join(cur))
        for e in entries:
            m = head.match(e)
            if not m:
                continue
            kt = fix(re.sub(r"\([^)]*\)", "", m.group(1))).strip(" ,").lower()
            rest = e[m.end():]
            rest = re.split(r"\s[А-ЯЁЪ][А-ЯЁЪ’\-]{2,}(?:\s[А-ЯЁЪ’\-]+)*\s*[—–]|\s[А-ЯЁ][а-яёъь’]+\s*[—–]", rest)[0]
            r = re.search(r"рус(?:ча)?\.?:\s*[«\"]([^»\"]+)", rest)
            cands = [r.group(1)] if r else re.findall(r"\(([^()]{2,60})\)", rest)
            for c in cands:
                c = c.strip(" ,.")
                # перевод слова — со строчной; с заглавной в скобках обычно цитата или имя («Эй, Мухаммед»)
                if c[:1].islower() and len(c) >= 4 and ru_ok(c) and not re.search("къ|гъ|нъ|дж", c):
                    out.append((kt, c))
                    break
    return out


def save(name, rows):
    rows = list(dict.fromkeys(rows))
    with open(OUT / f"{name}.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["kt", "ru"])
        w.writerows(rows)
    print(f"{name}: {len(rows)}")
    for r in rows[:: max(1, len(rows) // 10)][:10]:
        print("   ", r[0][:50], "—", r[1][:60])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    save("ka_berberova", berberova())
    save("ka_glosses", glosses())
