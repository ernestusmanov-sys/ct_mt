"""
Фразеологические словари kirimakademiyasi (текстовый слой, sources/text/ka_*.txt) → пары КТ–РУ в sources/parsed/:

  ka_kurkchi.tsv     Куркчи У. Къырымтатарджа-русча фразеологик уйгъундашлар лугъаты (2011):
                     «Выражение [вариант] (вариант) управление — перевод ‘толкование’.» (статья в 1–3 строки)
  ka_memkurt.tsv     Меметов А., Куртсеитов А. Къыскъа къырымтатарджа-русча фразеологик лугъат (2009):
                     «ВЫРАЖЕНИЕ (Досл. …). Значение. Пример на КТ. (Автор. Книга. С. N.) - Перевод примера.»
                     → пары «выражение — значение» и «пример — перевод примера»
  ka_emirova_osn.tsv Эмирова А. Основы крымскотатарской фразеологии (2012): примеры «КТ. — ‘перевод’ [источник]»

Управление (ким, кимнинъ, не… / кто, кого, чей…), варианты в скобках, пометы (прост., разг.) снимаются.
Качество пар отбирает build/merge_sources.py (узнаваемость слов, длины, совпадения с проверкой).
"""
import csv
import re
import sys
from pathlib import Path

import pymorphy3

ROOT = Path(__file__).resolve().parents[1]
TXT, OUT = ROOT / "sources/text", ROOT / "sources/parsed"
MORPH = pymorphy3.MorphAnalyzer()

GOV_KT = r"(?:ким|кимни|кимнинъ|кимге|кимден|кимнен|кимде|кимлер|кимлерни|кимлернинъ|кимлерге|кимлерден|кимлернен|" \
         r"не|нени|ненинъ|неге|неден|ненен|неде|нерде|нерге|озюнинъ|озюни|озюне|кимсенинъ)"
GOV_RU = r"(?:кто|кого|кому|кем|ком|чей|чья|чьё|чьи|чего|чему|что|чем|чём|у кого|с кем|для кого|от кого|на кого|" \
         r"за кого|о ком|в ком|к кому|между кем|у чего|с чем|на что|за что|во что|о чём|из чего|к чему|где|куда)"
LABELS = r"\b(?:прост|разг|ирон|шутл|неодобр|пренебр|бран|груб|устар|книжн|высок|фам|презр|диал)\.?"


def ru_share(s):
    ws = re.findall(r"[а-яё]+", s.lower())
    return sum(MORPH.word_is_known(w) for w in ws) / max(1, len(ws))


def tidy(s):
    s = re.sub(r"\s+", " ", s.replace("\xad", "").replace("¬", "")).strip()
    return s.strip(" ,;:—–-.")


def kurkchi():
    lines = (TXT / "ka_kurkchi-usein-kirimtatardzha-ruscha-frazeologik-uygundashlar-lugati-2011.txt") \
        .read_text(encoding="utf-8").splitlines()
    entries, cur = [], ""
    for ln in lines:
        ln = ln.strip()
        if not ln or re.fullmatch(r"[\^\d/\\\s.]+|К»|[А-ЯЁ]", ln):
            continue
        if re.match(r"[А-ЯЁ<]", ln) and "—" in cur and not cur.rstrip().endswith(("—", ",", "кем", "(")):
            entries.append(cur)
            cur = ln
        else:
            cur = (cur + " " + ln).strip()
    entries.append(cur)
    out = []
    for e in entries:
        if "—" not in e or "бакъ." in e:
            continue
        kt, ru = e.split("—", 1)
        kt = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", kt).replace("<", " ").replace(">", " ")
        kt = re.sub(rf"(?:[ ,]+(?:{GOV_KT}|к[иіп]\w{{0,4}}нъ|ки[мн]\w{{0,4}})\b)+[ ,]*$", "", tidy(kt))   # с огрехами OCR
        ru = re.sub(r"‘[^’]*’|'[^']*'", " ", ru)
        ru = re.sub(r"\[[^\]]*\]|\([^)]*\)|<[^>]*>", " ", ru)
        ru = re.sub(LABELS, " ", ru)
        ru = re.sub(rf"(?:[ ,]+{GOV_RU}\b)+[ ,.]*$", "", tidy(ru))
        kt, ru = tidy(kt), tidy(ru)
        if kt and ru and ru_share(ru) == 1:   # шум OCR в русской части — пару не берём
            out.append((kt[0].lower() + kt[1:], ru))
    return out


def memkurt():
    t = (TXT / "ka_memetov-a-kurtseitov-a-kiska-kirimtatardzha-ruscha-frazeologik-lugat-2009.txt").read_text(encoding="utf-8")
    t = re.sub(r"\n\s*\d+\s*\n\s*Ме[^\n]{0,30}\n", "\n", t)          # колонтитулы «48 / Меметов А., Куртсеитов А.»
    t = re.sub(r"\s+", " ", t.replace("\xad", ""))
    heads = list(re.finditer(r"([А-ЯЁЪЬ][А-ЯЁЪЬ\-, ]{2,}[А-ЯЁЪЬ])\s*[\({]?\s*Досл\.([^)}]*)[)}]", t))
    out = []
    for h, nxt in zip(heads, heads[1:] + [None]):
        body = t[h.end(): nxt.start() if nxt else len(t)].strip(" .")
        head = re.sub(r"\d", "", h.group(1)).strip(" ,-").lower()
        m = re.match(r"([^.]{3,200})\.\s*(.*)", body)
        if not m:
            continue
        meaning, rest = m.group(1), m.group(2)
        out.append((head, tidy(meaning.split(";")[0])))
        ex = re.match(r"(.{10,400}?)\s*\(([^()]{3,120})\)\s*\.?\s*[-—–]\s*(.{5,600})$", rest)
        if ex:
            kt, ru = tidy(ex.group(1)), tidy(ex.group(3))
            if ru_share(kt) < 0.6 and ru_share(ru) > 0.8:
                out.append((kt, ru))
    return out


def emirova():
    t = (TXT / "ka_emirova-a-m-osnovy-krymskotatarskoy-frazeologii-uchebnoe-posobie-2012.txt").read_text(encoding="utf-8")
    t = re.sub(r"\s+", " ", re.sub(r"-\n", "", t.replace("\xad", "")))
    out = []
    for m in re.finditer(r"(?:^|[.!?»)\]]\s+)([А-ЯЁ][^‘’\[\]]{4,300}?[.!?…])\s*[—–-]\s*‘([^’]{3,400})’", t):
        kt, ru = tidy(m.group(1)), re.sub(r"\(букв\.[^)]*\)", " ", m.group(2))
        ru = tidy(ru)
        if ru_share(kt) < 0.5 and ru_share(ru) > 0.8:
            out.append((kt, ru))
    return out


def save(name, rows):
    rows = list(dict.fromkeys(rows))
    with open(OUT / f"{name}.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["kt", "ru"])
        w.writerows(rows)
    print(f"{name}: {len(rows)}")
    for r in rows[len(rows) // 3: len(rows) // 3 + 4]:
        print("   ", r[0][:70], "—", r[1][:70])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    save("ka_kurkchi", kurkchi())
    save("ka_memkurt", memkurt())
    save("ka_emirova_osn", emirova())
