"""
Статьи crh.wikipedia (дамп crhwiki-latest-pages-articles.xml.bz2) → кириллический текст для корпуса ct_morph.

Берём только статьи (ns=0, не перенаправления), снимаем вики-разметку грубыми правилами, абзацы на латинице
переводим в кириллицу ct_morph.latcyr.lat2cyr (правила MediaWiki crh), кириллические оставляем как есть.
Повторяющиеся строки (шаблонные статьи о сёлах и т. п.) пишутся один раз.

Запуск:  python build/crhwiki.py [дамп] [выход]
по умолчанию sources/crhwiki/crhwiki-latest-pages-articles.xml.bz2 → sources/text/crhwiki_cyr.txt
"""
from __future__ import annotations

import bz2
import html
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, "D:/Claude/ct_morph")
from ct_morph.latcyr import lat2cyr  # noqa: E402

LAT = re.compile(r"[A-Za-zÂâÇçĞğIıİÑñÖöŞşÜü]")
CYR = re.compile(r"[А-Яа-яЁё]")


def strip_markup(t: str) -> str:
    t = html.unescape(t)
    t = re.sub(r"<!--.*?-->", " ", t, flags=re.S)
    t = re.sub(r"<ref[^>/]*/>", " ", t)
    t = re.sub(r"<ref.*?</ref>", " ", t, flags=re.S)
    for _ in range(4):                                   # вложенные шаблоны и таблицы — изнутри наружу
        t = re.sub(r"\{\{[^{}]*\}\}", " ", t)
        t = re.sub(r"\{\|[^{}]*?\|\}", " ", t, flags=re.S)
    t = re.sub(r"\[\[(?:Fayl|File|Resim|Image|Kategoriya|Category|Файл|Категория):[^\[\]]*(?:\[\[[^\]]*\]\][^\[\]]*)*\]\]", " ", t, flags=re.I)
    t = re.sub(r"\[\[[a-z\-]{2,12}:[^\]]*\]\]", " ", t)     # межъязыковые ссылки
    t = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", t)
    t = re.sub(r"\[https?://\S+\s*([^\]]*)\]", r"\1", t)
    t = re.sub(r"https?://\S+", " ", t)
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"-\{[^{}]*\}-", " ", t)                  # -{…}- — защита от конвертера (латинские коды)
    t = re.sub(r"^.*\.(?:jpe?g|png|svg|gif|tiff?)\b.*$", " ", t, flags=re.M | re.I)   # строки галерей
    t = re.sub(r"'{2,}", "", t)
    out = []
    for line in t.split("\n"):
        s = line.strip()
        if not s or s[0] in "=|!{}*#:;" or s.startswith("__"):
            continue
        s = re.sub(r"\s+", " ", s)
        if len(s.split()) >= 4:
            out.append(s)
    return "\n".join(out)


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "sources/crhwiki/crhwiki-latest-pages-articles.xml.bz2"
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "sources/text/crhwiki_cyr.txt"
    seen: set[str] = set()
    n_art = n_lines = n_lat = 0
    with bz2.open(src, "rb") as f, open(dst, "w", encoding="utf-8") as out:
        ns = title = text = None
        redirect = False
        for ev, el in ET.iterparse(f, events=("end",)):
            tag = el.tag.rsplit("}", 1)[-1]
            if tag == "ns":
                ns = el.text
            elif tag == "redirect":
                redirect = True
            elif tag == "text":
                text = el.text or ""
            elif tag == "page":
                if ns == "0" and not redirect and text and not text.lstrip().lower().startswith("#yönlendirme"):
                    n_art += 1
                    for p in strip_markup(text).split("\n"):
                        lat, cyr = len(LAT.findall(p)), len(CYR.findall(p))
                        if lat > cyr:
                            p = lat2cyr(p)
                            n_lat += 1
                        if p in seen:
                            continue
                        seen.add(p)
                        out.write(p + "\n")
                        n_lines += 1
                ns = text = None
                redirect = False
                el.clear()
    print(f"статей {n_art}, абзацев {n_lines} (из латиницы {n_lat}) → {dst}")


if __name__ == "__main__":
    main()
