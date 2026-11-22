"""
Русские оригиналы художественных текстов (общественное достояние) из ru.wikisource — для выравнивания с
крымскотатарскими переводами (sources/lit/). Страница и её подстраницы-главы в порядке оглавления → чистый текст,
абзацы через пустую строку.

  python build/fetch_wikisource.py "Первая любовь (Тургенев)" sources/lit/ru/turgenev_pervaya_lyubov.txt
  python build/fetch_wikisource.py "Герой нашего времени (Лермонтов)/1840 (ДО)" … --prefix "Герой нашего времени (Лермонтов)/"
"""
import argparse
import html
import json
import re
import time
import urllib.parse
import urllib.request

API = "https://ru.wikisource.org/w/api.php"
UA = {"User-Agent": "ct-mt-research/0.1 (literary alignment; low rate)"}


def api(**p):
    p["format"] = "json"
    req = urllib.request.Request(API + "?" + urllib.parse.urlencode(p), headers=UA)
    for attempt in range(8):
        try:
            return json.load(urllib.request.urlopen(req, timeout=90))
        except Exception:
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("API недоступен: " + str(p)[:200])


def page_html(title):
    d = api(action="parse", page=title, prop="text", redirects=1, disableeditsection=1)
    return d["parse"]["text"]["*"]


def html_to_text(h):
    h = re.sub(r"(?s)<(table|style|script)[^>]*>.*?</\1>", " ", h)           # навигация, оформление
    h = re.sub(r'(?s)<sup[^>]*class="reference"[^>]*>.*?</sup>', "", h)        # сноски
    h = re.sub(r'(?s)<span[^>]*class="pagenum[^"]*"[^>]*>.*?</span>', "", h)   # номера страниц
    h = re.sub(r"(?s)<ol class=\"references\">.*?</ol>", "", h)
    h = re.sub(r"<br\s*/?>", "\n", h)
    h = re.sub(r"</(p|div|h\d|li|dd|blockquote)>", "\n\n", h)
    t = html.unescape(re.sub(r"<[^>]+>", "", h))
    t = re.sub(r"[ \t\xa0]+", " ", t)
    paras = [re.sub(r"\s*\n\s*", " ", p).strip() for p in re.split(r"\n\s*\n", t)]
    return "\n\n".join(p for p in paras if len(p) > 1)


def subpages_in_order(h, prefix):
    out = []
    for href in re.findall(r'href="/wiki/([^"#?]+)"', h):
        t = urllib.parse.unquote(href).replace("_", " ")
        if t.startswith(prefix) and t not in out:
            out.append(t)
    return out


ap = argparse.ArgumentParser()
ap.add_argument("title")
ap.add_argument("out")
ap.add_argument("--prefix", help="подстраницы с этим началом (по умолчанию «title/»)")
a = ap.parse_args()

main = page_html(a.title)
subs = subpages_in_order(main, a.prefix or a.title + "/")
parts = []
if not subs:
    parts.append(html_to_text(main))
for s in subs:
    time.sleep(2)
    parts.append(f"## {s.split('/')[-1]}\n\n" + html_to_text(page_html(s)))
open(a.out, "w", encoding="utf-8", newline="\n").write("\n\n".join(parts) + "\n")
print(a.out, "подстраниц", len(subs), "знаков", sum(map(len, parts)))
