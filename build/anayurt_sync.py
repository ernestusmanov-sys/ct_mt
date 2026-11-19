"""
Сверка нового сайта ana-yurt.com (2026, /kutuphane/kitap/<слаг>) с нашим catalog.json.

1) страницы каталога /kutuphane?page=N → слаги книг;
2) страница книги → nid (currentPath node/N), sid обложки, название, год, страниц;
3) у кого nid нет в catalog.json → /kutuphane/<nid>/read → ссылка на PDF.
Всё пишется в sources/anayurt/site2026.jsonl по мере работы; при перезапуске готовое пропускается.
Итог: sources/anayurt/missing2026.json (формат download_*.json: nid,title,url,group).

  python build/anayurt_sync.py [потоков=1] [пауза=3]
"""
import html
import json
import os
import re
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = "https://ana-yurt.com"
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sources", "anayurt")
OUT = os.path.join(ROOT, "site2026.jsonl")
SLUGS = os.path.join(ROOT, "site2026_slugs.txt")
THREADS = int(sys.argv[1]) if len(sys.argv) > 1 else 1
PAUSE = float(sys.argv[2]) if len(sys.argv) > 2 else 3   # 19.11: при 4 потоках и 0,5 с сайт перестал отвечать (блок по IP)
lock = threading.Lock()


def get(path):
    for attempt in range(4):
        try:
            req = urllib.request.Request(BASE + path, headers={"User-Agent": "Mozilla/5.0"})
            return urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "replace")
        except Exception as e:  # noqa: BLE001
            if attempt == 3:
                print("ОШИБКА", path, e, flush=True)
                return None
            time.sleep(10 * (attempt + 1))


def slugs_all():
    if os.path.exists(SLUGS):
        return open(SLUGS, encoding="utf-8").read().split()
    first = get("/kutuphane")
    last = max(int(x) for x in re.findall(r"[?&]page=(\d+)", first))
    pages = [first] + [None] * last

    def one(n):
        pages[n] = get(f"/kutuphane?page={n}")
        time.sleep(PAUSE)

    with ThreadPoolExecutor(THREADS) as ex:
        list(ex.map(one, range(1, last + 1)))
    seen = []
    for p in pages:
        for s in re.findall(r'href="/kutuphane/kitap/([^"?#/]+)"', p or ""):
            if s not in seen:
                seen.append(s)
    open(SLUGS, "w", encoding="utf-8").write("\n".join(seen))
    print("страниц каталога", last + 1, "книг", len(seen), flush=True)
    return seen


def book(slug, known):
    h = get(f"/kutuphane/kitap/{slug}")
    if h is None:
        return None
    m = re.search(r'"currentPath":"node\\/(\d+)"', h)
    nid = int(m.group(1)) if m else None
    sid = re.search(r"library_covers/sid_(\d+)", h)
    t = re.search(r"<title>(.*?)</title>", h, re.S)
    year = re.search(r"<dt>Год</dt><dd>([^<]*)</dd>", h)
    pages = re.search(r"<dt>Страниц</dt><dd>([^<]*)</dd>", h)
    rec = {
        "slug": slug, "nid": nid, "sid": int(sid.group(1)) if sid else None,
        "title": html.unescape(t.group(1).split("|")[0].strip()) if t else slug,
        "year": year.group(1) if year else "", "pages": pages.group(1) if pages else "",
        "have": nid in known, "pdf": [],
    }
    if nid and not rec["have"]:
        r = get(f"/kutuphane/{nid}/read") or ""
        rec["pdf"] = sorted(set(re.findall(r'(/sites/default/files/library/[^"\'\s<>]+\.pdf)', r)))
    with lock, open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    time.sleep(PAUSE)
    return rec


def main():
    known = {x["nid"] for x in json.load(open(os.path.join(ROOT, "catalog.json"), encoding="utf-8"))}
    slugs = slugs_all()
    done = set()
    if os.path.exists(OUT):
        done = {json.loads(l)["slug"] for l in open(OUT, encoding="utf-8") if l.strip()}
    todo = [s for s in slugs if s not in done]
    print("всего", len(slugs), "готово", len(done), "осталось", len(todo), flush=True)
    n = 0
    with ThreadPoolExecutor(THREADS) as ex:
        for _ in ex.map(lambda s: book(s, known), todo):
            n += 1
            if n % 100 == 0:
                print("…", n, "/", len(todo), flush=True)
    recs = {}
    for l in open(OUT, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            recs[r["slug"]] = r
    miss = [r for r in recs.values() if not r["have"]]
    out = []
    for r in miss:
        for i, u in enumerate(r["pdf"]):
            out.append({"nid": r["nid"] if i == 0 else f'{r["nid"]}_{i + 1}', "title": r["title"],
                        "url": BASE + u, "group": "new2026", "year": r["year"], "pages": r["pages"]})
    json.dump(out, open(os.path.join(ROOT, "missing2026.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("ИТОГ: книг на сайте", len(recs), "есть у нас", len(recs) - len(miss), "нет", len(miss),
          "из них с PDF", sum(1 for r in miss if r["pdf"]), "файлов", len(out), flush=True)


main()
