"""
Медленная загрузка PDF из библиотеки ana-yurt.com по списку (download_*.json из каталога).
Пропускает уже скачанное; пауза между файлами, чтобы не нагружать сайт.

  python build/download_anayurt.py sources/anayurt/download_yildiz.json [пауза_сек]
"""
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

lst_path = sys.argv[1]
pause = float(sys.argv[2]) if len(sys.argv) > 2 else 4
base = os.path.dirname(os.path.abspath(lst_path))
ok = total = 0
seen = set()
for it in json.load(open(lst_path, encoding="utf-8")):
    if it["nid"] in seen or not it.get("url"):
        continue
    seen.add(it["nid"])
    d = os.path.join(base, it["group"])
    os.makedirs(d, exist_ok=True)
    slug = re.sub(r"[^\w\-]+", "_", it["title"])[:60].strip("_")
    path = os.path.join(d, f'{it["nid"]}_{slug}.pdf')
    if os.path.exists(path) and os.path.getsize(path) > 0:
        ok += 1
        continue
    url = urllib.parse.quote(it["url"], safe=":/%?=&")
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Referer": "https://ana-yurt.com/kutuphane"})
            data = urllib.request.urlopen(req, timeout=300).read()
            with open(path + ".part", "wb") as f:
                f.write(data)
            os.replace(path + ".part", path)
            ok += 1
            total += len(data)
            print(f"OK {len(data) // 2**20:4d} МБ {os.path.basename(path)}", flush=True)
            break
        except Exception as e:  # noqa: BLE001
            print("повтор" if attempt < 2 else "ОШИБКА", it["nid"], it["title"][:40], e, flush=True)
            time.sleep(30)
    time.sleep(pause)
print("ГОТОВО", ok, "файлов", total // 2**20, "МБ", flush=True)
