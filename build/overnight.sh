#!/bin/bash
# Ночная очередь (2026-11-10): дождаться загрузки «Йылдыза», разделить PDF на «с текстом» и «сканы»,
# вытащить текст, затем распознать сканы Tesseract'ом — сначала самое ценное для переводчика.
# Всё продолжается с места остановки (tess_pdf.sh пропускает готовые страницы).
set -u
A=/d/Claude/ct_mt/sources/anayurt
OUT=/d/Claude/ct_mt/sources/text
LOG=/d/Claude/ct_mt/sources/overnight.log
DL="C:/Users/Salvador/AppData/Local/Temp/claude/5a59235ef707becc/f7fe9158-6a3b-44fb-ba92-67e2abaf1aad/tasks/bck6g0g8o.output"
mkdir -p "$OUT"
echo "== старт $(date '+%F %T')" >> "$LOG"
until grep -q "ГОТОВО" "$DL" 2>/dev/null; do sleep 60; done
echo "Йылдыз скачан: $(tail -1 "$DL")" >> "$LOG"

# текстовый слой → .txt; список сканов → scans.txt
python -X utf8 - "$A" "$OUT" >> "$LOG" 2>&1 <<'PY'
import glob, os, sys, pymupdf
A, OUT = sys.argv[1], sys.argv[2]
scans, n_text = [], 0
for f in sorted(glob.glob(f"{A}/*/*.pdf")):
    d = pymupdf.open(f)
    sample = "".join(d[i].get_text() for i in range(min(len(d), 12)))
    name = os.path.splitext(os.path.basename(f))[0]
    if len(sample) > 3000:
        with open(f"{OUT}/{name}.txt", "w", encoding="utf-8") as fo:
            fo.write("\n".join(p.get_text() for p in d))
        n_text += 1
    else:
        scans.append(f)
pri = lambda f: (0 if "/phrase/" in f.replace(os.sep, "/") else 1 if "/dict/" in f.replace(os.sep, "/")
                 else 2 if "/edu/" in f.replace(os.sep, "/") else 3, f)
with open(f"{OUT}/scans.txt", "w", encoding="utf-8", newline="\n") as fo:  # без CRLF: bash читает построчно
    fo.write("\n".join(sorted(scans, key=pri)))
print(f"с текстом {n_text}, сканов {len(scans)}")
PY

# сканы по очереди: разговорники → фразеология → учебники → Йылдыз
while IFS= read -r f; do
  name=$(basename "$f" .pdf)
  [ -s "/d/Claude/ct_morph/data/raw/books/tess/$name.txt" ] && continue
  echo "OCR $(date '+%T') $name" >> "$LOG"
  bash /d/Claude/ct_morph/build/ocr/tess_pdf.sh "$f" "$name" >> "$LOG" 2>&1
done < <(tr -d '\r' < "$OUT/scans.txt")  # на всякий случай: \r в конце пути ломал всё
echo "== всё $(date '+%F %T')" >> "$LOG"
