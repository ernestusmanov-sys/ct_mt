#!/bin/bash
# Вторая очередь распознавания (2026-11-12): сканы второго захода на Ана Юрт (sources/text/scans2.txt —
# словари → справочные → учебники → периодика → книги). Идёт параллельно с очередью «Йылдыза»;
# OMP_THREAD_LIMIT=1 — каждый tesseract на одно ядро, чтобы две очереди не дрались за процессор.
# Продолжает с места остановки: готовые книги пропускаются, внутри книги tess_pdf.sh пропускает готовые страницы.
export OMP_THREAD_LIMIT=1
LIST=${1:-scans2.txt}; LOG=/d/Claude/ct_mt/sources/ocr_queue2_${LIST%.txt}.log
echo "== старт $(date '+%F %T')" >> "$LOG"
while IFS= read -r f; do
  name=$(basename "${f//\\//}" .pdf)
  [ -s "/d/Claude/ct_morph/data/raw/books/tess/$name.txt" ] && continue
  echo "OCR $(date '+%T') $name" >> "$LOG"
  bash /d/Claude/ct_morph/build/ocr/tess_pdf.sh "$f" "$name" >> "$LOG" 2>&1
done < <(tr -d '\r' < "/d/Claude/ct_mt/sources/text/$LIST")
echo "== всё $(date '+%F %T')" >> "$LOG"
