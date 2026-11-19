"""
Обратный перевод в Colab: КТ-предложения корпуса → РУ моделью раунда 3.
Пишет на Диск кусками по CHUNK строк (bt_out/part_NNNNN.tsv: kt<TAB>ru), готовые куски пропускает —
после обрыва сессии запуск продолжает с места.

  SRC=/content/kt_src.txt MODEL=/content/drive/MyDrive/ct_mt/out_v3/model OUT=/content/drive/MyDrive/ct_mt/bt_out \
  python bt_translate.py
"""
import os
import shutil
import time

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

SRC = os.environ.get("SRC", "/content/kt_src.txt")
MODEL = os.environ.get("MODEL", "/content/drive/MyDrive/ct_mt/out_v3/model")
OUT = os.environ.get("OUT", "/content/drive/MyDrive/ct_mt/bt_out")
KT_CODE = os.environ.get("KT_CODE", "crh_Latn")
CHUNK = int(os.environ.get("CHUNK", "4000"))
BS = int(os.environ.get("BS", "64"))
BEAMS = int(os.environ.get("BEAMS", "2"))
os.makedirs(OUT, exist_ok=True)

lines = [l.rstrip("\n") for l in open(SRC, encoding="utf-8") if l.strip()]
chunks = [(i, lines[i:i + CHUNK]) for i in range(0, len(lines), CHUNK)]
todo = [(i, c) for i, c in chunks if not os.path.exists(f"{OUT}/part_{i // CHUNK:05d}.tsv")]
print("предложений", len(lines), "кусков", len(chunks), "осталось", len(todo), flush=True)
if not todo:
    raise SystemExit("всё готово")

dev = "cuda"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, torch_dtype=torch.float16).to(dev).eval()
tok.src_lang = KT_CODE
bos = tok.convert_tokens_to_ids("rus_Cyrl")

t0 = time.time()
done = 0
for i, chunk in todo:
    order = sorted(range(len(chunk)), key=lambda k: len(chunk[k]))   # близкие длины в батче — меньше паддинга
    res = [""] * len(chunk)
    with torch.no_grad():
        for b in range(0, len(order), BS):
            idx = order[b:b + BS]
            enc = tok([chunk[k] for k in idx], return_tensors="pt", padding=True, truncation=True,
                      max_length=128).to(dev)
            gen = model.generate(**enc, forced_bos_token_id=bos, num_beams=BEAMS, max_new_tokens=160,
                                 no_repeat_ngram_size=4)
            for k, h in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
                res[k] = h.replace("\t", " ").replace("\n", " ")
    tmp = f"/content/part.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for kt, ru in zip(chunk, res):
            f.write(f"{kt}\t{ru}\n")
    shutil.copy(tmp, f"{OUT}/part_{i // CHUNK:05d}.tsv")   # локально, потом на Диск — кусок не бывает половинным
    done += len(chunk)
    rate = done / (time.time() - t0)
    print(f"кусок {i // CHUNK} готов; {rate:.1f} предл/с; осталось ~{(len(todo) * CHUNK - done) / rate / 60:.0f} мин",
          flush=True)
print("ГОТОВО", flush=True)
