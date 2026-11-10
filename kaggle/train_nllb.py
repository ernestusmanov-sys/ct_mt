"""
Дообучение NLLB-200 (distilled 600M) на парах КТ ↔ РУ. Запускается на Kaggle (GPU T4/P100).

Данные: /kaggle/input/<датасет>/pairs.tsv (kt, ru, source, group, split) — собирает build/build_data.py.
Обучение в обе стороны: каждая пара даёт пример КТ→РУ и РУ→КТ.
КТ пишется кириллицей; тег языка — KT_CODE (crh_Latn: модель уже видела крымскотатарский латиницей;
tat_Cyrl: родственный татарский кириллицей). Какой лучше — решают замеры chrF на test.

Выход: /kaggle/working/model (веса + токенизатор), /kaggle/working/report.json (chrF/BLEU по
направлениям до и после обучения + примеры переводов).
"""
from __future__ import annotations

import csv
import glob
import json
import os
import random
import shutil
import time

import sacrebleu
import torch
from torch.utils.data import Dataset
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq, Seq2SeqTrainer,
                          Seq2SeqTrainingArguments)

MODEL = os.environ.get("BASE_MODEL", "facebook/nllb-200-distilled-600M")
KT_CODE = os.environ.get("KT_CODE", "crh_Latn")
RU_CODE = "rus_Cyrl"
EPOCHS = float(os.environ.get("EPOCHS", "3"))
LR = float(os.environ.get("LR", "1e-4"))
BATCH = int(os.environ.get("BATCH", "16"))
MAX_LEN = 128
OUT = os.environ.get("OUT_DIR", "/kaggle/working")
random.seed(0)
torch.manual_seed(0)

path = os.environ.get("DATA") or (glob.glob("/kaggle/input/**/pairs.tsv", recursive=True) or ["data/pairs.tsv"])[0]
rows = list(csv.DictReader(open(path, encoding="utf-8"), delimiter="\t"))
split = {s: [r for r in rows if r["split"] == s] for s in ("train", "dev", "test")}
print({k: len(v) for k, v in split.items()}, "KT_CODE", KT_CODE, flush=True)

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL)
dev = "cuda" if torch.cuda.is_available() else "cpu"


class Pairs(Dataset):
    def __init__(self, rs):
        self.items = []
        for r in rs:
            self.items.append((r["kt"], KT_CODE, r["ru"], RU_CODE))
            self.items.append((r["ru"], RU_CODE, r["kt"], KT_CODE))
        random.shuffle(self.items)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        src, sl, tgt, tl = self.items[i]
        tok.src_lang, tok.tgt_lang = sl, tl
        return tok(src, text_target=tgt, max_length=MAX_LEN, truncation=True)


@torch.no_grad()
def translate(texts, sl, tl, bs=32):
    model.eval()
    tok.src_lang = sl
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN).to(dev)
        gen = model.generate(**enc, forced_bos_token_id=tok.convert_tokens_to_ids(tl), max_new_tokens=MAX_LEN,
                             num_beams=4)
        out += tok.batch_decode(gen, skip_special_tokens=True)
    return out


def evaluate(rs, tag):
    kt, ru = [r["kt"] for r in rs], [r["ru"] for r in rs]
    res = {}
    for name, src, ref, sl, tl in (("kt2ru", kt, ru, KT_CODE, RU_CODE), ("ru2kt", ru, kt, RU_CODE, KT_CODE)):
        hyp = translate(src, sl, tl)
        res[name] = {"chrF": round(sacrebleu.corpus_chrf(hyp, [ref]).score, 2),
                     "BLEU": round(sacrebleu.corpus_bleu(hyp, [ref]).score, 2),
                     "examples": [{"src": s, "ref": r, "hyp": h} for s, r, h in list(zip(src, ref, hyp))[:15]]}
        print(tag, name, res[name]["chrF"], res[name]["BLEU"], flush=True)
    return res


model.to(dev)
report = {"base_model": MODEL, "kt_code": KT_CODE, "sizes": {k: len(v) for k, v in split.items()},
          "before": evaluate(split["test"], "до")}

args = Seq2SeqTrainingArguments(
    output_dir=os.environ.get("CKPT_DIR", f"{OUT}/ckpt"), per_device_train_batch_size=BATCH, per_device_eval_batch_size=BATCH,
    learning_rate=LR, num_train_epochs=EPOCHS, warmup_steps=int(0.03 * EPOCHS * 2 * len(split["train"]) / BATCH), weight_decay=0.01, lr_scheduler_type="linear",
    fp16=torch.cuda.is_available(), eval_strategy="steps", eval_steps=3000, save_strategy="steps", save_steps=3000, save_total_limit=1,
    load_best_model_at_end=True, metric_for_best_model="eval_loss", logging_steps=200, report_to=[],
    dataloader_num_workers=2)
trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=Pairs(split["train"]), eval_dataset=Pairs(split["dev"]),
                         data_collator=DataCollatorForSeq2Seq(tok, model=model), processing_class=tok)
t0 = time.time()
trainer.train(resume_from_checkpoint=bool(glob.glob(os.environ.get("CKPT_DIR", f"{OUT}/ckpt") + "/checkpoint-*")))
report["train_minutes"] = round((time.time() - t0) / 60, 1)
report["after"] = evaluate(split["test"], "после")

model.half().save_pretrained(f"{OUT}/model")
tok.save_pretrained(f"{OUT}/model")
json.dump(report, open(f"{OUT}/report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
if not os.environ.get("CKPT_DIR"): shutil.rmtree(f"{OUT}/ckpt", ignore_errors=True)  # промежуточные чекпойнты не нужны в выдаче
print("ГОТОВО", report["train_minutes"], "мин", flush=True)
