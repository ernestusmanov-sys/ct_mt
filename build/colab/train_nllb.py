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
                          Seq2SeqTrainingArguments, TrainerCallback)

MODEL = os.environ.get("BASE_MODEL", "facebook/nllb-200-distilled-600M")
KT_CODE = os.environ.get("KT_CODE", "crh_Latn")
RU_CODE = "rus_Cyrl"
EPOCHS = float(os.environ.get("EPOCHS", "3"))
LR = float(os.environ.get("LR", "1e-4"))
BATCH = int(os.environ.get("BATCH", "16"))
GRAD_ACC = int(os.environ.get("GRAD_ACC", "1"))   # BATCH — на шаг оптимизатора; на GPU за раз BATCH // GRAD_ACC (длинные предложения bt → OOM на T4)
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
            if r.get("source") != "bt":   # обратный перевод: РУ синтетический → только РУ→КТ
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


CKPT = os.environ.get("CKPT_DIR", f"{OUT}/ckpt")
os.makedirs(OUT, exist_ok=True)
# Замер «до» один раз: после обрыва сессии берём сохранённый, а не гоняем снова.
before_path = f"{OUT}/before.json"
if os.path.exists(before_path):
    before = json.load(open(before_path, encoding="utf-8"))
else:
    model.to(dev)
    before = evaluate(split["test"], "до")
    json.dump(before, open(before_path, "w", encoding="utf-8"), ensure_ascii=False)
report = {"base_model": MODEL, "kt_code": KT_CODE, "sizes": {k: len(v) for k, v in split.items()}, "before": before}

# Продолжение после обрыва. Чекпойнты на Диске (CKPT) — только веса в fp16 (~1,15 ГБ) в папке
# checkpoint-<ВСЕГО шагов> + progress.json; оптимизатор после обрыва начинается заново, эпох остаётся столько,
# сколько не дошли. Сам Trainer пишет на локальный диск Colab (LOCAL_CKPT), а колбэк DriveSync копирует веса
# на Диск и удаляет прежнюю копию НАВСЕГДА через Drive API (удаление через смонтированный Диск кладёт 2 ГБ
# в корзину, корзина занимает место — так в раунде 2 Диск забился и сохранения перестали доезжать).
# INIT_MODEL — с чего начинать, если чекпойнтов ещё нет (например, веса прошлого раунда).
SAVE_STEPS = int(os.environ.get("SAVE_STEPS", "3000"))
LOCAL_CKPT = os.environ.get("LOCAL_CKPT")  # задан → Trainer пишет сюда, на Диск идёт только DriveSync
epochs_left, done_steps = EPOCHS, 0
n_items = sum(1 if r.get("source") == "bt" else 2 for r in split["train"])
steps_per_epoch = (n_items + BATCH - 1) // BATCH


def _total(p):
    pj = f"{p}/progress.json"
    return json.load(open(pj))["total_steps"] if os.path.exists(pj) else int(p.rsplit("-", 1)[1])


ckpts = sorted((p for p in glob.glob(f"{CKPT}/checkpoint-*") if os.path.exists(f"{p}/config.json")), key=_total)
if ckpts and os.path.exists(f"{ckpts[-1]}/progress.json"):
    done_steps = _total(ckpts[-1])
elif ckpts:  # чекпойнт старого вида (раунд 2): шаги прошлых запусков в steps_before_this_run.txt
    st = json.load(open(f"{ckpts[-1]}/trainer_state.json", encoding="utf-8"))
    base_file = f"{CKPT}/steps_before_this_run.txt"
    base = int(open(base_file).read()) if os.path.exists(base_file) else 0
    done_steps = base + st.get("global_step", 0)
    open(base_file, "w").write(str(done_steps))
if ckpts or os.environ.get("INIT_MODEL"):
    # базовая модель могла остаться на GPU после замера «до» — без этого две модели не влезают в T4 (OOM, 19.11)
    model.to("cpu")
    del model
    torch.cuda.empty_cache()
if ckpts:
    epochs_left = max(0.2, EPOCHS - done_steps / steps_per_epoch)
    model = AutoModelForSeq2SeqLM.from_pretrained(ckpts[-1], torch_dtype=torch.float32)
    print(f"продолжаю с {ckpts[-1]}: пройдено ~{done_steps} шагов, осталось эпох {epochs_left:.2f}", flush=True)
elif os.environ.get("INIT_MODEL"):
    model = AutoModelForSeq2SeqLM.from_pretrained(os.environ["INIT_MODEL"], torch_dtype=torch.float32)
    print("начинаю с весов", os.environ["INIT_MODEL"], flush=True)
model.to(dev)
report["init_model"] = os.environ.get("INIT_MODEL")

_drive = None


def drive_rm(path):
    """Удалить файл/папку на Диске навсегда, минуя корзину. Без Drive API — обычное удаление (в корзину)."""
    global _drive
    try:
        if _drive is None:
            from googleapiclient.discovery import build
            _drive = build("drive", "v3", cache_discovery=False)
        pid = "root"
        for part in path.split("/MyDrive/", 1)[1].strip("/").split("/"):
            q = f"name='{part}' and '{pid}' in parents and trashed=false"
            found = _drive.files().list(q=q, fields="files(id)").execute()["files"]
            if not found:
                return
            pid = found[0]["id"]
        _drive.files().delete(fileId=pid).execute()
        print("удалено с Диска навсегда:", path, flush=True)
    except Exception as e:  # нет авторизации и т. п.
        print("Drive API недоступен (", repr(e)[:120], ") — удаляю обычным способом, в корзину", flush=True)
        shutil.rmtree(path, ignore_errors=True)


class DriveSync(TrainerCallback):
    def on_save(self, args, state, control, **kw):
        from safetensors.torch import load_file, save_file
        src = f"{args.output_dir}/checkpoint-{state.global_step}"
        total = done_steps + state.global_step
        dst = f"{CKPT}/checkpoint-{total}"
        # Сначала записать новую копию, и только потом удалить прежние (места на Диске на две хватает, 17.11):
        # обрыв во время записи не должен оставлять Диск без целого чекпойнта. Целый = есть config.json
        # (пишется после весов) — только такие подхватываются при продолжении.
        os.makedirs(dst, exist_ok=True)
        sd = {k: v.half().contiguous() for k, v in load_file(f"{src}/model.safetensors").items()}
        save_file(sd, f"{dst}/model.safetensors", metadata={"format": "pt"})
        del sd
        for f in ("config.json", "generation_config.json"):
            if os.path.exists(f"{src}/{f}"):
                shutil.copy(f"{src}/{f}", dst)
        json.dump({"total_steps": total, "time": time.strftime("%F %T")}, open(f"{dst}/progress.json", "w"))
        getattr(os, "sync", lambda: None)()
        for old in glob.glob(f"{CKPT}/checkpoint-*"):
            if old != dst:
                drive_rm(old)
        print(f"сохранено на Диск: {dst}", flush=True)


# Обучение кусками (SEG_STEPS): бесплатный Colab обрывает ~4-часовой прогон (tat 15.11 на 0,79 эпохи,
# 16.11 на 0,54). Каждый запуск делает не больше SEG_STEPS шагов, сохраняет веса на Диск и выходит;
# следующий запуск продолжает с последнего чекпойнта на Диске. LR продолжает общую линейную кривую:
# стартует с той доли LR, до которой дошли бы без обрыва, и падает до нуля к концу всех эпох.
SEG_STEPS = int(os.environ.get("SEG_STEPS", "0"))
total_steps = int(EPOCHS * steps_per_epoch)
lr_now = LR * max(0.0, 1 - done_steps / total_steps) if ckpts else LR
print(f"шагов всего {total_steps}, пройдено {done_steps}, LR сейчас {lr_now:.2e}"
      + (f", в этом куске не больше {SEG_STEPS}" if SEG_STEPS else ""), flush=True)


class SegmentStop(TrainerCallback):
    def on_step_end(self, args, state, control, **kw):
        if SEG_STEPS and state.global_step >= SEG_STEPS:
            control.should_save = True
            control.should_training_stop = True
        return control


args = Seq2SeqTrainingArguments(
    output_dir=LOCAL_CKPT or CKPT, per_device_train_batch_size=BATCH // GRAD_ACC,
    per_device_eval_batch_size=BATCH // GRAD_ACC, gradient_accumulation_steps=GRAD_ACC,
    learning_rate=lr_now, num_train_epochs=epochs_left,
    warmup_steps=200 if ckpts else int(0.03 * steps_per_epoch * (1 if os.environ.get("INIT_MODEL") else EPOCHS)),
    weight_decay=0.01, lr_scheduler_type="linear",
    fp16=torch.cuda.is_available(), eval_strategy="steps", eval_steps=SAVE_STEPS, save_strategy="steps",
    save_steps=SAVE_STEPS, save_total_limit=1, save_only_model=True, report_to=[], logging_steps=200,
    dataloader_num_workers=2,
    # зерно перемешивания зависит от пройденных шагов: иначе каждый кусок (SEG_STEPS) после продолжения снова
    # начинает с тех же примеров (20.11: train loss 0.8, eval loss вверх 1.41 → 1.53)
    data_seed=1000 + done_steps)
trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=Pairs(split["train"]), eval_dataset=Pairs(split["dev"]),
                         data_collator=DataCollatorForSeq2Seq(tok, model=model), processing_class=tok,
                         callbacks=([DriveSync()] if LOCAL_CKPT else []) + [SegmentStop()])
t0 = time.time()
trainer.train()
if SEG_STEPS and done_steps + trainer.state.global_step < total_steps - 10:
    getattr(os, "sync", lambda: None)()
    print(f"КУСОК ГОТОВ: пройдено {done_steps + trainer.state.global_step} из {total_steps} шагов "
          f"за {round((time.time() - t0) / 60, 1)} мин. Запустите ещё раз — продолжит с Диска.", flush=True)
    raise SystemExit(0)
report["train_minutes"] = round((time.time() - t0) / 60, 1)
report["after"] = evaluate(split["test"], "после")

if LOCAL_CKPT:  # места на Диске на чекпойнт + итоговую модель нет: сначала модель локально, потом замена
    model.half().save_pretrained(f"{LOCAL_CKPT}/final")
    tok.save_pretrained(f"{LOCAL_CKPT}/final")
    for old in glob.glob(f"{CKPT}/checkpoint-*"):
        drive_rm(old)
    shutil.copytree(f"{LOCAL_CKPT}/final", f"{OUT}/model", dirs_exist_ok=True)
else:
    model.half().save_pretrained(f"{OUT}/model")
    tok.save_pretrained(f"{OUT}/model")
json.dump(report, open(f"{OUT}/report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
if not os.environ.get("CKPT_DIR"): shutil.rmtree(f"{OUT}/ckpt", ignore_errors=True)  # промежуточные чекпойнты не нужны в выдаче
print("ГОТОВО", report["train_minutes"], "мин", flush=True)
