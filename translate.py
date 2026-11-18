"""
Переводчик КТ ↔ РУ на этом компьютере (без интернета и API): NLLB-200 600M, дообученный на наших парах
(раунд 3, crh_Latn: chrF КТ→РУ 44.4, РУ→КТ 43.0 на проверочном наборе). Модель — models/ct_mt_v3 (fp16, ~1,2 ГБ).

  venv\\Scripts\\python translate.py kt "Мен эвге кетем."          КТ → РУ
  venv\\Scripts\\python translate.py ru "Я иду домой."              РУ → КТ
  venv\\Scripts\\python translate.py ru -f вход.txt > выход.txt     файл построчно
  venv\\Scripts\\python translate.py kt                             диалог: строка за строкой (пустая — выход)

На процессоре одна короткая фраза ≈ 1–3 с. Качество — черновое: годится понять смысл и как заготовка
для правки, не для публикации без проверки (см. README: что значат цифры оценки).
"""
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL = Path(__file__).parent / "models" / "ct_mt_v3"
CODES = {"kt": ("crh_Latn", "rus_Cyrl"), "ru": ("rus_Cyrl", "crh_Latn")}

_tok = _model = None


def load():
    global _tok, _model
    if _model is None:
        _tok = AutoTokenizer.from_pretrained(MODEL)
        _model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, torch_dtype=torch.float32).eval()
        torch.set_num_threads(max(1, torch.get_num_threads()))
    return _tok, _model


def translate(texts, src="kt", beams=4, max_len=200):
    tok, model = load()
    sl, tl = CODES[src]
    tok.src_lang = sl
    out = []
    for i in range(0, len(texts), 8):
        enc = tok(texts[i:i + 8], return_tensors="pt", padding=True, truncation=True, max_length=max_len)
        with torch.inference_mode():
            gen = model.generate(**enc, forced_bos_token_id=tok.convert_tokens_to_ids(tl), num_beams=beams,
                                 max_new_tokens=max_len)
        out += tok.batch_decode(gen, skip_special_tokens=True)
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) < 2 or sys.argv[1] not in CODES:
        print(__doc__)
        return
    src = sys.argv[1]
    if len(sys.argv) > 3 and sys.argv[2] == "-f":
        lines = Path(sys.argv[3]).read_text(encoding="utf-8").splitlines()
        res = iter(translate([l for l in lines if l.strip()], src))
        for l in lines:
            print(next(res) if l.strip() else "")
    elif len(sys.argv) > 2:
        print(translate([" ".join(sys.argv[2:])], src)[0])
    else:
        sys.stdin.reconfigure(encoding="utf-8")
        load()
        print("Пишите строку (пустая — выход):")
        for line in sys.stdin:
            if not line.strip():
                break
            print("→", translate([line.strip()], src)[0], flush=True)


if __name__ == "__main__":
    main()
