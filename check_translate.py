"""
Переводчик с проверкой — те же правила, что у гибрида, но без ИИ и без интернета:

  1. модель выдаёт не один перевод, а N лучших кандидатов (лучевой поиск);
  2. похожая пара из памяти переводов (ct_morph/tm.py, только train) добавляется кандидатом;
  3. каждый кандидат проверяется:
       написание — анализатор ct_morph (check_kt: нет в словарях основы, гармония, к/къ, г/гъ…) — только РУ→КТ;
       смысл — словари (check_meaning: крымскотатарское слово, которого нет в русской стороне по значению);
       пропуски — обратный перевод кандидата и сравнение с исходником (chrF);
  4. выбирается кандидат с лучшей суммой баллов, к нему — пометки, где переводу верить нельзя.

  venv\\Scripts\\python check_translate.py ru "Я иду домой."
  venv\\Scripts\\python check_translate.py kt "Мен эвге кетем." -v        -v: все кандидаты с баллами
  venv\\Scripts\\python check_translate.py ru -f вход.txt > выход.txt

Веса баллов подобраны на проверочной части (dev) пар — build/tune_check.py, файл check_weights.json.

Замер 19.11 (dev 150+150, 55 предложений гибрида): ни написание, ни смысл, ни обратный перевод,
ни выбор по согласию кандидатов (MBR) не обгоняют первый вариант модели устойчиво — подобранные веса
нулевые, поэтому выбирается вариант модели, а проверки работают как ПОМЕТКИ (где переводу не верить).
Оракул по тем же кандидатам выше на 10–12 chrF, но это в основном шум выбора между почти одинаковыми
вариантами луча; реальный выигрыш — от выбора с пониманием (ИИ в сессии, как гибрид) или от данных.
"""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import torch
import sacrebleu

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "D:/Claude/ct_morph")
import translate as T  # noqa: E402

WEIGHTS_FILE = HERE / "check_weights.json"
DEFAULT_W = {"lp": 1.0, "back": 2.0, "spell": 0.5, "meaning": 0.3, "len": 0.0}
N_BEST = 8


@dataclass
class Cand:
    text: str
    lp: float = 0.0                 # средний логарифм вероятности модели на токен
    origin: str = "модель"
    back: str = ""
    back_chrf: float = 0.0
    spell: list = field(default_factory=list)
    meaning: list = field(default_factory=list)
    score: float = 0.0

    def feats(self, src_text: str) -> dict:
        ls, lc = len(src_text.split()), len(self.text.split())
        return {"lp": self.lp, "back": self.back_chrf / 100, "spell": -len(self.spell),
                "meaning": -len(self.meaning), "len": -abs(lc - ls) / max(ls, 1)}


def _norm(s: str) -> str:
    return re.sub(r"[^\w]+", " ", s.lower()).strip()


def nbest(texts: list[str], src: str, n: int = N_BEST, max_len: int = 200) -> list[list[Cand]]:
    tok, model = T.load()
    sl, tl = T.CODES[src]
    tok.src_lang = sl
    out = []
    for i in range(0, len(texts), 4):
        batch = texts[i:i + 4]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_len)
        with torch.inference_mode():
            g = model.generate(**enc, forced_bos_token_id=tok.convert_tokens_to_ids(tl), num_beams=n,
                               num_return_sequences=n, max_new_tokens=max_len, output_scores=True,
                               return_dict_in_generate=True)
        dec = tok.batch_decode(g.sequences, skip_special_tokens=True)
        sc = g.sequences_scores.tolist()
        for j in range(len(batch)):
            seen, cs = set(), []
            for t, s in zip(dec[j * n:(j + 1) * n], sc[j * n:(j + 1) * n]):
                if t.strip() and _norm(t) not in seen:
                    seen.add(_norm(t))
                    cs.append(Cand(t.strip(), s))
            out.append(cs)
    return out


def force_score(src_texts: list[str], tgt_texts: list[str], src: str) -> list[float]:
    """Средний логарифм вероятности модели для заданного перевода (для кандидатов не из лучевого поиска)."""
    tok, model = T.load()
    sl, tl = T.CODES[src]
    tok.src_lang, tok.tgt_lang = sl, tl
    res = []
    for s, t in zip(src_texts, tgt_texts):
        enc = tok(s, text_target=t, return_tensors="pt", truncation=True, max_length=200)
        with torch.inference_mode():
            loss = model(**enc).loss.item()
        res.append(-loss)
    return res


def tm_candidate(text: str, src: str) -> str | None:
    """Пара из памяти переводов, чья исходная сторона почти совпадает с текстом (chrF ≥ 80)."""
    from ct_morph import tm
    ex = tm.search(text, "ru-kt" if src == "ru" else "kt-ru", k=3)
    side, other = ("ru", "kt") if src == "ru" else ("kt", "ru")
    best = None
    for e in ex:
        c = sacrebleu.sentence_chrf(_norm(e[side]), [_norm(text)]).score
        if c >= 80 and (best is None or c > best[0]):
            best = (c, e[other])
    return best[1] if best else None


def check(src_text: str, cands: list[Cand], src: str):
    from ct_morph.translator import check_kt, check_meaning
    other = "kt" if src == "ru" else "ru"
    backs = T.translate([c.text for c in cands], other, beams=2)
    for c, b in zip(cands, backs):
        c.back = b
        c.back_chrf = sacrebleu.sentence_chrf(b, [src_text]).score
        if src == "ru":
            c.spell = check_kt(c.text)
            c.meaning = check_meaning(c.text, src_text)
        else:
            c.meaning = check_meaning(src_text, c.text)


def weights() -> dict:
    try:
        return {**DEFAULT_W, **json.loads(WEIGHTS_FILE.read_text(encoding="utf-8"))}
    except (OSError, ValueError):
        return dict(DEFAULT_W)


def rank(src_text: str, cands: list[Cand], w: dict) -> list[Cand]:
    for c in cands:
        f = c.feats(src_text)
        c.score = sum(w[k] * f[k] for k in w)
    return sorted(cands, key=lambda c: -c.score)


def candidates(texts: list[str], src: str, use_tm: bool = True) -> list[list[Cand]]:
    allc = nbest(texts, src)
    for text, cs in zip(texts, allc):
        if use_tm and (t := tm_candidate(text, src)) and _norm(t) not in {_norm(c.text) for c in cs}:
            cs.append(Cand(t, force_score([text], [t], src)[0], "память переводов"))
        check(text, cs, src)
    return allc


def flags(src_text: str, c: Cand) -> list[str]:
    f = []
    f += [f"написание: {x}" for x in c.spell]
    f += [f"смысл: {x}" for x in c.meaning]
    if c.back_chrf < 40:
        f.append(f"возможен пропуск или искажение — обратный перевод: «{c.back}»")
    return f


def translate_checked(texts: list[str], src: str, verbose: bool = False) -> list[tuple[Cand, list[str], list[Cand]]]:
    w = weights()
    out = []
    for text, cs in zip(texts, candidates(texts, src)):
        r = rank(text, cs, w)
        out.append((r[0], flags(text, r[0]), r))
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    args = [a for a in sys.argv[1:] if a != "-v"]
    verbose = "-v" in sys.argv
    if not args or args[0] not in T.CODES:
        print(__doc__)
        return
    src = args[0]
    if len(args) > 2 and args[1] == "-f":
        lines = Path(args[2]).read_text(encoding="utf-8").splitlines()
        res = iter(translate_checked([l for l in lines if l.strip()], src))
        for l in lines:
            if not l.strip():
                print()
                continue
            best, fl, _ = next(res)
            print(best.text + ("\t" + " | ".join(fl) if fl else ""))
        return
    text = " ".join(args[1:])
    best, fl, ranked = translate_checked([text], src)[0]
    print(best.text)
    for x in fl:
        print("  ⚠", x)
    if verbose:
        print("\nкандидаты:")
        for c in ranked:
            print(f"  {c.score:6.2f}  lp {c.lp:5.2f}  обр {c.back_chrf:5.1f}  напис {len(c.spell)}  смысл {len(c.meaning)}"
                  f"  [{c.origin}]  {c.text}")


if __name__ == "__main__":
    main()
