#!/bin/bash
# Раунд tat_Cyrl в Colab КУСКАМИ: !bash /content/run_tat.sh   (Диск подключён)
# Каждый запуск — не больше SEG_STEPS шагов (~1 ч на T4), веса fp16 на Диск каждые 3000 шагов и в конце куска.
# Следующий запуск (даже на новой машине) продолжает с MyDrive/ct_mt/ckpt_tat. Всего 2 эпохи ≈ 44 тыс. шагов.
# Обучение идёт В ЯЧЕЙКЕ (не nohup): фоновый процесс без работающей ячейки Colab считает простоем.
D=/content/drive/MyDrive/ct_mt
C=$D/colab   # данные и скрипт лежат на Диске, чтобы не загружать их на каждую новую машину
mkdir -p $C
for f in pairs_v3.tsv.gz train_nllb.py; do
  if [ -f /content/$f ]; then cp -f /content/$f $C/; else cp -f $C/$f /content/; fi
done
df -h /content/drive | tail -1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd /content && gunzip -kf pairs_v3.tsv.gz
pip -q install sacrebleu sentencepiece
ls -la $D/ckpt_tat 2>/dev/null
TQDM_DISABLE=1 KT_CODE=tat_Cyrl EPOCHS=2 DATA=/content/pairs_v3.tsv OUT_DIR=$D/out_tat \
  CKPT_DIR=$D/ckpt_tat LOCAL_CKPT=/content/ckpt_local SAVE_STEPS=3000 SEG_STEPS=${SEG_STEPS:-12000} \
  python /content/train_nllb.py 2>&1 | grep --line-buffered -v -e Warning -e max_new_tokens -e text_generation | tee -a $D/log_tat.txt
sync
ls -la $D/ckpt_tat/*/ 2>/dev/null
