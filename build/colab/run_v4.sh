#!/bin/bash
# Раунд 4 в Colab КУСКАМИ: !bash /content/run_v4.sh   (Диск подключён, обратный перевод готов: MyDrive/ct_mt/bt_out)
# Старт с весов раунда 3 (out_v3/model), данные pairs_v4 = pairs_v3b (v3 + словари после 14.11, тест тот же) + обратный перевод (только РУ→КТ).
# Каждый запуск — не больше SEG_STEPS шагов (~1 ч на T4); следующий продолжает с MyDrive/ct_mt/ckpt_v4.
# Обучение идёт В ЯЧЕЙКЕ (не nohup): фоновый процесс без работающей ячейки Colab считает простоем.
D=/content/drive/MyDrive/ct_mt
C=$D/colab
mkdir -p $C
for f in pairs_v3b.tsv.gz train_nllb.py bt_merge.py; do
  if [ -f /content/$f ]; then cp -f /content/$f $C/; else cp -f $C/$f /content/; fi
done
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd /content && gunzip -kf pairs_v3b.tsv.gz
if [ ! -f $C/pairs_v4.tsv.gz ]; then
  python /content/bt_merge.py /content/pairs_v3b.tsv $D/bt_out /content/pairs_v4.tsv | tee -a $D/log_v4.txt
  gzip -kf /content/pairs_v4.tsv && cp -f /content/pairs_v4.tsv.gz $C/
else
  cp -f $C/pairs_v4.tsv.gz /content/ && gunzip -kf /content/pairs_v4.tsv.gz
fi
pip -q install sacrebleu sentencepiece
ls -la $D/ckpt_v4 2>/dev/null
PYTHONUNBUFFERED=1 TQDM_DISABLE=1 GRAD_ACC=${GRAD_ACC:-2} KT_CODE=crh_Latn EPOCHS=1 LR=5e-5 DATA=/content/pairs_v4.tsv OUT_DIR=$D/out_v4 \
  INIT_MODEL=$D/out_v3/model CKPT_DIR=$D/ckpt_v4 LOCAL_CKPT=/content/ckpt_local SAVE_STEPS=3000 \
  SEG_STEPS=${SEG_STEPS:-12000} \
  python /content/train_nllb.py 2>&1 | grep --line-buffered -v -e Warning -e max_new_tokens -e text_generation | tee -a $D/log_v4.txt
sync
ls -la $D/ckpt_v4/*/ 2>/dev/null
