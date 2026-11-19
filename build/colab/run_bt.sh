#!/bin/bash
# Обратный перевод в Colab: !bash /content/run_bt.sh   (Диск подключён, kt_src.txt.gz загружен в /content или уже на Диске)
# Продолжает с места после обрыва (готовые куски на Диске пропускаются). Работает В ЯЧЕЙКЕ, не в фоне.
D=/content/drive/MyDrive/ct_mt
C=$D/colab
mkdir -p $C
for f in kt_src.txt.gz bt_translate.py; do
  if [ -f /content/$f ]; then cp -f /content/$f $C/; else cp -f $C/$f /content/; fi
done
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd /content && gunzip -kf kt_src.txt.gz
pip -q install sentencepiece
TQDM_DISABLE=1 python /content/bt_translate.py 2>&1 | grep --line-buffered -v -e Warning -e max_new_tokens | tee -a $D/log_bt.txt
ls $D/bt_out | wc -l
