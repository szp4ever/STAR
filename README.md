# TODO: Paper Title

## Abstract

TODO: Add the paper abstract here.

## Method

TODO: Add the method figure here.

```markdown
![Method Overview](assets/method.png)
```

## Environment

This project is based on LLaVA-1.5, PyTorch, PyG, and VLMEvalKit.

```bash
conda create -n score python=3.10 -y
conda activate score

pip install -r requirements.txt
pip install -r requirements-vlmeval.txt
```


Set model and data paths:

```bash
export GNNLLAVA_MODEL_ROOT=/path/to/models
export GNNLLAVA_DATA_ROOT=/path/to/data
```

## Training

Train the visual branch:

```bash
python train_vqa.py \
  --config configs/vqa_llava15_13b_v16.py \
  --work_dir work_dirs/run_final \
  --run_name 13b_v16_run1
```

Train the textual branch with the trained visual checkpoint:

```bash
python train_textual_vqa.py \
  --config configs/vqa_llava15_13b_v16.py \
  --work_dir work_dirs/textual \
  --run_name 13b_v16_textual_run1 \
  --visual-ckpt work_dirs/run_final/13b_v16_run1/best.pth
```

For the 7B model, replace the config with:

```bash
configs/vqa_llava15_7b_v16.py
```

## Evaluation

```bash
python eval_textual_vqa.py \
  --visual-ckpt work_dirs/run_final/13b_v16_run1/best.pth \
  --textual-ckpt work_dirs/textual/13b_v16_textual_run1/textual_epoch_2.pth
```

Evaluate selected datasets:

```bash
python eval_textual_vqa.py \
  --visual-ckpt work_dirs/run_final/13b_v16_run1/best.pth \
  --textual-ckpt work_dirs/textual/13b_v16_textual_run1/textual_epoch_2.pth \
  --data POPE MME MMBench_DEV_EN ScienceQA_VAL
```

Visual-only evaluation is kept for ablations:

```bash
python eval_vqa.py \
  --ckpt work_dirs/run_final/13b_v16_run1/best.pth \
  --benchmarks POPE MME MMBench_DEV_EN ScienceQA_VAL
```
