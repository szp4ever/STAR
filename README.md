# STAR: Structure-aware Token Highlighter with Gap Bridging for Enhancing Multimodal Large Language Models

## Abstract

Multimodal large language models (MLLMs) have emerged as a dominant paradigm for multimodal reasoning by integrating visual perception with language understanding. Despite the progress, the performance of recent approaches remains unsatisfactory due to potential background visual tokens irrelevant to textual queries and the knowledge gap between queries and proper reasoning. Towards this end, we propose a novel approach named Structure-aware Token Highlighter with Gap Bridging (STAR) to enhance MLLM reasoning. The core of our proposed STAR is to enhance both visual and textual tokens from the perspective of cross-modal relation exploration and knowledge gap bridging, respectively. In particular, we first build a query-conditioned graph to capture the affinity relationships among visual tokens in the context. More importantly, we build a structure-aware token highlighter, which measures the relevance of visual tokens to queries to amplify the positive signals while restraining negative ones. In addition, we estimate the latent knowledge gap in existing textual tokens using the cross-attention mechanism, which guides the incorporation of new bridging tokens from a dynamic knowledge token bank for an enhanced reasoning trajectory. Extensive experiments on benchmark datasets validate the effectiveness of the proposed STAR in comparison to competitive baselines. 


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

To add the question-conditioned affinity graph to an existing visual checkpoint,
train the graph while keeping the loaded visual scorer and backbone frozen.
Use the matching visual training configuration and a separate run directory.

```bash
python train_vqa.py \
  --config configs/vqa_llava15_13b_v16.py \
  --init-affinity-from work_dirs/run_final/13b_v16_run1/best.pth \
  --work_dir work_dirs/run_final \
  --run_name 13b_v16_affinity
```

Pass the resulting visual checkpoint to the existing training and evaluation
commands to enable the graph automatically. Use `--affinity-graph` when training
the full visual branch with the graph from scratch.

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
