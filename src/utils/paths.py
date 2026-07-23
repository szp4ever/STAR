"""Resolve model and dataset paths: CLI > env > config literals > hub fallback.

Env (optional unless training without literals):
  GNNLLAVA_MODEL_PATH     - HF snapshot directory (after CLI)
  GNNLLAVA_MODEL_ROOT     - parent directory; join with config model_local_dir
  GNNLLAVA_MODEL_HUB      - Hugging Face repo id if no local path
  GNNLLAVA_DATA_PATH      - full path to LLaVA-Instruct JSON
  GNNLLAVA_IMAGE_ROOT     - full path to COCO train2017 (or image folder)
  GNNLLAVA_DATA_ROOT      - dataset root; JSON at ROOT / data_relpath, images at ROOT / image_relpath
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Optional


def _s(x: Any) -> str:
    if x is None:
        return ""
    return str(x).strip()


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if isinstance(cfg, Mapping):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _cfg_set(cfg: Any, key: str, value: Any) -> None:
    if isinstance(cfg, MutableMapping):
        cfg[key] = value
    else:
        setattr(cfg, key, value)


def resolve_pretrained_model_path(
    *,
    cli: Optional[str] = None,
    cfg: Optional[Any] = None,
) -> str:
    if _s(cli):
        return _s(cli)
    env_mp = _s(os.environ.get("GNNLLAVA_MODEL_PATH"))
    if env_mp:
        return env_mp
    root = _s(os.environ.get("GNNLLAVA_MODEL_ROOT"))
    if root:
        sub = "llava-1.5-7b-hf"
        if cfg is not None:
            sub = _s(_cfg_get(cfg, "model_local_dir")) or sub
        return str(Path(root) / sub)
    if cfg is not None:
        mp = _s(_cfg_get(cfg, "model_path"))
        if mp:
            return mp
        hub = _s(_cfg_get(cfg, "model_hub_id"))
        if hub:
            return hub
    hub_env = _s(os.environ.get("GNNLLAVA_MODEL_HUB"))
    if hub_env:
        return hub_env
    return "llava-hf/llava-1.5-7b-hf"


def resolve_training_paths(
    cfg: Any,
    cli: Optional[Mapping[str, Optional[str]]] = None,
) -> None:
    cli = dict(cli or {})

    m_cli = _s(cli.get("model_path"))
    if m_cli:
        _cfg_set(cfg, "model_path", m_cli)
    elif _s(os.environ.get("GNNLLAVA_MODEL_PATH")):
        _cfg_set(cfg, "model_path", _s(os.environ.get("GNNLLAVA_MODEL_PATH")))
    elif _s(os.environ.get("GNNLLAVA_MODEL_ROOT")):
        root = Path(_s(os.environ.get("GNNLLAVA_MODEL_ROOT")))
        sub = _s(_cfg_get(cfg, "model_local_dir")) or "llava-1.5-7b-hf"
        _cfg_set(cfg, "model_path", str(root / sub))
    elif not _s(_cfg_get(cfg, "model_path")):
        _cfg_set(cfg, "model_path", resolve_pretrained_model_path(cli=None, cfg=cfg))

    dp_cli = _s(cli.get("data_path"))
    ir_cli = _s(cli.get("image_root"))
    dr_cli = _s(cli.get("data_root"))

    if dp_cli:
        _cfg_set(cfg, "data_path", dp_cli)
    elif _s(os.environ.get("GNNLLAVA_DATA_PATH")):
        _cfg_set(cfg, "data_path", _s(os.environ.get("GNNLLAVA_DATA_PATH")))
    elif dr_cli:
        rel = _s(_cfg_get(cfg, "data_relpath")) or "llava_instruct/llava_instruct_2k.json"
        _cfg_set(cfg, "data_path", str(Path(dr_cli) / rel))
    elif _s(os.environ.get("GNNLLAVA_DATA_ROOT")):
        root = Path(_s(os.environ.get("GNNLLAVA_DATA_ROOT")))
        rel = _s(_cfg_get(cfg, "data_relpath")) or "llava_instruct/llava_instruct_2k.json"
        _cfg_set(cfg, "data_path", str(root / rel))
    elif not _s(_cfg_get(cfg, "data_path")):
        raise ValueError(
            "Training data_path unset. Set GNNLLAVA_DATA_PATH, or GNNLLAVA_DATA_ROOT "
            "with config data_relpath, or pass --data-path / --data-root."
        )

    if ir_cli:
        _cfg_set(cfg, "image_root", ir_cli)
    elif _s(os.environ.get("GNNLLAVA_IMAGE_ROOT")):
        _cfg_set(cfg, "image_root", _s(os.environ.get("GNNLLAVA_IMAGE_ROOT")))
    elif dr_cli:
        rel = _s(_cfg_get(cfg, "image_relpath")) or "llava_instruct/train2017"
        _cfg_set(cfg, "image_root", str(Path(dr_cli) / rel))
    elif _s(os.environ.get("GNNLLAVA_DATA_ROOT")):
        root = Path(_s(os.environ.get("GNNLLAVA_DATA_ROOT")))
        rel = _s(_cfg_get(cfg, "image_relpath")) or "llava_instruct/train2017"
        _cfg_set(cfg, "image_root", str(root / rel))
    elif not _s(_cfg_get(cfg, "image_root")):
        raise ValueError(
            "Training image_root unset. Set GNNLLAVA_IMAGE_ROOT, or GNNLLAVA_DATA_ROOT "
            "with config image_relpath, or pass --image-root / --data-root."
        )
