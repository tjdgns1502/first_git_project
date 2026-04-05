#!/usr/bin/env python3
"""
Step 1 smoke-test for GraphGPT activation inspection on PCQM4Mv2.

Goals:
- Load a *small* subset of PCQM4Mv2.
- Instantiate GraphGPT (from an official/local implementation).
- Discover transformer-like layers and hook the last 2 layers.
- Run one forward pass and print module names / tensor shapes / dtype / sample values.
- Save one batch of activations to disk.

This script is intentionally defensive because GraphGPT implementations can vary
in module layout and forward signatures.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import inspect
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from torch import nn
from torch_geometric.loader import DataLoader


def _load_pcqm4mv2(root: str):
    """Load PCQM4Mv2 from OGB-LSC with compatibility for class name variants."""
    try:
        from ogb.lsc import PCQM4Mv2Dataset  # type: ignore

        return PCQM4Mv2Dataset(root=root)
    except Exception:
        from ogb.lsc import PCQM4Mv2  # type: ignore

        return PCQM4Mv2(root=root)


def _import_model_class(module: str, class_name: str, module_file: Optional[str]) -> type:
    """Import a model class either from a python module or a .py file path."""
    if module_file:
        module_path = Path(module_file).resolve()
        spec = importlib.util.spec_from_file_location(module, module_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to import module from file: {module_file}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    else:
        mod = importlib.import_module(module)

    if not hasattr(mod, class_name):
        raise AttributeError(f"Class '{class_name}' not found in module '{module}'.")
    cls = getattr(mod, class_name)
    if not isinstance(cls, type):
        raise TypeError(f"{module}.{class_name} is not a class.")
    return cls


def _parse_model_kwargs(raw: str) -> Dict[str, Any]:
    if not raw:
        return {}
    return json.loads(raw)


def _guess_transformer_blocks(model: nn.Module) -> List[Tuple[str, nn.Module]]:
    """
    Heuristic discovery of transformer blocks.

    We prefer modules whose names look like:
    - ...layers.<idx>
    - ...blocks.<idx>
    - ...h.<idx>
    """
    candidates: List[Tuple[str, nn.Module]] = []
    for name, module in model.named_modules():
        lname = name.lower()
        if not name:
            continue
        looks_like_stack_elem = any(
            token in lname for token in ["layers.", "blocks.", "encoder.layer", "encoder.layers", ".h."]
        )
        if not looks_like_stack_elem:
            continue

        if isinstance(module, nn.ModuleList):
            continue

        has_attentionish_child = any(
            any(tag in child_name.lower() for tag in ["attn", "attention", "self_attn", "mha"])
            for child_name, _ in module.named_modules()
        )
        has_ffnish_child = any(
            any(tag in child_name.lower() for tag in ["mlp", "ffn", "feed_forward", "fc1", "fc2"])
            for child_name, _ in module.named_modules()
        )

        if has_attentionish_child or has_ffnish_child:
            candidates.append((name, module))

    # Deduplicate exact module objects while preserving order.
    seen = set()
    uniq: List[Tuple[str, nn.Module]] = []
    for name, module in candidates:
        if id(module) in seen:
            continue
        seen.add(id(module))
        uniq.append((name, module))
    return uniq


def _move_batch_to_device(batch: Any, device: torch.device) -> Any:
    if hasattr(batch, "to"):
        return batch.to(device)
    if isinstance(batch, dict):
        return {k: _move_batch_to_device(v, device) for k, v in batch.items()}
    if isinstance(batch, (list, tuple)):
        out = [_move_batch_to_device(x, device) for x in batch]
        return type(batch)(out)
    if isinstance(batch, torch.Tensor):
        return batch.to(device)
    return batch


def _build_forward_inputs(batch: Any, model: nn.Module) -> Dict[str, Any]:
    """
    Attempt to map a PyG Batch into model.forward kwargs by signature matching.

    Common graph keys:
    - x
    - edge_index
    - edge_attr
    - batch
    - ptr
    """
    sig = inspect.signature(model.forward)
    params = [p for p in sig.parameters.values() if p.name != "self"]

    if hasattr(batch, "to_dict"):
        bdict = batch.to_dict()
    elif isinstance(batch, dict):
        bdict = batch
    else:
        bdict = {}

    kwargs: Dict[str, Any] = {}
    for p in params:
        if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        if p.name in bdict:
            kwargs[p.name] = bdict[p.name]

    # Reasonable aliasing.
    aliases = {
        "node_feat": "x",
        "node_features": "x",
        "edge_feat": "edge_attr",
        "edge_features": "edge_attr",
        "edge_index": "edge_index",
        "batch": "batch",
    }
    for want, src in aliases.items():
        if want in [p.name for p in params] and want not in kwargs and src in bdict:
            kwargs[want] = bdict[src]

    # If forward accepts exactly one required arg and we couldn't map kwargs,
    # pass whole batch as that arg.
    required = [
        p
        for p in params
        if p.default is inspect._empty
        and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]
    if not kwargs and len(required) == 1:
        return {required[0].name: batch}

    return kwargs


def _flatten_tensor_candidate(x: Any) -> Optional[torch.Tensor]:
    if isinstance(x, torch.Tensor):
        return x
    if isinstance(x, (tuple, list)) and len(x) > 0 and isinstance(x[0], torch.Tensor):
        return x[0]
    if isinstance(x, dict):
        for k in ["hidden_states", "last_hidden_state", "x", "node_states", "node_repr"]:
            if k in x and isinstance(x[k], torch.Tensor):
                return x[k]
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect GraphGPT activations on a tiny PCQM4Mv2 subset.")
    parser.add_argument("--dataset-root", type=str, default="./data")
    parser.add_argument("--subset", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model-module", type=str, required=True, help="Python module path for GraphGPT model class.")
    parser.add_argument("--model-class", type=str, required=True, help="Model class name.")
    parser.add_argument("--model-file", type=str, default=None, help="Optional .py file path containing model class.")
    parser.add_argument("--model-kwargs", type=str, default="{}", help="JSON dict passed to model ctor.")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--save-path", type=str, default="./graphgpt_step1_batch.pt")
    args = parser.parse_args()

    device = torch.device(args.device)

    dataset = _load_pcqm4mv2(args.dataset_root)
    subset_indices = list(range(min(args.subset, len(dataset))))
    subset = dataset[subset_indices]
    loader = DataLoader(subset, batch_size=args.batch_size, shuffle=False)

    model_cls = _import_model_class(args.model_module, args.model_class, args.model_file)
    model_kwargs = _parse_model_kwargs(args.model_kwargs)
    model = model_cls(**model_kwargs)

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        print(f"[checkpoint] missing={len(missing)} unexpected={len(unexpected)}")

    model.to(device)
    model.eval()

    blocks = _guess_transformer_blocks(model)
    if len(blocks) < 2:
        print("[warn] Found fewer than 2 transformer-like blocks. Listing first 50 modules:")
        for i, (n, m) in enumerate(model.named_modules()):
            if i >= 50:
                break
            print(f"  - {n}: {m.__class__.__name__}")
        raise RuntimeError("Could not locate >=2 transformer-like blocks for activation hooks.")

    target_blocks = blocks[-2:]
    print("[info] Hooking last two transformer-like blocks:")
    for name, mod in target_blocks:
        print(f"  - {name}: {mod.__class__.__name__}")

    captures: Dict[str, torch.Tensor] = {}

    def _hook(name: str):
        def fn(_module: nn.Module, _inp: Tuple[Any, ...], out: Any):
            t = _flatten_tensor_candidate(out)
            if t is None:
                return
            captures[name] = t.detach().cpu()

        return fn

    handles = [mod.register_forward_hook(_hook(name)) for name, mod in target_blocks]

    batch = next(iter(loader))
    batch = _move_batch_to_device(batch, device)
    with torch.no_grad():
        kwargs = _build_forward_inputs(batch, model)
        output = model(**kwargs)

    for h in handles:
        h.remove()

    print("\n[forward output]")
    out_t = _flatten_tensor_candidate(output)
    if out_t is not None:
        print(f"  output tensor shape={tuple(out_t.shape)} dtype={out_t.dtype}")
        print(f"  sample={out_t.reshape(-1)[:8].tolist()}")
    else:
        print(f"  output type={type(output)}")

    print("\n[captured activations]")
    payload: Dict[str, Any] = {
        "module_names": [name for name, _ in target_blocks],
        "activations": {},
    }
    for name in [n for n, _ in target_blocks]:
        if name not in captures:
            print(f"  - {name}: [missing / non-tensor output]")
            continue
        t = captures[name]
        print(f"  - {name}: shape={tuple(t.shape)} dtype={t.dtype}")
        print(f"    sample={t.reshape(-1)[:8].tolist()}")
        payload["activations"][name] = t

    if hasattr(batch, "x") and hasattr(batch, "batch"):
        num_nodes = int(batch.x.shape[0])
        num_graphs = int(batch.batch.max().item() + 1) if batch.batch.numel() else 0
        print("\n[node-level definition]")
        print(
            "  Node-level activation := one hidden vector per row in batched node feature matrix `x`; "
            f"here num_nodes={num_nodes} across {num_graphs} graphs."
        )

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, save_path)
    print(f"\n[saved] {save_path}")


if __name__ == "__main__":
    main()
