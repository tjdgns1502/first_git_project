#!/usr/bin/env python3
"""
Step 2 extractor for GraphGPT activations on PCQM4Mv2.

Design:
- Reuses the same activation tensors validated in Step 1 (last 2 transformer-like blocks).
- Extracts node-level activations in chunks.
- Saves chunk .pt files + metadata JSON for SAE-compatible ingestion.

Notes:
- Edge-level activations are saved only if the hooked tensors include an explicit
  edge axis that can be mapped unambiguously; otherwise edge_acts are omitted.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import inspect
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
from torch_geometric.loader import DataLoader


def _load_pcqm4mv2(root: str):
    try:
        from ogb.lsc import PCQM4Mv2Dataset  # type: ignore

        return PCQM4Mv2Dataset(root=root)
    except Exception:
        from ogb.lsc import PCQM4Mv2  # type: ignore

        return PCQM4Mv2(root=root)


def _import_model_class(module: str, class_name: str, module_file: Optional[str]) -> type:
    if module_file:
        module_path = Path(module_file).resolve()
        spec = importlib.util.spec_from_file_location(module, module_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to import module from file: {module_file}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    else:
        mod = importlib.import_module(module)

    cls = getattr(mod, class_name)
    if not isinstance(cls, type):
        raise TypeError(f"{module}.{class_name} is not a class")
    return cls


def _guess_transformer_blocks(model: nn.Module) -> List[Tuple[str, nn.Module]]:
    out: List[Tuple[str, nn.Module]] = []
    for name, module in model.named_modules():
        lname = name.lower()
        if any(k in lname for k in ["layers.", "blocks.", "encoder.layer", "encoder.layers", ".h."]):
            if isinstance(module, nn.ModuleList):
                continue
            out.append((name, module))
    seen = set()
    uniq: List[Tuple[str, nn.Module]] = []
    for name, module in out:
        if id(module) in seen:
            continue
        seen.add(id(module))
        uniq.append((name, module))
    return uniq


def _move_to_device(x: Any, device: torch.device) -> Any:
    if isinstance(x, torch.Tensor):
        return x.to(device)
    if hasattr(x, "to"):
        return x.to(device)
    if isinstance(x, dict):
        return {k: _move_to_device(v, device) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        vals = [_move_to_device(v, device) for v in x]
        return type(x)(vals)
    return x


def _build_forward_inputs(batch: Any, model: nn.Module) -> Dict[str, Any]:
    sig = inspect.signature(model.forward)
    params = [p for p in sig.parameters.values() if p.name != "self"]

    bdict = batch.to_dict() if hasattr(batch, "to_dict") else (batch if isinstance(batch, dict) else {})
    kwargs: Dict[str, Any] = {}
    for p in params:
        if p.kind in (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL):
            continue
        if p.name in bdict:
            kwargs[p.name] = bdict[p.name]

    aliases = {
        "node_feat": "x",
        "node_features": "x",
        "edge_feat": "edge_attr",
        "edge_features": "edge_attr",
    }
    for need, src in aliases.items():
        if need in [p.name for p in params] and need not in kwargs and src in bdict:
            kwargs[need] = bdict[src]

    req = [
        p
        for p in params
        if p.default is inspect._empty
        and p.kind not in (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
    ]
    if not kwargs and len(req) == 1:
        return {req[0].name: batch}

    return kwargs


def _to_tensor(out: Any) -> Optional[torch.Tensor]:
    if isinstance(out, torch.Tensor):
        return out
    if isinstance(out, (tuple, list)) and len(out) > 0 and isinstance(out[0], torch.Tensor):
        return out[0]
    if isinstance(out, dict):
        for k in ["hidden_states", "last_hidden_state", "x", "node_states", "node_repr"]:
            if k in out and isinstance(out[k], torch.Tensor):
                return out[k]
    return None


def _print_stats(prefix: str, t: torch.Tensor) -> None:
    flat = t.reshape(-1).float()
    print(
        f"{prefix}: shape={tuple(t.shape)} dtype={t.dtype} mean={flat.mean().item():.6f} "
        f"std={flat.std(unbiased=False).item():.6f} sample={flat[:8].tolist()}"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Extract GraphGPT activations from PCQM4Mv2")
    p.add_argument("--dataset-root", type=str, default="./data")
    p.add_argument("--subset", type=int, default=10000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--model-module", type=str, required=True)
    p.add_argument("--model-class", type=str, required=True)
    p.add_argument("--model-file", type=str, default=None)
    p.add_argument("--model-kwargs", type=str, default="{}")
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--chunk-size-graphs", type=int, default=2000)
    p.add_argument("--out-dir", type=str, default="./graphgpt_activations")
    args = p.parse_args()

    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = _load_pcqm4mv2(args.dataset_root)
    subset_n = min(args.subset, len(dataset))
    indices = list(range(subset_n))
    subset = dataset[indices]
    loader = DataLoader(subset, batch_size=args.batch_size, shuffle=False)

    model_cls = _import_model_class(args.model_module, args.model_class, args.model_file)
    model = model_cls(**json.loads(args.model_kwargs))

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        model.load_state_dict(sd, strict=False)

    model.to(device)
    model.eval()

    blocks = _guess_transformer_blocks(model)
    if len(blocks) < 2:
        raise RuntimeError("Unable to locate at least 2 transformer-like blocks. Run step1 script first.")
    hook_names = [blocks[-2][0], blocks[-1][0]]
    hook_modules = [blocks[-2][1], blocks[-1][1]]
    print(f"Using activation hooks: {hook_names}")

    cap: Dict[str, torch.Tensor] = {}

    def _mk_hook(name: str):
        def fn(_m: nn.Module, _inp: Tuple[Any, ...], out: Any):
            t = _to_tensor(out)
            if t is not None:
                cap[name] = t.detach().cpu()

        return fn

    handles = [m.register_forward_hook(_mk_hook(n)) for n, m in zip(hook_names, hook_modules)]

    chunk_idx = 0
    seen_graphs = 0
    running_graph_ids: List[int] = []
    running_num_atoms: List[int] = []
    running_num_bonds: List[int] = []
    running_node_acts_lm2: List[torch.Tensor] = []
    running_node_acts_lm1: List[torch.Tensor] = []

    def _flush_chunk() -> None:
        nonlocal chunk_idx
        if not running_graph_ids:
            return

        node_lm2 = torch.cat(running_node_acts_lm2, dim=0)
        node_lm1 = torch.cat(running_node_acts_lm1, dim=0)
        _print_stats("node_acts_last_minus_2", node_lm2)
        _print_stats("node_acts_last_minus_1", node_lm1)

        chunk_file = out_dir / f"node_acts_chunk_{chunk_idx:05d}.pt"
        torch.save(
            {
                "module_names": hook_names,
                "node_acts_last_minus_2": node_lm2,
                "node_acts_last_minus_1": node_lm1,
                "edge_acts": None,
            },
            chunk_file,
        )

        meta = [
            {
                "molecule_idx": int(gid),
                "num_atoms": int(na),
                "num_bonds": int(nb),
                "chunk_file": chunk_file.name,
            }
            for gid, na, nb in zip(running_graph_ids, running_num_atoms, running_num_bonds)
        ]
        meta_file = out_dir / f"node_acts_chunk_{chunk_idx:05d}.json"
        meta_file.write_text(json.dumps(meta, indent=2))
        print(f"Saved {chunk_file} and {meta_file}")

        running_graph_ids.clear()
        running_num_atoms.clear()
        running_num_bonds.clear()
        running_node_acts_lm2.clear()
        running_node_acts_lm1.clear()
        chunk_idx += 1

    with torch.no_grad():
        for batch_id, batch in enumerate(loader):
            batch = _move_to_device(batch, device)
            kwargs = _build_forward_inputs(batch, model)
            _ = model(**kwargs)

            if hook_names[0] not in cap or hook_names[1] not in cap:
                raise RuntimeError(
                    "Expected hooks missing. Ensure Step 1 validated these exact modules and output types."
                )

            a2 = cap[hook_names[0]]  # [N, D] expected for node-level representations
            a1 = cap[hook_names[1]]

            if not (isinstance(a2, torch.Tensor) and isinstance(a1, torch.Tensor)):
                raise RuntimeError("Hooked outputs are not tensors.")

            if a2.ndim < 2 or a1.ndim < 2:
                raise RuntimeError(
                    "Hooked activations are not at least 2D; cannot interpret as node-level hidden states."
                )

            # Node-level definition used here:
            # one hidden vector per node row in the batched graph tensor.
            node_act2 = a2.reshape(a2.shape[0], -1)
            node_act1 = a1.reshape(a1.shape[0], -1)

            # Graph metadata from PyG Batch.
            if not hasattr(batch, "batch"):
                raise RuntimeError("Batch object has no `.batch`; cannot map nodes to graph ids.")
            graph_ids = batch.batch.detach().cpu()
            num_graphs_b = int(graph_ids.max().item() + 1) if graph_ids.numel() else 0

            for local_gid in range(num_graphs_b):
                mask = graph_ids == local_gid
                running_node_acts_lm2.append(node_act2[mask])
                running_node_acts_lm1.append(node_act1[mask])

                global_gid = seen_graphs + local_gid
                running_graph_ids.append(global_gid)
                running_num_atoms.append(int(mask.sum().item()))

                if hasattr(batch, "edge_index"):
                    src = batch.edge_index[0].detach().cpu()
                    edge_local = (graph_ids[src] == local_gid).sum().item()
                    running_num_bonds.append(int(edge_local))
                else:
                    running_num_bonds.append(-1)

            seen_graphs += num_graphs_b

            if len(running_graph_ids) >= args.chunk_size_graphs:
                _flush_chunk()

            if batch_id % 20 == 0:
                print(f"processed batches={batch_id}, seen_graphs={seen_graphs}")

    _flush_chunk()

    for h in handles:
        h.remove()

    print("Done. Edge activations skipped unless explicitly exposed by model output.")


if __name__ == "__main__":
    main()
