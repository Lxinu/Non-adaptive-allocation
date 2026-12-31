

import time 
import torch 
import torch.nn as nn 
from .sparsegpt import SparseGPT 
from .layerwrapper import WrappedGPT
from .data import get_loaders 
import numpy as np
from .utils import find_layers, return_given_alpha, check_outlier_mean
from .quant import *
from pdb import set_trace as st 
from .sparsity_set70 import SpectralSparsityManager
import os


# ---------------------------------------------------------------------------
# Unified model helpers: OPT / Mistral / OLMo (and LLaMA-compatible models)
# ---------------------------------------------------------------------------

import inspect


class _StopCalibrationForward(Exception):
    """Internal exception used to stop the model after capturing layer-0 input."""
    pass


def _get_model_type(model):
    return str(getattr(getattr(model, "config", None), "model_type", "")).lower()


def _resolve_device(value, fallback=None):
    """Convert Accelerate device-map values to torch.device."""
    if isinstance(value, torch.device):
        return value
    if isinstance(value, int):
        return torch.device(f"cuda:{value}")
    if isinstance(value, str):
        if value == "disk":
            return fallback
        if value.isdigit():
            return torch.device(f"cuda:{value}")
        return torch.device(value)
    return fallback


def _get_layers_and_prefix(model):
    """
    Return (transformer_layers, module_path).

    Supported common HF layouts:
      OPT:       model.model.decoder.layers
      LLaMA:     model.model.layers
      Mistral:   model.model.layers
      OLMo:      model.model.transformer.blocks / model.transformer.blocks
                 (layout varies with Transformers version)
    """
    candidates = [
        "model.decoder.layers",          # OPTForCausalLM
        "model.layers",                  # Llama/Mistral and newer OLMo variants
        "model.transformer.blocks",      # OLMoForCausalLM in common HF releases
        "transformer.blocks",            # alternate OLMo wrapper
        "model.blocks",
        "transformer.h",
        "gpt_neox.layers",
    ]

    for path in candidates:
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            continue
        if isinstance(obj, (nn.ModuleList, list, tuple)) and len(obj) > 0:
            return obj, path

    # Last-resort discovery for model variants whose layer path differs.
    for path, module in model.named_modules():
        if isinstance(module, nn.ModuleList) and len(module) > 0:
            first = module[0]
            if any(hasattr(first, attr) for attr in
                   ("self_attn", "attention", "attn", "att_proj")):
                return module, path

    raise ValueError(
        f"Cannot locate Transformer layers for model_type={_get_model_type(model)!r}, "
        f"class={model.__class__.__name__}. "
        "Please inspect model.named_modules() and add its layer path to "
        "_get_layers_and_prefix()."
    )


def _get_layer_device(model, layer_prefix, layer_idx, fallback=None):
    """Resolve a layer's device from hf_device_map, then from its parameters."""
    layer_path = f"{layer_prefix}.{layer_idx}" if layer_prefix else str(layer_idx)
    device_map = getattr(model, "hf_device_map", {}) or {}

    # Prefer the most specific matching map entry.
    matches = [
        (key, value) for key, value in device_map.items()
        if key == layer_path or layer_path.startswith(key + ".")
    ]
    if matches:
        key, value = max(matches, key=lambda item: len(item[0]))
        resolved = _resolve_device(value, fallback=fallback)
        if resolved is not None:
            return resolved

    layers, _ = _get_layers_and_prefix(model)
    try:
        param = next(layers[layer_idx].parameters())
        if param.device.type != "meta":
            return param.device
    except (StopIteration, IndexError):
        pass
    return _resolve_device(fallback, fallback=torch.device("cuda:0"))


def _get_input_device(model, fallback):
    """Find the input-embedding device for models loaded with device_map='auto'."""
    try:
        embedding = model.get_input_embeddings()
        if embedding is not None:
            device = embedding.weight.device
            if device.type != "meta":
                return device
    except (AttributeError, StopIteration):
        pass

    device_map = getattr(model, "hf_device_map", {}) or {}
    for key in (
        "model.embed_tokens",
        "model.decoder.embed_tokens",
        "model.transformer.wte",
        "transformer.wte",
        "model.wte",
    ):
        if key in device_map:
            resolved = _resolve_device(device_map[key], fallback=fallback)
            if resolved is not None:
                return resolved
    return _resolve_device(fallback, fallback=torch.device("cuda:0"))


def _move_nested_to_device(value, device):
    """Move tensors nested in tuples/lists/dicts while preserving their structure."""
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(_move_nested_to_device(v, device) for v in value)
    if isinstance(value, list):
        return [_move_nested_to_device(v, device) for v in value]
    if isinstance(value, dict):
        return {k: _move_nested_to_device(v, device) for k, v in value.items()}
    return value


def _extract_hidden_states(layer_output):
    """Normalize HF decoder-layer outputs to a hidden-state tensor."""
    if torch.is_tensor(layer_output):
        return layer_output
    if isinstance(layer_output, (tuple, list)):
        return layer_output[0]
    if hasattr(layer_output, "last_hidden_state"):
        return layer_output.last_hidden_state
    raise TypeError(
        f"Unsupported decoder layer output type: {type(layer_output).__name__}"
    )


def _forward_layer(model, layers, layer_idx, layer, hidden_states,
                   layer_args=None, layer_kwargs=None):
    """
    Run one decoder layer with only the arguments accepted by that layer.

    This avoids assuming that every architecture accepts position_ids (OPT does
    not), while preserving additional arguments captured from OLMo/Mistral
    implementations (for example cache_position or position_embeddings).
    """
    _, layer_prefix = _get_layers_and_prefix(model)
    layer_device = _get_layer_device(
        model, layer_prefix, layer_idx, fallback=hidden_states.device
    )

    moved_args = _move_nested_to_device(tuple(layer_args or ()), layer_device)
    moved_kwargs = _move_nested_to_device(dict(layer_kwargs or {}), layer_device)
    moved_hidden = hidden_states.to(layer_device)

    try:
        signature = inspect.signature(layer.forward)
        accepts_kwargs = any(
            p.kind == inspect.Parameter.VAR_KEYWORD
            for p in signature.parameters.values()
        )
        if not accepts_kwargs:
            moved_kwargs = {
                key: value for key, value in moved_kwargs.items()
                if key in signature.parameters
            }
    except (TypeError, ValueError):
        # Some wrapped/compiled modules do not expose a Python signature.
        pass

    output = layer(moved_hidden, *moved_args, **moved_kwargs)
    output = _extract_hidden_states(output)

    # Keep the calibration buffers on their original device. The next layer's
    # input is moved to that layer's device by this function.
    return output.to(hidden_states.device)


@torch.no_grad()
def _prepare_calibration_input_unified(model, dataloader, device, nsamples):
    """
    Architecture-independent calibration capture.

    Captures the hidden state entering the first Transformer block plus the
    exact keyword/positional arguments that the model passed to that block.
    This works for OPT, Mistral and supported Hugging Face OLMo layouts.
    """
    layers, layer_prefix = _get_layers_and_prefix(model)
    first_device = _get_layer_device(
        model, layer_prefix, 0, fallback=device
    )
    input_device = _get_input_device(model, fallback=device)

    captured_hidden = []
    cache = {"args": (), "kwargs": {}}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, hidden_states, *args, **kwargs):
            hidden = hidden_states.detach()
            if hidden.dim() == 3:
                for sample in hidden:
                    if len(captured_hidden) < nsamples:
                        captured_hidden.append(sample.to(first_device).clone())
            else:
                captured_hidden.append(hidden.to(first_device).clone())

            if not cache["kwargs"]:
                cache["args"] = tuple(
                    _move_nested_to_device(arg, first_device) for arg in args
                )
                cache["kwargs"] = {
                    key: _move_nested_to_device(value, first_device)
                    for key, value in kwargs.items()
                }
            raise _StopCalibrationForward()

    original_layer = layers[0]
    old_use_cache = getattr(model.config, "use_cache", None)
    if old_use_cache is not None:
        model.config.use_cache = False

    layers[0] = Catcher(original_layer)
    try:
        for batch in dataloader:
            if len(captured_hidden) >= nsamples:
                break
            input_ids = batch[0] if isinstance(batch, (tuple, list)) else batch
            if isinstance(input_ids, dict):
                input_ids = input_ids.get("input_ids")
            if input_ids is None:
                raise ValueError("Calibration batch does not contain input_ids.")

            try:
                model(input_ids.to(input_device))
            except _StopCalibrationForward:
                pass
    finally:
        layers[0] = original_layer
        if old_use_cache is not None:
            model.config.use_cache = old_use_cache

    if len(captured_hidden) < nsamples:
        raise RuntimeError(
            f"Calibration capture collected {len(captured_hidden)} samples, "
            f"but nsamples={nsamples} was requested."
        )

    inps = torch.stack(captured_hidden[:nsamples], dim=0)
    outs = torch.zeros_like(inps)

    layer_kwargs = dict(cache["kwargs"])
    attention_mask = layer_kwargs.get("attention_mask")
    position_ids = layer_kwargs.get("position_ids")
    layer_args = tuple(cache["args"])

    return (
        inps, outs, attention_mask, position_ids,
        layer_args, layer_kwargs
    )


def _empty_cuda_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def get_dlp_ratios(args, model, tokenizer, device=torch.device("cuda:0"), prune_n=0, prune_m=0):  
    all_layer_ratio=[]
    use_cache = model.config.use_cache 
    model.config.use_cache = False 

    print("loading calibdation data")
    dataloader, _ = get_loaders("c4",nsamples=args.nsamples,seed=args.seed,seqlen=2048,tokenizer=tokenizer)
    print("dataset loading complete")

    inps, outs, attention_mask, position_ids, layer_args, layer_kwargs = _prepare_calibration_input_unified(model, dataloader, device, args.nsamples)

    layers, _layer_prefix = _get_layers_and_prefix(model)

    layer_score = []
    
    for i in range(len(layers)):
        layer = layers[i]

        subset = find_layers(layer)

        wrapped_layers = {}
        for name in subset:
            wrapped_layers[name] = WrappedGPT(subset[name])

        def add_batch(name):
            def tmp(_, inp, out):
                wrapped_layers[name].add_batch(inp[0].data, out.data)
            return tmp

        handles = []
        for name in wrapped_layers:
            handles.append(subset[name].register_forward_hook(add_batch(name)))
        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = _forward_layer(model, layers, i, layer, inps[j].unsqueeze(0), layer_args, layer_kwargs)
        for h in handles:
            h.remove()
            
        layer_wmetric=[]
        
        for name in subset:
            # print(f"pruning layer {i} name {name}")
            W_metric = torch.abs(subset[name].weight.data) * torch.sqrt(wrapped_layers[name].scaler_row.reshape((1,-1)))
            layer_wmetric.append(W_metric)    
                
        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = _forward_layer(model, layers, i, layer, inps[j].unsqueeze(0), layer_args, layer_kwargs)
        inps, outs = outs, inps
        
        layer_wmetric = torch.cat([torch.flatten(x.cpu()) for x in layer_wmetric])
        strategy_score = torch.mean(layer_wmetric.float())
        layer_score.append(torch.abs(strategy_score))


    total_conn = sum(layer_score)
    ratio_conn = [1 - layer / total_conn for layer in layer_score]     
    

    imp_ratios = torch.tensor(ratio_conn)
    min_ratio = torch.min(imp_ratios)
    max_ratio = torch.max(imp_ratios)
    scaled_ratios = (imp_ratios - min_ratio) * (1/(max_ratio - min_ratio)*args.alpha*2)
    all_layer_ratio = (scaled_ratios - torch.mean(scaled_ratios) + (1-args.sparsity_ratio)).tolist()
    
    model.config.use_cache = use_cache 
    torch.cuda.empty_cache()
    
    print(all_layer_ratio)
    return all_layer_ratio


def get_dlp_structure_ratios(args, model, tokenizer, device=torch.device("cuda:0"), prune_n=0, prune_m=0):
    use_cache = model.config.use_cache 
    model.config.use_cache = False 

    print("loading calibdation data")
    
    dataloader, _ = get_loaders("c4",nsamples=args.nsamples,seed=args.seed,seqlen=2048,tokenizer=tokenizer)
    print("dataset loading complete")
    with torch.no_grad():
        inps, outs, attention_mask, position_ids, layer_args, layer_kwargs = _prepare_calibration_input_unified(model, dataloader, device, args.nsamples)

    # print ("inps",inps)
    layers, _layer_prefix = _get_layers_and_prefix(model)

    layer_score = {}
    
    for i in range(len(layers)):
        layer = layers[i]

        subset = find_layers(layer)

        wrapped_layers = {}
        for name in subset:
            wrapped_layers[name] = WrappedGPT(subset[name])

        def add_batch(name):
            def tmp(_, inp, out):
                wrapped_layers[name].add_batch(inp[0].data, out.data)
            return tmp

        handles = []
        for name in wrapped_layers:
            handles.append(subset[name].register_forward_hook(add_batch(name)))
        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = _forward_layer(model, layers, i, layer, inps[j].unsqueeze(0), layer_args, layer_kwargs)
        for h in handles:
            h.remove()
            
            
        layer_wmetric=[]

        for name in subset:
       
            # print(f"pruning layer {i} name {name}")
            W_metric = torch.abs(subset[name].weight.data) * torch.sqrt(wrapped_layers[name].scaler_row.reshape((1,-1)))

            # activation_data=torch.sqrt(wrapped_layers[name].scaler_row.reshape((1,-1)))
            layer_wmetric.append(W_metric)    
                
        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = _forward_layer(model, layers, i, layer, inps[j].unsqueeze(0), layer_args, layer_kwargs)
        inps, outs = outs, inps
        
        layer_wmetric = torch.cat([torch.flatten(x.cpu()) for x in layer_wmetric])
        # metric_conn[i] = layer_wmetric
        
        if args.strategy == "sum":
            strategy_score = torch.sum(layer_wmetric.float())
        elif args.strategy == "mean":
            strategy_score = torch.mean(layer_wmetric.float())
        elif args.strategy == "max":
            strategy_score = torch.max(layer_wmetric.float())
        elif args.strategy == "median":
            strategy_score = torch.median(layer_wmetric.float())
        elif args.strategy == "std":
            strategy_score = torch.std(layer_wmetric.float())
        elif args.strategy == "var":
            strategy_score = torch.var(layer_wmetric.float())    
        
        per_layer_score = torch.sum(torch.abs(strategy_score))
        layer_score[i] = per_layer_score
    
    

    total_conn = sum(layer_score.values())        
    ratio_conn = {}
    for layer in layer_score:
        conn_ratio = layer_score[layer] / total_conn
        ratio_conn[layer] = 1 - conn_ratio


    imp_ratios = torch.tensor(list(ratio_conn.values()))
    min_ratio = torch.min(imp_ratios)
    max_ratio = torch.max(imp_ratios)
    scaled_ratios = (imp_ratios - min_ratio) * (1/(max_ratio - min_ratio)*args.alpha*2)
    all_layer_ratio = (scaled_ratios - torch.mean(scaled_ratios) + (1-args.sparsity_ratio)).tolist()
    
    all_layer_ratio = np.array(all_layer_ratio)
    all_layer_ratio=np.round(all_layer_ratio)
    all_layer_ratio=prune_n - all_layer_ratio
    print("all_layer_ratio:{}".format(all_layer_ratio))
    model.config.use_cache = use_cache
    _empty_cuda_cache()
    return all_layer_ratio.tolist()


def prune_mag_dlp(args, model, tokenizer,  device=torch.device("cuda:0"), imp_ratio=None, prune_n=0, prune_m=0):  
    time_total = 0
    
    layers, _layer_prefix = _get_layers_and_prefix(model)
    
    for i in range(len(layers)):
        layer = layers[i]
        subset = find_layers(layer)
        
        time_start = time.time()
        
        for name in subset:
            layer_sparsity_ratio= 1 - imp_ratio[i]
            if layer_sparsity_ratio <= 0:
                layer_sparsity_ratio = 0.01
            W = subset[name].weight.data 
            W_metric = torch.abs(W)
            if prune_n != 0:
                W_mask = (torch.zeros_like(W)==1)
                for ii in range(W_metric.shape[1]):
                    if ii % prune_m == 0:
                        tmp = W_metric[:,ii:(ii+prune_m)].float()
                        W_mask.scatter_(1,ii+torch.topk(tmp, prune_n,dim=1, largest=False)[1], True)
            else:
                thresh = torch.sort(W_metric.flatten().cuda())[0][int(W.numel()*layer_sparsity_ratio)].cpu()
                W_mask = (W_metric<=thresh)

            W[W_mask] = 0
        time_end = time.time()
        time_total += time_end - time_start
    print(f"time_total: {time_total}")


def prune_wanda_dlp(args, model, tokenizer,  device=torch.device("cuda:0"), imp_ratio=None, prune_n=0, prune_m=0):
    time_total = 0
    
    use_cache = model.config.use_cache 
    model.config.use_cache = False 

    print("loading calibdation data")
    dataloader, _ = get_loaders("c4",nsamples=args.nsamples,seed=args.seed,seqlen=2048,tokenizer=tokenizer)
    print("dataset loading complete")
    
    inps, outs, attention_mask, position_ids, layer_args, layer_kwargs = _prepare_calibration_input_unified(model, dataloader, device, args.nsamples)

    layers, _layer_prefix = _get_layers_and_prefix(model)

    for i in range(len(layers)):
        layer = layers[i]
        subset = find_layers(layer)

        wrapped_layers = {}
        for name in subset:
            wrapped_layers[name] = WrappedGPT(subset[name])

        def add_batch(name):
            def tmp(_, inp, out):
                wrapped_layers[name].add_batch(inp[0].data, out.data)
            return tmp

        handles = []
        for name in wrapped_layers:
            handles.append(subset[name].register_forward_hook(add_batch(name)))
        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = _forward_layer(model, layers, i, layer, inps[j].unsqueeze(0), layer_args, layer_kwargs)
        for h in handles:
            h.remove()
        time_start = time.time()
        for name in subset:
            # print(f"pruning layer {i} name {name}")
            W_metric = torch.abs(subset[name].weight.data) * torch.sqrt(wrapped_layers[name].scaler_row.reshape((1,-1)))

            layer_sparsity_ratio= 1-imp_ratio[i]
            
            if layer_sparsity_ratio<=0:
                layer_sparsity_ratio=0.01

            W_mask = (torch.zeros_like(W_metric) == 1)  ## initialize a mask to be all False
            if prune_n != 0:
                # structured n:m sparsity
                for ii in range(W_metric.shape[1]):
                    if ii % prune_m == 0:
                        tmp = W_metric[:,ii:(ii+prune_m)].float()
                        W_mask.scatter_(1,ii+torch.topk(tmp, prune_n,dim=1, largest=False)[1], True)
            else:
                sort_res = torch.sort(W_metric, dim=-1, stable=True)

                if args.use_variant:
                    # wanda variant 
                    tmp_metric = torch.cumsum(sort_res[0], dim=1)
                    sum_before = W_metric.sum(dim=1)

                    alpha = 0.4
                    alpha_hist = [0., 0.8]
                    W_mask, cur_sparsity = return_given_alpha(alpha, sort_res, W_metric, tmp_metric, sum_before)
                    while (torch.abs(cur_sparsity - layer_sparsity_ratio)>0.001) and (alpha_hist[1]-alpha_hist[0]>=0.001):
                        if cur_sparsity > layer_sparsity_ratio:
                            alpha_new = (alpha + alpha_hist[0]) / 2.0
                            alpha_hist[1] = alpha
                        else:
                            alpha_new = (alpha + alpha_hist[1]) / 2.0
                            alpha_hist[0] = alpha

                        alpha = alpha_new 
                        W_mask, cur_sparsity = return_given_alpha(alpha, sort_res, W_metric, tmp_metric, sum_before)
                    print(f"alpha found {alpha} sparsity {cur_sparsity:.6f}")
                else:
                    # unstructured pruning
                    indices = sort_res[1][:,:int(W_metric.shape[1]*layer_sparsity_ratio)]
                    W_mask.scatter_(1, indices, True)

            subset[name].weight.data[W_mask] = 0  ## set weights to zero 
        time_end = time.time()
        time_total += time_end - time_start
        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = _forward_layer(model, layers, i, layer, inps[j].unsqueeze(0), layer_args, layer_kwargs)
        inps, outs = outs, inps
    print(f"time_total: {time_total}")
    model.config.use_cache = use_cache 
    torch.cuda.empty_cache()


def prune_wanda_dlp_structure(args, model, tokenizer,  device=torch.device("cuda:0"), prune_n=0, prune_m=0):
    imp_ratio = get_dlp_structure_ratios(args, model, tokenizer, device, prune_n=0, prune_m=0)
    use_cache = model.config.use_cache 
    model.config.use_cache = False 

    print("loading calibdation data")
    dataloader, _ = get_loaders("c4",nsamples=args.nsamples,seed=args.seed,seqlen=2048,tokenizer=tokenizer)
    print("dataset loading complete")
    inps, outs, attention_mask, position_ids, layer_args, layer_kwargs = _prepare_calibration_input_unified(model, dataloader, device, args.nsamples)

    layers, _layer_prefix = _get_layers_and_prefix(model)
    for i in range(len(layers)):
        layer = layers[i]
        subset = find_layers(layer)
        prune_n = int(imp_ratio[i])
        print('Layer {} prune_n {} prune_m {}'.format(i, prune_n, prune_m))

        wrapped_layers = {}
        for name in subset:
            wrapped_layers[name] = WrappedGPT(subset[name])

        def add_batch(name):
            def tmp(_, inp, out):
                wrapped_layers[name].add_batch(inp[0].data, out.data)
            return tmp

        handles = []
        for name in wrapped_layers:
            handles.append(subset[name].register_forward_hook(add_batch(name)))
        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = _forward_layer(model, layers, i, layer, inps[j].unsqueeze(0), layer_args, layer_kwargs)
        for h in handles:
            h.remove()

        for name in subset:
            print(f"pruning layer {i} name {name}")
            W_metric = torch.abs(subset[name].weight.data) * torch.sqrt(wrapped_layers[name].scaler_row.reshape((1,-1)))
            activation_data=torch.sqrt(wrapped_layers[name].scaler_row.reshape((1,-1)))
            layer_sparsity_ratio= 1-imp_ratio[i]
            if layer_sparsity_ratio<=0:
                layer_sparsity_ratio=0.01

            W_mask = (torch.zeros_like(W_metric) == 1)  ## initialize a mask to be all False
            if prune_n != 0:
                # structured n:m sparsity
                for ii in range(W_metric.shape[1]):
                    if ii % prune_m == 0:
                        tmp = W_metric[:,ii:(ii+prune_m)].float()
                        W_mask.scatter_(1,ii+torch.topk(tmp, prune_n,dim=1, largest=False)[1], True)
                        
            subset[name].weight.data[W_mask] = 0  ## set weights to zero 

        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = _forward_layer(model, layers, i, layer, inps[j].unsqueeze(0), layer_args, layer_kwargs)
        inps, outs = outs, inps

    model.config.use_cache = use_cache 
    torch.cuda.empty_cache()


@torch.no_grad()
def prune_sparsegpt_dlp(args, model, tokenizer, dev, imp_ratio=None, prune_n=0, prune_m=0):
    ## SparseGPT code available at: https://github.com/IST-DASLab/sparsegpt/tree/f5c25005a61f96a0933ca2f95705a963585aafaa
    ##### calucalte outlier ratio
    time_total = 0
    
    device=dev
    use_cache = model.config.use_cache 
    model.config.use_cache = False 

    dataloader, _ = get_loaders("c4",nsamples=args.nsamples,seed=args.seed,seqlen=2048,tokenizer=tokenizer)

    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers, _layer_prefix = _get_layers_and_prefix(model)

    inps, outs, attention_mask, position_ids, layer_args, layer_kwargs = _prepare_calibration_input_unified(model, dataloader, dev, args.nsamples)

    for i in range(len(layers)):
        layer_sparsity_ratio= 1 - imp_ratio[i]
        if layer_sparsity_ratio <= 0:
            layer_sparsity_ratio = 0.01

        layer = layers[i]
        subset = find_layers(layer)

        gpts = {}
        for name in subset:
            gpts[name] = SparseGPT(subset[name])

        def add_batch(name):
            def tmp(_, inp, out):
                gpts[name].add_batch(inp[0].data, out.data)
            return tmp

        handles = []
        for name in gpts:
            handles.append(subset[name].register_forward_hook(add_batch(name)))

        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = _forward_layer(model, layers, i, layer, inps[j].unsqueeze(0), layer_args, layer_kwargs)
        for h in handles:
            h.remove()
        time_start = time.time()
        for name in gpts:
            # print(i, name)
            # print('Pruning ...')
            gpts[name].fasterprune(layer_sparsity_ratio, prune_n=prune_n, prune_m=prune_m, percdamp=0.01, blocksize=128)
            gpts[name].free()
        time_end = time.time()
        time_total += time_end - time_start
        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = _forward_layer(model, layers, i, layer, inps[j].unsqueeze(0), layer_args, layer_kwargs)
        layers[i] = layer 
        

        inps, outs = outs, inps
    print(f"time_total: {time_total}")
    model.config.use_cache = use_cache
    torch.cuda.empty_cache()


def prune_magnitude(args, model, tokenizer, device=torch.device("cuda:0"),
                    prune_n=0, prune_m=0, ratios=None):
    
    print ("model",model)
    
    layers, _layer_prefix = _get_layers_and_prefix(model)
    print (layers)
    time_total = 0
    for i in range(len(layers)):
        layer = layers[i]
        subset = find_layers(layer)
        layer_sparsity_ratio = ratios[i] if ratios is not None else args.sparsity_ratio
        time_start = time.time()
        for name in subset:
            W = subset[name].weight.data 
            W_metric = torch.abs(W)
            if prune_n != 0:
                W_mask = (torch.zeros_like(W)==1)
                for ii in range(W_metric.shape[1]):
                    if ii % prune_m == 0:
                        tmp = W_metric[:,ii:(ii+prune_m)].float()
                        W_mask.scatter_(1,ii+torch.topk(tmp, prune_n,dim=1, largest=False)[1], True)
            else:
                thresh = torch.sort(W_metric.flatten().cuda())[0][int(W.numel()*layer_sparsity_ratio)].cpu()
                W_mask = (W_metric<=thresh)

            W[W_mask] = 0
        time_end = time.time()
        time_total += time_end - time_start
    print(f"time_total: {time_total}")


def prune_wanda(args, model, tokenizer, device=torch.device("cuda:0"), prune_n=0, prune_m=0,ratios=None):
    use_cache = model.config.use_cache 
    model.config.use_cache = False 

    print("loading calibdation data")
    dataloader, _ = get_loaders("c4",nsamples=args.nsamples,seed=args.seed,seqlen=2048,tokenizer=tokenizer)
    print("dataset loading complete")
    with torch.no_grad():
        inps, outs, attention_mask, position_ids, layer_args, layer_kwargs = _prepare_calibration_input_unified(model, dataloader, device, args.nsamples)



    print ("inps",inps)
    layers, _layer_prefix = _get_layers_and_prefix(model)
    
    
    time_total = 0
    for i in range(len(layers)):
        layer = layers[i]
        subset = find_layers(layer)
        layer_sparsity_ratio = ratios[i] if ratios is not None else args.sparsity_ratio

        wrapped_layers = {}
        for name in subset:
            wrapped_layers[name] = WrappedGPT(subset[name])

        def add_batch(name):
            def tmp(_, inp, out):
                wrapped_layers[name].add_batch(inp[0].data, out.data)
            return tmp

        handles = []
        for name in wrapped_layers:
            handles.append(subset[name].register_forward_hook(add_batch(name)))
        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = _forward_layer(model, layers, i, layer, inps[j].unsqueeze(0), layer_args, layer_kwargs)

        for h in handles:
            h.remove()
        time_start = time.time()
        for name in subset:
            # print(f"pruning layer {i} name {name}")
            W_metric = torch.abs(subset[name].weight.data) * torch.sqrt(wrapped_layers[name].scaler_row.reshape((1,-1)))

            W_mask = (torch.zeros_like(W_metric) == 1)  ## initialize a mask to be all False
            if prune_n != 0:
                # structured n:m sparsity
                for ii in range(W_metric.shape[1]):
                    if ii % prune_m == 0:
                        tmp = W_metric[:,ii:(ii+prune_m)].float()
                        W_mask.scatter_(1,ii+torch.topk(tmp, prune_n,dim=1, largest=False)[1], True)
            else:
                sort_res = torch.sort(W_metric, dim=-1, stable=True)

                if args.use_variant:
                    # wanda variant 
                    tmp_metric = torch.cumsum(sort_res[0], dim=1)
                    sum_before = W_metric.sum(dim=1)

                    alpha = 0.4
                    alpha_hist = [0., 0.8]
                    W_mask, cur_sparsity = return_given_alpha(alpha, sort_res, W_metric, tmp_metric, sum_before)
                    while (torch.abs(cur_sparsity - layer_sparsity_ratio)>0.001) and (alpha_hist[1]-alpha_hist[0]>=0.001):
                        if cur_sparsity > layer_sparsity_ratio:
                            alpha_new = (alpha + alpha_hist[0]) / 2.0
                            alpha_hist[1] = alpha
                        else:
                            alpha_new = (alpha + alpha_hist[1]) / 2.0
                            alpha_hist[0] = alpha

                        alpha = alpha_new 
                        W_mask, cur_sparsity = return_given_alpha(alpha, sort_res, W_metric, tmp_metric, sum_before)
                    print(f"alpha found {alpha} sparsity {cur_sparsity:.6f}")
                else:
                    # unstructured pruning
                    indices = sort_res[1][:,:int(W_metric.shape[1]*layer_sparsity_ratio)]
                    W_mask.scatter_(1, indices, True)

            subset[name].weight.data[W_mask] = 0  ## set weights to zero 
        time_end = time.time()
        time_total += time_end - time_start
        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = _forward_layer(model, layers, i, layer, inps[j].unsqueeze(0), layer_args, layer_kwargs)
        inps, outs = outs, inps
    # time_total
    print(f"time_total: {time_total}")
    model.config.use_cache = use_cache 
    torch.cuda.empty_cache()


@torch.no_grad()
def prune_sparsegpt(args, model, tokenizer, dev, prune_n=0, prune_m=0,ratios=None):
    ## SparseGPT code available at: https://github.com/IST-DASLab/sparsegpt/tree/f5c25005a61f96a0933ca2f95705a963585aafaa
    print('Starting ...')
    dataloader, _ = get_loaders("c4",nsamples=args.nsamples,seed=args.seed,seqlen=2048,tokenizer=tokenizer)

    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers, _layer_prefix = _get_layers_and_prefix(model)

    inps, outs, attention_mask, position_ids, layer_args, layer_kwargs = _prepare_calibration_input_unified(model, dataloader, dev, args.nsamples)


    print('Ready.')
    time_total = 0
    for i in range(len(layers)):
        layer = layers[i]
        subset = find_layers(layer)

        gpts = {}
        layer_sparsity_ratio = ratios[i] if ratios is not None else args.sparsity_ratio
        for name in subset:
            gpts[name] = SparseGPT(subset[name])
            if args.wbits < 16:
                    gpts[name].quantizer = Quantizer()
                    gpts[name].quantizer.configure(
                        args.wbits, perchannel=True, sym=False, mse=False
                    )

        def add_batch(name):
            def tmp(_, inp, out):
                gpts[name].add_batch(inp[0].data, out.data)
            return tmp

        handles = []
        for name in gpts:
            handles.append(subset[name].register_forward_hook(add_batch(name)))

        for j in range(args.nsamples):
            outs[j] = _forward_layer(model, layers, i, layer, inps[j].unsqueeze(0), layer_args, layer_kwargs)
        for h in handles:
            h.remove()
        time_start = time.time()
        for name in gpts:
            # print(i, name)
            # print('Pruning ...')

            gpts[name].fasterprune(layer_sparsity_ratio, prune_n=prune_n, prune_m=prune_m, percdamp=0.01, blocksize=128)
            gpts[name].free()
        time_end = time.time()
        time_total += time_end - time_start
        for j in range(args.nsamples):
            # outs[j] = _forward_layer(model, layers, i, layer, inps[j].unsqueeze(0), layer_args, layer_kwargs)
            outs[j] = _forward_layer(model, layers, i, layer, inps[j].unsqueeze(0), layer_args, layer_kwargs)
        layers[i] = layer 
        # torch.cuda.empty_cache()

        inps, outs = outs, inps
    print(f"time_total: {time_total}")
    model.config.use_cache = use_cache
    torch.cuda.empty_cache()

def get_owl_ratios(args, model, tokenizer, device=torch.device("cuda:0"), prune_n=0, prune_m=0):

    all_layer_ratio=[]
    use_cache = model.config.use_cache 
    model.config.use_cache = False 

    print("loading calibdation data")
    dataloader, _ = get_loaders("c4",nsamples=args.nsamples,seed=args.seed,seqlen=2048,tokenizer=tokenizer)
    print("dataset loading complete")
    with torch.no_grad():
        inps, outs, attention_mask, position_ids, layer_args, layer_kwargs = _prepare_calibration_input_unified(model, dataloader, device, args.nsamples)

    layers, _layer_prefix = _get_layers_and_prefix(model)

    for i in range(len(layers)):
        layer = layers[i]
        subset = find_layers(layer)

        wrapped_layers = {}
        for name in subset:
            wrapped_layers[name] = WrappedGPT(subset[name])

        def add_batch(name):
            def tmp(_, inp, out):
                wrapped_layers[name].add_batch(inp[0].data, out.data)
            return tmp

        handles = []
        for name in wrapped_layers:
            handles.append(subset[name].register_forward_hook(add_batch(name)))
        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = _forward_layer(model, layers, i, layer, inps[j].unsqueeze(0), layer_args, layer_kwargs)
        for h in handles:
            h.remove()
            
            
        layer_wmetric=[]
        
        for name in subset:

            # print(f"pruning layer {i} name {name}")
            W_metric = torch.abs(subset[name].weight.data) * torch.sqrt(wrapped_layers[name].scaler_row.reshape((1,-1)))
            layer_wmetric.append(W_metric)    
                

        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = _forward_layer(model, layers, i, layer, inps[j].unsqueeze(0), layer_args, layer_kwargs)
        inps, outs = outs, inps

        layer_wmetric = torch.cat([torch.flatten(x.cpu()) for x in layer_wmetric])
        

        for out_ratio in [args.Hyper_m]:
            out_ratio_layer=check_outlier_mean(layer_wmetric,out_ratio)

        all_layer_ratio.append(out_ratio_layer)

    

    all_layer_ratio=np.array(all_layer_ratio)
    all_layer_ratio = ((all_layer_ratio - all_layer_ratio.min()) * (1/(all_layer_ratio.max() - all_layer_ratio.min()) * args.Lamda*2))
    all_layer_ratio=all_layer_ratio-np.mean(all_layer_ratio)+(1-args.sparsity_ratio)

    print (all_layer_ratio,np.mean(all_layer_ratio),np.max(all_layer_ratio),np.min(all_layer_ratio))
    print ("after adjustment",all_layer_ratio  )
    
    model.config.use_cache = use_cache 
    torch.cuda.empty_cache()
    return all_layer_ratio

def get_owl_structure_ratios(args, model, tokenizer, device=torch.device("cuda:0"), prune_n=0, prune_m=0):
    
    all_layer_ratio=[]
    use_cache = model.config.use_cache 
    model.config.use_cache = False 

    print("loading calibdation data")
    dataloader, _ = get_loaders("c4",nsamples=args.nsamples, seed=args.seed, seqlen=2048, tokenizer=tokenizer)
    print("dataset loading complete")
    with torch.no_grad():
        inps, outs, attention_mask, position_ids, layer_args, layer_kwargs = _prepare_calibration_input_unified(model, dataloader, device, args.nsamples)

    layers, _layer_prefix = _get_layers_and_prefix(model)

    for i in range(len(layers)):
        layer = layers[i]

        subset = find_layers(layer)
        wrapped_layers = {}
        for name in subset:
            wrapped_layers[name] = WrappedGPT(subset[name])

        def add_batch(name):
            def tmp(_, inp, out):
                wrapped_layers[name].add_batch(inp[0].data, out.data)
            return tmp

        handles = []
        for name in wrapped_layers:
            handles.append(subset[name].register_forward_hook(add_batch(name)))
        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = _forward_layer(model, layers, i, layer, inps[j].unsqueeze(0), layer_args, layer_kwargs)
        for h in handles:
            h.remove()
        layer_wmetric=[]

        for name in subset:
            print(f"pruning layer {i} name {name}")
            W_metric = torch.abs(subset[name].weight.data) * torch.sqrt(wrapped_layers[name].scaler_row.reshape((1,-1)))
            layer_wmetric.append(W_metric)    

        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = _forward_layer(model, layers, i, layer, inps[j].unsqueeze(0), layer_args, layer_kwargs)
        inps, outs = outs, inps

        layer_wmetric = torch.cat([torch.flatten(x.cpu()) for x in layer_wmetric])
        
        for out_ratio in [args.Hyper_m]:
            out_ratio_layer = check_outlier_mean(layer_wmetric, out_ratio)
            print ("layer outlier ratio",out_ratio,out_ratio_layer)

        all_layer_ratio.append(out_ratio_layer)

    model.config.use_cache = use_cache 
    torch.cuda.empty_cache()

    print ("before adjustment", all_layer_ratio)

    all_layer_ratio=np.array(all_layer_ratio)
    all_layer_ratio = ((all_layer_ratio - all_layer_ratio.min()) * (1/(all_layer_ratio.max() - all_layer_ratio.min()) * args.Lamda))
    all_layer_ratio=all_layer_ratio-np.mean(all_layer_ratio)

    all_layer_ratio=np.round(all_layer_ratio)

    all_layer_ratio = prune_n-all_layer_ratio
    
    print ("after adjustment", all_layer_ratio)
    return all_layer_ratio


def prune_wanda_outlier_structure(args, model, tokenizer, device=torch.device("cuda:0"), prune_n=0, prune_m=0):
    all_layer_ratio = get_owl_structure_ratios(args, model, tokenizer, device=torch.device("cuda:0"))

    use_cache = model.config.use_cache 
    model.config.use_cache = False 

    print("loading calibdation data")
    dataloader, _ = get_loaders("c4",nsamples=args.nsamples,seed=args.seed,seqlen=2048,tokenizer=tokenizer)
    print("dataset loading complete")
    inps, outs, attention_mask, position_ids, layer_args, layer_kwargs = _prepare_calibration_input_unified(model, dataloader, device, args.nsamples)

    # print ("inps",inps)
    layers, _layer_prefix = _get_layers_and_prefix(model)
    for i in range(len(layers)):
        layer = layers[i]
        subset = find_layers(layer)
        # if "llama" in args.model:
        #     if f"model.layers.{i}" in model.hf_device_map:   ## handle the case for llama-30B and llama-65B, when the device map has multiple GPUs;
        #         dev = model.hf_device_map[f"model.layers.{i}"]
        #         # inps, outs, attention_mask, position_ids = inps.to(dev), outs.to(dev), attention_mask.to(dev), position_ids.to(dev)
        #         inps, outs, position_ids = inps.to(dev), outs.to(dev), position_ids.to(dev)
        prune_n = int(all_layer_ratio [i])
        print('Layer {} prune_n {} prune_m {}'.format(i, prune_n, prune_m))

        wrapped_layers = {}
        for name in subset:
            wrapped_layers[name] = WrappedGPT(subset[name])

        def add_batch(name):
            def tmp(_, inp, out):
                wrapped_layers[name].add_batch(inp[0].data, out.data)
            return tmp

        handles = []
        for name in wrapped_layers:
            handles.append(subset[name].register_forward_hook(add_batch(name)))
        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = _forward_layer(model, layers, i, layer, inps[j].unsqueeze(0), layer_args, layer_kwargs)
        for h in handles:
            h.remove()

        for name in subset:
            print(f"pruning layer {i} name {name}")
            W_metric = torch.abs(subset[name].weight.data) * torch.sqrt(wrapped_layers[name].scaler_row.reshape((1,-1)))
            activation_data=torch.sqrt(wrapped_layers[name].scaler_row.reshape((1,-1)))
            layer_sparsity_ratio= 1-all_layer_ratio[i]
            if layer_sparsity_ratio<=0:
                layer_sparsity_ratio=0.01

            W_mask = (torch.zeros_like(W_metric) == 1)  ## initialize a mask to be all False
            if prune_n != 0:
                # structured n:m sparsity
                for ii in range(W_metric.shape[1]):
                    if ii % prune_m == 0:
                        tmp = W_metric[:,ii:(ii+prune_m)].float()
                        W_mask.scatter_(1,ii+torch.topk(tmp, prune_n,dim=1, largest=False)[1], True)
                        
            # print ("W_mask",W_mask)
            subset[name].weight.data[W_mask] = 0  ## set weights to zero 

        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = _forward_layer(model, layers, i, layer, inps[j].unsqueeze(0), layer_args, layer_kwargs)
        inps, outs = outs, inps

    model.config.use_cache = use_cache 
    torch.cuda.empty_cache()


def prune_wanda_outlier(args, model, tokenizer, device=torch.device("cuda:0"), prune_n=0, prune_m=0):
    all_layer_ratio = get_owl_ratios(args, model, tokenizer, device=torch.device("cuda:0"))
    use_cache = model.config.use_cache 
    model.config.use_cache = False 
    time_total = 0

    print("loading calibdation data")
    dataloader, _ = get_loaders("c4",nsamples=args.nsamples,seed=args.seed,seqlen=2048,tokenizer=tokenizer)
    print("dataset loading complete")
    with torch.no_grad():
        inps, outs, attention_mask, position_ids, layer_args, layer_kwargs = _prepare_calibration_input_unified(model, dataloader, device, args.nsamples)

    layers, _layer_prefix = _get_layers_and_prefix(model)

    for i in range(len(layers)):
        layer = layers[i]
        subset = find_layers(layer)

        wrapped_layers = {}
        for name in subset:
            wrapped_layers[name] = WrappedGPT(subset[name])

        def add_batch(name):
            def tmp(_, inp, out):
                wrapped_layers[name].add_batch(inp[0].data, out.data)
            return tmp

        handles = []
        for name in wrapped_layers:
            handles.append(subset[name].register_forward_hook(add_batch(name)))
        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = _forward_layer(model, layers, i, layer, inps[j].unsqueeze(0), layer_args, layer_kwargs)
        for h in handles:
            h.remove()
            
        
        time_start = time.time()
        for name in subset:
            # print(f"pruning layer {i} name {name}")
            W_metric = torch.abs(subset[name].weight.data) * torch.sqrt(wrapped_layers[name].scaler_row.reshape((1,-1)))
            layer_sparsity_ratio= 1-all_layer_ratio[i]
            
            if layer_sparsity_ratio<=0:
                layer_sparsity_ratio=0.01

            W_mask = (torch.zeros_like(W_metric) == 1)  ## initialize a mask to be all False
            if prune_n != 0:
                # structured n:m sparsity
                for ii in range(W_metric.shape[1]):
                    if ii % prune_m == 0:
                        tmp = W_metric[:,ii:(ii+prune_m)].float()
                        W_mask.scatter_(1,ii+torch.topk(tmp, prune_n,dim=1, largest=False)[1], True)
            else:
                sort_res = torch.sort(W_metric, dim=-1, stable=True)

                if args.use_variant:
                    # wanda variant 
                    tmp_metric = torch.cumsum(sort_res[0], dim=1)
                    sum_before = W_metric.sum(dim=1)

                    alpha = 0.4
                    alpha_hist = [0., 0.8]
                    W_mask, cur_sparsity = return_given_alpha(alpha, sort_res, W_metric, tmp_metric, sum_before)
                    while (torch.abs(cur_sparsity - layer_sparsity_ratio)>0.001) and (alpha_hist[1]-alpha_hist[0]>=0.001):
                        if cur_sparsity > layer_sparsity_ratio:
                            alpha_new = (alpha + alpha_hist[0]) / 2.0
                            alpha_hist[1] = alpha
                        else:
                            alpha_new = (alpha + alpha_hist[1]) / 2.0
                            alpha_hist[0] = alpha

                        alpha = alpha_new 
                        W_mask, cur_sparsity = return_given_alpha(alpha, sort_res, W_metric, tmp_metric, sum_before)
                    print(f"alpha found {alpha} sparsity {cur_sparsity:.6f}")
                else:
                    # unstructured pruning
                    indices = sort_res[1][:,:int(W_metric.shape[1]*layer_sparsity_ratio)]
                    W_mask.scatter_(1, indices, True)
            subset[name].weight.data[W_mask] = 0  ## set weights to zero
             
        time_end = time.time()
        time_total += time_end - time_start
        
        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = _forward_layer(model, layers, i, layer, inps[j].unsqueeze(0), layer_args, layer_kwargs)
        inps, outs = outs, inps

    print(f"time_total: {time_total}")
    model.config.use_cache = use_cache 
    torch.cuda.empty_cache()


@torch.no_grad()
def prune_sparsegpt_outlier(args, model, tokenizer, dev, prune_n=0, prune_m=0):
    ## SparseGPT code available at: https://github.com/IST-DASLab/sparsegpt/tree/f5c25005a61f96a0933ca2f95705a963585aafaa
    ##### calucalte outlier ratio
    time_total = 0
    device=dev
    all_layer_ratio = get_owl_ratios(args, model, tokenizer, device)

    dataloader, _ = get_loaders("c4",nsamples=args.nsamples,seed=args.seed,seqlen=2048,tokenizer=tokenizer)

    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers, _layer_prefix = _get_layers_and_prefix(model)

    inps, outs, attention_mask, position_ids, layer_args, layer_kwargs = _prepare_calibration_input_unified(model, dataloader, dev, args.nsamples)


    for i in range(len(layers)):
        layer_sparsity_ratio= 1-all_layer_ratio[i]
        
        if layer_sparsity_ratio<=0:
            layer_sparsity_ratio=0.01

        layer = layers[i]
        subset = find_layers(layer)

        gpts = {}
        for name in subset:
            gpts[name] = SparseGPT(subset[name])

        def add_batch(name):
            def tmp(_, inp, out):
                gpts[name].add_batch(inp[0].data, out.data)
            return tmp

        handles = []
        for name in gpts:
            handles.append(subset[name].register_forward_hook(add_batch(name)))

        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = _forward_layer(model, layers, i, layer, inps[j].unsqueeze(0), layer_args, layer_kwargs)
        for h in handles:
            h.remove()
        time_start = time.time()
        for name in gpts:
            # print(i, name)
            # print('Pruning ...')
            gpts[name].fasterprune(layer_sparsity_ratio, prune_n=prune_n, prune_m=prune_m, percdamp=0.01, blocksize=128)
            gpts[name].free()
        time_end = time.time()
        time_total += time_end - time_start
        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = _forward_layer(model, layers, i, layer, inps[j].unsqueeze(0), layer_args, layer_kwargs)
        layers[i] = layer 
        torch.cuda.empty_cache()

        inps, outs = outs, inps
    print('Total time:', time_total)

    model.config.use_cache = use_cache
    torch.cuda.empty_cache()

def prune_mag_outlier(args, model, tokenizer, device=torch.device("cuda:0"), prune_n=0, prune_m=0):
    all_layer_ratio = get_owl_ratios(args, model, tokenizer, device)
    time_total = 0
   
    layers, _layer_prefix = _get_layers_and_prefix(model)

    for i in range(len(layers)):
        layer = layers[i]
        subset = find_layers(layer)
        time_start = time.time()
        for name in subset:
            layer_sparsity_ratio= 1-all_layer_ratio[i]
            W = subset[name].weight.data 
            W_metric = torch.abs(W)
            if prune_n != 0:
                W_mask = (torch.zeros_like(W)==1)
                for ii in range(W_metric.shape[1]):
                    if ii % prune_m == 0:
                        tmp = W_metric[:,ii:(ii+prune_m)].float()
                        W_mask.scatter_(1,ii+torch.topk(tmp, prune_n,dim=1, largest=False)[1], True)
            else:
                thresh = torch.sort(W_metric.flatten().cuda())[0][int(W.numel()*layer_sparsity_ratio)].cpu()
                W_mask = (W_metric<=thresh)

            W[W_mask] = 0
        time_end = time.time()
        time_total += time_end - time_start
    print (f"total time {time_total}")

##################################################################################
###############################################################################################################
def prune_magnitude_ww(args, model, tokenizer, device=torch.device("cuda:0"), prune_n=0, prune_m=0):
    s1 = 1.0 - args.epsilon
    s2 = 1.0 + args.epsilon
    
    all_layer_ratio = ww_sparsity(args, model, device, s1, s2)
    # magnitude pruning
    prune_magnitude(args, model, tokenizer, device, ratios=all_layer_ratio)
    

def prune_wanda_ww(args, model, tokenizer, device=torch.device("cuda:0"), prune_n=0, prune_m=0):
    s1 = 1.0 - args.epsilon
    s2 = 1.0 + args.epsilon

    all_layer_ratio = ww_sparsity(args, model, device, s1, s2)
    # wanda pruning
    prune_wanda(args, model, tokenizer, device, ratios=all_layer_ratio)
    
def prune_sparsegpt_ww(args, model, tokenizer, device=torch.device("cuda:0"), prune_n=0, prune_m=0):
    s1 = 1.0 - args.epsilon
    s2 = 1.0 + args.epsilon

    all_layer_ratio = ww_sparsity(args, model, device, s1, s2)
    # sparsegpt pruning
    prune_sparsegpt(args, model, tokenizer, device, ratios=all_layer_ratio)

def ww_sparsity(args, model, device=torch.device("cuda:0"), s1=0.8, s2=1.2, ratios=None, prune_n=0, prune_m=0):
    blocks, _layer_prefix = _get_layers_and_prefix(model)

    # 逐 block 收集 prunables，避免假设每 block Linear 数相同
    per_block_counts = []
    prunables = []
    for b in blocks:
        subset = find_layers(b)
        per_block_counts.append(len(subset))
        for name in subset:
            prunables.append(subset[name].weight.numel())

    metrics = np.load(f"{args.ww_metric_cache}/{args.ww_metric}.npy")
    metrics = np.asarray(metrics, dtype=np.float64).flatten()

    # 长度对齐
    if len(metrics) != len(prunables):
        print(f"[WARN] metric length {len(metrics)} != prunable count {len(prunables)}; aligning.")
        if len(metrics) > len(prunables):
            metrics = metrics[:len(prunables)]
        else:
            metrics = np.pad(metrics, (0, len(prunables) - len(metrics)), mode="edge")

    # 清理非有限值
    if not np.isfinite(metrics).all():
        finite_vals = metrics[np.isfinite(metrics)]
        fill = float(np.median(finite_vals)) if finite_vals.size > 0 else 0.0
        metrics = np.where(np.isfinite(metrics), metrics, fill)
        print(f"[INFO] replaced non-finite metrics with {fill:.4f}")

    # 按 block 实际数量聚合 metric
    if args.mapping_type == 'block_wise':
        block_metrics = []
        offset = 0
        for cnt in per_block_counts:
            if cnt == 0:
                block_metrics.append(0.0)
                continue
            block_metrics.append(np.mean(metrics[offset:offset+cnt]))
            offset += cnt
        metrics = [m for m, cnt in zip(block_metrics, per_block_counts) for _ in range(cnt)]

    print("metric values:", metrics)
            
    scores = torch.tensor(metrics, dtype=torch.float64)
    prunables = torch.tensor(prunables, dtype=torch.float64)

    # linear mapping
    max_v = torch.max(scores)
    min_v = torch.min(scores)
    if torch.isclose(max_v, min_v):
        layerwise_pruning_ratios = torch.full_like(scores, (s1 + s2) / 2.0)
    else:
        layerwise_pruning_ratios = (((scores - min_v) / (max_v - min_v)) * (s2 - s1) + s1)

    scaler = torch.sum(prunables) * args.sparsity_ratio / (torch.sum(prunables * layerwise_pruning_ratios))  
    layerwise_pruning_ratios = layerwise_pruning_ratios * scaler
    layerwise_pruning_ratios = layerwise_pruning_ratios.cpu().numpy().tolist()
    
    print(layerwise_pruning_ratios)
    return layerwise_pruning_ratios


############################################## ours #############################################################
def prune_wanda_ours(args, model, tokenizer, device=torch.device("cuda:0"), prune_n=0, prune_m=0):
    use_cache = getattr(model.config, 'use_cache', False)
    model.config.use_cache = False
    
    # 动态获取 Transformer 层路径
    layers, _layer_prefix = _get_layers_and_prefix(model)

    dataloader, _ = get_loaders("c4", nsamples=args.nsamples, seed=args.seed, seqlen=args.seqlen, tokenizer=tokenizer)

    inps, outs, attention_mask, position_ids, layer_args, layer_kwargs = _prepare_calibration_input_unified(
        model, dataloader, device, args.nsamples
    )

    pruner = SpectralSparsityManager(
        model, inps, layers, args.nsamples, layer_kwargs, args, find_layers
    )

    # 准备保存路径与全局统计列表
    save_base_dir = args.save if hasattr(args, 'save') and args.save else "output"
    os.makedirs(save_base_dir, exist_ok=True)

    for i, layer in enumerate(layers):
        print(f"[{i}/{len(layers)}] Pruning layer {i}...")
        subset = find_layers(layer)
        wrappers = {name: WrappedGPT(subset[name]) for name in subset}

        handles_wanda = [subset[name].register_forward_hook(
            lambda _, inp, out, name=name: wrappers[name].add_batch(inp[0].data, out.data)
        ) for name in subset]

        # 1. 运行前向传播，计算当前 Block 的密集输出 (Dense Output)
        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = _forward_layer(model, layers, i, layer, inps[j].unsqueeze(0), layer_args, layer_kwargs)
                
        [h.remove() for h in handles_wanda]

        
        # 2. 遍历当前子层，执行剪枝计算
        for name in subset:
            adapted_s = pruner.get_sparsity(f"{i}.{name}", strategy=args.sparsity_shape)
            #sigmoid2 sin wide_sin stage3 layer_step
              
            W = subset[name].weight.data
            W_metric = torch.abs(W) * torch.sqrt(wrappers[name].scaler_row.reshape(1, -1))
            W_mask = torch.zeros_like(W, dtype=torch.bool)

            if prune_n != 0:
                n_dynamic = int(prune_m * adapted_s)
                for ii in range(W.shape[1] // prune_m):
                    tmp = W_metric[:, ii * prune_m:(ii + 1) * prune_m].float()
                    prune_idx = torch.topk(tmp, n_dynamic, dim=1, largest=True)[1]
                    W_mask.scatter_(1, ii * prune_m + prune_idx, True)
            else:
                sort_res = torch.sort(W_metric, dim=-1, descending=False)
                prune_num = int(W.shape[1] * adapted_s)
                indices = sort_res[1][:, :prune_num]
                W_mask.scatter_(1, indices, True)

            W[W_mask] = 0
            

        # 3. 计算被剪枝后新的层输出，向后传递 (Sparse Output)
        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = _forward_layer(model, layers, i, layer, inps[j].unsqueeze(0), layer_args, layer_kwargs)
        

        inps, outs = outs, inps
        torch.cuda.empty_cache()

    model.config.use_cache = use_cache
    print("Spectral Wanda pruning completed")
@torch.no_grad()
def prune_sparsegpt_ours(args, model, tokenizer, dev, prune_n=0, prune_m=0):
    ## SparseGPT code available at: https://github.com/IST-DASLab/sparsegpt/tree/f5c25005a61f96a0933ca2f95705a963585aafaa
    print('Starting ...')
    dataloader, _ = get_loaders("c4",nsamples=args.nsamples,seed=args.seed,seqlen=model.seqlen,tokenizer=tokenizer)

    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers, _layer_prefix = _get_layers_and_prefix(model)

    inps, outs, attention_mask, position_ids, layer_args, layer_kwargs = _prepare_calibration_input_unified(model, dataloader, dev, args.nsamples)
    pruner = SpectralSparsityManager(
        model=model,
        inps=inps,
        layers=layers,
        nsamples=args.nsamples,
        layer_kwargs=layer_kwargs,
        args=args,
        find_layers_func=find_layers,
    )
    print('Ready.')

    for i in range(len(layers)):
        layer = layers[i]
        subset = find_layers(layer)

        gpts = {}
        for name in subset:
            gpts[name] = SparseGPT(subset[name])

        def add_batch(name):
            def tmp(_, inp, out):
                gpts[name].add_batch(inp[0].data, out.data)
            return tmp

        handles = []
        for name in gpts:
            handles.append(subset[name].register_forward_hook(add_batch(name)))

        for j in range(args.nsamples):
            outs[j] = _forward_layer(model, layers, i, layer, inps[j].unsqueeze(0), layer_args, layer_kwargs)
        for h in handles:
            h.remove()

        for name in gpts:
            print(i, name)
            full_name = f"{i}.{name}"
            # 自动获取动态稀疏度 "linaer" "layer_step" "sin" "uniform" "tan"
            adapted_s = pruner.get_sparsity(full_name, strategy=args.sparsity_shape)
            print(f"Layer {i} {name} | Adapted Sparsity: {adapted_s:.4f}")
            gpts[name].fasterprune(adapted_s, prune_n=prune_n, prune_m=prune_m, percdamp=0.01, blocksize=128)
            gpts[name].free()

        for j in range(args.nsamples):
            outs[j] = _forward_layer(model, layers, i, layer, inps[j].unsqueeze(0), layer_args, layer_kwargs)

        layers[i] = layer
        torch.cuda.empty_cache()

        inps, outs = outs, inps

    model.config.use_cache = use_cache
    torch.cuda.empty_cache()

######################################## ATP #############################################

def wanda_ATP(args, model, tokenizer, device=torch.device("cuda:0"), sparsity_rates=None):
    use_cache = model.config.use_cache 
    model.config.use_cache = False 

    print("loading calibdation data")
    dataloader, _ = get_loaders("c4",nsamples=args.nsamples,seed=args.seed,seqlen=model.seqlen,tokenizer=tokenizer)
    print("dataset loading complete")
    with torch.no_grad():
        inps, outs, attention_mask, position_ids, layer_args, layer_kwargs = _prepare_calibration_input_unified(model, dataloader, device, args.nsamples)

    layers = model.model.layers
    for i in range(len(layers)):
        layer = layers[i]
        subset = find_layers(layer)

        if f"model.layers.{i}" in model.hf_device_map:   ## handle the case for llama-30B and llama-65B, when the device map has multiple GPUs;
            dev = model.hf_device_map[f"model.layers.{i}"]
            inps, outs, attention_mask, position_ids = inps.to(dev), outs.to(dev), attention_mask.to(dev), position_ids.to(dev)

        wrapped_layers = {}
        for name in subset:
            wrapped_layers[name] = WrappedGPT(subset[name])

        def add_batch(name):
            def tmp(_, inp, out):
                wrapped_layers[name].add_batch(inp[0].data, out.data)
            return tmp

        handles = []
        for name in wrapped_layers:
            handles.append(subset[name].register_forward_hook(add_batch(name)))
        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = _forward_layer(model, layers, i, layer, inps[j].unsqueeze(0), layer_args, layer_kwargs)
        for h in handles:
            h.remove()

        for name in subset:
            print(f"pruning layer {i} name {name}")
            W_metric = torch.abs(subset[name].weight.data) * torch.sqrt(wrapped_layers[name].scaler_row.reshape((1,-1)))

            W_mask = (torch.zeros_like(W_metric) == 1)  ## initialize a mask to be all False

            sort_res = torch.sort(W_metric, dim=-1, stable=True)

            if args.use_variant:
                # wanda variant 
                tmp_metric = torch.cumsum(sort_res[0], dim=1)
                sum_before = W_metric.sum(dim=1)

                alpha = 0.4
                alpha_hist = [0., 0.8]
                W_mask, cur_sparsity = return_given_alpha(alpha, sort_res, W_metric, tmp_metric, sum_before)
                while (torch.abs(cur_sparsity - args.sparsity_ratio)>0.001) and (alpha_hist[1]-alpha_hist[0]>=0.001):
                    if cur_sparsity > args.sparsity_ratio:
                        alpha_new = (alpha + alpha_hist[0]) / 2.0
                        alpha_hist[1] = alpha
                    else:
                        alpha_new = (alpha + alpha_hist[1]) / 2.0
                        alpha_hist[0] = alpha

                    alpha = alpha_new 
                    W_mask, cur_sparsity = return_given_alpha(alpha, sort_res, W_metric, tmp_metric, sum_before)
                print(f"alpha found {alpha} sparsity {cur_sparsity:.6f}")
            else:
                # unstructured pruning
                indices = sort_res[1][:,:int(W_metric.shape[1]*sparsity_rates[i])]
                W_mask.scatter_(1, indices, True)

            subset[name].weight.data[W_mask] = 0  ## set weights to zero 

        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = _forward_layer(model, layers, i, layer, inps[j].unsqueeze(0), layer_args, layer_kwargs)
        inps, outs = outs, inps

    model.config.use_cache = use_cache 
    torch.cuda.empty_cache()


@torch.no_grad()
def sparsegpt_ATP(args, model, tokenizer, dev, sparsity_rates=None):
    print('Starting ...')
    dataloader, _ = get_loaders("c4",nsamples=args.nsamples,seed=args.seed,seqlen=model.seqlen,tokenizer=tokenizer)

    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers, _layer_prefix = _get_layers_and_prefix(model)
    inps, outs, attention_mask, position_ids, layer_args, layer_kwargs = _prepare_calibration_input_unified(model, dataloader, dev, args.nsamples)
    # if "model.embed_tokens" in model.hf_device_map:
    #     dev = model.hf_device_map["model.embed_tokens"]

    dtype = next(iter(model.parameters())).dtype
    # inps = torch.zeros(
    #     (args.nsamples, model.seqlen, model.config.hidden_size), dtype=dtype, device=dev
    # )
    # cache = {'i': 0, 'attention_mask': None, "position_ids": None}

    # class Catcher(nn.Module):
    #     def __init__(self, module):
    #         super().__init__()
    #         self.module = module
    #     def forward(self, inp, **kwargs):
    #         inps[cache['i']] = inp
    #         cache['i'] += 1
    #         cache['attention_mask'] = kwargs['attention_mask']
    #         cache['position_ids'] = kwargs['position_ids']
    #         raise ValueError
    # layers[0] = Catcher(layers[0])
    # for batch in dataloader:
    #     try:
    #         model(batch[0].to(dev))
    #     except ValueError:
    #         pass
    # layers[0] = layers[0].module
    # torch.cuda.empty_cache()

    # outs = torch.zeros_like(inps)
    # attention_mask = cache['attention_mask']
    # position_ids = cache['position_ids']

    print('Ready.')

    for i in range(len(layers)):
        layer = layers[i]
        # if f"model.layers.{i}" in model.hf_device_map:
        #     dev = model.hf_device_map[f"model.layers.{i}"]
        #     print(f"layer {i} device {dev}")
        #     inps, outs, attention_mask, position_ids, layer_args, layer_kwargs = _prepare_calibration_input_unified(model, dataloader, device, args.nsamples)

        subset = find_layers(layer)

        gpts = {}
        for name in subset:
            gpts[name] = SparseGPT(subset[name])

        def add_batch(name):
            def tmp(_, inp, out):
                gpts[name].add_batch(inp[0].data, out.data)
            return tmp

        handles = []
        for name in gpts:
            handles.append(subset[name].register_forward_hook(add_batch(name)))

        for j in range(args.nsamples):
            outs[j] = _forward_layer(model, layers, i, layer, inps[j].unsqueeze(0), layer_args, layer_kwargs)
        for h in handles:
            h.remove()

        for name in gpts:
            print(i, name)
            print('Pruning ...')

            gpts[name].fasterprune(sparsity_rates[i], percdamp=0.01, blocksize=128)
            gpts[name].free()

        for j in range(args.nsamples):
            outs[j] = _forward_layer(model, layers, i, layer, inps[j].unsqueeze(0), layer_args, layer_kwargs)
            

        layers[i] = layer 
        torch.cuda.empty_cache()

        inps, outs = outs, inps

    model.config.use_cache = use_cache
    torch.cuda.empty_cache()