# VLM Project - Model Package

# ===========================================================================
# 1. Patch flash_attn import check BEFORE any transformers/peft import.
# 2. Patch torch.linspace to prevent meta-tensor .item() crash in InternViT.
# ===========================================================================
import torch
import transformers.dynamic_module_utils

# Patch 1: Filter out flash_attn so transformers doesn't raise missing package error
_original_get_imports = transformers.dynamic_module_utils.get_imports


def _patched_get_imports(filename):
    """Filter out flash_attn from detected imports to prevent ImportError."""
    imports = _original_get_imports(filename)
    return [imp for imp in imports if imp != "flash_attn"]


transformers.dynamic_module_utils.get_imports = _patched_get_imports

# Patch 2: InternViT's __init__ runs:
#   dpr = [x.item() for x in torch.linspace(0, config.drop_path_rate, config.num_hidden_layers)]
# When models are instantiated in meta device context by transformers/accelerate,
# calling .item() on a meta tensor raises RuntimeError: Tensor.item() cannot be called on meta tensors.
# By forcing torch.linspace to execute on CPU, we always obtain valid float scalars.
_orig_linspace = torch.linspace


def _patched_linspace(*args, **kwargs):
    if "device" not in kwargs or kwargs.get("device") == "meta":
        kwargs["device"] = "cpu"
    return _orig_linspace(*args, **kwargs)


torch.linspace = _patched_linspace

# Patch 3: Newer transformers (4.48+) expects `all_tied_weights_keys` on PreTrainedModel.
# Custom remote models (like InternVisionModel) do not define it, while standard models (like Qwen3) assign to it in post_init.
import transformers.modeling_utils

def _get_tied(self):
    return getattr(self, "_all_tied_weights_keys", {})

def _set_tied(self, val):
    self.__dict__["_all_tied_weights_keys"] = val

transformers.modeling_utils.PreTrainedModel.all_tied_weights_keys = property(_get_tied, _set_tied)


