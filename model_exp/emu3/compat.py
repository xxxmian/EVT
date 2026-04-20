"""
Compatibility shim for Emu3 model with transformers >= 5.x
Emu3's modeling code was written for transformers ~4.44, which has
API differences in DynamicCache, import paths, etc.
Import this module BEFORE loading the Emu3 model.
"""

# 1. is_torch_fx_available was removed in transformers >= 5
import transformers.utils.import_utils as _tiu
if not hasattr(_tiu, "is_torch_fx_available"):
    _tiu.is_torch_fx_available = lambda: False

# 2. DynamicCache API changes
from transformers.cache_utils import DynamicCache, Cache

if not hasattr(DynamicCache, "seen_tokens"):
    DynamicCache.seen_tokens = property(lambda self: self.get_seq_length())

if not hasattr(DynamicCache, "get_max_length"):
    DynamicCache.get_max_length = lambda self: getattr(self, "max_cache_len", None)

if not hasattr(DynamicCache, "get_usable_length"):
    def _get_usable_length(self, new_seq_length, layer_idx=0):
        """Compatibility: returns current cache length."""
        if hasattr(self, "layers") and len(self.layers) > layer_idx:
            layer = self.layers[layer_idx]
            if hasattr(layer, "key_cache") and len(layer.key_cache) > 0:
                return layer.key_cache.shape[-2]
        # fallback
        return self.get_seq_length(layer_idx) if callable(getattr(self, "get_seq_length", None)) else 0
    DynamicCache.get_usable_length = _get_usable_length

# Also patch the base Cache class if needed
if not hasattr(Cache, "seen_tokens"):
    Cache.seen_tokens = property(lambda self: self.get_seq_length())

if not hasattr(Cache, "get_max_length"):
    Cache.get_max_length = lambda self: getattr(self, "max_cache_len", None)

if not hasattr(Cache, "get_usable_length"):
    def _cache_get_usable_length(self, new_seq_length, layer_idx=0):
        return self.get_seq_length(layer_idx) if callable(getattr(self, "get_seq_length", None)) else 0
    Cache.get_usable_length = _cache_get_usable_length

print("[compat] Emu3 transformers compatibility patches applied")
