"""Minimal pycuda.driver stub backed by torch.cuda (only what FSVAE's utils.py touches)."""
import torch
def init(*a, **k): pass
def mem_get_info():
    f, t = torch.cuda.mem_get_info() if hasattr(torch.cuda, "mem_get_info") else (0, torch.cuda.get_device_properties(0).total_memory)
    return f, t
class Device:
    def __init__(self, i): self.i = i
    @staticmethod
    def count(): return torch.cuda.device_count()
    def name(self): return torch.cuda.get_device_name(self.i)
    def total_memory(self): return torch.cuda.get_device_properties(self.i).total_memory
    def get_attributes(self): return {}
