"""Compute dtype shared by GDN/KDA recurrence and GDN ReplaySSM."""
import torch
import triton.language as tl

RECURRENCE_DTYPE = torch.float32
RECURRENCE_TL_DTYPE = getattr(tl, str(RECURRENCE_DTYPE).removeprefix("torch."))
