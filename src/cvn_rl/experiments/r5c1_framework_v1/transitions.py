"""Pending states are finalized only at the actual next decision turn."""
from dataclasses import replace
import numpy as np
from .schemas import frozen


def terminal_context(context):
    mask=np.zeros(21,bool); mask[0]=True
    local=np.zeros(11,bool); local[0]=True
    return replace(context,observation=frozen(np.zeros_like(context.observation)),
                   mask=frozen(mask),local_mask=frozen(local))
