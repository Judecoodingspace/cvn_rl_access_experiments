from ..r5c1_common_mac_induced_v1.engine import build as common_build,evaluate,state_hash


def build(row,root):
    if row!='A2':raise ValueError('this runner trains only proposed OL DDQN')
    return common_build(row,root)
