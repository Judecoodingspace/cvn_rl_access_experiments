import os
import numpy as np
import torch

from cvn_rl.agents.shared_multi import create_shared_agent, _torch_module_hash
from cvn_rl.simulation.revision_physics_spec import array_hash, digest, file_hash


def state_hash(agent):
    return digest(dict(q=agent.parameter_hash(), target=_torch_module_hash(agent.target_net, 'target'),
                       reservoir=array_hash(dict(win=agent.win, wres=agent.wres))))


def load_policy(ctx, seed):
    device = ctx['config']['device']
    os.environ['CVN_RL_DEVICE'] = device
    torch.set_num_threads(ctx['config']['torch_threads'])
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('configured CUDA unavailable; no silent device fallback')
    source = ctx['policies'][seed]
    cp, task = source['checkpoint'], source['task']
    if file_hash(cp['path']) != cp['file_sha256']:
        raise ValueError('selected policy file changed')
    x = torch.load(cp['path'], map_location='cpu', weights_only=False)
    expected_observation = digest(dict(definition=ctx['prepared']['observation_hash'],
                               cqi_reference_kind='raw_link_q95',
                               cqi_reference_mbps=ctx['prepared']['references']['raw_link_q95'], system='C00'))
    entry = ctx['formal']['entry']
    if (x['settings'] != entry['agent_settings'] or x['input_dim'] != 77 or x['task'] != task
            or x['signature'] != ctx['prepared']['signature'] or x['learning_step'] != 30000
            or x['observation_hash'] != expected_observation
            or x['cqi_reference_mbps'] != 49.74780576532864
            or x['frozen_parameter_hash'] != cp['frozen_parameter_hash']):
        raise ValueError('D-Full checkpoint/observation identity mismatch')
    agent = create_shared_agent(entry['agent'], 10, 10, seed, entry['agent_settings'])
    agent._ensure_initialized(np.zeros((10, 77), np.float32))
    agent.q_net.load_state_dict(x['q_state'], strict=True)
    agent.target_net.load_state_dict(x['target_state'], strict=True)
    for name in ['win', 'wres']:
        value = np.asarray(x[name], np.float32)
        if value.shape != getattr(agent, name).shape or not np.isfinite(value).all():
            raise ValueError(f'invalid ESN matrix {name}')
        setattr(agent, name, value.copy())
    agent.q_net.eval(); agent.target_net.eval(); agent.set_eval_mode(True); agent.reset_episode()
    if state_hash(agent) != x['frozen_parameter_hash']:
        raise ValueError('loaded policy parameters differ')
    return agent
