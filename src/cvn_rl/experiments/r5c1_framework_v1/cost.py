"""Bounded real latency sampling and conservative, uncompressed storage accounting."""
import ctypes
import os
import shutil
import time
from pathlib import Path
import numpy as np
from .protocol import inside


def rss_bytes():
    if os.name=='nt':
        from ctypes import wintypes
        class Memory(ctypes.Structure):
            _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(name,ctypes.c_size_t) for name in
                ['PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage',
                 'QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage']]
        psapi=ctypes.WinDLL('psapi'); kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.GetCurrentProcess.restype=wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(Memory),wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype=wintypes.BOOL
        memory=Memory(); memory.cb=ctypes.sizeof(memory)
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(memory),memory.cb):
            raise OSError('cannot measure process RSS')
        return {'current':memory.WorkingSetSize,'peak':memory.PeakWorkingSetSize}
    import resource
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    return {'current':peak,'peak':peak}


def disk_bytes(folder):
    return sum(p.stat().st_size for p in Path(folder).rglob('*') if p.is_file()) if Path(folder).exists() else 0


def check_resources(folder):
    folder=inside(folder); folder.mkdir(parents=True,exist_ok=True)
    memory=rss_bytes(); disk=disk_bytes(folder); free=shutil.disk_usage(folder).free
    if memory['peak']>4*1024**3 or disk>2*1024**3 or free<4*1024**3:
        raise RuntimeError(f'contract resources exceeded: RSS={memory},disk={disk},free={free}')
    return {'rss':memory,'root_bytes':disk,'free_disk_bytes':free}


def profile(engine,timed=1000,warmup=100):
    import copy
    from .engine import Engine
    result=Engine.__new__(Engine); result.__dict__.update(engine.__dict__)
    result.agents=engine.agents.evaluation_clone(65105001,engine.controlled)
    result.guide=copy.deepcopy(engine.guide); result.training=False; result.costs={}; result.har_remaining=0; result.signal_requirements={}
    result.start(65105001,200+warmup+timed,200,None,'technical_profile')
    samples=[]; without_online=[]
    for t in range(result.slots):
        fields=['measurement_prediction','selection_scheduling','MAC_power_wrapper']
        before={k:result.costs.get(k,{}).get('seconds',0.) for k in fields+['induced_online']}
        result.step()
        if t>=200+warmup:
            value=sum(result.costs.get(k,{}).get('seconds',0.)-before[k] for k in fields)
            online=result.costs.get('induced_online',{}).get('seconds',0.)-before['induced_online']
            samples.append(value*1000); without_online.append(max(0,value-online)*1000)
    # Policy-only is measured independently on a frozen legal context; excludes online training.
    from .observations import context
    view=result.measurements  # No advance/read of future measurements.
    b=result.env.bundle.arrays
    from .schemas import MeasurementView,frozen
    v=MeasurementView(result.slots-1,result.slots-2,frozen(np.array(view.features)),frozen(np.array(view.idle)),
        frozen(np.array(view.amplitude)),frozen(np.clip(b['rate_mbps'][result.slots-2]/engine.cqi_reference,0,1)),
        frozen(b['sensing_idle'][-1]),frozen(b['cap_mw'][-1]),frozen(b['rho'][-2]))
    contexts=[context(result.row,result.env,v,result.guide,i,np.ones(10,bool),i,1,engine.controlled) for i in range(10)]
    policy=[]
    import torch
    probabilities=[a.predict() for a in result.agents.members] if result.row=='A1' else None
    for _ in range(1000):
        start=time.perf_counter_ns()
        with torch.no_grad():
            for i,ctx in enumerate(contexts):
                a=result.agents.member(i)
                if result.row=='A1':
                    a.select(ctx,probabilities[i])
                elif result.row=='B1':
                    a.actor(torch.tensor(ctx.observation.copy())[None])
                else:
                    a.core.q_net(torch.tensor(ctx.observation.copy())[None])
        policy.append((time.perf_counter_ns()-start)/1e6)
    return {'row':engine.row,'device':'cpu','torch_threads':4,'unit':'whole_N10_ms',
            'full_package_mean_ms':float(np.mean(samples)),'full_package_p95_ms':float(np.quantile(samples,.95)),
            'policy_only_mean_ms':float(np.mean(policy)),'policy_only_p95_ms':float(np.quantile(policy,.95)),
            'full_without_online_mean_ms':float(np.mean(without_online)),
            'full_without_online_p95_ms':float(np.quantile(without_online,.95)),
            'excludes_physical_service_and_metric_reduction':True,
            'policy_only_scope':'HAR actor forward; DDQN network forward; Induced Q induction/selection with cached prediction',
            'full_package_includes_induced_online':result.row=='A1','timed_slots':timed,
            'component_costs':result.costs,'signal_requirements':result.signal_requirements,
            'RSS':rss_bytes(),'research_evidence':False}


def storage_bound():
    # Numeric payload, plus an explicitly separated allowance for Python containers/optimizers.
    ddqn=100000*(2*88*4+2*21+8+8+1)
    raw_har=10*10000*(2*54*4+2*21+8*4+8*4+8*4+16)
    induced=10*2048*(10*10+10)*4
    # Also account for both raw and latent copies, including conservative object overhead.
    payload=max(ddqn,2*raw_har,induced)
    return {'DDQN_numeric_bytes':ddqn,'HAR_two_buffers_numeric_bytes':2*raw_har,
            'Induced_window_numeric_bytes':induced,'largest_numeric_replay':payload,
            'python_object_allowance_factor':4,'checkpoint_transaction_numeric_bytes':2*payload,
            'note':'planning bound only; full process RSS, model/optimizer and serialization must be measured in P6'}
