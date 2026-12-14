import copy
from pathlib import Path
from ..r5c1_framework_v1.protocol import ROOT,DOC,read,write,sha
from ..r5c1_framework_v1.sources import verify_manifest

SPEC=DOC/'design/ul_power075_training_v1_20261023.json'
RUN=ROOT/'results/revision_round2/r5c1_ul_power075_v1_20261023'
TECH=ROOT/'tmp/r5c1_ul_power075_v1_20261023'
PROOF=TECH/'preflight_acceptance.json'


def specification():
    s=read(SPEC);assert s['rows']==['B2'] and s['target']==20000 and s['training_repeats']==1
    old=read(ROOT/s['base_spec']);s['recipe']=copy.deepcopy(old['recipe']);s['controls']=copy.deepcopy(old['controls'])
    s['controls']['UL_power_factor']=.75
    for k in ['policy_root','train_seeds','episode_controlled','episode_passive']:assert s[k]==old[k]
    return s


def baseline_inputs():
    s=specification();base=ROOT/s['baseline_root'];d=read(base/'complete_20k.json')
    assert d['passed'];verify_manifest(d['sources'])
    verify_manifest(read(base/'tasks/B2/complete.json')['outputs'])
    paths=[base,ROOT/s['HAR_original_root']]
    return {p.relative_to(ROOT).as_posix():sha(p) for path in paths for p in path.rglob('*') if p.is_file()}


def sources():
    s=specification();base=ROOT/s['baseline_root'];d=read(base/'run_manifest.json');b=dict(d['sources']);verify_manifest(b)
    files=list(Path(__file__).parent.glob('*.py'))+[SPEC,ROOT/'scripts/r5c1_ul_power075_v1.py',ROOT/'tests/test_r5c1_ul_power075_v1.py']
    b.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return b


def verify():
    b=sources();inputs=baseline_inputs();p=read(PROOF) if PROOF.exists() else None
    ready=bool(p and p.get('passed') and p['sources']==b and p['baseline_inputs']==inputs)
    if ready:verify_manifest(p['evidence'])
    return dict(ready=ready,source_files=len(b),baseline_files=len(inputs),training_rows=['B2'],power_factor=.75,target=20000,
                formal_training_started=(RUN/'run_manifest.json').exists(),output_root=str(RUN),automatic_extension=False,final_test_opened=False)
