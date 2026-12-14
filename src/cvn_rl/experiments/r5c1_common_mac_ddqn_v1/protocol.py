from pathlib import Path
from ..r5c1_framework_v1.protocol import ROOT,DOC,read,sha,write
from ..r5c1_framework_v1.sources import verify_manifest

SPEC=DOC/'design/common_mac_ddqn_training_v1_20261023.json'
RUN=ROOT/'results/revision_round2/r5c1_common_mac_ddqn_v1_20261023'
TECH=ROOT/'tmp/r5c1_common_mac_ddqn_v1_20261023'
PROOF=TECH/'preflight_acceptance.json'


def specification():
    s=read(SPEC)
    assert s['training_rows']==['A2'] and s['target']==20000 and s['training_repeats']==1
    return s


def baseline_inputs():
    root=ROOT/specification()['baseline_run'];proof=read(root/'complete_20k.json')
    assert proof['passed'];verify_manifest(proof['sources']);verify_manifest(proof['outputs'])
    return {p.relative_to(ROOT).as_posix():sha(p) for p in root.rglob('*') if p.is_file()}


def sources():
    result=dict(read(ROOT/specification()['baseline_run']/'complete_20k.json')['sources']);verify_manifest(result)
    files=list(Path(__file__).parent.glob('*.py'))+[SPEC,ROOT/'scripts/r5c1_common_mac_ddqn_v1.py',ROOT/'tests/test_r5c1_common_mac_ddqn_v1.py']
    result.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return result


def verify():
    b=sources();inputs=baseline_inputs();p=read(PROOF) if PROOF.exists() else None
    ready=bool(p and p.get('passed') and p.get('sources')==b and p.get('baseline_inputs')==inputs)
    if ready:verify_manifest(p['evidence'])
    return dict(ready=ready,source_files=len(b),baseline_files=len(inputs),training_rows=['A2'],target=20000,
                manual_training_started=(RUN/'run_manifest.json').exists(),output_root=str(RUN),automatic_extension=False,final_test_opened=False)
