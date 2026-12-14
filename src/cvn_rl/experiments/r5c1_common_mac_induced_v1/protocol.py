from pathlib import Path
from ..r5c1_framework_v1.protocol import ROOT,DOC,read,sha,write
from ..r5c1_framework_v1.sources import verify_manifest

SPEC=DOC/'design/common_mac_induced_training_v1_20261023.json'
RUN=ROOT/'results/revision_round2/r5c1_common_mac_induced_v1_20261023'
TECH=ROOT/'tmp/r5c1_common_mac_induced_v1_20261023'
PROOF=TECH/'preflight_acceptance.json'


def specification():
    s=read(SPEC)
    assert s['training_rows']==['A1'] and s['target']==20000 and s['training_repeats']==1
    return s


def sources():
    # Explicit source files only. No pytest scratch or directory recursion.
    base=ROOT/'reports/revision_round2/r5c1_ol_mac_guard_probe_v1_20261023/complete.json'
    result=dict(read(base)['sources']);verify_manifest(result)
    files=list(Path(__file__).parent.glob('*.py'))+[SPEC,
        ROOT/'scripts/r5c1_common_mac_induced_v1.py',ROOT/'tests/test_r5c1_common_mac_induced_v1.py',
        ROOT/specification()['recipe_reference']]
    result.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return result


def verify():
    b=sources();proof=read(PROOF) if PROOF.exists() else None
    ready=bool(proof and proof.get('passed') and proof.get('sources')==b)
    if ready:verify_manifest(proof['evidence'])
    return dict(ready=ready,source_files=len(b),target=20000,training_rows=['A1'],
                manual_training_started=(RUN/'run_manifest.json').exists(),output_root=str(RUN),
                automatic_extension=False,final_test_opened=False)
