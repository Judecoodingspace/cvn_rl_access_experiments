"""Independent version bindings and retained preflight evidence only."""
from pathlib import Path
from ..r5c1_framework_v1.protocol import ROOT,DOC,read,sha
from ..r5c1_framework_v1.sources import verify_manifest
from ..r5c1_framework_v3.protocol import write

SPEC=DOC/'design/proposed_only_20k_v4_20261022.json'
PLAN=DOC/'design/implementation_plan_v4_20261022.md'
PARENT=ROOT/'results/revision_round2/r5c1_minimal_continuous_v3_20261022'
RUN_ROOT=ROOT/'results/revision_round2/r5c1_proposed_only_v4_20k_20261022'
TECH_ROOT=ROOT/'tmp/r5c1_v4_preflight_20261022'
PROOF=TECH_ROOT/'preflight_acceptance.json'
ROWS=['A2','B2']


def specification():
    s=read(SPEC)
    if s['schema']!='r5c1_proposed_only_v4_20k' or s['rows']!=ROWS or s['target']!=20000 or s['training_repeats']!=1:
        raise ValueError('unexpected v4 budget/row definition')
    verify_manifest(s['reference_bindings'])
    if s['controls']!={'OL_keep':2,'UL_power_factor':.5,'UL_relative_floor':.5,'UL_eta':.25}:
        raise ValueError('frozen mask/power candidate changed')
    return s


def sources():
    specification()
    original=read(ROOT/'results/revision_round2/r5c1_minimal_continuous_v3_to30k_20261022/run_manifest.json')['sources']
    verify_manifest(original)
    files=list(Path(__file__).parent.glob('*.py'))+[SPEC,SPEC.with_suffix('.md'),PLAN,
        ROOT/'scripts/r5c1_proposed_v4_20k.py',ROOT/'tests/test_r5c1_v4.py']
    return dict(original,**{p.relative_to(ROOT).as_posix():sha(p) for p in files},**specification()['reference_bindings'])


def baseline_inputs():
    paths=[PARENT/'run_manifest.json',PARENT/'preview_20k_complete.json']
    for row in ['A1','B1']:
        folder=PARENT/'tasks'/row
        paths += [folder/'training_snapshot.json',folder/'preview_complete.json']
        for k in [0,5000,10000,15000,20000]:
            p=folder/'validation'/f's{k}'/'66224001.json';r=read(p)
            if r['row']!=row or r['checkpoint']!=k or r['seed']!=66224001 or r['score']['slots']!=2500:
                raise ValueError('baseline reuse record identity mismatch')
            paths.append(p)
    return {p.relative_to(ROOT).as_posix():sha(p) for p in paths}


def verify():
    binding=sources();baseline=baseline_inputs();p=read(PROOF) if PROOF.exists() else None
    ready=bool(p and p.get('passed') and p['sources']==binding and p['baseline_inputs']==baseline
               and p.get('evidence_scope')=='persistent_only_v1')
    if ready: verify_manifest(p['evidence'])
    return {'ready':ready,'sources_verified':len(binding),'baseline_files_verified':len(baseline),
        'rows_trained':ROWS,'target_per_row':20000,'training_repeats':1,'old_RL_weights_used':False,
        'formal_training_started':(RUN_ROOT/'run_manifest.json').exists(),'endpoint_tests_opened':False,
        'automatic_beyond_20k':False,'output_root':str(RUN_ROOT)}
