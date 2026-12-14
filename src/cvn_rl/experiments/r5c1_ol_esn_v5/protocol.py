"""Independent v5 binding; no changes to any retained v3/v4 source."""
from pathlib import Path
from ..r5c1_framework_v1.protocol import ROOT,DOC,read,sha
from ..r5c1_framework_v1.sources import verify_manifest
from ..r5c1_framework_v3.protocol import write

SPEC = DOC/'design/ol_esn_backbone_v5_20261022.json'
PLAN = DOC/'design/implementation_plan_ol_esn_v5_20261022.md'
RUN_ROOT = ROOT/'results/revision_round2/r5c1_ol_esn_v5_20261022'
TECH_ROOT = ROOT/'tmp/r5c1_ol_esn_v5_preflight_20261022'
PROOF = TECH_ROOT/'preflight_acceptance.json'
PARENT = ROOT/'results/revision_round2/r5c1_proposed_only_v4_20k_20261022'


def specification():
    s = read(SPEC)
    old = read(ROOT/'revision_round2/review_comments/action_plans/r5c1_framework_comparison/design/proposed_only_20k_v4_20261022.json')
    if (s['schema']!='r5c1_OL_ESN_v5' or s['row']!='A2' or s['target']!=20000 or
        s['first_stop']!=5000 or s['training_repeats']!=1 or s['recipe']!=old['recipe'] or
        s['controls']!=old['controls'] or s['train_seeds']!=old['train_seeds'] or
        s['evaluation']!=old['evaluation'] or s['policy_root']!=old['policy_root']):
        raise ValueError('v5 single-backbone experiment scope changed')
    if s['backbone']!={'reservoir_size':128,'reservoir_leak':.35,'reservoir_radius':.85}:
        raise ValueError('unexpected ESN recipe')
    if s['go_gate']!={'G_multiplier_vs_v4_5k':1.05,'PLR_not_worse_than_v4_5k':True,
        'CL_per_attempt_lower_than_v4_5k':True,'PU_active_risk_lower_than_A1_5k':True}:
        raise ValueError('prespecified 5k gate changed')
    return s


def sources():
    specification()
    original = read(PARENT/'run_manifest.json')['sources']; verify_manifest(original)
    files = list(Path(__file__).parent.glob('*.py')) + [SPEC,SPEC.with_suffix('.md'),PLAN,
        ROOT/'scripts/r5c1_ol_esn_v5.py',ROOT/'tests/test_r5c1_ol_esn_v5.py']
    return dict(original,**{p.relative_to(ROOT).as_posix():sha(p) for p in files})


def reference_inputs():
    paths = [PARENT/'run_manifest.json',PARENT/'complete_20k.json']
    for row in ['A1','A2']:
        for k in [0,5000,10000,15000,20000]:
            p = PARENT/'tasks'/row/'validation'/f's{k}'/'66224001.json'
            r = read(p)
            if r['row']!=row or r['checkpoint']!=k or r['seed']!=66224001 or r['score']['slots']!=2500:
                raise ValueError('matched reference identity differs')
            paths.append(p)
    return {p.relative_to(ROOT).as_posix():sha(p) for p in paths}


def verify():
    binding = sources(); refs = reference_inputs(); proof = read(PROOF) if PROOF.exists() else None
    ready = bool(proof and proof.get('passed') and proof['sources']==binding and proof['references']==refs)
    if ready: verify_manifest(proof['evidence'])
    return {'ready':ready,'sources_verified':len(binding),'reference_files_verified':len(refs),
        'new_rows':['A2_ESN'],'first_stop':5000,'maximum':20000,'automatic_continuation':False,
        'UL_changed':False,'training_repeats':1,'run_started':(RUN_ROOT/'run_manifest.json').exists(),
        'output_root':str(RUN_ROOT)}
