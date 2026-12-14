"""Bind the completed parent run and new operational code without editing v3."""
from pathlib import Path
from ..r5c1_framework_v1.protocol import ROOT, DOC, read, sha
from ..r5c1_framework_v1.sources import verify_manifest
from ..r5c1_framework_v3.protocol import RUN_ROOT as PARENT, SPEC as BASE_SPEC, sources as base_sources
from ..r5c1_framework_v3.protocol import specification as base_specification, write, ROWS

SPEC = DOC / 'design/continuation_20k_to30k_v3_20261022.json'
RUN_ROOT = ROOT / 'results/revision_round2/r5c1_minimal_continuous_v3_to30k_20261022'
TECH_ROOT = ROOT / 'tmp/r5c1_v3_to30k_preflight_20261022'
PROOF = TECH_ROOT / 'preflight_acceptance.json'
START = 20000
TARGET = 30000


def specification():
    plan = read(SPEC)
    if (plan['schema'] != 'r5c1_v3_continuation_20k_to30k' or plan['start'] != START or
        plan['target'] != TARGET or plan['rows'] != ROWS or plan['training_repeats'] != 1 or
        plan['base_spec_sha256'] != sha(BASE_SPEC) or plan['method_changes'] != []):
        raise ValueError('continuation scientific identity changed')
    base = base_specification()
    if plan['next_train_seeds'] != base['seeds']['train_physical'][4:6]:
        raise ValueError('next training episode seeds changed')
    return plan, base


def parent_inputs():
    complete = read(PARENT / 'preview_20k_complete.json')
    if not complete.get('passed') or complete['controlled_per_row'] != START:
        raise ValueError('completed four-row 20k parent is required')
    original = base_sources()
    if original != complete['sources']:
        raise ValueError('parent scientific sources changed')
    paths = [PARENT / 'run_manifest.json', PARENT / 'preview_20k_complete.json']
    inputs = {}
    for row in ROWS:
        folder = PARENT / 'tasks' / row
        receipt = read(folder / 'preview_complete.json')
        if receipt['controlled'] != START or receipt['sources'] != original:
            raise ValueError('parent row incomplete or source mismatch')
        verify_manifest(receipt['outputs'])
        inputs.update(receipt['outputs'])
        paths.append(folder / 'preview_complete.json')
        snap = read(folder / 'training_snapshot.json')
        if snap['controlled'] != START or snap['HAR_remaining'] or len(snap['episodes']) != 4:
            raise ValueError('parent is not a settled 20k episode boundary')
    inputs.update({p.relative_to(ROOT).as_posix(): sha(p) for p in paths})
    return inputs


def sources():
    specification()
    files = list(Path(__file__).parent.glob('*.py'))
    files += [ROOT / 'scripts/r5c1_continue_v3_to30k.py',
              ROOT / 'tests/test_r5c1_v3_continuation.py', SPEC,
              SPEC.with_suffix('.md')]
    result = dict(base_sources())
    result.update({p.relative_to(ROOT).as_posix(): sha(p) for p in files})
    return result


def verify():
    binding = sources(); parents = parent_inputs()
    proof = read(PROOF) if PROOF.exists() else None
    ready = bool(proof and proof.get('passed') and proof.get('evidence_scope') == 'persistent_artifacts_only_v1'
                 and proof['sources'] == binding and proof['parent_inputs'] == parents)
    if ready:
        verify_manifest(proof['evidence'])
    return {'ready': ready, 'sources_verified': len(binding), 'parent_artifacts_verified': len(parents),
            'start_per_row': START, 'target_per_row': TARGET, 'new_controlled_per_row': TARGET-START,
            'training_repeats': 1, 'method_changes': [], 'manual_training_started': (RUN_ROOT / 'run_manifest.json').exists(),
            'output_root': str(RUN_ROOT), 'endpoint_test_opened': False, 'automatic_beyond_30k': False}
