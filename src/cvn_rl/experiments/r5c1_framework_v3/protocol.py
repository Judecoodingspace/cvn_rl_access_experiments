"""Preview-only configuration, immutable bindings and small atomic JSON files."""
import time
from pathlib import Path
from ..r5c1_framework_v1.protocol import ROOT, DOC, read, sha, write as base_write
from ..r5c1_framework_v1.sources import verify_manifest

SPEC = DOC / 'design/minimal_continuous_run_v3_20261022.json'
RUN_ROOT = ROOT / 'results/revision_round2/r5c1_minimal_continuous_v3_20261022'
TECH_ROOT = ROOT / 'tmp/r5c1_minimal_v3_preflight_20261022'
PROOF = TECH_ROOT / 'preflight_acceptance.json'
ROWS = ['A1', 'A2', 'B1', 'B2']


def write(path, value):
    for attempt in range(12):
        try:
            return base_write(path, value)
        except PermissionError:
            if attempt == 11: raise
            time.sleep(.05*(attempt+1))


def specification():
    spec = read(SPEC)
    if (spec['schema'] != 'r5c1_minimal_continuous_run_v3' or spec['training_repeats_default'] != 1 or
        spec['rows'] != ROWS or spec['training']['early_preview_controlled'] != 20000):
        raise ValueError('unexpected preview scientific definition')
    verify_manifest(spec['source_bindings'])
    return spec


def sources():
    spec = specification()
    original = read(ROOT / 'results/revision_round2/r5c1_framework_mve_v1_20261021/run_manifest.json')['sources']
    verify_manifest(original)
    files = list(Path(__file__).parent.glob('*.py'))
    files += [ROOT / 'scripts/r5c1_minimal_continuous_v3.py', SPEC,
              ROOT / 'scripts/build_r5c1_v3_collector_step_20261022.py',
              ROOT / 'tests/test_minimal_continuous_v3.py',
              ROOT / 'src/cvn_rl/experiments/r5c1_framework_v2_candidate/protection.py']
    result = dict(original)
    result.update({p.relative_to(ROOT).as_posix(): sha(p) for p in files})
    return result


def verify():
    binding = sources()
    proof = read(PROOF) if PROOF.exists() else None
    ready = bool(proof and proof.get('passed') and proof.get('sources') == binding)
    return {'sources_verified': len(binding), 'preview_preflight_passed_current_sources': ready,
            'preview_training_started': (RUN_ROOT / 'run_manifest.json').exists(),
            'manual_command_required': True, 'allowed_training_endpoint': 20000,
            'automatic_80k_or_120k': False, 'output_root': str(RUN_ROOT)}
