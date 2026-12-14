"""Read-only evidence, including recursive project imports."""
import ast
from pathlib import Path
from .protocol import ROOT, CONTRACT, PLAN, DOC, contract, sha


def verify_existing():
    files = contract()['locked_existing_sources']
    changed = [rel for rel, item in files.items() if not (ROOT/rel).is_file() or sha(ROOT/rel) != item['sha256']]
    if changed:
        raise ValueError(f'protected sources changed: {changed}')
    return {'verified': len(files), 'changed': []}


def manifest():
    seeds = list((Path(__file__).parent).glob('*.py'))
    seeds += list((ROOT/'tests').glob('test_r5c1_framework*.py'))
    found, queue = set(), list(seeds)
    while queue:
        path = queue.pop().resolve()
        if path in found:
            continue
        found.add(path)
        parts = path.relative_to(ROOT/'src').with_suffix('').parts if path.is_relative_to(ROOT/'src') else ()
        pkg = parts[:-1]
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8-sig'))):
            names = []
            if isinstance(node, ast.Import):
                names = [n.name for n in node.names]
            elif isinstance(node, ast.ImportFrom):
                prefix = list(pkg[:len(pkg)-node.level+1]) if node.level else []
                base = prefix + (node.module.split('.') if node.module else [])
                names = ['.'.join(base)] + ['.'.join(base+[n.name]) for n in node.names]
            for name in names:
                if name.startswith('cvn_rl'):
                    base = ROOT/'src'/Path(*name.split('.'))
                    for candidate in [base.with_suffix('.py'), base/'__init__.py']:
                        if candidate.is_file() and candidate not in found:
                            queue.append(candidate)
    found.update([CONTRACT, PLAN, ROOT/contract()['normative_companion'],
                  DOC/'design/implementation_plan_v1_20261021.md', ROOT/'configs/r5c1_framework_comparison_v1.json',
                  ROOT/'scripts/r5c1_framework_comparison_v1.py', ROOT/'pyproject.toml'])
    audit_script=ROOT/'scripts/verify_r5c1_framework_implementation_v1.py'
    if audit_script.is_file():
        found.add(audit_script)
    found.update(ROOT/rel for rel in contract()['locked_existing_sources'])
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(found)}


def verify_manifest(files):
    changed = [rel for rel, h in files.items() if not (ROOT/rel).is_file() or sha(ROOT/rel) != h]
    if changed:
        raise ValueError(f'implementation manifest drift: {changed}')
