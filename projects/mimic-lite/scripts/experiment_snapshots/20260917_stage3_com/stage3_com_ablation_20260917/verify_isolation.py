import hashlib,json
from pathlib import Path
root=Path('/workspace/l0_mimic-lite'); out=Path('/experiment')
report=json.loads((out/'records/preflight.json').read_text())
changed=[p for p,h in report['source_files'].items() if hashlib.sha256((root/p).read_bytes()).hexdigest()!=h]
assert not changed,changed
result=dict(status='PASS',files_checked=len(report['source_files']),changed_source_files=changed)
(out/'records/isolation_verification.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
