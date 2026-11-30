"""Standard-library checks runnable even when PyTorch native loading is blocked.

Extracts the actual scoring functions from run.py; never generates results.
"""
import ast
import math
from pathlib import Path

tree=ast.parse(Path(__file__).with_name('run.py').read_text())
namespace={'math':math}
nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in {'scores','similarity'}]
exec(compile(ast.Module(body=nodes,type_ignores=[]),'run.py','exec'),namespace)
score=namespace['scores']; sim=namespace['similarity']
entry=dict(context='Normal',city='City A',round=1,accuracy=.72)
s,a,f,d,u,t=score(entry,'City A','Normal',1)
assert (s,a,f,d,t)==(1,.72,1,1,1)
assert abs(u-(.35+.25*.72+.2+.2))<1e-12
assert score(entry,'City A','Normal',11)[2]<f
assert score(entry,'City B','Normal',1)[5]==2
assert score(entry,'City A','Rain',1)[5]==3
assert score(entry,'City B','Rain',1)[5]==4
assert score(entry,'City B','Normal',1)[3]<d
assert sim('Normal','Rain')<.55 and sim('Rain','Fog')>=.55
for context in ['Normal','Rain','Fog','Congestion','Narrow roads','Construction']:
    assert all(0<=v<=1 for v in score(entry,'City B',context,30)[:5])
print('PASS: utility arithmetic, all priority tiers, freshness, destination relevance and compatibility gate. Training not exercised.')
