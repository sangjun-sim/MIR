import itertools
import numpy as np
import spglib
from build_cell import ReferenceCell
from little_coreps import little_group_coreps

def ref_from_hall(h):
    s = spglib.get_symmetry_from_database(h)
    t = spglib.get_spacegroup_type(h)
    return ReferenceCell(np.eye(3), 
                         np.zeros((0,3)), 
                         np.zeros(0,int), 
                         np.zeros(0,int),
                         s["rotations"], 
                         s["translations"], 
                         t.number, 
                         t.international_short, 
                         None), t

seen = set()
res = {}

for h in range(1, 531):
    t = spglib.get_spacegroup_type(h)

    if t.number in seen or not t.international_short.startswith("P"):
        continue

    seen.add(t.number)
    ref, _ = ref_from_hall(h)
    pts = list(itertools.product([0, .5], repeat=3))

    # 
    if 143 <= t.number <= 194:
        pts += [(1/3, 1/3, 0), (1/3, 1/3, .5)]

    hits = []

    for k in pts:
        lg = little_group_coreps(ref, np.array(k))
        kinds = [c.kind for c in lg.coreps]
        if "b" in kinds:
            hits.append(tuple(np.round(k, 3)))

    if hits:
        res[t.number] = (t.international_short, hits)

for n, (s, h) in sorted(res.items()):
    print(n, s, h)

print("groups scanned:", len(seen))
