"""Tag every triangle and edge segment of model.bin with an explode piece.

Writes explode.bin (one uint8 piece id per triangle / segment, per group and
kind, in the order of model.json) and explode.json (piece table + offsets).
Run from the repo root:  python3 tools/build_explode.py
Positions are only read, never changed: the page moves whole pieces.
"""
import json
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

man = json.load(open('model.json'))
buf = open('model.bin', 'rb').read()
EXT = 65535 * man['scale']

# Building grids, in metres from the model's min corner (Rhino axes, z up).
WALL_X = [2.5, 4.1, 6.25, 8.1, 10.1, 12.1, 14.1, 16.1, 18.1, 20.1, 22.1, 24.03, 26.1, 27.47]
WALL_Z = [10.72, 11.16, 14.16, 17.15, 20.16, 23.18, 26.16, 29.15]
BAY_X = [2.5, 6.1, 12.1, 18.1, 24.1, 27.5]
BAY_Y = [7.2, 13.5, 19.5, 25.7]
SLABS = [5.0, 8.0, 11.0, 14.0, 17.0, 20.0, 23.0, 26.0]   # level n sits on slab n-1
ROOF_LEVEL = len(SLABS) + 1


def u16(o, n): return np.frombuffer(buf, np.uint16, n, o)
def u32(o, n): return np.frombuffer(buf, np.uint32, n, o)


class Pieces:
    def __init__(self): self.keys, self.ids = [], {}
    def get(self, key):
        if key not in self.ids:
            self.ids[key] = len(self.keys); self.keys.append(key)
        return self.ids[key]


def cell(v, edges, lo, hi, tol):
    """Index of the grid cell that holds [lo, hi], or None if it spans more than one."""
    i = int(np.searchsorted(edges, (lo + hi) / 2)) - 1
    if i < 0 or i >= len(edges) - 1: return None
    return i if lo >= edges[i] - tol and hi <= edges[i + 1] + tol else None


def level(z):
    return int(sum(s <= z for s in SLABS))


def classify(gid, mn, mx, P):
    c = (mn + mx) / 2
    if gid == 'frame':
        return ('static',)
    if gid == 'roof':
        return ('lvl', ROOF_LEVEL)
    if gid == 'floors':
        if mx[2] - mn[2] > 3: return ('lvl', 0)          # topography block
        return ('lvl', level(c[2] + 0.3))
    if gid in ('interior', 'people'):
        return ('lvl', level(mn[2] + 0.3))
    if gid == 'envelope':
        side = -1 if mn[1] > 7.0 and mx[1] < 7.7 else 1 if mn[1] > 25.3 and mx[1] < 25.9 else 0
        if not side: return ('lvl', level(mn[2] + 0.3))
        i = cell(None, WALL_X, mn[0], mx[0], 0.06); j = cell(None, WALL_Z, mn[2], mx[2], 0.06)
        if i is None or j is None: return ('wall', side)
        return ('cell', side, i, j)
    if gid == 'net':
        part = 'top' if c[2] > 14 else 'bot'
        i = cell(None, BAY_X, mn[0], mx[0], 0.45); j = cell(None, BAY_Y, mn[1], mx[1], 0.45)
        if i is None or j is None: return ('net', part)
        return ('bay', part, i, j)
    raise ValueError(gid)


def components(Q, I):
    """Weld exact-equal quantised vertices, then label connected triangles."""
    keys, inv = np.unique(Q, axis=0, return_inverse=True)
    inv = inv.ravel(); J = inv[I]; n = len(keys)
    r = np.r_[J[:, 0], J[:, 1]]; c = np.r_[J[:, 1], J[:, 2]]
    lab = connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)), directed=False)[1]
    return keys, lab, J


def boxes(lab, P):
    n = lab.max() + 1
    mn = np.full((n, 3), 1e9); mx = np.full((n, 3), -1e9)
    np.minimum.at(mn, lab, P); np.maximum.at(mx, lab, P)
    return mn, mx


out = bytearray(); table = {}
for g in man['groups']:
    gid = g['id']; pcs = Pieces(); vmap = {}; arrays = {}
    for kind in ('solid', 'glass'):
        part = g[kind]
        if not part['idx'][1]: arrays[kind] = np.zeros(0, np.uint8); continue
        Q = u16(*part['pos']).reshape(-1, 3); I = u32(*part['idx']).reshape(-1, 3)
        keys, lab, J = components(Q, I)
        P = keys * (EXT / 65535)
        mn, mx = boxes(lab, P)
        pid = np.array([pcs.get(classify(gid, mn[k], mx[k], None)) for k in range(len(mn))])
        arrays[kind] = pid[lab[J[:, 0]]].astype(np.uint8)
        for k, l in zip(map(bytes, keys), lab): vmap[k] = pid[l]
    # Edge lines: take the piece of the mesh vertex they start on, else classify the segment itself.
    L = u16(*g['lines']).reshape(-1, 2, 3)
    seg = np.empty(len(L), np.uint8)
    for s in range(len(L)):
        p = vmap.get(bytes(L[s, 0])); p = vmap.get(bytes(L[s, 1])) if p is None else p
        if p is None:
            Pm = L[s] * (EXT / 65535)
            p = pcs.get(classify(gid, Pm.min(0), Pm.max(0), None))
        seg[s] = p
    arrays['lines'] = seg
    assert len(pcs.keys) < 256, (gid, len(pcs.keys))
    entry = {'pieces': [list(k) for k in pcs.keys]}
    for kind in ('solid', 'glass', 'lines'):
        entry[kind] = [len(out), len(arrays[kind])]; out += arrays[kind].tobytes()
    table[gid] = entry
    cnt = {}
    for kind in ('solid', 'glass', 'lines'):
        for p in arrays[kind]: cnt[pcs.keys[p][0]] = cnt.get(pcs.keys[p][0], 0) + 1
    print(gid, len(pcs.keys), 'pieces', cnt)

grid = {'wall_x': WALL_X, 'wall_z': WALL_Z, 'bay_x': BAY_X, 'bay_y': BAY_Y}
json.dump({'grid': grid, 'groups': table}, open('explode.json', 'w'), separators=(',', ':'))
open('explode.bin', 'wb').write(out)
print('explode.bin', len(out), 'bytes')
