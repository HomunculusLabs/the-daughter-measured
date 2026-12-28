"""Solve the conditional capacity problem. No labels or reader responses.
A line may meet both direction-specific screens. Duplicating it as two nodes for
bipartite matching would be wrong. Use general matching, and certify every count
by deleting a barrier set and counting how many pairs can fit in each remainder.
"""
from collections import deque
from design import ADDRESS,IMAGE,bins,CAL,freepairs

def maxmatch(adj):
    # Alternating-path search with odd-cycle shrinking on integer vertices.
    n=len(adj);mate=[-1]*n
    def augment(root):
        base=list(range(n));parent=[-1]*n;outer={root};queue=deque([root])
        def ancestor(x,y):
            seen=set()
            while True:
                x=base[x];seen.add(x)
                if mate[x]<0:break
                x=parent[mate[x]]
            while base[y] not in seen:y=parent[mate[base[y]]]
            return base[y]
        def mark(x,z,back,ring):
            while base[x]!=z:
                ring.update([base[x],base[mate[x]]]);parent[x]=back
                back=mate[x];x=parent[back]
        while queue:
            x=queue.popleft()
            for y in adj[x]:
                if base[x]==base[y] or mate[x]==y:continue
                if y==root or (mate[y]!=-1 and parent[mate[y]]!=-1):
                    z=ancestor(x,y);ring=set()
                    mark(x,z,y,ring);mark(y,z,x,ring)
                    for v in range(n):
                        if base[v] in ring:
                            base[v]=z
                            if v not in outer:outer.add(v);queue.append(v)
                elif parent[y]==-1:
                    parent[y]=x
                    if mate[y]==-1:
                        while y!=-1:
                            prev=parent[y];nxt=mate[prev] if prev!=-1 else -1
                            mate[y]=prev
                            if prev!=-1:mate[prev]=y
                            y=nxt
                        return True
                    v=mate[y];outer.add(v);queue.append(v)
        return False
    for r in range(n):
        if mate[r]==-1:augment(r)
    assert all(v<0 or (v in adj[u] and mate[v]==u) for u,v in enumerate(mate))
    return [(u,v) for u,v in enumerate(mate) if u<v]

def components(adj,cut):
    todo=set(range(len(adj)))-cut;cc=[]
    while todo:
        v=todo.pop();part={v};todo2=[v]
        while todo2:
            x=todo2.pop()
            for y in adj[x]:
                if y in todo:part.add(y);todo.remove(y);todo2.append(y)
        cc.append(sorted(part))
    return cc

def upper(adj,cut):return len(cut)+sum(len(c)//2 for c in components(adj,cut))

def solve(adj):
    pairs=maxmatch(adj);cut=set();n=len(adj)
    if upper(adj,cut)>len(pairs):
        # Find vertices left unmatched under at least one optimal solution,
        # using the same solver on a vertex-deleted graph. Validate the resulting
        # upper bound independently of that solver's correctness.
        exposed=set(range(n))-{v for e in pairs for v in e}
        for i in range(n):
            if i not in exposed:
                pruned=[[] if j==i else [v for v in vs if v!=i] for j,vs in enumerate(adj)]
                if len(maxmatch(pruned))==len(pairs):exposed.add(i)
        cut={y for x in exposed for y in adj[x]}-exposed
    assert len(pairs)==upper(adj,cut)
    return pairs,sorted(cut)

def flags(v,mode):
    if mode=='free':return (True,True)
    parts=[v['x'],v['y']];g=v['g']
    return tuple(bool(ADDRESS.intersection(parts[k])) and (mode=='local_N' or bool(IMAGE[g[1-k]].intersection(parts[1-k]))) for k in (0,1))

def graph(rows,mode):
    f=[flags(v,mode) for v in rows];adj=[[] for v in rows]
    for i,x in enumerate(rows):
        for j in range(i+1,len(rows)):
            if abs(x['lp']-rows[j]['lp'])>CAL:break
            if (f[i][0] and f[j][1]) or (f[i][1] and f[j][0]):adj[i].append(j);adj[j].append(i)
    return adj

def certify(rows):
    records=[]
    for key,vs in bins(rows):
        counts=[]
        for mode in ['free','local_N','local_NP']:
            adj=graph(vs,mode);pairs,cut=solve(adj);ids=[v['id'] for v in vs];counts.append(len(pairs))
            if mode=='free':assert len(pairs)==len(freepairs(vs))
            records.append(dict(g=key[0],suffix=key[1],h=key[2],mode=mode,ids=ids,edges=sum(map(len,adj))//2,pairs=[[ids[i],ids[j]] for i,j in pairs],barrier=[ids[i] for i in cut]))
        assert counts[0]>=counts[1]>=counts[2]
    return records
