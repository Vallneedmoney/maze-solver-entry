import os
from heapq import heappush, heappop
from re import compile as _re_compile

_RUN_RE = _re_compile(rb"[^#]+")

_MONO_TRANS = bytes.maketrans(b"#SE.", b"0111")
_GRID_TRANS = bytes.maketrans(b".#\nSE", b"\x00\x03\x03\x01\x02")


def monotone(chunk, stride, s, e):
    """Return Manhattan distance if a monotone S->E path exists, else None."""
    rs, cs = divmod(s, stride)
    re_, ce = divmod(e, stride)
    if rs == re_ or cs == ce:
        a, b = (s, e) if s < e else (e, s)
        seg = chunk[a:b + 1] if rs == re_ else chunk[a:b + 1:stride]
        if b"#" not in seg:
            return abs(rs - re_) + abs(cs - ce)
        return None
    dr = 1 if re_ > rs else -1
    c1, c2 = (cs, ce) if cs < ce else (ce, cs)
    width = c2 - c1 + 1
    trans = _MONO_TRANS
    reach = 0
    r = rs
    while True:
        seg = chunk[r * stride + c1:r * stride + c2 + 1]
        if ce < cs:
            seg = seg[::-1]
        o = int(seg.translate(trans), 2)
        if r == rs:
            x = 1 << (width - 1)
        else:
            x = o & reach
            if not x:
                return None
        if x != o:
            # propagate reachability toward ce (rightward = shift right),
            # masked doubling so jumps never cross a wall
            m = o
            k = 1
            while k < width:
                x |= m & (x >> k)
                if x == o:
                    break
                m &= m >> k
                k <<= 1
        reach = x
        if r == re_:
            if reach & 1:
                return abs(rs - re_) + abs(cs - ce)
            return None
        r += dr


def run_graph(chunk, stride, s, e):
    """Exact shortest path on the graph of maximal horizontal open runs.

    A state is entering a run at a column with a distance; crossing to an
    overlapping run in the row above/below at the clamped column dominates
    every other crossing column for that state.
    """
    rows = chunk.split(b"\n")
    runs = []        # (c1, c2) per run; row implicit via row_runs
    row_runs = []
    for row in rows:
        ids = []
        for m in _RUN_RE.finditer(row):
            ids.append(len(runs))
            runs.append((m.start(), m.end() - 1))
        row_runs.append(ids)
    adj = [[] for _ in runs]
    for r in range(len(rows) - 1):
        A = row_runs[r]
        B = row_runs[r + 1]
        i = j = 0
        while i < len(A) and j < len(B):
            a1, a2 = runs[A[i]]
            b1, b2 = runs[B[j]]
            lo = a1 if a1 > b1 else b1
            hi = a2 if a2 < b2 else b2
            if lo <= hi:
                adj[A[i]].append((B[j], lo, hi))
                adj[B[j]].append((A[i], lo, hi))
            if a2 < b2:
                i += 1
            else:
                j += 1
    rs, cs = divmod(s, stride)
    re_, ce = divmod(e, stride)
    start = target = -1
    for i in row_runs[rs]:
        if runs[i][0] <= cs <= runs[i][1]:
            start = i
            break
    for i in row_runs[re_]:
        if runs[i][0] <= ce <= runs[i][1]:
            target = i
            break
    heap = [(0, start, cs)]
    settled = [[] for _ in runs]
    push = heappush
    pop = heappop
    while heap:
        d, u, col = pop(heap)
        if u < 0:
            return d
        dom = False
        for d0, c0 in settled[u]:
            if d0 + abs(c0 - col) <= d:
                dom = True
                break
        if dom:
            continue
        settled[u].append((d, col))
        if u == target:
            push(heap, (d + abs(ce - col), -1, ce))
        for v, lo, hi in adj[u]:
            x = col if lo <= col <= hi else (lo if col < lo else hi)
            push(heap, (d + abs(x - col) + 1, v, x))
    return -1


def bidirectional(chunk, stride, s, e):
    """Level-by-level bidirectional BFS, expanding the smaller frontier.

    The first crossing edge found joins the two frontiers (the far cell
    cannot be interior: it would have claimed the near cell when it was
    expanded), so da + db + 1 is exact.
    """
    grid = list(b"\x03" * stride + chunk.translate(_GRID_TRANS)
                + b"\x03" + b"\x03" * stride)
    fa = [s + stride]
    fb = [e + stride]
    da = db = 0
    while fa and fb:
        if len(fa) <= len(fb):
            nxt = []
            append = nxt.append
            for u in fa:
                v = u + 1
                g = grid[v]
                if not g:
                    grid[v] = 1
                    append(v)
                elif g == 2:
                    return da + db + 1
                v = u - 1
                g = grid[v]
                if not g:
                    grid[v] = 1
                    append(v)
                elif g == 2:
                    return da + db + 1
                v = u + stride
                g = grid[v]
                if not g:
                    grid[v] = 1
                    append(v)
                elif g == 2:
                    return da + db + 1
                v = u - stride
                g = grid[v]
                if not g:
                    grid[v] = 1
                    append(v)
                elif g == 2:
                    return da + db + 1
            fa = nxt
            da += 1
        else:
            nxt = []
            append = nxt.append
            for u in fb:
                v = u + 1
                g = grid[v]
                if not g:
                    grid[v] = 2
                    append(v)
                elif g == 1:
                    return da + db + 1
                v = u - 1
                g = grid[v]
                if not g:
                    grid[v] = 2
                    append(v)
                elif g == 1:
                    return da + db + 1
                v = u + stride
                g = grid[v]
                if not g:
                    grid[v] = 2
                    append(v)
                elif g == 1:
                    return da + db + 1
                v = u - stride
                g = grid[v]
                if not g:
                    grid[v] = 2
                    append(v)
                elif g == 1:
                    return da + db + 1
            fb = nxt
            db += 1
    return -1


def solve_maze(chunk):
    w = chunk.find(b"\n")
    if w < 0:
        w = len(chunk)
    stride = w + 1
    s = chunk.find(b"S")
    e = chunk.find(b"E")
    if b"#" not in chunk:
        return abs(s // stride - e // stride) + abs(s % stride - e % stride)
    cells = len(chunk) - (len(chunk) + 1) // stride + 1
    if cells >= 2500:
        ans = monotone(chunk, stride, s, e)
        if ans is not None:
            return ans
        height = (len(chunk) + 1) // stride
        if (chunk.count(b"#.") + height) * 14 < cells:
            return run_graph(chunk, stride, s, e)
    return bidirectional(chunk, stride, s, e)


def solve(data):
    out = []
    for chunk in data.split(b"\n\n"):
        if chunk.endswith(b"\n"):
            chunk = chunk[:-1]
        if chunk:
            out.append(str(solve_maze(chunk)))
    return "\n".join(out) + "\n"


def main():
    name = os.listdir("/input")[0]
    with open("/input/" + name, "rb") as f:
        data = f.read()
    result = solve(data)
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open("/output/" + out_name, "w") as f:
        f.write(result)


if __name__ == "__main__":
    main()
