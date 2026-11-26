"""
Бібліотеки: PuLP (MIT, github.com/coin-or/pulp), HiGHS (MIT, highs.dev).
"""
import sys
from collections import defaultdict

import pulp


def load(path):
    frags = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if not s.isdigit() or len(s) < 2:
                raise ValueError(f"Некоректний фрагмент: {s!r}")
            frags.append(s)
    return frags


def get_solver():
    kw = {"msg": False}
    available = pulp.listSolvers(onlyAvailable=True)
    if "HiGHS" in available:
        return pulp.HiGHS(**kw)
    if "PULP_CBC_CMD" in available:
        return pulp.PULP_CBC_CMD(**kw)
    sys.exit("Не знайдено розв'язувача. Встановіть: pip install pulp highspy")


def components(edges, head, tail):
    parent = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for e in edges:
        parent[find(tail[e])] = find(head[e])
    groups = defaultdict(list)
    for e in edges:
        groups[find(tail[e])].append(e)
    return list(groups.values())


def euler_path(edges, start, tail, head):
    # ейлерів шлях (Гірхольцер)
    adj = defaultdict(list)
    for e in edges:
        adj[tail[e]].append(e)
    stack = [(start, None)]
    result = []
    while stack:
        v, e_in = stack[-1]
        if adj[v]:
            e = adj[v].pop()
            stack.append((head[e], e))
        else:
            stack.pop()
            if e_in is not None:
                result.append(e_in)
    return result[::-1]


def solve(frags):
    n = len(frags)
    if n == 0:
        return []
    tail = [s[:2] for s in frags]
    head = [s[-2:] for s in frags]
    nodes = sorted(set(tail) | set(head))

    prob = pulp.LpProblem("puzzle", pulp.LpMaximize)

    def binvar(name):
        if hasattr(prob, "add_variable"):
            return prob.add_variable(name, cat="Binary")
        return pulp.LpVariable(name, cat="Binary")

    x = [binvar(f"x{i}") for i in range(n)]
    st = {v: binvar(f"s_{v}") for v in nodes}
    en = {v: binvar(f"t_{v}") for v in nodes}

    prob += 2 + pulp.lpSum((len(frags[i]) - 2) * x[i] for i in range(n))
    prob += pulp.lpSum(st.values()) == 1
    prob += pulp.lpSum(en.values()) == 1
    prob += pulp.lpSum(x) >= 1
    ins, outs = defaultdict(list), defaultdict(list)
    for i in range(n):
        outs[tail[i]].append(x[i])
        ins[head[i]].append(x[i])
    for v in nodes:
        prob += st[v] + pulp.lpSum(ins[v]) == en[v] + pulp.lpSum(outs[v])

    while True:
        status = prob.solve(get_solver())
        code = getattr(status, "status", status)
        if int(code) != 1:  # 1 = Optimal
            sys.exit("Розв'язувач не знайшов оптимум")
        used = [i for i in range(n) if x[i].value() and x[i].value() > 0.5]
        start = next(v for v in nodes if st[v].value() > 0.5)
        comps = components(used, head, tail)
        main = [c for c in comps if any(tail[e] == start for e in c)]
        detached = [c for c in comps if c not in main]
        if not detached:
            return euler_path(used, start, tail, head)
        # відірвані цикли: заборонити без входу ззовні
        for c in detached:
            cv = {tail[e] for e in c} | {head[e] for e in c}
            entering = [x[i] for i in range(n) if head[i] in cv and tail[i] not in cv]
            for e in c:
                prob += pulp.lpSum(entering) + pulp.lpSum(st[v] for v in cv) >= x[e]


def build(frags, path):
    if not path:
        return ""
    res = frags[path[0]]
    for e in path[1:]:
        assert res[-2:] == frags[e][:2]
        res += frags[e][2:]
    return res


def main():
    if len(sys.argv) < 2:
        print("Використання: python puzzle.py source.txt")
        sys.exit(1)
    frags = load(sys.argv[1])
    path = solve(frags)
    answer = build(frags, path)
    assert len(set(path)) == len(path)
    print(f"Фрагментів у файлі: {len(frags)}\n")
    print(f"Фрагментів у ланцюжку: {len(path)}\n")
    print(f"Довжина: {len(answer)}\n")
    print(f"Ланцюжок: {' & '.join(frags[i] for i in path)}\n")
    print(f"Відповідь: {answer}\n")


if __name__ == "__main__":
    main()
