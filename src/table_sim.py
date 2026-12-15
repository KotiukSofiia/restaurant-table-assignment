"""
Пілотний експеримент до статті
«Порівняльний аналіз алгоритмів автоматичного призначення столиків
в системі онлайн-бронювання закладу ресторанного господарства».

Алгоритми: First-Fit, Best-Fit, Scoring, Hybrid (комбінований: Scoring + CP-SAT Repair).
Еталони: офлайн-оптимум (CP-SAT) і проміжний еталон Flex.
Запуск із кореня репозиторію: python3 src/table_sim.py --help
Потрібно: pip install ortools numpy pandas scipy
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import time
from dataclasses import dataclass, field

import numpy as np
from ortools.sat.python import cp_model

# --------------------------------------------------------------------------
# Параметри моделі
# --------------------------------------------------------------------------
OPEN, CLOSE = 0, 720          # 11:00 .. 23:00, хвилини від відкриття
SLOT = 15                     # крок вибору часу у формі бронювання, хв
BETA = 15                     # буфер оборотності столика, хв


# Профілі тривалості візиту (хв) для груп 1–2 / 3–4 / 5–8 / 9+ гостей
DURS = {"base": (90, 120, 150, 180),     # основний: формат повного обслуговування
        "short": (60, 75, 90, 120)}      # аналіз чутливості: ближче до [5, 15]
DUR = DURS["base"]


def set_durations(name: str):
    global DUR, TAU
    DUR = DURS[name]
    TAU = DUR[0] + BETA


def duration(g: int) -> int:
    """Тривалість візиту залежно від кількості гостей (хв)."""
    if g <= 2:
        return DUR[0]
    if g <= 4:
        return DUR[1]
    if g <= 8:
        return DUR[2]
    return DUR[3]


TAU = duration(1) + BETA
PEAK = (360, 660)              # вечірній пік 17:00–22:00: у ньому задається ρ       # мінімальна корисна тривалість інтервалу

# Склад залів: (місткість, кількість)
HALLS = {
    "S": [(2, 4), (4, 3), (6, 1)],
    "M": [(2, 8), (4, 8), (6, 2), (8, 2)],
    "L": [(2, 16), (4, 14), (6, 6), (8, 2), (12, 2)],
}

# Розподіли розміру групи.
# A — за даними Kimes & Robson (2004), 1 345 візитів, 210-місний ресторан:
#     1 — 4,2 %, 2 — 58,4 %, 3 — 17,4 %, 4 — 14,6 %, 5 — 3,8 %, 6+ — 1,7 %.
#     Частку 6+ розподілено як 6 — 1,0 %, 7–8 — 0,5 %, 9–12 — 0,2 %.
# B — «групова» альтернатива, узгоджена з квартилями reserve_visitors
#     датасету Recruit Restaurant (Q1 = 2, медіана = 3, Q3 = 5).
PARTY_DISTS = {
    "A": {1: .042, 2: .584, 3: .174, 4: .146, 5: .038, 6: .010,
          7: .003, 8: .002, 9: .001, 10: .001},
    "B": {1: .05, 2: .35, 3: .15, 4: .15, 5: .08, 6: .08, 7: .04, 8: .04,
          9: .02, 10: .02, 11: .01, 12: .01},
}

# Профілі навантаження: цільовий ρ і вага обіднього піку
PROFILES = {"0.6": (0.6, 0.35), "0.9": (0.9, 0.20), "1.2": (1.2, 0.15)}

ZONES = ("hall", "window")
P_ZONE_PREF = 0.3              # частка заявок із побажанням щодо зони
P_MANUAL_FIX = 0.05            # частка броней, зафіксованих менеджером вручну


# --------------------------------------------------------------------------
# Дані
# --------------------------------------------------------------------------
@dataclass
class Table:
    id: int
    cap: int
    zone: str


@dataclass
class Request:
    id: int
    start: int
    g: int
    zone_pref: str | None
    book_time: float           # момент надходження заявки (хв відносно відкриття)
    manual_fix: bool

    @property
    def end(self) -> int:      # кінець інтервалу зайнятості з буфером
        return self.start + duration(self.g) + BETA


def make_hall(name: str, seed: int = 7) -> list[Table]:
    rng = np.random.default_rng(seed)
    caps = [c for c, n in HALLS[name] for _ in range(n)]
    rng.shuffle(caps)          # номери столиків на плані не впорядковані за місткістю
    tables = []
    for i, c in enumerate(caps):
        zone = ZONES[1] if rng.random() < 0.3 else ZONES[0]
        tables.append(Table(i, c, zone))
    return tables


def gen_requests(tables, profile: str, dist: str, seed: int) -> list[Request]:
    rng = np.random.default_rng(seed)
    rho, w_lunch = PROFILES[profile]
    maxcap = max(t.cap for t in tables)
    sizes = [s for s in PARTY_DISTS[dist] if s <= maxcap]
    p = np.array([PARTY_DISTS[dist][s] for s in sizes])
    p = p / p.sum()
    capacity = sum(t.cap for t in tables) * (PEAK[1] - PEAK[0])
    reqs, load, rid = [], 0.0, 0
    while load < rho * capacity:
        g = int(rng.choice(sizes, p=p))
        d = duration(g)
        latest = CLOSE - d               # візит має завершитися до закриття
        if rng.random() < w_lunch:
            s = rng.normal(120, 60)      # 13:00 ± 60 хв
        else:
            s = rng.normal(480, 90)      # 19:00 ± 90 хв
        s = int(round(s / SLOT) * SLOT)
        if s < OPEN or s > latest:
            continue
        # завчасність бронювання: 35 % — у день візиту (0–6 год),
        # решта — за кілька днів (експоненційний розподіл, середнє 2 доби)
        if rng.random() < 0.35:
            lead = rng.uniform(15, 360)
        else:
            lead = 360 + rng.exponential(2 * 1440)
        zone = (ZONES[int(rng.integers(2))]
                if rng.random() < P_ZONE_PREF else None)
        reqs.append(Request(rid, s, g, zone, s - lead,
                            rng.random() < P_MANUAL_FIX))
        load += g * max(0, min(s + d + BETA, PEAK[1]) - max(s, PEAK[0]))
        rid += 1
    reqs.sort(key=lambda r: r.book_time)  # порядок надходження ≠ порядок візитів
    return reqs


# --------------------------------------------------------------------------
# Розклад столиків
# --------------------------------------------------------------------------
class Schedule:
    def __init__(self, tables):
        self.tables = tables
        self.iv = {t.id: [] for t in tables}     # відсортовані (start, end, rid)
        self.where = {}                           # rid -> table id

    def free(self, tid, s, e) -> bool:
        lst = self.iv[tid]
        k = bisect.bisect_left(lst, (s, -1, -1))
        if k < len(lst) and lst[k][0] < e:
            return False
        if k > 0 and lst[k - 1][1] > s:
            return False
        return True

    def neighbours(self, tid, s, e):
        lst = self.iv[tid]
        k = bisect.bisect_left(lst, (s, -1, -1))
        prev_end = lst[k - 1][1] if k > 0 else OPEN
        next_start = lst[k][0] if k < len(lst) else CLOSE + BETA
        return s - prev_end, next_start - e

    def add(self, tid, r: Request):
        bisect.insort(self.iv[tid], (r.start, r.end, r.id))
        self.where[r.id] = tid

    def remove(self, r: Request):
        tid = self.where.pop(r.id)
        self.iv[tid].remove((r.start, r.end, r.id))


def frag_penalty(delta: float) -> float:
    return (TAU - delta) / TAU if 0 < delta < TAU else 0.0


# --------------------------------------------------------------------------
# Онлайн-алгоритми
# --------------------------------------------------------------------------
class Policy:
    name = "base"

    def __init__(self, tables, **kw):
        self.tables = tables
        self.cmax = max(t.cap for t in tables)
        self.sched = Schedule(tables)
        self.reqs: dict[int, Request] = {}
        self.moves = 0
        self.repairs = 0
        self.rep_ok = 0           # перепризначення знайдено
        self.rep_infeasible = 0   # доведено, що розв'язку немає
        self.rep_timeout = 0      # ліміт часу вичерпано без розв'язку

    def candidates(self, r):
        return [t for t in self.tables
                if t.cap >= r.g and self.sched.free(t.id, r.start, r.end)]

    def choose(self, r, cands):
        raise NotImplementedError

    def offer(self, r: Request) -> bool:
        self.reqs[r.id] = r
        cands = self.candidates(r)
        if cands:
            self.sched.add(self.choose(r, cands).id, r)
            return True
        return self.on_fail(r)

    def on_fail(self, r) -> bool:
        return False


class FirstFit(Policy):
    name = "First-Fit"

    def choose(self, r, cands):
        return cands[0]


class BestFit(Policy):
    name = "Best-Fit"

    def choose(self, r, cands):
        return min(cands, key=lambda t: t.cap - r.g)


class Scoring(Policy):
    name = "Scoring"

    def __init__(self, tables, w=(1.0, 1.0, 0.2), **kw):
        super().__init__(tables)
        self.w = w

    def score(self, r, t):
        w1, w2, w3 = self.w
        left, right = self.sched.neighbours(t.id, r.start, r.end)
        frag = frag_penalty(left) + frag_penalty(right)
        zone = 1.0 if (r.zone_pref and r.zone_pref != t.zone) else 0.0
        return w1 * (t.cap - r.g) / self.cmax + w2 * frag + w3 * zone

    def choose(self, r, cands):
        return min(cands, key=lambda t: self.score(r, t))


class Hybrid(Scoring):
    name = "Hybrid"

    def __init__(self, tables, w=(1.0, 1.0, 0.2), window=60, tlimit=0.5, **kw):
        super().__init__(tables, w)
        self.window = window
        self.tlimit = tlimit

    def on_fail(self, r) -> bool:
        lo, hi = r.start - self.window, r.end + self.window
        now = r.book_time
        movable = [q for q in self.reqs.values()
                   if q.id in self.sched.where and q.start < hi and q.end > lo
                   and not q.manual_fix and q.start > now]   # ще не посаджені
        # швидка перевірка: чи вистачає місць у вікні взагалі
        if not movable:
            return False
        self.repairs += 1
        group = movable + [r]
        m = cp_model.CpModel()
        x = {}
        for q in group:
            lits = []
            for t in self.tables:
                if t.cap < q.g:
                    continue
                v = m.NewBoolVar("")
                x[q.id, t.id] = v
                lits.append(v)
            m.AddExactlyOne(lits)
        gids = {q.id for q in group}
        span_lo = min(q.start for q in group)
        span_hi = max(q.end for q in group)
        for t in self.tables:
            ivs = []
            for q in group:
                if (q.id, t.id) in x:
                    ivs.append(m.NewOptionalFixedSizeIntervalVar(
                        q.start, q.end - q.start, x[q.id, t.id], ""))
            if not ivs:
                continue
            for (s, e, qid) in self.sched.iv[t.id]:
                if qid not in gids and s < span_hi and e > span_lo:
                    ivs.append(m.NewFixedSizeIntervalVar(s, e - s, ""))
            m.AddNoOverlap(ivs)
        # надлишкові обмеження за класами місткості: посилюють LP-релаксацію
        # і дають змогу швидко довести, що перепризначення неможливе
        classes = {}
        for t in self.tables:
            classes.setdefault(t.cap, []).append(t.id)
        for p in sorted({q.start for q in group}):
            for c, tids in classes.items():
                busy = sum(1 for tid in tids for (s, e, qid) in self.sched.iv[tid]
                           if qid not in gids and s <= p < e)
                cover = [x[q.id, tid] for q in group for tid in tids
                         if (q.id, tid) in x and q.start <= p < q.end]
                if cover and len(cover) > len(tids) - busy:
                    m.Add(sum(cover) <= len(tids) - busy)
        changed = [x[q.id, self.sched.where[q.id]].Not() for q in movable]
        m.Minimize(sum(changed))
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = self.tlimit
        solver.parameters.num_workers = 1
        st = solver.Solve(m)
        if st == cp_model.INFEASIBLE:
            self.rep_infeasible += 1
            return False
        if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            self.rep_timeout += 1
            return False
        self.rep_ok += 1
        for q in movable:
            self.sched.remove(q)
        for q in group:
            for t in self.tables:
                if (q.id, t.id) in x and solver.Value(x[q.id, t.id]):
                    self.sched.add(t.id, q)
        self.moves += int(solver.ObjectiveValue())
        return True


class Flex(Policy):
    """Проміжний еталон: заявку приймають, якщо всі прийняті броні разом із нею
    можна розмістити хоч якось. Ще не посаджені й не зафіксовані броні можна
    вільно переставляти між класами місткості без обмеження вікна і часу.
    Тому різниця OPT − Flex показує втрати від того, що майбутні заявки
    невідомі, а різниця Flex − алгоритм — втрати від вибору столиків."""
    name = "Flex"

    def __init__(self, tables, **kw):
        super().__init__(tables)
        self.n = {}
        for t in tables:
            self.n[t.cap] = self.n.get(t.cap, 0) + 1
        self.caps = sorted(self.n)
        self.cls = {}             # rid -> клас місткості
        self.timeouts = 0
        self.pruned = 0           # відхилено за необхідною умовою
        self.solver_calls = 0

    def _load(self, c, p, exclude=None):
        return sum(1 for q in self.reqs.values()
                   if self.cls.get(q.id) == c and q.start <= p < q.end
                   and q.id != exclude)

    def _fits(self, c, r):
        pts = {r.start} | {q.start for q in self.reqs.values()
                           if self.cls.get(q.id) == c and r.start <= q.start < r.end}
        return all(self._load(c, p) < self.n[c] for p in pts)

    def offer(self, r):
        self.reqs[r.id] = r
        for c in self.caps:
            if c >= r.g and self._fits(c, r):
                self.cls[r.id] = c
                return True
        now = r.book_time
        acc = [q for q in self.reqs.values() if q.id in self.cls]
        fixed = [q for q in acc if q.manual_fix or q.start <= now]
        mov = [q for q in acc if not (q.manual_fix or q.start <= now)] + [r]
        # Необхідна умова: для кожного порогу місткості c_k у кожен момент
        # кількість броней, яким потрібен столик місткості не менше c_k,
        # не може перевищувати кількість таких столиків. Якщо умова порушена,
        # розміщення точно не існує, і розв'язувач не потрібен.
        pts = {r.start} | {q.start for q in acc if r.start <= q.start < r.end}
        fixed_ids = {q.id for q in fixed}
        for p in pts:
            act = [q for q in mov if q.start <= p < q.end] + \
                  [q for q in fixed if q.start <= p < q.end]
            for k, ck in enumerate(self.caps):
                prev = self.caps[k - 1] if k else 0
                need = sum(1 for q in act if (q.id in fixed_ids and self.cls[q.id] >= ck)
                           or (q.id not in fixed_ids and q.g > prev))
                if need > sum(self.n[c] for c in self.caps if c >= ck):
                    self.pruned += 1
                    return False
        self.solver_calls += 1
        m = cp_model.CpModel()
        y = {}
        for q in mov:
            lits = []
            for c in self.caps:
                if c >= q.g:
                    y[q.id, c] = m.NewBoolVar("")
                    lits.append(y[q.id, c])
            m.AddExactlyOne(lits)
        pts = sorted({q.start for q in mov} | {q.start for q in fixed})
        for c in self.caps:
            for p in pts:
                busy = sum(1 for q in fixed if self.cls[q.id] == c and q.start <= p < q.end)
                cover = [y[q.id, c] for q in mov if (q.id, c) in y and q.start <= p < q.end]
                if cover and len(cover) > self.n[c] - busy:
                    m.Add(sum(cover) <= self.n[c] - busy)
        sol = cp_model.CpSolver()
        sol.parameters.max_time_in_seconds = 20.0
        sol.parameters.num_workers = 1
        st = sol.Solve(m)
        if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            for q in mov:
                for c in self.caps:
                    if (q.id, c) in y and sol.Value(y[q.id, c]):
                        self.cls[q.id] = c
            return True
        if st != cp_model.INFEASIBLE:
            self.timeouts += 1
        return False


POLICIES = {"First-Fit": FirstFit, "Best-Fit": BestFit,
            "Scoring": Scoring, "Hybrid": Hybrid}


# --------------------------------------------------------------------------
# Офлайн-оптимум
# --------------------------------------------------------------------------
def offline_opt(tables, reqs, tlimit=30.0, workers=1):
    """Точний офлайн-оптимум. Столики однакової місткості взаємозамінні, тому
    змінні вводяться для пари (заявка, клас місткості). Множину інтервалів
    можна розмістити на n однакових столиках тоді й лише тоді, коли в жодний
    момент не перетинається більше n із них (інтервальні графи досконалі),
    тому достатньо обмежень у моменти початку інтервалів. Загальна вимога
    офлайн-задачі — та сама, що й у формулюванні з NoOverlap для кожного
    столика (розд. 2.2.5), але модель не має симетрії і розв'язується швидко."""
    classes = {}
    for t in tables:
        classes[t.cap] = classes.get(t.cap, 0) + 1
    m = cp_model.CpModel()
    y = {}
    for r in reqs:
        lits = []
        for c in classes:
            if c >= r.g:
                y[r.id, c] = m.NewBoolVar("")
                lits.append(y[r.id, c])
        m.AddAtMostOne(lits)
    points = sorted({r.start for r in reqs})
    for c, n in classes.items():
        for p in points:
            cover = [y[r.id, c] for r in reqs
                     if (r.id, c) in y and r.start <= p < r.end]
            if len(cover) > n:
                m.Add(sum(cover) <= n)
    m.Maximize(sum(r.g * y[r.id, c] for r in reqs for c in classes
                   if (r.id, c) in y))
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = tlimit
    s.parameters.num_workers = workers
    st = s.Solve(m)
    return (int(s.ObjectiveValue()), int(s.BestObjectiveBound()),
            st == cp_model.OPTIMAL)


# --------------------------------------------------------------------------
# Прогін
# --------------------------------------------------------------------------
def run_online(policy_cls, tables, reqs, **kw):
    pol = policy_cls(tables, **kw)
    times, served, accepted, frag_rej = [], 0, 0, 0
    zone_ok = zone_req = 0
    for r in reqs:
        t0 = time.perf_counter()
        ok = pol.offer(r)
        times.append((time.perf_counter() - t0) * 1000)
        if ok:
            accepted += 1
            served += r.g
        elif not isinstance(pol, Flex):
            free = [t for t in tables if pol.sched.free(t.id, r.start, r.end)]
            if sum(t.cap for t in free) >= r.g:
                frag_rej += 1
    if isinstance(pol, Flex):
        return dict(served=served, accepted=accepted, n=len(reqs),
                    guests=sum(r.g for r in reqs), flex_timeouts=pol.timeouts,
                    flex_pruned=pol.pruned, flex_calls=pol.solver_calls,
                    t_mean=float(np.mean(times)), t_max=float(np.max(times)))
    # зони рахуємо за остаточним розкладом
    for r in reqs:
        if r.id in pol.sched.where and r.zone_pref:
            zone_req += 1
            zone_ok += tables[pol.sched.where[r.id]].zone == r.zone_pref
    seat_min = sum(r.g * duration(r.g) for r in reqs if r.id in pol.sched.where)
    cap_min = sum(t.cap for t in tables) * (CLOSE - OPEN)
    return dict(served=served, accepted=accepted, n=len(reqs),
                guests=sum(r.g for r in reqs), util=seat_min / cap_min,
                frag_rej=frag_rej, t_mean=float(np.mean(times)),
                t_p95=float(np.percentile(times, 95)),
                t_max=float(np.max(times)),
                moves=pol.moves, repairs=pol.repairs, rep_ok=pol.rep_ok,
                rep_infeasible=pol.rep_infeasible, rep_timeout=pol.rep_timeout,
                zone_ok=zone_ok / zone_req if zone_req else float("nan"))


def run_instance(args):
    hall, profile, dist, seed, w, opt_limit, dur = args
    set_durations(dur)
    tables = make_hall(hall)
    reqs = gen_requests(tables, profile, dist, seed)
    rows = []
    opt, bound, proven = offline_opt(tables, reqs, tlimit=opt_limit)
    for name, cls in POLICIES.items():
        res = run_online(cls, tables, reqs, w=w)
        res.update(alg=name, hall=hall, profile=profile, dist=dist, seed=seed,
                   dur=dur, opt=opt, bound=bound, proven=proven)
        rows.append(res)
    res = run_online(Flex, tables, reqs)
    res.update(alg="Flex", hall=hall, profile=profile, dist=dist, seed=seed,
               dur=dur, opt=opt, bound=bound, proven=proven)
    rows.append(res)
    rows.append(dict(alg="Offline-OPT", hall=hall, profile=profile, dist=dist,
                     seed=seed, dur=dur, served=opt, guests=sum(r.g for r in reqs),
                     n=len(reqs), opt=opt, bound=bound, proven=proven))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results.jsonl")
    ap.add_argument("--halls", default="S,M,L")
    ap.add_argument("--profiles", default="0.6,0.9,1.2")
    ap.add_argument("--dist", default="A")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--w", default="1,1,0.2")
    ap.add_argument("--opt-limit", type=float, default=30.0)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--dur", default="base", choices=list(DURS))
    a = ap.parse_args()
    w = tuple(float(v) for v in a.w.split(","))
    jobs = [(h, p, a.dist, a.seed0 + s, w, a.opt_limit, a.dur)
            for h in a.halls.split(",") for p in a.profiles.split(",")
            for s in range(a.seeds)]
    from multiprocessing import Pool
    with Pool(a.procs) as pool, open(a.out, "a") as f:
        for i, rows in enumerate(pool.imap_unordered(run_instance, jobs)):
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{i + 1}/{len(jobs)}", flush=True)
