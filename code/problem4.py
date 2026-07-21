"""问题四：Bootstrap 联合可靠性约束下的多目标鲁棒任务规划。

输入：问题三 10 Hz 总协方差轨迹、问题三 Bootstrap 参数样本、附件4目标表。
输出：候选任务审计、冲突图、Pareto 前沿、推荐计划、约束核验、消融结果和中文 PDF 图。
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.stats import beta as beta_dist


PARAMS = {
    "S": {"dmin": 5.0, "dmax": 30.0, "vmax": 2.0, "amax": 1.5, "prep": 1.5, "upper": 1},
    "P": {"dmin": 10.0, "dmax": 40.0, "vmax": 1.5, "amax": 1.5, "prep": 0.5, "upper": 6},
}


@dataclass
class Candidate:
    idx: int
    kind: str
    target: str
    target_x: float
    target_y: float
    start_idx: int
    end_idx: int
    start_s: float
    end_s: float
    successes: int
    empirical: float
    cp_lower: float
    margin_q05: float
    angles: np.ndarray | None = None


def cli() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description="运行问题四鲁棒任务规划")
    p.add_argument("--source-dir", type=Path, default=root / "source")
    p.add_argument("--problem3-dir", type=Path, default=root / "code" / "outputs" / "problem3")
    p.add_argument("--output-dir", type=Path, default=root / "code" / "outputs" / "problem4")
    p.add_argument("--figures-dir", type=Path, default=root / "figures" / "problem4")
    p.add_argument("--bootstrap-samples", type=int, default=500)
    p.add_argument("--oob-samples", type=int, default=200)
    p.add_argument("--dense-step", type=float, default=0.02)
    p.add_argument("--reliability", type=float, default=0.95)
    p.add_argument("--beta", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=20260721)
    p.add_argument("--solver-time-limit", type=float, default=120.0)
    p.add_argument("--mip-gap", type=float, default=0.0)
    p.add_argument("--max-candidates-per-target", type=int, default=80,
                   help="每个目标、每种任务保留的可靠候选上限；按安全裕度分层抽取")
    return p.parse_args()


def setup_logging(out: Path) -> logging.Logger:
    out.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("problem4")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    fh = logging.FileHandler(out / "problem4.log", encoding="utf-8")
    sh = logging.StreamHandler(sys.stdout)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh.setFormatter(fmt); sh.setFormatter(fmt)
    logger.addHandler(fh); logger.addHandler(sh)
    return logger


def chinese_font() -> str:
    for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS"):
        try:
            font_manager.findfont(name, fallback_to_default=False)
            return name
        except ValueError:
            pass
    return "DejaVu Sans"


def find_file(root: Path, name: str) -> Path:
    found = list(root.rglob(name))
    if not found:
        raise FileNotFoundError(f"未找到 {name}: {root}")
    return found[0]


def load_targets(source_dir: Path) -> dict[str, dict[str, tuple[float, float]]]:
    path = find_file(source_dir, "附件4.xlsx")
    book = pd.ExcelFile(path)
    result: dict[str, dict[str, tuple[float, float]]] = {}
    for kind, sheet in zip(("S", "P"), book.sheet_names[:2]):
        raw = pd.read_excel(path, sheet_name=sheet)
        if raw.shape[1] < 3:
            raise ValueError(f"附件4工作表 {sheet} 至少需要3列")
        ids = raw.iloc[:, 0].astype(str).str.strip()
        xs = pd.to_numeric(raw.iloc[:, 1], errors="raise")
        ys = pd.to_numeric(raw.iloc[:, 2], errors="raise")
        result[kind] = {i: (float(x), float(y)) for i, x, y in zip(ids, xs, ys)}
    return result


def _load_state_scenario_file(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"缺少问题三完整状态场景文件: {path}")
    with np.load(path, allow_pickle=False) as archive:
        if "time_s" not in archive or "states" not in archive:
            raise ValueError(f"状态场景文件缺少time_s或states数组: {path}")
        time_s = np.asarray(archive["time_s"], dtype=np.float64)
        states = np.asarray(archive["states"], dtype=np.float32)
    if states.ndim != 3 or states.shape[1:] != (len(time_s), 6):
        raise ValueError(f"状态场景维度错误，应为(场景数, 时刻数, 6): {states.shape}")
    if not np.isfinite(states).all() or not np.isfinite(time_s).all():
        raise ValueError(f"状态场景含非有限数值: {path}")
    return time_s, states


def load_problem3(problem3_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    df = pd.read_csv(problem3_dir / "trajectory_10hz_total_covariance.csv")
    if len(df) < 2:
        raise ValueError("问题三轨迹行数不足")
    t = df.iloc[:, 0].to_numpy(float)
    state = df.iloc[:, 1:7].to_numpy(float)
    dt = np.diff(t)
    if not np.allclose(dt, 0.1, atol=1e-7):
        raise ValueError("问题三输出不是严格10 Hz时间轴")
    scenario_time, scenarios = _load_state_scenario_file(problem3_dir / "bootstrap_state_scenarios.npz")
    oob_time, oob_scenarios = _load_state_scenario_file(problem3_dir / "bootstrap_state_scenarios_oob.npz")
    if (
        len(t) != len(scenario_time)
        or len(t) != len(oob_time)
        or not np.allclose(t, scenario_time, rtol=0.0, atol=1e-8)
        or not np.allclose(t, oob_time, rtol=0.0, atol=1e-8)
    ):
        raise ValueError("问题三名义轨迹、Bootstrap场景与袋外场景的时间轴不一致")
    return t, state, scenarios, oob_scenarios


def hermite_dense(states: np.ndarray, sub: int = 5) -> np.ndarray:
    """五次 Hermite 桥接；同时匹配相邻节点的位置、速度和加速度。"""
    p0, p1 = states[:, :-1, 0:2], states[:, 1:, 0:2]
    v0, v1 = states[:, :-1, 2:4], states[:, 1:, 2:4]
    a0, a1 = states[:, :-1, 4:6], states[:, 1:, 4:6]
    h = 0.1
    c0 = p0; c1 = h * v0; c2 = 0.5 * h * h * a0
    d = p1 - c0 - c1 - c2
    vv = h * v1 - c1 - 2 * c2
    aa = h * h * a1 - 2 * c2
    c3 = 10*d - 4*vv + 0.5*aa
    c4 = -15*d + 7*vv - aa
    c5 = 6*d - 3*vv + 0.5*aa
    us = np.arange(sub, dtype=np.float32) / sub
    out = np.empty((states.shape[0], (states.shape[1]-1)*sub + 1, 6), np.float32)
    for q, u in enumerate(us):
        pos = c0 + c1*u + c2*u**2 + c3*u**3 + c4*u**4 + c5*u**5
        vel = (c1 + 2*c2*u + 3*c3*u**2 + 4*c4*u**3 + 5*c5*u**4) / h
        acc = (2*c2 + 6*c3*u + 12*c4*u**2 + 20*c5*u**3) / (h*h)
        out[:, q:-1:sub, 0:2] = pos
        out[:, q:-1:sub, 2:4] = vel
        out[:, q:-1:sub, 4:6] = acc
    out[:, -1, :] = states[:, -1, :]
    return out


def cp_lower(n: int, total: int, beta: float) -> float:
    return 0.0 if n <= 0 else float(beta_dist.ppf(beta, n, total-n+1))


def nominal_candidates(t: np.ndarray, state: np.ndarray, targets: dict, dense_step: float) -> list[tuple]:
    nominal = hermite_dense(state[None].astype(np.float32), sub=round(0.1/dense_step))[0]
    sub = round(0.1/dense_step)
    result = []
    for kind in ("S", "P"):
        p = PARAMS[kind]
        prep_nodes = int(round(p["prep"] / 0.1))
        for end in range(prep_nodes, len(t)):
            lo, hi = (end-prep_nodes)*sub, end*sub+1
            win = nominal[lo:hi]
            speed = np.linalg.norm(win[:, 2:4], axis=1)
            accel = np.linalg.norm(win[:, 4:6], axis=1)
            if speed.max() > p["vmax"] or accel.max() > p["amax"]:
                continue
            for target, (tx, ty) in targets[kind].items():
                dist = np.hypot(win[:, 0]-tx, win[:, 1]-ty)
                if dist.min() >= p["dmin"] and dist.max() <= p["dmax"]:
                    result.append((kind, target, tx, ty, end-prep_nodes, end))
    return result


def audit_candidates(raw: list[tuple], t: np.ndarray, dense: np.ndarray, beta: float,
                     reliability: float, dense_step: float) -> tuple[list[Candidate], pd.DataFrame]:
    sub = round(0.1/dense_step)
    rows, accepted = [], []
    for item in raw:
        kind, target, tx, ty, start, end = item
        p = PARAMS[kind]
        win = dense[:, start*sub:end*sub+1, :]
        dist = np.hypot(win[:, :, 0]-tx, win[:, :, 1]-ty)
        speed = np.linalg.norm(win[:, :, 2:4], axis=2)
        accel = np.linalg.norm(win[:, :, 4:6], axis=2)
        valid = ((dist >= p["dmin"]) & (dist <= p["dmax"]) &
                 (speed <= p["vmax"]) & (accel <= p["amax"])).all(axis=1)
        n_ok = int(valid.sum()); lower = cp_lower(n_ok, len(dense), beta)
        margins = np.minimum.reduce([
            ((dist-p["dmin"])/(p["dmax"]-p["dmin"])).min(axis=1),
            ((p["dmax"]-dist)/(p["dmax"]-p["dmin"])).min(axis=1),
            ((p["vmax"]-speed)/p["vmax"]).min(axis=1),
            ((p["amax"]-accel)/p["amax"]).min(axis=1),
        ])
        q05 = float(np.quantile(margins, 0.05))
        ok = lower >= reliability
        rows.append({"任务类型": "射击" if kind=="S" else "拍照", "目标编号": target,
                     "开始准备时刻/秒": t[start], "任务执行时刻/秒": t[end],
                     "场景通过数": n_ok, "经验通过率": n_ok/len(dense),
                     "单侧置信下限": lower, "稳健安全裕度": q05, "是否进入冲突图": ok})
        if ok:
            angle = None
            if kind == "P":
                pos = dense[:, end*sub, 0:2]
                angle = np.arctan2(ty-pos[:, 1], tx-pos[:, 0]).astype(np.float32)
            accepted.append(Candidate(len(accepted), kind, target, tx, ty, start, end,
                                      float(t[start]), float(t[end]), n_ok, n_ok/len(dense),
                                      lower, q05, angle))
    return accepted, pd.DataFrame(rows)


def stratified_cap(cands: list[Candidate], cap: int) -> list[Candidate]:
    """保留端点、局部裕度峰和时间分层代表点；只在同一目标内部压缩。"""
    out: list[Candidate] = []
    groups: dict[tuple[str,str], list[Candidate]] = {}
    for c in cands: groups.setdefault((c.kind, c.target), []).append(c)
    for group in groups.values():
        group.sort(key=lambda z: z.end_idx)
        if len(group) <= cap:
            out.extend(group); continue
        mandatory = {0, len(group)-1}
        mandatory.update(i for i in range(1, len(group)-1)
                         if group[i].margin_q05 >= group[i-1].margin_q05 and group[i].margin_q05 >= group[i+1].margin_q05)
        chosen = sorted(mandatory)
        if len(chosen) < cap:
            remaining = [i for i in np.linspace(0, len(group)-1, cap, dtype=int) if i not in mandatory]
            chosen.extend(remaining[:cap-len(chosen)])
        if len(chosen) > cap:
            chosen = sorted(chosen, key=lambda i: group[i].margin_q05, reverse=True)[:cap]
        out.extend(group[i] for i in sorted(set(chosen)))
    out.sort(key=lambda z: (z.end_idx, z.kind, z.target))
    for i, c in enumerate(out): c.idx = i
    return out


def time_cliques(cands: Sequence[Candidate]) -> list[list[int]]:
    events: dict[int, list[tuple[int,int]]] = {}
    for c in cands:
        events.setdefault(c.start_idx, []).append((1,c.idx))
        events.setdefault(c.end_idx, []).append((-1,c.idx))
    active: set[int] = set(); cliques: list[list[int]] = []
    for k in sorted(events):
        # 半开区间：先移除结束任务，再加入开始任务。
        for flag, i in events[k]:
            if flag < 0: active.discard(i)
        for flag, i in events[k]:
            if flag > 0: active.add(i)
        if len(active) > 1:
            cur = sorted(active)
            if not cliques or cur != cliques[-1]: cliques.append(cur)
    maximal = [c for i,c in enumerate(cliques) if not any(set(c) < set(d) for j,d in enumerate(cliques) if i != j)]
    return maximal


def angle_edges(cands: Sequence[Candidate], total: int, beta: float, threshold: float) -> tuple[list[tuple[int,int,float]], pd.DataFrame]:
    edges, rows = [], []
    groups: dict[str,list[Candidate]] = {}
    for c in cands:
        if c.kind == "P": groups.setdefault(c.target, []).append(c)
    for target, group in groups.items():
        for a in range(len(group)):
            for b in range(a+1, len(group)):
                x, y = group[a], group[b]
                diff = np.abs(np.arctan2(np.sin(x.angles-y.angles), np.cos(x.angles-y.angles)))
                n_ok = int((diff >= np.pi/3).sum())
                lower = cp_lower(n_ok, total, beta)
                conflict = lower < threshold
                rows.append({"目标编号": target, "候选任务一": x.idx, "候选任务二": y.idx,
                             "角度达标场景数": n_ok, "角度可靠性下限": lower, "是否冲突": conflict})
                if conflict: edges.append((x.idx, y.idx, lower))
    return edges, pd.DataFrame(rows)


class Planner:
    def __init__(self, cands: list[Candidate], cliques: list[list[int]], angle: list[tuple[int,int,float]],
                 targets: dict, time_limit: float, gap: float):
        self.cands, self.cliques, self.angle = cands, cliques, angle
        self.target_keys = [(k,t) for k in ("S","P") for t in targets[k]]
        self.nx, self.ny = len(cands), len(self.target_keys)
        self.n = self.nx + self.ny + 1; self.cmax = self.n-1
        self.time_limit, self.gap = time_limit, gap
        self.rows: list[tuple[list[int],list[float],float,float]] = []
        self._base_rows()

    def _base_rows(self):
        by = {(k,t):[] for k,t in self.target_keys}
        for c in self.cands: by[(c.kind,c.target)].append(c.idx)
        for yoff, key in enumerate(self.target_keys):
            y = self.nx+yoff; ids=by[key]; upper=PARAMS[key[0]]["upper"]
            self.rows.append((ids+[y], [-1.0]*len(ids)+[1.0], -np.inf, 0.0))
            self.rows.append((ids+[y], [1.0]*len(ids)+[-float(upper)], -np.inf, 0.0))
        for clique in self.cliques:
            self.rows.append((clique, [1.0]*len(clique), -np.inf, 1.0))
        for i,j,_ in self.angle:
            self.rows.append(([i,j],[1.0,1.0],-np.inf,1.0))
        for c in self.cands:
            self.rows.append(([c.idx,self.cmax],[c.end_s,-1.0],-np.inf,0.0))

    def solve(self, objective: np.ndarray, extra=()) -> object:
        rows = self.rows + list(extra)
        rr=[]; cc=[]; vv=[]; lb=[]; ub=[]
        for r,(ids,vals,lo,hi) in enumerate(rows):
            rr.extend([r]*len(ids)); cc.extend(ids); vv.extend(vals); lb.append(lo); ub.append(hi)
        A=sparse.coo_matrix((vv,(rr,cc)),shape=(len(rows),self.n)).tocsc()
        low=np.zeros(self.n); high=np.ones(self.n); high[self.cmax]=max(c.end_s for c in self.cands)+1
        integ=np.ones(self.n); integ[self.cmax]=0
        return milp(objective, integrality=integ, bounds=Bounds(low,high),
                    constraints=LinearConstraint(A,np.array(lb),np.array(ub)),
                    options={"time_limit":self.time_limit,"mip_rel_gap":self.gap,"presolve":True})

    def count_row(self, kind: str) -> tuple[list[int],list[float]]:
        ids=[c.idx for c in self.cands if c.kind==kind]
        return ids,[1.0]*len(ids)


def pareto_and_plan(planner: Planner) -> tuple[pd.DataFrame,list[Candidate],dict]:
    sids,_=planner.count_row("S"); pids,_=planner.count_row("P")
    obj=np.zeros(planner.n); obj[sids]=-1
    rmax=planner.solve(obj)
    if not rmax.success: raise RuntimeError(f"MILP无法获得射击上界: {rmax.message}")
    max_s=int(round(rmax.x[sids].sum()))
    fronts=[]; solutions={}
    for ns in range(max_s+1):
        ex=[(sids,[1.0]*len(sids),float(ns),float(ns))]
        obj=np.zeros(planner.n); obj[pids]=-1
        res=planner.solve(obj,ex)
        if res.success:
            npv=int(round(res.x[pids].sum()))
            fronts.append((ns,npv,getattr(res,"mip_gap",np.nan)))
            solutions[(ns,npv)]=res
    # 移除被支配点。
    nondom=[z for z in fronts if not any((a>=z[0] and b>=z[1] and (a>z[0] or b>z[1])) for a,b,_ in fronts)]
    nsvals=np.array([z[0] for z in nondom],float); npvals=np.array([z[1] for z in nondom],float)
    ds=(nsvals.max()-nsvals)/(np.ptp(nsvals)+1e-12)
    dp=(npvals.max()-npvals)/(np.ptp(npvals)+1e-12)
    dist=np.hypot(ds,dp); pick=int(np.argmin(dist)); ns,npv,_=nondom[pick]
    ex=[(sids,[1.0]*len(sids),ns,ns),(pids,[1.0]*len(pids),npv,npv)]
    # 平局破除1：覆盖目标数。
    obj=np.zeros(planner.n); obj[planner.nx:planner.nx+planner.ny]=-1
    r1=planner.solve(obj,ex); coverage=int(round(r1.x[planner.nx:planner.nx+planner.ny].sum()))
    yids=list(range(planner.nx,planner.nx+planner.ny)); ex.append((yids,[1.0]*len(yids),coverage,coverage))
    # 平局破除2：安全裕度。
    obj=np.zeros(planner.n); obj[:planner.nx]=[-c.margin_q05 for c in planner.cands]
    r2=planner.solve(obj,ex); qsum=float(sum(c.margin_q05*r2.x[c.idx] for c in planner.cands))
    ex.append((list(range(planner.nx)),[c.margin_q05 for c in planner.cands],qsum-1e-7,np.inf))
    # 平局破除3：最早完工。
    obj=np.zeros(planner.n); obj[planner.cmax]=1
    rf=planner.solve(obj,ex)
    selected=[c for c in planner.cands if rf.x[c.idx]>.5]
    front=pd.DataFrame({"射击任务数":nsvals.astype(int),"期望命中目标数":0.85*nsvals,
                        "拍照任务数":npvals.astype(int),"归一化理想点距离":dist,
                        "是否膝点":[i==pick for i in range(len(nondom))]})
    meta={"射击任务数":ns,"期望命中目标数":0.85*ns,"拍照任务数":npv,
          "覆盖目标数":coverage,"总稳健安全裕度":qsum,"最晚完成时刻/秒":float(rf.x[planner.cmax]),
          "求解状态":rf.message,"MIP间隙":float(getattr(rf,"mip_gap",np.nan))}
    return front,selected,meta


def lexicographic_selected(planner: Planner) -> list[Candidate]:
    """用于消融实验的射击优先、拍照次优分阶段词典序解。"""
    sids,_=planner.count_row("S"); pids,_=planner.count_row("P")
    obj=np.zeros(planner.n); obj[sids]=-1
    r1=planner.solve(obj)
    if not r1.success: return []
    ns=int(round(r1.x[sids].sum()))
    ex=[(sids,[1.0]*len(sids),ns,ns)]
    obj=np.zeros(planner.n); obj[pids]=-1
    r2=planner.solve(obj,ex)
    return [c for c in planner.cands if r2.success and r2.x[c.idx]>.5]


def greedy_selected(cands: Sequence[Candidate], angle: Sequence[tuple[int,int,float]]) -> list[Candidate]:
    forbidden={tuple(sorted((i,j))) for i,j,_ in angle}; chosen=[]; counts={}
    for c in sorted(cands,key=lambda z:(-z.margin_q05,z.end_s,z.kind,z.target)):
        key=(c.kind,c.target)
        if counts.get(key,0)>=PARAMS[c.kind]["upper"]: continue
        if any(not (c.end_s<=d.start_s or d.end_s<=c.start_s) for d in chosen): continue
        if any(tuple(sorted((c.idx,d.idx))) in forbidden for d in chosen): continue
        chosen.append(c); counts[key]=counts.get(key,0)+1
    return chosen


def ablation_table(cands: list[Candidate], cliques: list[list[int]], angle: list[tuple[int,int,float]],
                   angle_df: pd.DataFrame, targets: dict, full: Sequence[Candidate],
                   time_limit: float, gap: float) -> pd.DataFrame:
    rows=[]
    methods: list[tuple[str,list[Candidate]]]=[("逐时刻贪心",greedy_selected(cands,angle))]
    det=Planner(cands,cliques,[],targets,time_limit,gap)
    methods.append(("忽略不确定性的确定性MILP",lexicographic_selected(det)))
    gaussian_edges=[]
    if not angle_df.empty:
        for row in angle_df.itertuples(index=False):
            n=int(row.角度达标场景数); total=max(c.successes for c in cands)
            ph=n/total; lower=max(0.0,ph-1.645*math.sqrt(max(ph*(1-ph)/total,0.0)))
            if lower<.95: gaussian_edges.append((int(row.候选任务一),int(row.候选任务二),lower))
    gauss=Planner(cands,cliques,gaussian_edges,targets,time_limit,gap)
    methods.append(("一阶高斯机会约束MILP",lexicographic_selected(gauss)))
    methods.append(("Bootstrap联合可靠性MILP",list(full)))
    for name,sel in methods:
        rows.append({"方法":name,"射击任务数":sum(c.kind=="S" for c in sel),
                     "期望命中目标数":.85*sum(c.kind=="S" for c in sel),
                     "拍照任务数":sum(c.kind=="P" for c in sel),
                     "覆盖复合目标数":len({(c.kind,c.target) for c in sel}),
                     "最小单任务可靠性下限":min((c.cp_lower for c in sel),default=1.0),
                     "总稳健安全裕度":sum(c.margin_q05 for c in sel),
                     "最晚完成时刻/秒":max((c.end_s for c in sel),default=np.nan)})
    return pd.DataFrame(rows)


def validate_plan(selected: Sequence[Candidate], angle_edges_set: set[tuple[int,int]], targets: dict) -> pd.DataFrame:
    checks=[]
    overlap=0
    for i,a in enumerate(selected):
        for b in selected[i+1:]:
            overlap += int(not (a.end_s<=b.start_s or b.end_s<=a.start_s))
    checks.append(("资源占用时间不冲突",overlap==0,overlap))
    aconf=sum(1 for i,a in enumerate(selected) for b in selected[i+1:] if tuple(sorted((a.idx,b.idx))) in angle_edges_set)
    checks.append(("稳健角度冲突约束",aconf==0,aconf))
    for kind in ("S","P"):
        upper=PARAMS[kind]["upper"]
        bad=0
        for target in targets[kind]: bad+=int(sum(c.kind==kind and c.target==target for c in selected)>upper)
        checks.append((f"{'射击' if kind=='S' else '拍照'}目标执行上限",bad==0,bad))
    low=min((c.cp_lower for c in selected),default=1.0)
    checks.append(("单任务可靠性下限",low>=.95,low))
    return pd.DataFrame(checks,columns=["约束检查项","是否通过","检查值"])


def replay_plan(
    selected: Sequence[Candidate],
    dense_states: np.ndarray,
    *,
    dense_step: float,
    beta: float,
) -> dict[str, float | int]:
    """在一组完全独立的全状态场景上回放既定计划，不重新筛选或优化。"""
    total = len(dense_states)
    if total == 0:
        return {"场景数": 0, "联合通过数": 0, "经验联合通过率": float("nan"), "联合可靠性单侧下限": float("nan")}
    sub = round(0.1 / dense_step)
    joint = np.ones(total, dtype=bool)
    for candidate in selected:
        limits = PARAMS[candidate.kind]
        window = dense_states[:, candidate.start_idx * sub:candidate.end_idx * sub + 1]
        distance = np.hypot(window[:, :, 0] - candidate.target_x, window[:, :, 1] - candidate.target_y)
        speed = np.linalg.norm(window[:, :, 2:4], axis=2)
        acceleration = np.linalg.norm(window[:, :, 4:6], axis=2)
        joint &= (
            (distance >= limits["dmin"])
            & (distance <= limits["dmax"])
            & (speed <= limits["vmax"])
            & (acceleration <= limits["amax"])
        ).all(axis=1)
    photo_groups: dict[str, list[Candidate]] = {}
    for candidate in selected:
        if candidate.kind == "P":
            photo_groups.setdefault(candidate.target, []).append(candidate)
    for group in photo_groups.values():
        for left_index, left in enumerate(group):
            left_position = dense_states[:, left.end_idx * sub, 0:2]
            left_angle = np.arctan2(left.target_y - left_position[:, 1], left.target_x - left_position[:, 0])
            for right in group[left_index + 1:]:
                right_position = dense_states[:, right.end_idx * sub, 0:2]
                right_angle = np.arctan2(right.target_y - right_position[:, 1], right.target_x - right_position[:, 0])
                angle_difference = np.abs(
                    np.arctan2(np.sin(left_angle - right_angle), np.cos(left_angle - right_angle))
                )
                joint &= angle_difference >= np.pi / 3
    passed = int(joint.sum())
    return {
        "场景数": total,
        "联合通过数": passed,
        "经验联合通过率": passed / total,
        "联合可靠性单侧下限": cp_lower(passed, total, beta),
    }


def plan_frame(selected: Sequence[Candidate]) -> pd.DataFrame:
    rows=[]
    for seq,c in enumerate(sorted(selected,key=lambda z:(z.start_s,z.end_s)),1):
        rows.append({"序号":seq,"复合目标编号":f"{c.kind}-{c.target}","目标编号":c.target,
                     "任务":"模拟射击" if c.kind=="S" else "拍照扫描",
                     "开始准备时刻/秒":c.start_s,"任务执行时刻/秒":c.end_s,
                     "可靠性单侧下限":c.cp_lower,"稳健安全裕度":c.margin_q05})
    return pd.DataFrame(rows)


def save_figures(figdir: Path, t: np.ndarray, state: np.ndarray, targets: dict,
                 selected: Sequence[Candidate], front: pd.DataFrame, audit: pd.DataFrame,
                 ablation: pd.DataFrame):
    figdir.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.sans-serif":[chinese_font()],"axes.unicode_minus":False,"pdf.fonttype":42})
    fig,ax=plt.subplots(figsize=(8.2,6.2))
    ax.plot(state[:,0],state[:,1],color="#555",lw=1,label="10 Hz融合轨迹")
    for kind,color,marker in (("S","#d62728","x"),("P","#1f77b4","o")):
        xy=np.array(list(targets[kind].values())); ax.scatter(xy[:,0],xy[:,1],c=color,marker=marker,s=30,label="射击目标" if kind=="S" else "拍照目标")
    for c in selected:
        ax.scatter(state[c.end_idx,0],state[c.end_idx,1],s=55,facecolors="none",edgecolors="#2ca02c")
    ax.set_xlabel("横坐标/米"); ax.set_ylabel("纵坐标/米"); ax.legend(frameon=False); ax.grid(alpha=.2); ax.set_aspect("equal",adjustable="box")
    fig.tight_layout(); fig.savefig(figdir/"问题四_轨迹与任务计划.pdf"); plt.close(fig)

    fig,ax=plt.subplots(figsize=(6.8,4.8)); ax.plot(front["期望命中目标数"],front["拍照任务数"],"o-",color="#1f77b4")
    knee=front[front["是否膝点"]]; ax.scatter(knee["期望命中目标数"],knee["拍照任务数"],s=90,c="#d62728",label="推荐膝点")
    ax.set_xlabel("期望命中目标数"); ax.set_ylabel("拍照任务数"); ax.grid(alpha=.25); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(figdir/"问题四_Pareto前沿.pdf"); plt.close(fig)

    pf=plan_frame(selected)
    fig,ax=plt.subplots(figsize=(9, max(3.5,len(pf)*.22)))
    for y,row in pf.iterrows():
        ax.barh(y,row["任务执行时刻/秒"]-row["开始准备时刻/秒"],left=row["开始准备时刻/秒"],height=.65,color="#d62728" if row["任务"]=="模拟射击" else "#1f77b4")
    ax.set_yticks(range(len(pf)),pf["复合目标编号"]); ax.invert_yaxis(); ax.set_xlabel("时间/秒"); ax.set_ylabel("计划任务")
    fig.tight_layout(); fig.savefig(figdir/"问题四_推荐任务甘特图.pdf"); plt.close(fig)

    fig,ax=plt.subplots(figsize=(7,4.6)); good=audit[audit["是否进入冲突图"]]
    ax.scatter(good["单侧置信下限"],good["稳健安全裕度"],s=9,alpha=.45)
    ax.axvline(.95,color="#d62728",ls="--"); ax.axhline(0,color="#555",ls=":")
    ax.set_xlabel("Clopper–Pearson可靠性单侧下限"); ax.set_ylabel("稳健安全裕度"); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(figdir/"问题四_可靠性与安全裕度.pdf"); plt.close(fig)

    fig,ax=plt.subplots(figsize=(8.2,4.8)); x=np.arange(len(ablation)); width=.35
    ax.bar(x-width/2,ablation["期望命中目标数"],width,label="期望命中目标数")
    ax.bar(x+width/2,ablation["拍照任务数"],width,label="拍照任务数")
    ax.set_xticks(x,["贪心","确定性MILP","高斯机会约束","Bootstrap鲁棒MILP"])
    ax.set_ylabel("任务收益"); ax.legend(frameon=False); ax.grid(axis="y",alpha=.2)
    fig.tight_layout(); fig.savefig(figdir/"问题四_消融对照.pdf"); plt.close(fig)


def main() -> int:
    a=cli(); a.output_dir.mkdir(parents=True,exist_ok=True); a.figures_dir.mkdir(parents=True,exist_ok=True)
    log=setup_logging(a.output_dir)
    if a.bootstrap_samples < 59: raise ValueError("bootstrap-samples必须不小于59")
    if not math.isclose(a.dense_step,0.02,abs_tol=1e-12): log.warning("当前实现要求0.02秒密化，已按参数运行")
    targets=load_targets(a.source_dir); t,state,all_scenarios,oob_scenarios=load_problem3(a.problem3_dir)
    if a.bootstrap_samples > len(all_scenarios):
        raise ValueError(f"问题四要求{a.bootstrap_samples}个场景，但问题三仅保存{len(all_scenarios)}个")
    if a.oob_samples > len(oob_scenarios):
        raise ValueError(f"问题四要求{a.oob_samples}个袋外场景，但问题三仅保存{len(oob_scenarios)}个")
    log.info(
        "读取目标：射击%d个，拍照%d个；轨迹%d点；问题三主场景%d个、独立袋外场景%d个",
        len(targets['S']), len(targets['P']), len(t), len(all_scenarios), len(oob_scenarios),
    )
    raw=nominal_candidates(t,state,targets,a.dense_step); log.info("名义物理预筛候选：%d",len(raw))
    scenarios=all_scenarios[:a.bootstrap_samples]
    dense=hermite_dense(scenarios,sub=round(.1/a.dense_step))
    accepted,audit=audit_candidates(raw,t,dense,a.beta,a.reliability,a.dense_step)
    audit.to_csv(a.output_dir/"候选任务可靠性审计.csv",index=False,encoding="utf-8-sig")
    log.info("CP可靠性筛选后候选：%d",len(accepted))
    cands=stratified_cap(accepted,a.max_candidates_per_target)
    log.info("分层候选压缩后：%d",len(cands))
    cliques=time_cliques(cands); angle,angle_df=angle_edges(cands,len(dense),a.beta,a.reliability)
    angle_df.to_csv(a.output_dir/"拍照角度可靠性审计.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame({"最大团编号":range(1,len(cliques)+1),"候选任务编号集合":[json.dumps(x,ensure_ascii=False) for x in cliques],"团规模":[len(x) for x in cliques]}).to_csv(a.output_dir/"时间冲突最大团.csv",index=False,encoding="utf-8-sig")
    log.info("时间最大团%d个，稳健角度冲突边%d条",len(cliques),len(angle))
    if not cands: raise RuntimeError("可靠性筛选后没有候选任务，请检查问题三协方差或阈值")
    planner=Planner(cands,cliques,angle,targets,a.solver_time_limit,a.mip_gap)
    front,selected,meta=pareto_and_plan(planner)
    front.to_csv(a.output_dir/"Pareto前沿.csv",index=False,encoding="utf-8-sig")
    pf=plan_frame(selected); pf.to_csv(a.output_dir/"推荐任务计划.csv",index=False,encoding="utf-8-sig"); pf.to_excel(a.output_dir/"推荐任务计划.xlsx",index=False)
    checks=validate_plan(selected,{tuple(sorted((i,j))) for i,j,_ in angle},targets)
    checks.to_csv(a.output_dir/"约束核验.csv",index=False,encoding="utf-8-sig")
    ablation=ablation_table(cands,cliques,angle,angle_df,targets,selected,a.solver_time_limit,a.mip_gap)
    ablation.to_csv(a.output_dir/"四级消融对照.csv",index=False,encoding="utf-8-sig")
    # 场景数敏感性：对已推荐任务用前缀场景重新计算联合通过率与CP下限。
    sens=[]
    for rr in (200,500,1000):
        if rr>len(all_scenarios): continue
        dense_rr = dense[:rr] if rr <= len(dense) else hermite_dense(
            all_scenarios[:rr], sub=round(.1/a.dense_step)
        )
        vals=[]
        for c in selected:
            p=PARAMS[c.kind]; sub=round(.1/a.dense_step); win=dense_rr[:,c.start_idx*sub:c.end_idx*sub+1]
            d=np.hypot(win[:,:,0]-c.target_x,win[:,:,1]-c.target_y); v=np.linalg.norm(win[:,:,2:4],axis=2); ac=np.linalg.norm(win[:,:,4:6],axis=2)
            vals.append(((d>=p['dmin'])&(d<=p['dmax'])&(v<=p['vmax'])&(ac<=p['amax'])).all(axis=1))
        joint=np.logical_and.reduce(vals) if vals else np.ones(rr,bool); n=int(joint.sum())
        sens.append({"Bootstrap场景数":rr,"推荐计划联合通过数":n,"经验联合通过率":n/rr,"联合可靠性单侧下限":cp_lower(n,rr,a.beta)})
        if dense_rr is not dense:
            del dense_rr
    pd.DataFrame(sens).to_csv(a.output_dir/"场景数敏感性.csv",index=False,encoding="utf-8-sig")
    oob_dense=hermite_dense(oob_scenarios[:a.oob_samples],sub=round(.1/a.dense_step))
    oob_result=replay_plan(selected,oob_dense,dense_step=a.dense_step,beta=a.beta)
    pd.DataFrame([oob_result]).to_csv(a.output_dir/"独立袋外计划回放.csv",index=False,encoding="utf-8-sig")
    save_figures(a.figures_dir,t,state,targets,selected,front,audit,ablation)
    summary={**meta,"名义候选数":len(raw),"可靠候选数":len(accepted),"压缩后候选数":len(cands),
             "时间最大团数":len(cliques),"稳健角度冲突边数":len(angle),"约束全部通过":bool(checks['是否通过'].all()),
             "Bootstrap场景数":a.bootstrap_samples,"问题三可用主场景数":len(all_scenarios),
             "独立袋外场景数":a.oob_samples,"独立袋外回放":oob_result,"随机种子":a.seed,
             "场景接口":"直接读取问题三逐次伪观测重估生成的六维完整KF-RTS状态场景；未由总协方差二次高斯重建。"}
    (a.output_dir/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    log.info("推荐计划：射击%d，拍照%d，覆盖%d，全部约束通过=%s",meta['射击任务数'],meta['拍照任务数'],meta['覆盖目标数'],summary['约束全部通过'])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
