#!/usr/bin/env python
"""
hypoDD 残差 Bootstrap 误差估计 —— 严格按 Waldhauser & Schaff (2008) 的表述实现

论文依据
--------
Waldhauser, F., & Schaff, D. P. (2008). Large-scale relocation of two decades
of Northern California seismicity using cross-correlation and double-difference
methods. Journal of Geophysical Research: Solid Earth, 113, B08311.
doi:10.1029/2007JB005479

第 3 节 [19] 段原文:
    "Relative location errors are estimated for each event by bootstrapping,
     with replacement, the final unweighted double-difference residual vector
     [Waldhauser and Ellsworth, 2000]. Error ellipsoids are obtained at the
     95% confidence level for 200 bootstrap samples."

算法（本脚本）
--------------
  1. 对原始数据运行一次 hypoDD，得到参考解，读取最终未加权双差残差向量
     r_obs（hypoDD.res 的 RES 列，单位秒）。
  2. 每次 Bootstrap 对残差向量整体做有放回抽样：
         r* = r_obs[random indices with replacement]
     **不做** 按震相/震中距分层，**不做** 层内去均值 —— 与论文表述一致。
  3. 构造新的双差观测数据：
         d* = d_obs - r_obs + r* = d_calc + r*
     即保持事件对、台站、震相等观测结构不变，只把残差替换为 r*。
  4. 用同一 hypoDD 设置重新反演，重复 200 次。
  5. 对每个事件，用 200 个 Bootstrap 位置估计 3×3 协方差矩阵 C，
     构造 95% 置信椭球。椭球半轴为 sqrt(lambda_i * chi2_{3,0.95})。
     按论文 Table 1 的 x/z 定义报告:
        x: 95% 置信椭球水平投影（x-y 平面）的主轴长度
        z: 95% 置信椭球垂直方向（z 轴）的半轴长度
  6. 同时保留各分量 Bootstrap 标准差，便于与旧脚本对比。

文件格式约定（与 hypoDD 一致）
------------------------------
  dt.ct 行:   STA  T1  T2  WT  PH
  hypoDD.res: STA  DT  C1  C2  IDX  QUAL  RES[ms]  WT  OFFS
              C1/C2 为事件 ID，IDX 1/2 = P/S (CC)，3/4 = P/S (catalog)
              RES = 观测 - 计算 (ms)
  hypoDD.reloc: ID LAT LON DEP X Y Z EX EY EZ ...
"""
import os
import math
import pickle
import shutil
import threading
import subprocess
from pathlib import Path
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd

# ─────────────────────────────────────────────
# 配置区（根据实际情况修改）
# ─────────────────────────────────────────────
CONFIG = {
    "n_bootstrap"    : 200,          # 论文使用 200 次 bootstrap 样本
    "n_workers"      : 20,           # 并行进程数
    "hypodd_bin"     : "/home/wcz/bootstrap/wupj/bin/hypoDD",
    "inp_template"   : "hypoDD.inp", # 模板 inp 文件
    "dt_ct_file"     : "dt_13-18.ct",
    "aux_files"      : ["station.dat", "event_13-18.dat", "event.sel",
                        "ak135.15.SKS", "layer-16.dat", "MOD"],
    "work_dir"       : "resid_bootstrap_paper_work",
    "output_file"    : "resid_bootstrap_paper_errors.csv",
    "confidence"     : 95,           # 置信水平 (%)
    "min_valid"      : 5,            # 事件有效 Bootstrap 样本数下限
    "seed"           : 42,
    "timeout_s"      : 6000,
    "reuse_reference": True,         # 复用已有 reference 目录的参考解
}

PHASE_IDX = {1: "P", 2: "S", 3: "P", 4: "S"}


# ─────────────────────────────────────────────
# 读取输入
# ─────────────────────────────────────────────
def read_dt_ct_flat(filepath):
    """读取 dt.ct（STA T1 T2 WT PHASE），按文件顺序返回观测元组列表:
    (evid1, evid2, sta, t1, t2, wt, phase, header)
    """
    observations = []
    evid1 = evid2 = header = None
    with open(filepath, "r") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            if line.lstrip().startswith("#"):
                parts = line.split()
                evid1, evid2, header = int(parts[1]), int(parts[2]), line
                continue
            parts = line.split()
            observations.append((
                evid1, evid2, parts[0],
                float(parts[1]), float(parts[2]),
                float(parts[3]), parts[4], header,
            ))
    return observations


def read_res(filepath):
    """读取 hypoDD.res，返回 {(evid1, evid2, sta, phase, round(dt,3)): deque(res_s)}。
    res 为 观测-计算 残差，单位秒。
    """
    res = defaultdict(deque)
    with open(filepath, "r") as f:
        for line in f:
            p = line.split()
            if len(p) < 9:
                continue
            try:
                idx = int(p[4])
            except ValueError:      # 表头行
                continue
            key = (int(p[2]), int(p[3]), p[0], PHASE_IDX[idx], round(float(p[1]), 3))
            res[key].append(float(p[6]) / 1000.0)
    return res


def read_reloc(filepath):
    """读取 hypoDD.reloc，返回 {evid: (lat, lon, dep)}"""
    results = {}
    if not os.path.exists(filepath):
        return results
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = line.split()
            if len(p) < 4:
                continue
            try:
                results[int(p[0])] = (float(p[1]), float(p[2]), float(p[3]))
            except ValueError:
                continue
    return results


# ─────────────────────────────────────────────
# 构建残差数据
# ─────────────────────────────────────────────
def prepare_dataset(observations, res_pool):
    """把每条 dt.ct 观测与参考解残差配对。

    这里只保留一条残差序列 res_obs；后续 Bootstrap 将从该序列整体
    有放回重抽样。返回 (data, stats)。
    """
    n_total = len(observations)
    headers, group_starts = [], []
    sta_list, phase_list = [], []
    t1_list, t2_list, wt_list, res_list = [], [], [], []
    n_unmatched = 0
    prev_header = None

    for evid1, evid2, sta, t1, t2, wt, phase, header in observations:
        key = (evid1, evid2, sta, phase, round(t1 - t2, 3))
        q = res_pool.get(key)
        if not q:
            n_unmatched += 1
            continue
        r_obs = q.popleft()

        if header != prev_header:
            headers.append(header)
            group_starts.append(len(sta_list))
            prev_header = header

        sta_list.append(sta)
        phase_list.append(phase)
        t1_list.append(t1)
        t2_list.append(t2)
        wt_list.append(wt)
        res_list.append(r_obs)

    n_kept = len(sta_list)
    data = {
        "headers"      : headers,
        "group_starts" : np.asarray(group_starts, dtype=np.int64),
        "sta"          : np.array(sta_list, dtype="U12"),
        "phase"        : np.array(phase_list, dtype="U2"),
        "t1"           : np.asarray(t1_list, dtype=np.float64),
        "t2"           : np.asarray(t2_list, dtype=np.float64),
        "wt"           : np.asarray(wt_list, dtype=np.float64),
        "res_obs"      : np.asarray(res_list, dtype=np.float64),
    }
    stats = {
        "n_total"     : n_total,
        "n_kept"      : n_kept,
        "n_unmatched" : n_unmatched,
    }
    return data, stats


# ─────────────────────────────────────────────
# 写出重采样后的 dt.ct
# ─────────────────────────────────────────────
def write_dt_ct(path, data, t1_new):
    headers = data["headers"]
    starts = data["group_starts"]
    sta, phase = data["sta"], data["phase"]
    t2, wt = data["t2"], data["wt"]
    n = len(t1_new)
    ng = len(headers)

    out = []
    with open(path, "w") as f:
        for gi in range(ng):
            s = int(starts[gi])
            e = int(starts[gi + 1]) if gi + 1 < ng else n
            if e <= s:
                continue
            out.append(headers[gi])
            for i in range(s, e):
                out.append(
                    f"{sta[i]:<8s}{t1_new[i]:10.4f}{t2[i]:10.4f} {wt[i]:.4f} {phase[i]}"
                )
            if len(out) >= 200000:
                f.write("\n".join(out))
                f.write("\n")
                out.clear()
        if out:
            f.write("\n".join(out))
            f.write("\n")


# ─────────────────────────────────────────────
# 运行 hypoDD
# ─────────────────────────────────────────────
def copy_aux_files(work_dir, config):
    for fname in config["aux_files"]:
        src = Path(fname)
        if src.exists():
            shutil.copy(src, work_dir / fname)


def _run_hypodd(work_dir, iteration, config):
    try:
        result = subprocess.run(
            [config["hypodd_bin"], "hypoDD.inp"],
            cwd=str(work_dir), capture_output=True, text=True,
            timeout=config.get("timeout_s", 6000),
        )
    except subprocess.TimeoutExpired:
        print(f"\n  [iter {iteration}] 超时，跳过")
        return {}
    except FileNotFoundError:
        raise RuntimeError(f"找不到 hypoDD 可执行文件: {config['hypodd_bin']}")
    if result.returncode != 0:
        print(f"\n  [iter {iteration}] hypoDD 返回非零退出码: {result.returncode}")
        print(f"  [iter {iteration}] stderr: {result.stderr.strip()}")
        return {}
    reloc_file = Path(work_dir) / "hypoDD.reloc"
    if not reloc_file.exists():
        print(f"\n  [iter {iteration}] 警告：未找到输出文件 {reloc_file}")
        return {}
    return read_reloc(str(reloc_file))


def ensure_reference(config):
    """在 work_dir/reference 下对原始数据运行一次 hypoDD，取得残差与参考定位。"""
    ref_dir = Path(config["work_dir"]) / "reference"
    reloc_file = ref_dir / "hypoDD.reloc"
    res_file = ref_dir / "hypoDD.res"

    if config.get("reuse_reference", True) and reloc_file.exists() and res_file.exists():
        print(f"复用已有参考解: {ref_dir}")
    else:
        ref_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(config["inp_template"], ref_dir / "hypoDD.inp")
        shutil.copy(config["dt_ct_file"], ref_dir / "dt.ct")
        copy_aux_files(ref_dir, config)
        print("运行参考解（原始数据）...")
        _run_hypodd(ref_dir, "ref", config)
        if not (reloc_file.exists() and res_file.exists()):
            raise RuntimeError("参考解运行失败，未生成 hypoDD.reloc / hypoDD.res")

    return read_reloc(str(reloc_file)), read_res(str(res_file))


# ─────────────────────────────────────────────
# 单次残差 Bootstrap
# ─────────────────────────────────────────────
_WORKER = {}


def _init_worker(prepared_file, config):
    with open(prepared_file, "rb") as f:
        _WORKER["data"] = pickle.load(f)
    _WORKER["config"] = config


def run_single_bootstrap(iteration, seed):
    config = _WORKER["config"]
    data = _WORKER["data"]

    rng = np.random.RandomState(seed)
    res_obs = data["res_obs"]

    # 论文做法：对最终未加权残差向量整体做有放回重抽样
    r_new = rng.choice(res_obs, size=res_obs.size, replace=True)

    # d* = d_obs - r_obs + r*  =>  t1_new = t1 + (r* - r_obs)
    t1_new = data["t1"] + (r_new - res_obs)

    work_dir = Path(config["work_dir"]) / f"iter_{iteration:04d}"
    work_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(config["inp_template"], work_dir / "hypoDD.inp")
    write_dt_ct(str(work_dir / "dt.ct"), data, t1_new)
    copy_aux_files(work_dir, config)

    return _run_hypodd(work_dir, iteration, config)


# ─────────────────────────────────────────────
# 卡方分位数（无需 scipy）
# ─────────────────────────────────────────────
def _gammainc_q(a, x):
    """正则化上不完全 Gamma 函数 Q(a, x) = Gamma(a, x) / Gamma(a)。"""
    if x <= 0.0:
        return 1.0
    if x < a + 1.0:
        # 级数法计算 P(a, x)，再取 1 - P
        ap = a
        summ = 1.0 / a
        delta = summ
        for _ in range(10000):
            ap += 1.0
            delta *= x / ap
            summ += delta
            if abs(delta) < abs(summ) * 1e-14:
                break
        p = summ * math.exp(-x + a * math.log(x) - math.lgamma(a))
        return 1.0 - p
    else:
        # 连分式法直接计算 Q(a, x)
        tiny = 1e-300
        b = x + 1.0 - a
        c = 1.0 / tiny
        d = 1.0 / b
        h = d
        for i in range(1, 10000):
            an = -i * (i - a)
            b += 2.0
            d = an * d + b
            if abs(d) < tiny:
                d = tiny
            c = b + an / c
            if abs(c) < tiny:
                c = tiny
            d = 1.0 / d
            delta = d * c
            h *= delta
            if abs(delta - 1.0) < 1e-14:
                break
        return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def chi2_ppf(p, df):
    """卡方分布分位数（二分法 + 不完全 Gamma 函数）。"""
    if not 0.0 < p < 1.0:
        raise ValueError("p 必须在 (0, 1) 内")
    target = 1.0 - p
    lo, hi = 0.0, 1.0
    while _gammainc_q(df / 2.0, hi / 2.0) > target:
        hi *= 2.0
        if hi > 1e12:
            break
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _gammainc_q(df / 2.0, mid / 2.0) > target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-11 * (1.0 + hi):
            break
    return 0.5 * (lo + hi)


# ─────────────────────────────────────────────
# 统计误差：95% 置信椭球
# ─────────────────────────────────────────────
def compute_errors(all_results, confidence=95, min_valid=5):
    """对每个事件，用 Bootstrap 位置估计协方差并构造 95% 置信椭球。

    返回的主要论文指标:
      err_horiz_major_95_km: 95% 置信椭球水平投影（x-y 平面）的主轴长度
      err_vert_95_km       : 95% 置信椭球垂直方向（z 轴）的半轴长度
      err_3d_major_95_km   : 95% 置信椭球本身的最大半轴长度
    另保留分量标准差（err_*_std_km），便于与旧版结果对照。
    """
    evid_locs = defaultdict(lambda: {"lat": [], "lon": [], "dep": []})
    for result in all_results:
        for evid, (lat, lon, dep) in result.items():
            evid_locs[evid]["lat"].append(lat)
            evid_locs[evid]["lon"].append(lon)
            evid_locs[evid]["dep"].append(dep)

    p = confidence / 100.0
    k3 = chi2_ppf(p, 3)   # 3D 置信椭球的卡方缩放因子

    rows = []
    for evid, locs in evid_locs.items():
        n_valid = len(locs["lat"])
        if n_valid < min_valid:
            continue

        lat_arr = np.array(locs["lat"])
        lon_arr = np.array(locs["lon"])
        dep_arr = np.array(locs["dep"])

        mean_lat = float(np.mean(lat_arr))
        mean_lon = float(np.mean(lon_arr))
        mean_dep = float(np.mean(dep_arr))

        # 局部直角坐标（km）: x=东, y=北, z=深度（向下为正）
        dlon_km = (lon_arr - mean_lon) * 111.32 * math.cos(math.radians(mean_lat))
        dlat_km = (lat_arr - mean_lat) * 111.32
        ddep_km = dep_arr - mean_dep

        X = np.column_stack([dlon_km, dlat_km, ddep_km])
        C = np.cov(X, rowvar=False, ddof=1)
        C = np.atleast_2d(C)
        C = 0.5 * (C + C.T)

        # 3D 置信椭球半轴
        eig3 = np.linalg.eigvalsh(C)
        eig3 = np.clip(eig3, 0.0, None)
        axes3 = np.sqrt(k3 * eig3)         # 升序: minor, middle, major

        # 水平投影（x-y 平面）主轴
        Cxy = C[:2, :2]
        eig_xy = np.linalg.eigvalsh(Cxy)
        eins = np.clip(np.max(eig_xy), 0.0, None)
        horiz_major = math.sqrt(k3 * eins)

        # 垂直方向半轴
        vert = math.sqrt(k3 * max(C[2, 2], 0.0))

        rows.append({
            "evid"                 : evid,
            "n_valid"              : n_valid,
            "lat_mean"             : mean_lat,
            "lon_mean"             : mean_lon,
            "dep_mean"             : mean_dep,
            # 论文 Table 1 的 x/z（95% 置信椭球投影）
            "err_horiz_major_95_km": horiz_major,
            "err_vert_95_km"       : vert,
            "err_3d_major_95_km"   : float(axes3[-1]),
            # 分量标准差（Bootstrap 分布的标准差，不是 95% 置信区间）
            "err_lat_std_km"       : float(np.std(dlat_km)),
            "err_lon_std_km"       : float(np.std(dlon_km)),
            "err_dep_std_km"       : float(np.std(ddep_km)),
            "err_horiz_std_km"     : float(np.std(np.sqrt(dlat_km**2 + dlon_km**2))),
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("evid").reset_index(drop=True)
    return df


# ─────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────
def main():
    config = CONFIG
    np.random.seed(config["seed"])

    print("=" * 50)
    print("hypoDD 残差 Bootstrap（Waldhauser & Schaff, 2008 严格版）")
    print(f"重采样次数: {config['n_bootstrap']}")
    print("=" * 50)

    observations = read_dt_ct_flat(config["dt_ct_file"])
    print(f"读取 dt.ct: {len(observations)} 条观测")

    Path(config["work_dir"]).mkdir(exist_ok=True)
    _, res_pool = ensure_reference(config)

    data, stats = prepare_dataset(observations, res_pool)
    print(f"残差配对成功: {stats['n_kept']}/{stats['n_total']} "
          f"(无残差 {stats['n_unmatched']})")
    print(f"残差向量长度: {data['res_obs'].size} 条；"
          f"Bootstrap 从中整体有放回抽样")

    prepared_file = Path(config["work_dir"]) / "prepared.pkl"
    with open(prepared_file, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)

    n_workers = config.get("n_workers", 4)
    n_bootstrap = config["n_bootstrap"]
    seeds = [config["seed"] + i for i in range(n_bootstrap)]

    all_results = []
    completed = 0
    lock = threading.Lock()

    print(f"  并行进程数: {n_workers}")
    print(f"  开始并行运行 {n_bootstrap} 次残差 Bootstrap ...\n")

    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_worker,
        initargs=(str(prepared_file), config),
    ) as executor:
        future_to_iter = {
            executor.submit(run_single_bootstrap, i, seeds[i]): i
            for i in range(n_bootstrap)
        }
        for future in as_completed(future_to_iter):
            iter_id = future_to_iter[future]
            try:
                result = future.result()
            except Exception as e:
                print(f"\n  [iter {iter_id}] 异常: {e}")
                result = {}
            if result:
                all_results.append(result)
            with lock:
                completed += 1
                print(f"  完成 [{completed:3d}/{n_bootstrap}] "
                      f"(iter {iter_id:04d})", end="\r")

    print(f"\n完成！有效结果: {len(all_results)}/{n_bootstrap} 次")
    if len(all_results) == 0:
        print("未获取到任何有效定位结果，请检查 hypoDD 是否正确运行。")
        return

    df = compute_errors(
        all_results,
        confidence=config["confidence"],
        min_valid=config.get("min_valid", 5),
    )
    if df.empty:
        print("警告：没有足够的有效样本进行误差统计。")
        return

    df.to_csv(config["output_file"], index=False, float_format="%.4f")
    print(f"\n误差统计已保存至: {config['output_file']}")
    print("\n各地震平均误差（km）：")
    print(df[["evid", "err_horiz_major_95_km", "err_vert_95_km",
              "err_3d_major_95_km", "err_horiz_std_km"]].describe().round(3))


if __name__ == "__main__":
    main()
