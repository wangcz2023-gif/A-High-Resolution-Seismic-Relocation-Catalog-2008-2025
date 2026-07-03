#!/usr/bin/env python
"""
hypoDD Bootstrap Error Estimation
对 hypoDD 差分走时数据进行 Bootstrap 重采样，统计定位误差
By Wang Changzai
"""
import os
import shutil
import numpy as np
import subprocess
import pandas as pd
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import threading
# ─────────────────────────────────────────────
# 配置区（根据实际情况修改）
# ─────────────────────────────────────────────
CONFIG = {
    "n_bootstrap"   : 100,          # Bootstrap 重采样次数
    "n_workers"     : 20,            # 并行进程数（建议设为 CPU 核心数）
    "hypodd_bin"    : "/home/wcz/bootstrap/wupj/bin/hypoDD",     # hypoDD 可执行文件路径
    "inp_template"  : "hypoDD.inp", # 模板 inp 文件
    "dt_cc_file"    : "None",      # 互相关差分走时文件（没有则设为 None）
    "dt_ct_file"    : "dt_24-25.ct",      # 目录差分走时文件（没有则设为 None）
    "work_dir"      : "bootstrap_work",  # 工作目录
    "output_file"   : "bootstrap_errors.csv",
    "confidence"    : 95,           # 置信区间百分比
}

# ─────────────────────────────────────────────
# 1. 读取差分走时文件
# ─────────────────────────────────────────────
def read_dt_flat(filepath, data_type):
    """
    读取 dt.cc 或 dt.ct 文件为扁平观测列表（逐条观测，不按事件对分组）
    与 Fortran bootstrap.f90 的数据组织方式一致

    data_type: 'cc' 或 'ct'，标记该观测来自哪个文件
    返回 flat list，每个元素是一条独立观测
    """
    observations = []
    current_header = None
    current_evid1 = None
    current_evid2 = None

    with open(filepath, "r") as f:
        for line in f:
            line = line.rstrip()
            if not line:
                continue
            if line.startswith("#"):
                # 格式: # evid1 evid2 [offset]
                current_header = line
                parts = line.split()
                current_evid1 = int(parts[1])
                current_evid2 = int(parts[2])
            else:
                observations.append({
                    "data_type": data_type,    # "cc" 或 "ct"
                    "evid1"    : current_evid1,
                    "evid2"    : current_evid2,
                    "header"   : current_header,
                    "pick_line": line,          # 单条台站观测文本行
                })

    return observations


# ─────────────────────────────────────────────
# 2. Bootstrap 重采样并写出新的 dt 文件
# ─────────────────────────────────────────────
def bootstrap_resample_flat(all_obs, out_path_cc, out_path_ct):
    """
    对逐条观测进行有放回重抽样（与 Fortran bootstrap.f90 一致）

    将 CC 和 CT 观测混合在同一个池子中独立抽样，
    写出时按 data_type 和事件对分组到 dt.cc / dt.ct。

    参数:
        all_obs    : read_dt_flat 返回的扁平观测列表
        out_path_cc: 输出 dt.cc 路径
        out_path_ct: 输出 dt.ct 路径
    """
    n = len(all_obs)
    indices = np.random.choice(n, size=n, replace=True)

    cc_groups = defaultdict(list)
    ct_groups = defaultdict(list)

    for idx in indices:
        obs = all_obs[idx]
        key = (obs["evid1"], obs["evid2"], obs["header"])
        if obs["data_type"] == "cc":
            cc_groups[key].append(obs["pick_line"])
        else:
            ct_groups[key].append(obs["pick_line"])

    # 写出 dt.cc（如果没有 CC 观测则跳过，避免空文件）
    if cc_groups:
        with open(out_path_cc, "w") as f:
            for (_, _, header), picks in cc_groups.items():
                f.write(header + "\n")
                for pick in picks:
                    f.write(pick + "\n")

    # 写出 dt.ct
    if ct_groups:
        with open(out_path_ct, "w") as f:
            for (_, _, header), picks in ct_groups.items():
                f.write(header + "\n")
                for pick in picks:
                    f.write(pick + "\n")

# ─────────────────────────────────────────────
# 3. 读取 hypoDD 输出的 hypoDD.reloc 文件
# ─────────────────────────────────────────────
def read_reloc(filepath):
    """
    读取 hypoDD.reloc，返回 dict: {evid: (lat, lon, dep)}
    hypoDD.reloc 列格式：
    ID LAT LON DEP X Y Z EX EY EZ YR MO DY HR MI SC MAG NCCP NCCS NCTP NCTS RCC RCT CID
    """
    results = {}
    if not os.path.exists(filepath):
        return results

    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            try:
                evid = int(parts[0])
                lat  = float(parts[1])
                lon  = float(parts[2])
                dep  = float(parts[3])
                results[evid] = (lat, lon, dep)
            except ValueError:
                continue

    return results


# ─────────────────────────────────────────────
# 4. 单次 Bootstrap 运行
# ─────────────────────────────────────────────
def run_single_bootstrap(iteration, all_observations, config, seed=None):
    """
    在独立子目录中运行一次 hypoDD，返回定位结果 dict
    与 Fortran bootstrap.f90 一致：对逐条观测做有放回抽样
    seed: 为每次迭代设置独立随机种子，保证可复现性
    """
    # 每个子进程使用独立随机种子，避免并行时产生相同序列
    if seed is not None:
        np.random.seed(seed)

    work_dir = Path(config["work_dir"]) / f"iter_{iteration:04d}"
    work_dir.mkdir(parents=True, exist_ok=True)

    # 复制 inp 模板
    inp_src = Path(config["inp_template"])
    inp_dst = work_dir / "hypoDD.inp"
    shutil.copy(inp_src, inp_dst)

    # 重采样：混合 CC+CT 对逐条观测做有放回抽样，写出 dt.cc 和 dt.ct
    if all_observations:
        bootstrap_resample_flat(all_observations, work_dir / "dt.cc", work_dir / "dt.ct")

    # 复制其他必要文件（station.dat, event.dat 等）
    for fname in ["station.dat", "event_24-25.dat", "event.sel","ak135.15.SKS","layer-16.dat","MOD"]:
        src = Path(fname)
        if src.exists():
            shutil.copy(src, work_dir / fname)

    # 运行 hypoDD
    try:
        result = subprocess.run(
            [config["hypodd_bin"], "hypoDD.inp"],
            cwd=str(work_dir),
            capture_output=True,
            text=True,
            timeout=6000  # 5 分钟超时
        )
        if result.returncode != 0:
            print(f"\n  [iter {iteration}] hypoDD 返回非零退出码: {result.returncode}")
            print(f"  [iter {iteration}] stderr: {result.stderr.strip()}")
            return {}
    except subprocess.TimeoutExpired:
        print(f"\n  [iter {iteration}] 超时，跳过")
        return {}
    except FileNotFoundError:
        raise RuntimeError(f"\n找不到 hypoDD 可执行文件: {config['hypodd_bin']}")

    # 读取结果
    reloc_file = work_dir / "hypoDD.reloc"
    if not reloc_file.exists():
        print(f"\n  [iter {iteration}] 警告：未找到输出文件 {reloc_file}")
        return {}
        
    return read_reloc(str(reloc_file))
# ─────────────────────────────────────────────
# 5. 统计误差
# ─────────────────────────────────────────────
def compute_errors(all_results, confidence=95):
    """
    all_results: list of dict {evid: (lat, lon, dep)}
    返回 DataFrame，每行是一个地震的误差统计
    """
    # 收集每个 evid 的所有定位结果
    evid_locs = defaultdict(lambda: {"lat": [], "lon": [], "dep": []})

    for result in all_results:
        for evid, (lat, lon, dep) in result.items():
            evid_locs[evid]["lat"].append(lat)
            evid_locs[evid]["lon"].append(lon)
            evid_locs[evid]["dep"].append(dep)

    alpha = (100 - confidence) / 2.0
    rows = []

    for evid, locs in evid_locs.items():
        n_valid = len(locs["lat"])
        if n_valid < 5:  # 有效样本太少，跳过
            continue

        lat_arr = np.array(locs["lat"])
        lon_arr = np.array(locs["lon"])
        dep_arr = np.array(locs["dep"])

        # 将经纬度差转换为公里（简单近似）
        mean_lat = np.mean(lat_arr)
        dlat_km  = (lat_arr - mean_lat) * 111.32
        dlon_km  = (lon_arr - np.mean(lon_arr)) * 111.32 * np.cos(np.radians(mean_lat))
        ddep_km  = dep_arr - np.mean(dep_arr)

        rows.append({
            "evid"      : evid,
            "n_valid"   : n_valid,
            # 均值
            "lat_mean"  : np.mean(lat_arr),
            "lon_mean"  : np.mean(lon_arr),
            "dep_mean"  : np.mean(dep_arr),
            # 标准差（km）
            "err_lat_std_km" : np.std(dlat_km),
            "err_lon_std_km" : np.std(dlon_km),
            "err_dep_std_km" : np.std(ddep_km),
            # 置信区间（km）
            f"err_lat_{confidence}ci_km": np.percentile(np.abs(dlat_km), confidence),
            f"err_lon_{confidence}ci_km": np.percentile(np.abs(dlon_km), confidence),
            f"err_dep_{confidence}ci_km": np.percentile(np.abs(ddep_km), confidence),
            # 水平误差（2D）
            "err_horiz_std_km": np.std(np.sqrt(dlat_km**2 + dlon_km**2)),
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("evid").reset_index(drop=True)
    return df


# ─────────────────────────────────────────────
# 6. 主流程
# ─────────────────────────────────────────────
def main():
    config = CONFIG
    np.random.seed(42)

    print("=" * 50)
    print("hypoDD Bootstrap 误差估计")
    print(f"重采样次数: {config['n_bootstrap']}")
    print("=" * 50)

    # 读取差分走时数据为扁平观测列表（与 Fortran bootstrap.f90 一致）
    all_observations = []

    if config["dt_cc_file"] and Path(config["dt_cc_file"]).exists():
        obs_cc = read_dt_flat(config["dt_cc_file"], "cc")
        print(f"读取 dt.cc: {len(obs_cc)} 条观测")
        all_observations.extend(obs_cc)

    if config["dt_ct_file"] and Path(config["dt_ct_file"]).exists():
        obs_ct = read_dt_flat(config["dt_ct_file"], "ct")
        print(f"读取 dt.ct: {len(obs_ct)} 条观测")
        all_observations.extend(obs_ct)

    if not all_observations:
        raise FileNotFoundError("未找到任何差分走时文件，请检查 CONFIG 中的路径")
    print(f"总计: {len(all_observations)} 条观测（CC + CT 合并）")

    # 创建工作目录
    Path(config["work_dir"]).mkdir(exist_ok=True)

    # 并行运行 Bootstrap
    n_workers = config.get("n_workers", 4)
    n_bootstrap = config["n_bootstrap"]
    all_results = []
    completed_count = 0
    lock = threading.Lock()

    # 为每次迭代生成独立随机种子（基于全局种子 + 迭代号）
    base_seed = np.random.get_state()[1][0]  # 获取当前全局种子
    iter_seeds = [int(base_seed + i) for i in range(n_bootstrap)]

    print(f"  并行进程数: {n_workers}")
    print(f"  开始并行运行 {n_bootstrap} 次 Bootstrap ...\n")

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        # 提交所有任务
        future_to_iter = {
            executor.submit(
                run_single_bootstrap, i, all_observations, config, iter_seeds[i]
            ): i
            for i in range(n_bootstrap)
        }

        # 按完成顺序收集结果
        for future in as_completed(future_to_iter):
            iter_id = future_to_iter[future]
            try:
                result = future.result()
            except Exception as e:
                print(f"  [iter {iter_id}] 异常: {e}")
                result = {}

            if result:
                all_results.append(result)

            with lock:
                completed_count += 1
                print(f"  完成 Bootstrap [{completed_count:3d}/{n_bootstrap}] "
                      f"(iter {iter_id:04d})", end="\r")

    print(f"\n完成！有效结果: {len(all_results)}/{n_bootstrap} 次")

    if len(all_results) < 10:
        print("\n警告：有效结果过少，误差估计可能不可靠")

    if len(all_results) == 0:
        print("未获取到任何有效的定位结果，请检查 hypoDD 是否正确运行并输出了 hypoDD.reloc 文件。")
        return

    # 统计误差
    df = compute_errors(all_results, confidence=config["confidence"])
    
    if df.empty:
        print("警告：没有足够的有效样本进行误差统计。")
        return
        
    df.to_csv(config["output_file"], index=False, float_format="%.4f")

    print(f"\n误差统计已保存至: {config['output_file']}")
    print("\n各地震平均误差（km）：")
    print(df[["evid", "err_lat_std_km", "err_lon_std_km",
              "err_dep_std_km", "err_horiz_std_km"]].describe().round(3))


if __name__ == "__main__":
    main()
