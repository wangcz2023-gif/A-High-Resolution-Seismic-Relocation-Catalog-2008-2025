#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
通过计算时距曲线，删除走时有误差的震相数据
功能：读取震相数据，对Pg/Sg/Pn做稳健回归，根据残差筛选异常震相，
      绘制删除前后的走时曲线图并保存为矢量图(PDF)，
      输出筛选后的数据和错误数据。
By Wang Changzai 2026
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from statsmodels.robust.robust_linear_model import RLM
from statsmodels.robust.norms import TukeyBiweight
import os
import re

plt.rcParams['font.sans-serif'] = ['SimHei', 'STFangsong', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 配置参数
# ============================================================
WORK_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(WORK_DIR, 'xuan.dat')
STATION_FILE = os.path.join(WORK_DIR, 'station.dat')
OUTPUT_FILE = os.path.join(WORK_DIR, 'curcesx.dat')
ERROR_FILE = os.path.join(WORK_DIR, 'error.txt')

# 残差边界（秒），超出此范围的震相视为异常
PG_BOUND = [-5, 5]
SG_BOUND = [-5, 5]
# Pn 使用与Pg相同的边界
PN_BOUND = [-5, 5]
# Sn 使用与Sg相同的边界
SN_BOUND = [-5, 5]

# 需要处理的震相类型
PHASE_TYPES = ['Pg', 'Sg', 'Pb', 'Sb', 'Pn', 'Sn', 'PMP', 'SMS', 'SPN']

# 震相类型编号映射
PHASE_ID = {
    'Pg': 1, 'Sg': 2, 'Pb': 3, 'Sb': 4,
    'Pn': 5, 'Sn': 6, 'PMP': 7, 'SMS': 8, 'SPN': 9
}

# 需要做稳健回归和筛选的震相
REGRESSION_PHASES = ['Pg', 'Sg', 'Pn', 'Sn']

# 需要在图中绘制的震相
PLOT_PHASES = ['Pg', 'Sg', 'Pn', 'Sn']


# ============================================================
# 读取台站数据
# ============================================================
def read_stations(station_file):
    """读取station.dat，返回台站信息字典列表"""
    stations = []
    with open(station_file, 'r') as f:
        nsta = int(f.readline().strip())
        for _ in range(nsta):
            parts = f.readline().split()
            name = parts[0].upper()
            lat = float(parts[1])
            lon = float(parts[2])
            elev = float(parts[3])
            stations.append({
                'name': name,
                'lat': lat,
                'lon': lon,
                'elev': elev
            })
    return stations


# ============================================================
# 计算震中距
# ============================================================
def calc_distance(elat, elon, slat, slon):
    """
    用大圆距离公式计算震中距(km)
    与MATLAB代码一致: acosd(a00) * 111.19
    """
    a00 = (np.cos(np.radians(elat)) * np.cos(np.radians(slat)) *
           np.cos(np.radians(elon - slon)) +
           np.sin(np.radians(elat)) * np.sin(np.radians(slat)))
    # 限制在[-1, 1]范围内，避免浮点误差导致acos失败
    a00 = np.clip(a00, -1.0, 1.0)
    del_km = np.degrees(np.arccos(a00)) * 111.19
    return del_km


# ============================================================
# 解析震相行
# ============================================================
def parse_phase_line(line):
    """
    解析震相数据行
    格式: 站名  走时  权重  震相名  距离  到时  残差  编号
    返回: (station_name, travel_time, weight, phase_name, distance, arrival_time, residual, phase_index)
    """
    parts = line.split()
    if len(parts) < 8:
        return None
    station_name = parts[0].upper()
    travel_time = float(parts[1])
    weight = float(parts[2])
    phase_name = parts[3]
    distance = float(parts[4])
    arrival_time = parts[5]
    residual = float(parts[6])
    phase_index = int(parts[7])
    return (station_name, travel_time, weight, phase_name,
            distance, arrival_time, residual, phase_index)


# ============================================================
# 读取震相数据并收集各类震相的距离和走时
# ============================================================
def read_phase_data(data_file, stations):
    """
    读取xuan.dat，收集各类震相的(震中距, 走时)数据
    返回:
        phase_data: dict, {phase_name: {'del': array, 'tt': array}}
        all_events: list, 每个事件的信息（用于第二遍筛选）
    """
    # 构建台站查找表
    sta_dict = {}
    for s in stations:
        sta_dict[s['name']] = s

    # 初始化各类震相数据
    phase_data = {}
    for pname in PHASE_TYPES:
        phase_data[pname] = {'del': [], 'tt': []}

    all_events = []
    current_event = None

    with open(data_file, 'r') as f:
        for line in f:
            line = line.rstrip('\n\r')
            if not line:
                continue

            if line.startswith('#'):
                # 事件头行
                # 格式: # year month day hour min sec lat lon depth mag ...
                # 解析事件信息
                parts = line[1:].split()
                if len(parts) >= 9:
                    elat = float(parts[6])
                    elon = float(parts[7])
                    ez = float(parts[8])
                    nn = int(parts[-1]) if len(parts) >= 15 else 0
                    current_event = {
                        'line': line,
                        'elat': elat,
                        'elon': elon,
                        'ez': ez,
                        'phases': []
                    }
                    all_events.append(current_event)
            else:
                # 震相数据行
                parsed = parse_phase_line(line)
                if parsed is None:
                    continue
                sta_name, tt, weight, phase_name, dist, arr_time, resid, idx = parsed

                phase_info = {
                    'line': line,
                    'station': sta_name,
                    'tt': tt,
                    'weight': weight,
                    'phase': phase_name,
                    'distance': dist,
                    'arrival_time': arr_time,
                    'residual': resid,
                    'index': idx
                }

                if current_event is not None:
                    current_event['phases'].append(phase_info)

                # 查找台站并计算震中距
                if sta_name in sta_dict:
                    sta = sta_dict[sta_name]
                    del_km = calc_distance(current_event['elat'], current_event['elon'],
                                           sta['lat'], sta['lon'])

                    # 检查震相类型并收集
                    # MATLAB代码中: length(cc)==2 && strcmp(cc,'Pg') 等
                    # 即只匹配恰好2字符的Pg/Sg/Pb/Sb/Pn/Sn和3字符的PMP/SMS/SPN
                    if (len(phase_name) == 2 and phase_name in ['Pg', 'Sg', 'Pb', 'Sb', 'Pn', 'Sn']) or \
                       (len(phase_name) == 3 and phase_name in ['PMP', 'SMS', 'SPN']):
                        phase_data[phase_name]['del'].append(del_km)
                        phase_data[phase_name]['tt'].append(tt)

    # 转换为numpy数组
    for pname in PHASE_TYPES:
        if phase_data[pname]['del']:
            phase_data[pname]['del'] = np.array(phase_data[pname]['del'])
            phase_data[pname]['tt'] = np.array(phase_data[pname]['tt'])
        else:
            phase_data[pname]['del'] = np.array([])
            phase_data[pname]['tt'] = np.array([])

    return phase_data, all_events


# ============================================================
# 稳健线性回归 (等价于MATLAB robustfit)
# ============================================================
def robust_fit(x, y):
    """
    稳健线性回归，使用Tukey双权重函数(等价于MATLAB robustfit默认方法)
    返回: (intercept, slope), residuals
    """
    if len(x) < 3:
        return None, None

    X = np.column_stack([np.ones(len(x)), x])
    model = RLM(y, X, M=TukeyBiweight())
    results = model.fit()
    intercept, slope = results.params
    residuals = results.resid
    return (intercept, slope), residuals


# ============================================================
# 绘制时距曲线图
# ============================================================
def plot_travel_time_curve(phase_data, fit_results, phase_bounds, title, save_path, png_path=None):
    """
    绘制时距曲线图
    phase_data: dict, {phase_name: {'del': array, 'tt': array}}
    fit_results: dict, {phase_name: (intercept, slope)}
    phase_bounds: dict, {phase_name: [lower, upper]}
    png_path: 可选，保存为PNG位图的路径
    """
    fig, ax = plt.subplots(figsize=(12, 8))

    # 颜色和标记配置
    config = {
        'Pg': {'color': 'red', 'marker': '.', 'line_color': 'blue', 'label': 'Pg'},
        'Sg': {'color': 'blue', 'marker': '.', 'line_color': 'blue', 'label': 'Sg'},
        'Pn': {'color': 'green', 'marker': '.', 'line_color': 'blue', 'label': 'Pn'},
        'Sn': {'color': 'cyan', 'marker': '.', 'line_color': 'blue', 'label': 'Sn'},
    }

    for pname in PLOT_PHASES:
        if len(phase_data[pname]['del']) == 0:
            continue

        del_arr = phase_data[pname]['del']
        tt_arr = phase_data[pname]['tt']
        cfg = config.get(pname, {'color': 'gray', 'marker': '.', 'line_color': 'blue', 'label': pname})

        # 画散点
        ax.plot(del_arr, tt_arr, cfg['marker'], color=cfg['color'],
                markersize=3, label=cfg['label'])

        # 画拟合线和边界
        if fit_results.get(pname) is not None:
            intercept, slope = fit_results[pname]
            x_fit = np.arange(np.min(del_arr), np.max(del_arr) + 1, 1)
            y_fit = intercept + slope * x_fit

            bound = phase_bounds.get(pname, PG_BOUND)

            ax.plot(x_fit, y_fit, color=cfg['line_color'], linewidth=2)
            ax.plot(x_fit, y_fit + bound[0], color=cfg['line_color'], linewidth=0.5, linestyle='-')
            ax.plot(x_fit, y_fit + bound[1], color=cfg['line_color'], linewidth=0.5, linestyle='-')

    ax.set_xlabel('Epicentral Distance (km)', fontsize=12)
    ax.set_ylabel('Travel Time (s)', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.set_xlim(0, 400)
    ax.set_ylim(-1, 130)
    ax.legend(loc='upper left', fontsize=10)

    # 添加震相标注（与MATLAB一致的位置）
    ax.text(150, 15, 'Pg', fontsize=10)
    ax.text(150, 50, 'Sg', fontsize=10)
    ax.text(370, 51, 'Pn', fontsize=10)
    ax.text(370, 95, 'Sn', fontsize=10)

    plt.tight_layout()
    # 保存为矢量图PDF
    fig.savefig(save_path, format='pdf', dpi=300)
    print(f"已保存时距曲线图(PDF): {save_path}")
    
    # 保存为600dpi位图PNG
    if png_path:
        fig.savefig(png_path, format='png', dpi=600)
        print(f"已保存时距曲线图(PNG 600dpi): {png_path}")
    
    plt.close(fig)


# ============================================================
# 根据震中距判断震相是否应采用
# ============================================================
def should_keep_phase(phase_name, del_km):
    """
    根据震中距判断震相应保留还是删除：
    - del_km <= 150km: 采用 Pg, Sg
    - del_km > 150km: 删除 Pg, Sg
    - del_km >= 170km: 采用 Pn, Sn
    - del_km < 170km: 删除 Pn, Sn
    """
    if phase_name in ['Pg', 'Sg']:
        # Pg/Sg: 震中距<=150km时采用，>150km时删除
        return del_km <= 150
    elif phase_name in ['Pn', 'Sn']:
        # Pn/Sn: 震中距>=170km时采用，<170km时删除
        return del_km >= 170
    else:
        # 其他震相（Pb, Sb, PMP, SMS, SPN等）不做距离筛选
        return True


# ============================================================
# 筛选震相数据并输出文件
# ============================================================
def filter_and_output(all_events, sta_dict, fit_results, phase_bounds):
    """
    根据稳健回归残差和震中距筛选震相，写入输出文件和错误文件
    """
    fpout = open(OUTPUT_FILE, 'w', encoding='utf-8')
    fperr = open(ERROR_FILE, 'w', encoding='utf-8')

    for event in all_events:
        kept_lines = []
        error_lines = []

        elat = event['elat']
        elon = event['elon']

        for phase_info in event['phases']:
            sta_name = phase_info['station']
            phase_name = phase_info['phase']
            line = phase_info['line']

            # 查找台站并计算震中距
            if sta_name not in sta_dict:
                # 找不到台站，保留该震相
                kept_lines.append(line)
                continue

            sta = sta_dict[sta_name]
            del_km = calc_distance(elat, elon, sta['lat'], sta['lon'])
            tt = phase_info['tt']

            # 判断1：基于震中距的震相筛选
            if not should_keep_phase(phase_name, del_km):
                # 因距离原因不采用该震相，写入错误文件
                error_lines.append(line)
                continue

            # 判断2：基于稳健回归残差的筛选
            is_error = False
            if phase_name in REGRESSION_PHASES and fit_results.get(phase_name) is not None:
                intercept, slope = fit_results[phase_name]
                residual = tt - (intercept + slope * del_km)
                bound = phase_bounds.get(phase_name, PG_BOUND)
                if residual < bound[0] or residual > bound[1]:
                    is_error = True

            if is_error:
                error_lines.append(line)
            else:
                # 保留的震相：截断为 站名 走时 权重 震相名
                # 与MATLAB一致: strline(1:npg+1)，即截取到震相名结束
                phase_pos = line.find(phase_name)
                if phase_pos >= 0:
                    truncated = line[:phase_pos + len(phase_name)]
                    kept_lines.append(truncated)
                else:
                    kept_lines.append(line)

        # 写入输出文件
        if kept_lines or error_lines:
            fpout.write(event['line'] + '\n')
            for l in kept_lines:
                fpout.write(l + '\n')

            fperr.write(event['line'] + '\n')
            for l in error_lines:
                fperr.write(l + '\n')

    fpout.close()
    fperr.close()
    print(f"已输出筛选后数据: {OUTPUT_FILE}")
    print(f"已输出错误数据: {ERROR_FILE}")


# ============================================================
# 绘制删除后时距曲线图
# ============================================================
def plot_after_filter(all_events, sta_dict, fit_results, phase_bounds, save_path, png_path=None):
    """
    绘制删除异常震相后的时距曲线图
    png_path: 可选，保存为PNG位图的路径
    """
    # 收集筛选后的数据
    phase_data_after = {}
    for pname in PHASE_TYPES:
        phase_data_after[pname] = {'del': [], 'tt': []}

    for event in all_events:
        elat = event['elat']
        elon = event['elon']

        for phase_info in event['phases']:
            sta_name = phase_info['station']
            phase_name = phase_info['phase']
            tt = phase_info['tt']

            if sta_name not in sta_dict:
                continue

            sta = sta_dict[sta_name]
            del_km = calc_distance(elat, elon, sta['lat'], sta['lon'])

            # 检查是否被删除
            # 检查1：基于震中距的筛选
            if not should_keep_phase(phase_name, del_km):
                continue

            # 检查2：基于稳健回归残差的筛选
            is_error = False
            if phase_name in REGRESSION_PHASES and fit_results.get(phase_name) is not None:
                intercept, slope = fit_results[phase_name]
                residual = tt - (intercept + slope * del_km)
                bound = phase_bounds.get(phase_name, PG_BOUND)
                if residual < bound[0] or residual > bound[1]:
                    is_error = True

            if not is_error:
                if (len(phase_name) == 2 and phase_name in ['Pg', 'Sg', 'Pb', 'Sb', 'Pn', 'Sn']) or \
                   (len(phase_name) == 3 and phase_name in ['PMP', 'SMS', 'SPN']):
                    phase_data_after[phase_name]['del'].append(del_km)
                    phase_data_after[phase_name]['tt'].append(tt)

    # 转换为numpy数组
    for pname in PHASE_TYPES:
        if phase_data_after[pname]['del']:
            phase_data_after[pname]['del'] = np.array(phase_data_after[pname]['del'])
            phase_data_after[pname]['tt'] = np.array(phase_data_after[pname]['tt'])
        else:
            phase_data_after[pname]['del'] = np.array([])
            phase_data_after[pname]['tt'] = np.array([])

    plot_travel_time_curve(phase_data_after, fit_results, phase_bounds,
                           'Travel Time Curve After Removing Outliers', save_path, png_path)


# ============================================================
# 统计信息
# ============================================================
def print_statistics(phase_data, phase_data_after, fit_results):
    """打印删除前后的统计信息"""
    print("\n" + "=" * 60)
    print("震相数据统计")
    print("=" * 60)
    for pname in REGRESSION_PHASES:
        n_before = len(phase_data[pname]['del'])
        n_after = len(phase_data_after[pname]['del']) if phase_data_after.get(pname) is not None else 0
        n_removed = n_before - n_after
        print(f"  {pname}: 删除前 {n_before} 个, 删除后 {n_after} 个, "
              f"删除 {n_removed} 个 ({100*n_removed/n_before:.1f}%)" if n_before > 0 else f"  {pname}: 无数据")

    if fit_results.get('Pg') is not None:
        intercept, slope = fit_results['Pg']
        print(f"\n  Pg 稳健回归: 走时 = {intercept:.2f} + {slope:.4f} × 震中距")
    if fit_results.get('Sg') is not None:
        intercept, slope = fit_results['Sg']
        print(f"  Sg 稳健回归: 走时 = {intercept:.2f} + {slope:.4f} × 震中距")
    if fit_results.get('Pn') is not None:
        intercept, slope = fit_results['Pn']
        print(f"  Pn 稳健回归: 走时 = {intercept:.2f} + {slope:.4f} × 震中距")
    print("=" * 60)


# ============================================================
# 主程序
# ============================================================
def main():
    print("开始处理震相数据...")

    # 1. 读取台站数据
    print("正在读取台站数据...")
    stations = read_stations(STATION_FILE)
    sta_dict = {s['name']: s for s in stations}
    print(f"  共读取 {len(stations)} 个台站")

    # 2. 读取震相数据
    print("正在读取震相数据...")
    phase_data, all_events = read_phase_data(DATA_FILE, stations)
    print(f"  共读取 {len(all_events)} 个事件")
    for pname in PHASE_TYPES:
        if len(phase_data[pname]['del']) > 0:
            print(f"  {pname}: {len(phase_data[pname]['del'])} 条震相")

    # 3. 稳健回归拟合
    print("正在进行稳健回归拟合...")
    fit_results = {}
    phase_bounds = {'Pg': PG_BOUND, 'Sg': SG_BOUND, 'Pn': PN_BOUND, 'Sn': SN_BOUND}

    for pname in REGRESSION_PHASES:
        if len(phase_data[pname]['del']) >= 3:
            params, residuals = robust_fit(phase_data[pname]['del'],
                                           phase_data[pname]['tt'])
            fit_results[pname] = params
            if params is not None:
                intercept, slope = params
                print(f"  {pname}: 截距={intercept:.4f}, 斜率={slope:.4f}")
        else:
            print(f"  {pname}: 数据不足，跳过拟合")

    # 4. 绘制删除前的时距曲线图
    before_pdf = os.path.join(WORK_DIR, 'travel_time_before.pdf')
    before_png = os.path.join(WORK_DIR, 'travel_time_before.png')
    print("正在绘制删除前时距曲线图...")
    plot_travel_time_curve(phase_data, fit_results, phase_bounds,
                           'Travel Time Curve Before Removing Outliers', before_pdf, before_png)

    # 5. 筛选震相并输出文件
    print("正在筛选震相数据...")
    filter_and_output(all_events, sta_dict, fit_results, phase_bounds)

    # 6. 绘制删除后的时距曲线图
    after_pdf = os.path.join(WORK_DIR, 'travel_time_after.pdf')
    after_png = os.path.join(WORK_DIR, 'travel_time_after.png')
    print("正在绘制删除后时距曲线图...")
    plot_after_filter(all_events, sta_dict, fit_results, phase_bounds, after_pdf, after_png)

    # 7. 统计信息
    # 重新收集删除后数据用于统计
    phase_data_after = {}
    for pname in PHASE_TYPES:
        phase_data_after[pname] = {'del': [], 'tt': []}

    for event in all_events:
        elat = event['elat']
        elon = event['elon']
        for phase_info in event['phases']:
            sta_name = phase_info['station']
            phase_name = phase_info['phase']
            tt = phase_info['tt']
            if sta_name not in sta_dict:
                continue
            sta = sta_dict[sta_name]
            del_km = calc_distance(elat, elon, sta['lat'], sta['lon'])

            is_error = False
            if phase_name in REGRESSION_PHASES and fit_results.get(phase_name) is not None:
                intercept, slope = fit_results[phase_name]
                residual = tt - (intercept + slope * del_km)
                bound = phase_bounds.get(phase_name, PG_BOUND)
                if residual < bound[0] or residual > bound[1]:
                    is_error = True

            if not is_error:
                if (len(phase_name) == 2 and phase_name in ['Pg', 'Sg', 'Pb', 'Sb', 'Pn', 'Sn']) or \
                   (len(phase_name) == 3 and phase_name in ['PMP', 'SMS', 'SPN']):
                    phase_data_after[phase_name]['del'].append(del_km)
                    phase_data_after[phase_name]['tt'].append(tt)

    for pname in PHASE_TYPES:
        if phase_data_after[pname]['del']:
            phase_data_after[pname]['del'] = np.array(phase_data_after[pname]['del'])
            phase_data_after[pname]['tt'] = np.array(phase_data_after[pname]['tt'])

    print_statistics(phase_data, phase_data_after, fit_results)
    print("\n处理完成！")


if __name__ == '__main__':
    main()
