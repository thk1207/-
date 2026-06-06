#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
混沌置乱的循环阶分析
支持三种混沌映射：Logistic, Tent, Chebyshev
生成置乱表（置换），计算循环圈长度、置换的阶，
并分析平均阶与序列长度N的关系。
"""

import random
import numpy as np
import matplotlib.pyplot as plt
from math import lcm
from functools import reduce
from typing import List, Tuple, Dict, Callable
import argparse
import time
import csv

# ------------------------------------------------------------
# 混沌映射定义
# ------------------------------------------------------------
def logistic_map(x0: float, mu: float, n: int, discard: int = 1000) -> List[float]:
    """
    Logistic映射 x_{k+1} = mu * x_k * (1 - x_k)
    :param x0: 初始值 (0,1)
    :param mu: 参数，混沌区域通常 3.57 < mu <= 4
    :param n: 需要生成的序列长度
    :param discard: 丢弃的前置迭代次数
    :return: 长度为n的混沌序列
    """
    x = x0
    for _ in range(discard):
        x = mu * x * (1.0 - x)
    seq = []
    for _ in range(n):
        x = mu * x * (1.0 - x)
        seq.append(x)
    return seq


def tent_map(x0: float, mu: float, n: int, discard: int = 1000) -> List[float]:
    """
    Tent映射（帐篷映射）
        x_{k+1} = mu * x_k        if x_k < 0.5
        x_{k+1} = mu * (1 - x_k)  otherwise
    :param x0: 初始值 (0,1)
    :param mu: 参数，混沌区域通常接近2，如1.999
    :return: 序列
    """
    x = x0
    for _ in range(discard):
        if x < 0.5:
            x = mu * x
        else:
            x = mu * (1.0 - x)
    seq = []
    for _ in range(n):
        if x < 0.5:
            x = mu * x
        else:
            x = mu * (1.0 - x)
        seq.append(x)
    return seq


def chebyshev_map(x0: float, k: int, n: int, discard: int = 1000) -> List[float]:
    """
    Chebyshev映射 x_{k+1} = cos(k * arccos(x_k))
    定义域 x ∈ [-1, 1]，参数k为整数（通常k>=2）
    :param x0: 初始值 [-1,1]
    :param k: 阶数，混沌区域通常k>=2
    :return: 序列
    """
    x = x0
    for _ in range(discard):
        x = np.cos(k * np.arccos(x))
    seq = []
    for _ in range(n):
        x = np.cos(k * np.arccos(x))
        seq.append(x)
    return seq


# ------------------------------------------------------------
# 置乱表生成
# ------------------------------------------------------------
def generate_permutation(chaotic_seq: List[float]) -> List[int]:
    """
    根据混沌序列生成置乱表（置换）
    原理：将序列排序，记录每个元素排序后的新位置。
    返回的置换P满足：原位置 i 的元素移动到位置 P[i]。
    :param chaotic_seq: 长度为N的浮点数序列
    :return: 长度为N的排列，元素为0..N-1
    """
    N = len(chaotic_seq)
    # 得到排序后的索引（稳定排序，相同值按原序）
    sorted_indices = sorted(range(N), key=lambda i: chaotic_seq[i])
    # 构建置换： new_position -> old_index
    perm = [0] * N
    for new_pos, old_idx in enumerate(sorted_indices):
        perm[new_pos] = old_idx
    return perm


# ------------------------------------------------------------
# 置换的循环分解与阶计算
# ------------------------------------------------------------
def decompose_permutation(perm: List[int]) -> List[int]:
    """
    分解置换为循环，返回各循环的长度列表
    :param perm: 0..N-1的排列
    :return: 循环长度列表
    """
    n = len(perm)
    visited = [False] * n
    cycles = []
    for i in range(n):
        if not visited[i]:
            cur = i
            length = 0
            while not visited[cur]:
                visited[cur] = True
                cur = perm[cur]
                length += 1
            cycles.append(length)
    return cycles


def order_of_permutation(cycles: List[int]) -> int:
    """
    计算置换的阶 = lcm(所有循环长度)
    """
    # Python 3.9+ 内置 math.lcm 可接受多个参数
    return reduce(lcm, cycles, 1)


# ------------------------------------------------------------
# 单次测试：生成一个随机种子下的置乱表并输出循环信息
# ------------------------------------------------------------
def single_test(map_type: str, N: int, seed: float = None, verbose=True) -> Dict:
    """
    单次测试，输出置换的循环统计和阶
    :param map_type: 'logistic', 'tent', 'chebyshev'
    :param N: 置乱表大小
    :param seed: 混沌映射初始值，若为None则随机生成
    :param verbose: 是否打印详情
    :return: 包含阶、循环长度列表等的字典
    """
    if seed is None:
        if map_type == 'chebyshev':
            seed = random.uniform(-1.0, 1.0)
        else:
            seed = random.uniform(0.0, 1.0)

    # 生成混沌序列
    if map_type == 'logistic':
        seq = logistic_map(seed, mu=3.99, n=N)
    elif map_type == 'tent':
        seq = tent_map(seed, mu=1.999, n=N)
    elif map_type == 'chebyshev':
        seq = chebyshev_map(seed, k=4, n=N)
    else:
        raise ValueError("Unknown map type")

    perm = generate_permutation(seq)
    cycles = decompose_permutation(perm)
    order_val = order_of_permutation(cycles)

    if verbose:
        print(f"=== {map_type.upper()} 映射, N={N}, 种子={seed:.6f} ===")
        print(f"置换前10个元素: {perm[:10]}")
        print(f"循环圈长度分布: {dict(zip(*np.unique(cycles, return_counts=True)))}")
        print(f"总阶 = {order_val} (约 10^{np.log10(order_val):.2f})")
        print()
    return {
        'map': map_type,
        'N': N,
        'seed': seed,
        'perm': perm,
        'cycles': cycles,
        'order': order_val
    }


# ------------------------------------------------------------
# 批量实验：统计平均阶 vs N
# ------------------------------------------------------------
def batch_experiment(map_type: str, N_list: List[int], num_seeds: int = 50,
                     random_seed: int = 42) -> Tuple[List[int], List[float], List[float]]:
    """
    对每个N，生成num_seeds个随机种子，计算平均阶（几何平均或算术平均）
    返回： N_list, avg_orders (算术平均), std_orders (标准差)
    """
    random.seed(random_seed)
    np.random.seed(random_seed)

    avg_orders = []
    std_orders = []

    for N in N_list:
        orders = []
        for _ in range(num_seeds):
            # 生成随机种子
            if map_type == 'chebyshev':
                seed = random.uniform(-1.0, 1.0)
            else:
                seed = random.uniform(0.0, 1.0)

            # 生成序列及置换
            if map_type == 'logistic':
                seq = logistic_map(seed, mu=3.99, n=N)
            elif map_type == 'tent':
                seq = tent_map(seed, mu=1.999, n=N)
            elif map_type == 'chebyshev':
                seq = chebyshev_map(seed, k=4, n=N)
            else:
                raise ValueError("Unknown map")

            perm = generate_permutation(seq)
            cycles = decompose_permutation(perm)
            order_val = order_of_permutation(cycles)
            orders.append(order_val)

        # 计算算术平均（因为阶增长极快，也可取对数平均，这里用算术平均展示数量级）
        avg = sum(orders) / num_seeds
        std = np.std(orders)
        avg_orders.append(avg)
        std_orders.append(std)
        print(f"{map_type}: N={N:4d}, 平均阶 = {avg:.2e}, 标准差 = {std:.2e}")

    return N_list, avg_orders, std_orders


# ------------------------------------------------------------
# 绘图：对比三种映射的平均阶-N曲线
# ------------------------------------------------------------
def plot_comparison(results: Dict[str, Tuple[List[int], List[float], List[float]]],
                    save_path: str = 'avg_order_vs_N.png'):
    """
    results: {'logistic': (N_list, avg_orders, std_orders), ...}
    """
    plt.figure(figsize=(10, 6))
    colors = {'logistic': 'blue', 'tent': 'green', 'chebyshev': 'red'}
    markers = {'logistic': 'o', 'tent': 's', 'chebyshev': '^'}

    for map_type, (N_list, avg_orders, std_orders) in results.items():
        # 使用半对数坐标，y轴对数
        plt.semilogy(N_list, avg_orders, marker=markers[map_type], color=colors[map_type],
                     label=f'{map_type.capitalize()} map', linewidth=2, markersize=8)
        # 可选：绘制误差带
        # plt.fill_between(N_list, np.log10(avg_orders - std_orders), np.log10(avg_orders + std_orders), alpha=0.2)

    plt.xlabel('Sequence Length N', fontsize=12)
    plt.ylabel('Average Order (log scale)', fontsize=12)
    plt.title('Average Order of Chaotic Permutations vs N', fontsize=14)
    plt.grid(True, which='both', linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"图片已保存至 {save_path}")


# ------------------------------------------------------------
# 主程序入口（支持命令行参数）
# ------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description='混沌置乱循环阶分析')
    parser.add_argument('--mode', type=str, default='batch',
                        choices=['single', 'batch', 'plot'],
                        help='运行模式: single(单次测试), batch(批量实验), plot(仅绘图)')
    parser.add_argument('--map', type=str, default='logistic',
                        choices=['logistic', 'tent', 'chebyshev'],
                        help='混沌映射类型')
    parser.add_argument('--N', type=int, default=100, help='置乱表长度（单次测试用）')
    parser.add_argument('--seeds', type=int, default=50, help='批量实验每组N的种子数')
    parser.add_argument('--Nlist', type=str, default='50,100,200,500,1000',
                        help='批量实验的N列表，逗号分隔')
    parser.add_argument('--seed', type=float, default=None, help='指定混沌种子（单次测试）')
    parser.add_argument('--save_csv', type=str, default=None, help='保存实验结果到CSV文件')

    args = parser.parse_args()

    if args.mode == 'single':
        # 单次测试模式
        single_test(args.map, args.N, args.seed, verbose=True)

    elif args.mode == 'batch':
        N_list = [int(x.strip()) for x in args.Nlist.split(',')]
        # 分别对三种映射做实验
        results = {}
        for map_type in ['logistic', 'tent', 'chebyshev']:
            print(f"\n========== 开始实验: {map_type} ==========")
            Ns, avg_ords, std_ords = batch_experiment(map_type, N_list, num_seeds=args.seeds)
            results[map_type] = (Ns, avg_ords, std_ords)

            # 可选保存CSV
            if args.save_csv:
                with open(f"{args.save_csv}_{map_type}.csv", 'w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(['N', 'avg_order', 'std_order'])
                    for n, avg, std in zip(Ns, avg_ords, std_ords):
                        writer.writerow([n, avg, std])
                print(f"已保存 {map_type} 结果至 {args.save_csv}_{map_type}.csv")

        # 绘图
        plot_comparison(results)

    elif args.mode == 'plot':
        # 仅从已有CSV文件绘图（假设文件存在）
        # 示例：需要用户自己提供，这里简单提示
        print("绘图模式需要预先通过batch模式生成CSV文件。")
        print("请先运行 --mode batch --save_csv results")


if __name__ == "__main__":
    main()