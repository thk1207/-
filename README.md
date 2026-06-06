# 混沌置乱的循环阶分析

本项目实现了基于多种混沌映射（Logistic、Tent、Chebyshev）的置乱表（置换）生成算法，并对置换的循环结构进行深入分析，计算循环圈长度、置换的阶（order），以及平均阶与序列长度N的关系。可用于评估混沌置乱在密码学应用中的安全性。

## 特性

- 支持三种混沌映射：Logistic (`mu=3.99`)、Tent (`mu=1.999`)、Chebyshev (`k=4`)
- 生成任意长度N的置乱表（通过混沌序列排序得到）
- 分解置换为循环圈，计算每个循环长度及总阶（所有循环长度的最小公倍数）
- 批量实验：对不同的N，随机生成多个种子，计算平均阶并绘制曲线
- 单次测试模式：输出详细的循环统计信息

## 安装

```bash
git clone https://github.com/yourusername/chaos-permutation-order.git
cd chaos-permutation-order
pip install -r requirements.txt