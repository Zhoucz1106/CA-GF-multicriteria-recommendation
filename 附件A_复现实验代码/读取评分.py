"""读取并审计作者固定划分的 Yahoo!Movie 评分矩阵。"""

from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy import sparse

项目目录 = Path(__file__).resolve().parent
作者目录 = 项目目录 / "作者原始文件"
数据目录 = 作者目录 / "dataset" / "YM"
作者提交 = "9ff5b03cb839aab9ed477cea5387a3160eab3f28"
维度名称 = ("总评", "表演", "导演", "剧情", "视觉效果")
数据形状 = (1827, 1471)



def _读取一侧(代码, 名称):
    矩阵列表 = []
    文件记录 = []
    for 下标, 维度 in enumerate(维度名称):
        文件 = 数据目录 / f"YM_{代码}_{下标}.npz"
        评分 = sparse.load_npz(文件).tocsr()
        评分.sum_duplicates()
        评分.eliminate_zeros()
        评分.sort_indices()
        if 评分.shape != 数据形状 or not 评分.nnz:
            raise ValueError(f"{文件.name} 形状错误或没有评分")
        if not np.isin(评分.data, [1, 2, 3, 4, 5]).all():
            raise ValueError(f"{文件.name} 含有 1–5 之外的评分")

        分布 = np.bincount(评分.data.astype(int), minlength=6)
        文件记录.append({
            "文件": 文件.name,
            "划分": 名称,
            "下标": 下标,
            "维度": 维度,
            "用户数": 评分.shape[0],
            "电影数": 评分.shape[1],
            "非零项": 评分.nnz,
            "原始精度": str(评分.dtype),
            "最小评分": int(评分.data.min()),
            "最大评分": int(评分.data.max()),
            **{f"{分}分": int(分布[分]) for 分 in range(1, 6)},
            "SHA256": sha256(文件.read_bytes()).hexdigest(),
        })
        矩阵列表.append(评分)

    return tuple(矩阵列表), 文件记录


def 读取训练集():
    """内部实验入口，只读取作者的五个训练文件。"""
    训练, 文件记录 = _读取一侧("tr", "训练")
    if 训练[0].nnz != 34743:
        raise ValueError("作者训练集总评条数与预设不一致")
    总评位置 = 训练[0].astype(bool)
    if any((评分.astype(bool) != 总评位置).nnz for 评分 in 训练[1:]):
        raise ValueError("作者训练集的五路观测位置不一致")
    return 训练, 文件记录


def 读取划分():
    """返回训练、测试 CSR 矩阵和可导出的数据审计。"""
    训练, 训练文件 = 读取训练集()
    测试, 测试文件 = _读取一侧("ts", "测试")
    文件记录 = 训练文件 + 测试文件
    位置 = {
        名称: [评分.astype(bool) for 评分 in 矩阵]
        for 名称, 矩阵 in (("训练", 训练), ("测试", 测试))
    }
    对齐 = {
        名称: [int((各路[0] != 该路).nnz) for 该路 in 各路]
        for 名称, 各路 in 位置.items()
    }
    训练并集 = 位置["训练"][0].copy()
    测试并集 = 位置["测试"][0].copy()
    for 训练路, 测试路 in zip(位置["训练"][1:], 位置["测试"][1:]):
        训练并集 = 训练并集.maximum(训练路)
        测试并集 = 测试并集.maximum(测试路)
    交集 = int(训练并集.multiply(测试并集).nnz)
    总评条数 = int(训练[0].nnz + 测试[0].nnz)
    五项评分数 = int(sum(评分.nnz for 评分 in (*训练, *测试)))

    if 交集:
        raise ValueError(f"训练与测试在维度并集上有 {交集} 个重叠用户电影对")
    if any(对齐["训练"]) or any(对齐["测试"]):
        raise ValueError(f"作者 YM 划分的各维度位置未与总评对齐：{对齐}")
    if (总评条数, 五项评分数) != (46239, 231195):
        raise ValueError("评分总数与论文表 1 不符")
    审计 = {
        "作者提交": 作者提交,
        "形状": list(数据形状),
        "总评条数": 总评条数,
        "五项评分数": 五项评分数,
        "跨划分交集": 交集,
        "位置与总评不一致数": 对齐,
        "测试已观测总评中位数": float(np.median(测试[0].data)),
        "文件": 文件记录,
    }
    return 训练, 测试, 审计
