"""冻结用户内留出记录，从同一份公开训练矩阵恢复拟合与验证数据。"""

from hashlib import sha256

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

验证种子 = (2026, 2027, 2028)
留出索引列 = ("用户编号", "留出电影编号")


def 矩阵摘要(矩阵):
    """摘要包含形状、CSR 行指针、列号及评分值，与 NPZ 压缩方式无关。"""
    def 每路摘要(评分):
        摘要 = sha256()
        for 数据, 类型 in ((评分.shape, "<i8"), (评分.indptr, "<i8"),
                          (评分.indices, "<i8"), (评分.data, "<f8")):
            摘要.update(np.asarray(数据, dtype=类型).tobytes())
        return 摘要.hexdigest()
    return [每路摘要(评分) for 评分 in 矩阵]


def 留出数量(历史数):
    if (历史数 < 7).any():
        raise ValueError("本协议要求每位用户有至少 7 部公开训练电影")
    return np.minimum(历史数 - 5, np.maximum(2, 历史数 // 5))


def 生成留出清单(总评, 种子):
    总评 = 总评.sorted_indices()
    数量 = 留出数量(总评.getnnz(axis=1))
    随机数 = np.random.default_rng(种子)
    电影 = [
        np.sort(随机数.choice(总评.indices[总评.indptr[用户]:总评.indptr[用户 + 1]],
                            size=条数, replace=False))
        for 用户, 条数 in enumerate(数量)
    ]
    return pd.DataFrame({
        "种子": 种子,
        "用户编号": np.repeat(np.arange(总评.shape[0]), 数量),
        "留出电影编号": np.concatenate(电影),
    })


def 恢复划分(公开训练, 清单):
    """五路使用同一批位置，校验可逆、互斥和留出数。"""
    用户, 电影 = (清单[列].to_numpy(dtype=int) for 列 in 留出索引列)
    形状 = 公开训练[0].shape
    if ((用户 < 0) | (用户 >= 形状[0]) | (电影 < 0) | (电影 >= 形状[1])).any():
        raise ValueError("留出清单含越界编号")
    位置 = csr_matrix((np.ones(len(用户), dtype=bool), (用户, 电影)), shape=形状)
    if 位置.nnz != len(清单):
        raise ValueError("留出清单含有重复用户电影对")
    np.testing.assert_array_equal(位置.getnnz(axis=1), 留出数量(公开训练[0].getnnz(axis=1)))

    拟合, 验证 = [], []
    for 原始 in 公开训练:
        留出评分 = 原始.multiply(位置).tocsr()
        留出评分.eliminate_zeros()
        拟合评分 = (原始 - 留出评分).tocsr()
        拟合评分.eliminate_zeros()
        for 评分 in (留出评分, 拟合评分):
            评分.sort_indices()
        if 留出评分.nnz != 位置.nnz or (留出评分.astype(bool) != 位置).nnz:
            raise ValueError("至少一路评分在留出位置缺失")
        if 拟合评分.multiply(位置).nnz or (拟合评分 + 留出评分 != 原始).nnz:
            raise ValueError("拟合与验证评分重叠或无法还原")
        拟合.append(拟合评分)
        验证.append(留出评分)
    if any((评分.astype(bool) != 拟合[0].astype(bool)).nnz for 评分 in 拟合[1:]):
        raise ValueError("拟合评分的五路观测位置没有对齐")
    return tuple(拟合), tuple(验证)


def 创建或载入划分(公开训练, 目录, 种子):
    目录.mkdir(parents=True, exist_ok=True)
    文件 = 目录 / "留出清单.csv"
    预期 = 生成留出清单(公开训练[0], 种子)
    if 文件.exists():
        清单 = pd.read_csv(文件)
        np.testing.assert_array_equal(预期.to_numpy(), 清单[预期.columns].to_numpy())
    else:
        预期.to_csv(文件, index=False, encoding="utf-8-sig")
        清单 = 预期
    拟合, 验证 = 恢复划分(公开训练, 清单)
    return 拟合, 验证, 文件
