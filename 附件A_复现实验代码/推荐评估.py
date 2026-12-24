"""沿用作者正样本，提供作者折扣与标准折扣的逐用户指标。"""

import numpy as np

正样本阈值 = 3
截断值 = (5, 10)
指标名 = ("Recall@5", "Recall@10", "NDCG@5", "NDCG@10")


def 推荐前列(分数, 已评, k=10):
    """全量候选，屏蔽训练已评电影。同分保持电影编号升序。"""
    if not 0 < k <= 分数.shape[1]:
        raise ValueError("k 超出电影数量")
    if (np.count_nonzero(~已评, axis=1) < k).any():
        raise ValueError("至少一名用户的可推荐电影不足 k 部")
    屏蔽后 = np.where(已评, -np.inf, 分数)
    return np.argsort(-屏蔽后, axis=1, kind="stable")[:, :k].copy()


def 逐用户指标(推荐, 正样本, 作者折扣=False):
    用户行 = np.arange(推荐.shape[0])[:, None]
    命中 = 正样本[用户行, 推荐]
    正例数 = 正样本.sum(axis=1)
    有效 = 正例数 > 0
    排名 = np.arange(1, 推荐.shape[1] + 1)
    分母排名 = np.maximum(排名, 2) if 作者折扣 else 排名 + 1
    折扣 = 1 / np.log2(分母排名)
    理想前缀 = np.r_[0, np.cumsum(折扣)]
    指标 = {}
    for k in 截断值:
        召回 = np.full(len(有效), np.nan)
        归一化折损 = np.full(len(有效), np.nan)
        召回[有效] = 命中[有效, :k].sum(axis=1) / 正例数[有效]
        归一化折损[有效] = (命中[有效, :k] @ 折扣[:k]) / 理想前缀[
            np.minimum(正例数[有效], k)
        ]
        指标[f"Recall@{k}"] = 召回
        指标[f"NDCG@{k}"] = 归一化折损
    return 指标


def 汇总指标(逐人, 掩码):
    if not 掩码.any():
        raise ValueError("评估组没有测试正样本用户")
    return {名称: float(逐人[名称][掩码].mean()) for 名称 in 指标名}
