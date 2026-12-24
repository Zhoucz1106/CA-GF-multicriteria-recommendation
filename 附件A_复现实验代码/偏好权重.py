import numpy as np

平滑参数 = 10


def 行归一化(矩阵):
    行和 = 矩阵.sum(axis=1, keepdims=True)
    归一结果 = np.zeros_like(矩阵, dtype=np.result_type(矩阵.dtype, np.float32))
    return np.divide(矩阵, 行和, out=归一结果, where=行和 != 0)


def 作者权重(训练矩阵):
    评分和 = np.column_stack([np.asarray(评分.sum(axis=1)).ravel() for 评分 in 训练矩阵])
    基础比例 = 行归一化(评分和)
    权重 = 基础比例 @ 行归一化(基础比例.T @ 基础比例)
    # 若未来输入有零历史用户，令其回退为等权。作者 YM 没有这种用户。
    权重[评分和.sum(axis=1) == 0] = 1 / 权重.shape[1]
    return 权重


def 分项正相关(训练矩阵):
    """只在同一用户同时具有总评和该分项的电影上计算 Pearson r。"""
    分数 = np.stack([评分.toarray() for 评分 in 训练矩阵])
    观测 = 分数 > 0
    完整历史数 = np.count_nonzero(观测.all(axis=0), axis=1)
    相关 = np.zeros((分数.shape[1], 分数.shape[0] - 1), dtype=np.float64)
    for 用户, 已评电影 in enumerate(观测[0]):
        for 下标 in range(1, 分数.shape[0]):
            共同电影 = 已评电影 & 观测[下标, 用户]
            if np.count_nonzero(共同电影) < 3:
                continue
            总评 = 分数[0, 用户, 共同电影]
            分项 = 分数[下标, 用户, 共同电影]
            总评 = 总评 - 总评.mean()
            分项 = 分项 - 分项.mean()
            分母 = np.linalg.norm(总评) * np.linalg.norm(分项)
            if 分母 > 0:
                系数 = np.dot(总评, 分项) / 分母
                if np.isfinite(系数):
                    相关[用户, 下标 - 1] = np.clip(系数, 0, 1)
    return 相关, 完整历史数


def 相关性权重(原权重, 相关):
    加成 = 原权重[:, 1:] * (1 + 相关)
    重新分配 = (加成.sum(axis=1) > 0) & (np.ptp(相关, axis=1) > 0)
    调整后 = 原权重.copy()
    调整后[重新分配, 1:] = (
        (1 - 原权重[重新分配, :1]) * 行归一化(加成[重新分配])
    )
    return 调整后


def 平滑权重(原权重, 调整后, 幅度):
    return 原权重 + np.asarray(幅度)[..., None] * (调整后 - 原权重)


def 实验权重(训练矩阵):
    原权重 = 作者权重(训练矩阵)
    相关, 历史数 = 分项正相关(训练矩阵)
    调整后 = 相关性权重(原权重, 相关)
    幅度 = 历史数 / (历史数 + 平滑参数)
    训练用户 = np.asarray(训练矩阵[0].getnnz(axis=1)) > 0
    固定幅度 = float(幅度[训练用户].mean())
    方法 = {
        "A": 原权重,
        "B": 调整后,
        "C": 平滑权重(原权重, 调整后, 固定幅度),
        "D": 平滑权重(原权重, 调整后, 幅度),
    }
    for 权重 in 方法.values():
        np.testing.assert_allclose(权重.sum(axis=1), 1, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(权重[:, 0], 原权重[:, 0])
        if (权重 < 0).any():
            raise ValueError("出现负的分项权重")
    return 方法, 相关, 历史数, 幅度, 固定幅度
