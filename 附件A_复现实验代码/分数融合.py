"""在每位用户的候选集内校准分数或提取平均名次。"""

import numpy as np
from scipy.stats import rankdata

近恒定阈值 = 1e-12
倒数排名常数 = 60


def 候选标准化(分数, 候选, 阈值=近恒定阈值):
    分数 = np.asarray(分数, dtype=np.float64)
    if 分数.shape != 候选.shape or (~候选.any(axis=1)).any():
        raise ValueError("分数与候选形状不符，或存在空候选")
    无效 = 候选 & ~np.isfinite(分数)
    if 无效.any():
        用户, 电影 = np.argwhere(无效)[0]
        raise ValueError(f"候选分数含非有限值，用户 {用户}，电影 {电影}")
    均值 = np.mean(分数, axis=1, where=候选, keepdims=True)
    居中 = np.subtract(分数, 均值, out=np.zeros_like(分数), where=候选)
    标准差 = np.sqrt((居中 ** 2).sum(axis=1) / 候选.sum(axis=1))
    常量 = 标准差 <= 阈值
    标准分 = np.divide(居中, 标准差[:, None], out=np.zeros_like(分数),
                  where=候选 & ~常量[:, None])
    return 标准分, 标准差


def 候选平均名次(分数, 候选):
    # NaN 仅表示排除位置，平均名次在其余候选上计算。
    if not np.isfinite(分数[候选]).all():
        raise ValueError("候选名次输入含非有限分数")
    return rankdata(np.where(候选, -分数.astype(np.float64), np.nan),
                    axis=1, method="average", nan_policy="omit")


def 倒数排名融合(五路, 候选, 权重):
    融合 = np.zeros(候选.shape, dtype=np.float64)
    for 分数, 各人权重 in zip(五路, 权重.T, strict=True):
        名次 = 候选平均名次(分数, 候选)
        # 恒定行的所有候选共享同一个平均名次。
        非恒定 = (np.max(分数, where=候选, axis=1, initial=-np.inf)
               != np.min(分数, where=候选, axis=1, initial=np.inf))
        贡献 = np.divide(各人权重[:, None], 倒数排名常数 + 名次,
                          out=np.zeros_like(融合), where=候选 & 非恒定[:, None])
        融合 += 贡献
    return 融合


def 核对分支顺序(原分, 标准分, 候选, 标准差):
    非恒定 = 标准差 > 近恒定阈值
    a = np.where(候选[非恒定], 原分[非恒定], -np.inf)
    b = np.where(候选[非恒定], 标准分[非恒定], -np.inf)
    np.testing.assert_array_equal(np.argsort(-a, axis=1, kind="stable"),
                                  np.argsort(-b, axis=1, kind="stable"))
    if 非恒定.any():
        c = 候选[非恒定]
        np.testing.assert_allclose(np.mean(b, axis=1, where=c), 0, rtol=0, atol=1e-12)
        np.testing.assert_allclose(np.std(b, axis=1, where=c, ddof=0), 1, rtol=0, atol=1e-12)
