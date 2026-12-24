"""复现作者 Notebook 的 Yahoo!Movie 图和五路 CPU 预测。"""

from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy import sparse

# 下标顺序固定为作者 Notebook 的顺序。
过滤配置 = ((1.8, "平方"), (1.05, "二倍减平方"), (1.05, "二倍减平方"),
            (1.8, "平方"), (1.0, "线性"))


def 逆平方根(度):
    结果 = np.zeros_like(度)
    np.divide(1, np.sqrt(度), out=结果, where=度 > 0)
    return 结果


def 电影相似度(训练矩阵):
    扩展图 = sparse.vstack(训练矩阵, format="csr", dtype=np.float32)
    行系数 = 逆平方根(np.asarray(扩展图.sum(axis=1)).ravel())
    列系数 = 逆平方根(np.asarray(扩展图.sum(axis=0)).ravel())
    归一图 = 扩展图.multiply(行系数[:, None]).multiply(列系数).tocsr()
    return (归一图.T @ 归一图).toarray()


def 多项式过滤(相似度, 指数, 类型):
    强化图 = np.power(相似度, 指数)
    if 类型 == "线性":
        return 强化图
    平方 = 强化图 @ 强化图
    if 类型 == "平方":
        return 平方
    if 类型 == "二倍减平方":
        return 2 * 强化图 - 平方
    raise ValueError(f"未知的过滤类型：{类型}")


def 五路预测(训练矩阵):
    相似度 = 电影相似度(训练矩阵)
    分数 = np.empty((len(过滤配置), *训练矩阵[0].shape), dtype=np.float32)
    for 指数, 类型 in dict.fromkeys(过滤配置):
        滤波器 = 多项式过滤(相似度, 指数, 类型)
        for 下标, 配置 in enumerate(过滤配置):
            if 配置 == (指数, 类型):
                分数[下标] = 训练矩阵[下标].astype(np.float32) @ 滤波器
    if not np.isfinite(分数).all():
        raise ValueError("五路预测含有非有限值")
    return 分数


def 共享预测缓存(训练矩阵, 训练摘要, 缓存目录, 重算=False):
    """同一运行中的各方法共享此数组。跨运行按训练文件和实现版本复用。"""
    实现摘要 = sha256(Path(__file__).read_bytes()).hexdigest()
    缓存键 = sha256("|".join([实现摘要, *训练摘要]).encode()).hexdigest()
    缓存目录.mkdir(parents=True, exist_ok=True)
    文件 = 缓存目录 / f"五路预测-{缓存键[:16]}.npy"
    if 文件.exists() and not 重算:
        try:
            分数 = np.load(文件, mmap_mode="r", allow_pickle=False)
            if 分数.shape == (len(过滤配置), *训练矩阵[0].shape) and 分数.dtype == np.float32:
                if np.isfinite(分数).all():
                    return 分数, 文件, True
        except (ValueError, OSError, EOFError):
            pass
    分数 = 五路预测(训练矩阵)
    with NamedTemporaryFile(dir=缓存目录, suffix=".npy", delete=False) as 临时文件:
        临时路径 = Path(临时文件.name)
        try:
            np.save(临时文件, 分数, allow_pickle=False)
            临时文件.close()
            临时路径.replace(文件)
        finally:
            临时路径.unlink(missing_ok=True)
    return 分数, 文件, False


def 加权预测(五路分数, 权重):
    """聚合使用 float64，使微小的加权差异不被额外舍入。"""
    总分 = np.zeros(五路分数.shape[1:], dtype=np.float64)
    for 分数, 该路权重 in zip(五路分数, 权重.T, strict=True):
        总分 += 分数 * 该路权重[:, None]
    return 总分
