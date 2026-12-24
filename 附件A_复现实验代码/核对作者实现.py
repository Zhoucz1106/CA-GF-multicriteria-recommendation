"""可选交叉核验。调用固定提交的未修改 PyTorch 工具函数。"""

from importlib.util import module_from_spec, spec_from_file_location

import numpy as np

from 读取评分 import 作者目录


def 对照Notebook(训练, 测试总评, 五路分数, 原权重, 项目推荐, 项目指标):
    import torch

    spec = spec_from_file_location("cagf_upstream_utils", 作者目录 / "utils_torch.py")
    作者 = module_from_spec(spec)
    spec.loader.exec_module(作者)
    # 原函数用 device == 'cpu' 选择运算。torch.device('cpu') 仍在 CPU 上分配，
    # 同时让 inference_3 按 Notebook CUDA 运行时使用的公式执行。
    设备 = torch.device("cpu")
    用户数, 电影数 = 训练[0].shape
    with torch.no_grad():
        张量 = [作者.csr2torch(评分).to(设备) for 评分 in 训练]
        评分和 = torch.column_stack([评分.sum(axis=1).to_dense() for 评分 in 张量])
        基础比例 = 作者.normalize_sparse_adjacency_matrix_row(评分和, -1)
        参考权重 = 基础比例 @ 作者.normalize_sparse_adjacency_matrix_row(基础比例.T @ 基础比例, -1)
        图 = 作者.graph_construction(张量, 5, 设备, version=2)
        归一图 = 作者.normalize_sparse_adjacency_matrix(图, 0.5)
        相似度 = 归一图.T @ 归一图
        图 = 图.to_dense()
        指数 = {0: 1, 1: 1.05, 2: 1.8, 3: 1}
        滤波编号 = (2, 1, 1, 2, 0)
        参考预测 = [
            作者.inference_3(图, 相似度, 指数, 下标, 用户数, 类型, 设备)
            for 下标, 类型 in enumerate(滤波编号)
        ]
        预测差 = [
            float(np.max(np.abs(现有 - 参考.numpy())))
            for 现有, 参考 in zip(五路分数, 参考预测, strict=True)
        ]
        for 现有, 参考 in zip(五路分数, 参考预测, strict=True):
            np.testing.assert_allclose(现有, 参考.numpy(), atol=2e-6, rtol=3e-5)
        np.testing.assert_allclose(原权重, 参考权重.numpy(), atol=2e-7, rtol=0)

        真值 = (作者.csr2torch(测试总评).to_dense() >= 3).to(torch.float32)
        参考融合 = {
            "A": sum(评分 * 参考权重[:, c, None] for c, 评分 in enumerate(参考预测)),
            "CA-GF-p": sum(参考预测),
        }
        例程指标 = {}
        参考排名指标 = {}
        推荐名单不同用户 = {}
        for 方法, 参考融合分数 in 参考融合.items():
            例程指标[方法] = {}
            参考排名指标[方法] = {}
            屏蔽分数 = 参考融合分数 - 99999 * 图[:用户数]
            for k in (5, 10):
                作者选择, 作者排名 = 作者.top_k(屏蔽分数, k, 设备)
                _, 理想排名 = 作者.top_k(真值, k, 设备)
                项目排名 = torch.as_tensor(项目推荐[方法][:, :k])
                项目选择 = torch.zeros((用户数, 电影数)).scatter_(1, 项目排名, 1.0)
                for 记录, 选择, 排名 in (
                    (例程指标, 项目选择, 项目排名),
                    (参考排名指标, 作者选择, 作者排名),
                ):
                    记录[方法][f"Recall@{k}"] = float(作者.recall_k(选择, 真值, k, 设备))
                    记录[方法][f"NDCG@{k}"] = float(作者.ndcg_k(排名, 理想排名, 真值, 设备))
                if k == 10:
                    推荐名单不同用户[方法] = int((项目排名 != 作者排名).any(dim=1).sum())
            for 名称, 数值 in 例程指标[方法].items():
                np.testing.assert_allclose(项目指标[方法][名称], 数值, atol=1e-7, rtol=0)

    return {
        "PyTorch": str(torch.__version__),
        "装置": str(设备),
        "五路最大绝对误差": 预测差,
        "原权重最大绝对误差": float(np.max(np.abs(原权重 - 参考权重.numpy()))),
        "项目排名交给作者原评估函数": 例程指标,
        "作者PyTorch重新打分和排序": 参考排名指标,
        "前十名顺序不同用户数": 推荐名单不同用户,
    }
