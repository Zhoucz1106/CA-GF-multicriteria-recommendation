import unittest

import numpy as np
from scipy.sparse import csr_matrix

from 偏好权重 import 作者权重, 分项正相关, 平滑权重, 相关性权重
from 图过滤推荐 import 加权预测, 多项式过滤, 电影相似度
from 推荐评估 import 推荐前列, 逐用户指标


class 实现验收(unittest.TestCase):
    def test_手算归一化相似度和零度(self):
        评分 = csr_matrix([[1, 1, 0], [0, 2, 0], [0, 0, 0]])
        交叉项 = 1 / (2 * np.sqrt(3))
        预期 = [[0.5, 交叉项, 0], [交叉项, 5 / 6, 0], [0, 0, 0]]
        np.testing.assert_allclose(电影相似度([评分]), 预期, atol=1e-7)

    def test_逐元素幂与矩阵平方(self):
        相似度 = np.array([[1, 2], [2, 3]], dtype=float)
        强化 = np.array([[1, 4], [4, 9]])
        平方 = np.array([[17, 40], [40, 97]])
        np.testing.assert_array_equal(多项式过滤(相似度, 2, "线性"), 强化)
        np.testing.assert_array_equal(多项式过滤(相似度, 2, "平方"), 平方)
        np.testing.assert_array_equal(多项式过滤(相似度, 2, "二倍减平方"), 2 * 强化 - 平方)

    def test_评分常量负相关与共同评分不足(self):
        数据 = [
            [[1, 2, 4, 5, 0], [2, 4, 0, 0, 0], [3, 3, 3, 0, 0]],
            [[1, 2, 4, 5, 5], [1, 5, 4, 0, 0], [1, 2, 3, 0, 0]],
            [[5, 4, 2, 1, 0], [0, 0, 0, 0, 0], [5, 2, 1, 0, 0]],
            [[0, 2, 0, 5, 2], [0, 0, 0, 0, 0], [5, 4, 3, 0, 0]],
            [[5, 5, 5, 5, 0], [0, 0, 0, 0, 0], [5, 2, 1, 0, 0]],
        ]
        训练 = [csr_matrix(评分, dtype=float) for 评分 in 数据]
        相关, 历史数 = 分项正相关(训练)
        np.testing.assert_allclose(相关, [[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        np.testing.assert_array_equal(历史数, [2, 0, 3])

    def test_等权回退与平滑不动总评(self):
        训练 = [csr_matrix([[1., 0], [0, 0]])] * 5
        原始 = 作者权重(训练)
        np.testing.assert_allclose(原始, 0.2)
        调整 = 相关性权重(原始, np.array([[1., 0, 0, 0], [0.8, 0.8, 0.8, 0.8]]))
        np.testing.assert_allclose(调整[0], [0.2, 0.32, 0.16, 0.16, 0.16])
        np.testing.assert_array_equal(调整[1], 原始[1])
        np.testing.assert_array_equal(平滑权重(原始, 调整, 0), 原始)
        混合 = 平滑权重(原始, 调整, np.array([1 / 3, 0]))
        np.testing.assert_allclose(混合.sum(axis=1), 1)
        np.testing.assert_array_equal(混合[:, 0], 原始[:, 0])
        np.testing.assert_array_equal(混合[1], 原始[1])

    def test_推荐并列与作者折扣(self):
        分数 = np.ones((2, 12))
        已评 = np.zeros_like(分数, dtype=bool)
        已评[:, 0] = True
        推荐 = 推荐前列(分数, 已评)
        np.testing.assert_array_equal(推荐[0], np.arange(1, 11))
        正例 = np.zeros_like(已评)
        正例[0, [2, 11]] = True
        标准 = 逐用户指标(推荐, 正例)
        作者 = 逐用户指标(推荐, 正例, 作者折扣=True)
        self.assertEqual(标准["Recall@10"][0], 0.5)
        self.assertAlmostEqual(标准["NDCG@10"][0], (1 / np.log2(3)) / (1 + 1 / np.log2(3)))
        self.assertEqual(作者["NDCG@10"][0], 0.5)
        self.assertTrue(np.isnan(标准["NDCG@10"][1]))

    def test_关闭改进可原样恢复排序(self):
        分数 = np.arange(5 * 2 * 15, dtype=np.float32).reshape(5, 2, 15)
        权重 = np.full((2, 5), 0.2)
        调整 = 相关性权重(权重, np.array([[1, 0, 0, 0], [0, 0, 1, 0]]))
        掩码 = np.zeros((2, 15), dtype=bool)
        原推荐 = 推荐前列(加权预测(分数, 权重), 掩码)
        恢复 = 推荐前列(加权预测(分数, 平滑权重(权重, 调整, 0)), 掩码)
        np.testing.assert_array_equal(恢复, 原推荐)


if __name__ == "__main__":
    unittest.main(verbosity=2)
