"""检查第二轮的数据隔离、分数公式、权重、指标和预设选型。"""

import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

from 偏好权重 import 实验权重
from 分数融合 import 候选平均名次, 候选标准化, 倒数排名融合, 核对分支顺序
from 划分验证集 import 生成留出清单, 恢复划分, 矩阵摘要
from 图过滤推荐 import 加权预测, 五路预测, 电影相似度
from 推荐评估 import 指标名, 推荐前列, 逐用户指标
from 第二轮分析 import 验证选型
from 读取评分 import 读取训练集


class 第二轮验收(unittest.TestCase):
    def test_验证入口只读训练矩阵(self):
        原始读取 = sparse.load_npz
        with patch("读取评分.sparse.load_npz", wraps=原始读取) as 读取:
            训练, 文件 = 读取训练集()
        self.assertEqual(len(训练), 5)
        self.assertEqual(len(文件), 5)
        self.assertEqual([c.args[0].name for c in 读取.call_args_list],
                         [f"YM_tr_{c}.npz" for c in range(5)])

    def test_五路同步留出且调整验证评分不影响拟合(self):
        总评 = np.zeros((2, 16))
        总评[0, :7] = [3, 4, 5, 2, 3, 4, 1]
        总评[1, 4:] = [5, 4, 3, 2, 1, 4, 5, 1, 3, 3, 4, 2]
        公开 = tuple(sparse.csr_matrix(总评) for _ in range(5))
        清单 = 生成留出清单(公开[0], 2026)
        np.testing.assert_array_equal(清单.groupby("用户编号").size(), [2, 2])
        拟合, 验证 = 恢复划分(公开, 清单)
        np.testing.assert_array_equal(拟合[0].getnnz(axis=1), [5, 10])
        改后公开 = tuple((评分 + 留出).tocsr() for 评分, 留出 in zip(公开, 验证, strict=True))
        改后拟合, 改后验证 = 恢复划分(改后公开, 清单)
        self.assertNotEqual(矩阵摘要(验证), 矩阵摘要(改后验证))
        self.assertEqual(矩阵摘要(拟合), 矩阵摘要(改后拟合))
        np.testing.assert_array_equal(电影相似度(拟合), 电影相似度(改后拟合))
        np.testing.assert_array_equal(五路预测(拟合), 五路预测(改后拟合))
        for 方法 in "ABCD":
            np.testing.assert_array_equal(实验权重(拟合)[0][方法], 实验权重(改后拟合)[0][方法])

    def test_候选排除和标准化手算(self):
        候选 = np.array([[True, True, True, False], [True, True, True, False]])
        分数 = np.array([[1., 2., 3., -2.], [7., 7., 7., 888.]])
        标准, 尺度 = 候选标准化(分数, 候选)
        np.testing.assert_allclose(标准, [[-np.sqrt(1.5), 0, np.sqrt(1.5), 0], [0, 0, 0, 0]])
        np.testing.assert_allclose(尺度, [np.sqrt(2 / 3), 0])
        核对分支顺序(分数, 标准, 候选, 尺度)
        改分 = 分数.copy()
        改分[:, 3] = np.inf
        np.testing.assert_array_equal(候选标准化(改分, 候选)[0], 标准)
        np.testing.assert_array_equal(候选平均名次(改分, 候选), 候选平均名次(分数, 候选))
        np.testing.assert_array_equal(推荐前列(分数, ~候选, k=3), 推荐前列(改分, ~候选, k=3))
        with self.assertRaises(ValueError):
            候选标准化(改分, np.ones_like(候选))

    def test_尺度不变性与近恒定阈值(self):
        候选 = np.array([[True, True, True, False], [True, True, True, True]])
        分数 = np.array([[1., 2., 2., -7.], [9., 9., 5., 5.]])
        放缩 = np.where(候选, 100 * 分数 + 7, 分数)
        np.testing.assert_allclose(候选标准化(分数, 候选)[0], 候选标准化(放缩, 候选)[0])
        np.testing.assert_array_equal(候选平均名次(分数, 候选), 候选平均名次(放缩, 候选))
        近常量 = np.array([[1., 1. + 1e-13, 1., 1.]])
        np.testing.assert_array_equal(候选标准化(近常量, 候选[:1])[0], 0)
        self.assertGreater(倒数排名融合(近常量[None, :, :], 候选[:1], np.ones((1, 1)))[0, 1], 0)

    def test_平均名次及最终并列规则(self):
        候选 = np.array([[True, True, True], [True, True, True]])
        分数 = np.array([[9., 9., 5.], [1., 1., 1.]])
        np.testing.assert_array_equal(候选平均名次(分数, 候选), [[1.5, 1.5, 3], [2, 2, 2]])
        融合 = 倒数排名融合(分数[None, :, :], 候选, np.ones((2, 1)))
        np.testing.assert_allclose(融合, [[1 / 61.5, 1 / 61.5, 1 / 63], [0, 0, 0]])
        np.testing.assert_array_equal(推荐前列(融合, ~候选, k=3), [[0, 1, 2], [0, 1, 2]])

    def test_四种权重与相关性回退(self):
        矩阵 = sparse.csr_matrix(np.tile(np.arange(1, 6), (2, 1)))
        方法, 相关, *_ = 实验权重((矩阵,) * 5)
        标准 = np.arange(5 * 2 * 12).reshape(5, 2, 12).astype(float)
        基准 = 推荐前列(加权预测(标准, 方法["A"]), np.zeros((2, 12), dtype=bool))
        np.testing.assert_allclose(相关, 1)
        for 权重 in 方法.values():
            self.assertTrue((权重 >= 0).all())
            np.testing.assert_allclose(权重.sum(axis=1), 1)
            np.testing.assert_array_equal(np.asarray(权重), 方法["A"])
            np.testing.assert_array_equal(推荐前列(加权预测(标准, 权重), np.zeros((2, 12), bool)), 基准)

    def test_第二名折扣(self):
        正例 = np.zeros((1, 10), bool)
        正例[0, 1] = True
        指标 = 逐用户指标(np.arange(10)[None, :], 正例)
        self.assertEqual(指标["Recall@10"][0], 1)
        self.assertAlmostEqual(指标["NDCG@10"][0], 1 / np.log2(3))

    def test_选型门槛和并列规则(self):
        模拟 = {
            种子: {
                方法: dict(zip(指标名, [0.1, 召回, 0.1, 排序], strict=True))
                for 方法, 排序, 召回 in (
                    ("A", 0.1, 0.2), ("E", 0.101, 0.21), ("H", 0.1010003, 0.21),
                    ("F", 0.11, 0.1999999), ("G0", 0.12 if 种子 == 2026 else 0.099, 0.2),
                    ("G", 0.09, 0.24),
                )
            }
            for 种子 in (2026, 2027, 2028)
        }
        选中, 表, *_ = 验证选型(模拟)
        self.assertEqual(选中, "E")
        self.assertEqual(表.loc[表["达标"], "方法"].tolist(), ["E", "H"])
        for 折 in 模拟.values():
            折["E"]["Recall@10"] = 0.19
            折["H"]["Recall@10"] = 0.19
        self.assertEqual(验证选型(模拟)[0], "A")


if __name__ == "__main__":
    unittest.main(verbosity=2)
