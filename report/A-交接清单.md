# A → B 交接清单（2026-12-03）

> 成员 A（EDA / 数据质量 / Dummy / LR）交给 B 的汇总，供 B 做模型对比与最终整合。
> 所有数字与 `results/scores_*.csv`、`notebooks/03_Logistic_Regression.ipynb` 一致。

---

## 1. EDA 最终结论

- **类别不平衡**：`No` 73,5 %（5 174）／ `Yes` 26,5 %（1 869），轻度不平衡 → 不能只看 accuracy。
- **强关联 churn 的因素**：
  - 合约「按月」churn 42,7 %（1 年 11,3 %、2 年 2,8 %）
  - 光纤 41,9 %（DSL 19,0 %、无网 7,4 %）
  - 电子支票付款 45,3 %
  - 无 `OnlineSecurity`（41,8 %）、无 `TechSupport`（41,6 %）
  - 老年客户 41,7 %（vs 23,6 %）
  - churner 更低的 `tenure`（中位 10 月 vs 38）、更高的 `MonthlyCharges`（均值 74,4 vs 61,3）
  - `gender` 几乎无差异（26,9 % vs 26,2 %）
- 详细见图与文字：`notebooks/EDA_Telco_Churn.ipynb`、`report/A-法语章节.md` §2。

## 2. 数据清理建议

- `TotalCharges` 11 个空值 → 填 **0**（均为 `tenure=0` 的新客户），已在 `common.py` 的 `SimpleImputer`。
- `"No internet service"` → `"No"`（6 个服务列，信息由 `InternetService` 保留）。
- `"No phone service"` → `"No"`（`MultipleLines`，信息由 `PhoneService` 保留）。
- one-hot `drop="if_binary"` → 编码后 **26 特征**（最终以 `common.py` 为准；EDA 里 `get_dummies(drop_first=True)` 只是示意，产出 24 特征，两者不同，别混用）。
- 以上 B 已在 `common.py` V1.2 实现，A 已核对一致。

## 3. Dummy + LR 的 CV 结果

5-fold 分层 CV，主指标 F1（正类 = Yes）：

| 模型 | F1 | Recall | Precision | Accuracy | ROC-AUC |
|---|---|---|---|---|---|
| Dummy (most_frequent) | 0,000 | 0,000 | 0,000 | 0,735 | 0,500 |
| Régression logistique | 0,597 | 0,550 | 0,655 | 0,804 | 0,846 |

原始数据见 `results/scores_dummy_most_frequent.csv`、`results/scores_logistic_regression.csv`。

## 4. LR 最佳超参数

- `C = 100`（`GridSearchCV` 在 `logspace(-3, 3, 13)` 上搜索，`refit="f1"`）
- `max_iter = 1000`，其余默认（含 L2 正则）。

## 5. 依赖清单

运行时依赖（本地 Python 3.13 环境）：

| 包 | 版本 | 用途 |
|---|---|---|
| pandas | 3.0.2 | 数据读取 / 处理 |
| numpy | 2.4.4 | 数值计算（sklearn 依赖） |
| scikit-learn | 1.8.0 | Pipeline / CV / 模型 |
| matplotlib | 3.10.9 | 所有图（EDA 未用 seaborn） |
| joblib | 1.5.3 | `common.py` 的模型保存 |

- HTML 导出用 `nbconvert` 7.17.2（非 notebook 运行时依赖）。
- 本地无 `seaborn`，热力图用 matplotlib 实现。

## 6. 未解决的问题

1. **`MonthlyCharges` 共线性**：LR 系数为负（−2,42），但 EDA 双变量是正相关（74,4 vs 61,3）。已定位为共线性伪象（光纤 / 按月合同更贵）。报告整合时需统一口径为「系数 ≠ 因果」。
2. **recall 偏低（0,55）**：会漏判约 45 % 的流失客户，业务代价高。A 只报现象；是否调阈值 / 加 `class_weight` 由 B 在模型对比阶段统一决定。
3. **`drop="if_binary"` 无参考类**：`InternetService`、`Contract`、`PaymentMethod` 保留全部类别，系数需「成块」解读（A 已在法语章节 §5 说明）。
4. **测试集尚未评估**：A 全程未碰测试集，最终评估留给 C（12/10）。
5. **轻度不平衡未做重采样**：已用 `stratify` + F1 主指标应对，未做 SMOTE / `class_weight`——可作为「讨论 / 展望」点，不必强行补。
6. **EDA 示意 vs 最终管线**：EDA §8 的 `get_dummies(drop_first=True)`（24 特征）与 `common.py`（26 特征）不一致，报告与 Notebook 里需注明「最终以 `common.py` 为准」。
