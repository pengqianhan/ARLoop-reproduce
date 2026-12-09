# ARLoop (`arXiv:2611.05234v1`) 实验复现清单与待办（TODO）

> **论文**：*ARLoop: Fully-Open Pre-trained Looped Transformers with Attention Residuals* (`arXiv:2611.05234v1`)
> **当前算力状态**：Colab Pro 已消耗 `217.81 CU`，剩余 **`6.88 CU`**，当前活跃云实例 `0`。
> **已有报告**：
> - 完整实验数据报告：[results/arloop_colab_reproduction_report.html](results/arloop_colab_reproduction_report.html)
> - 论文原文 × 复现对照精读：[results/arloop_paper_deep_dive.html](results/arloop_paper_deep_dive.html)
> - Tier 1 机理与工程复现记录：[results/tier1_experiments/README.md](results/tier1_experiments/README.md)
> - 方案 A（Fig. 10 外推 + Qwen3.5-2B 复测）记录：[results/plan_a_experiments/README.md](results/plan_a_experiments/README.md)

---

## 一、全论文实验全景状态总览

| 论文编号 | 实验内容 | 当前状态 | 备注 / 已有产出 |
| :--- | :--- | :---: | :--- |
| **Fig. 1 & Table 3** | 官方大尺度 3 模型（`ARLoop-1.2B`, `ARLoop-0.6B`, `PreNormLoop-0.6B`）8 项核心基准评测 | **已完成** | 宏平均误差 ≤ `0.45%`（`PreNormLoop-0.6B` 误差 `-0.01%`），见 `results/reproduce_arloop_*` |
| **Fig. 7 (演化验证)** | `ARLoop-1.2B` 500B 三阶段课程学习 6 个公开 checkpoint 演化轨迹（PPL + GSM8K/WG/OBQA） | **已完成** | 成功捕捉 Stage 3 GSM8K CoT `+37.15%` 涌现相变，见 `results/priority3_dynamics/` |
| **Table 1 & 2 & 8** | `140M` 受控预训练消融（`R=2`, `Full` vs `PreNorm` @ 2.8B; `SW` @ 1.34B） | **部分完成** | 验证 `Full` 21/21 胜 `PreNorm` 及 `R=2` 处 `Full` 略胜 `SW`；**未跑满 7B tokens、未覆盖 `R=3,4` 与其他基线** |
| **Fig. 3 & Fig. 5** | 深度注意力权重热力图 & 跨循环表示余弦相似度诊断 | **已完成** | `ARLoop-0.6B/1.2B` 跨循环同位块余弦达 `0.78–0.91`，见 `results/tier1_experiments/depth_attention_diagnostics.json` |
| **Fig. 4 & Fig. 8 & Fig. 9** | 因果层效应分析（Causal Layer Effect on 50 MATH & 50 MBPP examples） | **已完成** | MATH Loop 3 因果贡献 `24.54% vs 10.62%`（**2.31×**），见 `results/tier1_experiments/causal_layer_effect.json` |
| **Table 4** | 单卡训练峰值显存与吞吐量开销对比（`140M` / `370M`, `R=4`） | **已完成** | 单卡 L4 实测 `ARLoop_sw` 快于 `Full` `+1.9~2.9%` 且 FLA 融合省显存 `1.0–1.4 GiB`，见 `results/tier1_experiments/table4_profiling.json` |
| **Table 7** | Appendix A.1：移除 Value Residuals 的稳定性消融（`SandwichNorm` 坍塌验证） | **未复现** | 中等算力（`140M` 受控训练） |
| **Table 9 & Fig. 6** | Appendix B.1：等效深度非循环 24 层 Transformer 对比（`W=3` 退化 `+3.13` PPL 机理） | **未复现** | 中等算力（`140M` 等效深度非循环训练） |
| **Table 10** | Appendix B.2：残差块大小 `S` 消融（`140M`, `Full`） | **未复现** | 中等算力（`140M` 多组训练） |
| **Table 11** | Appendix B.2：滑动窗口大小 `W` 消融（`140M`, `S=6`, `W ∈ {1..5, Full}`） | **未复现** | 中等算力（`140M` 多组训练） |
| **Table 15 & Fig. 10** | Appendix E / D.2：固定循环 vs. 动态泊松循环训练 & 推理期外推 `R=1..6` | **部分完成** | 已完成官方 `0.6B/1.2B/PreNorm` 推理期 `R=1..6` 截断与外推（见 `results/plan_a_experiments/`）；动态泊松训练待补 |
| **Table 1, 2, 8, 9, 15 (370M)** | `370M` 规模全套受控预训练（15B tokens / 模型） | **未复现** | 高算力需求（单模型 > 300 CU） |
| **Table 3 (从零预训练)** | `0.6B`（300B tokens）与 `1.2B`（500B tokens）从零预训练 | **未复现** | 超高算力需求（需多卡 H100 集群） |

> 注：Table 5、6、12、13、14 与 Fig. 2、Fig. 7（配方图）为架构/超参/数据配比与评测协议说明，不含独立待复现实验。

---

## 二、未复现实验详细待办（按算力与优先级分级）

### Tier 1：低算力 / 零预训练实验（核心 3 项已于 2026-12-08 完成，仅消耗 `1.34 CU`，剩余 `13.41 CU`）

- [x] **1. 因果层效应分析（Fig. 4, Fig. 8, Fig. 9）** — **已完成**（`results/tier1_experiments/causal_layer_effect.json`）
  - **实测结果**：50 MATH 上 `ARLoop-0.6B` 各循环层贡献占比 `[44.12%, 31.34%, 24.54%]` vs `PreNormLoop-0.6B` `[63.16%, 26.22%, 10.62%]`（Loop 3 达基线 **2.31×**）；50 MBPP 上 `[43.75%, 30.64%, 25.61%]` vs `[55.77%, 29.23%, 15.00%]`（Loop 3 达基线 **1.71×**）。

- [x] **2. 深度注意力权重分布与跨循环余弦相似度诊断（Fig. 3 & Fig. 5）** — **已完成**（`results/tier1_experiments/depth_attention_diagnostics.json`）
  - **实测结果**：16,384 FineWeb-Edu tokens 上，`ARLoop-0.6B` 与 `ARLoop-1.2B` 跨循环同位块余弦相似度高达 **`0.84–0.91`** / **`0.78–0.85`**（而同循环相邻块仅 `0.12–0.29`），最终子层 `91.8–91.9%` 权重集中于 `Loop 3, Block 2`。

- [x] **3. 训练显存与吞吐量基准测试（Table 4）** — **已完成**（`results/tier1_experiments/table4_profiling.json`）
  - **实测结果**：单卡 L4 (`R=4, seq_len=2048, BF16`) 下，FLA 融合算子使 `ARLoop_full / sw` 较 eager `PreNorm` 节省 `1.00–1.42 GiB` 显存，且 `ARLoop_sw` 吞吐稳定领先 `ARLoop_full` `+1.9%`（140M）与 `+2.9%`（370M）。

- [ ] **4. 补齐已有 `140m_arloop_full_r2_2p8b` 的 10 项零样本下游评测（补全 Table 8 对照）**
  - **目标**：目前我们已完成 `140m_prenorm_r2_2p8b`（`39.77%`）与 `140m_arloop_sw_r2_1p34b`（`38.34%`）的 `arloop_controlled` 10 任务零样本评测，若在 GCS `gs://arloop-pengqianhan` 中已有 `140m_arloop_full_r2_2p8b` checkpoint，可补跑其 10 任务零样本分数以凑齐 140M 三路下游完整对比。
  - **预计开销**：Colab L4 约 **1–1.5 CU**。

- [x] **5. Table 3 外部开源基线模型同环境复测（`Qwen/Qwen3.5-2B-Base` 已完成）**
  - **实测结果**：在 100% 相同 vLLM + lm-eval + EvalPlus 流水线下完成论文头号对手 `Qwen/Qwen3.5-2B-Base` 全部 8 项基准评测：宏平均 **`50.96%`** vs 论文 `50.60%`（HumanEval `32.90%` 零误差匹配），独立证实 `ARLoop-1.2B`（`53.10%`）净胜 **`+2.14%`**（见 `results/plan_a_experiments/`）。
  - *其余外部模型（`Huginn-3.5B`、`Ouro-1.4B` 等）按需可选。*

---

### Tier 2：中等算力消融实验（`140M` 规模受控预训练，需补充算力或本地多卡）

- [ ] **6. `140M` 多循环数（`R=2, 3, 4`）满 7B Tokens 完整矩阵（Table 1, Table 2, Table 8）**
  - **待补项**：
    - 将 `R=2` 的 `PreNormLoop`、`ARLoop_full`、`ARLoop_sw` 从 `2.8B / 1.34B` 续训或重训至论文标准的 **7B tokens**（26,700 steps）。
    - 新增 **`R=3` 与 `R=4`** 下的 `PreNormLoop`、`ARLoop_full`、`ARLoop_sw`，验证论文关键转折点：**`R=2` 时 Full 略胜，但 `R=3, 4` 时 `ARLoop_sw` 反超 `ARLoop_full`**。
  - **预计开销**：单次 `140M` 7B tokens 在单卡 A100 上约需 **~60–75 CU**（9 组完整矩阵约 550–650 CU）。

- [ ] **7. 循环架构其他残差基线对比（Table 1）**
  - **目标**：在 `140M`（`R=2, 3, 4`）下复现 `SandwichNormLoop`、`PostNormLoop`、`HyperConnections`、`mHC` 以及 `ARLoop` 变体（如无 gating / 不同初始化等），完整复现 Table 1 排行榜。

- [ ] **8. 等效深度非循环 Transformer 对比（Table 9 & Fig. 6, Appendix B.1）**
  - **目标**：训练 24 层非循环模型（匹配 `140M, R=4` 的等效深度）：`Non-Recurrent Standard`、`Non-Recurrent AttnRes_full`、`Non-Recurrent AttnRes_sw (W=3)`，复现论文最反直觉的机制实验——**`W=3` 滑动窗口在非循环模型上使 PPL 恶化 `+3.13`（`13.65 → 16.78`），而在循环模型上反而提升**，并绘制非循环 24 层的残差块余弦相似度图（Fig. 6）。

- [ ] **9. 无 Value Residuals 稳定性消融（Table 7, Appendix A.1）**
  - **目标**：在 `140M` 受控配置下关闭 Value Residuals，对比 `PreNormLoop`、`SandwichNormLoop`、`ARLoop_full`、`ARLoop_sw`，复现 `SandwichNormLoop` 在去掉 Value Residuals 后训练发散/坍塌的现象。

- [ ] **10. 残差块大小 `S` 与滑动窗口大小 `W` 超参扫描（Table 10 & Table 11, Appendix B.2）**
  - **目标**：
    - Table 10：在 `140M`（`R=2, 3, 4`）`ARLoop_full` 上扫描块大小 `S`（不同每循环分块数）。
    - Table 11：在 `140M`（`S=6`）`ARLoop_sw` 上扫描窗口大小 `W ∈ {1, 2, 3, 4, 5, Full}`，验证 `W=3` 的拐点最优性。

- [ ] **11. 固定循环 vs. 动态泊松循环 & 推理期外推测试（Table 15 & Fig. 10, Appendix E）**
  - **目标**：在 `140M` 上训练动态泊松循环模型（mean=4, clamped `[1, 4]`），验证固定 `R=4` 优于动态循环；并在同一训练完成的 checkpoint 上测试推理期循环数 $R \in \{1, 2, 3, 4, 5, 6, 7, 8\}$，复现超过训练深度后的 PPL 平台期（Fig. 10）。

---

### Tier 3：高算力全量复现（需多卡 H100 / A100 集群）

- [ ] **12. `370M` 规模全套受控预训练与消融（Table 1, 2, 8, 9, 15 & Fig. 5b/c）**
  - **规格**：15B tokens / 模型，覆盖 `R ∈ {2, 3, 4}` 及 `PreNormLoop` / `SandwichNormLoop` / `HyperConnections` / `mHC` / `ARLoop_full` / `ARLoop_sw` / 动态泊松循环 / 等效深度非循环对照。
  - **算力门槛**：单模型在单卡 A100 约 > 300 CU，建议在 8×A100/H100 节点上执行。

- [ ] **13. 大尺度三阶段从零预训练（Table 3 & Fig. 7 & Table 12/14）**
  - **规格**：
    - `ARLoop-0.6B` & `PreNormLoop-0.6B`：300B tokens（Stage 1/2/3 三阶段课程学习）。
    - `ARLoop-1.2B`：500B tokens（Stage 1/2/3 三阶段课程学习）。
  - **算力门槛**：`1.2B` 500B tokens 约需 $3.6 \times 10^{21}$ FLOPs（论文级多节点 H100 集群训练）。

---

## 三、建议下一步执行顺序（基于当前剩余 `14.75 CU`）

若打算继续把剩余 `14.75 CU` 用在最高性价比的论文实验上，推荐按以下顺序执行（全部属于 **Tier 1**，无需重新预训练）：

1. **Fig. 4 / Fig. 8 / Fig. 9（Causal Layer Effect on 50 MATH + 50 MBPP）**——最能直接补全论文“为什么 ARLoop 在推理和代码上赢 PreNormLoop”的机理解释（~2–3 CU）。
2. **Fig. 3（深度注意力权重 & 跨循环相似度诊断）**——直接用已有 `140m_arloop_full_r2_2p8b` + 官方 `0.6B/1.2B` 出图（< 1 CU）。
3. **Table 4（单卡显存与吞吐量实测）**——补齐工程代价实测数据（~1–2 CU）。
4. **补跑 `140m_arloop_full_r2_2p8b` 10 项零样本评测**——凑齐 140M 三路下游表格（~1.5 CU）。

上述 4 项总计仅需约 **6–8 CU**，完全在当前剩余 `14.75 CU` 预算内，完成后即可覆盖论文**所有推理/诊断/工程评测维度**的复现。
