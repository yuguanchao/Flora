# Flora 多专家实验工作日志

本文件记录本项目从零开始做了什么、为什么这样做、每一步的结果和坑。
维护约定：**每次 push 前都在下面追加一条对应 commit 的记录**，写清日期、commit、改动、
验证方式和实验结论；作废的结果必须保留“已作废”标记，避免以后误引用。

仓库：`C:\Users\86157\flora\Flora`（服务器：`~/Students/yuguanchao/flora1`）

- 分支：`exp/part-experts`
- 远端：`origin = https://github.com/yuguanchao/Flora.git`（自己的 Fork）
- 上游：`upstream = cseeyangchen/Flora`（原作者仓库，未改动）
- 基线与 seed：NTU-60 xsub 48/12，raw 300 帧 × 25 关节 × 2，ZSL，seed=1 是主实验 seed。
- 大文件不入库：CLIP、Shift-GCN 权重、`data/ntu60/NTU60_CS.npz`、`skeleton_features/` 都被 `.gitignore` 忽略。

---

## 2026-12-23｜723c9cc｜第一阶段：raw 部位 mask + 两专家 pilot + 重排工具

### 目标

验证「给骨架做缺部位专家」是否可行。第一轮不铺开六种缺部位，只训练两个独立 Flora：

1. `full`：完整骨架，`mask_mode=none`；
2. `upper_only`：只保留上半身。

每个专家都是独立的 Flora（VAE/flow 结构不动），分别保存最好 epoch 的权重和逐样本逐类误差矩阵，
再用完整专家 full 的 top-k 候选交给上半身专家重排。

### 数据和权重准备（本地 Windows）

- NTU-60 原始 `.skeleton` 经过 `get_raw_skes_data.py`、`get_raw_denoised_data.py`、
  `seq_transformation.py` 三步生成 `data/ntu60/NTU60_CS.npz`（约 9.51GiB）：
  `x_train=(40091,300,150)`、`x_test=(16487,300,150)`，`y_train/y_test` 为 60 类 one-hot。
- 和官方 `star_features/ntu60_xsub_seen48_unseen12.npz` 核对过：标签/样本顺序一致；
  raw + 官方 Shift-GCN 权重提取的特征和官方特征余弦约 0.98–0.99。
- `clip-vit-large-patch14-336/`：本地 CLIP ViT-L/14@336 权重（`pytorch_model.bin` 约 1.71GB）。
- `pretrain_skeleton/save_models/ntu60_ShiftGCN_xsub_seen48_unseen12.pt`（3.67MB）已从官方
  checkpoint 包里找到。
- `skeleton_features/`（35 个官方 npz）只用于 baseline/smoke，不用于 masked 实验。
- 服务器上旧 `Flora` 的 CLIP、数据是现成的，新 `flora1` 通过绝对路径软链接复用：
  - `ln -sfn ../Flora/clip_model clip-vit-large-patch14-336` 不适用时会断，数据 NPZ 要用绝对路径；
  - 修过后 `data/ntu60/NTU60_CS.npz` 的 `ls -lhL` 必须能真正解析到 9.6G 文件。

### 这一版改了什么

- `feeders/part_masks.py`（新）：定义 NTU mask 集合：
  - `none`：不变；
  - `upper_only`：置零 `[12..19]`（髋、膝、踝、脚）；
  - `missing_left_arm`：`[4,5,6,7,21,22]`；
  - `missing_right_arm`：`[8,9,10,11,23,24]`；
  - `missing_left_leg`：`[12,13,14,15]`；
  - `missing_right_leg`：`[16,17,18,19]`；
  - `missing_upper_body`：`[1..11,20..24]`。
- `feeders/feeder_ntu.py`：加 `mask_mode`，在 raw reshape 后按部位置零；
  `use_features=True` 且 mask 非 none 会报错（256 维全局特征没有关节坐标）。
- `options.py` / `utils/utils.py`：新增并透传 `--mask-mode`。
- `models/fm.py`：`predict_zsl` / `predict_gzsl` 额外返回 `mse_error`（逐样本逐类速度误差）；
  `use_features=True` 时不加载 ShiftGCN；VAE 结构未改。
- `trainer.py`：ZSL/GZSL 达最好指标时保存：
  - `best_zsl.pt` / `best_gzsl.pt`：只含可训练结构
    `semantic_encoder / motion_encoder / motion_decoder / semantic_decoder / velocity_predictor`；
  - `zsl_scores.npz` / `gzsl_scores.npz`：`error [N,12]`（ZSL）或 `[N,60]`（GZSL 原始类序），
    还有 `label`、`classes`、`accuracy`、`iteration`、`index`。
- `tools/evaluate_rerank.py`（新）：读两份 `zsl_scores.npz`，报告
  `full_zsl_acc`、`expert_zsl_acc`、`full_recall_at_k`、`rerank_acc`、
  `conditional_acc_given_recalled`。初版只支持双方相同 12 类。
- `tools/run_ntu60_pilot.py`（新）：一条命令顺序训练 full→upper_only→evaluate（默认 batch64）。
- `configs/robust/ntu60_xsub_unseen12_raw.yaml`（新）：raw 配置，
  `use_features: False`、`data_path: data/ntu60/NTU60_CS.npz`、`setting: ZSL`、`num_worker: 0`、`seed: 1`。
- `models/shiftgcn/torch_shift.py`（新）+ `shiftgcn.py` try/except：没有编译好的 `shift_cuda` 时用纯 PyTorch
  `grid_sample` 等价 Shift 回退，state_dict 兼容。
- `data/ntu60/get_raw_skes_data.py` / `seq_transformation.py`：修 `np.int`/`np.string_`；
  预处理改分盘流式只生成 `NTU60_CS.npz`，避免 16GB 机器一次复制撑爆。
- `.gitignore`、`README.md`、`ROBUST_PARTS.md`：忽略大资产，写中文命令说明。

### 这一阶段验证

- 所有 Python 文件 `py_compile` 通过；
- 官方预提取特征 2 轮 smoke 正常保存 artifacts；
- raw `none` 2 轮 smoke：exit 0，约 8.39%，保存 `best_zsl.pt` / `zsl_scores.npz`；
- raw `upper_only` 2 轮 smoke：exit 0，约 8.42%；
- 两份 smoke scores 跑 `evaluate_rerank.py` 成功；smoke 输出已清理。
- 正式 1200 轮当时尚未在本地跑。

### 服务器环境踩坑记录

- 服务器：`ubuntu@hh-server`，双 RTX 3090 24GB，Python 环境 `/home/ubuntu/miniconda3/envs/flora1`，
  Python 3.10。旧 `Flora` 保留，新代码在 `~/Students/yuguanchao/flora1`。
- 服务器旧 `Flora/data/ntu60/NTU60_CS.npz` 可直接复用；最开始相对软链接写错成断链，改成绝对路径后正常。
- 第一次 smoke 报 `CLIPTextModel requires PyTorch`：真正原因不是没装 torch，而是
  `transformers 5.20.2 要求 torch>=2.6`，环境里是 `torch 2.5.1+cu121`。
  解决：在 `flora1` 里 `pip install "transformers==4.46.3"`，之后
  `torch_available=True`，smoke 通过（最佳 8.87%，只训 2 轮纯随机，不具意义）。
- **必须确认 conda 环境**：有新 tmux/终端默认 `(base)`，在其中 `python main.py` 会报
  `No module named 'yaml'`，因为它用的是 `/home/ubuntu/miniconda3/bin/python`。
  每次运行前先 `conda activate flora1`，看到提示符 `(flora1)` 且 `which python` 指向
  `/home/ubuntu/miniconda3/envs/flora1/bin/python`。

### 第一轮结果（seed 1，正式，1200 轮）

| 专家/策略 | ZSL 准确率 |
|---|---:|
| 只用 full（完整骨架） | **65.48%** |
| 只用 upper_only（上半身，全部 48 seen 类训练，12 unseen 类评估） | 61.38% |
| full top-2 → upper 重排 | 63.38% |
| full top-3 → upper 重排 | 62.02% |
| full top-5 → upper 重排 | 61.68% |
| full top-8 → upper 重排 | 61.41% |
| full top-12 → upper 重排 | 61.38% |

- full 错 1136 个；upper 修正 98 个；upper 破坏 233 个；净少对 135 个（约 -4.1pp）。
- full top-k 召回不低：k=2 79.06%，k=5 97.39%，说明不是候选没召回真类，而是 upper 排序更弱。
- 结论：**直接无条件 top-k 硬重排为负结果**。上半身专家被强迫去拟合走路、踢腿等下半身动作，
  可能是原因之一。不能继续扩六专家，先想能不能限制它的责任范围。

---

## 2026-12-24｜447985e｜第二阶段：competence-filtered upper 专家

### 动机

如果只让 upper 专家判它看得见的类别，只在这些类上用它的误差修改 full；看不见的类完全交回 full。
这比“上半身专家对所有 action 负责”的硬重排更合理。

### 标签划分规则

- 从 `semantics/ntu60.csv` 的 motion caption 看每个动作**必需的最小身体部位集** `R_c`，
  专家可见部位 `V_M` 满足 `R_c ⊆ V_M` 才算有资格；看不清的/含糊的一律 full-only。
- 不改原始文本句子，只选类：专家只拿有资格的类的文本训练和对齐。
- upper 专家可见 `{head, torso, left_arm, right_arm}`，需要脚/腿/膝/髋/全身的类踢出。
- 新增 `semantics/ntu60_competence.json`：`upper_only` 有 45 个合格类（0-based id）：
  `[0,1,2,3,4,6,9,10,11,12,13,14,17,18,19,20,21,22,27,28,29,30,31,32,33,34,35,36,37,38,39,40,43,44,45,46,47,48,49,51,52,53,54,55,57]`。
  在 NTU-60 48/12 切分下，其中 **39 个 seen 类**用于训练，**6 个 unseen 类**用于 upper 候选：
  `[3, 9, 12, 40, 47, 51]`，即 1-based 的 A4 brush hair、A10 clapping、A13 tear up paper、
  A41 sneeze/cough、A48 nausea/vomiting、A52 pushing。
- 其他 mask（missing_left_arm 等）暂时无 competence 条目，仍回退全类训练。原因：
  NTU 文本只写 hand/foot 不区分左右；侧别必需信息要另做（见后文待办）。

### 这版改了什么

- `utils/competence.py`（新）：读取 competence JSON，校验 id/重复/空列表；mask 无条目返回 None（向后兼容）。
- `semantics/ntu60_competence.json`（新）：45 个 upper-competent 类及说明。
- `options.py`：新增 `--competence-path`；默认配置写入 `competence_path: semantics/ntu60_competence.json`。
- `feeders/feeder_ntu.py`：加 `allowed_classes` 过滤；先为新数据记录 `original_index` 以便对齐。
- `trainer.py`：
  - `_prepare_expert_competence()`：把 48 seen 筛成 39 个 `train_classes`，eval classes 筛成 6 个；
    为重映射后的标签重建 one-hot；`competence_active` 且 GZSL 暂不支持（抛 NotImplemented）；
  - `load_prototypes()`：active 时语义邻居只在 `train_classes ∪ eval_unseen_classes`（45 个）内构建，
    不再借用无资格类的文本邻域；
  - 训练 phase1/2 传 `self.train_classes`；ZSL eval 传 `self.eval_unseen_classes`。
- `tools/evaluate_rerank.py`：适配 expert 类别数小于 full 的情况。
- `tools/run_ntu60_pilot.py`：默认输出改到新的 `output/robust_comp/`，不覆盖旧 `output/robust/`；
  加 `--report`；文档给了 `--skip-full --full-out output/robust/ntu60_unseen12_full` 复用旧 full。
- `README.md`、`ROBUST_PARTS.md`：同步说明。

### ⚠️ 第一版 competence 报告作废（评估泄漏）

第一次 competence 结果曾在 stdout 显示 66.79%（k=2），并且能跑出专家子集上
full 70.01% vs expert 72.14%（1644 个样本）等诊断。**这些数字作废，不能在任何地方引用为结果。**

泄漏原因：

1. `trainer.load_data()` 给 `test_zsl` 也传了 `allowed_classes`，Feeder 按**真值类别**把测试集过滤成
   1644 行（只保留真值属于 upper 的 6 个合格类的样本）；
2. `evaluate_rerank.py` 因此只有这 1644 行的 expert 分数，对其它 1647 行无法重排，只能回退 full；
   实际门控用了 **ground-truth 真值类别**决定是否启用 expert，而真实推理不可能知道真值。
3. 结果是专家只在它“事后知道能帮上忙”的样本上行动，66.79% 是泄漏虚高。

这个问题是评估代码的 bug，不是数据或运行环境问题。教训：**expert 可以对全部 3291 个测试样本打分，
只能用预测候选（或模型自己的分数）做门控；真值只能用于最后算指标。**

---

## 2026-12-24｜5fe9be4｜修复评估泄漏

### 改动

- `trainer.py`：
  - `test_zsl` 不再按 competence 过滤测试样本；upper 必须对**全部 3291 个** ZSL 测试样本输出 6 列误差；
  - 保存 `label_class`：每个样本的真实 raw class id；`label` 只是本文件 classes 的列下标
    （expert 对不合格真值填 -1）；`index` 对两种专家都覆盖 `0..3290`；
  - 单独日志 `Iter n: ZSL Accuracy (competent subset, 1644/3291 samples)` 仅作诊断，
    不用于门控；GZSL 仍不支持 competence。
- `tools/evaluate_rerank.py` 重写为防泄漏版本：
  - 强制 full/expert 行数相同且 index 都是 0..N-1；**旧的 1644 行 expert 分数文件直接报错拒绝**；
  - 真值 `label_class` 只参与指标；主协议 `top1_gate` 只用 **full 预测的 top-1** 是否属于
    expert 合格类来决定是否重排，不看真值；
  - 输出 `rerank_acc`、`changed_predictions`、`net_correct_samples_vs_full`；
    另给 `any_eligible` 诊断（只要 top-k 有合格候选就重排）。
- `ROBUST_PARTS.md`：写明防泄漏协议和旧结果作废。

### 修复后 seed 1 主结果

full 基线仍是同一份 65.48%（旧 full 可以复用）。`top1_gate`（预注册主协议）：

| k | full recall@k | rerank_acc | changed | net_gain |
|---:|---:|---:|---:|---:|
| 1 | 65.48% | 65.48% | 0 | 0 |
| 2 | 79.06% | 64.97% | 181 | -17 |
| 3 | 89.52% | 64.84% | 204 | -21 |
| 5 | 97.39% | 64.75% | 213 | -24 |
| 8 | 99.67% | 64.75% | 215 | -24 |
| 12 | 100.00% | 64.75% | 215 | -24 |

- 全部都 ≤ full；最好就是 k=1 不动。
- 诊断 `any_eligible` 更差（k=2 rerank 54.33%，净 -367；k≥3 更低）。
- 结论：**按 competence 的 top1 硬门控重排没有收益**；但注意这不是用户设想的“置信度门控”，
  不能据此否定下一个实验。
- 也再次提醒：`full recall@k` 不是最终准确率；`conditional_acc_given_recalled` 只是诊断。

---

## 2026-12-24｜af75a5f｜confidence-triggered 两候选仲裁（探索）

### 用户的真实设想

不是只要 full top1 属于 upper 就重排，而是：

1. full 对 top-1/top-2 两个候选的分数很接近（**不自信**）时才问 upper；
2. 这两个候选都必须是 upper 有资格的类（否则它对无资格类没分数，不能公平比较）；
3. 比较两个专家对这两个候选的**相对间隔**：只有 upper 的间隔比 full 更大、且 upper 更偏向 full 的 top-2 时，
   才改判为 top-2；否则保持 full。

由于两个独立 VAE 的原始 MSE 尺度不可比，用相对间隔：

```text
margin_full  = (err_full(c2) - err_full(c1)) / (err_full(c2) + err_full(c1))
margin_upper = (err_upper(c1) - err_upper(c2)) / (err_upper(c1) + err_upper(c2))
触发改判: full margin <= tau 且 c1,c2 都合格 且 upper 偏好 c2 且 upper margin > full margin
```

### 改动与用法

- 新增 `tools/evaluate_confidence_gate.py`：对现有 full/expert `zsl_scores.npz` 做 τ 扫描，不需要重训。
- 更新 `ROBUST_PARTS.md` 记录公式和命令。
- 运行命令：

```bash
python tools/evaluate_confidence_gate.py \
  --full output/robust/ntu60_unseen12_full/zsl_scores.npz \
  --expert output/robust_comp/ntu60_unseen12_upper_only/zsl_scores.npz \
  --json output/robust_comp/ntu60_unseen12_confidence_sweep.json
```

### seed 1 结果（N=3291，full top1 65.48%，top2 recall 79.06%）

- full 的 top1+top2 **都属于 upper 6 类**的样本：1305/3291 = 39.65%；
- 其中 upper 更偏好 full top2 而不是 top1 的：181 个。

| τ | uncertain_pair | upper 想改判 | 通过 margin 条件真正改判 | rerank_acc | 净增正确数 |
|---:|---:|---:|---:|---:|---:|
| 0.001 | 20 | 13 | 13 | 65.57% | +3 |
| 0.004 | 66 | 29 | 28 | 65.63% | +5 |
| **0.005** | **87** | **40** | **37** | **65.79%** | **+10** |
| 0.008 | 131 | 62 | 55 | 65.54% | +2 |
| 0.010 | 182 | 83 | 71 | 65.60% | +4 |
| 0.014 | 261 | 104 | 85 | 65.39% | -3 |
| 0.020 | 350 | 130 | 100 | 65.36% | -4 |
| 0.050 | 691 | 167 | 114 | 65.30% | -6 |
| 0.100 | 943 | 173 | 117 | 65.27% | -7 |
| ≥0.200 | 1156~1305 | 181 | 120 | 65.36% | -4 |

解读：

- 只有 full 极度不确定（相对间隔约 ≤0.01）时有**很微弱**正向：最好 τ=0.005 得 65.79%，比 full
  高 0.31pp，多对 10 个样本，只有 37 个样本被改判；
- τ 放宽到 0.014 后转负，说明更一般的不确定样本上 upper 也未必可靠；
- 这是**在测试集上扫描 τ 的探索性结果**，37 次改判净 +10，统计上很弱，且 τ 是挑出来的最优值。
  不能直接当有效结论；下一步必须冻结 τ=0.005 后用新 seed 验证。

---

## 2026-12-24｜待提交（在 af75a5f 之上）｜多种子验证脚本 + 本工作日志

这次还没 push 的本地改动（下一次提交应该把它们一起带上）：

- `tools/run_ntu60_pilot.py`：加 `--seed`，传给 full、upper 两个 main.py 子进程。
- `tools/evaluate_confidence_gate.py`：加 `--fixed-tau`（默认 0.005），在报告 JSON 里额外保存
  `fixed_tau_result`，打印 `FROZEN tau = ... -> rerank_acc=... net_vs_full=... switches=...`；
  多种子只看冻结阈值结果，不在新 seed 上重新挑 τ。
- `ROBUST_PARTS.md`：补 seed2/3 命令与并行 GPU 用法。
- `WORKLOG.md`（本文件）：从项目开始详细记录。

### 下一步要做的（已在下一节完成）

seed 2 和 seed 3 必须**同时重新训练 full 和 upper**（不能用 seed 1 的 full），新输出放
`output/seed_sweep/seed2/`、`output/seed_sweep/seed3/`；注意每次新 tmux 都 `conda activate flora1`。

```bash
CUDA_VISIBLE_DEVICES=0 python tools/run_ntu60_pilot.py --seed 2 \
  --full-out output/seed_sweep/seed2/full \
  --upper-out output/seed_sweep/seed2/upper \
  --report output/seed_sweep/seed2/rerank.json

CUDA_VISIBLE_DEVICES=0 python tools/evaluate_confidence_gate.py \
  --full output/seed_sweep/seed2/full/zsl_scores.npz \
  --expert output/seed_sweep/seed2/upper/zsl_scores.npz \
  --fixed-tau 0.005 \
  --json output/seed_sweep/seed2/confidence_sweep.json
```

seed 3 同理换 `--seed 3`、输出目录 `seed3`、另一张卡 `CUDA_VISIBLE_DEVICES=1`。

### 当时状态和结论（已被下一节的 seed2/3 结果更新）

- 代码：远程分支最新 `af75a5f`；本地还有上一节列的未提交改动（包括本文件）。
- seed 1 full 基线：**65.48%**。
- 无过滤 upper 重排：负（63.38% 及以下）。
- competence + top1_gate：负（64.75%～65.48%，没有超过 full）。
- confidence τ 扫描：仅 τ≈0.005 的极小正信号（65.79%，净 +10）；探索性、未复现。
- 目前**没有任何经过验证的整体提升**。在 seed 2/3 出来之前，不要写成“方法有效”。

### 重要坑/注意事项（以后看这里）

1. 永远先检查 conda 提示符 `(flora1)`，否则会在 base 环境报 `No module named yaml`；
2. 本地 git 必须在 `C:\Users\86157\flora\Flora` 里运行，不是外层 `flora` 目录；
3. push 失败时曾用本地代理一次：`git -c http.proxy=http://127.0.0.1:7897 -c https.proxy=http://127.0.0.1:7897 push origin exp/part-experts`（该端口是当时本机代理，不保证以后可用）；
4. 服务器 `git pull` 有时 TLS 被中断，可重试或加 `-c http.version=HTTP/1.1`；push 成功后远程才更新；
5. **`66.79%` 已作废**，是 ground-truth 泄漏；永远不要把 1644 行 expert 分数当完整测试覆盖；
6. **`full recall@k` 不是准确率**；97.39% 的 top5 recall 只是候选覆盖，最终看 `rerank_acc`；
7. 任何门控只能使用模型预测/分数；真值只在算指标时用；
8. τ=0.005 是 seed1 扫描出的候选，不是已确认阈值；新 seed 必须冻结使用，不能重新挑最好。

---

## 2026-12-24｜5437c86 之后｜seed 2 / seed 3 多种子验证结果

代码版本：`5437c86 add seed validation options and detailed experiment work log`。
seed 2、seed 3 都**重新训练了 full 和 upper**，不是复用 seed 1 的 full；每张 3090 一个 seed。

### 各 seed 的 full 基线与冻结门控结果

主对照仍是 `top1_gate`（按 competence 是否覆盖 full 预测 top-1 触发）与
`confidence gate` 的**冻结 τ=0.005**（不重新挑 τ）。

| seed | full ZSL | top1_gate k2 rerank | top1_gate k2 net | confidence τ=0.005 rerank | 净增正确数 | 改判数 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 65.48% | 64.97% | -17 | 65.79% | +10 | 37 |
| 2 | 64.18% | 63.32% | -28 | 64.14% | -1 | 50 |
| 3 | 63.54% | 63.99% | +15 | 63.69% | +5 | 51 |
| **均值** | **64.40%** | **64.09%** | **合计 -30** | **64.54%** | **合计 +14** | **138** |

- 三个 seed 的 full 基线：65.48 / 64.18 / 63.54，本身有约 1.94pp 的种子波动。
- `top1_gate` k2：seed1、seed2 都净亏，seed3 才 +15；三 seed 合计 -30 个正确样本，平均约 -0.30pp。
  说明“competence 覆盖 full top1 就重排”的负结论稳定，不应再称为提升。
- confidence 冻结 τ=0.005：seed1 +10、seed2 -1、seed3 +5；合计 +14 个正确样本，
  平均从 64.40% 到 64.54%，**平均仅 +0.14pp**。虽然 2/3 seed 为正，但提升量比 seed 间基线波动小一个数量级，
  且 138 次改判净 +14 很可能只是随机波动；不能作为“多 seed 验证通过”的强结论。
- seed2 的完整 τ 扫描：τ=0.001/0.004 时 rerank 64.21%（+1），τ=0.005 变为 64.14%（-1），
  τ=0.008/0.010 均为 -1/-3，τ≥0.015 明显转负（最低 -12）。
- seed3 的完整 τ 扫描：这个小 seed 上所有显示阈值都是正（τ=0.001 +7，τ=0.005 +5，τ=0.008 +10，
  τ≥0.01 约 +7~+9），说明 seed1 的“只有极小 τ 才有用”形状并不能在三个 seed 上稳定重复。
- seed3 的 upper-only 诊断：在它有资格的 1644 个样本上，full 69.89%、upper 73.30%（单独诊断，不是门控结果）；
  fixes=176、breaks=120、both_correct=1029、both_wrong=319。specialist 仍可能在自己子集上更强，
  但这没有稳定转化为整体 top-1 提升。

### 本次结论

1. **没有任何一个设置在三 seed 上显示出显著、稳定的整体提升**。`top1_gate` 明确平均为负；
   confidence τ=0.005 的三 seed 平均仅 +0.14pp（+14/9873 个样本）。
2. seed3 的 confidence 所有 τ 都为正与 seed2 几乎全为负并存，说明效果很可能是 seed 依赖的噪声；
   不能挑 seed3 再报告它。
3. 若以现有结果决定下一步：**建议停止 upper-only 专家重排这条线**，不再扩缺肢专家。
   如果只把它写进论文，最多能写成一个“competence 过滤 + 弱置信门控”的小型负/临界结果，
   不能作为主贡献；若仍想确认，需要更多 seed 或独立验证，但预期收益远小于成本。
4. WORKLOG 维护约定：以后每次 push 前在本节之后追加一条 commit 记录；作废结果不能重新引用。

---

## 2026-12-24｜working tree（5437c86 之后）｜competence lattice 第一步：missing_one_arm

### 决定

根据 3-seed 结果，upper-only 重排没有稳定收益；用户仍希望试更多专家（seed1），并同意
**按候选 top1/top2 的 competence 路由**，而不是固定按置信度一层层换更少部位的专家。
第一阶段先只加一个第三专家 `missing_one_arm`，专门接 full 不确定而 upper 无资格的候选对
（即两个候选都属于 upper 的补集类）。更深的 n−2/subset 暂不做。

### 本次代码改动（待提交）

- `feeders/part_masks.py`：
  - 新增 `missing_one_arm` mask。每条样本由 numpy RNG 在两个 arm mask 中随机选一个：
    left `[4,5,6,7,21,22]` 或 right `[8,9,10,11,23,24]`；
  - 经过 `utils.init_seed(seed)` 后，种子固定则 mask 选择可复现；
  - 其他已有 mask 未改。
- `semantics/ntu60_competence.json`：新增 `missing_one_arm` 条目，**临时 competence = upper_only 的补集**，
  共 15 类 `[5,7,8,15,16,23,24,25,26,41,42,50,56,58,59]`（seen 9 类、unseen 6 类
  `[5,15,42,56,58,59]`）。这是 routing partition 的第一版，不是严格的“缺任意臂仍可判”语义证明；
  upper 能判的类不交给它。后续要按 per-class audit 调整。
- `ROBUST_PARTS.md`：补 `missing_one_arm` 训练命令和说明。
- `WORKLOG.md`：本节及上一节 seed2/3 结果记录（还没 push）。
- `tools/evaluate_competence_lattice.py`：三专家种子 1 探索诊断。只允许 full top1/top2 都在某专家候选集里的
  pair 进入该专家；报告 coverage、standalone/pair accuracy、always-use fixes/breaks，并对 full relative margin τ
  扫描“取合格专家中相对 margin 最大者”的路由。**raw relative margin 尚未做准确率校准**，阈值扫描仅供找信号。

### 本地验证

- mask 单元测试通过：每行只遮一个 arm，原数组不被修改，同一 numpy seed 重放结果一致；
- 2 轮 `missing_one_arm` raw smoke（本地 RTX 3050）exit 0：
  - `Competence filter 'missing_one_arm': 9 seen classes for training, 6 unseen classes for evaluation.`
  - train kept 6026/32070；test_zsl 全部 3291 行；
  - 保存 `zsl_scores.npz`: `error (3291,6)`, `classes [5,15,42,56,58,59]`, `label_class` 齐全，1647/3291 真值在资格集内；
  - 2轮 16.82% 是随机 smoke，不是结果。
- smoke 输出已清理。**正式 missing_one_arm seed1 尚未训练**。

### 下一步（尚未完成）

服务器拉取本次提交后，用 seed1 训练第三专家：

```bash
python main.py --config configs/robust/ntu60_xsub_unseen12_raw.yaml \
  --mask-mode missing_one_arm --seed 1 \
  --out-dir output/lattice_seed1/missing_one_arm
```

得到分数后跑：

```bash
python tools/evaluate_competence_lattice.py \
  --full output/robust/ntu60_unseen12_full/zsl_scores.npz \
  --upper output/robust_comp/ntu60_unseen12_upper_only/zsl_scores.npz \
  --arm output/lattice_seed1/missing_one_arm/zsl_scores.npz \
  --json output/lattice_seed1/lattice_sweep.json
```

它按 full top1/top2 的候选类别资格路由并给 raw-margin 探索扫描；**准确率校准尚未做，阈值扫描仅供找信号**。
不要提前称有提升。

---

## 2026-12-24｜seed 1 三专家 competence-lattice 初测（exploratory）

### 第三专家单独结果

- `missing_one_arm`（随机遮左/右臂，competence = upper 补集 15 类，其中 unseen 6 类
  `[5,15,42,56,58,59]`）正式 seed1 训练完成：
  - 最好 ZSL：**55.49%**，在它的 6 个有资格 unseen 类 1647/3291 个样本上；
  - 对照：full 在同 1647 个样本上约 **60.96%**（推得，来自 full 总正确 2155、upper 的 1644 子集上 full 正确 1151）。
  缺臂专家单独比 full 弱约 5.5pp。

### 三专家 routing sweep（raw relative margin，未做 accuracy calibration）

full 不确定（full top1/top2 相对 margin ≤ τ）时，在**候选两类都属于该专家 competence**的专家中选
相对 margin 最大者；无合格专家回退 full。seed1：

| τ | routed upper/arm/fallback | changed | rerank_acc | net_vs_full |
|---:|---:|---:|---:|---:|
| 0.001 | 20 / 4 / 3267 | 16 | 65.60% | +4 |
| 0.004 | 70 / 30 / 3191 | 43 | 65.69% | +7 |
| **0.005** | **87 / 41 / 3163** | **59** | **65.85%** | **+12** |
| 0.008 | 137 / 82 / 3072 | 97 | 65.76% | +9 |
| 0.010 | 182 / 112 / 2997 | 121 | 65.72% | +8 |
| 0.014 | 255 / 206 / 2830 | 153 | 65.60% | +4 |
| 0.020 | 350 / 333 / 2608 | 195 | 65.69% | +7 |
| 0.050 | 691 / 553 / 2047 | 296 | 65.60% | +4 |
| 0.100 | 943 / 757 / 1591 | 340 | 65.51% | +1 |
| 0.200 | 1156 / 856 / 1279 | 350 | 65.51% | +1 |
| 0.300 | 1262 / 906 / 1123 | 350 | 65.51% | +1 |
| 1.000 | 1305 / 983 / 1003 | 350 | 65.51% | +1 |

- 最好仍是 τ=0.005：65.85%，比 full 65.48% 高 **+0.37pp**，净多对 **12/3291**。
- 对比之前没有第三专家的 confidence gate（同 τ=0.005）：65.79%，净 +10。**加 missing_one_arm 只多对了 2 个样本**。
- τ=1（所有完整覆盖 pair 都用 margin 最大的有资格专家）只有 +1 个，说明效果集中在极小不确定区域。
- 这仍是 **seed1 + 事后扫 τ 的探索结果**，没有校准，也没有多 seed 验证；不能宣称有效。
  若继续验证：要固定 τ=0.005，并给 seed2/3 各训练一个同协议的 `missing_one_arm` 专家（full/upper 已有），
  再看净增益是否重现；以目前 +2 的增量看，预期很弱。

---

## 2026-12-24｜待提交｜换 split：预注册 NTU-60 X-sub 55/5 探索配置

- 用户问其他划分是否可能提升更高。为避免“多 split 挑最高”，只先选一个标准 split：**NTU-60 55/5**
  （unseen `[10,11,19,26,56]`，即 A11 reading, A12 writing, A20 put on a hat, A27 jump up, A57 touch pocket）。
- 新增 `configs/robust/ntu60_xsub_unseen5_raw.yaml`：同 `NTU60_CS.npz`、同 `semantics/ntu60_competence.json`，
  `task_name: ntu60_xsub_seen55_unseen5`，`num_class: 55`，
  `shiftgcn_checkpoint_path: pretrain_skeleton/save_models/ntu60_ShiftGCN_xsub_seen55_unseen5.pt`，
  输出目录 `output/split_sweep/ntu60_55_5/...`。
- 该 split 的 competence 切分：upper eligible unseen = `[10,11,19]`（seen 42 类训练），
  missing_one_arm eligible unseen = `[26,56]`（seen 13 类训练）。所有其他 60 类标注仍复用全局 competence JSON。
- 服务器目前只拷了 48/12 的 ShiftGCN 权重；本机有这个 3.68MB 的 55/5 权重，需要先上传到服务器：
  `scp C:\Users\86157\flora\Flora\pretrain_skeleton\save_models\ntu60_ShiftGCN_xsub_seen55_unseen5.pt ubuntu@hh-server:~/Students/yuguanchao/flora1/pretrain_skeleton/save_models/`
  （或用 VS Code 传文件）。
- 尚未训练 55/5，也尚未验证新配置能跑；unseen 只有5类，任何 +1 样本≈0.03pp，波动会很大，只能探索。

---

## 2026-12-24｜98335f9 之后｜NTU-60 X-sub 55/5 探索结果（预注册的一个 other split）

代码版本：`98335f9 add NTU-60 55/5 raw split config for split generalization check`。
server 用 `configs/robust/ntu60_xsub_unseen5_raw.yaml`，seed1，unseen=`[10,11,19,26,56]`（N_test=1368, C_full=5）。

### full / upper / missing_one_arm 单独

- `full`：**81.51%**（1368 个测试样本）。
- `upper_only`：competence unseen 3 类 `[10,11,19]`，817 个合格真值样本；
  - 同 817 子集：full 69.77%，upper 66.34%；
  - fixes=21, breaks=49, both_correct=521, both_wrong=226；
  - upper 在 55/5 上仍是更弱的专家（差 -3.43pp）。
- `missing_one_arm`：competence 补集 unseen 2 类 `[26,56]`，551 个合格真值样本；日志显示
  best ZSL = **100.00%（551/551）**；full 在这 551 上的正确数可由
  1368×81.51%≈1115、upper 817 子集上 full 570 推得 545/551≈98.91%。该 subset 接近饱和，且只有2类。
- 结论：这个 split 的 full 很强（81.51%），给专家留下的 headroom 很小。

### 55/5 重排 / confidence / lattice

- `run_ntu60_pilot.py` 的 `evaluate_rerank.py` 在默认 `--ks 1 2 3 5 8 12` 上训练完 full/upper 后报错
  `ValueError: k=8 is outside [1, 5]`：因为 55/5 只有 C=5。这是收尾参数 bug，不是 data/training 错；
  full/upper 的分数已成功保存。已修 `run_ntu60_pilot.py`：从 full score 读取 C，自动丢弃 >C 的 k
  （本次会使用 `1,2,3,5`）。修好后可用 `--skip-full --skip-upper --config ... --full-out ... --upper-out ... --report ...` 只重跑评估。
- 已打印的 `top1_gate`（k=1..5）：81.51 → k2 79.53（净 -27）、k3 79.46（-28）、k5 79.46（-28）；均低于 full。
- `confidence gate`（固定 τ=0.005）：81.43%（净 **-1**，改判15）；整个 τ 扫描没有任何正 net，最高 81.51% (τ=.004/.008) 只是打平 full。
- 三专家 `competence_lattice`（raw margin）：全 τ 都没有超过 full：

| τ | routed upper/arm/fallback | changed | rerank_acc | net_vs_full |
|---:|---:|---:|---:|---:|
| 0.001 | 4 / 0 / 1364 | 3 | 81.43% | -1 |
| 0.004 | 20 / 0 / 1348 | 14 | 81.51% | 0 |
| 0.005 | 26 / 0 / 1342 | 15 | 81.43% | -1 |
| 0.008 | 43 / 0 / 1325 | 20 | 81.51% | 0 |
| 0.010 | 56 / 0 / 1312 | 25 | 81.43% | -1 |
| 0.014 | 73 / 0 / 1295 | 26 | 81.36% | -2 |
| 0.020 | 94 / 0 / 1274 | 35 | 81.14% | -5 |
| 0.050 | 215 / 0 / 1153 | 52 | 80.70% | -11 |
| 0.100 | 474 / 2 / 892 | 67 | 79.75% | -24 |
| 0.200 | 688 / 6 / 674 | 70 | 79.53% | -27 |
| 0.300 | 758 / 20 / 590 | 70 | 79.53% | -27 |
| 1.000 | 778 / 29 / 561 | 70 | 79.53% | -27 |

- 关键：在 τ=0.005 missing_one_arm 的 route 数是 **0**（只有到 τ≥0.1 才勉强覆盖2个）；100% 的 2 类专家几乎没有候选对覆盖。
- **55/5 没有出现更高提升，反而固定 τ=0.005 为 -1 个样本（-0.08pp）、全 lattice 最好仅打平 full。**
  说明 48/12 上 seed1 的 +0.37pp 不是“换 split 会更高”的可靠信号。

---

## 2026-12-24｜待提交｜更难的预注册 split：NTU-60 X-sub 30/30（用户选定）

- 原本准备了 40/20 配置，但用户明确选择更难的 **30/30**，故未采用 40/20 配置，
  只预注册以下这个：**NTU-60 30/30**，unseen 30 类
  `[0,1,2,6,7,8,10,12,13,15,16,18,20,21,25,26,27,31,32,33,39,42,45,47,48,51,52,55,58,59]`，
  N_test 约8243。
- 新增 `configs/robust/ntu60_xsub_unseen30_raw.yaml`：`task_name: ntu60_xsub_seen30_unseen30`，
  `num_class: 30`，权重 `pretrain_skeleton/save_models/ntu60_ShiftGCN_xsub_seen30_unseen30.pt`（3.65MB，需上传服务器），
  输出 `output/split_sweep/ntu60_30_30/...`。
- competence 切分随全局 JSON 自动生效：upper 覆盖 unseen 21 类、seen 24 类训练；
  missing_one_arm 覆盖 unseen 9 类、seen 6 类训练；30 类被两专家完全划分，无混合未覆盖。
- 若 30/30 仍不胜 full，就停止继续换 split / 扩专家。
- 同时本地还留有 55/5 结果记录和 `run_ntu60_pilot.py` 的 ks 自动过滤修复（待提交）。

---

## 2026-12-24｜a965116 之后｜NTU-60 X-sub 30/30 探索结果（seed1）

unseen 30 类，测试集 N=8238，full C=30，upper C=21，缺臂专家 C=9。

### 单独结果

- `full`：**34.87%**。
- `upper_only`：有资格的 unseen 21 类，5770 个合格真值样本（70.04% of test）；
  - full 在同子集 36.29%，upper 同子集 **36.64%**（略高于 full）；
  - fixes=453, breaks=433, both_correct=1661, both_wrong=3223；
  - `top1_gate`: k1 34.87，k2 33.86（净 -84），k3 33.78（-90），k5 33.86（-84），k8 33.88（-82），k12 33.90（-80）。仍大负。
- `missing_one_arm`：有资格 unseen 9 类，2468 个样本；日志 best **32.13%**；
  对照 full 在同 2468 样本上约31.56%，缺臂略高0.57pp，但单独绝对水平仍很低。

### 门控结果

- confidence gate（只 full+upper）固定 τ=0.005：34.83%（净 **-4**，改判318）。
  整个扫描中最好的 τ=0.004 才 34.90%（净 +2，+0.03pp），其余大多为负；τ≥0.02 大量负。
- 三专家 competence lattice（raw relative margin）：

| τ | routed upper/arm/fallback | changed | rerank_acc | net_vs_full |
|---:|---:|---:|---:|---:|
| 0.001 | 148 / 70 / 8020 | 118 | 34.83% | -4 |
| **0.004** | **563 / 284 / 7391** | **416** | **34.92%** | **+4** |
| 0.005 | 675 / 357 / 7206 | 498 | 34.89% | +1 |
| 0.008 | 1018 / 543 / 6677 | 735 | 34.73% | -12 |
| 0.010 | 1225 / 655 / 6358 | 877 | 34.73% | -12 |
| 0.014 | 1596 / 922 / 5720 | 1088 | 34.46% | -34 |
| 0.020 | 2082 / 1223 / 4933 | 1344 | 34.26% | -51 |
| 0.050 | 3222 / 1936 / 3080 | 1791 | 33.79% | -89 |
| 0.100 | 4251 / 2248 / 1739 | 1927 | 33.90% | -80 |
| 0.200 | 5256 / 2269 / 713 | 1941 | 33.84% | -85 |
| 0.300 | 5523 / 2269 / 446 | 1941 | 33.84% | -85 |
| 1.000 | 5575 / 2269 / 394 | 1941 | 33.84% | -85 |

- 全部阈值中最好只有 τ=0.004 的 **34.92%，比 full 高 +0.05pp（净 +4/8238）**；τ=0.005 仅 +1。
  该优势是事后从扫描中挑出的，远小于 seed 波动，不能作为有效结论。
- 结论：30/30 没出现更高提升；与 55/5 一样不支持 multi-expert gating 的稳定收益。
  已停止继续换 split / 扩专家；当前最好结论仍是 full 单模型。

---

## 2026-12-24｜待提交｜重新尝试：原子动作邻居替换 Flora 的语义邻居来源

- 背景：多专家路由停掉后，用户问能否把 Flora baseline 和“原子动作”理念融合。当前只做最小切口：
  **用可解释的原子集合重合度来定义 Flora 的类间语义邻居**，而不是继续加专家或 router。
- 新增 `semantics/ntu60_atoms.json`：基于 `ntu60.csv` 动作 caption 手工标注 60 类 coarse motion atoms
  （42 个 atom，binary incidence；单一词表、非学习 tokenizer）。
- 新增 `utils/atoms.py`：读取 atom sets，计算类间 Jaccard similarity matrix。
- `trainer.py` `load_prototypes()`：
  - 仍先算原 CLIP 平均文本 embedding 的 cosine `text_similarity`；默认 `--neighbor-mode text` 与原版一致；
  - `--neighbor-mode atom` 时 similarity = atom Jaccard + `1e-6 * text_cosine`（仅作完全相同的 atom 集合
    的 tie-break，不改变 atom 主因）；topk 排除自身后按此选邻居、用相似度值作邻居权重，VAE/loss/轮数不变；
  - 日志会报告 `Neighbor source: atom Jaccard (60 classes, 42 unique atoms)` 以及
    `Atom neighbors differ from text top-1 for 38/60 classes`。
- `options.py`：加 `--neighbor-mode {text,atom}`、`--atom-path semantics/ntu60_atoms.json`。
- `tools/show_atom_neighbors.py`：打印每类的 top-k atom 邻居与 Jaccard 分数，便于先做语义 sanity check。
- `ROBUST_PARTS.md`：补命令。

### 本轮验证

- py_compile 通过；
- 用官方 SynSE 预提取特征做 2 轮 smoke（只验证流程、8.10%/8.20% 无意义）：
  - atom mode 正常打印 `Neighbor source: atom Jaccard ...`、`Atom neighbors differ...38/60`，exit0；
  - text mode 回归 smoke 仍 8.10%，与改动前相同，说明默认原版行为没被改坏。
- atom smoke 输出与旧日志已清理。**正式 atom-neighbor full seed1 尚未训练**。

### 下一步

服务器 `conda activate flora1` / `git pull` 后先查看 atom 邻居：

```bash
python tools/show_atom_neighbors.py --topk 3 --classes 9 10 22 23 29 30
```

然后只试 full（与 baseline 65.48% 同 split/seed）：

```bash
python main.py --config configs/robust/ntu60_xsub_unseen12_raw.yaml \
  --mask-mode none --neighbor-mode atom --seed 1 \
  --out-dir output/atom_neighbors/ntu60_unseen12_atom_full
```

若 atom neighbor 的 Best ZSL 不高于 baseline 65.48%，这条不立项；若高于，再做 per-class 邻居改变分析和
shuffle-atom 对照。原子邻居是纯语义图，需注意当前**没有**先做运动学一致性审计（手工 atom 是探索版）。

---

## 2026-12-24｜294d904 之后｜atom-neighbor full seed1 结果：53.42%（大负）

- 运行：`main.py ... --mask-mode none --neighbor-mode atom --seed 1`
  （NTU-60 48/12）；日志中 atom 模式启用（`Atom neighbors differ from text top-1 for 38/60 classes`）。
- **Best ZSL = 53.42%**，baseline text-neighbor full = **65.48%**，下降 **-12.06pp**。
- 这是一个强负结果：**直接用手工 atom Jaccard 替换原 CLIP cosine 邻居与权重，显著破坏 Flora**。
- 但不能把它当成对“atom 邻居选择”的干净判决，因为本实现同时改变了两件事：
  1. 邻居从 CLIP cosine top1 换成 atom Jaccard top1（38/60 类 top1 邻居变了，4 类无共享 atom）；
  2. 邻居加权系数从 text cosine 值换成 atom Jaccard（top1 平均只有约 0.54，且有 0 行），因此平滑强度也大幅下降，
     可能主要是“邻域消息被削弱/丢失”，而不是 atom 邻居本身好坏。
- 如果还想挽救，需要做**对照解耦**：保持原 text cosine 的权重值/尺度，只换用 atom top1 选邻居；或把 atom 权重
  标定到与 text cosine 相同均值。若两种控制版本仍低于65.48%，则这条 atom-neighbor 改造停止，不再加 atom loss。
- 当前只做记录；不建议直接扩大 atom 词表后反复试到涨为止（容易变成 test-set 调参）。

### 后续控制（待提交）

- 新增 `options.py --neighbor-weight-source {selected,text}`（默认 selected，旧行为不变）。
- `trainer.py` 当 atom 选邻居且 `--neighbor-weight-source text` 时，top-k 索引仍来自 atom Jaccard，
  但邻居权重改用原始 CLIP `text_similarity` 在该邻居上的值；用来把“邻居选择”和“权重尺度”拆开。
  text 模式下该开关 no-op。
- 控制训练命令与结果待补：`output/atom_neighbors/ntu60_unseen12_atom_select_text_weight`。

### 控制结果（8660000 之后，seed1，NTU-60 48/12）

- `--neighbor-mode atom --neighbor-weight-source text`：**Best ZSL = 55.48%**，baseline 65.48%，
  **仍低 -10.00pp**（相对 atom both 53.42 只回升2.06pp）。
- 说明即使换成原始 CLIP cosine 给 atom 选出的邻居加权（同度量），性能仍大幅下降：
  **atom Jaccard 选出的邻居本身与 Flora 训练需要的语义邻域不匹配**，不是单纯的权重尺度问题。
  即使这个控制还不是“固定原 top1 cosine 系数”的极端严格版，-10pp 的差距已足以否定当前手工 atom 邻居替换。
- **决定：atom-neighbor 这条最小改造停止，不再加 atom loss、不继续调词表碰运气。**
  如未来重提，必须先做零训练的运动学一致性审计（atom 邻居 vs 骨架运动邻居）并换可学习的原子表示，
  而不是继续拿当前60类手工标注跑测试集。

---

## 2026-12-24｜c8daf93（已回滚）｜手动文本簇粗对齐 + 簇内 margin pilot

- 新文件 `semantics/ntu60_manual_clusters_k10.json`：NTU-60 60 类，人工按语义分 10 簇，
  簇大小 `[4,4,7,9,8,3,8,8,2,7]`，每簇有 seen；只按类名先验，不按 test 错分调。
- 新文件 `utils/clusters.py`：校验人工簇并生成簇原型（每簇内 raw token 特征均值）。
- `options.py`：新增 `--cluster-path`、`--cluster-align-weight`(0.1)、
  `--cluster-margin-weight`(0.1)、`--cluster-margin`(0.01)。
- `trainer.py`：有 cluster-path 时**完全关闭 neighbor-aware smoothing**，类锚点用 raw text；
  phase 1 传簇原型粗对齐（同原 μ/logvar moment MSE，λ=0.1）；phase 2 传同簇竞争类算 flow-error margin。
- `models/fm.py`：`forward_phase1` 加簇原型粗对齐损失，`forward_phase2` 加簇内相对 margin；
  `predict_zsl/predict_gzsl` 不变，推理仍全类，不硬 route/test 调参。
- 新文件 `CLUSTER_PILOT.md`：机制、命令、对照和注意事项。
- 本地 feature-path smoke（`align_iter=2,total_iter=4,batch=16`）跑通，保存 `best_zsl.pt`/`zsl_scores.npz`；
  原 text-neighbor 路径 regression smoke 也跑通。准确率无意义；真实训练待服务器跑。

## 2026-12-24｜29d873b（已回滚）｜random-neighbor 控制开关

- 目的：检验 Flora 的 neighbor smoothing 收益来自语义邻居身份，还是类无关的
  anchor mixing / 正则（合并簇替代失败、atom-neighbor −10pp、raw-only −2.55pp 后的机制诊断）。
- `options.py`：`--neighbor-mode` 增加 `shuffle`；新增 `--shuffle-neighbor-seed`（默认 0）。
- `trainer.py`：shuffle 模式**只换邻居身份**：保留原 text cosine top-k 权重与每类原权重尺度；
  从该类原 top-k 之外且非自身的类无放回随机抽 k 个；把随机邻居特征缩放到被替换邻居原全局 L2 范数；
  其余 VAE/flow/训练超参不变。
- 新文件 `RANDOM_NEIGHBOR_CONTROL.md`：说明控制设计、命令、比较基准（65.48/62.93）和先 seed1 后多 seed 的验收。
- 默认 text 模式不变；不引入新可学习参数。

---

## 2026-12-24｜回滚 c8daf93 + 29d873b｜回到 atom-control 完成后的可用状态

- 用户要求把这两笔自行加入的 exploration（manual cluster pilot、random-neighbor control）
  的代码改回来，继续之前的流程。为不改写已 push 的历史，采用**追加 revert commit**而不是 reset/force。
- 已本地打备份 tag：`backup/before-revert-29d873b`（指向 29d873b）；
  `git revert --no-commit 29d873b c8daf93` 成功无冲突。
- 回滚后删除了 CLUSTER_PILOT.md、RANDOM_NEIGHBOR_CONTROL.md、utils/clusters.py、
  semantics/ntu60_manual_clusters_k10.json，并恢复 models/fm.py、options.py、trainer.py 到 **8660000** 的代码状态
  （即 atom-neighbor 控制实验后、带 `--neighbor-weight-source text` 的版本）。
- 本 WORKLOG 文件的人为保留：这两节的实验记录保留在此作为后人查阅（代码已回滚，git history 仍可查）。
- 后续：按用户 22:22 的 fine-grained anchored experts 想法继续（先确认 anchor joint ids）。

---

## 2026-12-24｜f61ea60 之后｜anchored fine-grained upper 第一版

- 用户确认继续 anchored 方案，并澄清“手”只包括**手腕**（6,10），不含 Hand/HandTip/Thumb。
  按其他默认（腰 0,1,20；肘5,9；膝13,17；脚15,19），最终 anchor A =
  `{0,1,5,6,9,10,13,15,17,19,20}`（11个，常驻全部 anchored experts）。
- 剩余可选节点 R = `{2,3,4,7,8,11,12,14,16,18,21,22,23,24}`。
  `anchored_upper` 保留 A + 上半身可选 `{2,3,4,7,8,11,21,22,23,24}`，
  移除下半身非固定 `{12,14,16,18}`（双髋、双脚踝）；实际保留 21/25 关节（膝/脚仍作为锚点）。
  注意：它已经不是旧 upper_only；anchor 含双肘/双腕，所以 anchored expert 无法再“缺整条胳膊”，
  只能移除可选的 Hand/HandTip/Thumb。
- 代码改动（待提交）：
  - `feeders/part_masks.py`：新增 `anchored_upper` mask `[12,14,16,18]`，并记录
    `ANCHOR_JOINTS/ANCHOR_OPTIONAL_UPPER/ANCHOR_OPTIONAL_LOWER` 常量；
  - `semantics/ntu60_competence.json`：新增 `anchored_upper`，为受控对照沿用 `upper_only`
    同样45个合格类（48/12 ->39 seen /6 unseen）；这是语义文本范围，不声称严格最小 competence；
  - `options.py`：mask-mode help 同步（包含 missing_one_arm、anchored_upper）。
- 本地测试：anchor 11个、mask 只零掉 `[12,14,16,18]`；py_compile通过；本地 raw 2轮 smoke exit0：
  `Competence filter 'anchored_upper': 39 seen classes for training, 6 unseen classes for evaluation.`
  保存 `best_zsl.pt`/`zsl_scores.npz`（17.27%是2轮随机smoke，无意义）；smoke输出已清理。
- 尚未训练正式 anchored_upper。建议下一步只训这一个，与 baseline full 65.48% 和旧 upper_only 对比。
