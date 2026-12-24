# Flora 缺部位专家实验（NTU-60 48/12，先做 ZSL）

这个分支在完整骨架 Flora 的基础上增加了：

1. 原始坐标模式下，按固定身体部件把某些关节置零的 `--mask-mode`；
2. 每个专家训练到最好 epoch 时，保存可复训权重和**逐样本、逐类误差矩阵**；
3. 读取 `full` 与 `upper_only` 两个专家的误差矩阵，做 `full top-k → upper rerank` 分析；
4. Windows 无 `shift_cuda` 扩展时的纯 PyTorch Shift 实现（只用于冻结的 Shift-GCN 特征提取）；
5. NTU-60 原始 `.skeleton` 到 `data/ntu60/NTU60_CS.npz` 的内存友好预处理。
6. **competence 过滤（新增）**：每个 mask 专家只在自己有资格判的类别上训练/打分，
   其文本邻域也只在这些类别内构建。

## 1. 新的 competence-filtered 实验（默认路径已改到 output/robust_comp）

从仓库根目录执行（Windows PowerShell / Linux bash 都可）：

```bash
python tools/run_ntu60_pilot.py
```

它等价于按顺序跑：

```bash
python main.py --config configs/robust/ntu60_xsub_unseen12_raw.yaml \
  --mask-mode none --out-dir output/robust_comp/ntu60_unseen12_full

python main.py --config configs/robust/ntu60_xsub_unseen12_raw.yaml \
  --mask-mode upper_only --out-dir output/robust_comp/ntu60_unseen12_upper_only

python tools/evaluate_rerank.py \
  --full output/robust_comp/ntu60_unseen12_full/zsl_scores.npz \
  --expert output/robust_comp/ntu60_unseen12_upper_only/zsl_scores.npz \
  --ks 1 2 3 5 8 12 \
  --json output/robust_comp/ntu60_unseen12_rerank.json
```

`upper_only` 表示只保留上半身：把髋/腿关节 `12–19` 的坐标置零。

**旧结果不会被覆盖**：之前没加 competence 的结果还在 `output/robust/`。
如果想省去重训 full，可把已有 full 复用：

```bash
python tools/run_ntu60_pilot.py --skip-full --full-out output/robust/ntu60_unseen12_full
```

### competence 是怎么定的

- `configs/robust/ntu60_xsub_unseen12_raw.yaml` 新增 `competence_path: semantics/ntu60_competence.json`。
- `upper_only` 的可见部位为头/躯干/双臂；只保留动作 caption 不需要脚、腿、膝、髋或全身的类。
- 在 NTU-60 48/12 上启用后，upper 专家用 **39 个 seen 类**训练（原 48），
  只对这 **6 个有资格的 unseen 类**作为候选打分：`brush hair, clapping, tear up paper, sneeze/cough, nausea/vomiting, pushing`。
- 这 6 个类对应的原始 0-based 类 id 是 `[3, 9, 12, 40, 47, 51]`；完整列表在
  `semantics/ntu60_competence.json`。
- **防泄漏协议**：upper 必须对全部 3291 个 unseen 测试样本都计算这 6 个候选的误差；不能按真值只测 1644 个。
  单独报告 `expert_zsl_acc` 时只统计真值落在这 6 类的 1644 个样本（诊断用），但推理门控只看模型预测：
  主门控 `top1_gate` 只在 **full 的 top-1 预测类别** 属于这 6 类时，才在 full top-k 中属于这 6 类的候选里用 upper 误差重排；
  否则（或 top-k 中无有资格候选）保持 full。另打印 `any_eligible`（只要 top-k 有合格候选就重排）作为诊断，不是主协议。
- **旧版评估有数据泄漏，已作废**：上一版训练脚本把 ZSL 测试集也按真值类别过滤到了 1644 行，
  导致实际只在“真值属于 upper 有资格的类”的样本上重排。那个 `66.79%` 不能当结果；新版 `evaluate_rerank.py`
  会直接拒绝 `expert rows != full rows` 的分数文件。必须用修复后的代码重新生成 upper 的 `zsl_scores.npz`。
- 其他 mask（缺左/右臂、缺腿）**暂时没有 competence 条目**，会回退成以前的全类训练；
  原因是 NTU-60 文本只写 hand/foot 不分左右，左右特异性要先用 seen 骨架的运动能量或改成
  side-agnostic 的 missing-one-arm/leg 方案再定。
- 要恢复旧的无过滤行为：把 `competence_path` 设为 `null`，或删掉该行。

## 2. 输出文件

每个专家的 `out_dir` 下：

- `run.log`：训练日志；
- `best_zsl.pt`：最好 ZSL epoch 的可训练参数（不是完整 CLIP/Shift-GCN 权重）；
- `zsl_scores.npz`：
  - `error`: 完整专家是 `[3291, 12]`；启用 competence 的专家是 `[3291, 6]`（所有测试样本，只是候选列更少），
    每一列是一个它**有资格判的** unseen 类的误差，越小越像；
  - `label`: 每个样本在 `classes` 里的列下标；若真值不属于 expert 的候选列，对应值为 `-1`（仅作占位）；
  - `label_class`: 每个样本的真实 NTU 类别 id（0-based），full 与 expert 必须一致；
  - `classes`: 每列对应的原始 NTU 类别 id（upper 为 `[3,9,12,40,47,51]`）；
  - `index`: 未过滤的 ZSL 测试顺序，full 与 expert 都必须覆盖 0..3290。

`evaluate_rerank.py` 会打印：

- `full_zsl_acc`：完整骨架专家 top-1；
- `expert_zsl_acc`：upper 专家在自己有资格判的 6 个 unseen 类（1644 个样本）上的 top-1；
- `expert_fixes` / `expert_breaks`：在真值属于 expert 候选集的 1644 个样本上，upper 单独预测相对 full 的修正/破坏；
- 主表 `cascade_top1_gate`：对每个 `k` 给 `full_recall_at_k`、`rerank_acc`、`changed_predictions`、`net_correct_samples_vs_full`。
  gate 只看 full 的 top-1 是否属于 expert 有资格的类，不使用真值决定是否启用 expert；
- 另一个表 `cascade_any_eligible_diagnostic` 仅作诊断，不能当主协议。

`full_recall_at_k` 是重排的天花板。`conditional_acc_given_recalled` 仅用于诊断，不能当最终结果。

### confidence-triggered 两候选仲裁（额外诊断，不是上面的 top1_gate）

如果设想是“full 在 top-1/top-2 之间不自信时才问专家”，用：

```bash
python tools/evaluate_confidence_gate.py \
  --full output/robust/ntu60_unseen12_full/zsl_scores.npz \
  --expert output/robust_comp/ntu60_unseen12_upper_only/zsl_scores.npz \
  --json output/robust_comp/ntu60_unseen12_confidence_sweep.json
```

规则：full 的 top-2 必须**都**属于 upper 有资格的类；用相对间隔
`(e2-e1)/(e2+e1)` 衡量“不自信”，因为两个独立专家的原始 MSE 尺度不可直接比较。
当 full 的相对间隔 ≤ τ、upper 更倾向 full 的 top-2、且 upper 的相对间隔大于 full 时，才改判为 top-2。
脚本会打印 τ 扫描；**这是在测试集上的探索性扫描，不能挑最好的 τ 直接当最终结果**，
需要固定阈值后再在验证集/新 seed 上确认。

### 多种子验证（seed 2 / 3）

`run_ntu60_pilot.py --seed N` 会把同一个 seed 传给 full 和 upper 两个独立进程。新 seed 必须**同时重训
full 和 upper**（不能继承 seed 1 的 full）。τ=0.005 是从 seed 1 的扫描里冻结下来的，新 seed 只用这个值确认，
不要每个 seed 再挑一次最好 τ：

```bash
# 可以在两个 tmux 会话里分别占用两张 3090 并行
CUDA_VISIBLE_DEVICES=0 python tools/run_ntu60_pilot.py --seed 2 \
  --full-out output/seed_sweep/seed2/full \
  --upper-out output/seed_sweep/seed2/upper \
  --report output/seed_sweep/seed2/rerank.json
CUDA_VISIBLE_DEVICES=0 python tools/evaluate_confidence_gate.py \
  --full output/seed_sweep/seed2/full/zsl_scores.npz \
  --expert output/seed_sweep/seed2/upper/zsl_scores.npz \
  --fixed-tau 0.005 \
  --json output/seed_sweep/seed2/confidence_sweep.json

# seed 3 换 CUDA_VISIBLE_DEVICES=1，输出目录换成 seed3
```

### 换 split 的探索（先做一个预注册的 NTU-60 55/5）

不要在多 split 上挑最高的结果。先只选一个标准 NTU-60 X-sub **55/5** split：
`[10,11,19,26,56]` 为 unseen（1-based A11 reading, A12 writing, A20 put on a hat,
A27 jump up, A57 touch pocket）。

- 配置：`configs/robust/ntu60_xsub_unseen5_raw.yaml`，复用同一份 `data/ntu60/NTU60_CS.npz` 和
  `semantics/ntu60_competence.json`；
- 服务器还需要 `pretrain_skeleton/save_models/ntu60_ShiftGCN_xsub_seen55_unseen5.pt`（3.68MB）；
- upper competence 在这 5 个类中覆盖 `[10,11,19]`（seen 42 类训练），missing_one_arm 覆盖 `[26,56]`（seen 13 类训练）；
- 由于 unseen 只有 5 类，任何 +1 个样本都是 0.03pp 量级；结果噪声很大，只做探索，不作为“找更强结果”的筛选。

训练 full + upper（seed1）：

```bash
python tools/run_ntu60_pilot.py \
  --config configs/robust/ntu60_xsub_unseen5_raw.yaml \
  --seed 1 \
  --full-out output/split_sweep/ntu60_55_5/full \
  --upper-out output/split_sweep/ntu60_55_5/upper \
  --report output/split_sweep/ntu60_55_5/rerank.json

python main.py --config configs/robust/ntu60_xsub_unseen5_raw.yaml \
  --mask-mode missing_one_arm --seed 1 \
  --out-dir output/split_sweep/ntu60_55_5/missing_one_arm

python tools/evaluate_confidence_gate.py \
  --full output/split_sweep/ntu60_55_5/full/zsl_scores.npz \
  --expert output/split_sweep/ntu60_55_5/upper/zsl_scores.npz \
  --fixed-tau 0.005 --json output/split_sweep/ntu60_55_5/confidence_sweep.json

python tools/evaluate_competence_lattice.py \
  --full output/split_sweep/ntu60_55_5/full/zsl_scores.npz \
  --upper output/split_sweep/ntu60_55_5/upper/zsl_scores.npz \
  --arm output/split_sweep/ntu60_55_5/missing_one_arm/zsl_scores.npz \
  --json output/split_sweep/ntu60_55_5/lattice_sweep.json
```

### 更难的预注册 split：NTU-60 X-sub 30/30（用户选定，只试这一个）

配置文件：`configs/robust/ntu60_xsub_unseen30_raw.yaml`。unseen=
`[0,1,2,6,7,8,10,12,13,15,16,18,20,21,25,26,27,31,32,33,39,42,45,47,48,51,52,55,58,59]`
（30 个类，N_test 约 8243）。

- upper competence 覆盖 21 个 unseen 类（seen 24 类训练）；
- missing_one_arm 覆盖剩下 9 个 unseen 类（seen 6 类训练）；
- 两个集合仍然完整划分 30 个类，无混合未覆盖类；
- 需要 `pretrain_skeleton/save_models/ntu60_ShiftGCN_xsub_seen30_unseen30.pt`（3.65MB），从本机上传；
- 跑完无论高低都记录；若仍不胜 full，就停止换 split / 扩专家。

```bash
python tools/run_ntu60_pilot.py \
  --config configs/robust/ntu60_xsub_unseen30_raw.yaml --seed 1 \
  --full-out output/split_sweep/ntu60_30_30/full \
  --upper-out output/split_sweep/ntu60_30_30/upper \
  --report output/split_sweep/ntu60_30_30/rerank.json

python main.py --config configs/robust/ntu60_xsub_unseen30_raw.yaml \
  --mask-mode missing_one_arm --seed 1 \
  --out-dir output/split_sweep/ntu60_30_30/missing_one_arm

python tools/evaluate_confidence_gate.py \
  --full output/split_sweep/ntu60_30_30/full/zsl_scores.npz \
  --expert output/split_sweep/ntu60_30_30/upper/zsl_scores.npz \
  --fixed-tau 0.005 --json output/split_sweep/ntu60_30_30/confidence_sweep.json

python tools/evaluate_competence_lattice.py \
  --full output/split_sweep/ntu60_30_30/full/zsl_scores.npz \
  --upper output/split_sweep/ntu60_30_30/upper/zsl_scores.npz \
  --arm output/split_sweep/ntu60_30_30/missing_one_arm/zsl_scores.npz \
  --json output/split_sweep/ntu60_30_30/lattice_sweep.json
```

## 3. 其他缺部位专家 / competence lattice 探索

同一份 Config 通过 `--mask-mode` 切换：

```text
none                 完整
upper_only           只保留上半身（mask 12–19）
missing_left_arm     mask [4,5,6,7,21,22]
missing_right_arm    mask [8,9,10,11,23,24]
missing_left_leg     mask [12,13,14,15]
missing_right_leg    mask [16,17,18,19]
missing_upper_body   mask 上半身，只留下脊柱基座+髋+腿
missing_one_arm      随机遮左臂或右臂（同一个 side-agnostic expert；numpy seed 固定）
```

例如：

```bash
python main.py --config configs/robust/ntu60_xsub_unseen12_raw.yaml \
  --mask-mode missing_left_arm --out-dir output/robust/ntu60_unseen12_missing_left_arm
```

推理时“按样本选最自信专家”尚未成为主结果：不同专家的速度误差尺度不同，直接比 MSE 或 softmax confidence 不可靠，需要校准。

### 原子动作邻居（`--neighbor-mode atom`）

先看手工原子词表的邻居是否合理：

```bash
python tools/show_atom_neighbors.py --topk 3 --classes 9 10 22 23 29 30
```

`semantics/ntu60_atoms.json` 是基于 `ntu60.csv` 动作 caption 手工标注的 60 类 coarse motion-atom
集合（42 个 atom）；`utils/atoms.py` 计算类间 Jaccard overlap。`--neighbor-mode atom` 只替换 Flora
`load_prototypes()` 里的邻居来源和权重：不用整句 CLIP cosine，改用 atom Jaccard，再用 1e-6×text cosine
打破完全相同的 atom 集合的 tie（不会改变邻居选择的 atom 主因）；VAE、loss、训练轮数、seed、仅 seen
训练都不变。

先只试 full 单模型，seed1，与已有同 seed 的 full 65.48% 对比：

```bash
python main.py --config configs/robust/ntu60_xsub_unseen12_raw.yaml \
  --mask-mode none --neighbor-mode atom --seed 1 \
  --out-dir output/atom_neighbors/ntu60_unseen12_atom_full
```

默认 `--neighbor-mode text`，旧行为不变。这个实验只验证“atom 邻居是否能改善 Flora 的语义邻域”，
不是再把多专家路由加回来。

**首轮 atom 结果 53.42% vs baseline 65.48%（-12.06pp），强负。** 它同时改了邻居选择和邻居权重（atom
Jaccard 的 top1 均值只有约0.54，4类没有共享 atom），所以还不能区分是“邻居选得差”还是“平滑被削弱”。
为此新增控制开关 `--neighbor-weight-source text`：仍用 atom Jaccard **选邻居**，但权重用原始 text cosine
在该邻居上的值，保持原 CLIP 邻域的权重尺度。控制实验：

```bash
python main.py --config configs/robust/ntu60_xsub_unseen12_raw.yaml \
  --mask-mode none --neighbor-mode atom --neighbor-weight-source text --seed 1 \
  --out-dir output/atom_neighbors/ntu60_unseen12_atom_select_text_weight
```

若这个控制版仍低于 65.48%，则 atom-neighbor 这条线停止。

### Anchored fine-grained experts：第一版 `anchored_upper`

用户指定的不变节点（手=手腕，不含 Hand/HandTip/Thumb）：

```text
anchor A = {0,1,20} (腰/脊) ∪ {5,9} (肘) ∪ {6,10} (腕) ∪ {13,17} (膝) ∪ {15,19} (脚)
           共 11 个，任何 anchored expert 都保留。
```

第一版 `--mask-mode anchored_upper` 在 A 基础上**只移除下半身非固定节点** `{12,14,16,18}`
（双髋、双脚踝）；保留 21/25 个关节，仍看见膝/脚锚点，因此它不是旧的 upper_only。
为保持文本作用范围一致，`semantics/ntu60_competence.json` 给 `anchored_upper` 配了与
`upper_only` 相同的 45 个合格类（48/12 下 39 seen / 6 unseen），用于对照“仅把上半身 view 扩成
anchored view 是否更好”。这是一个有意的受控选择，不声称它是严格最小 competence。

```bash
python main.py --config configs/robust/ntu60_xsub_unseen12_raw.yaml \
  --mask-mode anchored_upper --seed 1 \
  --out-dir output/anchor_pilot/ntu60_unseen12_anchored_upper

python tools/evaluate_rerank.py \
  --full output/robust/ntu60_unseen12_full/zsl_scores.npz \
  --expert output/anchor_pilot/ntu60_unseen12_anchored_upper/zsl_scores.npz \
  --ks 1 2 3 5 8 12 \
  --json output/anchor_pilot/ntu60_unseen12_anchored_upper_rerank.json

python tools/evaluate_confidence_gate.py \
  --full output/robust/ntu60_unseen12_full/zsl_scores.npz \
  --expert output/anchor_pilot/ntu60_unseen12_anchored_upper/zsl_scores.npz \
  --fixed-tau 0.005 \
  --json output/anchor_pilot/ntu60_unseen12_anchored_upper_confidence.json
```

注意：anchor 包含双肘/双腕，所以任何 anchored expert 都不能再“缺整条胳膊”；最多只能移除非固定
的 Hand/HandTip/Thumb。需要做 anchored 的缺手变体时先和用户确认具体删哪些可选节点。

### 第三专家 missing_one_arm 的第一版设定（探索）

- `missing_one_arm`：每条样本随机遮左臂或右臂，在 `utils.init_seed(seed)` 后由 numpy RNG 决定；训练/测试都会这样遮。
  它相当于一个 side-agnostic 缺臂专家。
- 临时 competence 条目取 `upper_only` 的**补集** 15 类
  `[5,7,8,15,16,23,24,25,26,41,42,50,56,58,59]`；其中 seen 9 类、unseen 6 类
  `[5,15,42,56,58,59]`。这不是严格的“任意缺臂仍可判”语义证明，而是第一版 routing partition：
  upper 无资格的类交给保留双腿和一条手臂的专家。
- seed1 训练命令（在服务器 `flora1` 下）：

```bash
python main.py --config configs/robust/ntu60_xsub_unseen12_raw.yaml \
  --mask-mode missing_one_arm --seed 1 \
  --out-dir output/lattice_seed1/missing_one_arm
```

训练完会得到全 3291 行的 6 列误差矩阵（classes=`[5,15,42,56,58,59]`）。
得到它和 full、upper 的 seed1 分数后，可跑三专家 competence-lattice 探索脚本：

```bash
python tools/evaluate_competence_lattice.py \
  --full output/robust/ntu60_unseen12_full/zsl_scores.npz \
  --upper output/robust_comp/ntu60_unseen12_upper_only/zsl_scores.npz \
  --arm output/lattice_seed1/missing_one_arm/zsl_scores.npz \
  --json output/lattice_seed1/lattice_sweep.json
```

它先检查 full top1/top2 两个候选是否都在 upper/arm 的 competence 里，再按相对 margin 选合格专家。
当前是 raw relative margin，还没做 accuracy calibration，阈值扫描是探索性的；最终协议要先校准再在新 seed/验证折确认。

## 4. 数据和运行环境

本目录需要：

- `data/ntu60/NTU60_CS.npz`：raw 坐标，四个键 `x_train/x_test/y_train/y_test`；
- `pretrain_skeleton/save_models/ntu60_ShiftGCN_xsub_seen48_unseen12.pt`；
- `clip-vit-large-patch14-336/`（CLIP ViT-L/14@336 的本地权重和 tokenizer）。

三项都已被 `.gitignore` 忽略，不要提交。

`use_features: False` 会运行冻结的 Shift-GCN；在 Windows 上没有原始 `shift_cuda` 扩展时会自动改用 `models/shiftgcn/torch_shift.py` 的 `grid_sample` 等价实现。Linux 服务器仍有原始 CUDA 扩展时优先用扩展。

NTU-60 raw 数据预处理（已在本机实际跑过）：

```bash
cd data/ntu60
python get_raw_skes_data.py
python get_raw_denoised_data.py
python seq_transformation.py
```

最后一个脚本只为 X-sub 生成 `NTU60_CS.npz`，并通过磁盘临时 `.npy` 分块写，避免 16GB RAM 被一次性复制撑爆。生成的坐标形状为 `x_train (40091,300,150)`、`x_test (16487,300,150)`。

## 5. 本地 4GB GPU 的提示

第一次 smoke test 用的是：

```bash
python main.py --config configs/robust/ntu60_xsub_unseen12_raw.yaml \
  --mask-mode none --out-dir output/smoke_raw_full \
  --align-iter 1 --total-iter 2 --eval-iter 2 --print-iter 1 \
  --train-batch-size 4 --test-batch-size 16 --num-worker 0
```

正式跑可用默认 batch 64（显存不够就降 `--train-batch-size` / `--test-batch-size`）；4090 / A100 等服务器更合适。`eval_iter: 10` 会很频繁，调大到 50 或 100 可显著减少评估时间，但论文最终结果要固定并报告设置。
