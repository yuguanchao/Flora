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
  ZSL 只在 **6 个有资格的 unseen 类** 上评估：`brush hair, clapping, tear up paper, sneeze/cough, nausea/vomiting, pushing`。
- 这 6 个类对应的原始 0-based 类 id 是 `[3, 9, 12, 40, 47, 51]`；完整列表在
  `semantics/ntu60_competence.json`。
- 推理时 `evaluate_rerank.py` 只在 full top-k 中**属于这 6 个类的候选**里用 upper 误差重排；
  如果 top-k 里没有有资格的候选，就保留 full 的结果。
- 其他 mask（缺左/右臂、缺腿）**暂时没有 competence 条目**，会回退成以前的全类训练；
  原因是 NTU-60 文本只写 hand/foot 不分左右，左右特异性要先用 seen 骨架的运动能量或改成
  side-agnostic 的 missing-one-arm/leg 方案再定。
- 要恢复旧的无过滤行为：把 `competence_path` 设为 `null`，或删掉该行。

## 2. 输出文件

每个专家的 `out_dir` 下：

- `run.log`：训练日志；
- `best_zsl.pt`：最好 ZSL epoch 的可训练参数（不是完整 CLIP/Shift-GCN 权重）；
- `zsl_scores.npz`：
  - `error`: 完整专家是 `[3291, 12]`；启用 competence 的专家是 `[N_exp, C_exp]`（upper 是 `[1644, 6]`），
    每一列是一个它**有资格判的** unseen 类的误差，越小越像；
  - `label`: 每个样本在 `classes` 里的列下标；
  - `classes`: 每列对应的原始 NTU 类别 id（upper 为 `[3,9,12,40,47,51]`）；
  - `index`: 该样本在**未过滤的 ZSL 顺序**中的位置（本机 full 为 0..3290，upper 只是其中 1644 个），
    用来把过滤后的 expert 行与 full 行对齐。

`evaluate_rerank.py` 会打印：

- `full_zsl_acc`：完整骨架专家 top-1；
- `expert_zsl_acc`：upper 专家在自己有资格判的 6 个 unseen 类（1644 个样本）上的 top-1；
- `expert_fixes` / `expert_breaks`：只在 expert 有分数行的样本上统计；
- 对每个 `k`：`full_recall_at_k`（真类是否在完整骨架前 k 个候选中）和 `rerank_acc`
  （只在 top-k ∩ expert 有资格的类里用 upper 误差重排；没有有资格候选就回退 full）；其他样本保持 full。

`full_recall_at_k` 是重排的天花板。`conditional_acc_given_recalled` 仅用于诊断，不能当最终结果。

## 3. 其他缺部位专家（第一轮有信号后再开）

同一份 Config 通过 `--mask-mode` 切换：

```text
none                 完整
upper_only           只保留上半身（mask 12–19）
missing_left_arm     mask [4,5,6,7,21,22]
missing_right_arm    mask [8,9,10,11,23,24]
missing_left_leg     mask [12,13,14,15]
missing_right_leg    mask [16,17,18,19]
missing_upper_body   mask 上半身，只留下脊柱基座+髋+腿
```

例如：

```bash
python main.py --config configs/robust/ntu60_xsub_unseen12_raw.yaml \
  --mask-mode missing_left_arm --out-dir output/robust/ntu60_unseen12_missing_left_arm
```

推理时“按样本选最自信专家”尚未默认启用：不同专家的速度误差尺度不同，直接比 MSE 或 softmax confidence 不可靠，需要先在验证类/验证集上校准。先看 top-k 重排是否站住。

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
