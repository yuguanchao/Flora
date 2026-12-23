# Flora 缺部位专家实验（NTU-60 48/12，先做 ZSL）

这个分支在完整骨架 Flora 的基础上增加了：

1. 原始坐标模式下，按固定身体部件把某些关节置零的 `--mask-mode`；
2. 每个专家训练到最好 epoch 时，保存可复训权重和**逐样本、逐类误差矩阵**；
3. 读取 `full` 与 `upper_only` 两个专家的误差矩阵，做 `full top-k → upper rerank` 分析；
4. Windows 无 `shift_cuda` 扩展时的纯 PyTorch Shift 实现（只用于冻结的 Shift-GCN 特征提取）；
5. NTU-60 原始 `.skeleton` 到 `data/ntu60/NTU60_CS.npz` 的内存友好预处理。

## 1. 第一轮只跑两个专家

从仓库根目录执行（Windows PowerShell / Linux bash 都可）：

```bash
python tools/run_ntu60_pilot.py
```

它等价于按顺序跑：

```bash
python main.py --config configs/robust/ntu60_xsub_unseen12_raw.yaml \
  --mask-mode none --out-dir output/robust/ntu60_unseen12_full

python main.py --config configs/robust/ntu60_xsub_unseen12_raw.yaml \
  --mask-mode upper_only --out-dir output/robust/ntu60_unseen12_upper_only

python tools/evaluate_rerank.py \
  --full output/robust/ntu60_unseen12_full/zsl_scores.npz \
  --expert output/robust/ntu60_unseen12_upper_only/zsl_scores.npz \
  --ks 1 2 3 5 8 12 \
  --json output/robust/ntu60_unseen12_rerank.json
```

`upper_only` 表示只保留上半身：把髋/腿关节 `12–19` 的坐标置零。

## 2. 输出文件

每个专家的 `out_dir` 下：

- `run.log`：训练日志；
- `best_zsl.pt`：最好 ZSL epoch 的可训练参数（不是完整 CLIP/Shift-GCN 权重）；
- `zsl_scores.npz`：
  - `error`: `[N_test, 12]`，每一列是一个 unseen 类的速度误差，越小越像；
  - `label`: `[N_test]`，unseen 候选列表内的下标；
  - `classes`: `[12]`，每列对应的原始 NTU 类别 id；
  - `index`: `[N_test]`，原始 zsl 数据顺序，用来核对 full/expert 样本对齐。

`evaluate_rerank.py` 会打印：

- `full_zsl_acc`：完整骨架专家 top-1；
- `expert_zsl_acc`：upper 专家自己在 upper-only 输入上的 top-1；
- 对每个 `k`：`full_recall_at_k`（真类是否在完整骨架前 k 个候选中）和 `rerank_acc`（只在 top-k 中用 upper 误差重排后的准确率）。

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
