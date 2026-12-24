# 手动文本簇 pilot（NTU-60 48/12）

这是 Flora 的一个探索性分支：只改语义对齐和 deciding 阶段的损失，不加网络模块，不改 VAE / DiT / 推理候选集。

## 做了什么

- `semantics/ntu60_manual_clusters_k10.json`：人工按类名分的 10 个簇，每簇大小
  `[4,4,7,9,8,3,8,8,2,7]`，覆盖 60 个类且每簇含 seen 类。每个类是一个点，不看 test 预测。
- 加 `--cluster-path` 后：
  1. **不再做 neighbor-aware semantic smoothing**：每个类的锚点是原始 CLIP 文本特征，
     `self.attuned_semantics = class_embeddings.clone()`；
  2. **簇级粗对齐**（phase 1）：同一簇的原始文本 token 特征求平均得到簇原型，每个骨架样本额外
     对齐到自己所在簇的原型；损失使用原来的 μ / logvar MSE 形式：
     `L_coarse = λ_c * (MSE(μ_s, μ_cluster) + MSE(logvar_s, logvar_cluster))`；
  3. **簇内细 margin**（phase 2，flow 决策分数）：对训练样本的真实类 A 和同簇其他类 B，
     用和推理完全相同的固定时间步速度误差 e(s,c)，要求
     `(e_B - e_A)/(e_B + e_A + 1e-8) >= γ`，否则 hinge 惩罚。
     所有类（含同簇 unseen）都可是竞争者；没有负采样、也不改网络。
- 推理不变：`predict_zsl` 仍用 raw text anchors 对 unseen 候选全部打分，argmin 速度误差；
  不先硬分簇，不把候选限制到簇内。GZSL 的输出未作额外结构改动。
- 默认值仅为 first-look，未调过：`cluster_align_weight=0.1`、`cluster_margin_weight=0.1`、
  `cluster_margin=0.01`。`--cluster-margin-weight 0` 或 `--cluster-align-weight 0` 可拆分两种作用。

## 跑合并 pilot（NTU-60 48/12，seed 1）

```bash
python main.py --config configs/robust/ntu60_xsub_unseen12_raw.yaml \
  --mask-mode none --seed 1 \
  --cluster-path semantics/ntu60_manual_clusters_k10.json \
  --out-dir output/cluster_k10/ntu60_unseen12_full
```

只需看最后的 `Best ZSL Results`，与原始 full baseline 65.48% 比。若要分开粗/细：

```bash
# 仅簇级粗对齐
... --cluster-margin-weight 0 --out-dir output/cluster_k10/coarse_only

# 仅簇内 margin
... --cluster-align-weight 0 --out-dir output/cluster_k10/margin_only
```

输入输出与旧版一致：`output/.../run.log`、`best_zsl.pt`、`zsl_scores.npz`。
本地只做了 feature-path 4-iteration smoke（能跑通、loss finite、ZSL 分数保存）；
这是未训练收敛的 smoke，准确率无意义。真实 raw 训练需在 GPU 服务器跑。

## 注意

- 人工分簇是对照式探索，不是已确认的 novelty；若 merged 版赢，需要再拆 coarse/margin
  并做随机等大簇对照与多 seed，不能在 test 上调 K / margin / 分簇。
- 手动簇是按语义先验固定；请勿看测试集错分后反复改簇成员。
