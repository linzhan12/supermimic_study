# F2 以支撑足为高度基准训练摆脚适配

原 motion actor、世界模型和 F1 权重冻结。两组使用同一结构和训练窗。沿用骨盆位移输入，适配关节由八个髋踝通道扩至十个，新增左右膝。仅对第二组加权 1.5 的摆动净空损失。名义两帧均为单支撑、摆脚参考足点比支撑足高 16 mm 以上时，惩罚实际预测的相对高度低于参考减 8 mm 的部分。修正上限 0.10 rad。

三路训练初态的 stand_start、steady_forward 和 multispeed_profile 共 858 个窗口，留出主体 286 个窗口。本机 GPU 训练 420 次，两组使用同一采样和 16 步模型时域。

| 留出预测损失 | 无修正共同起点 | 十通道控制组 | 加净空损失组 |
| --- | ---: | ---: | ---: |
| 指令 | 0.4315 | 0.2072 | 0.2552 |
| 支撑滑移 | 0.1231 | 0.1202 | 0.1135 |
| 净空 | 0.5601 | 0.6884 | 0.2812 |

全时域实际控制中，净空组主／留出分别有 33／31 项旧验收失败，控制组为 34／24 项，原位移头只作用于方向时为 15／14 项。净空头中档实测前向降至 0.211／0.194 m/s，三档出现重复着地和过短跨步。两组 F1 站立和行走轨迹均逐字节一致。世界模型里的净空收益没有转化为全场景的实际收益。

固定参考带中仅在指定片段启用两组新头，片段前轨迹逐行相等。中档左足鞋底峰值主／留出由 12／9 mm 变为 16／16 mm，前速由 0.293／0.316 降至 0.246／0.240 m/s。左斜走主初态仍只有近地擦步。留出右足峰值约由 0 增至 6 mm，侧速由 +0.161 降至 +0.147 m/s。该训练对照暂不进入默认 F2 路由。**F2 未通过。**

## 复现

从 supermimic 目录按 [40 mm 组](2026-11-30-f2-swing-clearance-references.md)运行三用例，使用 --prediction-audit-stride 4 和 --planned-only True。额外主体 walk3_subject3 和 walk2_subject4 的站立／走中帧分别为 20／250 与 20／260。

~~~bash
OMP_NUM_THREADS=2 WANDB_MODE=disabled .venv/bin/python scripts/train_f2_contact_adapter.py \
  --checkpoint-dir logs/SuperMimic-GenCoord-G1/2026-11-17_17-55-41 \
  --motion-file ../data/lafan1_official/walk1_subject1.npz \
  --train outputs/f2-20261130-lift40-audit-{main,alt3,alt4}/{stand_start,steady_forward,multispeed_profile}_prediction.pt \
  --validation outputs/f2-20261130-lift40-audit-holdout/{stand_start,steady_forward,multispeed_profile}_prediction.pt \
  --include-replans --preview-displacement --include-knees --swing-weight 1.5 \
  --steps 420 --batch 32 --horizon 16 --limit-rad 0.10 --command-weight 2 \
  --output-dir outputs/f2-20261130-adapter-swing
~~~

控制组权重 0。全量实验启用两组各自的 --contact-adapter 和 --adapt-ranking True，关 --adapter-steering-only，结果在 outputs/f2-20261130-head-{control,swing}-{main,holdout}。固定带以原 40 mm 组按步距 1 采样，归档于 f2-20261130-head-tape-*。回放加 --fixed-plan-dir，关 --adapt-ranking，在各自用例用 --adapter-probe-phases 只选 left_diagonal 或 forward。固定两组位于 f2-20261130-fixed-{control,swing}-{diagonal,medium}-*。
