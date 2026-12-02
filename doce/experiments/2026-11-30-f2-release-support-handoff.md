# F2 实测双支撑收步

从[仅左转圆弧组](2026-11-30-f2-curved-turn-references.md)出发，复用原停步素材先减速。候选播放至少 0.24 s 后，收到持续零指令、两只脚都实测接触且实测平动速度低于 0.12 m/s 时，尝试原双支撑停步桥。桥仍检查双脚速度与反解可行性，锁住实测的两个世界足位和足底方向。末端骨盆在双脚之间，根朝向去除倾斜分量，以五次曲线过渡到站立目标。当前停步素材以一个已验证可行的过渡替换，桥完成进入站立。该开关默认关闭。另比较允许接续时的速度上限放宽到 0.18 m/s。

| 走中松杆 | 主躯干倾角均值 | 留出躯干倾角均值 | 末半秒站立关节 RMS 主／留出 |
| --- | ---: | ---: | --- |
| 原录制收步 | 11.49° | 5.17° | 0.254／0.270 rad |
| 0.12 m/s 接续 | 9.29° | 5.12° | 0.208／0.212 rad |
| 0.18 m/s 接续 | 9.29° | 5.12° | 0.208／0.212 rad |

主初态满足原躯干倾角至少下降 20% 的对照条件，留出原来已满足。原联合主／留出在斜走后松杆的躯干倾角为 11.71°／11.16°，0.12 m/s 组降到 6.36°／6.01°。放宽至 0.18 m/s 在主初态更早接管其间的两次收步，也改变了后续斜走的物理起点。选择 0.12 m/s 做完整复核。

## 复现

在仅左圆弧组的完整配置上加 --release-support-handoff True，保留 --contact-stop-duration 0.40 --contact-stop-max-foot-speed 0.25 --contact-stop-capture True。完整归档为 outputs/f2-20261130-release-full-{main,holdout}。双支撑触发和过速拒绝覆盖在 test_release_handoff_requires_slow_measured_double_support。0.12／0.18 的先行规划路线只跑 stand_start 和 walk_start，归档为 outputs/f2-20261130-release-handoff-{0.12,0.18}-{main,holdout}。

## 完整复核

走中松杆末半秒实际平动速度由 0.025／0.022 降至 0.007／0.003 m/s。斜走后松杆末半秒为 0.011／0.010 m/s。两初态原三档和连续换速子集均过，站起和走中两条 F1 各自与基线逐字节相同。248 项单元测试通过。

全套旧指标由 11／10 项失败变为 12／11 项。前一次由右转松杆后，接入更方正的低速双支撑，主／留出随后右斜走实测横速却为 +0.068／+0.078 m/s，出现反向。留出左斜走横速 −0.034 m/s 也反向。该方式解决末段实际站稳和主初态躯干子项，启用两次收步后斜走的闭环方向退化。保留独立开关用于接触条件和收步诊断。F2 未通过。

## MuJoCo 原生窗口

在本机图形桌面终端运行。命令从归档读取实验配置、启动同一路线并实时推进 MuJoCo。空格开始和暂停，暂停时右方向键推进一个 20 ms 控制步。鼠标拖动改变视角，滚轮缩放。窗口左上角显示当前阶段、三轴目标与实测速度。按 Esc 结束运行。

```bash
cd /home/hi/SuperMimic-Official/supermimic
bash /home/hi/SuperMimic-Official/supermimic/scripts/play_f2_local.sh \
  outputs/f2-20261130-release-full-main \
  --contact-adapter outputs/f2-sonic-ingress-adapter-root/contact_adapter.pt
```

默认打开站立起步联合场景。加 `--case multispeed_profile` 检查连续换速，或加 `--case walk_start` 检查走中接入与收步。X11 没有活动显示器时，脚本使用本地 Xephyr 临时显示，退出后关闭该显示。使用原归档配置重跑的 525 步轨迹与归档逐字节一致。
