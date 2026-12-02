# F2 原生仿真窗口的手动前进速度

原生查看器增加手动模式。目标为 (vx, 0, 0)，每一控制步把当前目标交给原 F2 规划器、跟踪器和 MuJoCo。开始时暂停且速度为零。空格开始或暂停，暂停时右方向键推进一个 20 ms 控制步。W 和 S 分别加减 0.05 m/s，0 松杆回零。按 V 输入任意非负小数，再按回车提交。允许的输入上限取原检查点的前向命令上限 1.50 m/s。窗口同时显示目标和实测速度。按 Esc 退出。

## 复现

```bash
cd /home/hi/SuperMimic-Official/supermimic
bash /home/hi/SuperMimic-Official/supermimic/scripts/play_f2_local.sh \
  /home/hi/SuperMimic-Official/supermimic/outputs/f2-20261130-release-full-main \
  --contact-adapter /home/hi/SuperMimic-Official/supermimic/outputs/f2-sonic-ingress-adapter-root/contact_adapter.pt \
  --interactive
```

## 实测

用原生窗口暂停单步，依次输入 0.375、W、S 和 0。四个控制步收到的目标为 0.375、0.425、0.375 和 0.000 m/s。另在同一仿真初态，从零开始维持 50 步，然后依次执行下表中的目标，每段 150 步，实测取最后 50 步，使用界面显示精度。

| 手动目标 m/s | 末一秒实测前向均值 m/s |
| ---: | ---: |
| 0.31 | 0.351 |
| 0.36 | 0.385 |
| 0.31 | 0.403 |
| 0.00 | 0.000 |

同一个 0.31 m/s 目标，从起步和从减速接入时，实际速度不同。任意输入已接通，现有参考库和规划器的速度拟合仍有误差。原 525 步脚本例程逐字节匹配归档，248 项测试通过。F2 未通过。
