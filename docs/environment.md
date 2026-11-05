# 环境配置与 3090 服务器同步指南（人话版）

> 一句话分工：**本地 Windows 笔记本只写代码、看文档、跑几秒钟的单元测试；真正洗数据和训模型全丢给 3090 Linux 服务器。**

---

## 一、两边的环境现状（已经全部配好，不用重装）

| 机器 | 路径 | Python 环境 | 用途 |
| --- | --- | --- | --- |
| **本地 Windows** | `d:\Y的文件\A实习\EfficientCTR` | `D:\Conda\envs\ctr\python.exe`（PyTorch 2.5.1 CPU） | 改代码、读注释、跑本机单测、Git 提交 |
| **RTX 3090 服务器** | `/sda/data/yaoxianglin/EfficientCTR` | `~/anaconda3/envs/ctr/bin/python`（PyTorch 2.5.1 + CUDA 12.4 + FuxiCTR 2.3.10 + Polars 1.44.2） | 跑 KuaiRand-1K 全量数据与 GPU 训练测速 |

> **关键兼容坑（记一句就行）**：FuxiCTR 2.3.10 依赖 `polars < 2.0`（2.0 删掉了 `scan_csv(dtypes=...)` 参数），`requirements.txt` 里已经锁死 `polars>=1,<2`，不要手贱升级 Polars。

---

## 二、日常同步的 3 条神命令（已配好 `rtx3090` 免密登录）

本机 `~/.ssh/config` 已经加好了 `rtx3090` 别名，日常完全不用输密码，在项目根目录 PowerShell 直接敲：

```powershell
# 1. 本地改完代码/配置后，1 秒推到服务器（只传源码，绝不传大数据集和大权重）
.\scripts\sync_server.ps1 push

# 2. 随时看服务器 6 张 3090 哪张空着 + 后台训练跑到了第几轮
.\scripts\sync_server.ps1 status

# 3. 跑完后把实验成绩单（summary.json）和日志拉回本地看（自动跳过大权重 .pt）
.\scripts\sync_server.ps1 pull
```

> 底层原理：Windows PowerShell 5.1 遇到无 BOM 的 UTF-8 中文脚本会乱码报错，所以 `sync_server.ps1` 只是一个 6 行纯 ASCII 启动壳，真正逻辑都在纯 UTF-8 的 [sync_server.py](../scripts/sync_server.py) 里。

---

## 三、在 3090 服务器上跑实验的标准套路

连上服务器后（直接 `ssh rtx3090`）：

```bash
cd /sda/data/yaoxianglin/EfficientCTR
PY=~/anaconda3/envs/ctr/bin/python

# 1. 先看哪张卡空着（比如 GPU 0/1 空着）
nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv

# 2. 跑单元测试（验证防穿越 & RankMixer 数学正确性）
$PY -m unittest discover -s tests -v

# 3. 挂后台跑一个全量实验（就算关电脑/断 SSH 也不会停！）
CUDA_VISIBLE_DEVICES=0 nohup $PY scripts/run_longctr.py --expid RankMixer_nohist \
  </dev/null > runs/batch_logs/gpu0_RankMixer_nohist.log 2>&1 &

# 4. 实时盯训练日志
tail -f runs/batch_logs/gpu0_RankMixer_nohist.log
```

> **为什么不用 5090 而用 3090？**
> CTR 精排模型比大模型轻得多，全量 928 万样本开 BF16 混合精度只吃 4~5 GB 显存，3090 单卡 7~30 分钟就能跑完一个模型；而 5090 强依赖 PyTorch ≥ 2.7 + CUDA 12.8，容易踩离线环境兼容坑，3090 又快又稳。
