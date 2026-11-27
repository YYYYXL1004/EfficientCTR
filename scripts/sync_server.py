"""本地 Windows 与 RTX 3090 服务器一键同步工具（基于 ~/.ssh/config 的 rtx3090 免密别名）。

用法：
    python scripts/sync_server.py push    # 把本地源码和配置同步到服务器（不传大数据集和权重）
    python scripts/sync_server.py pull    # 把服务器实验摘要 summary.json 和日志拉回本地
    python scripts/sync_server.py status  # 查看服务器 GPU 占用和训练日志进度
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SERVER = os.environ.get("EFFICIENTCTR_SERVER", "rtx3090")
DEFAULT_REMOTE_DIR = os.environ.get(
    "EFFICIENTCTR_REMOTE_DIR", "/sda/data/yaoxianglin/EfficientCTR"
)


def run_checked(cmd: list[str], step_name: str, cwd: Path | None = None) -> None:
    """执行外部命令，失败时立刻抛出带步骤说明的错误。"""
    res = subprocess.run(cmd, cwd=str(cwd) if cwd else None)
    if res.returncode != 0:
        raise SystemExit(f"[失败] {step_name} 出错，退出码: {res.returncode}")


def do_push(server: str, remote_dir: str) -> None:
    """打包本地轻量源码（跳过缓存、大数据集与权重），上传到服务器并解压。"""
    tmp_tar = Path(tempfile.gettempdir()) / "efficientctr_code_sync.tar.gz"
    try:
        print("[1/3] 正在打包本地源码 (models / scripts / configs / tests / docs)...")
        run_checked(
            [
                "tar",
                "--exclude=__pycache__",
                "--exclude=*.pyc",
                "-czf",
                str(tmp_tar),
                "models",
                "scripts",
                "configs",
                "tests",
                "docs",
                "README.md",
                "requirements.txt",
            ],
            "tar 打包本地源码",
            cwd=REPO_ROOT,
        )

        print(f"[2/3] 正在上传到 {server}:{remote_dir} ...")
        run_checked(
            ["scp", "-o", "BatchMode=yes", str(tmp_tar), f"{server}:{remote_dir}/_code_sync.tar.gz"],
            "scp 上传源码包",
        )

        print("[3/3] 正在服务器端解压并清理临时包...")
        run_checked(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                server,
                f"cd {remote_dir} && tar -xzf _code_sync.tar.gz && rm -f _code_sync.tar.gz",
            ],
            "ssh 远端解压",
        )
        print(f"同步完成！代码已更新到 {server}:{remote_dir}")
    finally:
        if tmp_tar.exists():
            tmp_tar.unlink()


def do_pull(server: str, remote_dir: str) -> None:
    """只从服务器拉回轻量的实验摘要（summary.json）和训练日志，不拉取大权重文件。"""
    tmp_tar = Path(tempfile.gettempdir()) / "efficientctr_logs_sync.tar.gz"
    try:
        print("[1/2] 正在服务器打包实验摘要与训练日志（自动排除 .pt/.model 大权重）...")
        run_checked(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                server,
                f"cd {remote_dir} && tar -czf _logs_sync.tar.gz --ignore-failed-read runs/*/summary.json runs/*/resolved_config.json runs/batch_logs/*.log",
            ],
            "远端打包日志",
        )
        run_checked(
            ["scp", "-o", "BatchMode=yes", f"{server}:{remote_dir}/_logs_sync.tar.gz", str(tmp_tar)],
            "scp 拉取日志包",
        )
        subprocess.run(
            ["ssh", "-o", "BatchMode=yes", server, f"rm -f {remote_dir}/_logs_sync.tar.gz"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        print("[2/2] 正在解压到本地 runs/ 目录...")
        run_checked(["tar", "-xzf", str(tmp_tar)], "本地解压日志", cwd=REPO_ROOT)
        print("拉取完成！结果已保存到本地 runs/ 下的 summary.json 和 batch_logs/")
    finally:
        if tmp_tar.exists():
            tmp_tar.unlink()


def do_status(server: str, remote_dir: str) -> None:
    """查看服务器各张 3090 的显存占用与最新训练日志尾行。"""
    print(f"正在查看服务器 ({server}) GPU 占用与最新训练日志...")
    run_checked(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            server,
            f"nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv && echo '--- 最新日志 ---' && tail -n 6 {remote_dir}/runs/batch_logs/*.log",
        ],
        "查看服务器状态",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="本地与 RTX 3090 服务器一键同步脚本")
    parser.add_argument("action", choices=["push", "pull", "status"], help="同步动作：push / pull / status")
    parser.add_argument("--server", default=DEFAULT_SERVER, help="SSH 主机别名或 user@ip，默认 rtx3090")
    parser.add_argument("--remote-dir", default=DEFAULT_REMOTE_DIR, help="服务器项目路径")
    args = parser.parse_args()

    if args.action == "push":
        do_push(args.server, args.remote_dir)
    elif args.action == "pull":
        do_pull(args.server, args.remote_dir)
    elif args.action == "status":
        do_status(args.server, args.remote_dir)


if __name__ == "__main__":
    main()
