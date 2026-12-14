"""被评测项目的快照：把每个子仓库固定到某个提交，导出到独立目录。

评测题的标准答案只对某个代码版本成立。被评测项目一改动，答案就可能失效，
前后两次的分数也就失去了可比性。所以评测时不直接分析工作目录，而是用
`git archive` 把每个仓库在指定提交时的已跟踪文件导出成快照，所有运行都基于这份快照。

快照的特点：
- 内容只由“仓库 + 提交”决定，与工作区是否有未提交修改、是否新增日志或依赖缓存无关；
- 只包含已跟踪文件，不包含 node_modules、target、日志等，评测更稳定；
- 目录名带配置的哈希，换了提交就会导出新快照，旧快照保留，便于对比。

快照放在被评测项目之外（默认 ~/.cache/codechat-evals/），且最后一级目录用项目原来的名字，
形如 ~/.cache/codechat-evals/07b2a76ef8/niejiang-CodeChatAgent。若放在项目内部，
模型看到“真实项目/evals/.snapshots/xxx”这样的路径，会认为题目路径写错，退回上级去打开真实项目。
"""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SNAPSHOTS_DIR = Path.home() / ".cache" / "codechat-evals"


@dataclass(frozen=True)
class RepoPin:
    """一个固定到提交的仓库：source 下的 path 子目录是 git 仓库，commit 为固定的提交。"""

    path: str
    commit: str
    include: str | None = None  # 只导出仓库中的这个子目录（如大仓库里的某个项目）
    # 为 True 时把 include 子目录的内容直接放在快照的 path 下，不保留它在原仓库中的上级目录。
    # 否则快照路径会形如 .../项目名/evals/.snapshots/xxx/上级目录/项目名，模型会以为路径重复写错而“纠正”成真实项目。
    flatten: bool = False


@dataclass(frozen=True)
class ProjectSpec:
    name: str
    source: Path
    repos: tuple[RepoPin, ...]
    root: str = "."  # 快照中作为被分析项目根目录的子路径

    @classmethod
    def from_dict(cls, data: dict[str, Any], base: Path) -> "ProjectSpec":
        source = Path(data["source"]).expanduser()
        if not source.is_absolute():
            source = (base / source).resolve()
        repos = tuple(RepoPin(str(r["path"]), str(r["commit"]), r.get("include"), bool(r.get("flatten", False)))
                      for r in data["repos"])
        return cls(data["name"], source, repos, data.get("root", "."))

    def digest(self) -> str:
        # flatten 只在开启时计入，已有快照的目录名保持不变。
        payload = json.dumps([[r.path, r.commit, r.include] + (["flatten"] if r.flatten else []) for r in self.repos],
                             sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:10]

    def dirname(self) -> str:
        """快照中项目目录的名字：沿用原项目的目录名，让路径看起来就是一个普通项目。"""
        if len(self.repos) == 1 and self.repos[0].include and self.repos[0].flatten:
            return Path(self.repos[0].include).name
        return self.source.name


def _git(repo: Path, *args: str) -> bytes:
    result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError(f"git {' '.join(args)} 失败（{repo}）：{result.stderr.decode(errors='replace').strip()}")
    return result.stdout


def ensure_snapshot(spec: ProjectSpec, snapshots_dir: Path = SNAPSHOTS_DIR) -> Path:
    """导出快照（已存在则直接复用），返回被分析项目的根目录。"""
    target = snapshots_dir / spec.digest() / spec.dirname()
    # 完成标记放在项目目录之外，不会出现在模型看到的文件列表里。
    done_marker = target.parent / ".snapshot-complete"
    if not done_marker.exists():
        target.mkdir(parents=True, exist_ok=True)
        for pin in spec.repos:
            repo = (spec.source / pin.path).resolve()
            if pin.include and pin.flatten:
                # “提交:子目录”导出的是该子目录本身的内容，不带上级路径。
                args = ["archive", "--format=tar", f"{pin.commit}:{pin.include}"]
            else:
                args = ["archive", "--format=tar", pin.commit] + ([pin.include] if pin.include else [])
            data = _git(repo, *args)
            destination = (target / pin.path).resolve()
            destination.mkdir(parents=True, exist_ok=True)
            with tarfile.open(fileobj=io.BytesIO(data)) as archive:
                archive.extractall(destination, filter="data")
        done_marker.write_text(json.dumps([[r.path, r.commit] for r in spec.repos]), encoding="utf-8")
    root = (target / spec.root).resolve()
    if not root.is_dir():
        raise RuntimeError(f"快照中不存在项目根目录：{root}")
    return root


def current_heads(source: Path, paths: list[str]) -> dict[str, dict[str, Any]]:
    """查看各仓库当前的提交和未提交修改数量，用于新建或更新评测集时固定版本。"""
    heads = {}
    for path in paths:
        repo = source / path
        commit = _git(repo, "rev-parse", "--short", "HEAD").decode().strip()
        dirty = len([line for line in _git(repo, "status", "--porcelain").decode().splitlines() if line])
        heads[path] = {"commit": commit, "dirty_files": dirty}
    return heads
