# Genesis 双 Franka：平放布袋与软体玩具熊

保存当前完整操作记录：布袋平放在桌上，左臂夹住一根提带并提起布袋，右臂抓起软体熊、移动到袋口并直接松手；随后同一只右臂夹住悬挂的另一根提带，再向上提起。袋子由两片布沿侧边和底边缝合，没有箱形底面；使用可变形布料与软体接触仿真。

**最新结果：右臂重新夹住悬挂提带，并将同一块带子材料上提约 15 cm（实测 0.149975 m）。** 左臂保持原有控制命令，继续握住另一根提带；新增动作使用实际指爪接触，没有固定布料节点。详见 [上提结果与独立检查](media/strap-lift-result.json)。

原来的直接松手结果保留在 [松手记录](media/release-result.json)：两指实际张开到约 0.039992 m / 0.039995 m。松手和新增提带动作均未以熊的质心或入袋比例作为前提；本记录不代表已经验证熊完全装入袋中。

## 视频和 initial 4 views

- [最新完整流程视频（66.85 秒，含松手后夹带上提）](media/full-process-with-strap-lift.mp4)
- [新增夹带上提片段（9.25 秒）](media/strap-lift.mp4)
- [上提完成后的近景](media/strap-lift-final-detail.png)
- [新视频的帧数、来源与拼接校验](media/full-process-with-strap-lift.json)
- [保留的原完整流程视频（57.6 秒，以松手结束）](media/full-process.mp4)
- [原来的松手片段](media/direct-release.mp4)
- [松手后的近景](media/release-final-detail.png)
- [四张初始图与相机记录](media/initial_views/)

| 斜前方 | 俯视 |
| --- | --- |
| ![斜前方](media/initial_views/initial_01_perspective.png) | ![俯视](media/initial_views/initial_02_top.png) |
| 侧面 | 背面 |
| ![侧面](media/initial_views/initial_03_side.png) | ![背面](media/initial_views/initial_04_back.png) |

这四张图使用之前熊穿衣项目 [four-view-genesis 的相机参数](https://github.com/Chloe-Jinlei/four-view-genesis/blob/049bc52b471baf13e6a949e5ad5015d115927560/simulate.py#L119-L128)：相同位置、朝向、视场角，分辨率提高到 1600×1000，保留原 8:5 比例。图像来自当前仿真的同一个 time=0 状态；导出时未推进物理。侧面视角中机械臂遮挡了熊，背面有部分遮挡，未为构图移动实体。历史视频保留运行时原有的主相机视角。

## 记录的流程及恢复边界

视频由实际仿真渲染片段拼接，包含以下来源；它不是一次没有中断的连续计算。

| 片段 | 视频范围 | 来源与恢复方式 |
| --- | --- | --- |
| 初始、提袋、抓熊、移动到袋口 | 0–47.30 s | `flat_full_17`，取前 946 帧，源状态至约 46.815 s |
| 入袋调整 | 47.30–52.75 s | `final_stage_18`，由保存位置与估计速度重新初始化 |
| 袋口调整 | 52.75–56.70 s | `final_stage_19`，恢复 stage 18 原生 IPC 保存状态 |
| 直接松手（原版本结束） | 56.70–57.60 s | `final_stage_20`，恢复 stage 19 原生 IPC 保存状态，计算 0.8 s |
| 同一右臂夹住悬挂提带并上提 | 57.60–66.85 s | `final_stage_21`，恢复 stage 20 的原生 IPC 第 1982 帧；新增录像 185 帧／9.25 s，实际计算 8.535 s |

stage 21 第一次闭爪时，单指接触力达到约 8.803 N，触发原有 8 N 限制并暂停。实际记录随后显式恢复，机械臂原地保持 0.15 s，让接触反力下降，再用 0.8 s 完成更缓慢的闭爪，随后上提并保持。失败闭爪、暂停和恢复均保留，没有删除该尝试或放宽接触限制。原始命令顺序见 [strap-lift-commands.json](workflow/strap-lift-commands.json)。

最新视频以原始 20 fps、960×720 录像直接拼接，逐帧验证解码内容和顺序；没有重新编码、加速、补帧或删帧。原始录像中的重启帧和阶段结束抓拍也保留，因此录像时长与物理计算时间有所不同。

原始 `flat_full_17` 后续曾触发接触力矩限制，完整原始报告保留在数据包中；该失败尾段未放进最新拼接视频。stage 18 也保留了原始停止/恢复记录。stage 19–21 恢复了原生 IPC 位置、速度和保存的接触历史，但 Genesis 刚体求解器缓存等状态需要重建，因此不声称跨进程的整个场景逐位连续。原流程和文件校验信息见 [workflow.json](workflow.json)，新增拼接边界与校验见 [新视频记录](media/full-process-with-strap-lift.json)。

## 获取代码、运行环境和保存状态

代码、最终模型、纹理、视频及初始图片在 Git 中。较大的引擎源码、原生库和完整运行证据在 [v1.0.0-direct-release](https://github.com/Chloe-Jinlei/genesis-franka-cloth-bag-release/releases/tag/v1.0.0-direct-release)；下载脚本按 [SHA-256 清单](environment/release-assets.json) 验证文件。

新增 stage 21 的原始录像、完整状态、命令、接触记录与独立检查另保存在 [v1.1.0-strap-lift](https://github.com/Chloe-Jinlei/genesis-franka-cloth-bag-release/releases/tag/v1.1.0-strap-lift) 的 `strap-lift-stage21-evidence.tar.gz`，校验值见 [新增证据清单](environment/strap-lift-assets.json)。它不会替换原来的四个运行目录。

要求：Linux x86_64、CPython 3.12、glibc ≥ 2.34、支持所需 CUDA 版本的 NVIDIA GPU/驱动，以及 EGL/OpenGL。此版本在 RTX 5070 Laptop GPU 上运行。使用 Genesis 1.4.3（源码提交 `ffd119c30118ebb9745fc009349efb2112a8cb76`）、pyuipc 0.0.29、Torch 2.14.0+cu130；原生 pyuipc 组件基于 CUDA 12.8 构建。Python 包版本记录在 [锁定清单](environment/python-packages.lock)。

先安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)，然后：

```bash
git clone https://github.com/Chloe-Jinlei/genesis-franka-cloth-bag-release.git
cd genesis-franka-cloth-bag-release
bash scripts/setup_environment.sh
.venv/bin/python scripts/fetch_release.py --group evidence
.venv/bin/python scripts/restore_runtime.py --group evidence
```

恢复后四个原始运行目录位于 `teddy_bag_flat_start/runs/`，包括保存状态、配置、命令、报告、原始渲染片段和当时的源代码副本；stage 18–20 的原生保存状态放在各运行目录下的 `native_workspace/`。历史报告保留原机器路径作为来源记录；恢复代码优先使用仓库内相对路径。

需要检查新动作的全部原始证据时，另行下载 [stage 21 数据包](https://github.com/Chloe-Jinlei/genesis-franka-cloth-bag-release/releases/download/v1.1.0-strap-lift/strap-lift-stage21-evidence.tar.gz)，按新增清单核对 SHA-256 后，在仓库根目录解压；内容位于 `teddy_bag_flat_start/runs/final_stage_21/`。下面的提带复现入口只需要原有 stage 20 断点，不依赖下载 stage 21 的计算结果。

## 运行与重新导出

从已发布的 stage 20 松手断点，重新计算新增的右臂夹带上提动作：

```bash
./run.sh strap-lift --output runs/repeated_strap_lift --dry-run
./run.sh strap-lift --output runs/repeated_strap_lift
```

入口读取 [记录的完整命令顺序](workflow/strap-lift-commands.json)，输出保存在仓库根目录的 `runs/repeated_strap_lift/`；已有目录不会覆盖。`--dry-run` 只检查输入，不启动仿真。对于记录中首次闭爪的已知停止，只有实际暂停原因与 `expected_error` 完全一致，并且下一条是显式 `resume`，才继续原地缓和及后续动作。其他错误、预期停止未出现或原因不同，都会停止复现并保存非零退出状态；接触阈值保持不变，失败事件保留在报告及命令追踪中。

从已经发布的 stage 19 保存状态重新执行最后松手：

```bash
./run.sh release --output runs/repeated_release
```

从初始状态运行 Full17 原始自动流程：

```bash
./run.sh --task full --config config.json --output fresh_full17
```

这个入口的输出保存在 `teddy_bag_flat_start/runs/fresh_full17/`。它运行原始自动控制器，仍可能在接触限制处停止；它不会自动接上后续交互调整。复现记录的调整命令可用：

```bash
./run.sh recorded --stage all --output runs/recorded_stages --dry-run
./run.sh recorded --stage all --output runs/recorded_stages
```

`18`、`19`、`20` 或 `all` 各自从发布的对应源状态开始，`all` 不会把新算的 stage 18 输出当作 stage 19 输入。触发物理限制会保留非零退出状态；这不是把限制停止伪装为成功的回放。

重新导出四个初始视角（需要 GPU，不执行物理步）：

```bash
.venv/bin/python scripts/render_initial_views.py --output runs/new_initial_views
```

环境检查：

```bash
.venv/bin/python scripts/check_environment.py --gpu
```

已在当前机器检查文件完整性、资源路径、机器人模型与四视角初始状态一致性，并实际执行了记录中的松手和夹带上提动作。上提的独立检查确认同一材料区域仍处于指垫之间、上提约 15 cm，并保留左臂命令；这不构成熊完全入袋的验证。没有在另一台干净机器上验证全新安装，也不保证不同 GPU/驱动下的动力学逐位一致。

## 物理模型与文件范围

布袋采用薄壳布料、两片布共享 U 形缝边，底部没有额外宽度；当前等效参数为 E=10 MPa、弯曲刚度 1e-5、摩擦系数 0.65。玩具熊采用可变形实体模型，E=18 kPa。参数用于近似柔软、较难拉伸的棉麻布与填充玩具，并非实物材料标定。完整参数以 [config.json](teddy_bag_flat_start/config.json) 和原生材质初始化代码为准。

仓库包含当前流程所用模型和冻结源码，以及更早的建模辅助脚本。运行现有场景无需重新生成模型。`build_flat_bag.py` 的历史输入已随模型提供；早期其他建模脚本仅保留作来源记录。公开包没有包含所有历史失败尝试、虚拟环境或用户原始参考照片。

第三方许可证保留在 [third_party](third_party/)、[Franka 模型目录](teddy_bag_flat_start/assets/franka_meshes/) 及各依赖发布包中。
