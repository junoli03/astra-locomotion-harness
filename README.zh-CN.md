# Astra Locomotion Harness

[English](README.md) · [安装仿真环境](docs/simulator.md) · [接入自己的房间和任务](docs/scenes.md)

让宇树 G1 在 Isaac Sim 里找物。首次运行会自动生成一间带有红箱子、蓝箱子和架子的房间。默认任务是 **Find the red box and walk up to it.**

## Quick Start

准备一台带 NVIDIA RTX 显卡的 Linux 机器，安装带 libx264 的 FFmpeg，激活已安装 Isaac Sim 5.1 和 OmniGibson 的 Python 3.11 环境。新机器先按[环境安装指南](docs/simulator.md)操作。还需要单独取得支持多图和结构化输出的 `gpt-6.3-astra` API 权限。运行会消耗接口额度。

### 1. 下载代码并准备机器人

```bash
git clone https://github.com/junoli03/astra-locomotion-harness.git
cd astra-locomotion-harness
python -m pip install -r requirements.txt
export OMNIGIBSON_GPU_ID=0
bash scripts/prepare.sh
```

脚本会下载固定版本的 Unitree RL Gym，把 G1 的 URDF 转换为 USD。看到 `G1 assets ready.` 后就可以继续。多卡机器可以把 `0` 换成要用的显卡编号。

### 2. 在同一个 Bash 终端里配置 Astra

按提示输入接口基础地址和密钥。地址包含服务要求的版本前缀，例如 `/v1`。程序自动拼接 `/responses`。密钥输入时不会显示在屏幕上。

```bash
read -r -p 'Astra API base URL > ' ASTRA_BASE_URL
read -r -s -p 'Astra API key > ' ASTRA_API_KEY
printf '\n'
export ASTRA_BASE_URL ASTRA_API_KEY
```

### 3. 启动一次真实 API 找物

```bash
bash scripts/run.sh --gpu "$OMNIGIBSON_GPU_ID" --out runs/first
```

首次启动模拟器可能需要几分钟。先校准胸前相机，完成一圈环视并采集 8 个方向，再由 Astra 决定怎么走。默认最多 32 次决策，回合限时 1,350 秒。重新运行时换一个新目录，例如 `runs/second`。

### 4. 看结果和视频

```bash
cat runs/first/score.json
python scripts/usage.py runs/first
ffplay runs/first/videos/ego.mp4
```

- `score.json` 里的 `passed` 是最终得分，`terminal` 说明停止原因。
- `videos/ego.mp4` 和 `videos/observer.mp4` 分别是胸前视角和第三人称录像。没有桌面的服务器可以把两个文件复制到本机看。
- `search/events.jsonl` 记录动作、接触、复核引用的关键帧和最终判断。
- `search/result.json` 汇总调用次数、路径长度和实际耗时。

要在自己的 USD 房间里执行自定义英文指令，请看[任务文件示例](docs/scenes.md)。

## 默认策略

本版使用 `route_final`。固定环视后由 Astra 选择导航技能，harness 维护探索记录，检查轨迹和接触反馈。G1 的 `motion.pt` 以 50 Hz 生成腿部关节目标，PD 和 PhysX 以 500 Hz 推进。

独立复核使用当前 RGB，以及最多 4 张环视图和 8 张沿途图。历史图只能辅助判断房间和路径关系。目标身份与接近程度必须在当前画面确认。最后一次移动满足条件时允许额外进行一次静止复核。深度用于接近阶段的限幅检查。外部相机与评分几何信息不参与导航。

评分还要求水平间距不超过 1 米、目标框 IoU 至少为 0.30，且候选框和目标可见像素相交。程序正常结束时任务也可能未通过。

## 隐私与许可

运行会把第一人称照片、任务和部分搜索历史发送到所配置的模型服务。运行目录含画面、请求及回执，请妥善保管。仓库提供源码、提示词、测试和程序生成的房间。私有扫描资产、实验录像、凭证和第三方模型权重均未打包。

项目代码采用 [MIT 许可证](LICENSE)。第三方依赖与模型服务遵循各自的条款。本项目仅供仿真使用。
