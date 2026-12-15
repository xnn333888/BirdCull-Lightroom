# BirdCull

**专为 Adobe Lightroom Classic 打造的本地 AI 拍鸟高速筛片插件。** 自动识别鸟眼锐度、朝向眼神、飞版姿态、背景干净度与连拍优选，直接在 Lightroom Classic 内写入星级、留用/排除旗标、中文层级关键词及筛片理由。

[![Release](https://img.shields.io/github/v/release/xnn333888/BirdCull-Lightroom?include_prereleases&label=release&color=007C72)](https://github.com/xnn333888/BirdCull-Lightroom/releases)
![Platform](https://img.shields.io/badge/platform-macOS%20%7C%20Windows-3b82f6)
[![License](https://img.shields.io/badge/license-AGPL--3.0-64748b)](LICENSE)

> **适用环境**：macOS 15+（Apple Silicon / Intel）或 Windows 10/11（x64）上的 **Adobe Lightroom Classic**。内置运行环境与标准模型，**100% 本地离线，无需编程，不修改原始 RAW/JPEG 文件**。

---

## 立即下载（[v0.5.0rc8](https://github.com/xnn333888/BirdCull-Lightroom/releases/tag/v0.5.0rc8) 完整离线版）

👉 **GitHub Releases 发布页（查看全部版本、更新日志与校验文件）**：https://github.com/xnn333888/BirdCull-Lightroom/releases

| 平台 | 直接下载 | 说明 |
| --- | --- | --- |
| **macOS（M 系列芯片）** | [下载 macOS arm64 离线包 (.dmg)](https://github.com/xnn333888/BirdCull-Lightroom/releases/download/v0.5.0rc8/BirdCull-0.5.0rc8-macos-arm64-offline.dmg) | 适用于 M1 / M2 / M3 / M4，支持深度 AI 精评 |
| **macOS（Intel 芯片）** | [下载 macOS x64 离线包 (.dmg)](https://github.com/xnn333888/BirdCull-Lightroom/releases/download/v0.5.0rc8/BirdCull-0.5.0rc8-macos-x64-offline.dmg) | 适用于 Intel Mac |
| **Windows 10/11（64 位）标准版** | [下载 Windows x64 离线解压包 (.zip)](https://github.com/xnn333888/BirdCull-Lightroom/releases/download/v0.5.0rc8/BirdCull-0.5.0rc8-windows-x64-offline.zip) | 标准与精细筛片、鸟种识别；内含 `setup.exe` + 3 页图文加载说明 PDF |
| **Windows 10/11（64 位）NVIDIA 显卡版** | [下载 Windows x64 NVIDIA 离线解压包 (.zip)](https://github.com/xnn333888/BirdCull-Lightroom/releases/download/v0.5.0rc8/BirdCull-0.5.0rc8-windows-x64-nvidia-offline.zip) | 在标准版基础上加入深度 AI 精评；需要 8 GB 以上显存的 NVIDIA 显卡，首次使用需联网下载约 6 GB 模型 |

---

## 快速上手

### macOS
1. 打开下载的 `.dmg`，将 **`BirdCull.app`** 拖入右侧 **「应用程序（Applications）」** 文件夹（请勿在 DMG 内直接双击）。
2. 从「应用程序」双击 **`BirdCull`** 完成一次性插件安装与静默后台初始化（如提示“无法验证开发者”，前往 **系统设置 → 隐私与安全性 → 仍要打开** 放行一次即可；不会弹出浏览器网页）。
3. 重启 **Lightroom Classic**，选中照片后点击 **图库 → 增效工具额外功能 → 鸟类智能筛片 (BirdCull)…** 开始筛片。

### Windows
1. 解压 `.zip` 压缩包，双击运行 **`setup.exe`**（如弹出 SmartScreen 提示，点击 **更多信息 → 仍要运行**）。
2. 重启 **Lightroom Classic**，选中照片后点击 **文件 → 增效工具额外信息 → 鸟类智能筛片 (BirdCull)…** 开始筛片。
3. 若重启后菜单未自动显示插件，请按压缩包内附带的 [Windows安装与Lightroom插件加载图解.pdf](docs/Windows安装与Lightroom插件加载图解.pdf) 在 **文件 → 增效工具管理器 → 添加** 中选择 `%APPDATA%\Adobe\Lightroom\Modules\BirdCull.lrplugin`。

---

## 为什么用 BirdCull

- **够快**：M4 Pro 24GB 实测扫描 **1,988 张 Nikon Z8 `.NEF` 原片仅约 3 分钟（~0.09 秒/张）**。
- **不离开 Lightroom Classic**：原生设置弹窗 + 原生实时悬浮监控小窗，逐张显示中文 **留用 / 次优 / 排除理由**，自动写入星级、Pick/Reject 旗标、中文层级关键词及右侧专属元数据面板。
- **懂拍鸟的核心指标**：综合评估鸟眼锐度（含远拍小鸟尺寸补偿与高 ISO 折算）、正面直视 / 侧脸眼神、飞版展翅姿态、背景虚化干净度与连拍自动分组优选。
- **安静省心**：全离线运行，空闲 15 分钟自动释放模型显存；在 Lightroom Classic 中发起筛片时自动静默唤醒后台引擎。
- **识别鸟种（离线）**：内置 BioCLIP 2 模型与中国鸟类名录（1,365 种，IOC 15.2 中文名），每个连拍组识别一次，写入「鸟类筛片 > 鸟种 > 游隼」关键词和右侧「BirdCull 鸟种」字段；把握度不足 50% 时只在面板显示候选，不写关键词。
- **精细筛片模式**：多尺度 + 切块检测远处小鸟，原图分辨率比较连拍组内的鸟眼锐度，适合要从一组连拍里挑出眼睛最实的那张。
- **可选深度精评（Apple Silicon，或 Windows NVIDIA 显卡版）**：从上千张筛到最后 30 张以内决赛片时，可切换本地大模型（`Qwen2.5-VL-7B`）逐张写细评。Mac 上用 MLX，Windows NVIDIA 显卡版用 [llama.cpp](https://github.com/ggml-org/llama.cpp)（需 8 GB 以上显存）。

---

<details>
<summary><b>技术细节与开发者指南（源码安装 / 本地构建 / 项目结构）</b></summary>

### 识别管线（标准 / 精细模式）
1. **并发非破坏性预览读取**：多线程预读 + `rawpy` 内嵌 JPEG 提取 + OpenCV。
2. **YOLO11l-seg 实例分割**：640px 首扫 + 远拍小鸟 1024px 补救，避免前景芦苇抢框。
3. **CUB-200 ResNet50 鸟眼关键点**：计算尺寸与高 ISO 折算后的头部锐度，判定 `正面直视 / 侧脸有眼神 / 背影或无眼`。
4. **SuperFlier EfficientNet-B3**：区分 `飞版展翅 / 停栖`。
5. **背景干净度、构图与连拍分组**：基于分割掩码评估虚化杂乱度，并按 EXIF 毫秒时间 + dHash 聚合连拍组择优。
6. **鸟种识别**：BioCLIP 2（ViT-L/14，MIT）图像端 + 预计算的中国鸟类名录文本特征，零样本识别，每个连拍组只在最佳一张上运行。名录由 `packaging/species/` 下的脚本从 IOC World Bird List 生成。

### 插件与日志路径
- **macOS**：插件位于 `~/Library/Application Support/Adobe/Lightroom/Modules/BirdCull.lrplugin`，日志位于 `~/Library/Application Support/BirdCull/logs`。
- **Windows**：插件位于 `%APPDATA%\Adobe\Lightroom\Modules\BirdCull.lrplugin`，日志位于 `%LOCALAPPDATA%\BirdCull\logs`。

### 从源码安装（Apple Silicon）
```bash
git clone https://github.com/xnn333888/BirdCull-Lightroom.git
cd BirdCull-Lightroom
./scripts/install_env.sh
./scripts/download_models.sh none
./scripts/install_lrc_plugin.sh
./scripts/install_autostart.sh
```

### 本地构建离线安装包
安装 Python、Hatchling 和 uv 后运行 `python packaging/build.py`（Windows 需安装 NSIS 3 并加入 PATH），产物输出在 `dist/`。

### 项目结构
- `backend/birdcull/` — 本地并发筛片引擎、XMP 非破坏性写入器与本地服务
- `plugin/BirdCull.lrplugin/` — Lightroom Classic 原生 Lua 插件
- `packaging/` — macOS `.dmg` 与 Windows `.zip`/NSIS 离线打包脚本
- `docs/` — 图文安装说明与素材
- `tests/` — 单元测试与打包测试

</details>

---

## 致谢与开源协议

本项目基于以下开源项目整合与二次开发，采用 **GNU AGPL-3.0** 协议发布（见 [LICENSE](LICENSE)）：
- **[SuperPicky](https://github.com/jamesphotography/SuperPicky)**（AGPL-3.0）
- **[WildlifeAI](https://github.com/NiyaNagi/WildlifeAI)**（MIT）
- **[Ultralytics YOLO11](https://github.com/ultralytics/ultralytics)** & **[MLX-VLM](https://github.com/Blaizzy/mlx-vlm)**

---

## 交流群与赞赏支持

欢迎扫码添加作者微信（备注「**鸟友**」拉进 **🐦鸟友工具箱** 交流群）反馈问题、交流拍鸟经验；如果这个工具帮你在筛片上省下了大量时间，也欢迎赞赏请作者喝杯咖啡 ☕️

<table>
  <tr>
    <td align="center">
      <img src="docs/assets/wechat-group.jpg" width="220" alt="添加作者微信进 🐦鸟友工具箱 交流群" /><br />
      <sub><b>添加作者微信进群</b><br />备注「鸟友」拉进 🐦鸟友工具箱</sub>
    </td>
    <td align="center">
      <img src="docs/assets/wechat-sponsor.jpg" width="220" alt="微信赞赏支持" /><br />
      <sub><b>微信赞赏支持</b><br />感谢支持开源维护</sub>
    </td>
  </tr>
</table>
