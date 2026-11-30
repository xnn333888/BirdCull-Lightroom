# BirdCull — 本地 AI 鸟类摄影高速筛片与 Lightroom Classic 原生插件

面向 **macOS 和 Windows** 的纯本地、非破坏性鸟类摄影筛片工具：
- **实测速度**：M4 Pro 24GB 上扫描 **1,988 张 Nikon Z8 `.NEF` 原片仅需约 3 分钟（~0.093 秒/张）**。
- **Lightroom Classic 原生体验**：内置 `BirdCull.lrplugin` 插件 + 原生内置实时悬浮监控小窗，逐张滚动展示正在识别的照片及明确的 **留用 / 不留用 / 排除理由**，自动写入星级、留用/排除旗标、中文层级关键词及右侧专属元数据面板。
- **开机静默自启**：通过 macOS 原生 `LaunchAgent` 后台运行，空闲 15 分钟自动释放大模型显存，平时仅占几十 MB 内存，**装一次之后无需再手动开终端**。
- **兼容云端版 Lightroom (`Lr`)**：同时内置本地深色摄影风图形助手与命令行模式，支持生成保留原有修图参数的非破坏性 `.xmp` 伴随文件。
- **100% 本地离线，绝不修改原始 RAW/JPEG 字节。**

---

## 核心技术管线

### 默认模式：标准高速全功能流水线（推荐，~0.1–0.25 秒/张）
1. **并发非破坏性预览读取**：6 线程滑动窗口预读 + `rawpy` 内嵌 JPEG 提取 + `PIL.draft()` DCT 半分辨率解码 + 多线程 OpenCV。
2. **YOLO11l-seg 鸟类实例分割**：640px 首扫 + 远拍极小鸟体自动 1024px 补救，按置信度主导防前景虚化芦苇抢框。
3. **CUB-200 ResNet50 鸟眼/鸟喙关键点（MPS FP16）**：
   - 计算带 **ROI 尺寸补偿 + 高 ISO 对数折算** 的 Tenengrad 头部锐度（消除远拍小鸟与高感噪点虚高）；
   - 基于双眼/鸟喙可见度几何快速判定 **`正面直视` / `侧脸有眼神` / `背影或无眼`**。
4. **SuperFlier EfficientNet-B3**：专门识别 **`飞版展翅` / `停栖`**。
5. **分割掩码背景干净度与构图评估**：直接测量主体外围背景的梯度杂乱度，区分奶油虚化蓝天与密集芦苇树枝干扰。
6. **连拍分组与相对优选**：按 EXIF 毫秒时间 + 视觉 dHash 自动对连拍分组，每组默认标出最强 1 张 **PICK 留用**，并为每张照片生成明确的中文 **留用理由 / 不留用理由 / 排除理由**。

### 可选模式：深度 AI 精评（本地 MLX `Qwen2.5-VL-7B-Instruct-4bit`）
- 仅建议在从几千张筛到最后 **30 张以内决赛片** 时手动切换，由本地视觉大模型同时查看全图与鸟头特写输出细评。

---

## 安装与启动

从 [GitHub Releases](https://github.com/xnn333888/BirdCull-Lightroom/releases) 下载离线安装包。安装包已包含 Python、运行依赖和三个标准筛片模型，下载后可以断网安装和筛片。Apple Silicon 的可选深度精评模型首次使用时另行下载。

| 平台 | 安装入口 | 启动入口 |
| --- | --- | --- |
| macOS 15+ · Apple Silicon | 打开 `macos-arm64-offline.dmg`，将「BirdCull.app」拖入「应用程序」 | 访达 → 应用程序 → BirdCull（首次打开自动装插件并启动） |
| macOS 15+ · Intel | 打开 `macos-x64-offline.dmg`，将「BirdCull.app」拖入「应用程序」 | 访达 → 应用程序 → BirdCull（首次打开自动装插件并启动） |
| Windows 10/11 · x64 | 解压 `windows-x64-offline.zip`（含 `setup.exe` 与图文 PDF 说明），运行 `setup.exe` | 开始菜单 → BirdCull（及「BirdCull 使用说明（图文）」） |

预览安装包暂无受信任的开发者签名（macOS 首次打开请前往「系统设置 → 隐私与安全性 → 仍要打开」；Windows SmartScreen 请点击「更多信息 → 仍要运行」）。

装好后重启 **Lightroom Classic**，在图库选中照片，打开 **文件 → 增效工具额外信息 → 鸟类智能筛片 (BirdCull)…**（或 **图库 → 增效工具额外功能**）。如果菜单没有自动显示，可按 [Windows安装与Lightroom插件加载图解.pdf](docs/Windows安装与Lightroom插件加载图解.pdf) 在 **文件 → 增效工具管理器 → 添加** 中手动选择插件目录下的 `BirdCull.lrplugin`。

- macOS 插件目录为 `~/Library/Application Support/Adobe/Lightroom/Modules`，安装日志在 `~/Library/Application Support/BirdCull/logs`。
- Windows 插件目录为 `%APPDATA%\Adobe\Lightroom\Modules`，安装日志在 `%LOCALAPPDATA%\BirdCull\logs`。若旧版 BirdCull 正在运行，先退出旧版再安装。

云端版 Lightroom 或按文件夹筛片时，打开 BirdCull 会进入本地网页 `http://127.0.0.1:8765/`。勾选「写入 XMP」可把星级等结果写入伴随文件。

### 从源码安装（Apple Silicon）

```bash
git clone https://github.com/xnn333888/BirdCull-Lightroom.git
cd BirdCull-Lightroom
./scripts/install_env.sh
./scripts/download_models.sh none
./scripts/install_lrc_plugin.sh
./scripts/install_autostart.sh
```

禁用 macOS 登录自启可运行 `./scripts/uninstall_autostart.sh`。

### 构建安装包

在目标平台上安装 Python、Hatchling 和 uv 后运行 `python packaging/build.py`。Windows 构建还需要 PATH 中的 NSIS 3。构建时会联网准备运行环境和模型，并在阻断外部连接的情况下验证离线安装与标准筛片。产物在 `dist/`。

---

## 项目结构

- `backend/birdcull/` — Python 高速并发筛片引擎、XMP 非破坏性写入器与本地 FastAPI 服务
- `plugin/BirdCull.lrplugin/` — Lightroom Classic 原生 Lua 插件（含内置悬浮监控小窗、自定义元数据与中文层级关键词）
- `scripts/` — 环境安装、模型下载、LrC 插件挂载、macOS 后台自启管理脚本
- `tests/` — 自动化单元测试与接口生命周期测试

---

## 致谢与开源协议

本项目站在以下优秀开源项目的基础上进行了工程整合与二次开发：
- **[SuperPicky](https://github.com/jamesphotography/SuperPicky)**（AGPL-3.0）：借鉴了其尺寸补偿与高 ISO 折算的头部锐度公式，并兼容其公开的 `CUB-200` 鸟眼关键点与 `SuperFlier` 飞版模型权重（`jamesphotography/SuperPicky-models`）。
- **[WildlifeAI](https://github.com/NiyaNagi/WildlifeAI)**（MIT）：参考了其 Lightroom Classic 自定义元数据与层级关键词插件模式。
- **[Ultralytics YOLO11](https://github.com/ultralytics/ultralytics)** & **[MLX-VLM](https://github.com/Blaizzy/mlx-vlm)**。

为保持与上游 AGPL-3.0 组件的合规兼容，本项目采用 **GNU AGPL-3.0** 协议发布（见 `LICENSE`）。

---

## 交流群与赞赏支持

欢迎扫码添加作者微信（备注「**鸟友**」拉进 **🐦鸟友工具箱** 交流群）反馈筛片问题、交流拍鸟经验；如果这个工具帮你在筛片上省下了大量时间，也欢迎赞赏请作者喝杯咖啡 ☕️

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
