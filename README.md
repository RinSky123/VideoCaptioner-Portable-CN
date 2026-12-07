<div align="center">

<img src="./docs/images/logo.png" alt="VideoCaptioner Logo" width="120">

# VideoCaptioner 便携增强版

**基于 LLM 的智能字幕助手 · 视频字幕生成 / 断句 / 校正 / 翻译全流程**

[![非官方](https://img.shields.io/badge/版本-非官方修改版-orange)](#)
[![License](https://img.shields.io/badge/license-GPL--3.0-blue)](./LICENSE)
[![Base](https://img.shields.io/badge/基于-v1.4.2-green)](https://github.com/WEIFENG2333/VideoCaptioner)

</div>

---

> **这不是官方版本。** 本项目是 [WEIFENG2333/VideoCaptioner](https://github.com/WEIFENG2333/VideoCaptioner)
> v1.4.2 的个人修改分支，逐步演进到 1.4.5.3：在稳定性、中文字幕质量、字幕检查与翻译成本上做了改进。
> 官方版本请访问原仓库。

### 界面预览

**主界面**：任务创建 → 语音转录 → 字幕优化与翻译 → 字幕视频合成，一条流程走完。

<img src="./docs/images/screenshots/main-window.png" alt="主界面" width="860">

**精准检查字幕**：视频预览 + 字幕列表 + 波形三栏联动，播放头跟随，直接拖动入点、双击改字。

<img src="./docs/images/screenshots/inspector.png" alt="精准检查字幕页" width="860">

---

## 下载使用

到 [Releases](../../releases) 下载，按使用方式选一个：

| 文件 | 大小 | 给谁用 |
|---|---|---|
| `VideoCaptioner-1.4.5.3-Setup.exe` | 231 MB | **想安装到系统**：双击安装，带开始菜单和卸载项 |
| `VideoCaptioner-1.4.5.3-Portable-Full.zip` | 374 MB | **免安装**：解压后双击 `VideoCaptioner.exe` |
| `VideoCaptioner-1.4.5.3-Update.zip` | 46 MB | **已装旧版**：程序内「设置 → 关于 → 增量更新」选它 |

安装版和免安装版功能完全一致，按自己的使用习惯选一个即可。

**注意**：免安装版不要在压缩包内直接运行，必须先完整解压。
从 1.4.2.2 起都可以直接用增量包升级；更早的版本建议下载完整包。

详细说明见压缩包内的 `使用说明.txt`。

每个正式版的改动见 [CHANGELOG.md](./CHANGELOG.md)。

### 快速上手（无需配置）

1. 把视频拖进「任务创建」
2. 语音识别选择「B 接口」（必剪，免费）
3. 需要翻译时，在设置里选「公益模型（免 API）」
4. 若视频有多条音轨，按弹窗提示选择

---

## 相对原版的改动

下面按改动类别整理，方便快速了解这一版做了什么。

### 一、修复 Faster Whisper 下载与安装

原版存在三个问题：

| 问题 | 原因 | 本版处理 |
|---|---|---|
| 提示"安装失败 `[WinError 2]`" | 依赖系统 `7z` 命令 | 改用 Windows 自带 `tar.exe`，回退 py7zr |
| 下载中断后卡死 | 逐块回调抢占 GIL | 改用系统 `curl.exe` 外部进程下载 |
| 装完仍提示未安装 / 转录失败 | 只判断 exe 是否存在 | 校验 5 个关键文件 |

同时增加：

- **断点续传**：网络中断后继续下载，不用重下 1.4GB
- **下载完成才解压**：先核对文件大小，不完整就报错
- **原子替换**：解压到临时目录，校验通过才替换正式目录
- **复用已下载的包**：压缩包完好但解压失败时，直接重试解压

### 二、字幕按停顿断句（一句话就是一句话）

原版只要不超过字数上限就会拼接，导致几句话挤在一条字幕里。

现在：

- 说话停顿 **≥ 1 秒**（含 1 秒）就另起一条字幕
- 不区分是同一个人换气还是两个人对话
- 字幕设置里可调「停顿断句阈值」（200~5000 毫秒）
- 新增「字幕分割类型」：句子分段 / 语义分段
- 「去除末尾标点符号」改为真正的开关

转录阶段同步收紧：faster-whisper 的 `--max_gap` 从默认 3 秒改为 1 秒。

### 三、字幕文件带语言后缀、统一 SRT

任务结束后的输出文件：

```
【字幕】视频名-中文.srt
【字幕】视频名-英语.srt
```

- 文件名直接标出语言
- 不再生成 `.ass`
- 重名自动加 `(2)`、`(3)`，不会覆盖

### 四、公益模型（免 API）

在「设置 → LLM 提供商」里选择「公益模型（免 API）」：

- 无需任何 API Key
- 翻译走微软翻译（国内可直连）或谷歌翻译
- 断句改用本地规则，不调用大模型

同时修复了原版失效的免费翻译接口：

- 微软：旧 `edge.microsoft.com/translate/auth` 已 404，改用 Bing 网页翻译器接口
- 谷歌：旧接口被限流，改用 `clients5` 接口

### 五、多音轨选择

拖入多音轨视频时弹窗选择用哪条音轨，音轨信息一路传到识别环节。

### 六、新增「字幕提取」板块

侧边栏新增一页，把 MKV / MP4 等视频里内嵌的软字幕直接导出成 SRT：

- 自动列出容器里的所有字幕轨（语言、格式、是否默认）
- 支持「提取选中」和「全部提取」
- 输出文件名带语言，如 `sample-中文.srt`
- 图形字幕（PGS / DVD）会标注为不支持，需 OCR
- 导出的 SRT 可直接拿到「主页」继续断句和翻译

### 七、新增「增量更新」

以后升级不用重新解压 374 MB 整包，也不用重新设置、重下模型。

- 设置 → 关于 → 增量更新 → 选择更新包
- 只替换有变化的文件，校验 SHA-256
- 绝不触碰 `AppData`、`work-dir`、已下载的语音识别程序
- 出错自动回滚

### 八、子进程静默运行（不再弹黑框）

ffmpeg / ffprobe 不再弹出黑色控制台窗口，包括第三方库自己启动的进程。

### 九、任务栏与任务管理器显示本程序

- 任务管理器不再显示「Python」，而是「VideoCaptioner 卡卡字幕助手」
- 用一个带版本信息与图标的宿主程序承载界面
- 写入 AppUserModelID + 开始菜单快捷方式，固定后点击可正常启动

### 十、修复字幕时间轴未对齐音频

保存前统一处理：裁掉字幕重叠、补足零时长、截断跨越静音的长尾。

### 十一、界面汉化补充

补齐遗漏的英文文案（设置导航项、请求日志字段、字幕提示词等）。

### 十二、缓解「切到后台后界面卡死」

- 下载进度信号节流（每 8KB 一次 → 每 100ms 一次）
- 修正多个下载并发时对全局 stdout 的相互覆盖
- 下载期间降低弹窗合成开销
- 主线程阻塞超过 1.5 秒写入日志，便于定位

### 顺带修复的隐藏 bug

- **CPU 识别报 float16 错误**：原逻辑只要检测到 50 系显卡就强制传
  `--compute_type float16`，用 CPU 识别时会直接失败。现在只在 cuda 设备下生效。
- **翻译失败结果被缓存 7 天**：现在只在全部译文非空时才写缓存。

---

## 源码与构建

本仓库基于上游 v1.4.2 源码，所有改动集中在一次提交中。

### 应用改动到上游源码

```bash
git clone https://github.com/WEIFENG2333/VideoCaptioner.git
cd VideoCaptioner
git checkout v1.4.2
git apply portable-changes.patch
```

`portable-changes.patch` 见 [Releases](../../releases) 附件。

### 十三、1.4.5.x 新增与调整

**字幕检查页（精准检查字幕）**

- 可拖动播放头（固定居中 / 从走到右翻页两种模式），拖动位置和波形联动
- 多轨字幕校对：同一视频两行字幕（原文 + 译文，或主轨 + 参考轨）对照
- 字幕块/波形上直接拖出入点，框选多选，Delete 或右键删除
- 「另存为」不会切换编辑目标，保存后继续编辑原文件
- 视频渲染走 GPU（libmpv OpenGL + 硬解）并有自动回退，播放更流畅

**转录与时间轴**

- 转录期间用真实停顿收紧字幕边界（超出静音的长尾自动截断），并吸附到真实说话区间
- 字幕按句末标点整理成一句一条，长句按字数上限拆分，不会把一个英文单词切断
- 字幕文件统一输出 SRT 并带语言后缀（如 `字幕名-中文.srt`）

**翻译（省 token）**

- 同一条字幕块校验失败时只重发没译好的条目，已确认的部分不再重复请求
- 相邻碎片先拼成完整句子再翻译，命中率更高；译完按原碎片对齐回时间轴
- 同一块内重复原文直接复用已译结果，不再重复计费
- DeepSeek 模型列表把非思考模型排在前面，并提示思考模型消耗更高

**模型与运行时**

- FasterWhisper 管理面板整表显示，不再出现多余滚动条
- 管理面板支持下载完整校对模型 / ONNX 轻量校对模型及对应运行时（PyTorch CPU/GPU、ONNX Runtime CPU/GPU）
- Qwen3-ASR 与校对时间轴功能在 1.4.5.3 中已移除，升级安装时会一次性清理旧模型与运行时

**启动与稳定性修复**

- 修复播放条与播放器音量互相回调导致的启动卡死
- 修复检查字幕页波形初始化前的回调报错
- 设置页 DeepSeek 模型排序修正，避免启动时变量未定义

### 改动统计

```
≈90 files changed
```

新增文件（5 个）：

```
videocaptioner/core/utils/app_identity.py                    任务栏图标标识
videocaptioner/core/utils/silent_process.py                  子进程静默
videocaptioner/core/utils/subtitle_naming.py                 字幕语言后缀
videocaptioner/core/utils/ui_watchdog.py                     主线程卡顿日志
videocaptioner/ui/components/AudioTrackSelectionDialog.py    多音轨选择弹窗
```

主要修改：

| 文件 | 说明 |
|---|---|
| `ui/thread/file_download_thread.py` | curl 下载器、断点续传、大小校验 |
| `ui/components/FasterWhisperSettingWidget.py` | 解压校验、原子替换、完整性检测 |
| `core/split/split.py` | 停顿断句（1 秒阈值） |
| `core/asr/faster_whisper.py` | `--max_gap` 收紧、float16 修复 |
| `ui/thread/subtitle_thread.py` | 语言后缀 SRT 输出 |
| `core/translate/bing_translator.py` | Bing 免费接口重写 |
| `core/translate/google_translator.py` | Google 免费接口重写 |
| `ui/common/config.py` | 新增分割类型、停顿阈值等配置项 |

完整清单见补丁文件。

---

## 许可

本项目遵循 **GPL-3.0**，与原项目一致。

- 原始代码版权归 [WEIFENG2333](https://github.com/WEIFENG2333) 所有
- 本分支的修改同样以 GPL-3.0 发布
- 完整源码见本仓库；二进制包见 Releases

原项目：https://github.com/WEIFENG2333/VideoCaptioner

---

## 免责声明

这是个人维护的非官方修改版，不提供任何担保。使用前请先备份重要素材。
如遇到与原版相关的功能问题，请优先向[原项目](https://github.com/WEIFENG2333/VideoCaptioner)反馈。
