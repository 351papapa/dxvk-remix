<h1 align="center">Grand Theft Auto: Vice City - RTX Remix（Remix Plus）</h1>

<br>

<div align="center" markdown="1">

**[English](README.md)** · 简体中文

基于 [Remix Plus](https://github.com/RemixProjGroup/dxvk-remix)（NVIDIA [RTX Remix](https://github.com/NVIDIAGameWorks/rtx-remix) 社区分支）构建。  
适配 __Grand Theft Auto: Vice City（PC 1.0 原版）__

[Releases 下载](https://github.com/351papapa/dxvk-remix/releases) · [RemixCoreVC 插件](https://github.com/351papapa/RemixCoreVC) · [增量更新仓库](https://github.com/351papapa/VCRTXRemix-Updates) · [MVLFixes](https://github.com/351papapa/MVLFixes) · [问题反馈](https://github.com/351papapa/dxvk-remix/issues)

<br>

![海滨大道雨夜霓虹、路面反射与立体降雨](.github/img/overview.jpg)

</div>

<div align="center" markdown="1">

### 目录

__[项目简介](#项目简介)__  
__[核心亮点](#核心亮点)__  
__[实机截图](#实机截图)__  
__[安装与硬件分级预设](#安装与硬件分级预设)__  
__[快捷键与使用提示](#快捷键与使用提示)__  
__[卸载方式](#卸载方式)__  
__[Runtime 定制与插件概览](#runtime-定制与插件概览)__  
__[从源码编译](#从源码编译)__  
__[问题反馈指南](#问题反馈指南)__  
__[致谢](#致谢)__  

<br>

</div>

## 项目简介

<div align="center" markdown="1">

首先说明：**这不是官方重制版**。  
它是一套面向原版《侠盗猎车手：罪恶都市》（1.0）的全路径追踪兼容与视觉增强套件，由本仓库的定制版 **Remix Plus Runtime**（`351papapa/dxvk-remix`）、一体化游戏端插件 [__RemixCoreVC__](https://github.com/351papapa/RemixCoreVC) 以及配套 **RTX 资产**（全场景 PBR 贴图与材质、高清载具与过场模型、增强地形与场景模型及优化 3D 植被）组成。

<br>

全套资源与插件通过 [ModLoader](https://github.com/thelink2012/modloader) 独立加载。

<br>

为适配不同硬件配置，本项目提供 **9 档 GPU 预设**（适用于 **1080p** 分辨率）、**5 档 CPU/内存预设**与 **3 档显存 RTX 资产**（`6GB` / `8GB` / `12GB+`）。

</div>

<br>

> [!IMPORTANT]
> - **硬件光追硬门槛**：RTX Remix 需要显卡支持 Vulkan 硬件光线追踪（最低 **RTX 2060 6GB / AMD RX 6000 系 / Intel Arc A 系** 起步），**不支持 GTX 10 / 16 系等无硬件光追显卡**。
> - **非官方社区项目**：本项目与 Rockstar Games、NVIDIA、DXVK 及上游 Remix Plus 无任何官方从属或背书关系。本 VC 定制版遇到的问题请提交至本仓库 [Issues](https://github.com/351papapa/dxvk-remix/issues)，不要反馈给 NVIDIA、DXVK 或上游 Remix Plus。

## 核心亮点

###### 主要特性：
- **Remix Plus v2 + NUMOS 体积云与 Haze v3**：物理大气散射、带深度与运动矢量的体积云、雨后双彩虹（带实时光追倒影）、1:1 原版雷声同步闪电（NUMOS / Skybox 双模式通用）、远景雾效、动态天气预设、HDR10 输出与全新色调曲线。
- **全平台超分、降噪与帧生成**：支持 NVIDIA DLSS、光线重建（RR1 & RR2）、DLSS 帧生成（RTX 50 系最高 6x）、HUD-less 无界面插帧、AMD FSR（RDNA 4 自动走 FSR 4 ML / RDNA 2–3 与 Intel 走 FSR 3）+ FSR 帧生成、Intel XeSS、SHaRC 世界空间间接光缓存与稀疏渲染性能模式。
- **动态湿润、遮雨图与 3D 立体降雨**：带遮雨图屋顶/室内遮挡的路面湿润与水坑系统（湿润系统起源自 [xoxor4d 的 `gta4-rtx`](https://github.com/xoxor4d/gta4-rtx)，针对罪恶都市改良适配），搭配源自 [Remix Plus](https://github.com/RemixProjGroup/dxvk-remix) Legacy Precipitation 功能并适配 VC 的 3D 降雨与屏幕镜头水滴。
- **OpenPBR 车身 Clearcoat 清漆开关**：Runtime 自动识别车辆主次车漆并应用物理 OpenPBR 清漆层，可在游戏内 **F10** 面板实时开关。
- **动态海洋与水体交互**：GPU 海浪与拍岸浪、湿润沙滩与岸边白沫、船体尾浪与水花、脚步涟漪、水面折射、水底焦散、水下丁达尔光束与水下光衰减散射。
- **多层次爆炸、重制燃烧瓶特效、弹道与消防栓**：
  - 统一多层 GPU 爆炸特效（闪光、自发光火球、碎屑、余烬、尘环、水柱及动态点光源）；
  - 重制燃烧瓶效果（带汽油地面虹彩反光投影与燃烧火焰特效）；
  - 自发光曳光弹道、3 层 GPU 消防栓水柱/水雾，以及晴天白昼高空航迹云（带世界深度遮挡）。
- **Gobo 真实光斑投影与全城灯光体系**：
  - 分车型大灯 Gobo 投影（覆盖复古/方灯/工具汽车及多类摩托车）；
  - 第一人称瞄准战术射灯与警用直升机探照灯 Gobo 投影；
  - 全城街灯/霓虹/红绿灯、灯塔旋转局部体积光、Malibu 夜店频闪聚光灯与体育馆 LED。
- **实验性夜景亮窗**：实验性的夜间建筑随机亮窗与街灯/霓虹规则。
- **增强模型、地形与优化植被**：集成高清载具、过场模型、增强地形与场景模型，以及统一内置的减面优化植被（支持 `F5` 一键开关）。
- **内置过场补光与远景视距**：内置过场动画补光（思路源自 [Gamination](https://github.com/Gamination) 的罪恶都市 RTX Remix 项目）、过场去阴影与远景 LOD 视距扩展。
- **留存场景与反剔除优化**：留存式场景提交与跨读档缓存、360° 可见范围与成对建筑 LOD 保护，以及建筑射线遮挡。
- **F10 实时中文 ImGui 面板**：中英双语 **F10** 设置面板（实时预览与保存）、**Alt+X** Remix 菜单以及 DFF Capture / Texture Hash 制作工具。

###### 已知局限：
- **硬性硬件与游戏版本限制**：需要支持 Vulkan 硬件光追的显卡（不支持 GTX 10 / 16 系）与干净的原版 PC **1.0** `gta-vc.exe`（Steam / 1.1 需先降级至 1.0）。
- **较高的 GPU、显存与 CPU 开销**：在 2002 年的 32 位老引擎上运行全路径追踪与绘制拦截开销较高，中低显存显卡与老旧 CPU 需配合对应档位预设与 RTX 资产使用。
- **部分视觉效果仍在持续完善中**：实验性夜景亮窗、动态湿润及部分复杂街区/场景下仍可能出现少量光照、反射或剔除瑕疵。
- **与其他画质外挂不兼容**：ENB、SkyGFX、RenderHook、ReShade 等 D3D8/D3D9 渲染类 Mod 会与 RTX Remix 冲突，不支持同时使用。

## 实机截图

| | |
| :---: | :---: |
| ![海滨大道 OpenPBR 车身清漆反射与 NUMOS 体积云](.github/img/01.jpg)<br>**OpenPBR 车身清漆反射与 NUMOS 体积云** | ![雨后双彩虹与海滨大道湿润路面光追倒影](.github/img/02.jpg)<br>**雨后双彩虹与湿润路面光追倒影** |
| ![泳池水面折射、水底焦散与棕榈树影](.github/img/03.jpg)<br>**泳池水面折射与水底焦散** | ![灯塔局部体积光柱、满月与 NUMOS 夜空体积云](.github/img/04.jpg)<br>**灯塔体积光柱与夜空体积云** |
| ![罪恶都市日落天际线](.github/img/05.jpg)<br>**日落天际线与实验性夜景亮窗** | ![多层次海面爆炸与动态海浪反射](.github/img/06.jpg)<br>**多层次海面爆炸与动态海浪** |
| ![重制燃烧瓶虹彩汽油水坑与燃烧火焰](.github/img/07.jpg)<br>**重制燃烧瓶虹彩汽油水坑与火焰** | ![马里布夜店体积聚光灯](.github/img/08.jpg)<br>**马里布夜店体积聚光灯** |

## 安装与硬件分级预设

请先准备一份干净的原版 **GTA: Vice City（1.0）** 游戏目录。

### 自动安装器（推荐）

1. 下载并解压 `RTX-Remix-VC-Installer-ZH-*.zip`，打开安装器。
2. 选择干净的原版 **GTA: Vice City（1.0）** 游戏文件夹。
3. 选择适合自己配置的 GPU / CPU 预设、对应的 RTX 资产档位，以及想要加装的插件。
4. 点击安装，安装器会自动下载 Runtime 和 RTX 资产包，等待下载完毕即可。

### GPU / 显存预设速查表（`user.conf` + RTX 资产）

*以下预设均适用于 **1080p** 分辨率。*

| 你的显卡 | 推荐 GPU 预设 (`user.conf`) | 推荐 RTX 资产 | 核心配置摘要 |
|---|---|---|---|
| **RTX 5090 (32G) / RTX 5080 (16G)** | `01_Ultra_5090_5080_16GB+` | `03_TexturePack_12GB+_FullRes` | **NUMOS 天空+云** + 完整水坑 + DLSS Quality + RR + **4x DLSS-FG** + Neural Uplift + 超高间接光照 |
| **RTX 5070 Ti (16G/12G) / 5070 (12G) / 4080 / 4070 Ti Super / 4070 Super** | `02_VeryHigh_5070_5070Ti_12GB+` | `03_TexturePack_12GB+_FullRes` | **NUMOS 天空+云** + 完整水坑 + DLSS Balanced + RR + **DLSS-FG（50 系 4x / 40 系 2x）** + 完整路径追踪（关 PT 性能模式） |
| **RTX 5060 Ti 16GB** | `03_High_5060Ti_16GB` | `03_TexturePack_12GB+_FullRes` | **NUMOS 天空+云** + 完整水坑 + DLSS Balanced + RR + **4x DLSS-FG** + 开启 PT 性能模式 |
| **AMD RX 9070 XT / 9070 (16G) / RX 7900 XT & XTX / RX 9060 XT 16G（1080p）** | `04_AMD_9070XT_16GB_FSR4` | `03_TexturePack_12GB+_FullRes` | **NUMOS 天空+云** + 完整水坑 + **FSR Balanced**（RDNA 4 自动 **FSR 4 ML** / RDNA 3 走 FSR 3）+ **2x FSR-FG** + 开启 PT 性能模式 |
| **RTX 5060 Ti 8GB / RTX 5060（桌面/移动端 8G）/ RTX 5050 Laptop 8G** | `05_Mid_8GB_RTX5060_5060Ti8G_Laptop_4xFG` | `03_TexturePack_8GB_Max1024` | **Skybox + 开云** + 缩距水坑 + DLSS Performance + RR + **4x DLSS-FG（轻量模型）** + 8GB 显存调校 |
| **RTX 4060 / RTX 4060 Laptop (8G)** | `06_Mid_8GB_RTX4060_2xFG` | `03_TexturePack_8GB_Max1024` | **Skybox + 开云** + 缩距水坑 + DLSS Performance + RR2 + **2x DLSS-FG（轻量模型）** + 8GB 显存调校 |
| **RTX 30 系 8GB+（3060 桌面 12G / 3060 Ti / 3070 / 3070 Laptop / 3080）** | `07_Mid_8GB_RTX30_Series_2xFSRFG` | 8G 配 `8GB_Max1024`；10–12G 配 `12GB+_FullRes` | **Skybox + 开云** + 缩距水坑 + DLSS Performance + RR1 + **2x FSR-FG** *(3060 笔记本 6GB 请选下方 `08` 档)* |
| **RTX 3060 Laptop (6G) / RTX 2060 (6G) / 20 系 / RTX 3050 (6G/8G)** | `08_Low_6GB_VRAM_RTX2060_UltraPerf_2xFSRFG` | `03_TexturePack_6GB_Max512` | **纯 Skybox 关云** + 保留基础湿润、关水坑 + **DLSS Ultra Performance** + 关 RR + **2x FSR-FG** *(4GB 版 3050 笔记本请在 Alt+X 中关闭帧生成)* |
| **AMD RX 9060 XT (8G) / RX 7650 GRE / RX 7600 / RX 6600–6800 / Intel Arc A750 & B580** | `09_Mid_8GB_AMD_Intel_FSR_2xFSRFG` | 8G 配 `8GB_Max1024`；12–16G 配 `12GB+_FullRes` | **Skybox + 开云** + 缩距水坑 + **FSR Performance**（RDNA 4 自动 **FSR 4 ML** / RDNA 2–3 与 Intel 走 FSR 3）+ **2x FSR-FG** + 8GB 显存调校 |

### CPU / 物理内存预设速查表（`VCRTXRemix\RemixCore.ini`）

| 你的 CPU / 物理内存 | 推荐预设 | 档位说明 |
|---|---|---|
| 高端 CPU + 32GB+ 内存 | `01_High_CPU_32GB+_RAM` | 完整反射、流式加载与动画视距 + 开启增强植被 |
| 中端 CPU + 24GB+ 内存 | `02_Mid_CPU_24GB+_RAM` | 均衡反射、流式加载与动画视距 + 开启增强植被 |
| 入门 CPU + 16GB+ 内存 | `03_Low_CPU_16GB+_RAM` | 紧凑流式加载与动画视距 + 开启增强植被 |
| 中端 CPU + **16GB 关闭增强植被** | `04_Mid_CPU_16GB_RAM_NoVegetationIPL` | 均衡 CPU 档位 + **关闭增强植被** |
| 入门 CPU + **16GB 关闭增强植被** | `05_Low_CPU_16GB_RAM_NoVegetationIPL` | 紧凑 CPU 档位 + **关闭增强植被** |

安装器目录内附带 `常见问题与显存指南_Q&A.docx` 供查阅。

## 快捷键与使用提示

| 快捷键 | 功能 |
|---|---|
| `F10` | 打开或关闭 **RemixCore** 游戏内中文 ImGui 设置面板（大部分选项即时预览，需点保存持久化） |
| `Esc` | 关闭 RemixCore 设置面板 |
| `Alt+X` | 打开或关闭 **RTX Remix / Remix Plus** 菜单 |
| `Alt+H` | 显示或隐藏 **DXVK HUD** 性能浮窗 |
| `F5` | 快速开关地图植被（`Vegetation IPL`） |

> [!TIP]
> **调优小贴士：**
> - 全部预设默认已隐藏性能浮窗并关闭调试日志；需要查看帧率时随时按 `Alt+H` 即可。
> - `F10` 面板里的“重置全部为默认值”只会暂存默认值，仍需点击**保存**才会写入 `RemixCore.ini`。

## 卸载方式

### 方式一：通过安装器一键卸载（推荐）
1. 运行安装器并选中你的 GTA: Vice City 游戏目录；
2. 点击**卸载**，安装器会自动清理已安装的 Mod 文件并还原 `gta-vc.exe.bak` 与 `models\generic\player.bmp.bak`（可勾选保留 `RTXMOD` RTX 资产）。

### 方式二：手动卸载
1. 删除游戏根目录下的 `d3d9.dll`、`.trex\`、`rtx-remix\`、`VCRTXRemix\`、`rtx.conf`、`user.conf`、`dxvk.conf`、`bridge.conf`、`remix-shaders\`；
2. 移除 `RemixCoreVC.asi` / `MVLFixes.asi`（位于 `modloader\scripts\` 或游戏根目录）以及不需要的 ModLoader 子目录；
3. 如安装器生成了备份文件，将 `gta-vc.exe.bak` 还原为 `gta-vc.exe`，将 `models\generic\player.bmp.bak` 还原为 `player.bmp`。

## Runtime 定制与插件概览

<details>
<summary>展开查看 VC Runtime Fork 新增子系统、RemixCoreVC 模块与上游技术文档</summary>

### VC Runtime Fork 新增子系统（`dxvk-remix`）
在 [Remix Plus（`RemixProjGroup/dxvk-remix`）](https://github.com/RemixProjGroup/dxvk-remix) 基础上，本仓库针对罪恶都市扩展了以下 Runtime 子系统与 Remix API：
- **水体、泡沫、焦散与水下光学**：GPU 实时海洋与拍岸浪模拟、湿润沙滩、船体尾浪与脚步涟漪、局部水体（泳池/喷泉）、水面折射、水底与体积焦散、水下丁达尔光束及水下散射。
- **湿润、降雨与表面特效**：动态湿润、GPU 遮雨图遮挡与水坑*（起源自 [xoxor4d 的 `gta4-rtx`](https://github.com/xoxor4d/gta4-rtx)，针对罪恶都市改良适配）*；贴地燃烧瓶汽油水坑（虹彩反光与燃烧消退）；3D 立体降雨与屏幕镜头水滴*（起源自 [Remix Plus](https://github.com/RemixProjGroup/dxvk-remix) Legacy Precipitation 功能）*。
- **天空、体积云与体积光柱**：雨后双彩虹（带 3D 几何遮挡与实时光追倒影）、Skybox + NUMOS 体积云混合与闪电支持、自定义 DDS 月亮贴图，以及灯塔/夜店局部体积聚光柱。
- **光照、材质与程序化植被**：实验性建筑夜景亮窗、Gobo 聚光投影、OpenPBR 车身清漆、GPU 程序化草地与局部球形光源筛选。
- **自定义后处理套件**：GPU 光晕与星芒、太阳眩光与日晕、外部帧缓冲反馈式 VC Trails 与景深对焦控制。
- **留存世界管线与扩展 Remix API**：持久化留存世界与静态合批、成对原生绘制处理、蒙皮网格重定向，以及面向留存几何、GPU 水体模拟、局部星芒和景深对焦的 C API 扩展。

### 游戏端插件（`RemixCoreVC`）
- **核心 Runtime 与设置面板（`F10`）**：负责生命周期、Remix API 初始化与降级、配置迁移以及中英双语 ImGui 设置面板。
- **灯光与车辆系统**：全城街灯与霓虹、灯塔体积聚光、夜店聚光灯、车灯损坏绑定与分车型 Gobo 大灯、第一人称瞄准射灯以及警用直升机探照灯。
- **粒子与特效**：游戏原生与自定义粒子转自发光网格、多层次爆炸、燃烧瓶汽油地面投影与燃烧火焰、自发光曳光弹道、3 层消防栓水柱与晴天白昼航迹云。
- **渲染、天空、天气与水体**：材质色彩/粗糙度修正、OpenPBR 车身清漆开关、过场动画补光与摄影控制、日月天空同步、天气与防雨区桥接，以及原版水面与水体交互控制。
- **WorldMesh、反剔除、IPL 与捕获工具**：留存式建筑/蒙皮提交、宽视锥与成对建筑 LOD 保护、Vegetation IPL（`F5`）、原生 IPL 过滤、DFF Capture 与 Texture Hash。

### 上游 Remix Plus 参考文档
- [Remix Plus v2 更新日志](docs/CHANGELOG.md) · [Runtime 选项参考（`RtxOptions.md`）](RtxOptions.md)
- [Remix API 参考](docs/RemixApi.md) · [Remix Sky API](docs/RemixSkyAPI.md) · [Light Gobos 指南](docs/LightGobos.md)
- [RemixFX 后处理](docs/RemixFx.md) · [路径追踪性能模式说明](documentation/PtPerformance.md)

</details>

## 从源码编译

### 1. 定制 Runtime（`351papapa/dxvk-remix`）
- **环境要求**：Windows 10/11、Visual Studio 2026（VS 18）或 2022（含 x64 C++ 工具集，32 位桥接层需 MSVC v142）、Windows SDK `10.0.19041.0+`、Meson `1.8.2+`、Ninja、Vulkan SDK `1.4.313.2+`、CMake `3.30+`、Python `3.9+`。
```powershell
git clone --recursive https://github.com/351papapa/dxvk-remix.git
cd dxvk-remix
git submodule update --init --recursive   # 如未使用 --recursive 克隆

.\scripts\build.ps1          # 64 位 Runtime -> _output/（支持 -Flavor、-Clean、-Jobs）
.\bridge\scripts\build.ps1   # 32 位桥接层   -> bridge/_output/
```

### 2. 游戏端插件（[`351papapa/RemixCoreVC`](https://github.com/351papapa/RemixCoreVC) 与 [`351papapa/MVLFixes`](https://github.com/351papapa/MVLFixes)）
- **环境要求**：支持 `v145` 工具集的 Visual Studio MSVC、Windows SDK，以及已编译出 x86 `plugin_vc.lib` 的 [Plugin SDK](https://github.com/DK22Pac/plugin-sdk)。

**RemixCoreVC（`RemixCoreVC.asi`）：**
```powershell
git clone https://github.com/351papapa/RemixCoreVC.git
cd RemixCoreVC
$env:PLUGIN_SDK_DIR = '<plugin-sdk 完整路径>'
.\build.ps1
```
- 也支持参数 `-PluginSdkDir '<路径>'` 与 `-MSBuild '<MSBuild.exe 路径>'`。编译输出：`build\bin\RemixCoreVC.asi`。

**MVLFixes（`MVLFixes.asi`）：**
```powershell
git clone https://github.com/351papapa/MVLFixes.git
cd MVLFixes
.\build-mvlfixes.ps1 -PluginSdkDir '<plugin-sdk 完整路径>' -MSBuild '<MSBuild.exe 路径>'
```
- 也可设置环境变量 `PLUGIN_SDK_DIR` 后，在 Visual Studio 中使用 `Release GTA-VC | Win32` 构建 `MVLFixes.vcxproj`。

## 问题反馈指南

请在本仓库 [Issues](https://github.com/351papapa/dxvk-remix/issues) 提交反馈（在 `Alt+X` 菜单中点击 **Open Log Folder** 可快速定位日志目录），建议附带：

- 显卡型号、显存容量、驱动版本以及所使用的 GPU / CPU 预设名称；
- 问题现象、复现步骤，以及画面异常截图；
- `<游戏目录>\rtx-remix\logs\` 下的 `remix-dxvk.log`、`bridge32.log` 与 `bridge64.log`（重启游戏后，上次会话日志会保留为 `*.prev.log`）；
- 若发生崩溃，请附上 `<游戏目录>\rtx-remix\logs\.sentry-native\reports\` 中最新的 `.dmp` 文件（崩溃报告仅保存于本地，不会自动上传）；
- 如修改过配置，请一并附上 `user.conf` 与 `VCRTXRemix\RemixCore.ini`。

## 致谢

### 核心渲染与功能致谢
- [NVIDIA RTX Remix (`dxvk-remix`)](https://github.com/NVIDIAGameWorks/rtx-remix)
- [Remix Plus (`RemixProjGroup/dxvk-remix`)](https://github.com/RemixProjGroup/dxvk-remix) — [Kim2091 (Sparkles)](https://github.com/Kim2091)、[CR (sambow23)](https://github.com/sambow23)
- [xoxor4d (`gta4-rtx`)](https://github.com/xoxor4d/gta4-rtx) — 雨天湿润与遮雨图系统起源（针对罪恶都市改良与适配）及 GTA RTX 代码参考。
- [Gamination](https://github.com/Gamination) — 过场动画补光思路起源与罪恶都市 RTX Remix 参考。
- [RenderHook (`petrgeorgievsky/gtarenderhook`)](https://github.com/petrgeorgievsky/gtarenderhook) — RenderWare / GTA 渲染挂钩参考。
- [cobalticarus92](https://www.youtube.com/@cobalt92) 与 [Hemry](https://www.youtube.com/@Hemry81) — 部分 RTX 资产致谢。
- [Plugin SDK](https://github.com/DK22Pac/plugin-sdk)（MIT）、[Dear ImGui](https://github.com/ocornut/imgui)（MIT）、AMD FidelityFX SDK、Intel XeSS、OpenUSD

### 必选与推荐第三方 VC 插件清单

| 分类 | 插件名称 | 开源协议 | 官方原网页链接 |
|---|---|---|---|
| **必装** | Ultimate ASI Loader | MIT | https://github.com/ThirteenAG/Ultimate-ASI-Loader |
| **必装** | ModLoader | MIT | https://github.com/thelink2012/modloader |
| **必装** | SilentPatch (VC) | MIT | https://github.com/CookiePLMonster/SilentPatch |
| **必装** | Open Limit Adjuster (`III.VC.SA.LimitAdjuster`) | MIT | https://github.com/GTAmodding/III.VC.SA.LimitAdjuster |
| **必装** | MinHook (`MinHook.x86.dll`) | BSD 2-Clause | https://github.com/TsudaKageyu/minhook |
| **必装** | Project2DFX（`VCLodLights` 锁定版本 `25.09.2026-d80844f`） | GPL-3.0 | https://github.com/ThirteenAG/III.VC.SA.IV.Project2DFX/tree/d80844f |
| **必装** | WindowedMode (`III.VC.SA.WindowedMode`) | GPL-3.0 | https://github.com/ThirteenAG/III.VC.SA.WindowedMode |
| **必装** | RunDLL32 Fix（Swoorup） | - | GTAGarage / [MixMods 归档页](https://www.mixmods.com.br/2016/02/rundll32exe-fix-corrigir-jogo-nao-abrindo.html) |
| **推荐** | Widescreen Fixes Pack (VC) | GPL-3.0 | https://github.com/ThirteenAG/WidescreenFixesPack |
| **推荐** | SaveLoader (`III.VC.SA.SaveLoader`) | GPL-3.0 | https://github.com/ThirteenAG/III.VC.SA.SaveLoader |
| **推荐** | Vice City Neons v5（VCS 霓虹） | GPL-3.0 | https://github.com/ThirteenAG/ViceCityNeons |
| **推荐** | Classic Axis | - | https://github.com/gennariarmando/classic-axis |
| **推荐** | SACarCam | - | https://github.com/erorcun/SACarCam |
| **推荐** | Maxo's Vehicle Loader (MVL 0.99d) | - | https://www.moddb.com/mods/maxos-vehicle-loader/downloads/maxos-vehicle-loader-099d |
| **可选** | CLEO for GTA VC | - | https://github.com/cleolibrary/III.VC.CLEO |

完整第三方许可全文与署名声明请参阅 [`CREDITS.md`](CREDITS.md)、[`ThirdPartyLicenses.txt`](ThirdPartyLicenses.txt)、[`bridge/ThirdPartyLicenses.txt`](bridge/ThirdPartyLicenses.txt) 以及 [RemixCoreVC `THIRD_PARTY_NOTICES.md`](https://github.com/351papapa/RemixCoreVC/blob/main/THIRD_PARTY_NOTICES.md)。

<div align="center" markdown="1">

感谢所有参与预设测试和提出建议的玩家与开发者！

</div>
