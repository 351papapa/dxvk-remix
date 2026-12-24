<h1 align="center">Grand Theft Auto: Vice City - RTX Remix (Remix Plus)</h1>

<br>

<div align="center" markdown="1">

English · **[简体中文](README.zh-CN.md)**

Built on [Remix Plus](https://github.com/RemixProjGroup/dxvk-remix) (a fork of NVIDIA [RTX Remix](https://github.com/NVIDIAGameWorks/rtx-remix)).  
Compatible with __Grand Theft Auto: Vice City (PC 1.0)__

[Releases](https://github.com/351papapa/dxvk-remix/releases) · [RemixCoreVC Plugin](https://github.com/351papapa/RemixCoreVC) · [Updates Repo](https://github.com/351papapa/VCRTXRemix-Updates) · [MVLFixes](https://github.com/351papapa/MVLFixes) · [Report Issues](https://github.com/351papapa/dxvk-remix/issues)

<br>

![Ocean Drive Rainy Night, Neon Reflections & 3D Precipitation](.github/img/overview.jpg)

</div>

<div align="center" markdown="1">

### Table of Contents

__[Overview](#overview)__  
__[Highlights](#highlights)__  
__[Screenshots](#screenshots)__  
__[Installing & Hardware Presets](#installing--hardware-presets)__  
__[Usage & Controls](#usage--controls)__  
__[Uninstalling](#uninstalling)__  
__[Runtime Fork & Plugin Overview](#runtime-fork--plugin-overview)__  
__[Compiling](#compiling)__  
__[Reporting Issues](#reporting-issues)__  
__[Credits](#credits)__  

<br>

</div>

## Overview

<div align="center" markdown="1">

First and foremost, __this is not an official remaster__.  
It is a path-tracing compatibility and visual enhancement mod for vanilla _Grand Theft Auto: Vice City (1.0)_, composed of this custom **Remix Plus Runtime** fork (`351papapa/dxvk-remix`), the unified game-side plugin [__RemixCoreVC__](https://github.com/351papapa/RemixCoreVC), and companion **RTX assets** (PBR textures and materials, high-detail vehicles and cutscene models, enhanced terrain and world models, and optimized 3D vegetation).

<br>

All mod assets and plugins are loaded through [ModLoader](https://github.com/thelink2012/modloader).

<br>

To accommodate different hardware configurations, this project includes **9 GPU presets** (tuned for **1080p**), **5 CPU/RAM streaming presets**, and **3 VRAM-tiered RTX Assets** (`6GB` / `8GB` / `12GB+`).

</div>

<br>

> [!IMPORTANT]
> - **Hardware Ray Tracing GPU required:** Vulkan hardware ray tracing is mandatory (minimum **RTX 2060 6GB / AMD RX 6000 series / Intel Arc A-series**). **GTX 10 / 16 series GPUs without hardware ray tracing are not supported.**
> - **Unofficial community project:** Not affiliated with, endorsed by, or supported by Rockstar Games, NVIDIA, DXVK, or upstream Remix Plus. Please report issues in this repository's [issue tracker](https://github.com/351papapa/dxvk-remix/issues), not to NVIDIA, DXVK, or upstream Remix Plus.

## Highlights

###### The good:
- **Remix Plus v2 + NUMOS Sky & Haze v3** — Physically based atmosphere, volumetric clouds with depth and motion vectors, post-rain double rainbows with ray-traced reflections, 1:1 vanilla thunder-synced lightning (both NUMOS and Skybox modes), distance haze, dynamic weather presets, HDR10 output, and the new tone curve.
- **Modern Upscaling, Denoising & Frame Generation** — Supports NVIDIA DLSS, Ray Reconstruction (RR1 & RR2), DLSS Frame Generation (up to 6x on RTX 50 series), HUD-less frame generation, AMD FSR (automatic FSR 4 ML on RDNA 4 / FSR 3 on RDNA 2–3 & Intel) + FSR-FG, Intel XeSS, SHaRC indirect radiance caching, and Path Tracing Performance Mode with sparse rendering.
- **Dynamic Wetness, Rain Map & 3D Precipitation** — Wet surfaces and puddles with rain-map roof/interior occlusion (wetness system originated from [xoxor4d's `gta4-rtx`](https://github.com/xoxor4d/gta4-rtx), adapted and improved for Vice City), paired with 3D rain and camera lens droplets adapted from [Remix Plus](https://github.com/RemixProjGroup/dxvk-remix)'s legacy precipitation feature.
- **OpenPBR Vehicle Paint Clearcoat Toggle** — Automatically applies physical OpenPBR clearcoat reflections to primary and secondary vehicle paint, toggleable live in the in-game **F10** menu.
- **Dynamic Ocean & Water Interaction** — GPU-simulated ocean and beach waves, shoreline foam and wet sand, boat hull waves and wakes, footstep splashes, water refraction, underwater caustics, underwater sun shafts, and underwater scattering.
- **Multi-Layer Explosions, Reworked Molotov VFX, Ballistics & Fire Hydrant**:
  - Unified multi-layer GPU explosions (flash, emissive fireball, debris, embers, dust ring, water column, and dynamic light).
  - Reworked Molotov effects with iridescent wet spilled-petrol ground projection and active burning flame VFX.
  - Emissive bullet tracers, 3-layer GPU fire hydrant jet and mist, and daylight Airtrain contrails with world-space depth and occlusion.
- **Gobo Light Projection & Full-City Lighting**:
  - Vehicle-class headlight Gobo profiles for classic/utility cars and motorcycles.
  - First-person aiming tactical spotlight and police helicopter Nightsun searchlight with Gobo projection.
  - Whole-city streetlamps, neons, traffic lights, rotating lighthouse volumetric beam, Malibu club strobe spotlights, and Stadium LED.
- **Experimental Window Lighting** — Experimental nighttime lit building windows and street-lamp/neon rules.
- **Enhanced Models, Terrain & Optimized Vegetation** — High-detail vehicles, cutscene models, enhanced terrain and world models, and optimized 3D vegetation (`F5` live toggle).
- **Built-in Cutscene Fill Lighting & Draw Distance** — Cutscene fill lighting (idea inspired by [Gamination](https://github.com/Gamination)'s Vice City RTX Remix project), built-in cutscene shadow removal, and extended LOD draw distance.
- **Retained Scene & Anti-Culling** — Retained world scene submission with cross-save cache retention, 360-degree visibility and paired building LOD preservation, and ray-traced building occlusion.
- **Real-Time F10 ImGui Panel** — In-game **F10** settings panel with live preview and save, **Alt+X** Remix menu, DFF Capture, and Texture Hash tools.

###### The bad:
- **Strict hardware & game version requirements** — Requires a Vulkan hardware ray-tracing GPU (GTX 10 / 16 series are not supported) and a clean PC **1.0** `gta-vc.exe` (Steam / 1.1 users must downgrade to 1.0 first).
- **Heavy GPU, VRAM & CPU demands** — Full path tracing and draw-call interception on a 2002 32-bit engine carry significant overhead; lower-VRAM GPUs and older CPUs require lower presets or RTX Assets.
- **Work-in-progress & experimental visuals** — Features such as experimental window lighting, dynamic wetness, and complex scenes can still exhibit minor lighting, reflection, or culling quirks.
- **Incompatible with other graphics wrappers** — ENB, SkyGFX, RenderHook, ReShade, and similar D3D8/D3D9 graphics mods conflict with RTX Remix and are not supported.

## Screenshots

| | |
| :---: | :---: |
| ![OpenPBR Vehicle Clearcoat & NUMOS Volumetric Clouds on Ocean Drive](.github/img/01.jpg)<br>**OpenPBR Vehicle Clearcoat & NUMOS Clouds** | ![Post-Rain Double Rainbow & Ray-Traced Wet-Road Reflections](.github/img/02.jpg)<br>**Post-Rain Double Rainbow & Wet-Road Reflections** |
| ![Pool Water Refraction, Underwater Caustics & Palm Shadows](.github/img/03.jpg)<br>**Pool Water Refraction & Underwater Caustics** | ![Lighthouse Volumetric Beam, Full Moon & NUMOS Night Clouds](.github/img/04.jpg)<br>**Lighthouse Volumetric Beam & Night Clouds** |
| ![Vice City Sunset Skyline](.github/img/05.jpg)<br>**Sunset Skyline & Experimental Window Lighting** | ![Multi-Layer Ocean Explosion & Dynamic Water Waves](.github/img/06.jpg)<br>**Multi-Layer Ocean Explosion & Dynamic Waves** |
| ![Reworked Molotov Iridescent Petrol Puddle & Burning Flames](.github/img/07.jpg)<br>**Reworked Molotov Petrol Puddle & Flames** | ![Malibu Club Volumetric Spotlights](.github/img/08.jpg)<br>**Malibu Club Volumetric Spotlights** |

## Installing & Hardware Presets

Start with a clean installation of **Grand Theft Auto: Vice City (PC 1.0)**.

### Auto Installer (Recommended)

1. Download and extract `RTX-Remix-VC-Installer-EN-*.zip`, then open `VCRTXRemix-Installer-EN.exe`.
2. Select your clean **Grand Theft Auto: Vice City (1.0)** folder.
3. Choose the GPU and CPU/RAM presets for your hardware, the matching RTX Assets tier, and any optional plugins you want to include.
4. Click **Install / Update** — the installer will automatically download the Runtime and RTX Assets; wait until the download and installation finish.

### GPU / VRAM Preset Reference (`user.conf` + RTX Assets)

*All presets below are tuned for **1080p**.*

| GPU | Recommended GPU Preset (`user.conf`) | Recommended RTX Assets | Key Highlights |
|---|---|---|---|
| **RTX 5090 (32G) / RTX 5080 (16G)** | `01_Ultra_5090_5080_16GB+` | `03_TexturePack_12GB+_FullRes` | **NUMOS Sky + Clouds**, full puddles, DLSS Quality + RR + **4x DLSS-FG**, Neural Uplift, Ultra indirect lighting |
| **RTX 5070 Ti (16G/12G) / 5070 (12G) / 4080 / 4070 Ti Super / 4070 Super** | `02_VeryHigh_5070_5070Ti_12GB+` | `03_TexturePack_12GB+_FullRes` | **NUMOS Sky + Clouds**, full puddles, DLSS Balanced + RR + **DLSS-FG (50-series 4x / 40-series 2x)**, full path tracing (PT Performance Mode off) |
| **RTX 5060 Ti 16GB** | `03_High_5060Ti_16GB` | `03_TexturePack_12GB+_FullRes` | **NUMOS Sky + Clouds**, full puddles, DLSS Balanced + RR + **4x DLSS-FG**, PT Performance Mode on |
| **AMD RX 9070 XT / 9070 (16G) / RX 7900 XT & XTX / RX 9060 XT 16G (1080p)** | `04_AMD_9070XT_16GB_FSR4` | `03_TexturePack_12GB+_FullRes` | **NUMOS Sky + Clouds**, full puddles, **FSR Balanced** (RDNA 4 auto **FSR 4 ML** / RDNA 3 FSR 3), **2x FSR-FG**, PT Performance Mode on |
| **RTX 5060 Ti 8GB / RTX 5060 (Desktop & Laptop 8G) / RTX 5050 Laptop 8G** | `05_Mid_8GB_RTX5060_5060Ti8G_Laptop_4xFG` | `03_TexturePack_8GB_Max1024` | **Skybox + Clouds**, reduced puddle range, DLSS Performance + RR + **4x DLSS-FG (lightweight model)**, 8GB VRAM tuning |
| **RTX 4060 / RTX 4060 Laptop (8G)** | `06_Mid_8GB_RTX4060_2xFG` | `03_TexturePack_8GB_Max1024` | **Skybox + Clouds**, reduced puddle range, DLSS Performance + RR2 + **2x DLSS-FG (lightweight model)**, 8GB VRAM tuning |
| **RTX 30 Series 8GB+ (3060 12G / 3060 Ti / 3070 / 3070 Laptop / 3080)** | `07_Mid_8GB_RTX30_Series_2xFSRFG` | 8GB → `8GB_Max1024`; 10–12GB → `12GB+_FullRes` | **Skybox + Clouds**, reduced puddle range, DLSS Performance + RR1 + **2x FSR-FG** *(RTX 3060 Laptop 6GB: use preset `08`)* |
| **RTX 3060 Laptop (6G) / RTX 2060 (6G) / 20 Series / RTX 3050 (6G/8G)** | `08_Low_6GB_VRAM_RTX2060_UltraPerf_2xFSRFG` | `03_TexturePack_6GB_Max512` | **Skybox (clouds off)**, basic wetness without puddles, **DLSS Ultra Performance**, RR off, **2x FSR-FG** *(disable FG in Alt+X on 4GB 3050 Laptop)* |
| **AMD RX 9060 XT (8G) / RX 7650 GRE / RX 7600 / RX 6600–6800 / Intel Arc A750 & B580** | `09_Mid_8GB_AMD_Intel_FSR_2xFSRFG` | 8GB → `8GB_Max1024`; 12–16GB → `12GB+_FullRes` | **Skybox + Clouds**, reduced puddle range, **FSR Performance** (RDNA 4 **FSR 4 ML** / RDNA 2–3 & Intel FSR 3), **2x FSR-FG**, 8GB VRAM tuning |

### CPU / RAM Streaming Preset Reference (`VCRTXRemix\RemixCore.ini`)

| CPU / System RAM | Recommended Preset | Profile Summary |
|---|---|---|
| High-end CPU + 32GB+ RAM | `01_High_CPU_32GB+_RAM` | Full reflection, streaming & animation range + Enhanced Vegetation on |
| Mid-range CPU + 24GB+ RAM | `02_Mid_CPU_24GB+_RAM` | Balanced reflection, streaming & animation range + Enhanced Vegetation on |
| Entry CPU + 16GB+ RAM | `03_Low_CPU_16GB+_RAM` | Compact streaming & animation range + Enhanced Vegetation on |
| Mid-range CPU + **16GB RAM (No Enhanced Veg)** | `04_Mid_CPU_16GB_RAM_NoVegetationIPL` | Balanced CPU range + **Enhanced Vegetation disabled** |
| Entry CPU + **16GB RAM (No Enhanced Veg)** | `05_Low_CPU_16GB_RAM_NoVegetationIPL` | Compact CPU range + **Enhanced Vegetation disabled** |

`FAQ_and_VRAM_Guide_Q&A.docx` is included in the installer folder for reference.

## Usage & Controls

| Hotkey | Action |
|---|---|
| `F10` | Open or close the in-game **RemixCore** ImGui settings panel (live preview; click Save to persist) |
| `Esc` | Close the RemixCore settings panel |
| `Alt+X` | Open or close the **RTX Remix / Remix Plus** menu |
| `Alt+H` | Toggle the **DXVK HUD** overlay |
| `F5` | Quick-toggle map vegetation (`Vegetation IPL`) |

> [!TIP]
> **Tuning Tips:**
> - All GPU presets hide the performance HUD and disable debug logging by default. Press `Alt+H` anytime to toggle FPS and frametimes.
> - Clicking **Reset All to Defaults** in the `F10` menu stages defaults without writing until you click **Save**.

## Uninstalling

### Option 1: Uninstall via the Installer (Recommended)
1. Run `VCRTXRemix-Installer-EN.exe` and select your GTA: Vice City folder.
2. Click **Uninstall** to remove installed mod files and automatically restore `gta-vc.exe.bak` and `models\generic\player.bmp.bak` (you can optionally choose to keep `RTXMOD` RTX Assets).

### Option 2: Manual Uninstall
1. Remove `d3d9.dll`, `.trex\`, `rtx-remix\`, `VCRTXRemix\`, `rtx.conf`, `user.conf`, `dxvk.conf`, `bridge.conf`, and `remix-shaders\`.
2. Remove `RemixCoreVC.asi` / `MVLFixes.asi` (either from `modloader\scripts\` or the game root) and any ModLoader folders you no longer want.
3. Restore `gta-vc.exe.bak` → `gta-vc.exe` and `models\generic\player.bmp.bak` → `player.bmp` if created by the installer.

## Runtime Fork & Plugin Overview

<details>
<summary>Expand Vice City Runtime fork additions, RemixCoreVC modules & upstream Remix Plus docs</summary>

### Vice City Runtime Fork Additions (`dxvk-remix`)
Built on top of [Remix Plus (`RemixProjGroup/dxvk-remix`)](https://github.com/RemixProjGroup/dxvk-remix), this fork adds Vice City–oriented runtime subsystems and Remix API extensions:
- **Water, Foam, Caustics & Underwater Optics**: GPU ocean and shoreline wave simulation, wet beach sand, boat hull waves/wakes, footstep ripples, local water volumes (pools/fountains), refraction, projected and volumetric caustics, underwater sun shafts, and underwater scattering.
- **Wetness, Precipitation & Surface Effects**: Dynamic wetness, GPU rain-map occlusion, and puddles *(origin: [xoxor4d's `gta4-rtx`](https://github.com/xoxor4d/gta4-rtx), adapted and improved for Vice City)*; conformal Molotov petrol puddle with iridescent reflection and combustion; 3D precipitation and screen-space camera lens drops *(origin: legacy precipitation feature in [Remix Plus](https://github.com/RemixProjGroup/dxvk-remix))*.
- **Sky, Clouds & Volumetric Beams**: Post-rain double rainbows with occlusion and ray-traced reflections, Skybox + NUMOS clouds hybrid with lightning support, custom DDS moon textures, and volumetric spotlight beams.
- **Lighting, Materials & Procedural Foliage**: Experimental building window lighting, Gobo spotlight projection, OpenPBR vehicle paint clearcoat, GPU procedural grass, and local-sphere light selection.
- **Custom Post-FX Suite**: GPU local light coronas and starbursts, sun flare and solar halo, external framebuffer-feedback VC Trails, and host depth-of-field focus control.
- **Retained World Pipeline & Extended Remix API**: Persistent retained world and static batching, paired legacy draw handling, skinned mesh retargeting, and C API extensions for retained geometry, GPU water simulation, local starbursts, and DoF focus.

### Game-Side Plugin (`RemixCoreVC`)
- **Core & Settings Panel (`F10`)**: Plugin lifecycle, Remix API initialization/fallback, config migration, and ImGui pages.
- **Lighting & Vehicles**: City lights, lighthouse volumetric beam, club spotlights, vehicle lights and damage binding, Gobo headlights, first-person aiming spotlight, and police helicopter searchlight.
- **Particles & Effects**: Native-to-RTX mesh/emissive conversion, multi-layer explosions, Molotov petrol puddle and burning flames, bullet tracers, fire hydrant jet/mist, and daylight Airtrain contrails.
- **Rendering, Sky, Weather & Water**: Material color/roughness corrections, OpenPBR vehicle paint clearcoat toggle, cutscene fill lighting, sky/sun/moon sync, weather and no-rain zone sync, and native water/interaction controls.
- **WorldMesh, Anti-Culling, IPL & Capture Tools**: Retained WorldMesh submission, wide frustum & LOD preservation, Vegetation IPL (`F5`), Native IPL filtering, DFF Capture, and Texture Hash.

### Upstream Remix Plus Documentation
- [Remix Plus v2 Changelog](docs/CHANGELOG.md) · [Generated Runtime Options (`RtxOptions.md`)](RtxOptions.md)
- [Remix API Reference](docs/RemixApi.md) · [Remix Sky API](docs/RemixSkyAPI.md) · [Light Gobos](docs/LightGobos.md)
- [RemixFX Post-Processing](docs/RemixFx.md) · [Path Tracing Performance Mode](documentation/PtPerformance.md)

</details>

## Compiling

### 1. Custom Runtime (`351papapa/dxvk-remix`)
- **Requirements:** Windows 10/11, Visual Studio 2026 (VS 18) or 2022 (with x64 C++ tools; MSVC v142 for the 32-bit bridge), Windows SDK `10.0.19041.0+`, Meson `1.8.2+`, Ninja, Vulkan SDK `1.4.313.2+`, CMake `3.30+`, and Python `3.9+`.
```powershell
git clone --recursive https://github.com/351papapa/dxvk-remix.git
cd dxvk-remix
git submodule update --init --recursive   # if cloned without --recursive

.\scripts\build.ps1          # 64-bit runtime -> _output/ (supports -Flavor, -Clean, -Jobs)
.\bridge\scripts\build.ps1   # 32-bit bridge  -> bridge/_output/
```

### 2. Game Plugins ([`351papapa/RemixCoreVC`](https://github.com/351papapa/RemixCoreVC) & [`351papapa/MVLFixes`](https://github.com/351papapa/MVLFixes))
- **Requirements:** Visual Studio MSVC toolchain supporting `v145`, Windows SDK, and [Plugin SDK](https://github.com/DK22Pac/plugin-sdk) with a built x86 `plugin_vc.lib`.

**RemixCoreVC (`RemixCoreVC.asi`):**
```powershell
git clone https://github.com/351papapa/RemixCoreVC.git
cd RemixCoreVC
$env:PLUGIN_SDK_DIR = '<full path to plugin-sdk>'
.\build.ps1
```
- You can also pass `-PluginSdkDir '<path>'` or `-MSBuild '<path to MSBuild.exe>'`. Output: `build\bin\RemixCoreVC.asi`.

**MVLFixes (`MVLFixes.asi`):**
```powershell
git clone https://github.com/351papapa/MVLFixes.git
cd MVLFixes
.\build-mvlfixes.ps1 -PluginSdkDir '<full path to plugin-sdk>' -MSBuild '<path to MSBuild.exe>'
```
- Or set `PLUGIN_SDK_DIR` and build `MVLFixes.vcxproj` in Visual Studio using `Release GTA-VC | Win32`.

## Reporting Issues

Open an issue in this repository's [issue tracker](https://github.com/351papapa/dxvk-remix/issues) (use the **Open Log Folder** button in the `Alt+X` menu to locate logs quickly) and include:

- Your GPU model, VRAM size, driver version, and selected GPU/CPU presets.
- What happened, reproduction steps, and a screenshot if it is a visual issue.
- Logs from `<game>\rtx-remix\logs\`: `remix-dxvk.log`, `bridge32.log`, and `bridge64.log` (after a relaunch, the previous session's logs are saved as `*.prev.log`).
- After a crash, the newest `.dmp` file from `<game>\rtx-remix\logs\.sentry-native\reports\` (crash reports are stored locally and never uploaded).
- Your `user.conf` and `VCRTXRemix\RemixCore.ini` if modified.

## Credits

### Core Rendering & Feature Credits
- [NVIDIA RTX Remix (`dxvk-remix`)](https://github.com/NVIDIAGameWorks/rtx-remix)
- [Remix Plus (`RemixProjGroup/dxvk-remix`)](https://github.com/RemixProjGroup/dxvk-remix) — [Kim2091 (Sparkles)](https://github.com/Kim2091), [CR (sambow23)](https://github.com/sambow23)
- [xoxor4d (`gta4-rtx`)](https://github.com/xoxor4d/gta4-rtx) — Origin of the wetness & rain-map system (adapted and improved for Vice City) and GTA RTX code references.
- [Gamination](https://github.com/Gamination) — Origin of the cutscene fill-lighting idea and Vice City RTX Remix references.
- [RenderHook (`petrgeorgievsky/gtarenderhook`)](https://github.com/petrgeorgievsky/gtarenderhook) — RenderWare / GTA rendering hook references.
- [cobalticarus92](https://www.youtube.com/@cobalt92) & [Hemry](https://www.youtube.com/@Hemry81) — Selected RTX assets.
- [Plugin SDK](https://github.com/DK22Pac/plugin-sdk) (MIT), [Dear ImGui](https://github.com/ocornut/imgui) (MIT), AMD FidelityFX SDK, Intel XeSS, OpenUSD

### Required & Recommended Third-Party VC Plugins

| Category | Plugin | License | Official Link |
|---|---|---|---|
| **Required** | Ultimate ASI Loader | MIT | https://github.com/ThirteenAG/Ultimate-ASI-Loader |
| **Required** | ModLoader | MIT | https://github.com/thelink2012/modloader |
| **Required** | SilentPatch (VC) | MIT | https://github.com/CookiePLMonster/SilentPatch |
| **Required** | Open Limit Adjuster (`III.VC.SA.LimitAdjuster`) | MIT | https://github.com/GTAmodding/III.VC.SA.LimitAdjuster |
| **Required** | MinHook (`MinHook.x86.dll`) | BSD 2-Clause | https://github.com/TsudaKageyu/minhook |
| **Required** | Project2DFX (`VCLodLights` pinned build `25.09.2026-d80844f`) | GPL-3.0 | https://github.com/ThirteenAG/III.VC.SA.IV.Project2DFX/tree/d80844f |
| **Required** | WindowedMode (`III.VC.SA.WindowedMode`) | GPL-3.0 | https://github.com/ThirteenAG/III.VC.SA.WindowedMode |
| **Required** | RunDLL32 Fix (Swoorup) | - | GTAGarage / [MixMods Archive](https://www.mixmods.com.br/2016/02/rundll32exe-fix-corrigir-jogo-nao-abrindo.html) |
| **Optional** | Widescreen Fixes Pack (VC) | GPL-3.0 | https://github.com/ThirteenAG/WidescreenFixesPack |
| **Optional** | SaveLoader (`III.VC.SA.SaveLoader`) | GPL-3.0 | https://github.com/ThirteenAG/III.VC.SA.SaveLoader |
| **Optional** | Vice City Neons v5 (VCS Neons) | GPL-3.0 | https://github.com/ThirteenAG/ViceCityNeons |
| **Optional** | Classic Axis | - | https://github.com/gennariarmando/classic-axis |
| **Optional** | SACarCam | - | https://github.com/erorcun/SACarCam |
| **Optional** | Maxo's Vehicle Loader (MVL 0.99d) | - | https://www.moddb.com/mods/maxos-vehicle-loader/downloads/maxos-vehicle-loader-099d |
| **Optional** | CLEO for GTA VC | - | https://github.com/cleolibrary/III.VC.CLEO |

See [`CREDITS.md`](CREDITS.md), [`ThirdPartyLicenses.txt`](ThirdPartyLicenses.txt), [`bridge/ThirdPartyLicenses.txt`](bridge/ThirdPartyLicenses.txt), and [RemixCoreVC `THIRD_PARTY_NOTICES.md`](https://github.com/351papapa/RemixCoreVC/blob/main/THIRD_PARTY_NOTICES.md) for full license texts and attribution notices.

<div align="center" markdown="1">

And thank you to everyone who tested presets and shared feedback!

</div>
