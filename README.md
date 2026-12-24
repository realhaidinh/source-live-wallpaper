# Source Live Wallpaper Engine — v0.1 M1 Scaffold (FetchContent)

C++23 / CMake 3.28+ project scaffold aligned with **Spec v3.1** and **Plan v3.1**, using **CMake `FetchContent`** for all third-party dependencies (no vcpkg required).

## Prerequisites

- **CMake 3.28+**, **Ninja**, **Git**
- **Windows:** MSVC 19.38+ (Visual Studio 2022 17.8+) or `clang-cl` 19+, Vulkan SDK (provides `dxc`)
- **Linux (core libs + tests):** GCC 13+ or Clang 19+

## Dependencies (`cmake/Dependencies.cmake`)

- Cross-platform: `glm` (1.0.3), `miniz` (3.0.2), `xz/liblzma` (v5.8.2), `tomlplusplus` (v3.4.0), `doctest` (v2.4.11)
- Windows runtime (`SLW_BUILD_RUNTIME=ON`): `Vulkan-Headers` (`vulkan-sdk-1.4.370.0`), `volk` (`vulkan-sdk-1.4.370.0`), `VulkanMemoryAllocator` (`v3.5.0`)

## Quick Start

### Windows (MSVC)
```powershell
cmake --preset win-msvc-debug
cmake --build --preset win-msvc-debug
ctest --preset win-msvc-debug
.\build\win-msvc-debug\apps\daemon\slw-daemon.exe
```

### Linux (GCC ASan / Clang 19+ TSan)
```bash
cmake --preset linux-gcc-debug
cmake --build --preset linux-gcc-debug
ctest --preset linux-gcc-debug

cmake --preset linux-clang-tsan
cmake --build --preset linux-clang-tsan
ctest --preset linux-clang-tsan
```
