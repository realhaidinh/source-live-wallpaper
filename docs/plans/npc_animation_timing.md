# NPC animation timing

Continuous walking and idle playback could change apparent speed because the daemon restarted its interpolation interval at each snapshot's actual publication time. A regression against the original implementation measured approximately 4–16 ms of timestamp displacement over six ticks of an empty simulation. Simulation work was also added to the next relative wait, delaying wakeups unnecessarily.

The simulation now publishes the scheduled tick boundary as `SimSnapshot::tick_time`. Startup, pause/resume, and dropped catch-up time explicitly establish or rebase that timeline. The wait uses an absolute deadline, accounting for work already performed.

The daemon retains two snapshot pairs and samples 75 ms behind wall time: the existing one-tick interpolation delay plus a 25 ms cushion for ordinary scheduler and delivery jitter. Without this cushion, even correct timestamps can reach the end of the available pair before a late snapshot arrives. Transforms, bone animation inputs, lights, sprites, and cameras share the same sampled snapshot and interpolation fraction. History resets when the simulation timeline changes or a map starts.

The cushion adds 25 ms of visual response delay. It does not hide long stalls, missed simulation pairs, or low rendering FPS. Animation clip sampling and bone evaluation are unchanged.

Verification:

- The original timing regression failed before the fix and passed afterward. A separate deterministic delivery test reproduced a freeze followed by a jump with a tick arriving 20 ms late; the buffered sampler advances uniformly through that case. Additional tests cover empty history, clamping during stalls, catch-up publications, resume, and clearing history between maps.
- Both `win-clang-debug` and `win-clang-release` build cleanly and pass all CTest entries. After the Vulkan follow-up fixes, final test durations were 35.91 s and 10.60 s respectively.
- With `VK_LAYER_VALIDATE_SYNC=1`, offscreen Debug screenshots of `background01` and `background02` after two seconds of simulation and the G-Man `walk_all_Moderate` preview at 0.4 s produced zero `[ERR]` messages. Screenshots were inspected for geometry and pose corruption. These still images do not prove subjective live animation smoothness.
- The live Debug daemon exercised the new interpolation path on `background01` at 1920×1080 with a 60 FPS cap. A 20-second smoke run rendered 991 frames, reported 58.7 FPS in its final window, had zero recoveries, and exited cleanly with the original wallpaper restored.
- The Vulkan follow-up below resolved the live engine validation errors. Final live tests used normal layer loading with RTSS exited: `background01` rendered 523 frames and `background02` rendered 561 frames, each with zero errors. The final 1280×720 offscreen screenshots after two seconds of simulation match their original BMPs byte-for-byte and were visually inspected.

Local verification artifacts are under `build/npc-smooth/`, including `background01.log`, `background02.log`, `gman.log`, their BMP screenshots, and `daemon-debug-no-overlays.log`.

## Live Vulkan validation follow-up

There were both injected-overlay errors and engine synchronization errors. Temporary validation callback stack traces identified `RTSSHooks64.dll` modifying swapchain creation and injecting legacy render passes. Disabling implicit Vulkan layers did not disable this directly injected DLL. The user exited RTSS; the unsupported sRGB storage-image errors and injected render-pass calls then disappeared. No persistent RTSS profile or global overlay settings were changed. The diagnostic stack-tracing code was removed.

Two engine issues remained with RTSS exited:

- The presentation semaphore signaled at graphics/compute stages without covering the final image layout transition. Its signal scope now uses `VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT`. The isolated live regression then stopped reporting `PRESENT_AFTER_WRITE` while still reporting buffer hazards. See the [Khronos synchronization2 guide](https://vulkan.lunarg.com/doc/view/latest/windows/antora/guide/latest/extensions/VK_KHR_synchronization2.html) for submission signal scopes.
- Light, water-material, and shadow-slot uploads used `COPY` scopes for `vkCmdUpdateBuffer`, which executes in the `CLEAR` stage. Their pre/post barriers now use `CLEAR` and explicitly include the previous transfer write in the source scope, covering frames where no shader reads the uploaded data. Shader reader stages, including applicable ray-tracing stages, remain covered. With both fixes, the isolated live tests passed on `background01` (290 frames) and `background02` (335 frames), each with zero errors.

The reusable integration check is `tests/validate_live_vulkan.ps1`. It launches the actual Debug desktop daemon, enables synchronization validation, checks its exit code and validation log, and requires at least 60 rendered frames. It uses a separate generated config and saves logs under `build/live-validation/<preset>` by default. It does not modify the user's config. Run with the regular daemon stopped:

```powershell
.\tests\validate_live_vulkan.ps1
# Optional process-local isolation of implicit Vulkan layers:
.\tests\validate_live_vulkan.ps1 -IsolateLayers
```

The regression was observed failing before the engine fixes and passing afterward. Final normal-layer logs, screenshots, and the earlier diagnostic evidence are under `build/vulkan-validation/`; final live logs are in its `final-live/` directory. Re-enabling RTSS may reintroduce its own invalid swapchain changes independently of these engine fixes.
