add_custom_target(slw_shaders ALL)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/tonemap.hlsl"
    STAGE vs
    ENTRY VSMain
    OUT_NAME tonemap_vs
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/tonemap.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME tonemap_ps
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/tonemap.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME tonemap_1x_ps
    DEFINES SLW_WATER_DEPTH_1X=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/bloom.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME bloom_prefilter_ps
    DEFINES SLW_BLOOM_PREFILTER=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/bloom.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME bloom_downsample_ps
    DEFINES SLW_BLOOM_DOWNSAMPLE=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/bloom.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME bloom_upsample_ps
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/bloom.hlsl"
    STAGE cs
    ENTRY CSMain
    OUT_NAME bloom_spd_cs
    DEFINES SLW_BLOOM_SPD=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/bloom.hlsl"
    STAGE cs
    ENTRY CSMain
    OUT_NAME bloom_prefilter_cs
    DEFINES SLW_BLOOM_PREFILTER=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/bloom.hlsl"
    STAGE cs
    ENTRY CSMain
    OUT_NAME bloom_downsample_cs
    DEFINES SLW_BLOOM_DOWNSAMPLE=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/bloom.hlsl"
    STAGE cs
    ENTRY CSMain
    OUT_NAME bloom_upsample_cs
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/post_aa.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME post_aa_ps
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/world.hlsl"
    STAGE vs
    ENTRY VSMain
    OUT_NAME world_vs
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/world.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME world_ps
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/world.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME world_monitor_ps
    DEFINES SLW_MONITOR_CAMERA=1 SLW_ALPHA_TEST_DISCARD=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/prop.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME prop_monitor_ps
    DEFINES SLW_MONITOR_CAMERA=1 SLW_ALPHA_TEST_DISCARD=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/teeth.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME teeth_monitor_ps
    DEFINES SLW_MONITOR_CAMERA=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/eyes.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME eyes_monitor_ps
    DEFINES SLW_MONITOR_CAMERA=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/eyes.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME eyerefract_monitor_ps
    DEFINES SLW_MONITOR_CAMERA=1 SLW_EYEREFRACT=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/world.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME world_baked_ps
    DEFINES SLW_WORLD_BAKED=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/world.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME world_local_ps
    DEFINES SLW_WORLD_LOCAL=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/world.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME world_terrain_ps
    DEFINES SLW_WORLD_BAKED=1 SLW_WORLD_TERRAIN=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/world.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME world_local_terrain_ps
    DEFINES SLW_WORLD_LOCAL=1 SLW_WORLD_TERRAIN=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/world.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME world_simple_ps
    DEFINES SLW_WORLD_SIMPLE=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/world.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME world_simple_baked_ps
    DEFINES SLW_WORLD_SIMPLE=1 SLW_WORLD_BAKED=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/world.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME world_simple_local_ps
    DEFINES SLW_WORLD_SIMPLE=1 SLW_WORLD_LOCAL=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/world.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME world_alphatest_ps
    DEFINES SLW_ALPHA_TEST_DISCARD=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/world.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME world_refl_ps
    DEFINES SLW_PLANAR_CLIP=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/prop.hlsl"
    STAGE vs
    ENTRY VSMain
    OUT_NAME prop_vs
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/prop.hlsl"
    STAGE vs
    ENTRY VSMain
    OUT_NAME prop_skinned_vs
    DEFINES SLW_SKINNED=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/prop.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME prop_ps
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/prop.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME prop_simple_ps
    DEFINES SLW_PROP_SIMPLE=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/prop.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME prop_simple_alphatest_ps
    DEFINES SLW_PROP_SIMPLE=1 SLW_ALPHA_TEST_DISCARD=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/prop.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME prop_coverage_ps
    DEFINES SLW_PROP_ZERO_COVERAGE=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/prop.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME prop_simple_coverage_ps
    DEFINES SLW_PROP_SIMPLE=1 SLW_PROP_ZERO_COVERAGE=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/prop.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME prop_baked_coverage_ps
    DEFINES SLW_PROP_BAKED_COVERAGE=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/prop.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME prop_alphatest_ps
    DEFINES SLW_ALPHA_TEST_DISCARD=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/prop.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME prop_refl_ps
    DEFINES SLW_PLANAR_CLIP=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/teeth.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME teeth_ps
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/teeth.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME teeth_refl_ps
    DEFINES SLW_PLANAR_CLIP=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/eyes.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME eyes_ps
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/eyes.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME eyes_refl_ps
    DEFINES SLW_PLANAR_CLIP=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/eyes.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME eyerefract_ps
    DEFINES SLW_EYEREFRACT=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/eyes.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME eyerefract_refl_ps
    DEFINES SLW_EYEREFRACT=1 SLW_PLANAR_CLIP=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/skybox.hlsl"
    STAGE vs
    ENTRY VSMain
    OUT_NAME skybox_vs
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/skybox.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME skybox_ps
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/water.hlsl"
    STAGE vs
    ENTRY VSMain
    OUT_NAME water_vs
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/water.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME water_ps
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/water.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME water_1x_ps
    DEFINES SLW_WATER_DEPTH_1X=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/sprite.hlsl"
    STAGE vs
    ENTRY VSMain
    OUT_NAME sprite_vs
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/sprite.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME sprite_ps
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/exposure.hlsl"
    STAGE cs
    ENTRY CSMain
    OUT_NAME exposure_cs
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/cluster_build.hlsl"
    STAGE cs
    ENTRY CSMain
    OUT_NAME cluster_build_cs
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/cluster_cull.hlsl"
    STAGE cs
    ENTRY CSMain
    OUT_NAME cluster_cull_cs
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shadow.hlsl"
    STAGE vs
    ENTRY VSMain
    OUT_NAME shadow_world_vs
    DEFINES SLW_SHADOW_WORLD=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shadow.hlsl"
    STAGE vs
    ENTRY VSMain
    OUT_NAME shadow_prop_vs
    DEFINES SLW_SHADOW_PROP=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shadow.hlsl"
    STAGE vs
    ENTRY VSMain
    OUT_NAME shadow_prop_skinned_vs
    DEFINES SLW_SHADOW_PROP=1 SLW_SKINNED=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shadow.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME shadow_alphatest_world_ps
    DEFINES SLW_SHADOW_ALPHATEST_WORLD=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shadow.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME shadow_alphatest_prop_ps
    DEFINES SLW_SHADOW_ALPHATEST_PROP=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/froxel_inject.hlsl"
    STAGE cs
    ENTRY CSMain
    OUT_NAME froxel_inject_cs
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/froxel_integrate.hlsl"
    STAGE cs
    ENTRY CSMain
    OUT_NAME froxel_integrate_cs
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/godray_screen.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME godray_screen_ps
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/godray_screen.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME godray_screen_1x_ps
    DEFINES SLW_WATER_DEPTH_1X=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/volumetric_composite.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME volumetric_composite_ps
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/volumetric_composite.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME volumetric_composite_1x_ps
    DEFINES SLW_WATER_DEPTH_1X=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/depth_pyramid.hlsl"
    STAGE cs
    ENTRY CSMain
    OUT_NAME depth_froxel_max_cs
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/depth_pyramid.hlsl"
    STAGE cs
    ENTRY CSMain
    OUT_NAME depth_froxel_max_1x_cs
    DEFINES SLW_DEPTH_1X=1
)

# Inline ray-query RT contact shadow shaders (loaded only when VkDeviceContext::supports_ray_query())
slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/rt_skin.hlsl"
    STAGE cs
    ENTRY CSMain
    OUT_NAME rt_skin_cs
    DEFINES SLW_RT_SKIN=1
)

slw_add_hlsl_rt_library(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/rt_pipeline.hlsl"
    OUT_NAME rt_pipeline_lib
    DEFINES SLW_RT_PIPELINE=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/world.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME world_rt_ps
    DEFINES SLW_RT_CONTACT=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/world.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME world_baked_rt_ps
    DEFINES SLW_WORLD_BAKED=1 SLW_RT_CONTACT=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/world.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME world_local_rt_ps
    DEFINES SLW_WORLD_LOCAL=1 SLW_RT_CONTACT=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/world.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME world_terrain_rt_ps
    DEFINES SLW_WORLD_BAKED=1 SLW_WORLD_TERRAIN=1 SLW_RT_CONTACT=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/world.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME world_local_terrain_rt_ps
    DEFINES SLW_WORLD_LOCAL=1 SLW_WORLD_TERRAIN=1 SLW_RT_CONTACT=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/world.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME world_simple_rt_ps
    DEFINES SLW_WORLD_SIMPLE=1 SLW_RT_CONTACT=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/world.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME world_simple_baked_rt_ps
    DEFINES SLW_WORLD_SIMPLE=1 SLW_WORLD_BAKED=1 SLW_RT_CONTACT=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/world.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME world_simple_local_rt_ps
    DEFINES SLW_WORLD_SIMPLE=1 SLW_WORLD_LOCAL=1 SLW_RT_CONTACT=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/world.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME world_alphatest_rt_ps
    DEFINES SLW_ALPHA_TEST_DISCARD=1 SLW_RT_CONTACT=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/prop.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME prop_rt_ps
    DEFINES SLW_RT_CONTACT=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/prop.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME prop_simple_rt_ps
    DEFINES SLW_PROP_SIMPLE=1 SLW_RT_CONTACT=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/prop.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME prop_alphatest_rt_ps
    DEFINES SLW_ALPHA_TEST_DISCARD=1 SLW_RT_CONTACT=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/prop.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME prop_simple_alphatest_rt_ps
    DEFINES SLW_PROP_SIMPLE=1 SLW_ALPHA_TEST_DISCARD=1 SLW_RT_CONTACT=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/prop.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME prop_coverage_rt_ps
    DEFINES SLW_PROP_ZERO_COVERAGE=1 SLW_RT_CONTACT=1
)

slw_add_hlsl_shader(
    TARGET slw_shaders
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/prop.hlsl"
    STAGE ps
    ENTRY PSMain
    OUT_NAME prop_simple_coverage_rt_ps
    DEFINES SLW_PROP_SIMPLE=1 SLW_PROP_ZERO_COVERAGE=1 SLW_RT_CONTACT=1
)

get_target_property(ALL_SPV slw_shaders SLW_COMPILED_SHADERS)
add_custom_target(slw_shaders_build DEPENDS ${ALL_SPV})
add_dependencies(slw_shaders slw_shaders_build)
