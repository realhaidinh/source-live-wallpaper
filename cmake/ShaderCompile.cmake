find_program(SLW_DXC_EXECUTABLE
    NAMES dxc dxc.exe
    HINTS
        "$ENV{VULKAN_SDK}/Bin"
        "$ENV{VULKAN_SDK}/bin"
)

if(NOT SLW_DXC_EXECUTABLE)
    message(FATAL_ERROR "DXC not found. Install the Vulkan SDK or Windows SDK and ensure dxc is in PATH or VULKAN_SDK.")
endif()

message(STATUS "Found DXC (SPIR-V): ${SLW_DXC_EXECUTABLE}")

# Prefer a dxc.exe that sits next to dxil.dll (Windows SDK) so DXIL outputs are signed.
set(SLW_DXC_DXIL_EXECUTABLE "")
file(GLOB _slw_winsdk_dxc_candidates "C:/Program Files (x86)/Windows Kits/10/bin/*/x64/dxc.exe")
if(_slw_winsdk_dxc_candidates)
    list(SORT _slw_winsdk_dxc_candidates ORDER DESCENDING)
    foreach(_cand ${_slw_winsdk_dxc_candidates})
        get_filename_component(_cand_dir "${_cand}" DIRECTORY)
        if(EXISTS "${_cand_dir}/dxil.dll")
            set(SLW_DXC_DXIL_EXECUTABLE "${_cand}")
            break()
        endif()
    endforeach()
endif()
if(NOT SLW_DXC_DXIL_EXECUTABLE)
    set(SLW_DXC_DXIL_EXECUTABLE "${SLW_DXC_EXECUTABLE}")
endif()
message(STATUS "Found DXC (DXIL):   ${SLW_DXC_DXIL_EXECUTABLE}")

set(SLW_SHADER_OUTPUT_DIR "${CMAKE_BINARY_DIR}/shaders")
file(MAKE_DIRECTORY "${SLW_SHADER_OUTPUT_DIR}")

file(GENERATE
    OUTPUT "${SLW_SHADER_OUTPUT_DIR}/slw_shader_dir.hpp"
    CONTENT "#pragma once\ninline constexpr const char* k_slw_shader_dir = \"${SLW_SHADER_OUTPUT_DIR}\";\n"
)

function(slw_add_hlsl_shader)
    cmake_parse_arguments(ARG "" "TARGET;SOURCE;STAGE;ENTRY;OUT_NAME" "DEFINES" ${ARGN})
    if(NOT ARG_TARGET OR NOT ARG_SOURCE OR NOT ARG_STAGE OR NOT ARG_ENTRY OR NOT ARG_OUT_NAME)
        message(FATAL_ERROR "slw_add_hlsl_shader requires TARGET, SOURCE, STAGE, ENTRY, and OUT_NAME.")
    endif()

    set(OUT_SPV "${SLW_SHADER_OUTPUT_DIR}/${ARG_OUT_NAME}.spv")
    set(OUT_DXIL "${SLW_SHADER_OUTPUT_DIR}/${ARG_OUT_NAME}.dxil")
    set(PROFILE "${ARG_STAGE}_6_6")
    set(DXIL_PROFILE "${ARG_STAGE}_6_5")

    set(DEF_FLAGS "")
    foreach(DEF ${ARG_DEFINES})
        list(APPEND DEF_FLAGS "-D${DEF}")
    endforeach()

    file(GLOB SLW_COMMON_SHADER_HEADERS CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/shaders/common/*.hlsli")

    add_custom_command(
        OUTPUT "${OUT_SPV}"
        COMMAND "${SLW_DXC_EXECUTABLE}"
            -T "${PROFILE}"
            -E "${ARG_ENTRY}"
            -spirv
            -fspv-target-env=vulkan1.3
            -fvk-use-dx-layout
            -I "${CMAKE_SOURCE_DIR}/shaders"
            ${DEF_FLAGS}
            $<$<CONFIG:Debug>:-Zi>
            $<$<CONFIG:Debug>:-Od>
            $<$<NOT:$<CONFIG:Debug>>:-O3>
            -Fo "${OUT_SPV}"
            "${ARG_SOURCE}"
        DEPENDS "${ARG_SOURCE}" ${SLW_COMMON_SHADER_HEADERS}
        COMMENT "Compiling HLSL (${PROFILE} ${ARG_ENTRY}) -> ${ARG_OUT_NAME}.spv"
        VERBATIM
    )

    add_custom_command(
        OUTPUT "${OUT_DXIL}"
        COMMAND "${SLW_DXC_DXIL_EXECUTABLE}"
            -T "${DXIL_PROFILE}"
            -E "${ARG_ENTRY}"
            -DSLW_DX12=1
            -I "${CMAKE_SOURCE_DIR}/shaders"
            ${DEF_FLAGS}
            $<$<CONFIG:Debug>:-Zi>
            $<$<CONFIG:Debug>:-Qembed_debug>
            $<$<CONFIG:Debug>:-Od>
            $<$<NOT:$<CONFIG:Debug>>:-O3>
            -Fo "${OUT_DXIL}"
            "${ARG_SOURCE}"
        DEPENDS "${ARG_SOURCE}" ${SLW_COMMON_SHADER_HEADERS}
        COMMENT "Compiling HLSL (${DXIL_PROFILE} ${ARG_ENTRY}) -> ${ARG_OUT_NAME}.dxil"
        VERBATIM
    )

    set_property(TARGET "${ARG_TARGET}" APPEND PROPERTY SLW_COMPILED_SHADERS "${OUT_SPV}" "${OUT_DXIL}")
endfunction()

function(slw_add_hlsl_rt_library)
    cmake_parse_arguments(ARG "" "TARGET;SOURCE;OUT_NAME" "DEFINES" ${ARGN})
    if(NOT ARG_TARGET OR NOT ARG_SOURCE OR NOT ARG_OUT_NAME)
        message(FATAL_ERROR "slw_add_hlsl_rt_library requires TARGET, SOURCE, and OUT_NAME.")
    endif()

    set(OUT_SPV "${SLW_SHADER_OUTPUT_DIR}/${ARG_OUT_NAME}.spv")
    set(OUT_DXIL "${SLW_SHADER_OUTPUT_DIR}/${ARG_OUT_NAME}.dxil")
    set(DEF_FLAGS "")
    foreach(DEF ${ARG_DEFINES})
        list(APPEND DEF_FLAGS "-D${DEF}")
    endforeach()

    file(GLOB SLW_COMMON_SHADER_HEADERS CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/shaders/common/*.hlsli")

    add_custom_command(
        OUTPUT "${OUT_SPV}"
        COMMAND "${SLW_DXC_EXECUTABLE}"
            -T lib_6_6
            -spirv
            -fspv-target-env=vulkan1.3
            -fvk-use-dx-layout
            -I "${CMAKE_SOURCE_DIR}/shaders"
            ${DEF_FLAGS}
            $<$<CONFIG:Debug>:-Zi>
            $<$<CONFIG:Debug>:-Od>
            $<$<NOT:$<CONFIG:Debug>>:-O3>
            -Fo "${OUT_SPV}"
            "${ARG_SOURCE}"
        DEPENDS "${ARG_SOURCE}" ${SLW_COMMON_SHADER_HEADERS}
        COMMENT "Compiling HLSL RT library (lib_6_6) -> ${ARG_OUT_NAME}.spv"
        VERBATIM
    )

    add_custom_command(
        OUTPUT "${OUT_DXIL}"
        COMMAND "${SLW_DXC_DXIL_EXECUTABLE}"
            -T lib_6_5
            -DSLW_DX12=1
            -I "${CMAKE_SOURCE_DIR}/shaders"
            ${DEF_FLAGS}
            $<$<CONFIG:Debug>:-Zi>
            $<$<CONFIG:Debug>:-Qembed_debug>
            $<$<CONFIG:Debug>:-Od>
            $<$<NOT:$<CONFIG:Debug>>:-O3>
            -Fo "${OUT_DXIL}"
            "${ARG_SOURCE}"
        DEPENDS "${ARG_SOURCE}" ${SLW_COMMON_SHADER_HEADERS}
        COMMENT "Compiling HLSL RT library (lib_6_5) -> ${ARG_OUT_NAME}.dxil"
        VERBATIM
    )

    set_property(TARGET "${ARG_TARGET}" APPEND PROPERTY SLW_COMPILED_SHADERS "${OUT_SPV}" "${OUT_DXIL}")
endfunction()
