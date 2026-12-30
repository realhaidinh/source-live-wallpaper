# Assembles a self-contained portable Windows package directory + .zip archive.
# Invoked via the `slw-package` CMake target:
#   cmake -DDAEMON_EXE=... -DUI_EXE=... -DSHADER_DIR=... -DEXAMPLE_TOML=... -DREADME_FILE=... -DOUT_DIR=... -DZIP_FILE=... -P cmake/PackagePortable.cmake

if(NOT DEFINED DAEMON_EXE OR NOT DEFINED UI_EXE OR NOT DEFINED SHADER_DIR OR NOT DEFINED OUT_DIR OR NOT DEFINED ZIP_FILE)
    message(FATAL_ERROR "PackagePortable.cmake requires DAEMON_EXE, UI_EXE, SHADER_DIR, OUT_DIR, and ZIP_FILE")
endif()

file(REMOVE_RECURSE "${OUT_DIR}")
file(MAKE_DIRECTORY "${OUT_DIR}")
file(MAKE_DIRECTORY "${OUT_DIR}/shaders")

file(COPY "${DAEMON_EXE}" DESTINATION "${OUT_DIR}")
file(COPY "${UI_EXE}" DESTINATION "${OUT_DIR}")
file(COPY_FILE "${JOLT_LICENSE}" "${OUT_DIR}/Jolt-LICENSE.txt")

if(DEFINED STEAM_AUDIO_DLL AND EXISTS "${STEAM_AUDIO_DLL}")
    file(COPY "${STEAM_AUDIO_DLL}" DESTINATION "${OUT_DIR}")
endif()

file(GLOB _spv_files "${SHADER_DIR}/*.spv")
if(NOT _spv_files)
    message(FATAL_ERROR "No compiled .spv shaders found in ${SHADER_DIR}")
endif()
file(COPY ${_spv_files} DESTINATION "${OUT_DIR}/shaders")
file(GLOB _dxil_files "${SHADER_DIR}/*.dxil")
if(_dxil_files)
    file(COPY ${_dxil_files} DESTINATION "${OUT_DIR}/shaders")
endif()

if(DEFINED EXAMPLE_TOML AND EXISTS "${EXAMPLE_TOML}")
    file(COPY "${EXAMPLE_TOML}" DESTINATION "${OUT_DIR}")
endif()

if(DEFINED README_FILE AND EXISTS "${README_FILE}")
    file(COPY "${README_FILE}" DESTINATION "${OUT_DIR}")
endif()

get_filename_component(_zip_parent "${ZIP_FILE}" DIRECTORY)
get_filename_component(_out_name "${OUT_DIR}" NAME)
file(MAKE_DIRECTORY "${_zip_parent}")
file(REMOVE "${ZIP_FILE}")

execute_process(
    COMMAND "${CMAKE_COMMAND}" -E tar cf "${ZIP_FILE}" --format=zip -- "${_out_name}"
    WORKING_DIRECTORY "${_zip_parent}"
    RESULT_VARIABLE _tar_rc
)
if(NOT _tar_rc EQUAL 0)
    message(FATAL_ERROR "Failed to create portable zip archive '${ZIP_FILE}' (rc=${_tar_rc})")
endif()

message(STATUS "Portable package created: ${OUT_DIR}")
message(STATUS "Portable archive created: ${ZIP_FILE}")
