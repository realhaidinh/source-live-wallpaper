add_library(slw_audio STATIC
    src/miniaudio_impl.c
    src/audio_engine.cpp
    src/steam_audio_loader.cpp
    src/steam_audio_acoustics.cpp
)

set_source_files_properties(src/miniaudio_impl.c PROPERTIES
    COMPILE_OPTIONS "$<$<C_COMPILER_ID:MSVC>:/W0>$<$<NOT:$<C_COMPILER_ID:MSVC>>:-w>"
    SKIP_PRECOMPILE_HEADERS ON
)

target_include_directories(slw_audio PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(slw_audio
    PUBLIC
        slw_core
        slw_vfs
        slw_formats
        slw_sim
        slw_steamaudio_headers
    PRIVATE
        slw_compiler_options
        slw_no_exceptions
        slw_miniaudio_headers
        $<$<AND:$<NOT:$<BOOL:${WIN32}>>,$<NOT:$<BOOL:${APPLE}>>>:pthread>
        $<$<AND:$<NOT:$<BOOL:${WIN32}>>,$<NOT:$<BOOL:${APPLE}>>>:m>
        $<$<AND:$<NOT:$<BOOL:${WIN32}>>,$<NOT:$<BOOL:${APPLE}>>>:dl>
)
slw_reuse_pch(slw_audio slw_core)
