set(SLW_IPC_SOURCES
    src/protocol.cpp
)

if(WIN32)
    list(APPEND SLW_IPC_SOURCES src/pipe_win32.cpp)
endif()

add_library(slw_ipc STATIC ${SLW_IPC_SOURCES})

target_include_directories(slw_ipc PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(slw_ipc
    PUBLIC
        slw_core
    PRIVATE
        slw_no_exceptions
)

if(WIN32)
    target_link_libraries(slw_ipc PRIVATE advapi32)
endif()
slw_reuse_pch(slw_ipc slw_core)
