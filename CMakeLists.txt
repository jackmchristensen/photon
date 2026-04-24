cmake_minimum_required(VERSION 3.24)
project(photon LANGUAGES CXX CUDA)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 17)

set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -G -lineinfo")
# set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --relocatable-device-code=true")

include(FetchContent)
FetchContent_Declare(
  imgui
  GIT_REPOSITORY https://github.com/ocornut/imgui.git
  GIT_TAG origin/docking
)
FetchContent_MakeAvailable(imgui)

if (CMAKE_BUILD_TYPE STREQUAL "Debug")
  message(STATUS "Debug build")
  set(OUT_DIR ${CMAKE_SOURCE_DIR}/bin/debug)
elseif (CMAKE_BUILD_TYPE STREQUAL "Release")
  message(STATUS "Release build")
  set(OUT_DIR ${CMAKE_SOURCE_DIR}/bin/release)
else ()
  message(STATUS "Default build")
  set(OUT_DIR ${CMAKE_SOURCE_DIR}/bin)
endif ()

set(SRC_DIR ${CMAKE_SOURCE_DIR}/src)
set(SHADER_DIR ${CMAKE_SOURCE_DIR}/shaders)

set(IMGUI_DIR ${imgui_SOURCE_DIR})
add_library(imgui STATIC
  ${IMGUI_DIR}/imgui.cpp
  ${IMGUI_DIR}/imgui_draw.cpp
  ${IMGUI_DIR}/imgui_tables.cpp
  ${IMGUI_DIR}/imgui_widgets.cpp
  ${IMGUI_DIR}/imgui_demo.cpp
  ${IMGUI_DIR}/backends/imgui_impl_sdl3.cpp
  ${IMGUI_DIR}/backends/imgui_impl_opengl3.cpp
)
target_include_directories(imgui PUBLIC
  ${IMGUI_DIR}
  ${IMGUI_DIR}/backends
)

add_executable(photon
  ${SRC_DIR}/main.cpp
  ${SRC_DIR}/graphics/gl_utils.cpp
  ${SRC_DIR}/graphics/update_graphics.cpp
  ${SRC_DIR}/graphics/init_optix.cu
  ${SRC_DIR}/app/app_context.cpp
  ${SRC_DIR}/app/frame_data.cpp
  ${SRC_DIR}/ui/imgui_utils.cpp
  ${SRC_DIR}/ui/windows.cpp
)

# Set to OptiX path on this machine
set(OptiX_INSTALL_DIR "~/NVIDIA-OptiX-SDK-9.1.0-linux64-x86_64" CACHE PATH "Path to OptiX")

add_library(ray_trace_ptx OBJECT ${SRC_DIR}/graphics/ray_trace.cu)
set_target_properties(ray_trace_ptx PROPERTIES
  CUDA_PTX_COMPILATION ON
)
target_include_directories(ray_trace_ptx PRIVATE
  ${SRC_DIR}
  ${OptiX_INSTALL_DIR}/include
)

add_dependencies(photon ray_trace_ptx)

add_custom_target(copy_ptx ALL
  COMMAND ${CMAKE_COMMAND} -E copy
    $<TARGET_OBJECTS:ray_trace_ptx>
    ${CMAKE_SOURCE_DIR}/shaders/ray_trace.ptx
  DEPENDS ray_trace_ptx
  COMMENT "Copying ray_trace PTX to shaders dir"
)

target_include_directories(photon PRIVATE ${OptiX_INSTALL_DIR}/include)

target_include_directories(photon PRIVATE 
  ${SRC_DIR}
  ${OptiX_INSTALL_DIR}/include
)

if(CMAKE_BUILD_TYPE STREQUAL "Release")
  add_custom_command(
    TARGET photon POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
            ${SHADER_DIR}
            $<TARGET_FILE_DIR:photon>/shaders
    COMMENT "Copying shaders to output directory..."
  )
endif()

find_package(OpenGL REQUIRED)
target_link_libraries(photon PRIVATE OpenGL::GL)

find_package(GLEW REQUIRED)
target_link_libraries(photon PRIVATE GLEW::GLEW)

find_package(SDL3 REQUIRED)
target_link_libraries(photon PRIVATE SDL3::SDL3)

find_package(CUDAToolkit REQUIRED)
target_link_libraries(photon PRIVATE CUDA::cudart)
target_link_libraries(photon PRIVATE CUDA::cuda_driver)

target_link_libraries(photon PRIVATE imgui)
target_link_libraries(imgui PUBLIC SDL3::SDL3 OpenGL::GL)

set_target_properties(photon PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${OUT_DIR}
  CUDA_SEPARABLE_COMPILATION OFF
)

if(CMAKE_BUILD_TYPE STREQUAL "Release")
  target_compile_definitions(photon PRIVATE SHADER_DIR="./shaders")
else()
  target_compile_definitions(photon PRIVATE SHADER_DIR="${CMAKE_SOURCE_DIR}/shaders")
endif()

set_source_files_properties(${SRC_DIR}/graphics/init_optix.cu PROPERTIES LANGUAGE CUDA)
