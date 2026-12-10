cmake_minimum_required(VERSION 3.22)
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake/Modules")
project(liteviz)

set(CMAKE_SUPPRESS_DEVELOPER_WARNINGS 1 CACHE BOOL "No dev warnings" FORCE)

include(CMakeDependentOption)
include(SuperBuildDepends)
superbuild_option(cpp17)
superbuild_option(modern-cpp)

superbuild_depend(eigen)

superbuild_depend(tinyply)
superbuild_depend(imgui)
superbuild_depend(glfw)
superbuild_depend(glad)

# 为 imgui 关联 GLFW 头文件路径（避免硬编码本地路径）
if(TARGET depends_imgui)
    target_link_libraries(depends_imgui PRIVATE depends::glfw)
endif()

superbuild_extern(tbb)

# 直接创建可执行文件 viewer，不创建 liteviz-core 库
add_executable(viewer app/main.cpp)

# 添加所有必要的包含目录（包括 liteviz 头文件所在目录）
target_include_directories(viewer PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}          # 这样就能包含 liteviz/xxx.h
    ${depends-eigen-source-dir}          # Eigen 头文件路径
)

# 链接所有需要的库
if(WIN32)
    set(LITEVIZ_GLU_LIB glu32)
    target_link_libraries(viewer comdlg32)
else()
    set(LITEVIZ_GLU_LIB GLU)
endif()

target_link_libraries(viewer
    ${LITEVIZ_GLU_LIB}
    depends::glad
    depends::glfw
    depends::imgui
    depends::tinyply
    depends::tbb
    Eigen3::Eigen
)

# 添加编译定义，解决 Windows 兼容性问题
target_compile_definitions(viewer PRIVATE
    _USE_MATH_DEFINES
    RESOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
)

if(WIN32)
    target_compile_definitions(viewer PRIVATE
        WIN32_LEAN_AND_MEAN
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

if(MSVC)
    # 强制包含 windows.h，解决 glu.h 中的 CALLBACK 问题
    target_compile_options(viewer PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/FI"windows.h">)
endif()

option(LITEVIZ_ENABLE_CUDA "Enable official 3DGS CUDA Tile-based rasterizer backend" ON)
if(LITEVIZ_ENABLE_CUDA)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "CUDA GPU architectures")
    endif()
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        find_package(CUDAToolkit REQUIRED)
        if(CUDAToolkit_VERSION VERSION_LESS 11.8 OR NOT CUDAToolkit_VERSION VERSION_LESS 12)
            message(FATAL_ERROR "This viewer targets CUDA 11.8 / driver 522.06. Select CUDA 11.8 in CMakeUserPresets.json.")
        endif()
        message(STATUS "LiteViz CUDA ${CUDAToolkit_VERSION}, architectures=${CMAKE_CUDA_ARCHITECTURES}")
        find_package(glm CONFIG QUIET)
        if(NOT TARGET glm::glm)
            include(FetchContent)
            FetchContent_Declare(liteviz_glm
                URL https://codeload.github.com/g-truc/glm/tar.gz/refs/tags/0.9.9.8
                URL_HASH SHA256=7d508ab72cb5d43227a3711420f06ff99b0a0cb63ee2f93631b162bfe1fe9592)
            FetchContent_MakeAvailable(liteviz_glm)
        endif()
        set(RASTERIZER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/diff-gaussian-rasterization")
        add_library(liteviz_cuda STATIC
            ${RASTERIZER_DIR}/cuda_rasterizer/forward.cu
            ${RASTERIZER_DIR}/cuda_rasterizer/rasterizer_impl.cu
            liteviz/cuda_interop_kernels.cu
            liteviz/cuda_renderer.cpp)
        target_include_directories(liteviz_cuda PRIVATE ${RASTERIZER_DIR} ${CMAKE_CURRENT_SOURCE_DIR})
        target_link_libraries(liteviz_cuda PRIVATE glm::glm depends::glad depends::glfw Eigen3::Eigen depends::tinyply depends::tbb PUBLIC CUDA::cudart)
        target_compile_definitions(liteviz_cuda PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _USE_MATH_DEFINES)
        target_compile_options(liteviz_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
        set_target_properties(liteviz_cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
            CXX_STANDARD 17 CUDA_SEPARABLE_COMPILATION OFF CUDA_RUNTIME_LIBRARY Shared)
        target_link_libraries(viewer liteviz_cuda)
        target_compile_definitions(viewer PRIVATE LITEVIZ_HAS_CUDA=1)
        if(WIN32)
            find_file(LITEVIZ_CUDART_DLL cudart64_110.dll HINTS "${CUDAToolkit_BIN_DIR}" NO_DEFAULT_PATH)
            if(LITEVIZ_CUDART_DLL)
                add_custom_command(TARGET viewer POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${LITEVIZ_CUDART_DLL}" "$<TARGET_FILE_DIR:viewer>")
            endif()
        endif()
    else()
        message(WARNING "CUDA unavailable: building OpenGL fallback. Use LITEVIZ_ENABLE_CUDA=OFF to skip detection.")
    endif()
endif()

# Include runtime resources alongside the executable for portable deployment.
add_custom_command(TARGET viewer POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/liteviz/shaders" "$<TARGET_FILE_DIR:viewer>/liteviz/shaders"
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/liteviz/assets" "$<TARGET_FILE_DIR:viewer>/liteviz/assets")
