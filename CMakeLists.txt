cmake_minimum_required(VERSION 3.14)
set(CMAKE_BUILD_TYPE Release)
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake/Modules")
project(liteviz)

set(CMAKE_SUPPRESS_DEVELOPER_WARNINGS 1 CACHE BOOL "No dev warnings" FORCE)

include(CMakeDependentOption)
include(SuperBuildDepends)
superbuild_option(cpp17)
superbuild_option(modern-cpp)

superbuild_depend(eigen)
find_package(Eigen3 REQUIRED)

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
    target_compile_options(viewer PRIVATE /FI"windows.h")
endif()