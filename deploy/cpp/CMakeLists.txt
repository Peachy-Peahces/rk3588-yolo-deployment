cmake_minimum_required(VERSION 3.10)
project(yolov8_rknn_inference)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 查找依赖库
find_package(OpenCV REQUIRED)
find_library(RKNN rt PATHS /usr/lib /usr/local/lib)

# 包含目录
include_directories(
    ${OpenCV_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# 源文件
set(SOURCES
    src/main.cpp
    src/yolov8_infer.cpp
    src/utils.cpp
)

# 可执行文件
add_executable(yolov8_infer ${SOURCES})

# 链接库
target_link_libraries(yolov8_infer
    ${OpenCV_LIBS}
    ${RKNN rt}
    pthread
    dl
)

# 编译选项
target_compile_options(yolov8_infer PRIVATE
    -O3
    -Wall
    -Wextra
)

# 安装目标
install(TARGETS yolov8_infer DESTINATION bin)
