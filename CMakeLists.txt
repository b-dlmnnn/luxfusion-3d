cmake_minimum_required(VERSION 3.16)
project(SpatioFuse3D VERSION 1.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O3 -Wall -Wextra -Wpedantic")

include_directories(${CMAKE_SOURCE_DIR}/include)

include(CheckLanguage)
check_language(CUDA)

if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    add_definitions(-DSPATIOFUSE_ENABLE_CUDA)
    set(BACKEND_SOURCES src/gpu/fusion_kernel.cu)
    message(STATUS "SpatioFuse-3D: NVIDIA CUDA GPU Acceleration ENABLED")
else()
    set(BACKEND_SOURCES src/gpu/cpu_fallback.cpp)
    message(STATUS "SpatioFuse-3D: Pure C++17 CPU Backend ENABLED (No CUDA detected)")
endif()

add_executable(spatiofuse_demo apps/main.cpp ${BACKEND_SOURCES})
add_executable(spatiofuse_night_vision apps/night_vision_demo.cpp)

enable_testing()
add_executable(spatiofuse_tests tests/test_engine.cpp ${BACKEND_SOURCES})
add_test(NAME PhysicsAndMathTests COMMAND spatiofuse_tests)

find_package(GTest QUIET)
if(GTest_FOUND)
    add_executable(spatiofuse_gtest tests/test_gtest_safety.cpp ${BACKEND_SOURCES})
    target_link_libraries(spatiofuse_gtest PRIVATE GTest::gtest_main)
    add_test(NAME GoogleTestSafetySuite COMMAND spatiofuse_gtest)
endif()

# Optional ONNX Runtime integration for SafetyCriticalEngine (v2.0)
find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h HINTS /opt/homebrew/include/onnxruntime /usr/local/include/onnxruntime)
find_library(ONNXRUNTIME_LIB onnxruntime HINTS /opt/homebrew/lib /usr/local/lib)

if(ONNXRUNTIME_INCLUDE_DIR AND ONNXRUNTIME_LIB)
    message(STATUS "ONNX Runtime found: ${ONNXRUNTIME_LIB} (Enabling Neural ODE & Evidential Core)")
    add_compile_definitions(SPATIOFUSE_HAS_ONNXRUNTIME)
    include_directories(${ONNXRUNTIME_INCLUDE_DIR})
    link_libraries(${ONNXRUNTIME_LIB})
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/apps/luxfusion_nextgen_safety.cpp")
        add_executable(luxfusion_nextgen_safety apps/luxfusion_nextgen_safety.cpp ${BACKEND_SOURCES})
    endif()
endif()
