cmake_minimum_required(VERSION 3.18)
project(civrl_gpu LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(CIVRL_BUILD_PYTHON_EXT "Build PyTorch/pybind11 extension module civrl_gpu_ext" OFF)
option(CIVRL_ENABLE_CUDA "Enable native A100 CUDA kernel compilation if nvcc is present" ON)

# ============================================================================
# Target 1: Standalone CPU Verification & SoA Throughput Benchmark
# (Zero PyTorch/CUDA dependencies — runs identically on macOS/Linux)
# ============================================================================
add_executable(test_civrl_gpu_cpu
    civrl_gpu_binding.cpp
)
target_compile_definitions(test_civrl_gpu_cpu PRIVATE CIVRL_GPU_STANDALONE_TEST)
target_include_directories(test_civrl_gpu_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
if(MSVC)
    target_compile_options(test_civrl_gpu_cpu PRIVATE /O2 /W4)
else()
    target_compile_options(test_civrl_gpu_cpu PRIVATE -O3 -Wall -Wextra -Wpedantic)
endif()

# ============================================================================
# Target 2: Zero-Copy PyTorch / pybind11 Extension (`civrl_gpu_ext`)
# ============================================================================
if(CIVRL_BUILD_PYTHON_EXT)
    find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
    find_package(Torch REQUIRED)
    find_package(pybind11 CONFIG QUIET)

    set(CIVRL_EXT_SOURCES civrl_gpu_binding.cpp)
    set(CIVRL_USE_CUDA OFF)

    if(CIVRL_ENABLE_CUDA)
        include(CheckLanguage)
        check_language(CUDA)
        if(CMAKE_CUDA_COMPILER)
            enable_language(CUDA)
            set(CMAKE_CUDA_STANDARD 17)
            set(CMAKE_CUDA_STANDARD_REQUIRED ON)
            if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
                # A100 (SM80), RTX 30/40 (SM86/89), H100 (SM90)
                set(CMAKE_CUDA_ARCHITECTURES "80;86;89;90")
            endif()
            list(APPEND CIVRL_EXT_SOURCES civrl_gpu_kernels.cu)
            set(CIVRL_USE_CUDA ON)
            message(STATUS "CivRL GPU: Native CUDA enabled (archs=${CMAKE_CUDA_ARCHITECTURES})")
        else()
            message(STATUS "CivRL GPU: nvcc not found; building CPU-only civrl_gpu_ext")
        endif()
    endif()

    Python3_add_library(civrl_gpu_ext MODULE ${CIVRL_EXT_SOURCES})
    target_include_directories(civrl_gpu_ext PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_definitions(civrl_gpu_ext PRIVATE
        TORCH_EXTENSION_NAME=civrl_gpu_ext
        $<$<BOOL:${CIVRL_USE_CUDA}>:CIVRL_HAS_CUDA>
    )
    target_link_libraries(civrl_gpu_ext PRIVATE "${TORCH_LIBRARIES}")
    if(pybind11_FOUND)
        target_link_libraries(civrl_gpu_ext PRIVATE pybind11::headers)
    endif()
    if(NOT MSVC)
        target_compile_options(civrl_gpu_ext PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
            # Strict IEEE-754 precision on CUDA (NO --use_fast_math!) to guarantee
            # 0.0% combat/math drift vs CPU reference & frozen BNW C++ DLL.
            $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr -Xcompiler=-Wall>
        )
    endif()
endif()
