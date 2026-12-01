cmake_minimum_required(VERSION 3.23.1)
project(HullScout LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(HULLSCOUT_K 10 CACHE STRING "Number of returned neighbors")
set(RABITQ_SOURCE "" CACHE PATH "Unmodified RaBitQ-Library source")
set(FAISS_SOURCE "" CACHE PATH "Faiss source (for FastScan headers)")
set(FAISS_AVX512_LIBRARY "" CACHE FILEPATH "Optional already built Faiss AVX-512 library")
if(NOT HULLSCOUT_K MATCHES "^(1|10|50|100)$")
    message(FATAL_ERROR "HULLSCOUT_K must be 1, 10, 50, or 100")
endif()
find_package(OpenMP REQUIRED)
find_package(BLAS REQUIRED)
find_package(LAPACK REQUIRED)
find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter)

# Each build directory owns a private source copy for the warm-start extension.
set(patched "${CMAKE_CURRENT_BINARY_DIR}/rabitq-warm")
execute_process(
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/patch_dependency.py"
        "${RABITQ_SOURCE}" "${patched}" "${CMAKE_CURRENT_SOURCE_DIR}/patches/rabitq-warm.patch"
    COMMAND_ERROR_IS_FATAL ANY
)
set(RABITQ_BUILD_PYTHON_BINDINGS OFF CACHE BOOL "" FORCE)
set(RABITQ_BUILD_SAMPLES OFF CACHE BOOL "" FORCE)
set(RABITQ_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(RABITQ_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
add_subdirectory("${patched}" rabitq-build EXCLUDE_FROM_ALL)
target_include_directories(rabitq_index PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_definitions(rabitq_index PRIVATE HULLSCOUT_K=${HULLSCOUT_K})
set_source_files_properties("${patched}/src/index/ivf.cpp" DIRECTORY "${patched}"
    PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")

if(FAISS_AVX512_LIBRARY)
    add_library(hullscout_faiss STATIC IMPORTED)
    set_target_properties(hullscout_faiss PROPERTIES
        IMPORTED_LOCATION "${FAISS_AVX512_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${FAISS_SOURCE}")
    target_link_libraries(hullscout_faiss INTERFACE OpenMP::OpenMP_CXX BLAS::BLAS LAPACK::LAPACK)
    set(faiss_target hullscout_faiss)
else()
    set(FAISS_OPT_LEVEL avx512 CACHE STRING "" FORCE)
    set(FAISS_ENABLE_GPU OFF CACHE BOOL "" FORCE)
    set(FAISS_ENABLE_PYTHON OFF CACHE BOOL "" FORCE)
    set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
    add_subdirectory("${FAISS_SOURCE}" faiss-build EXCLUDE_FROM_ALL)
    set(faiss_target faiss_avx512)
endif()

function(hullscout_program target source)
    add_executable(${target} "${source}")
    target_compile_options(${target} PRIVATE -march=native -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx2 -ffp-contract=off)
    target_link_libraries(${target} PRIVATE OpenMP::OpenMP_CXX)
endfunction()

hullscout_program("hullscout-k${HULLSCOUT_K}" src/search.cpp)
target_compile_definitions("hullscout-k${HULLSCOUT_K}" PRIVATE HULLSCOUT_K=${HULLSCOUT_K})
target_link_libraries("hullscout-k${HULLSCOUT_K}" PRIVATE rabitq_index ${faiss_target})
hullscout_program(hullscout-assign src/assign.cpp)
target_link_libraries(hullscout-assign PRIVATE ${faiss_target})
hullscout_program(hullscout-index src/index.cpp)
target_link_libraries(hullscout-index PRIVATE rabitq_index ${faiss_target})
