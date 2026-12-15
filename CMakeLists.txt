cmake_minimum_required(VERSION 3.21)
project(keel_vmath VERSION 1.0.0 LANGUAGES CXX)

option(KEEL_VMATH_WITH_HIGHWAY "Enable Google Highway SIMD acceleration in keel_vmath" ON)
option(KEEL_VMATH_WITH_THREADS "Enable multi-threaded parallel execution via keel::parallel_for" ON)
option(KEEL_VMATH_NO_EXCEPTIONS_RTTI "Compile keel_vmath without C++ exceptions and RTTI" OFF)
option(KEEL_VMATH_WARNINGS_AS_ERRORS "Treat compiler warnings as errors in keel_vmath" ${PROJECT_IS_TOP_LEVEL})
option(KEEL_VMATH_BUILD_TESTS "Build keel_vmath unit tests and header purity checks" ${PROJECT_IS_TOP_LEVEL})
option(KEEL_VMATH_BUILD_BENCHMARKS "Build keel_vmath throughput benchmarks" OFF)

if(NOT TARGET keel::keel)
    find_package(keel 1.5.0 QUIET CONFIG)
endif()
if(NOT TARGET keel::keel)
    include(FetchContent)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../keel/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL)
        set(FETCHCONTENT_SOURCE_DIR_KEEL "${CMAKE_CURRENT_SOURCE_DIR}/../keel" CACHE PATH "Local keel checkout")
    endif()
    set(KEEL_NO_EXCEPTIONS_RTTI ${KEEL_VMATH_NO_EXCEPTIONS_RTTI} CACHE BOOL "" FORCE)
    FetchContent_Declare(
        keel
        GIT_REPOSITORY https://github.com/keelcpp/keel.git
        GIT_TAG        db60e336f83ea45ff9e6c70bf604c9810551119a
    )
    FetchContent_MakeAvailable(keel)
endif()

if(KEEL_VMATH_WITH_HIGHWAY)
    if(NOT TARGET hwy)
        find_package(hwy QUIET CONFIG)
        if(TARGET hwy::hwy AND NOT TARGET hwy)
            add_library(hwy ALIAS hwy::hwy)
        endif()
    endif()
    if(NOT TARGET hwy)
        include(FetchContent)
        if(NOT DEFINED FETCHCONTENT_SOURCE_DIR_HIGHWAY)
            if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../fft/build/_deps/highway-src/CMakeLists.txt")
                set(FETCHCONTENT_SOURCE_DIR_HIGHWAY "${CMAKE_CURRENT_SOURCE_DIR}/../fft/build/_deps/highway-src" CACHE PATH "Local Highway checkout")
            elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../numkit/bundle/build/_deps/highway-src/CMakeLists.txt")
                set(FETCHCONTENT_SOURCE_DIR_HIGHWAY "${CMAKE_CURRENT_SOURCE_DIR}/../../numkit/bundle/build/_deps/highway-src" CACHE PATH "Local Highway checkout")
            endif()
        endif()
        set(HWY_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
        set(HWY_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
        set(HWY_ENABLE_INSTALL ON CACHE BOOL "" FORCE)
        set(HWY_ENABLE_CONTRIB OFF CACHE BOOL "" FORCE)
        set(_keel_vmath_saved_warn_deprecated "${CMAKE_WARN_DEPRECATED}")
        set(CMAKE_WARN_DEPRECATED OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(
            highway
            GIT_REPOSITORY https://github.com/google/highway.git
            GIT_TAG        1.2.0
            GIT_SHALLOW    TRUE
        )
        FetchContent_MakeAvailable(highway)
        if(DEFINED _keel_vmath_saved_warn_deprecated AND NOT "${_keel_vmath_saved_warn_deprecated}" STREQUAL "")
            set(CMAKE_WARN_DEPRECATED "${_keel_vmath_saved_warn_deprecated}" CACHE BOOL "" FORCE)
        endif()
    endif()
endif()

set(KEEL_VMATH_SOURCES
    src/vmath_num_kernels.cpp
    src/vmath_math_kernels.cpp
    src/vmath_order_stats.cpp
    src/vmath_tensor_ops.cpp
    src/vmath_fused_scalar.cpp
    src/vmath_fused_complex.cpp
)
if(KEEL_VMATH_WITH_HIGHWAY)
    list(APPEND KEEL_VMATH_SOURCES
        src/vmath_trig_highway.cpp
        src/vmath_exp_highway.cpp
        src/vmath_complex_highway.cpp
        src/vmath_fused_highway.cpp
        src/vmath_dsp_highway.cpp
        src/vmath_binary_highway.cpp
        src/vmath_scan_highway.cpp
        src/vmath_convert_highway.cpp
        src/vmath_cmp_highway.cpp
        src/vmath_mixed_complex_highway.cpp
        src/vmath_fused_abs_highway.cpp
        src/vmath_fused_affine_clamp_highway.cpp
        src/vmath_fused_affine_highway.cpp
        src/vmath_fused_axpby_highway.cpp
        src/vmath_fused_complex_dot_highway.cpp
        src/vmath_fused_shift_scale_highway.cpp
        src/vmath_fused_soft_threshold_highway.cpp
        src/vmath_fused_sq_highway.cpp
        src/vmath_fused_stage3_highway.cpp
    )
else()
    list(APPEND KEEL_VMATH_SOURCES
        src/vmath_portable.cpp
        src/vmath_fused_portable.cpp
    )
endif()

add_library(keel_vmath STATIC ${KEEL_VMATH_SOURCES})
add_library(keel::vmath ALIAS keel_vmath)

target_link_libraries(keel_vmath PUBLIC keel::keel)
if(KEEL_VMATH_WITH_HIGHWAY)
    target_link_libraries(keel_vmath PRIVATE hwy)
    target_compile_definitions(keel_vmath PRIVATE KEEL_VMATH_WITH_HIGHWAY=1)
    get_target_property(_keel_vmath_hwy_inc hwy INTERFACE_INCLUDE_DIRECTORIES)
    if(_keel_vmath_hwy_inc)
        target_include_directories(keel_vmath SYSTEM PRIVATE ${_keel_vmath_hwy_inc})
    endif()
endif()

if(KEEL_VMATH_WITH_THREADS)
    target_compile_definitions(keel_vmath PRIVATE KEEL_VMATH_WITH_THREADS=1)
endif()

target_compile_features(keel_vmath PUBLIC cxx_std_20)
set_target_properties(keel_vmath PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(keel_vmath
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

if(MSVC)
    target_compile_options(keel_vmath PRIVATE /bigobj)
    if(CMAKE_SIZEOF_VOID_P EQUAL 8 AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64|X64")
        target_compile_options(keel_vmath PRIVATE /arch:AVX2)
    endif()
    if(KEEL_VMATH_NO_EXCEPTIONS_RTTI)
        string(REGEX REPLACE "/EH[a-z]+" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
        string(REGEX REPLACE "/GR" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
        target_compile_options(keel_vmath PUBLIC /EHs-c- /GR-)
        target_compile_definitions(keel_vmath PUBLIC _HAS_EXCEPTIONS=0)
    endif()
else()
    if(KEEL_VMATH_NO_EXCEPTIONS_RTTI)
        target_compile_options(keel_vmath PUBLIC -fno-exceptions -fno-rtti)
    endif()
endif()

if(KEEL_VMATH_BUILD_TESTS)
    enable_testing()
endif()

keel_enforce_guidelines(keel_vmath
    SCOPE ALL
    BAN_STL ON
    BAN_RAW_INTS ALL
    BAN_RAW_FLOATS ALL
    BAN_ARITHMETIC_STATIC_CAST ALL
    ALLOW_STDEXCEPT OFF
    HEADERS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include"
    SCAN_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/src"
    ALLOWED_ANGLE_PREFIXES "hwy/"
    STANDALONE_HEADERS ${KEEL_VMATH_BUILD_TESTS}
    TEST_NAME test_guidelines_headers
    WARNINGS ON
    WARNINGS_AS_ERRORS ${KEEL_VMATH_WARNINGS_AS_ERRORS}
)

include(CMakePackageConfigHelpers)
install(TARGETS keel_vmath EXPORT keel_vmathTargets
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
)
install(DIRECTORY include/keel DESTINATION include)
install(EXPORT keel_vmathTargets
    FILE keel_vmathTargets.cmake
    NAMESPACE keel::
    DESTINATION lib/cmake/keel_vmath
)
configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/keel_vmathConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/keel_vmathConfig.cmake"
    INSTALL_DESTINATION lib/cmake/keel_vmath
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/keel_vmathConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/keel_vmathConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/keel_vmathConfigVersion.cmake"
    DESTINATION lib/cmake/keel_vmath
)

if(KEEL_VMATH_BUILD_TESTS)
    enable_testing()

    add_executable(test_vmath tests/test_vmath.cpp)
    target_link_libraries(test_vmath PRIVATE keel::vmath)
    keel_enforce_guidelines(test_vmath
        SCOPE ALL
        BAN_STL ON
        BAN_RAW_INTS ALL
        BAN_RAW_FLOATS ALL
        BAN_ARITHMETIC_STATIC_CAST ALL
        ALLOW_STDEXCEPT OFF
        WARNINGS ON
        WARNINGS_AS_ERRORS ${KEEL_VMATH_WARNINGS_AS_ERRORS}
    )
    add_test(NAME test_vmath COMMAND test_vmath)
endif()
