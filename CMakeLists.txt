cmake_minimum_required(VERSION 3.30..4.5.0)

set(FETCHCONTENT_UPDATES_DISCONNECTED ON)

include(FetchContent)

FetchContent_Declare(
  cmake-experimental-uuids
  GIT_REPOSITORY https://github.com/ferhatgec/cmake-experimental-uuids.git
  GIT_TAG main
)
FetchContent_MakeAvailable(cmake-experimental-uuids)

include(ExperimentalCxxImportStd)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_MODULE_STD ON)

project(state VERSION 0.1.0 LANGUAGES CXX)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86|x86)$")
  set(STATE_IS_X86 TRUE)
else()
  set(STATE_IS_X86 FALSE)
endif()

option(STATE_BUILD_TESTS "Build the statE unit test suite" ${PROJECT_IS_TOP_LEVEL})
option(STATE_STATIC_MSVC_RUNTIME "Statically link the MSVC runtime library (/MT)" ON)
option(STATE_ENABLE_AVX2 "Enable AVX2 instructions on x86/x86_64 targets" ${STATE_IS_X86})
option(STATE_ENABLE_NATIVE "Enable -march=native on GCC/Clang (disable for portable releases)" OFF)

if(MSVC AND STATE_STATIC_MSVC_RUNTIME)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

# Keep third-party dependencies lean and architecture-safe
set(EIGEN_BUILD_DOC OFF CACHE BOOL "" FORCE)
set(EIGEN_BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(EIGEN_BUILD_PKGCONFIG OFF CACHE BOOL "" FORCE)
set(EIGEN_BUILD_BLAS OFF CACHE BOOL "" FORCE)
set(EIGEN_BUILD_LAPACK OFF CACHE BOOL "" FORCE)

if(NOT STATE_IS_X86 OR NOT STATE_ENABLE_AVX2)
  set(CSV_ENABLE_AVX2 OFF CACHE BOOL "" FORCE)
endif()
set(CSV_ENABLE_NATIVE ${STATE_ENABLE_NATIVE} CACHE BOOL "" FORCE)

FetchContent_Declare(
  eigen
  URL https://gitlab.com/libeigen/eigen/-/archive/5.0.1/eigen-5.0.1.tar.gz
  SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/libs/eigen
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_Declare(
  boost_math
  URL https://github.com/boostorg/math/archive/f12be767c04d9499aaa6f88b22d5f1b464c1c27a.tar.gz
  SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/libs/boost_math
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_Declare(
  ccssvv
  GIT_REPOSITORY https://github.com/ferhatgec/ccssvv
  GIT_TAG origin/main
  SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/libs/ccssvv
  GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(eigen boost_math ccssvv)

add_library(state_core STATIC)
target_link_libraries(state_core PUBLIC Eigen3::Eigen Boost::math ccssvv::ccssvv)
target_include_directories(state_core PUBLIC ${boost_math_SOURCE_DIR}/include)
target_compile_definitions(state_core PUBLIC BOOST_MATH_STANDALONE)
if(APPLE)
  target_compile_definitions(state_core PUBLIC _LIBCPP_DISABLE_AVAILABILITY)
endif()

if(MSVC)
  target_compile_options(state_core PUBLIC /EHsc /Zc:preprocessor /bigobj)
  if(STATE_IS_X86 AND STATE_ENABLE_AVX2)
    target_compile_options(state_core PUBLIC /arch:AVX2)
  endif()
elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  if(STATE_IS_X86 AND STATE_ENABLE_AVX2)
    target_compile_options(state_core PUBLIC -mavx2)
  endif()
  if(STATE_ENABLE_NATIVE)
    target_compile_options(state_core PUBLIC $<$<NOT:$<CONFIG:Debug>>:-march=native>)
  endif()
  target_compile_options(state_core PUBLIC $<$<NOT:$<CONFIG:Debug>>:-O3>)
endif()

target_sources(
  state_core PUBLIC FILE_SET CXX_MODULES FILES
  src/builtins/cast.cppm
  src/builtins/check.cppm
  src/builtins/functions.cppm
  src/builtins/io.cppm
  src/builtins/linalg.cppm
  src/builtins/math.cppm
  src/builtins/plot.cppm
  src/builtins/stats.cppm
  src/builtins/utils.cppm
  src/builtins.cppm
  src/data_structs.cppm
  src/interpreter.cppm
  src/parser.cppm
  src/pretty_printer.cppm
  src/runtime_value.cppm
  src/semantic_validator.cppm
  src/state.cppm
  src/token_type.cppm
  src/tokenizer.cppm
  src/type_flag.cppm
  src/types.cppm
  src/unparser.cppm
)

add_executable(state src/main.cpp)
target_link_libraries(state PRIVATE state_core)
target_compile_definitions(state PRIVATE STATE_VERSION="${PROJECT_VERSION}")

add_custom_command(
  TARGET state POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_directory
  "${CMAKE_CURRENT_SOURCE_DIR}/res"
  "$<TARGET_FILE_DIR:state>"
)

if(STATE_BUILD_TESTS)
  enable_testing()

  add_executable(
    state_tests
    tests/test_main.cpp
    tests/test_tokenizer.cpp
    tests/test_parser_ast.cpp
    tests/test_unparser_printer.cpp
    tests/test_semantic_validator.cpp
    tests/test_interpreter_core.cpp
    tests/test_builtins_math_cast_check.cpp
    tests/test_builtins_utils_io.cpp
    tests/test_builtins_stats.cpp
    tests/test_builtins_linalg_plot.cpp
  )
  target_link_libraries(state_tests PRIVATE state_core)
  target_include_directories(state_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)

  add_custom_command(
    TARGET state_tests POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
    "${CMAKE_CURRENT_SOURCE_DIR}/res"
    "$<TARGET_FILE_DIR:state_tests>"
  )

  add_test(NAME TokenizerTests COMMAND state_tests tokenizer)
  add_test(NAME ParserAstTests COMMAND state_tests parser)
  add_test(NAME UnparserPrinterTests COMMAND state_tests unparser)
  add_test(NAME SemanticValidatorTests COMMAND state_tests validator)
  add_test(NAME InterpreterCoreTests COMMAND state_tests interpreter)
  add_test(NAME BuiltinsMathCastCheckTests COMMAND state_tests math_cast_check)
  add_test(NAME BuiltinsUtilsIoTests COMMAND state_tests utils_io)
  add_test(NAME BuiltinsStatsTests COMMAND state_tests stats)
  add_test(NAME BuiltinsLinalgPlotTests COMMAND state_tests linalg_plot)
endif()
