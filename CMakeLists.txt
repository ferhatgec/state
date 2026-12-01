cmake_minimum_required(VERSION 3.30..4.4.0)

set(FETCHCONTENT_UPDATES_DISCONNECTED ON)

include(FetchContent)

FetchContent_Declare(
  cmake-experimental-uuids
  GIT_REPOSITORY https://github.com/ferhatgec/cmake-experimental-uuids.git
  GIT_TAG main
)
FetchContent_MakeAvailable(cmake-experimental-uuids)

include(ExperimentalCxxImportStd)

project(state VERSION 0.1.0 LANGUAGES CXX)

option(STATE_STATIC_MSVC_RUNTIME "Statically link the MSVC runtime library (/MT)" ON)
if(MSVC AND STATE_STATIC_MSVC_RUNTIME)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_MODULE_STD ON)

FetchContent_Declare(
  eigen
  GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git/
  SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/libs/eigen
  GIT_TAG bc3b39870ecb690a623a3f49149a358b95c5781d # https://gitlab.com/libeigen/eigen/-/tags/5.0.1
  GIT_SHALLOW TRUE
)
FetchContent_Declare(
  boost_math
  GIT_REPOSITORY https://github.com/boostorg/math
  SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/libs/boost_math
  GIT_TAG f12be767c04d9499aaa6f88b22d5f1b464c1c27a # https://github.com/boostorg/math/releases/tag/boost-1.92.0
  GIT_SHALLOW TRUE
)
FetchContent_Declare(
  ccssvv
  GIT_REPOSITORY https://github.com/ferhatgec/ccssvv
  GIT_TAG origin/main
  SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/libs/ccssvv
  GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(eigen boost_math ccssvv)

option(STATE_BUILD_TESTS "Build the statE unit test suite" ${PROJECT_IS_TOP_LEVEL})

add_library(state_core STATIC)
target_link_libraries(state_core PUBLIC Eigen3::Eigen Boost::math ccssvv::ccssvv)
target_include_directories(state_core PUBLIC ${boost_math_SOURCE_DIR}/include)
target_compile_definitions(state_core PUBLIC BOOST_MATH_STANDALONE)

if(MSVC)
  target_compile_options(state_core PUBLIC /arch:AVX2 /EHsc /Zc:preprocessor /bigobj)
elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(
    state_core PUBLIC
    -mavx2
    $<$<NOT:$<CONFIG:Debug>>:-O3 -march=native>
  )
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