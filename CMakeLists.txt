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

project(state LANGUAGES CXX)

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

add_executable(state src/main.cpp)
target_link_libraries(state PRIVATE Eigen3::Eigen Boost::math ccssvv::ccssvv)
target_include_directories(state PRIVATE ${boost_math_SOURCE_DIR}/include)
target_compile_definitions(state PRIVATE BOOST_MATH_STANDALONE)

if(MSVC)
  target_compile_options(state PRIVATE /arch:AVX2 /EHsc /Zc:preprocessor /bigobj)
elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(
    state PRIVATE
    -mavx2
    $<$<NOT:$<CONFIG:Debug>>:-O3 -march=native>
  )
endif()

target_sources(
  state PUBLIC FILE_SET CXX_MODULES FILES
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

add_custom_command(
  TARGET state POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_directory
  "${CMAKE_CURRENT_SOURCE_DIR}/res"
  "$<TARGET_FILE_DIR:state>"
)