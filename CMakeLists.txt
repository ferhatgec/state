cmake_minimum_required(VERSION 3.30..4.4.0)

# import std; UUIDs
if (CMAKE_VERSION VERSION_GREATER_EQUAL "4.4.0")
  set(CMAKE_EXPERIMENTAL_CXX_IMPORT_STD "f35a9ac6-8463-4d38-8eec-5d6008153e7d")
elseif (CMAKE_VERSION VERSION_GREATER_EQUAL "4.3.0")
  set(CMAKE_EXPERIMENTAL_CXX_IMPORT_STD "451f2fe2-a8a2-47c3-bc32-94786d8fc91b")
elseif (CMAKE_VERSION VERSION_GREATER_EQUAL "4.1.0")
  set(CMAKE_EXPERIMENTAL_CXX_IMPORT_STD "d0edc3af-4c50-42ea-a356-e2862fe7a444")
elseif (CMAKE_VERSION VERSION_GREATER_EQUAL "4.0.0")
  set(CMAKE_EXPERIMENTAL_CXX_IMPORT_STD "a9e1cf81-9932-4810-974b-6eccaf14e457")
else ()
  # 3.30/3.31
  set(CMAKE_EXPERIMENTAL_CXX_IMPORT_STD "0e5b6991-d74f-4b3d-a41c-cf096e0b2508")
endif ()

project(state LANGUAGES CXX)

set(FETCHCONTENT_UPDATES_DISCONNECTED ON)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_MODULE_STD ON)

include(FetchContent)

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
  target_compile_options(state PRIVATE -O3 -march=native -mavx2)
endif()

target_sources(
  state PUBLIC FILE_SET CXX_MODULES FILES
  src/builtins/cast.cppm
  src/builtins/check.cppm
  src/builtins/functions.cppm
  src/builtins/io.cppm
  src/builtins/linalg.cppm
  src/builtins/math.cppm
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