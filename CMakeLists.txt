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

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_MODULE_STD ON)

add_executable(state)
target_sources(
  state PRIVATE
  src/main.cpp
)
target_sources(
  state PUBLIC FILE_SET CXX_MODULES FILES
  src/builtin_cast.cppm
  src/builtin_check.cppm
  src/builtin_functions.cppm
  src/builtin_math.cppm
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