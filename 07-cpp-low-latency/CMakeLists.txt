cmake_minimum_required(VERSION 3.20)
project(quant_low_latency VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Threads REQUIRED)

add_library(quant_lowlatency INTERFACE)
target_include_directories(quant_lowlatency INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

foreach(name orderbook_demo queue_demo)
  add_executable(${name} src/${name}.cpp)
  target_link_libraries(${name} PRIVATE quant_lowlatency Threads::Threads)
endforeach()

enable_testing()
add_executable(test_lowlatency tests/test_lowlatency.cpp)
target_link_libraries(test_lowlatency PRIVATE quant_lowlatency Threads::Threads)
add_test(NAME test_lowlatency COMMAND test_lowlatency)
