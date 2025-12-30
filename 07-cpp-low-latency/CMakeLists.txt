cmake_minimum_required(VERSION 3.20)
    project(quant_low_latency VERSION 1.0.0 LANGUAGES CXX)

        set(CMAKE_CXX_STANDARD 20)
            set(CMAKE_CXX_STANDARD_REQUIRED ON)
                set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

#Optimization flags for low - latency
                    set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -mtune=native -ffast-math")
                        set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -flto -funroll-loops")
                            set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -fno-exceptions -fno-rtti")

#Include directories
                                include_directories(${CMAKE_SOURCE_DIR} / include)

#Header - only library
                                    add_library(quant_lowlatency INTERFACE)
                                        target_include_directories(quant_lowlatency INTERFACE
                                                                       $<BUILD_INTERFACE : ${CMAKE_SOURCE_DIR} / include>
                                                                           $<INSTALL_INTERFACE : include>)

#Optional : Google Test for testing
                                            find_package(GTest QUIET) if (GTest_FOUND)
                                                enable_testing()
                                                    add_subdirectory(tests)
                                                        endif()

#Optional : Google Benchmark
                                                            find_package(benchmark QUIET) if (benchmark_FOUND)
                                                                add_subdirectory(bench)
                                                                    endif()

#Example executables
                                                                        add_executable(orderbook_demo src / orderbook_demo.cpp)
                                                                            target_link_libraries(orderbook_demo PRIVATE quant_lowlatency)

                                                                                add_executable(queue_demo src / queue_demo.cpp)
                                                                                    target_link_libraries(queue_demo PRIVATE quant_lowlatency)

#Installation
                                                                                        install(DIRECTORY include / DESTINATION include)
