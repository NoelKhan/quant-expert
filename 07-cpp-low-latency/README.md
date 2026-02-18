# C++ Low-Latency Trading Library

Ultra-low latency trading components implemented in modern C++20.

## Overview

This project focuses on performance-critical components:

- Lock-free data structures
- SPSC/MPMC queues
- Order book implementation
- Matching engine
- Network I/O optimization

## Features

### Core Components

- **Lock-free Queue**: SPSC queue with cache-line optimization
- **Order Book**: L3 order book with O(1) best bid/ask
- **Matching Engine**: Price-time priority matching
- **Memory Pool**: Pre-allocated memory for zero-allocation trading

### Performance Techniques

- Cache-line alignment
- Branch prediction hints
- Prefetching
- SIMD operations
- Kernel bypass (DPDK concepts)

## Building

```bash
# Using CMake
mkdir build && cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
make -j$(nproc)

# Run tests
./tests/run_tests

# Run benchmarks
./bench/run_benchmarks
```

## Requirements

- C++20 compatible compiler (GCC 11+, Clang 13+)
- CMake 3.20+
- Google Test (optional, for testing)
- Google Benchmark (optional, for benchmarks)

## Project Structure

```
07-cpp-low-latency/
├── include/
│   ├── lockfree/       # Lock-free data structures
│   ├── orderbook/      # Order book implementation
│   ├── matching/       # Matching engine
│   └── network/        # Network utilities
├── src/
├── tests/
├── bench/
└── CMakeLists.txt
```

## Example Usage

```cpp
#include "lockfree/spsc_queue.hpp"
#include "orderbook/orderbook.hpp"

// Lock-free queue
quant::SPSCQueue<Order, 1024> queue;
queue.push(Order{...});

// Order book
quant::OrderBook book("AAPL");
book.addOrder(Order::buy(100, 150.00));
auto [bid, ask] = book.getBBO();
```

## License

MIT License
