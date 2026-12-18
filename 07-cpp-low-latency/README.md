# C++ low-latency building blocks

Header-only C++20 teaching versions of three pieces of a trading system:

- `include/orderbook/orderbook.hpp`: a limit order book with price-time priority, limit and
  market orders, cancels and a best bid/offer. Prices are fixed-point integers (price x 10000).
- `include/lockfree/spsc_queue.hpp`: a single-producer single-consumer ring buffer with
  cache-line-padded atomics, plus a batch variant.
- `include/lockfree/memory_pool.hpp`: a fixed-size pre-allocated object pool.

Educational only: no networking, no exchange connectivity, nothing that places real orders.

## Build and test

Without CMake:

```bash
c++ -std=c++20 -O2 -Wall -Wextra -pthread -I include tests/test_lowlatency.cpp -o test_lowlatency
./test_lowlatency                       # cpp tests: 5 passed
c++ -std=c++20 -O2 -pthread -I include src/orderbook_demo.cpp -o orderbook_demo && ./orderbook_demo
```

With CMake 3.20+:

```bash
cmake -S . -B build && cmake --build build && ctest --test-dir build
```

The repository's `ci/run.sh` builds and runs the tests and both demos.

## Example

```cpp
#include "orderbook/orderbook.hpp"
using namespace quant;

OrderBook book("DEMO");
book.addOrder(Order::buy(1'500'000, 100));   // 150.00 x 100
book.addOrder(Order::sell(1'501'000, 50));   // 150.10 x 50
auto bbo = book.getBBO();                    // bid 150.00, ask 150.10
```

## Limits

- No benchmarks yet, and the latency claims of real systems are not measured here.
- The order book uses `std::map` and `std::list`, which allocate; the memory pool is not wired in.
