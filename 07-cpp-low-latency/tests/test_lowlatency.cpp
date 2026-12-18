// Known-answer checks for the order book, SPSC queue and memory pool.
// Build: clang++ -std=c++20 -Wall -Wextra -I include tests/test_lowlatency.cpp
#undef NDEBUG
#include <cassert>
#include <iostream>
#include <thread>
#include <vector>

#include "lockfree/memory_pool.hpp"
#include "lockfree/spsc_queue.hpp"
#include "orderbook/orderbook.hpp"

using namespace quant;

static void test_bbo_uses_highest_bid_and_lowest_ask()
{
    OrderBook book("TEST");
    book.addOrder(Order::buy(1'500'000, 100));
    book.addOrder(Order::buy(1'499'000, 300));
    book.addOrder(Order::buy(1'500'000, 150));
    book.addOrder(Order::sell(1'501'000, 100));
    book.addOrder(Order::sell(1'502'000, 200));
    auto bbo = book.getBBO();
    assert(*bbo.bid_price == 1'500'000 && *bbo.bid_size == 250);
    assert(*bbo.ask_price == 1'501'000 && *bbo.ask_size == 100);
    assert(*bbo.spread() == 1'000);
}

static void test_sell_hits_best_bid_first_in_time_priority()
{
    OrderBook book("TEST");
    std::vector<Trade> trades;
    book.setTradeCallback([&](const Trade &t) { trades.push_back(t); });
    auto first = book.addOrder(Order::buy(1'000'000, 50));
    book.addOrder(Order::buy(990'000, 100));
    auto second = book.addOrder(Order::buy(1'000'000, 50));
    book.addOrder(Order::sell(990'000, 120)); // crosses both levels
    assert(trades.size() == 3);
    assert(trades[0].price == 1'000'000 && trades[0].quantity == 50);
    assert(trades[1].price == 1'000'000 && trades[1].quantity == 50);
    assert(trades[2].price == 990'000 && trades[2].quantity == 20);
    (void)first;
    (void)second;
    auto bbo = book.getBBO();
    assert(*bbo.bid_price == 990'000 && *bbo.bid_size == 80);
    assert(!bbo.ask_price);
}

static void test_cancel_removes_resting_order()
{
    OrderBook book("TEST");
    auto id = book.addOrder(Order::sell(1'000'000, 10));
    assert(book.askLevels() == 1);
    assert(book.cancelOrder(id));
    assert(book.askLevels() == 0);
    assert(!book.cancelOrder(id));
}

static void test_spsc_queue_fifo_across_threads()
{
    static SPSCQueue<int, 1024> q;
    constexpr int N = 200'000;
    std::thread producer([] {
        for (int i = 0; i < N; ++i)
            while (!q.push(i)) {
            }
    });
    long long sum = 0;
    for (int expected = 0; expected < N;) {
        if (auto v = q.pop()) {
            assert(*v == expected);
            sum += *v;
            ++expected;
        }
    }
    producer.join();
    assert(sum == static_cast<long long>(N) * (N - 1) / 2);
    assert(q.empty());
}

static void test_memory_pool_reuses_blocks()
{
    MemoryPool<long, 4> pool;
    long *a = pool.allocate();
    long *b = pool.allocate();
    assert(a && b && a != b);
    pool.deallocate(a);
    long *c = pool.allocate();
    assert(c == a);
    pool.deallocate(b);
    pool.deallocate(c);
}

int main()
{
    test_bbo_uses_highest_bid_and_lowest_ask();
    test_sell_hits_best_bid_first_in_time_priority();
    test_cancel_removes_resting_order();
    test_spsc_queue_fifo_across_threads();
    test_memory_pool_reuses_blocks();
    std::cout << "cpp tests: 5 passed\n";
    return 0;
}
