/**
 * @file queue_demo.cpp
 * @brief Demonstration of the lock-free SPSC queue
 */

#include "lockfree/spsc_queue.hpp"
#include "lockfree/memory_pool.hpp"
#include <iostream>
#include <thread>
#include <chrono>
#include <numeric>

using namespace quant;

// Simple message type
struct Message
{
    uint64_t id;
    double value;
    std::chrono::steady_clock::time_point timestamp;
};

int main()
{
    std::cout << "=== Lock-Free Queue Demo ===" << std::endl
              << std::endl;

    constexpr size_t QUEUE_SIZE = 1024;
    constexpr size_t NUM_MESSAGES = 100000;

    SPSCQueue<Message, QUEUE_SIZE> queue;

    std::vector<double> latencies;
    latencies.reserve(NUM_MESSAGES);

    std::atomic<bool> producer_done{false};
    uint64_t messages_received = 0;

    // Consumer thread
    std::thread consumer([&]()
                         {
        while (!producer_done.load(std::memory_order_relaxed) || 
               !queue.empty()) {
            if (auto msg = queue.pop()) {
                auto now = std::chrono::steady_clock::now();
                auto latency = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    now - msg->timestamp).count();
                latencies.push_back(static_cast<double>(latency));
                messages_received++;
            }
        } });

    // Producer: send messages
    std::cout << "Sending " << NUM_MESSAGES << " messages..." << std::endl;
    auto start = std::chrono::steady_clock::now();

    for (uint64_t i = 0; i < NUM_MESSAGES; ++i)
    {
        Message msg{i, static_cast<double>(i) * 1.5,
                    std::chrono::steady_clock::now()};
        while (!queue.push(msg))
        {
            // Queue full, spin
        }
    }

    auto end = std::chrono::steady_clock::now();
    producer_done.store(true, std::memory_order_relaxed);
    consumer.join();

    // Calculate statistics
    double throughput = static_cast<double>(NUM_MESSAGES) /
                        std::chrono::duration<double>(end - start).count();

    std::sort(latencies.begin(), latencies.end());
    double avg_latency = std::accumulate(latencies.begin(), latencies.end(), 0.0) / latencies.size();
    double p50 = latencies[latencies.size() / 2];
    double p99 = latencies[static_cast<size_t>(latencies.size() * 0.99)];
    double p999 = latencies[static_cast<size_t>(latencies.size() * 0.999)];

    std::cout << std::endl
              << "=== Results ===" << std::endl;
    std::cout << "Messages sent: " << NUM_MESSAGES << std::endl;
    std::cout << "Messages received: " << messages_received << std::endl;
    std::cout << "Throughput: " << static_cast<uint64_t>(throughput)
              << " msgs/sec" << std::endl;
    std::cout << std::endl
              << "Latency (nanoseconds):" << std::endl;
    std::cout << "  Average: " << static_cast<uint64_t>(avg_latency) << " ns" << std::endl;
    std::cout << "  P50: " << static_cast<uint64_t>(p50) << " ns" << std::endl;
    std::cout << "  P99: " << static_cast<uint64_t>(p99) << " ns" << std::endl;
    std::cout << "  P99.9: " << static_cast<uint64_t>(p999) << " ns" << std::endl;

    // Memory pool demo
    std::cout << std::endl
              << "=== Memory Pool Demo ===" << std::endl;

    MemoryPool<Message, 1000> pool;
    std::cout << "Pool capacity: " << pool.capacity() << std::endl;
    std::cout << "Initial available: " << pool.available() << std::endl;

    // Allocate some objects
    std::vector<Message *> allocated;
    for (int i = 0; i < 10; ++i)
    {
        Message *msg = pool.construct(
            static_cast<uint64_t>(i),
            static_cast<double>(i) * 2.0,
            std::chrono::steady_clock::now());
        if (msg)
        {
            allocated.push_back(msg);
        }
    }

    std::cout << "After allocation: " << pool.allocated()
              << " allocated, " << pool.available() << " available" << std::endl;

    // Deallocate
    for (auto *msg : allocated)
    {
        pool.destroy(msg);
    }

    std::cout << "After deallocation: " << pool.allocated()
              << " allocated, " << pool.available() << " available" << std::endl;

    std::cout << std::endl
              << "Demo complete!" << std::endl;

    return 0;
}
