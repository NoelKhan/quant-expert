#pragma once

/**
 * @file spsc_queue.hpp
 * @brief Lock-free Single-Producer Single-Consumer Queue
 *
 * High-performance bounded queue optimized for:
 * - Zero contention (single producer, single consumer)
 * - Cache-line aligned to prevent false sharing
 * - Wait-free push/pop operations
 */

#include <atomic>
#include <array>
#include <cstddef>
#include <optional>

namespace quant
{

    // Cache line size for x86_64
    constexpr size_t CACHE_LINE_SIZE = 64;

    /**
     * @brief Lock-free SPSC Queue
     * @tparam T Element type
     * @tparam Capacity Queue capacity (must be power of 2)
     */
    template <typename T, size_t Capacity>
    class SPSCQueue
    {
        static_assert((Capacity & (Capacity - 1)) == 0, "Capacity must be power of 2");
        static_assert(Capacity > 0, "Capacity must be positive");

    public:
        SPSCQueue() : head_(0), tail_(0)
        {
            static_assert(sizeof(SPSCQueue) >= 3 * CACHE_LINE_SIZE,
                          "Queue should span multiple cache lines");
        }

        // Non-copyable, non-movable
        SPSCQueue(const SPSCQueue &) = delete;
        SPSCQueue &operator=(const SPSCQueue &) = delete;

        /**
         * @brief Push element to queue (producer only)
         * @param value Value to push
         * @return true if successful, false if queue is full
         */
        [[nodiscard]] bool push(const T &value) noexcept
        {
            const size_t current_tail = tail_.load(std::memory_order_relaxed);
            const size_t next_tail = increment(current_tail);

            if (next_tail == head_.load(std::memory_order_acquire))
            {
                return false; // Queue is full
            }

            buffer_[current_tail] = value;
            tail_.store(next_tail, std::memory_order_release);
            return true;
        }

        /**
         * @brief Push element using move semantics
         */
        [[nodiscard]] bool push(T &&value) noexcept
        {
            const size_t current_tail = tail_.load(std::memory_order_relaxed);
            const size_t next_tail = increment(current_tail);

            if (next_tail == head_.load(std::memory_order_acquire))
            {
                return false;
            }

            buffer_[current_tail] = std::move(value);
            tail_.store(next_tail, std::memory_order_release);
            return true;
        }

        /**
         * @brief Pop element from queue (consumer only)
         * @return Value if available, nullopt if empty
         */
        [[nodiscard]] std::optional<T> pop() noexcept
        {
            const size_t current_head = head_.load(std::memory_order_relaxed);

            if (current_head == tail_.load(std::memory_order_acquire))
            {
                return std::nullopt; // Queue is empty
            }

            T value = std::move(buffer_[current_head]);
            head_.store(increment(current_head), std::memory_order_release);
            return value;
        }

        /**
         * @brief Pop element without moving
         * @param[out] value Reference to store value
         * @return true if successful, false if empty
         */
        [[nodiscard]] bool pop(T &value) noexcept
        {
            const size_t current_head = head_.load(std::memory_order_relaxed);

            if (current_head == tail_.load(std::memory_order_acquire))
            {
                return false;
            }

            value = std::move(buffer_[current_head]);
            head_.store(increment(current_head), std::memory_order_release);
            return true;
        }

        /**
         * @brief Check if queue is empty
         */
        [[nodiscard]] bool empty() const noexcept
        {
            return head_.load(std::memory_order_acquire) ==
                   tail_.load(std::memory_order_acquire);
        }

        /**
         * @brief Get current size (approximate)
         */
        [[nodiscard]] size_t size() const noexcept
        {
            const size_t head = head_.load(std::memory_order_acquire);
            const size_t tail = tail_.load(std::memory_order_acquire);
            return (tail >= head) ? (tail - head) : (Capacity - head + tail);
        }

        /**
         * @brief Get capacity
         */
        [[nodiscard]] static constexpr size_t capacity() noexcept
        {
            return Capacity - 1; // One slot reserved
        }

    private:
        [[nodiscard]] static size_t increment(size_t index) noexcept
        {
            return (index + 1) & (Capacity - 1); // Fast modulo for power of 2
        }

        // Align to cache line to prevent false sharing
        alignas(CACHE_LINE_SIZE) std::atomic<size_t> head_;
        alignas(CACHE_LINE_SIZE) std::atomic<size_t> tail_;
        alignas(CACHE_LINE_SIZE) std::array<T, Capacity> buffer_;
    };

    /**
     * @brief Wait-free SPSC Queue with batching support
     */
    template <typename T, size_t Capacity>
    class BatchSPSCQueue : public SPSCQueue<T, Capacity>
    {
    public:
        using Base = SPSCQueue<T, Capacity>;

        /**
         * @brief Push multiple elements
         * @param begin Iterator to first element
         * @param end Iterator past last element
         * @return Number of elements pushed
         */
        template <typename Iterator>
        size_t push_batch(Iterator begin, Iterator end) noexcept
        {
            size_t count = 0;
            for (auto it = begin; it != end; ++it)
            {
                if (!Base::push(*it))
                    break;
                ++count;
            }
            return count;
        }

        /**
         * @brief Pop multiple elements
         * @param[out] output Output iterator
         * @param max_count Maximum elements to pop
         * @return Number of elements popped
         */
        template <typename OutputIterator>
        size_t pop_batch(OutputIterator output, size_t max_count) noexcept
        {
            size_t count = 0;
            T value;
            while (count < max_count && Base::pop(value))
            {
                *output++ = std::move(value);
                ++count;
            }
            return count;
        }
    };

} // namespace quant
