#pragma once

/**
 * @file memory_pool.hpp
 * @brief Lock-free Memory Pool for Low-Latency Allocation
 *
 * Pre-allocated memory pool for zero-allocation in hot paths.
 */

#include <atomic>
#include <cstddef>
#include <memory>
#include <vector>
#include <cassert>

namespace quant
{

    /**
     * @brief Fixed-size memory pool
     * @tparam T Object type
     * @tparam PoolSize Number of objects in pool
     */
    template <typename T, size_t PoolSize>
    class MemoryPool
    {
    public:
        MemoryPool()
        {
            // Pre-allocate all blocks
            storage_.resize(PoolSize);

            // Build free list
            for (size_t i = 0; i < PoolSize - 1; ++i)
            {
                storage_[i].next = &storage_[i + 1];
            }
            storage_[PoolSize - 1].next = nullptr;

            free_list_.store(&storage_[0], std::memory_order_relaxed);
            allocated_.store(0, std::memory_order_relaxed);
        }

        ~MemoryPool() = default;

        // Non-copyable
        MemoryPool(const MemoryPool &) = delete;
        MemoryPool &operator=(const MemoryPool &) = delete;

        /**
         * @brief Allocate object from pool
         * @return Pointer to uninitialized memory, nullptr if pool exhausted
         */
        [[nodiscard]] T *allocate() noexcept
        {
            Block *block = pop_free_list();
            if (!block)
            {
                return nullptr;
            }

            allocated_.fetch_add(1, std::memory_order_relaxed);
            return reinterpret_cast<T *>(&block->data);
        }

        /**
         * @brief Construct object in pool
         * @tparam Args Constructor argument types
         * @param args Constructor arguments
         * @return Pointer to constructed object
         */
        template <typename... Args>
        [[nodiscard]] T *construct(Args &&...args)
        {
            T *ptr = allocate();
            if (ptr)
            {
                new (ptr) T(std::forward<Args>(args)...);
            }
            return ptr;
        }

        /**
         * @brief Deallocate object back to pool
         * @param ptr Pointer to deallocate
         */
        void deallocate(T *ptr) noexcept
        {
            if (!ptr)
                return;

            Block *block = reinterpret_cast<Block *>(ptr);
            push_free_list(block);
            allocated_.fetch_sub(1, std::memory_order_relaxed);
        }

        /**
         * @brief Destroy and deallocate object
         * @param ptr Pointer to object
         */
        void destroy(T *ptr) noexcept
        {
            if (ptr)
            {
                ptr->~T();
                deallocate(ptr);
            }
        }

        /**
         * @brief Get number of allocated objects
         */
        [[nodiscard]] size_t allocated() const noexcept
        {
            return allocated_.load(std::memory_order_relaxed);
        }

        /**
         * @brief Get number of available objects
         */
        [[nodiscard]] size_t available() const noexcept
        {
            return PoolSize - allocated();
        }

        /**
         * @brief Get pool capacity
         */
        [[nodiscard]] static constexpr size_t capacity() noexcept
        {
            return PoolSize;
        }

    private:
        union Block
        {
            alignas(T) std::byte data[sizeof(T)];
            Block *next;
        };

        Block *pop_free_list() noexcept
        {
            Block *head = free_list_.load(std::memory_order_acquire);
            while (head)
            {
                if (free_list_.compare_exchange_weak(
                        head, head->next,
                        std::memory_order_release,
                        std::memory_order_relaxed))
                {
                    return head;
                }
                // CAS failed, retry with updated head
            }
            return nullptr;
        }

        void push_free_list(Block *block) noexcept
        {
            Block *head = free_list_.load(std::memory_order_relaxed);
            do
            {
                block->next = head;
            } while (!free_list_.compare_exchange_weak(
                head, block,
                std::memory_order_release,
                std::memory_order_relaxed));
        }

        std::vector<Block> storage_;
        std::atomic<Block *> free_list_;
        std::atomic<size_t> allocated_;
    };

    /**
     * @brief RAII wrapper for pool-allocated objects
     */
    template <typename T, size_t PoolSize>
    class PoolPtr
    {
    public:
        PoolPtr() : ptr_(nullptr), pool_(nullptr) {}

        PoolPtr(T *ptr, MemoryPool<T, PoolSize> *pool)
            : ptr_(ptr), pool_(pool) {}

        ~PoolPtr()
        {
            if (ptr_ && pool_)
            {
                pool_->destroy(ptr_);
            }
        }

        // Move-only
        PoolPtr(PoolPtr &&other) noexcept
            : ptr_(other.ptr_), pool_(other.pool_)
        {
            other.ptr_ = nullptr;
            other.pool_ = nullptr;
        }

        PoolPtr &operator=(PoolPtr &&other) noexcept
        {
            if (this != &other)
            {
                if (ptr_ && pool_)
                {
                    pool_->destroy(ptr_);
                }
                ptr_ = other.ptr_;
                pool_ = other.pool_;
                other.ptr_ = nullptr;
                other.pool_ = nullptr;
            }
            return *this;
        }

        PoolPtr(const PoolPtr &) = delete;
        PoolPtr &operator=(const PoolPtr &) = delete;

        T *get() const noexcept { return ptr_; }
        T &operator*() const noexcept { return *ptr_; }
        T *operator->() const noexcept { return ptr_; }
        explicit operator bool() const noexcept { return ptr_ != nullptr; }

        T *release() noexcept
        {
            T *tmp = ptr_;
            ptr_ = nullptr;
            return tmp;
        }

    private:
        T *ptr_;
        MemoryPool<T, PoolSize> *pool_;
    };

} // namespace quant
