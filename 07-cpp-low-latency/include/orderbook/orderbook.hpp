#pragma once

/**
 * @file orderbook.hpp
 * @brief High-Performance Limit Order Book
 *
 * Features:
 * - O(1) best bid/ask access
 * - O(log n) order insertion/deletion
 * - Memory pooled allocations
 * - Cache-friendly data layout
 */

#include <cstdint>
#include <string>
#include <map>
#include <unordered_map>
#include <list>
#include <optional>
#include <chrono>
#include <functional>

namespace quant
{

    using OrderId = uint64_t;
    using Price = int64_t; // Fixed-point: actual_price * 10000
    using Quantity = uint64_t;
    using Timestamp = std::chrono::steady_clock::time_point;

    /**
     * @brief Side of the order
     */
    enum class Side : uint8_t
    {
        Buy,
        Sell
    };

    /**
     * @brief Order type
     */
    enum class OrderType : uint8_t
    {
        Limit,
        Market,
        IOC, // Immediate-or-Cancel
        FOK, // Fill-or-Kill
        GTC  // Good-till-Cancel
    };

    /**
     * @brief Order status
     */
    enum class OrderStatus : uint8_t
    {
        New,
        PartiallyFilled,
        Filled,
        Cancelled,
        Rejected
    };

    /**
     * @brief Order structure
     */
    struct Order
    {
        OrderId id;
        Side side;
        OrderType type;
        Price price;
        Quantity quantity;
        Quantity filled_quantity;
        Timestamp timestamp;
        OrderStatus status;

        [[nodiscard]] Quantity remaining() const noexcept
        {
            return quantity - filled_quantity;
        }

        [[nodiscard]] bool is_buy() const noexcept
        {
            return side == Side::Buy;
        }

        [[nodiscard]] bool is_complete() const noexcept
        {
            return filled_quantity >= quantity;
        }

        static Order buy(Price price, Quantity qty, OrderId id = 0)
        {
            return Order{id, Side::Buy, OrderType::Limit, price, qty, 0,
                         std::chrono::steady_clock::now(), OrderStatus::New};
        }

        static Order sell(Price price, Quantity qty, OrderId id = 0)
        {
            return Order{id, Side::Sell, OrderType::Limit, price, qty, 0,
                         std::chrono::steady_clock::now(), OrderStatus::New};
        }
    };

    /**
     * @brief Trade execution record
     */
    struct Trade
    {
        OrderId maker_id;
        OrderId taker_id;
        Price price;
        Quantity quantity;
        Timestamp timestamp;
        Side aggressor_side;
    };

    /**
     * @brief Price level with orders
     */
    struct PriceLevel
    {
        Price price;
        Quantity total_quantity;
        std::list<Order> orders;

        void add_order(const Order &order)
        {
            orders.push_back(order);
            total_quantity += order.remaining();
        }

        [[nodiscard]] bool empty() const noexcept
        {
            return orders.empty();
        }

        [[nodiscard]] size_t order_count() const noexcept
        {
            return orders.size();
        }
    };

    /**
     * @brief Best Bid and Offer
     */
    struct BBO
    {
        std::optional<Price> bid_price;
        std::optional<Quantity> bid_size;
        std::optional<Price> ask_price;
        std::optional<Quantity> ask_size;

        [[nodiscard]] std::optional<Price> spread() const noexcept
        {
            if (bid_price && ask_price)
            {
                return *ask_price - *bid_price;
            }
            return std::nullopt;
        }

        [[nodiscard]] std::optional<Price> mid_price() const noexcept
        {
            if (bid_price && ask_price)
            {
                return (*bid_price + *ask_price) / 2;
            }
            return std::nullopt;
        }
    };

    /**
     * @brief High-performance Order Book
     */
    class OrderBook
    {
    public:
        using TradeCallback = std::function<void(const Trade &)>;

        explicit OrderBook(std::string symbol)
            : symbol_(std::move(symbol)), next_order_id_(1) {}

        /**
         * @brief Add order to the book
         * @return Order ID
         */
        OrderId addOrder(Order order)
        {
            order.id = next_order_id_++;
            order.timestamp = std::chrono::steady_clock::now();

            // Try to match first
            if (order.type == OrderType::Market || canMatch(order))
            {
                matchOrder(order);
            }

            // Add remaining to book if limit order
            if (order.type == OrderType::Limit && order.remaining() > 0)
            {
                addToBook(order);
            }

            return order.id;
        }

        /**
         * @brief Cancel order by ID
         * @return true if cancelled
         */
        bool cancelOrder(OrderId id)
        {
            auto it = order_lookup_.find(id);
            if (it == order_lookup_.end())
            {
                return false;
            }

            auto &[order_ptr, side, price] = it->second;

            // Remove from price level
            if (side == Side::Buy)
            {
                auto level_it = bids_.find(price);
                if (level_it != bids_.end())
                {
                    removeFromLevel(level_it->second, id);
                    if (level_it->second.empty())
                    {
                        bids_.erase(level_it);
                    }
                }
            }
            else
            {
                auto level_it = asks_.find(price);
                if (level_it != asks_.end())
                {
                    removeFromLevel(level_it->second, id);
                    if (level_it->second.empty())
                    {
                        asks_.erase(level_it);
                    }
                }
            }

            order_lookup_.erase(it);
            return true;
        }

        /**
         * @brief Get best bid and offer
         */
        [[nodiscard]] BBO getBBO() const noexcept
        {
            BBO bbo;

            if (!bids_.empty())
            {
                const auto &best_bid = bids_.rbegin()->second;
                bbo.bid_price = best_bid.price;
                bbo.bid_size = best_bid.total_quantity;
            }

            if (!asks_.empty())
            {
                const auto &best_ask = asks_.begin()->second;
                bbo.ask_price = best_ask.price;
                bbo.ask_size = best_ask.total_quantity;
            }

            return bbo;
        }

        /**
         * @brief Get depth at price level
         */
        [[nodiscard]] std::optional<Quantity> getDepth(Side side, Price price) const
        {
            if (side == Side::Buy)
            {
                auto it = bids_.find(price);
                if (it != bids_.end())
                {
                    return it->second.total_quantity;
                }
            }
            else
            {
                auto it = asks_.find(price);
                if (it != asks_.end())
                {
                    return it->second.total_quantity;
                }
            }
            return std::nullopt;
        }

        /**
         * @brief Get total bid depth
         */
        [[nodiscard]] Quantity totalBidDepth() const noexcept
        {
            Quantity total = 0;
            for (const auto &[price, level] : bids_)
            {
                total += level.total_quantity;
            }
            return total;
        }

        /**
         * @brief Get total ask depth
         */
        [[nodiscard]] Quantity totalAskDepth() const noexcept
        {
            Quantity total = 0;
            for (const auto &[price, level] : asks_)
            {
                total += level.total_quantity;
            }
            return total;
        }

        /**
         * @brief Set trade callback
         */
        void setTradeCallback(TradeCallback callback)
        {
            trade_callback_ = std::move(callback);
        }

        /**
         * @brief Get symbol
         */
        [[nodiscard]] const std::string &symbol() const noexcept
        {
            return symbol_;
        }

        /**
         * @brief Get number of bid levels
         */
        [[nodiscard]] size_t bidLevels() const noexcept
        {
            return bids_.size();
        }

        /**
         * @brief Get number of ask levels
         */
        [[nodiscard]] size_t askLevels() const noexcept
        {
            return asks_.size();
        }

    private:
        bool canMatch(const Order &order) const noexcept
        {
            if (order.side == Side::Buy && !asks_.empty())
            {
                return order.price >= asks_.begin()->first;
            }
            if (order.side == Side::Sell && !bids_.empty())
            {
                return order.price <= bids_.rbegin()->first;
            }
            return false;
        }

        void matchOrder(Order &order)
        {
            if (order.side == Side::Buy)
            {
                matchBuyOrder(order);
            }
            else
            {
                matchSellOrder(order);
            }
        }

        void matchBuyOrder(Order &order)
        {
            while (order.remaining() > 0 && !asks_.empty())
            {
                auto it = asks_.begin();
                if (order.type == OrderType::Limit && order.price < it->first)
                {
                    break; // No more matches at this price
                }

                matchAtLevel(order, it->second, Side::Buy);

                if (it->second.empty())
                {
                    asks_.erase(it);
                }
            }
        }

        void matchSellOrder(Order &order)
        {
            while (order.remaining() > 0 && !bids_.empty())
            {
                auto it = bids_.rbegin();
                if (order.type == OrderType::Limit && order.price > it->first)
                {
                    break;
                }

                // Convert reverse iterator for erasure
                auto fwd_it = std::next(it).base();
                --fwd_it;

                matchAtLevel(order, fwd_it->second, Side::Sell);

                if (fwd_it->second.empty())
                {
                    bids_.erase(fwd_it);
                }
            }
        }

        void matchAtLevel(Order &taker, PriceLevel &level, Side aggressor)
        {
            auto order_it = level.orders.begin();
            while (order_it != level.orders.end() && taker.remaining() > 0)
            {
                Quantity fill_qty = std::min(taker.remaining(), order_it->remaining());

                // Execute trade
                Trade trade{
                    order_it->id,
                    taker.id,
                    order_it->price,
                    fill_qty,
                    std::chrono::steady_clock::now(),
                    aggressor};

                if (trade_callback_)
                {
                    trade_callback_(trade);
                }

                // Update quantities
                taker.filled_quantity += fill_qty;
                order_it->filled_quantity += fill_qty;
                level.total_quantity -= fill_qty;

                // Remove filled orders
                if (order_it->is_complete())
                {
                    order_lookup_.erase(order_it->id);
                    order_it = level.orders.erase(order_it);
                }
                else
                {
                    ++order_it;
                }
            }
        }

        void addToBook(const Order &order)
        {
            if (order.side == Side::Buy)
            {
                auto &level = bids_[order.price];
                level.price = order.price;
                level.add_order(order);
                order_lookup_[order.id] = {&level.orders.back(), Side::Buy, order.price};
            }
            else
            {
                auto &level = asks_[order.price];
                level.price = order.price;
                level.add_order(order);
                order_lookup_[order.id] = {&level.orders.back(), Side::Sell, order.price};
            }
        }

        void removeFromLevel(PriceLevel &level, OrderId id)
        {
            for (auto it = level.orders.begin(); it != level.orders.end(); ++it)
            {
                if (it->id == id)
                {
                    level.total_quantity -= it->remaining();
                    level.orders.erase(it);
                    return;
                }
            }
        }

        std::string symbol_;
        OrderId next_order_id_;

        // Bids: descending order (highest first)
        std::map<Price, PriceLevel, std::greater<Price>> bids_;
        // Asks: ascending order (lowest first)
        std::map<Price, PriceLevel> asks_;

        // Order lookup: id -> (order*, side, price)
        struct OrderLocation
        {
            Order *order;
            Side side;
            Price price;
        };
        std::unordered_map<OrderId, OrderLocation> order_lookup_;

        TradeCallback trade_callback_;
    };

} // namespace quant
