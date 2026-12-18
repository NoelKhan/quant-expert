/**
 * @file orderbook_demo.cpp
 * @brief Demonstration of the order book implementation
 */

#include "orderbook/orderbook.hpp"
#include <iostream>
#include <iomanip>
#include <cmath>

using namespace quant;

// Convert fixed-point price to double
double toDouble(Price p)
{
    return static_cast<double>(p) / 10000.0;
}

// Convert double to fixed-point price
Price toPrice(double p)
{
    return static_cast<Price>(std::llround(p * 10000.0)); // 149.95 * 1e4 is 1499499.99...
}

int main()
{
    std::cout << "=== Order Book Demo ===" << std::endl
              << std::endl;

    // Create order book for AAPL
    OrderBook book("AAPL");

    // Set trade callback
    book.setTradeCallback([](const Trade &trade)
                          { std::cout << "TRADE: " << trade.quantity << " @ "
                                      << toDouble(trade.price) << std::endl; });

    // Add some buy orders
    std::cout << "Adding buy orders..." << std::endl;
    book.addOrder(Order::buy(toPrice(150.00), 100));
    book.addOrder(Order::buy(toPrice(149.95), 200));
    book.addOrder(Order::buy(toPrice(149.90), 300));
    book.addOrder(Order::buy(toPrice(150.00), 150)); // Same price as first

    // Add some sell orders
    std::cout << "Adding sell orders..." << std::endl;
    book.addOrder(Order::sell(toPrice(150.10), 100));
    book.addOrder(Order::sell(toPrice(150.15), 200));
    book.addOrder(Order::sell(toPrice(150.20), 300));

    // Display BBO
    auto bbo = book.getBBO();
    std::cout << std::endl
              << "=== Best Bid/Offer ===" << std::endl;
    std::cout << std::fixed << std::setprecision(2);
    if (bbo.bid_price)
    {
        std::cout << "Bid: " << toDouble(*bbo.bid_price)
                  << " x " << *bbo.bid_size << std::endl;
    }
    if (bbo.ask_price)
    {
        std::cout << "Ask: " << toDouble(*bbo.ask_price)
                  << " x " << *bbo.ask_size << std::endl;
    }
    if (auto spread = bbo.spread())
    {
        std::cout << "Spread: " << toDouble(*spread) << std::endl;
    }
    if (auto mid = bbo.mid_price())
    {
        std::cout << "Mid: " << toDouble(*mid) << std::endl;
    }

    // Display book depth
    std::cout << std::endl
              << "=== Book Depth ===" << std::endl;
    std::cout << "Bid levels: " << book.bidLevels() << std::endl;
    std::cout << "Ask levels: " << book.askLevels() << std::endl;
    std::cout << "Total bid depth: " << book.totalBidDepth() << std::endl;
    std::cout << "Total ask depth: " << book.totalAskDepth() << std::endl;

    // Execute a crossing order (will trigger trades)
    std::cout << std::endl
              << "=== Executing Market Buy Order ===" << std::endl;
    Order market_buy = Order::buy(toPrice(150.15), 150);
    market_buy.type = OrderType::Market;
    book.addOrder(market_buy);

    // Display updated BBO
    bbo = book.getBBO();
    std::cout << std::endl
              << "=== Updated BBO ===" << std::endl;
    if (bbo.bid_price)
    {
        std::cout << "Bid: " << toDouble(*bbo.bid_price)
                  << " x " << *bbo.bid_size << std::endl;
    }
    if (bbo.ask_price)
    {
        std::cout << "Ask: " << toDouble(*bbo.ask_price)
                  << " x " << *bbo.ask_size << std::endl;
    }

    std::cout << std::endl
              << "Demo complete!" << std::endl;

    return 0;
}
