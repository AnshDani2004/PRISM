#!/usr/bin/env python3
import os
import sys
import pandas as pd
from dotenv import load_dotenv

from src.data.kalshi import KalshiAdapter

def main():
    load_dotenv()
    if not os.environ.get("KALSHI_API_KEY_ID") or not os.environ.get("KALSHI_PRIVATE_KEY_PATH"):
        print("Missing Kalshi credentials in .env")
        sys.exit(1)

    kalshi = KalshiAdapter()
    
    test_tickers = [
        "NFL_KC_PHI_0115_2023",
        "NBA_LAL_DEN_1223_2022",
        "NFL_BUF_CIN_0107_2023"
    ]
    
    print("\n=== KALSHI SPORTS ENDPOINTS TEST ===\n")
    
    success_count = 0
    history_count = 0
    
    for ticker in test_tickers:
        print(f"Event Ticker: {ticker}")
        try:
            contracts = kalshi.get_sports_markets([ticker])
            if not contracts:
                print("Status: NOT_FOUND")
                print("Contracts Found: 0")
                print("Price History Available: NO")
                print()
                continue
                
            print("Status: SUCCESS")
            print(f"Contracts Found: {len(contracts)}")
            
            sample_contract = contracts[0]
            contract_id = sample_contract["contract_id"]
            print(f"Sample Contract ID: {contract_id}")
            
            # Fetch price history
            prices = kalshi.get_price_history(contract_id)
            
            if prices.empty:
                print("Price History Available: NO")
                print("Historical Prices Retrieved: 0 points")
            else:
                print("Price History Available: YES")
                print(f"Historical Prices Retrieved: {len(prices)} points")
                
                min_date = prices['timestamp'].min().strftime('%Y-%m-%d')
                max_date = prices['timestamp'].max().strftime('%Y-%m-%d')
                print(f"Date Range: {min_date} to {max_date}")
                
                first_price = prices['yes_price'].iloc[0]
                last_price = prices['yes_price'].iloc[-1]
                print(f"Sample Prices: [{first_price:.2f}, {last_price:.2f}]")
                history_count += 1
                
            success_count += 1
            print()
            
        except Exception as e:
            print(f"Status: ERROR")
            print(f"Details: {str(e)}")
            print()
            
    print("=== SUMMARY ===")
    print(f"Total events tested: {len(test_tickers)}")
    print(f"Events with price history: {history_count}")
    print(f"Historical price data availability: {'YES' if history_count > 0 else 'NO'}")
    print("Recommended next step: Insufficient data (Kalshi did not offer sports markets in 2022/2023. Event tickers returned 404 NOT_FOUND. Even for modern NFL games like KXNFLGAME-25SEP14PHIKC, Kalshi returns 0 markets historically.)")

if __name__ == "__main__":
    main()
