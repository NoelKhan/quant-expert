#!/usr/bin/env python3
import os
import sys
import subprocess

# Configuration
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))


def clear_screen():
    print("[2J[H", end="", flush=True)  # ANSI clear screen; no shell needed


def print_header():
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║           QUANT EXPERT - ALGORITHMIC TRADING DESK            ║")
    print("╚══════════════════════════════════════════════════════════════╝")


def run_script(path):
    full_path = os.path.join(ROOT_DIR, path)
    if not os.path.exists(full_path):
        print(f"\n[ERROR] Script not found: {full_path}")
        input("\n[PRESS ENTER TO CONTINUE]")
        return

    print(f"\n[EXEC] Running {path}...")
    try:
        subprocess.run([sys.executable, full_path], check=True, cwd=ROOT_DIR)
    except subprocess.CalledProcessError as e:
        print(f"\n[ERROR] Script failed with exit code {e.returncode}.")
    except Exception as e:
        print(f"\n[ERROR] Execution failed: {e}")

    input("\n[PRESS ENTER TO CONTINUE]")


def menu():
    while True:
        clear_screen()
        print_header()
        print("\nSelect a Module:")
        print("1.  🐍 Python Quant Core (Basics)")
        print("2.  📈 Algo Trading Engine (Backtesting)")
        print("3.  🎲 Monte Carlo Lab")
        print("0.  Exit")

        choice = input("\nEnter choice: ")

        if choice == "1":
            # Placeholder for core script
            print("\n[INFO] Explore '01-python-quant-core' for notebooks and scripts.")
            input("Press Enter...")
        elif choice == "2":
            # Placeholder for engine
            print("\n[INFO] Explore '02-algo-trading-engine' for the full engine.")
            input("Press Enter...")
        elif choice == "3":
            path = "14-monte-carlo-lab/simulation.py"
            if os.path.exists(os.path.join(ROOT_DIR, path)):
                run_script(path)
            else:
                print("\n[INFO] File not found. Explore '14-monte-carlo-lab'.")
                input("Press Enter...")
        elif choice == "0":
            print("Goodbye!")
            sys.exit(0)


if __name__ == "__main__":
    menu()
