#!/usr/bin/env python
"""Generate the synthetic training-data replica (thin wrapper around tatc.synthetic).

Usage: uv run scripts/make_synthetic.py [--n-dates 60] [--n-stocks 50] [--seed 7]
"""

from tatc.synthetic import main

if __name__ == "__main__":
    main()
