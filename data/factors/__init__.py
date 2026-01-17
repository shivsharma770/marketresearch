"""
External factor ingestion pipeline.

Design goals:
- Free/low-cost sources only
- Aggressive local caching + TTL to avoid rate limits
- Batch downloads where possible (yfinance multi-ticker)
- Never crash training due to transient network/API failures (fallback to cache / safe defaults)
"""


