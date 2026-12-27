"""Modular book replay (exploratory extension; see docs/exploratory.md).

Pipeline: book data -> orders -> policy -> latency and fill simulation -> order log -> evaluation.

    book       DayBook: one contract-day on the observation and fill clocks
    orders     the fixed batch of orders (windows) and the two samples S0 / S1
    policies   SEND / WAIT rules; see only the book published by the decision time
    execution  latency and fill models; the only place fills are computed
    engine     drives a policy step by step and hands its stopping steps to execution
    orderlog   one row per order, policy and configuration
    evaluate   savings, daily statistics and inference, computed from the log only

The frozen study code in xexec/ is imported, never edited.
"""
