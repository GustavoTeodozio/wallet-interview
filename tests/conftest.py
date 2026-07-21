"""Top-level test configuration.

Intentionally free of any database/HTTP fixtures: unit tests under tests/unit
run with in-memory fakes and must not require infrastructure. The DB-backed
fixtures live in tests/integration/conftest.py so they only apply there.
"""
