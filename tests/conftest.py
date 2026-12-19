"""Shared test setup: no LangSmith traces and no local overrides from .env.

config.py loads .env, which may turn tracing on or change the threshold and
top-k. Tests must behave the same on every machine and in CI, so .env is not
read during tests and these settings are fixed here, before any test module
imports config.
"""

import os

import dotenv

dotenv.load_dotenv = lambda *args, **kwargs: False  # config.py then skips .env

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
for name in ("CONFIDENCE_THRESHOLD", "TOP_K"):
    os.environ.pop(name, None)
