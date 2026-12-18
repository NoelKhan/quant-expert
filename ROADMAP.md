# Roadmap

v1 (this release): eleven Python modules and one C++ module, each with known-answer tests that
run offline in CI on Python 3.10 and 3.12.

## v2 ideas

- Test the parts v1 only smoke-tests: Kalman filter and dynamic linear model, EGARCH, Johansen,
  Black-Litterman, the random forest, crypto funding and liquidation helpers, Fama-French and
  PCA factor models.
- Replace the approximate MacKinnon p-values in the ADF test with the response-surface table.
- Vectorise the GARCH likelihood (the Python loop makes fitting slow).
- Backtester: short selling, stop-loss and take-profit handling (fields exist, not enforced),
  multiple symbols.
- C++: a benchmark target and a CMake CI job; an MPMC queue.
- Notebooks that walk through each module.
- Modules in other languages (Rust, Julia, R, Haskell) were drafted but are not part of v1:
  they had no toolchain or tests. They may return once each has CI.
- Module READMEs: some project-structure trees still show a per-module `tests/` folder; tests live in the top-level `tests/`.
