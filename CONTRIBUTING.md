# Contributing to GARRO v2

Thank you for your interest in contributing to **GARRO**! We welcome contributions across networking topologies, real-world telemetry trace adapters, Safe DRL algorithms, and Linux/WSL2 SDN testbed integrations.

## Development Setup

```bash
git clone https://github.com/DanielAgbeni/GARRO.git
cd GARRO
uv venv --python 3.12 .venv
# Activate virtual environment
uv pip install -e ".[dev,docs]"
```

## Engineering Standards

1. **Test-Driven Development (80%+ Coverage Gate):** Write or update tests under `tests/` first and run:
   ```bash
   pytest --cov=garro --cov-fail-under=80
   ```
2. **Immutability & Schema Validation:** Use `frozen=True` Pydantic models or `@dataclass(frozen=True)` for configurations, topology specifications, and decision records. Validate all external CSV/JSON/API inputs at system boundaries.
3. **Linting & Documentation Gate:**
   ```bash
   ruff check src tests
   mkdocs build --strict
   ```
4. **Conventional Commits:** Prefix commit messages with `feat:`, `fix:`, `docs:`, `test:`, `refactor:`, or `perf:`.
