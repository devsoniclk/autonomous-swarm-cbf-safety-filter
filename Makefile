.PHONY: test lint check

test:
	pytest --cov=autonomous_swarm_cbf --cov-report=term-missing --cov-fail-under=90

lint:
	ruff check .

check: lint test
