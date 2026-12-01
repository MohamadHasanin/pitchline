.PHONY: install lint test ingest silver actions gold pipeline clean

install:
	uv sync
	uv run pre-commit install

lint:
	uv run pre-commit run --all-files

test:
	uv run pytest

ingest:
	uv run python -m pitchline.ingest.statsbomb

silver:
	uv run python -m pitchline.adapters.statsbomb

actions:
	uv run python -m pitchline.metrics.actions

gold:
	uv run python -m pitchline.gold.run

pipeline: ingest silver actions gold

clean:
	rm -rf data/silver data/gold
