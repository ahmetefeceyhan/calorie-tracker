# Sık kullanılan komutlar. Windows'ta Make yoksa her hedefin altındaki komutları elle çalıştırın.
.PHONY: help setup contracts test test-ml test-app lint format

help:
	@echo "make setup      Python venv + Flutter paketleri"
	@echo "make contracts  contracts/ → app/assets/contracts/ kopyala"
	@echo "make test       tüm testler (Python + Dart) — PR açmadan önce"
	@echo "make lint       CI'daki tüm kontroller"
	@echo "make format     kodu biçimlendir (ruff + dart format)"

setup:
	cd ml && python3.11 -m venv .venv && .venv/bin/pip install -e ".[dev]"
	cd app && flutter pub get

contracts:
	scripts/sync_contracts.sh

test: test-ml test-app

test-ml:
	cd ml && .venv/bin/pytest

test-app:
	cd app && flutter test

lint:
	scripts/sync_contracts.sh --check
	cd ml && .venv/bin/ruff check src tests && .venv/bin/ruff format --check src tests
	cd app && dart format --output=none --set-exit-if-changed lib test && flutter analyze

format:
	cd ml && .venv/bin/ruff format src tests && .venv/bin/ruff check --fix src tests
	cd app && dart format lib test
