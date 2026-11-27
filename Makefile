# Makefile for model - compiles mod files for use by NEURON
# first rev: (SL: created)

# make rules

.PHONY: all clean check-manifest lint modl test

all: modl

clean :
	rm -rf cortical_sim/mod/x86_64
	rm -rf cortical_sim/mod/arm64

check-manifest:
	check-manifest

format-check:
	@if command -v ruff > /dev/null; then \
		echo "Running check of ruff format"; \
		ruff format cortical_sim --check; \
	else \
		echo "ruff not found, please install it!"; \
		exit 1; \
	fi;

format-overwrite:
	@if command -v ruff > /dev/null; then \
		echo "Running ruff format, this will likely change some code!"; \
		ruff format cortical_sim; \
	else \
		echo "ruff not found, please install it!"; \
		exit 1; \
	fi;

lint:
	@if command -v ruff > /dev/null; then \
		echo "Running ruff check"; \
		ruff check cortical_sim; \
	else \
		echo "ruff not found, please install it!"; \
		exit 1; \
	fi;

modl:
	cd cortical_sim/mod/ && nrnivmodl

regenerate-network:
	python ./dev_scripts/regenerate_base_network.py

regenerate-duecker-test-data:
	python ./cortical_sim/tests/script_duecker_simulate_save.py

spell:
	@if command -v codespell > /dev/null; then \
		echo "Running codespell"; \
		codespell; \
	else \
		echo "codespell not found, please install it!"; \
		exit 1; \
	fi;

test: format-check lint spell
	pytest ./cortical_sim/tests/ -m "not uses_mpi" -n auto --cov=cortical_sim --cov-report=xml
	pytest ./cortical_sim/tests/ -m "uses_mpi" --cov=cortical_sim --cov-report=xml --cov-append
