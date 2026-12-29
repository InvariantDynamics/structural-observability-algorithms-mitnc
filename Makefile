.PHONY: test paired-generalization-v0.1 independent-provenance-v0.1 docs-formal docs-formal-v1 clean-docs

UV ?= uv
PYTHON_VERSION ?= 3.12
PYTHON ?= $(UV) run --locked --extra dev --python $(PYTHON_VERSION) python

test:
	$(PYTHON) -m pytest

paired-generalization-v0.1:
	PYTHONPATH=src $(PYTHON) -m structural_observability.cli run-paired-generalization-v0.1 --out artifacts/paired-shadow-suite.v0.1.json

independent-provenance-v0.1:
	PYTHONPATH=src $(PYTHON) -m structural_observability.cli run-independent-provenance-v0.1 --out artifacts/paired-shadow-pilot.v0.1.json

docs-formal:
	mkdir -p docs/formal/build
	tectonic --outdir docs/formal/build docs/formal/structural_observability.tex

docs-formal-v1:
	mkdir -p docs/formal/build
	tectonic --outdir docs/formal/build docs/formal/soa_geometry_realizations_and_compiler_v1_0.tex

clean-docs:
	rm -rf docs/formal/build
