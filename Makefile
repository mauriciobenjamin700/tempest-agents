# tempest-agents — developer & release automation.
#
# Run `make` (or `make help`) to see every target. Mirrors the
# tempest-fastapi-sdk Makefile, trimmed to what this package needs: there is
# no CI (nothing here depends on GitHub Actions), so `make release` is the
# only place the suite runs before a tag.

PACKAGE := tempest_agents
PYTHON_VERSION := 3.12

.DEFAULT_GOAL := help
.PHONY: help install lint fix fmt fmt-check type test check build smoke audit version release publish docs-build docs-serve docs-deploy clean

help: ## List available targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

## ---------- setup ----------

install: ## Sync dependencies with every extra and the docs group
	uv sync --all-extras --group docs

## ---------- code quality ----------

lint: ## Run ruff lint
	uv run ruff check .

fix: ## Apply every ruff autofix + format
	uv run ruff check --fix .
	uv run ruff format .

fmt: ## Auto-format with ruff
	uv run ruff format .

fmt-check: ## Verify formatting without modifying files
	uv run ruff format --check .

type: ## Run mypy in strict mode
	uv run mypy $(PACKAGE)

# `-n auto` comes from [tool.pytest.ini_options].
test: ## Run pytest in parallel
	uv run pytest -p no:cacheprovider

check: lint fmt-check type test ## Run every gate (lint + format check + mypy + tests)

## ---------- supply chain ----------

# Audits the committed resolution (`--locked`) with every extra, the same
# way tempest-fastapi-sdk does. `--strict` fails when a package cannot be
# audited, so a lookup failure never reads as "no advisories".
# Advisories without a fixed release, ignored with the same reasons as
# tempest-fastapi-sdk's Makefile (copied below):
#
# chromadb 1.5.9 (newest on PyPI on 2026-10-09; no fixed version exists).
#   All four target the Chroma *server* -- its HTTP collection endpoints and
#   SimpleRBACAuthorizationProvider. The SDK only opens the embedded
#   PersistentClient / EphemeralClient (genai/rag/chroma.py) and never
#   starts or exposes that server.
#   PYSEC-2026-311, PYSEC-2026-3813, PYSEC-2026-3814, PYSEC-2026-3815
#
# orjson 3.13.0 (newest on PyPI on 2026-12-18; no fixed version exists).
#   Memory-safety and key-collision bugs in orjson.loads()/dumps(). The SDK
#   never imports orjson: it reaches the lock only through chromadb, under
#   the [genai-chroma] extra (here [chroma]; `uv tree --invert --package orjson`), and the
#   wheel pins nothing, so a consumer resolves whatever orjson PyPI serves
#   either way. Drop these IDs as soon as a fixed orjson is published.
#   PYSEC-2026-4403, PYSEC-2026-4404, PYSEC-2026-4405, PYSEC-2026-4406
#
# pillow 13.0.0 (newest on PyPI on 2026-12-22; no fixed version exists).
#   INT32_MIN divided by -1 in ImageMath's integer divide/modulo raises SIGFPE.
#   tempest_agents never calls ImageMath (`grep -rn ImageMath tempest_agents`
#   finds nothing), and the wheel pins nothing, so a consumer resolves whatever
#   pillow PyPI serves either way. Drop this ID as soon as a fixed pillow ships.
#   CVE-2026-137940 (GHSA-rr9w-vmjp-9cg9)
PIP_AUDIT_VERSION := 2.10.1
AUDIT_IGNORE := \
	PYSEC-2026-311 PYSEC-2026-3813 PYSEC-2026-3814 PYSEC-2026-3815 \
	PYSEC-2026-4403 PYSEC-2026-4404 PYSEC-2026-4405 PYSEC-2026-4406 \
	CVE-2026-137940
AUDIT_ARGS ?=

audit: ## Fail on any known advisory in the locked resolution (all extras, pip-audit)
	@req=$$(mktemp) && \
		uv export --locked --quiet --all-extras --no-dev --no-hashes --no-emit-project \
			--format requirements-txt -o "$$req" && \
		uvx pip-audit@$(PIP_AUDIT_VERSION) -r "$$req" --disable-pip --no-deps --strict \
			--progress-spinner off $(foreach id,$(AUDIT_IGNORE),--ignore-vuln $(id)) $(AUDIT_ARGS); \
		status=$$?; rm -f "$$req"; exit $$status

## ---------- packaging ----------

build: ## Build sdist + wheel into dist/
	rm -rf dist
	uv build

smoke: build ## Install the built wheel in a clean venv (no extra) and import every subpackage with the frameworks refused
	@rm -rf /tmp/$(PACKAGE)-smoke
	uv venv --quiet --python $(PYTHON_VERSION) /tmp/$(PACKAGE)-smoke
	uv pip install --python /tmp/$(PACKAGE)-smoke/bin/python --quiet "$$(ls dist/*.whl)"
	/tmp/$(PACKAGE)-smoke/bin/python -I -c "import asyncio, importlib.util, sys; \
		import $(PACKAGE) as m; \
		from $(PACKAGE).agents import Agent, AgentTool, InMemoryFactStore; \
		from $(PACKAGE).agents.testing import ScriptedBackend, replies; \
		from $(PACKAGE).genai import AIChatPipeline, OllamaGenerator, OpenAICompatGenerator, AnthropicGenerator; \
		from $(PACKAGE).genai.rag import InMemoryVectorStore, Retriever, chunk_text, VectorStore, ChatMemoryStore; \
		from $(PACKAGE).genai.audio import SpeechToText, TextToSpeech; \
		from $(PACKAGE).errors import ErrorKindEnum, InvalidInputError, make_error; \
		assert not {'fastapi', 'starlette', 'sqlalchemy', 'alembic'} & {n.split('.')[0] for n in sys.modules}, 'framework imported'; \
		assert all(importlib.util.find_spec(n) is None for n in ('fastapi', 'starlette', 'sqlalchemy', 'alembic', 'torch')), 'heavy dependency in the base install'; \
		assert isinstance(make_error(ErrorKindEnum.INVALID_INPUT, 'x'), InvalidInputError); \
		run = asyncio.run(Agent(ScriptedBackend([replies('done')])).run('go')); \
		assert run.output == 'done', run.output; \
		print('Smoke OK (base) · version =', m.__version__)"
	@rm -rf /tmp/$(PACKAGE)-smoke

version: ## Print the version recorded in pyproject.toml and __init__.py
	@printf "pyproject.toml: "
	@grep -E '^version =' pyproject.toml | head -1
	@printf "__init__.py:    "
	@grep -E "^__version__" $(PACKAGE)/__init__.py | head -1

## ---------- release ----------

# Same flow as tempest-fastapi-sdk: refuse a dirty tree and a CHANGELOG
# without the entry, bump both version files, run every gate, stage uv.lock
# (the bump invalidates it and `uv run` re-locks it), commit and tag.
release: ## Bump versions, run every gate, commit and tag. Usage: make release VERSION=0.2.0 SUBJECT="assunto"
	@test -n "$(VERSION)" || (echo 'Usage: make release VERSION=0.2.0 SUBJECT="assunto"'; exit 1)
	@if [ -n "$$(git status --porcelain)" ]; then \
		echo "Working tree dirty. Commit or stash first."; exit 1; \
	fi
	@grep -q '^## \[$(VERSION)\]' CHANGELOG.md || \
		(echo "CHANGELOG.md has no '## [$(VERSION)]' entry. Write it before releasing."; exit 1)
	@echo "Bumping pyproject.toml and $(PACKAGE)/__init__.py to $(VERSION)"
	sed -i -E 's/^version = "[^"]+"/version = "$(VERSION)"/' pyproject.toml
	sed -i -E 's/^__version__: str = "[^"]+"/__version__: str = "$(VERSION)"/' $(PACKAGE)/__init__.py
	$(MAKE) check
	$(MAKE) audit
	$(MAKE) docs-build
	$(MAKE) smoke
	git add pyproject.toml $(PACKAGE)/__init__.py uv.lock
	@if [ -n "$(SUBJECT)" ]; then \
		git commit -m "feat: v$(VERSION) — $(SUBJECT)"; \
	else \
		echo "No SUBJECT given; using the generic message."; \
		git commit -m "chore: release v$(VERSION)"; \
	fi
	git tag "v$(VERSION)"
	@echo
	@echo "Ready to push. Review with \`git show v$(VERSION)\` then:"
	@echo "    git push origin main"
	@echo "    git push origin v$(VERSION)"
	@echo "    make publish VERSION=$(VERSION)"
	@echo "    make docs-deploy"

# Run from a clean checkout of the pushed tag. The PyPI token (scoped to
# tempest-agents) is typed at the prompt or piped on stdin, never exported:
# the checks run third-party code the lock does not bind (pip-audit, the
# build backend, twine), so the script refuses to start with
# `UV_PUBLISH_TOKEN` in its environment and hands the token to the
# `uv publish` child alone. DRY_RUN=1 runs every check and the build, skips
# the upload and the GitHub Release, asks for no token, and reports a tag not
# yet on origin instead of refusing.
publish: ## Check, build, upload to PyPI and create the GitHub Release. Usage: make publish VERSION=0.2.0 [DRY_RUN=1]
	@test -n "$(VERSION)" || (echo 'Usage: make publish VERSION=0.2.0 [DRY_RUN=1]'; exit 1)
	uv run --no-project python scripts/publish.py --version $(VERSION) $(if $(DRY_RUN),--dry-run)

## ---------- docs ----------

docs-serve: ## Serve mkdocs with live reload at http://127.0.0.1:8000
	uv run --group docs mkdocs serve

docs-build: ## Build the static docs site into ./site/ (strict — fails on warnings)
	uv run --group docs mkdocs build --strict

# Builds once (strict, both locales) and pushes that directory to gh-pages,
# which Pages serves as "Deploy from a branch". DRY_RUN=1 skips the push.
docs-deploy: ## Build the docs (strict) and push the site to gh-pages. Usage: make docs-deploy [DRY_RUN=1]
	uv run --no-project python scripts/deploy_docs.py $(if $(DRY_RUN),--dry-run)

## ---------- housekeeping ----------

clean: ## Remove caches, build artifacts and the built site
	rm -rf dist build *.egg-info site
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
