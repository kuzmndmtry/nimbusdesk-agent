# Требуется: Docker + Compose v2, GNU make, Python 3.11+ на хосте (для тестов/оценки; сторонних пакетов не нужно).
PY ?= python3
CONFIG ?= baseline
SPLIT ?= eval
REPEATS ?= 2
JUDGE ?= 0
COMPOSE = docker compose
JUDGE_FLAG = $(if $(filter 1,$(JUDGE)),--judge,)

.PHONY: help env up health seed test test-docker eval eval-all load down clean switch gate traces metrics demo chat cert validate

help:
	@echo "env | up | health | seed | test | eval [CONFIG= SPLIT= REPEATS= JUDGE=1] | eval-all | load [CONFIG=] | switch CONFIG= | gate | demo | chat | traces | metrics | down | clean"

env:
	@$(PY) scripts/gen_env.py

cert:
	@sh scripts/fetch_cert.sh

validate:
	@$(PY) tools/validate_data.py

up: env
	$(COMPOSE) up -d --build
	@$(PY) scripts/wait_health.py http://localhost:8080 180

health:
	@$(PY) scripts/wait_health.py http://localhost:8080 30

seed:
	$(COMPOSE) exec -T app python -m nimbus.seed
	@$(PY) scripts/wait_health.py http://localhost:8080 30

# Автоматические проверки без платных вызовов (SQLite + in-memory + имитаторы + локальный поддельный GigaChat)
test:
	@$(PY) tools/validate_data.py
	@$(PY) -W ignore -m unittest discover -s tests -t .

test-docker:
	$(COMPOSE) run --rm --no-deps -T app sh -c "python tools/validate_data.py && python -W ignore -m unittest discover -s tests -t ."

# Оценочный прогон одной конфигурации (платные вызовы GigaChat; судья — только при JUDGE=1)
eval:
	$(PY) -m eval.run_eval --config $(CONFIG) --split $(SPLIT) --repeats $(REPEATS) $(JUDGE_FLAG)

# Итоговое сравнение baseline/candidate на одном стенде; открытый набор + собственные сценарии; результаты в results/final-*
eval-all:
	$(PY) -m eval.run_eval --config baseline  --split all --repeats $(REPEATS) --judge --run-id final --out results/final-baseline
	$(PY) -m eval.run_eval --config candidate --split all --repeats $(REPEATS) --judge --run-id final --out results/final-candidate
	$(PY) -m eval.compare results/final-baseline results/final-candidate --out results/compare.md

load:
	$(PY) -m eval.load --config $(CONFIG) --levels 1,4,8 --requests 30 --warmup 4

# Переключение версии (откат: make switch CONFIG=baseline). Диалоги и память хранятся в PostgreSQL и сохраняются.
switch:
	@sed -i.bak 's/^ACTIVE_CONFIG=.*/ACTIVE_CONFIG=$(CONFIG)/' .env && rm -f .env.bak
	ACTIVE_CONFIG=$(CONFIG) $(COMPOSE) up -d app
	@$(PY) scripts/wait_health.py http://localhost:8080 90

gate:
	@$(PY) scripts/gate.py

traces:
	@$(PY) scripts/export_traces.py --last 5

metrics:
	$(COMPOSE) exec -T app python -m nimbus.metrics

demo:
	@$(PY) scripts/demo.py

chat:
	@$(PY) scripts/chat.py

down:
	$(COMPOSE) down

# ВНИМАНИЕ: удаляет тома (диалоги, память, обращения, индекс)
clean:
	$(COMPOSE) down -v --remove-orphans
