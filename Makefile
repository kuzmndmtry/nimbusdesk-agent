
.PHONY: env up down logs health ps seed test eval load release-check clean trace trace-lost-write

CONFIG ?= baseline
CONCURRENCY ?= 4
COUNT ?= 10
URL ?= http://localhost:8000
DOMAIN_URL ?= http://localhost:8001

# Подготовка .env
env:
	@test -f .env || cp .env.example .env
	@echo "Check .env before starting services."

# Запуск стенда с выбранной конфигурацией
up: env
	RETRIEVAL_MODE=$(CONFIG) docker compose up -d --build
	@echo "Waiting for agent API..."
	@i=0; until curl -fsS $(URL)/health >/dev/null; do \
		i=$$((i+1)); \
		if [ $$i -ge 60 ]; then echo "Agent API did not become ready"; exit 1; fi; \
		sleep 2; \
	done
	@echo "Agent API is ready."

# Остановка без удаления данных
down:
	docker compose down

# Логи и состояние контейнеров
logs:
	docker compose logs -f --tail=100

ps:
	docker compose ps

# Проверка PostgreSQL и HTTP API
health:
	@docker compose exec -T db pg_isready -U "$${POSTGRES_USER:-nimbus}" -d "$${POSTGRES_DB:-nimbusdesk}"
	@curl -fsS $(DOMAIN_URL)/health
	@echo
	@curl -fsS $(URL)/health
	@echo

# Повторная загрузка данных и индексация
seed: up
	docker compose exec -T agent python -m nimbus.seed

# Автоматические тесты
test: up
	set -a; . ./.env; set +a; \
	export DATABASE_URL="postgresql://$${POSTGRES_USER:-nimbus}:$${POSTGRES_PASSWORD}@localhost:5432/$${POSTGRES_DB:-nimbusdesk}"; \
	python -m pytest -q

# Оценка 12 сценариев на выбранной конфигурации
eval: up
	set -a; . ./.env; set +a; \
	python -m nimbus.evaluate --url $(URL) --mode $(CONFIG)

# Нагрузочный тест: 10 запросов по умолчанию
load: up
	@if [ "$(CONCURRENCY)" != "1" ] && [ "$(CONCURRENCY)" != "4" ]; then \
		echo "CONCURRENCY must be 1 or 4"; exit 1; \
	fi
	set -a; . ./.env; set +a; \
	python -m nimbus.load_test --url $(URL) --concurrency $(CONCURRENCY) --count $(COUNT)

# Проверки перед сдачей
release-check: test

# Сохранение обычной трассы RAG
trace: up
	set -a; . ./.env; set +a; \
	python -m nimbus.capture_trace

# Проверка идемпотентного повтора обращения
trace-lost-write: up
	set -a; . ./.env; set +a; \
	python -m nimbus.capture_lost_write_trace

# Удаление контейнеров и ВСЕХ данных PostgreSQL
clean:
	docker compose down -v
