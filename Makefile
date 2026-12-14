.PHONY: env up down logs health ps

env:
	@test -f .env || cp .env.example .env
	@echo "Created .env if it did not exist. Review its values."

up: env
	docker compose up -d --build

down:
	docker compose down

logs:
	docker compose logs -f --tail=100

ps:
	docker compose ps

health:
	@curl -fsS http://localhost:8000/health
	@echo
	@curl -fsS http://localhost:8001/health
	@echo
