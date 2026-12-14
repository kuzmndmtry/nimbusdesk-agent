# NimbusDesk — этап 1: инфраструктурный каркас

Этот комплект добавляет минимальную инфраструктуру, не заменяя исходные `data/`,
`tools/`, `ASSIGNMENT.md`, `README.md` и `reports/REPORT_TEMPLATE.md`.

## Состав

- PostgreSQL 16 с расширением pgvector;
- отдельный HTTP-сервис предметной области;
- отдельный Agent API;
- Ollama остаётся на macOS и доступна контейнерам через `host.docker.internal`.

## Установка в существующий каталог проекта

Распакуйте архив в отдельный временный каталог и перенесите файлы/каталоги
в корень существующего `nimbusdesk-agent`. Не удаляйте существующие `data/`,
`tools/`, `ASSIGNMENT.md` и `README.md`.

Создайте `.env`:

```bash
cp .env.example .env
```

Замените `POSTGRES_PASSWORD` на локальный случайный пароль.

Запуск:

```bash
docker compose up -d --build
docker compose ps
curl -i http://localhost:8000/health
curl -i http://localhost:8001/health
```

Ожидаемый ответ Agent `/health`: `status=ok`, `database=ok`,
`llm.status=ok`, `embedder.status=ok`.

Остановка без удаления данных:

```bash
docker compose down
```

Не используйте `docker compose down -v`, если хотите сохранить данные PostgreSQL.

## Важно

Это только инфраструктурный каркас первого этапа. Он ещё не реализует требования
к RAG, инструментам, авторизации, памяти, SSE, тикетам, трассировке и evaluation.
Они будут добавляться отдельными проверяемыми этапами.
