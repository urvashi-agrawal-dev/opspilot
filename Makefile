.PHONY: install run test eval eval-offline docker
install:      ; pip install -r requirements-dev.txt
run:          ; uvicorn app.api.main:api --reload
test:         ; pytest -q
eval:         ; python -m eval.run_retrieval_eval && python -m eval.run_agent_eval
eval-offline: ; python -m eval.run_retrieval_eval --embedder lsa && LLM_PROVIDER=offline EMBEDDER=lsa python -m eval.run_agent_eval
docker:       ; docker compose up --build
