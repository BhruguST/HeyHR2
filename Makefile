# All Python commands run inside the project venv (.venv) only.
# Isolated Compose project `heyhr-rc` (ports 5433/6380/5679/3010/3011) — zero conflict with original codered26 stack.
PY := .venv/Scripts/python.exe
COMPOSE := docker compose -p heyhr-rc
CONFIG ?= opt-hybrid-tier0

.PHONY: up up-all down init-dbs n8n-import ingest test test-unit test-guardrails eval eval-opt eval-full eval-ablations load-sim charts report issues-pdf api app cloud-app ui check-models

up:
	$(COMPOSE) up -d postgres redis

up-all:
	$(COMPOSE) up -d

down:
	$(COMPOSE) down

init-dbs:
	$(PY) scripts/init_local_dbs.py

n8n-import:
	$(COMPOSE) exec n8n n8n import:workflow --separate --input=/workflows
	$(COMPOSE) exec n8n sh -c 'n8n publish:workflow --id=NW1_APPROVAL_WORKFLOW || n8n update:workflow --id=NW1_APPROVAL_WORKFLOW --active=true'
	$(COMPOSE) exec n8n sh -c 'n8n publish:workflow --id=NW2_POLICY_SYNC_WORKFLOW || n8n update:workflow --id=NW2_POLICY_SYNC_WORKFLOW --active=true'
	$(COMPOSE) exec n8n sh -c 'n8n publish:workflow --id=NW3_ESCALATION_ALERTS_WORKFLOW || n8n update:workflow --id=NW3_ESCALATION_ALERTS_WORKFLOW --active=true'
	$(COMPOSE) restart n8n

ingest:
	$(PY) -m hrassist.ingest reimbursement

test-unit:
	$(PY) -m pytest tests/test_rules_and_slots.py -v

test-guardrails:
	$(PY) -m pytest tests/test_guardrails.py -v

test:
	$(PY) -m pytest tests/ -v

eval:
	$(PY) -m hrassist.eval_harness --config $(CONFIG)

eval-opt:
	$(PY) -m hrassist.eval_harness --config opt-5-router

eval-full:
	$(PY) -m hrassist.eval_harness --config opt-6-full

eval-ablations:
	$(PY) -m hrassist.run_ablations

load-sim:
	$(PY) -m hrassist.load_sim

charts:
	$(PY) -m hrassist.charts

report:
	$(PY) -m hrassist.report_gen

issues-pdf:
	$(PY) -m hrassist.issues_pdf

check-models:
	$(PY) -m hrassist.check_models

api:
	$(PY) -m uvicorn hrassist.api:app --reload --reload-dir src --port 8001

app:
	$(PY) -m uvicorn hrassist.api:app --reload --reload-dir src --host 0.0.0.0 --port 8001

cloud-app:
	$(PY) -m uvicorn hrassist.cloud_app:app --reload --reload-dir src --host 127.0.0.1 --port 8766

ui:
	$(PY) -m streamlit run src/hrassist/ui.py --server.port 8502
