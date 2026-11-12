# Shortcuts for long commands. `make help` lists them.

GIG ?= pannenhuis-2026-11
# Same value as crowd_conductor/sync.py PRODUCTION_WEB_URL and crowd/web/scripts/deployment.mjs — keep in step.
CROWD_WEB_URL ?= https://wzrd-crowd.vercel.app
CROWD_TOKEN = $$(grep '^CROWD_CONDUCTOR_TOKEN=' ../web/.env.local | cut -d= -f2- | tr -d '"')

.PHONY: help crowd

help:
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | sed 's/:.*## /\t/'

crowd: ## Crowd Conductor for the gig $(GIG) (projects/<show>/gigs/<slug>/, else crowd/gigs/<slug>/; make crowd GIG=<slug>); opens the Console at http://127.0.0.1:8790
	cd crowd/conductor && CROWD_WEB_URL=$(CROWD_WEB_URL) CROWD_CONDUCTOR_TOKEN="$(CROWD_TOKEN)" uv run crowd conduct $(GIG) --open
