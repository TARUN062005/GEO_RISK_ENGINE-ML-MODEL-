# Trust review

Baseline at 7cb627c on clean main. 42 Python tests passed. Provider freshness, MongoDB and Docker networking require integration checks.

Commands run across both repositories: npm --prefix server test, npm --prefix client run lint, npm --prefix client run build, .venv/Scripts/python -m pytest -q.
