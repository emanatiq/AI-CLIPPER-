VIDEO ?= sample.mp4

install:
	pip install -r requirements.txt

test:
	python -m pytest -q

run:
	python clip.py $(VIDEO) --method llm --n 5

run-heuristic:
	python clip.py $(VIDEO) --method heuristic --n 5

ui:
	python app.py

eval:
	python -m eval.evaluate --videos-dir videos --labels eval/labels.json --n 5
