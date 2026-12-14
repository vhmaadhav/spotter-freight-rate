.PHONY: setup train train-gpu predict score figures report slides test all

setup:
	uv sync

train:
	uv run python -m spotter_freight.train

train-gpu:
	modal run scripts/modal_gpu_run.py

predict:
	uv run python -m spotter_freight.predict

score:
	uv run python score.py \
		--predictions validation_predictions.csv \
		--december-predictions data/december_chart_inputs.csv

figures:
	uv run python reports/make_figures.py

report: figures
	cd reports/latex && tectonic -X compile report.tex --outdir . && cp report.pdf ../spotter_freight_report.pdf

slides: figures
	cd slides && npm install --silent && node build_slides.js

test:
	uv run pytest -q

all: train predict score report test
