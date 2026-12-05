PY := .venv/bin/python

.PHONY: data notebook pdf papers all course test
data:
	$(PY) src/payments_gen.py --out data/payments.csv
notebook:
	$(PY) scripts/build_notebook.py
	cd notebooks && ../.venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3000 isolation_forest_payments.ipynb
pdf: whitepaper.pdf
whitepaper.pdf: whitepaper.md figures/*.png
	pandoc whitepaper.md -o whitepaper.pdf --pdf-engine=xelatex --toc \
	  -V geometry:margin=2.2cm -V mainfont="DejaVu Serif" -V monofont="DejaVu Sans Mono" \
	  -V fontsize=10pt -V colorlinks=true -V linkcolor=blue -V toccolor=black \
	  -V header-includes='\usepackage{float}\floatplacement{figure}{H}'
papers:
	./scripts/download_papers.sh
all: notebook pdf
course:
	$(PY) scripts/build_course.py
	for nb in course/notebooks/m*.ipynb; do \
	  .venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 $$nb || exit 1; \
	done
test:
	$(PY) tests/test_course.py
