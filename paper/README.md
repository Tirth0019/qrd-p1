# Paper build

1. From the repo root, after 10_export.py:   python scripts/13_latex_tables.py
   (rebuilds every results table from outputs/ and copies the figures)
2. Compile:  cd paper; latexmk -pdf main.tex     (or pdflatex, bibtex, pdflatex x2)
3. Before submission: grep -rn "checkme\|pend{" paper/   must return nothing.

Red [check: ...] = a fact to confirm. Orange [pending: ...] = text waiting for the holdout.
Every reference in refs.bib was written from memory: check each against the published version.
