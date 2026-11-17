Soft Computing (Springer) version of the manuscript -- self-contained Overleaf project.

Overleaf (simplest, always compiles):
  Overleaf -> New Project -> Upload Project -> choose this zip.
  Menu -> Compiler: pdfLaTeX, Main document: main.tex -> Recompile.
  Without the publisher class the paper is typeset with article.cls in a Springer-like
  single-column layout; no extra file is needed.

Exact Springer layout (optional):
  Copy sn-jnl.cls and sn-basic.bst from Overleaf's official "Springer Nature LaTeX Template"
  into the project root and Recompile. main.tex detects the class and switches to it.

Files: main.tex, refs.bib, fig/ (vector PDF figures), generated/ (numbers and tables produced by
the analysis code -- do not edit by hand).
Fill in before submission: [University name], [City], [Country].
Supplementary tables are submitted separately (04_Supplementary_Information.docx).
