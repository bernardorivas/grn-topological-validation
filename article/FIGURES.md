# Figures and the EMT network

[View all figures](#gallery) · [Matched results](../20_v3.ipynb)

From the repository root, use the [Python environment](../requirements.txt) to generate the five numerical PDFs in `runs/article/figures/` and check the AR and EMT diagrams against the archived models.

```sh
python -m article.figures
python -m article.diagrams
```

Figures 3 and 9 use the [matched four-method comparison](../data/comparison/). Figures 5–8 draw on earlier fits. The PDF file names below link to their plotting functions. The diagram checks compare the labeled AR graphs, the 13 signed EMT edges, and every nonzero rank and cover in the two EMT orders. The EMT calculation forms the reachability relation before restricting it to vertices with nonzero ranks.

| Article | File | Calculation |
| --- | --- | --- |
| Figure 1 | [toggle.tex](tikz/toggle.tex) | Switching trajectories for thresholds 4 and 6 |
| Figure 2 | [togglegraph.tex](tikz/togglegraph.tex) | Switching cells, nine parameter regions and their two Conley–Morse graphs |
| Figure 3 | [errors.pdf](figures.py#L114) | Parameter and trajectory errors for 160 AR fits, grouped by method |
| Figure 4 | [hill-toggle.tex](tikz/hill-toggle.tex) | Hill nullclines and Morse orders for exponents 2 and 6 |
| Figure 5 | [persistence.pdf](figures.py#L62) | Continuation of the ninth AR trajectory through time 110, checked with DOP853 and Radau |
| Figure 6 | [orders.tex](tikz/orders.tex) | AR regions 712 and 1492, including the vertex with zero ranks |
| Figure 7 | [nullclines.pdf](figures.py#L172) | AR nullclines and interval counts at the four threshold pairs |
| Table 5 | [emt-network.tex](tikz/emt-network.tex) | Signed interactions and the two threshold changes |
| Figure 8 | [emt-orders.tex](tikz/emt-orders.tex) | Induced orders for contrast 2 and a least-squares estimate with Snail1 hidden |
| Figure 9 | [markers.pdf](figures.py#L235) | Fitted and generating Snail1 cutoffs for the 48 EMT least-squares fits |
| Figure 10 | [readings.pdf](figures.py#L286) | Scaled Zeb1 from two initial states in the reference and contrast 2 models |

To compare the numerical PDFs byte for byte with the files used in the article, run `python -m article.figures --check-pdfs`. The reference files match with Python 3.12.13, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2, ContourPy 1.4.0 and fontTools 4.69.1. Other library or font versions can change the PDF bytes even when the numerical checks pass.

## TikZ diagrams

The [standalone driver](diagrams.tex) uses pdfLaTeX, TikZ and the `standalone` class. It writes `diagrams.pdf` and the matching `diagrams.synctex.gz` in `runs/article/figures/`. The six pages follow the order of the TeX sources in the table.

```sh
latexmk -pdf -synctex=1 -interaction=nonstopmode -halt-on-error -file-line-error -outdir=runs/article/figures article/diagrams.tex
```

## Gallery

These previews come from the five numerical PDFs and the six pages of the standalone diagram file. After both builds, `python -m article.previews` uses Poppler's `pdftoppm` to render new copies in `runs/article/figures/previews/`.

### Figure 1. Switching trajectories for thresholds 4 and 6

![Switching trajectories for thresholds 4 and 6](previews/toggle.png)

### Figure 2. Switching cells, nine parameter regions and their two Conley–Morse graphs

![Switching cells, nine parameter regions and their two Conley–Morse graphs](previews/togglegraph.png)

### Figure 3. Parameter and trajectory errors for 160 AR fits, grouped by method

![Parameter and trajectory errors for 160 AR fits, grouped by method](previews/errors.png)

### Figure 4. Hill nullclines and Morse orders for exponents 2 and 6

![Hill nullclines and Morse orders for exponents 2 and 6](previews/hill-toggle.png)

### Figure 5. Continuation of the ninth AR trajectory through time 110, checked with DOP853 and Radau

![Continuation of the ninth AR trajectory through time 110, checked with DOP853 and Radau](previews/persistence.png)

### Figure 6. AR regions 712 and 1492, including the vertex with zero ranks

![AR regions 712 and 1492, including the vertex with zero ranks](previews/orders.png)

### Figure 7. AR nullclines and interval counts at the four threshold pairs

![AR nullclines and interval counts at the four threshold pairs](previews/nullclines.png)

### Table 5. Signed interactions and the two threshold changes

![Signed interactions and the two threshold changes](previews/emt-network.png)

### Figure 8. Induced orders for contrast 2 and a least-squares estimate with Snail1 hidden

![Induced orders for contrast 2 and a least-squares estimate with Snail1 hidden](previews/emt-orders.png)

### Figure 9. Fitted and generating Snail1 cutoffs for the 48 EMT least-squares fits

![Fitted and generating Snail1 cutoffs for the 48 EMT least-squares fits](previews/markers.png)

### Figure 10. Scaled Zeb1 from two initial states in the reference and contrast 2 models

![Scaled Zeb1 from two initial states in the reference and contrast 2 models](previews/readings.png)
