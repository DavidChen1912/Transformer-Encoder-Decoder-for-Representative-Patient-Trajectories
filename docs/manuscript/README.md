# Manuscript sources

- `manuscript.md`: English article text, equation source, figure placements and captions.
- `build_charts.py`: generates the standalone manuscript figures in `../charts/`.
- `build_manuscript.py`: generates `../ot_transformer_manuscript.pdf`.
- `verify_pdf.py`: page rendering, geometry checks and independent numerical checks.
- `figures/` and `qa/`: generated equations, placement copies, and review previews. These directories are recreated by the scripts and excluded from Git.

The PDF uses embedded STIX General text fonts and vector STIX mathematics. The standalone figures cover the study overview, architecture and training routes, cohort gradient accumulation, and the edge-budget evaluation. The builder embeds those figures alongside the existing illustrations cited in the manuscript. Conceptual figures remain labeled as illustrations.

Run from the repository root in the Ubuntu environment:

```bash
python3 docs/manuscript/build_charts.py
python3 docs/manuscript/build_manuscript.py
python3 docs/manuscript/verify_pdf.py
```

Python dependencies: reportlab, matplotlib, pillow, pdfrw, pymupdf and numpy. The builder uses Matplotlib's bundled STIX fonts and the system DejaVu Sans font for pagination. A temporary dependency path is appended when available; normal installed packages take precedence.

The Results section is reserved for empirical results. Illustrative coverage values are hypothetical.

Typography and placement conventions: display equations use a fixed 11.5 pt STIX type size without automatic downscaling. Running-text mathematics uses explicit `$...$` notation and baseline-aligned 600 dpi STIX glyphs at the surrounding text size (10.5 pt in prose; 8 pt in tables). Backticks distinguish code/data identifiers from mathematical variables. Existing PNG illustrations are cropped only at blank outer margins and placed at figure-specific sizes; original chart files remain unchanged. Tables stay intact, and headings remain with the following content.

