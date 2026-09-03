#!/bin/bash
# compile.sh — Compile TRB paper with xelatex
# Run from the project root directory.

export PATH="/usr/local/texlive/2024basic/bin/universal-darwin:$PATH"
export PATH="/Library/TeX/texbin:$PATH"

echo "Checking for xelatex..."
which xelatex || { echo "ERROR: xelatex not found. Install BasicTeX first."; exit 1; }

# Install missing packages if needed
echo "Ensuring required packages are installed..."
sudo tlmgr update --self 2>/dev/null || true
sudo tlmgr install fontspec amsmath booktabs graphicx lineno setspace \
     hyperref caption natbib parskip microtype 2>/dev/null || true

echo "Compiling (pass 1)..."
xelatex -interaction=nonstopmode TRB2027_Circuity_Speed_Penalty.tex

echo "Compiling (pass 2 — cross-references)..."
xelatex -interaction=nonstopmode TRB2027_Circuity_Speed_Penalty.tex

echo ""
echo "Done. Output: TRB2027_Circuity_Speed_Penalty.pdf"
ls -lh TRB2027_Circuity_Speed_Penalty.pdf 2>/dev/null || echo "PDF not found — check log above."
