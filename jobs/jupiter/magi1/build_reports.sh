#!/bin/bash
# One-page experiment reports (pandoc + xelatex modules; fine on the login node).
#   sources:  docs/magi1/reports/NN_*.md (in git)
#   output:   one PDF per report in $MAGI1_OUTPUTS/reports (scratch), and docs/magi1/reports/all_reports.pdf
#             (every report, one per page; the only PDF in git)
# Usage: bash jobs/jupiter/magi1/build_reports.sh
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SRC="${REPO}/docs/magi1/reports"
OUT="${MAGI1_OUTPUTS:-/e/scratch/e-dev-2026d09-262/ig_work/magi1_outputs}/reports"
set +eu
module load Stages/2026 GCCcore/14.3.0 Pandoc/3.8.2.1 >/dev/null 2>&1
set -eu
export PATH="/e/software/default/stages/2026/software/texlive/20250308-GCCcore-14.3.0/bin/aarch64-linux:${PATH}"
export TMPDIR="${TMPDIR:-/e/scratch/e-dev-2026d09-262/ig_work/tmp}"  # /tmp on the login nodes fills up
mkdir -p "${OUT}"

to_pdf() {  # <md> <pdf>: prints the page count and any missing characters
    local tmp
    tmp=$(mktemp -d)
    pandoc "$1" -f markdown-implicit_figures -s -o "${tmp}/r.tex" --columns=1 \
        -V geometry:a4paper,margin=1.8cm -V fontsize=10pt -V pagestyle=empty \
        -V mainfont="LibertinusSerif" \
        -V mainfontoptions="Extension=.otf,UprightFont=*-Regular,BoldFont=*-Bold,ItalicFont=*-Italic,BoldItalicFont=*-BoldItalic" \
        -V monofont="DejaVu Sans Mono" -V monofontoptions="Scale=0.82" -V colorlinks=true -V linkcolor=blue \
        -V header-includes="\usepackage{graphicx}\graphicspath{{${SRC}/}}" \
        -V header-includes='\AtBeginDocument{\setkeys{Gin}{width=\linewidth,height=0.24\textheight,keepaspectratio}\providecommand*\pandocbounded[1]{}\renewcommand*\pandocbounded[1]{\par{\centering #1\par}}}' \
        -V header-includes='\usepackage{titlesec}\titlespacing*{\section}{0pt}{1.1ex}{0.5ex}\titlespacing*{\subsection}{0pt}{1ex}{0.4ex}\setlength{\parskip}{0.35em}'
    if ! (cd "${tmp}" && xelatex -interaction=nonstopmode r.tex >/dev/null 2>&1); then
        echo "$(basename "$1"): xelatex failed, see ${tmp}/r.log"
        return
    fi
    cp "${tmp}/r.pdf" "$2"
    echo "$(basename "$2"): $(grep -o 'Output written on r.pdf ([0-9]* page' "${tmp}/r.log" | grep -o '[0-9]* page')"
    grep -h "Missing character" "${tmp}/r.log" | sort -u | head -3 || true
    rm -rf "${tmp}"
}

cd "${SRC}"
# A report may end with a section for us only (paths on Jupiter), from a "<!-- Jupiter only" line on: not in the PDFs.
local_md=$(mktemp -d)
for md in [0-9][0-9]_*.md; do
    sed '/^<!-- Jupiter only/,$d' "${md}" > "${local_md}/${md}"
    to_pdf "${local_md}/${md}" "${OUT}/${md%.md}.pdf"
done
for md in [0-9][0-9]_*.md; do cat "${local_md}/${md}"; printf '\n\n\\newpage\n\n'; done > "${local_md}/all_reports.md"
to_pdf "${local_md}/all_reports.md" "${SRC}/all_reports.pdf"
rm -rf "${local_md}"
echo "per-report PDFs: ${OUT}"
