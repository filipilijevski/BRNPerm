# Scripts

Put data download, preprocessing, and figure generation scripts here.

Examples:
- parse files into a compact binary
- compute Figure-like histograms of correlation distributions
- compare pooled vs pair-specific permutation nulls

## Included

### public_matrix_demo.py

End-to-end Pearson permutation + pooled-null FDR demo on a user-provided matrix.

It can:
- load a local matrix (TSV/CSV; optionally .gz) or download a matrix by URL
- aggregate sample columns into group means using a metadata mapping file
- run pooled-null permutation calibration and print an FDR curve
- print top edges by observed statistic
- optionally compute pair-specific permutation p-values for the printed edges

Example (local TSV + metadata):

  python scripts/public_matrix_demo.py \
    --matrix data/expression.tsv \
    --metadata data/sample_to_group.tsv \
    --sample-col sample \
    --group-col group \
    --transform log1p \
    --tail one-sided \
    --K 200 \
    --max-entities 500 \
    --max-edges 200000 \
    --top-edges 25

If matrix columns are already groups (no metadata needed):

  python scripts/public_matrix_demo.py \
    --matrix data/group_means.tsv \
    --already-grouped \
    --tail two-sided \
    --K 500 \
    --top-edges 25


Concrete Example (using Agilent Array Data):

  python scripts/public_matrix_demo.py \
  --matrix "https://tcga-xena-hub.s3.us-east-1.amazonaws.com/download/TCGA.COADREAD.sampleMap%2FAgilentG4502A_07_3.gz" \
  --already-grouped \
  --tail two-sided \
  --K 50 \
  --max-entities 300 \
  --max-edges 0 \
  --top-edges 25 \
  --timing \
  --plot-fdr 


