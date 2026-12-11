# Manual Label Audit

- Examples manually audited: 50
- Label mismatches identified: 2
- Observed label-error rate: 4.00%

## Identified mismatches

1. Brian Jones's age at death: the answer "27 years old" is factually correct, but the original label is 1 and the manual label is 0.
2. The question about an elegant, organic, and rigorously logical game: the answer "Weiqi, also known as Go" is accepted as correct in the audit, but the original label is 1 and the manual label is 0.

## Interpretation

The observed mismatch rate is 4.00% in this 50-example audit. This is a sample-level result and should not be interpreted as the exact error rate for the entire dataset.

The mismatches suggest that automatic answer matching can incorrectly label valid answers as hallucinations. These cases should be considered when interpreting evaluation results.
