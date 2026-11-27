# Member 2 validation and test report

**Run date:** 2026-11-28  
**Result:** PASS

## Automated checks

Command: `python -m unittest discover -s tests -v`

- 18 tests ran.
- 18 passed.
- 0 failed.
- 0 skipped.
- Checks covered valid and invalid file rules, automatic source detection, conflicting manual-source rejection, legacy source correction, feature mapping against the available Kaggle and UCI datasets, duplicate handling, row-wise integration, original and binary target policies, leakage-safe preprocessing, dataset profiling, and label-free numeric unsupervised preparation outputs.

The test run used the bundled Python runtime and the project-local runtime package directory. Temporary test files were written under the project workspace.

## Frontend syntax check

Command: `node --check static/app.js`

Result: PASS. The browser script parsed without syntax errors.

## Data rebuild check

Command: `python scripts/prepare_member2_deliverables.py`

Result: PASS. The script regenerated the preserve-label export, separate binary export, two source-specific unsupervised matrices, source-versus-integrated comparison, report, and checksum manifest.

## Data consistency checks

- Kaggle: 10,000 rows, 19 original columns, 2,011 missing cells, 0 exact duplicate rows. Target counts: 7,646 retained and 2,354 dropout.
- UCI: 4,424 rows, 37 original columns, 0 missing cells, 0 exact duplicate rows. Target counts: 2,209 Graduate, 1,421 Dropout, and 794 Enrolled.
- Preserved-label integration: 14,424 rows. The UCI three-class labels remain intact.
- Separate binary integration: UCI Enrolled remains unresolved/null (794 rows); those cases are not relabeled as graduates.
- Source features are harmonized using the declared mapping and then concatenated row-wise. No student records are joined by row number.
- Duplicate policy for the generated deliverables is `keep and report`. The UI offers an explicit option to remove exact duplicates within each source.
