# Model card: risky-commit-classifier
_Generated 2026-12-15 01:31 UTC by `src/model_card.py`._

## Intended use
Scores each commit/pull request for the risk of introducing a bug, so CI/CD can route risky changes to extra review or testing before merge. It supports reviewers; it must not block merges on its own or be used to rate individual developers.

## Current champion
- Model: `iter3_gradient_boosting_tuned+retrain_2018` (MLflow run `e5ae94e1834a40a082c564b2bc3a6554`, registry version 2)
- Decision rule: global threshold 0.74 with per-project thresholds
- Promoted: 2026-12-15T01:31:26+00:00 - automatic retrain: data drift (3 features PSI>0.2, prediction PSI 0.042); PR-AUC dropped 0.050
- Evaluated on `batch_2018`: PR-AUC 0.7922, ROC-AUC 0.8748, recall 0.763, precision 0.5395, F1 0.6321

## Data and lineage
- Source: ApacheJIT (Keshavarz & Nagappan, MSR 2022), CC BY 4.0, versioned with DVC.
- Validation: 106,674 rows in, 1,314 year fixes, 11,964 apache/hadoop rows excluded (unreliable labels), 94,710 rows out.
- Time-based splits:
  - train: 61,026 rows, years 2003-2015, bug rate 31.8%
  - valid: 9,116 rows, years 2016-2016, bug rate 33.9%
  - test: 8,759 rows, years 2017-2017, bug rate 31.9%
  - batch_2018: 7,046 rows, years 2018-2018, bug rate 27.6%
  - batch_2019: 8,763 rows, years 2019-2019, bug rate 11.8%

## Training iterations (validation 2016)
| Iteration | PR-AUC | ROC-AUC | F1 | Recall |
| --- | --- | --- | --- | --- |
| iter1_logreg_baseline | 0.8074 | 0.873 | 0.7209 | 0.7344 |
| iter2_gradient_boosting | 0.855 | 0.8954 | 0.7564 | 0.7557 |
| iter3_gradient_boosting_tuned | 0.8552 | 0.8949 | 0.7573 | 0.7768 |
Selected automatically by `pr_auc`: **iter3_gradient_boosting_tuned**.

## Quality gate (test 2017)
- single global threshold: FAILED - PR-AUC >= min ok; ROC-AUC >= min ok; Recall >= min ok; No regression vs champion (pr_auc) ok; No regression vs champion (roc_auc) ok; No regression vs champion (f1) ok; Fairness: worst project recall gap (camel) FAIL
- per-project thresholds: PASSED - PR-AUC >= min ok; ROC-AUC >= min ok; Recall >= min ok; No regression vs champion (pr_auc) ok; No regression vs champion (roc_auc) ok; No regression vs champion (f1) ok; Fairness: worst project recall gap (groovy) ok

### Fairness across projects
| Project | Rows | Bug rate | Recall | False alarm rate |
| --- | --- | --- | --- | --- |
| camel | 2132 | 0.092 | 0.791 | 0.421 |
| ignite | 1653 | 0.29 | 0.76 | 0.139 |
| flink | 1198 | 0.39 | 0.754 | 0.218 |
| hbase | 856 | 0.346 | 0.828 | 0.266 |
| hive | 843 | 0.588 | 0.806 | 0.159 |
| kafka | 637 | 0.554 | 0.861 | 0.215 |
| groovy | 411 | 0.085 | 0.629 | 0.125 |
| cassandra | 276 | 0.337 | 0.839 | 0.153 |
| zeppelin | 224 | 0.54 | 0.81 | 0.243 |
| spark | 187 | 0.433 | 0.815 | 0.358 |
| hadoop-hdfs | 182 | 0.83 | 0.748 | 0.032 |
| activemq | 113 | 0.071 | 1.0 | 0.419 |
| zookeeper | 39 | 0.359 | 0.786 | 0.16 |
| hadoop-mapreduce | 8 | 0.625 | 1.0 | 0.667 |

## Monitoring
- batch_2018: RETRAIN: data drift (3 features PSI>0.2, prediction PSI 0.042); PR-AUC dropped 0.050
- batch_2019: HOLD: data drift (3 features PSI>0.2, prediction PSI 0.0912); PR-AUC dropped 0.295; BLOCKED: labels immature (bug rate only 37% of training)

## Retraining
- batch_2018: promoted (PR-AUC 0.7863 -> 0.7922)
- batch_2019: skipped - HOLD: data drift (3 features PSI>0.2, prediction PSI 0.0912); PR-AUC dropped 0.295; BLOCKED: labels immature (bug rate only 37% of training)

## Promotion audit log
| promoted_at               | model                                      | run_id                           |   registry_version | evaluated_on   |   pr_auc |   recall | reason                                                                                         |
|:--------------------------|:-------------------------------------------|:---------------------------------|-------------------:|:---------------|---------:|---------:|:-----------------------------------------------------------------------------------------------|
| 2026-12-10T01:30:07+00:00 | iter3_gradient_boosting_tuned              | c0752e7c85ff49a680cb45dafe62bc6b |                  1 | test_2017      |   0.8366 |   0.7946 | passed quality gate (per-project thresholds)                                                   |
| 2026-12-10T02:17:30+00:00 | iter3_gradient_boosting_tuned+retrain_2018 | 914318f0ec654e9a8cdcb28994c134e6 |                  2 | batch_2018     |   0.7922 |   0.763  | automatic retrain: data drift (3 features PSI>0.2, prediction PSI 0.042); PR-AUC dropped 0.050 |
| 2026-12-15T01:31:13+00:00 | iter3_gradient_boosting_tuned              | daa854bc09734e32adc9a5921b750bae |                  1 | test_2017      |   0.8366 |   0.7946 | passed quality gate (per-project thresholds)                                                   |
| 2026-12-15T01:31:26+00:00 | iter3_gradient_boosting_tuned+retrain_2018 | e5ae94e1834a40a082c564b2bc3a6554 |                  2 | batch_2018     |   0.7922 |   0.763  | automatic retrain: data drift (3 features PSI>0.2, prediction PSI 0.042); PR-AUC dropped 0.050 |

## Known limitations
- Labels come from the SZZ algorithm, which is noisy and biased towards large commits.
- Label latency: recent commits look clean until bugs are found, so recent batches understate risk.
- Only Java Apache projects; projects unseen in training get no project-specific adjustment.
- Per-project thresholds raise recall for low-bug-rate projects at the cost of more false alarms.

_Gate thresholds and monitoring limits: see `params.yaml` (gate, monitor)._