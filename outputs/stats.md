# Tharun Project — Statistical Results

Tasks analysed: **30**  |  Rows (task x source x sample): **210**  |  alpha = 0.05  |  Bonferroni factor = 3

Samples per source per task: beginner=1, llm=5, expert=1.

**Static-metric tests use one observation per (task, source)** — each source's per-task median across its samples — so every source is weighted equally (observations per source: beginner=30, llm=30, expert=30). This removes the k-fold weighting and non-independence that pooling the LLM arm's samples would introduce. The functional pass-rate, chi-square and `pass@k` (sections 3-4) instead use every generated sample, so the LLM arm's denominator there is k x tasks.

## 1. Per-metric medians and Kruskal-Wallis omnibus test

| Metric                     |   median(beginner) |   median(llm) |   median(expert) | KW H   | KW p   | sig   |
|----------------------------|--------------------|---------------|------------------|--------|--------|-------|
| Mean Cyclomatic Complexity |              3.5   |         3     |            3     | 1.405  | 0.495  | no    |
| Max Cyclomatic Complexity  |              3.5   |         3     |            3     | 1.378  | 0.502  | no    |
| Maintainability Index      |             68.636 |        93.385 |           90.937 | 57.196 | 0.000  | yes   |
| Halstead Volume            |             31.5   |        27.764 |           13.932 | 4.160  | 0.125  | no    |
| Lines of Code (LOC)        |              8.5   |        17.5   |           23.5   | 53.632 | 0.000  | yes   |
| Logical LOC                |              8.5   |        12     |           11     | 3.667  | 0.160  | no    |
| Source LOC                 |              8.5   |        10     |            9     | 1.139  | 0.566  | no    |
| Comment Lines              |              0     |         0     |            0     | 1.011  | 0.603  | no    |
| Pylint Score (/10)         |             10     |        10     |           10     | 9.558  | 0.008  | yes   |
| Pylint Issue Count         |              0     |         0     |            0     | 9.046  | 0.011  | yes   |
| Bandit Low-severity        |              0     |         0     |            0     | 8.279  | 0.016  | yes   |
| Bandit Medium-severity     |              0     |         0     |            0     | N/A    | N/A    | N/A   |
| Bandit High-severity       |              0     |         0     |            0     | N/A    | N/A    | N/A   |
| Bandit Total Findings      |              0     |         0     |            0     | 8.279  | 0.016  | yes   |
| Tests Passed               |              5     |         7     |            7     | 15.657 | 0.000  | yes   |

## 2. Pairwise Mann-Whitney U (Bonferroni-adjusted) + Cliff's delta

| Metric                     | Pair               | U       | p (adj)   | sig   |   Cliff d | magnitude   | direction         |
|----------------------------|--------------------|---------|-----------|-------|-----------|-------------|-------------------|
| Mean Cyclomatic Complexity | beginner vs expert | 527.500 | 0.737     | no    |     0.172 | small       | beginner > expert |
| Mean Cyclomatic Complexity | beginner vs llm    | 495.000 | 1.000     | no    |     0.1   | negligible  | beginner > llm    |
| Mean Cyclomatic Complexity | expert vs llm      | 415.500 | 1.000     | no    |    -0.077 | negligible  | expert < llm      |
| Max Cyclomatic Complexity  | beginner vs expert | 521.000 | 0.864     | no    |     0.158 | small       | beginner > expert |
| Max Cyclomatic Complexity  | beginner vs llm    | 461.500 | 1.000     | no    |     0.026 | negligible  | beginner > llm    |
| Max Cyclomatic Complexity  | expert vs llm      | 388.000 | 1.000     | no    |    -0.138 | negligible  | expert < llm      |
| Maintainability Index      | beginner vs expert | 13.000  | 0.000     | yes   |    -0.971 | large       | beginner < expert |
| Maintainability Index      | beginner vs llm    | 9.000   | 0.000     | yes   |    -0.98  | large       | beginner < llm    |
| Maintainability Index      | expert vs llm      | 377.000 | 0.844     | no    |    -0.162 | small       | expert < llm      |
| Halstead Volume            | beginner vs expert | 579.500 | 0.167     | no    |     0.288 | small       | beginner > expert |
| Halstead Volume            | beginner vs llm    | 495.000 | 1.000     | no    |     0.1   | negligible  | beginner > llm    |
| Halstead Volume            | expert vs llm      | 352.500 | 0.451     | no    |    -0.217 | small       | expert < llm      |
| Lines of Code (LOC)        | beginner vs expert | 20.500  | 0.000     | yes   |    -0.954 | large       | beginner < expert |
| Lines of Code (LOC)        | beginner vs llm    | 85.000  | 0.000     | yes   |    -0.811 | large       | beginner < llm    |
| Lines of Code (LOC)        | expert vs llm      | 690.500 | 0.001     | yes   |     0.534 | large       | expert > llm      |
| Logical LOC                | beginner vs expert | 356.000 | 0.495     | no    |    -0.209 | small       | beginner < expert |
| Logical LOC                | beginner vs llm    | 325.500 | 0.197     | no    |    -0.277 | small       | beginner < llm    |
| Logical LOC                | expert vs llm      | 427.000 | 1.000     | no    |    -0.051 | negligible  | expert < llm      |
| Source LOC                 | beginner vs expert | 490.000 | 1.000     | no    |     0.089 | negligible  | beginner > expert |
| Source LOC                 | beginner vs llm    | 415.000 | 1.000     | no    |    -0.078 | negligible  | beginner < llm    |
| Source LOC                 | expert vs llm      | 380.000 | 0.905     | no    |    -0.156 | small       | expert < llm      |
| Comment Lines              | beginner vs expert | 435.000 | 1.000     | no    |    -0.033 | negligible  | beginner < expert |
| Comment Lines              | beginner vs llm    | 435.000 | 1.000     | no    |    -0.033 | negligible  | beginner < llm    |
| Comment Lines              | expert vs llm      | 450.000 | 1.000     | no    |     0     | negligible  | expert ~ llm      |
| Pylint Score (/10)         | beginner vs expert | 342.000 | 0.032     | yes   |    -0.24  | small       | beginner < expert |
| Pylint Score (/10)         | beginner vs llm    | 354.000 | 0.089     | no    |    -0.213 | small       | beginner < llm    |
| Pylint Score (/10)         | expert vs llm      | 465.500 | 1.000     | no    |     0.034 | negligible  | expert > llm      |
| Pylint Issue Count         | beginner vs expert | 556.000 | 0.036     | yes   |     0.236 | small       | beginner > expert |
| Pylint Issue Count         | beginner vs llm    | 542.000 | 0.110     | no    |     0.204 | small       | beginner > llm    |
| Pylint Issue Count         | expert vs llm      | 435.000 | 1.000     | no    |    -0.033 | negligible  | expert < llm      |
| Bandit Low-severity        | beginner vs expert | 510.000 | 0.125     | no    |     0.133 | negligible  | beginner > expert |
| Bandit Low-severity        | beginner vs llm    | 510.000 | 0.125     | no    |     0.133 | negligible  | beginner > llm    |
| Bandit Low-severity        | expert vs llm      | N/A     | N/A       | N/A   |     0     | negligible  | expert ~ llm      |
| Bandit Medium-severity     | beginner vs expert | N/A     | N/A       | N/A   |     0     | negligible  | beginner ~ expert |
| Bandit Medium-severity     | beginner vs llm    | N/A     | N/A       | N/A   |     0     | negligible  | beginner ~ llm    |
| Bandit Medium-severity     | expert vs llm      | N/A     | N/A       | N/A   |     0     | negligible  | expert ~ llm      |
| Bandit High-severity       | beginner vs expert | N/A     | N/A       | N/A   |     0     | negligible  | beginner ~ expert |
| Bandit High-severity       | beginner vs llm    | N/A     | N/A       | N/A   |     0     | negligible  | beginner ~ llm    |
| Bandit High-severity       | expert vs llm      | N/A     | N/A       | N/A   |     0     | negligible  | expert ~ llm      |
| Bandit Total Findings      | beginner vs expert | 510.000 | 0.125     | no    |     0.133 | negligible  | beginner > expert |
| Bandit Total Findings      | beginner vs llm    | 510.000 | 0.125     | no    |     0.133 | negligible  | beginner > llm    |
| Bandit Total Findings      | expert vs llm      | N/A     | N/A       | N/A   |     0     | negligible  | expert ~ llm      |
| Tests Passed               | beginner vs expert | 225.500 | 0.002     | yes   |    -0.499 | large       | beginner < expert |
| Tests Passed               | beginner vs llm    | 225.500 | 0.002     | yes   |    -0.499 | large       | beginner < llm    |
| Tests Passed               | expert vs llm      | 450.000 | 1.000     | no    |     0     | negligible  | expert ~ llm      |

## 3. Functional correctness

_Pass rate and the chi-square below are computed per generated sample, so the LLM arm's total is k x tasks (one row per sample); the per-task `pass@k` estimator in section 4 is the multi-sample summary that aggregates those k samples back to one figure per task._

### Overall pass rate

| Source   |   Passed |   Total |   Pass rate |
|----------|----------|---------|-------------|
| beginner |       13 |      30 |       0.433 |
| llm      |      150 |     150 |       1     |
| expert   |       30 |      30 |       1     |

### Pass rate by difficulty

| Difficulty   | beginner (pass/total)   | llm (pass/total)   | expert (pass/total)   |
|--------------|-------------------------|--------------------|-----------------------|
| introductory | 10/10 (1.000)           | 50/50 (1.000)      | 10/10 (1.000)         |
| intermediate | 3/10 (0.300)            | 50/50 (1.000)      | 10/10 (1.000)         |
| advanced     | 0/10 (0.000)            | 50/50 (1.000)      | 10/10 (1.000)         |

### Chi-square test of independence (source x pass/fail)

- chi2 = 110.984, dof = 2, p = 0.000, significant = yes
- Note: Some expected counts < 5; chi-square is approximate.

## 4. Functional pass@k (Chen et al. 2021)

| Source   |   Samples/task |   pass@1 | pass@5   |
|----------|----------------|----------|----------|
| beginner |              1 |    0.433 | N/A      |
| llm      |              5 |    1     | 1.000    |
| expert   |              1 |    1     | N/A      |

_pass@k is averaged over tasks; it is only defined for k <= the number of samples, so single-sample sources show N/A beyond pass@1. The LLM arm is sampled multiple times, so its pass@k is a genuine multi-sample estimate rather than pass@1._
