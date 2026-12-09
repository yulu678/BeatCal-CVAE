| Training data | Analysis unit | n | macro_f1 | auroc | sensitivity | specificity |
| --- | --- | --- | --- | --- | --- | --- |
| Real | classifier seed | 3 | 0.915 +/- 0.019 | 0.987 +/- 0.001 | 0.932 +/- 0.029 | 0.962 +/- 0.017 |
| Synthetic AF + real Normal | generator seed (classifier seeds averaged) | 3 | 0.471 +/- 0.007 | 0.616 +/- 0.014 | 0.006 +/- 0.007 | 1.000 +/- 0.000 |
| Real + synthetic AF | generator seed (classifier seeds averaged) | 3 | 0.931 +/- 0.004 | 0.989 +/- 0.001 | 0.903 +/- 0.008 | 0.978 +/- 0.001 |
| Real AF oversampling | classifier seed | 3 | 0.929 +/- 0.005 | 0.987 +/- 0.000 | 0.890 +/- 0.024 | 0.979 +/- 0.005 |
| 10% real | classifier seed | 3 | 0.799 +/- 0.035 | 0.938 +/- 0.018 | 0.796 +/- 0.092 | 0.907 +/- 0.048 |
| 10% real + synthetic AF | generator seed (classifier seeds averaged) | 3 | 0.848 +/- 0.005 | 0.953 +/- 0.002 | 0.777 +/- 0.013 | 0.951 +/- 0.006 |
| 10% real AF oversampling | classifier seed | 3 | 0.831 +/- 0.015 | 0.944 +/- 0.008 | 0.688 +/- 0.026 | 0.960 +/- 0.005 |
