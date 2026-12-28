# Experiment 3: model comparison

**Status: incomplete study. Only 2 of the 3 planned repeats were completed.**
**Decision: the original stays in production.** The best ensemble (stack) improved cross-validation MAE by 0.013, below the 0.020 replacement threshold.
The re-evaluation split reuses rows seen in earlier work. It is not an independent external test set.

Synthetic Kaggle benchmark; not validated on real minerals. The test split (seed 2026) is a **re-evaluation split**, not an independent test set: every row was used in earlier work.
Nested CV: 5 outer folds, 2 of 3 planned repeats complete, 3 inner folds, identical folds for all. CatBoost, XGBoost and four tree families had 5 configurations each.
CIs are paired row bootstraps against the original. They ignore training variability and are not corrected for multiple comparisons. Band MAE columns: ranges [1,3), [3,5), [5,7), [7,9), [9,10].

Rows per range (development, re-evaluation): {'1-2': (2015, 501), '3-4': (1709, 424), '5-6': (4288, 1078), '7-8': (242, 61), '9-10': (71, 18)}

## Cross-validation
|Model|MAE|MedAE|RMSE|R2|1-2|3-4|5-6|7-8|9-10|MAE diff|95% CI|9-10 diff CI|passes|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|stack|0.875|0.56|1.242|0.454|1.23|0.903|0.61|1.684|3.347|-0.013|-0.017 to -0.009|-0.62 to -0.31|False|
|average|0.878|0.573|1.236|0.459|1.232|0.88|0.624|1.707|3.301|-0.01|-0.014 to -0.006|-0.67 to -0.36|False|
|xgb|0.88|0.568|1.243|0.452|1.239|0.901|0.621|1.639|3.183|-0.008|-0.014 to -0.002|-0.82 to -0.45|False|
|cat|0.884|0.561|1.263|0.435|1.226|0.933|0.618|1.695|3.293|-0.004|-0.009 to 0.001|-0.76 to -0.30|False|
|hgb|0.886|0.55|1.275|0.424|1.241|0.968|0.589|1.739|3.847|-0.002|-0.004 to -0.000|0.01 to 0.06|False|
|original|0.888|0.55|1.275|0.424|1.251|0.969|0.588|1.743|3.812|0.0|0.000 to 0.000|0.00 to 0.00|False|
|features|0.89|0.556|1.279|0.42|1.257|0.978|0.587|1.745|3.798|0.002|-0.001 to 0.006|-0.07 to 0.04|False|
|gb|0.893|0.568|1.274|0.425|1.273|0.97|0.589|1.737|3.81|0.005|0.002 to 0.009|-0.05 to 0.04|False|
|weighted|0.904|0.604|1.279|0.421|1.178|0.905|0.724|1.385|2.368|0.016|0.009 to 0.024|-1.79 to -1.12|False|
|rf|0.914|0.665|1.233|0.461|1.259|0.787|0.722|1.753|2.927|0.026|0.018 to 0.034|-1.15 to -0.62|False|
|et|0.917|0.659|1.245|0.451|1.265|0.801|0.721|1.732|2.886|0.029|0.020 to 0.038|-1.23 to -0.63|False|
|logtarget|0.936|0.693|1.249|0.447|1.101|0.781|0.822|1.93|3.519|0.048|0.040 to 0.056|-0.47 to -0.13|False|

## Re-evaluation split
|Model|MAE|MedAE|RMSE|R2|1-2|3-4|5-6|7-8|9-10|9-10 diff CI|
|---|---|---|---|---|---|---|---|---|---|---|
|stack|0.835|0.546|1.173|0.513|1.048|0.891|0.613|1.926|3.156|-1.18 to -0.24|
|average|0.841|0.569|1.172|0.513|1.054|0.876|0.623|1.968|3.297|-0.95 to -0.17|
|xgb|0.84|0.558|1.179|0.508|1.054|0.888|0.624|1.915|3.046|-1.33 to -0.27|
|cat|0.845|0.561|1.193|0.496|1.046|0.936|0.615|1.927|3.229|-1.17 to -0.16|
|hgb|0.842|0.535|1.2|0.49|1.063|0.958|0.582|1.954|3.72|-0.20 to -0.02|
|original|0.849|0.537|1.212|0.48|1.067|0.962|0.589|1.984|3.828|0.00 to 0.00|
|features|0.841|0.537|1.203|0.487|1.072|0.939|0.581|1.967|3.825|-0.10 to 0.10|
|gb|0.854|0.567|1.207|0.484|1.104|0.96|0.586|1.926|3.879|-0.05 to 0.17|
|weighted|0.874|0.602|1.222|0.472|1.003|0.892|0.724|1.828|2.583|-1.96 to -0.58|
|rf|0.885|0.67|1.185|0.503|1.104|0.789|0.718|2.047|3.147|-1.24 to -0.18|
|et|0.885|0.669|1.188|0.5|1.114|0.811|0.706|2.011|3.127|-1.32 to -0.14|
|logtarget|0.908|0.71|1.204|0.487|0.952|0.767|0.822|2.222|3.625|-0.64 to 0.20|

Rule: MAE at least 0.02 lower with CI below zero, RMSE and R2 no worse, no range more than 0.10 worse, re-evaluation MAE no worse. Model size under 50 MB is checked separately.
