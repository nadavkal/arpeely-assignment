# Finalists verification (dev temporal, never used for selection)

Frozen finalists refit on dev_train+dev_val load cleanly and score dev_temporal.

CTR:
              model  threshold    n  positives  prevalence  roc_auc     ap  log_loss  brier  precision  recall     f1  tp  fp  fn   tn    ece
logistic_regression     0.1516 6410        596       0.093   0.9491 0.7143    0.1378 0.0404     0.5726  0.9060 0.7018 540 403  56 5411 0.0050
           catboost     0.2443 6410        596       0.093   0.9515 0.7277    0.1350 0.0397     0.6248  0.8691 0.7270 518 311  78 5503 0.0071
      vowpal_wabbit     0.2775 6410        596       0.093   0.9516 0.7117    0.1374 0.0402     0.6093  0.8792 0.7198 524 336  72 5478 0.0085
       blend_lr_cat     0.1105 6410        596       0.093   0.9521 0.7346    0.1348 0.0395     0.5751  0.9060 0.7036 540 399  56 5415 0.0063

Q4:
          method     n   q  coverage  coverage_gap  pinball_loss  mean_bid  median_bid
hierarchical_q80 14744 0.8    0.8043        0.0043        1.5315    4.8742       2.790
    lightgbm_q80 14744 0.8    0.7808       -0.0192        1.4892    4.5503       2.484
