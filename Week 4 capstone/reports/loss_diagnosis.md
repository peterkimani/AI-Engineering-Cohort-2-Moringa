# Loss curve diagnosis

![Loss curve](loss_curve.png)

**Verdict: HEALTHY**

Validation loss fell 23.1% (1.7906 to 1.3770) and ended within 0.0% of its minimum.

| Measure | Value |
|---|---|
| Final training loss | 1.2102 |
| Final validation loss | 1.3770 |
| Best validation loss | 1.3770 (step 30) |
| Validation minus training gap | 0.1668 |
| Total steps | 30 |
| Training time | 1.5 min |
| Training compute cost | USD 0.02 |

## Validation loss by step

| Step | Validation loss |
|---|---|
| 5 | 1.7906 |
| 10 | 1.5070 |
| 15 | 1.4286 |
| 20 | 1.3793 |
| 25 | 1.3822 |
| 30 | 1.3770 |

## Rules used

- Overfit: validation loss ends 5% or more above its minimum, and the minimum came before the last evaluation.
- Underfit: validation loss fell less than 15% from the first to the last evaluation.
- Healthy: neither of the above.
