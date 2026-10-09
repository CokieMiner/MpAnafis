# Parameter coverage

All 24 crossover parameters in [`crates/mp_anafis/build_support/parameters.rs`](../crates/mp_anafis/build_support/parameters.rs)
are tuned directly by `mp-tune` using verified in-process symmetric paired
A/B/B/A + B/A/A/B crossover search.

| # | Constant | Unit | Paired Comparison |
| ---: | :--- | :--- | :--- |
| 1 | `KARATSUBA_THRESHOLD` | limbs | `mul`: `schoolbook` vs `karatsuba` |
| 2 | `TOOM_COOK_THRESHOLD` | limbs | `mul`: reigning vs `toom3` |
| 3 | `TOOM_COOK_4_THRESHOLD` | limbs | `mul`: reigning vs `toom4` |
| 4 | `TOOM_COOK_6_THRESHOLD` | limbs | `mul`: reigning vs `toom6` |
| 5 | `TOOM_COOK_85_THRESHOLD` | limbs | `mul`: reigning vs `toom85` |
| 6 | `NTT_THRESHOLD` | limbs (`0` disables) | `mul`: conventional `production` vs `ntt` (`ntt_anafis`) |
| 7 | `SSA_THRESHOLD` | limbs (`0` disables) | `mul`: conventional tower (NTT off) vs `ssa` |
| 8 | `MUL_MOD_BNM1_THRESHOLD` | limbs (`0` disables) | `cyclic`: `full` + fold vs `cyclic` CRT |
| 9 | `SQR_KARATSUBA_THRESHOLD` | limbs | `sqr`: `schoolbook` vs `karatsuba` |
| 10 | `SQR_TOOM_COOK_THRESHOLD` | limbs | `sqr`: reigning vs `toom3` |
| 11 | `SQR_TOOM_COOK_4_THRESHOLD` | limbs | `sqr`: reigning vs `toom4` |
| 12 | `SQR_TOOM_COOK_6_THRESHOLD` | limbs | `sqr`: reigning vs `toom6` |
| 13 | `SQR_TOOM_COOK_85_THRESHOLD` | limbs | `sqr`: reigning vs `toom85` |
| 14 | `SQR_NTT_THRESHOLD` | limbs (`0` disables) | `sqr`: conventional `production` vs `ntt` (`ntt_anafis`) |
| 15 | `SQR_SSA_THRESHOLD` | limbs (`0` disables) | `sqr`: conventional tower (NTT off) vs `ssa` |
| 16 | `LOW_PRODUCT_RECURSIVE_THRESHOLD` | limbs | `low`: `schoolbook` vs `mulders` |
| 17 | `LOW_PRODUCT_FULL_THRESHOLD` | limbs (`0` disables) | `low`: `mulders` vs `full` |
| 18 | `BURNIKEL_ZIEGLER_THRESHOLD` | divisor limbs | `div`: `alg_d` vs `burnikel` (`2n / n`) |
| 19 | `NEWTON_RAPHSON_THRESHOLD` | divisor limbs | `div`: `burnikel` vs `newton` (`2n / n`) |
| 20 | `MONTGOMERY_POW_MOD_THRESHOLD` | modulus limbs | `pow`: `montgomery` vs `barrett` (odd modulus) |
| 21 | `HGCD_CROSSOVER_THRESHOLD` | limbs | `gcd`: `lehmer` vs `hgcd` (4-pair batch) |
| 22 | `EXTENDED_HGCD_CROSSOVER_THRESHOLD` | active `r1` limbs | `xgcd`: `lehmer` vs `hgcd` (`len + 48`, 4-pair batch) |
| 23 | `RADIX_FORMAT_DECIMAL_RECURSIVE_THRESHOLD` | limbs | `fmt`: `schoolbook` vs `recursive` (radix 10) |
| 24 | `RADIX_PARSE_DECIMAL_RECURSIVE_THRESHOLD` | decimal chunks | `parse`: `schoolbook` vs `recursive` (radix 10) |

On 16-bit targets, transform parameters (`NTT_THRESHOLD`, `SSA_THRESHOLD`,
`MUL_MOD_BNM1_THRESHOLD`, `SQR_NTT_THRESHOLD`, `SQR_SSA_THRESHOLD`) are omitted
from generated library constants and skipped by the tuner.
