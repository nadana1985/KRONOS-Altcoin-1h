# KRONOS V5 — FALLBACK_VARIABLES Per-File Reference Matrix

**Legend:** X = variable is referenced in that file

Key:  
`a1`=alpha_base, `a2`=actual_col, `ar`=args, `ab`=asset_a_col, `aB`=asset_b_col  
`bw`=base_window, `cx`=col_x, `cy`=col_y, `d`=d, `ds`=delta_shrinkage  
`en`=engine, `es`=eps_scale, `fc`=fallback_copula, `fn`=fallback_norm_range  
`fo`=fallback_orthogonality, `fp`=fallback_period, `fs`=fallback_shift  
`fw`=fallback_weight, `fW`=fallback_weighted, `fc`=fallback_copula  
`fr`=forward_return_col, `kb`=keep_bins, `kc`=key_level_col  
`kp`=kappa, `lb`=lookback, `lv`=levels, `lt`=lambda_t_series  
`lB`=lambda_base, `mn`=min_samples, `nc`=n_components, `Nl`=N_lookback  
`Nm`=N_min, `oc`=ofi_col, `pc`=pred_col, `pd`=periods  
`qt`=quantile, `rc`=raw_close_col, `s5`=slot_15, `tb`=taker_buy_vol_col  
`tc`=trade_count_col, `tf`=target_feature_col, `th`=theta  
`tm`=timestamp_col, `tr`=target_col, `tx`=target_x_col  
`ty`=target_y_col, `vc`=volume_col, `W`=W, `Wb`=W_base  
`Wa`=W_anchor, `Wl`=W_long, `Ws`=W_short, `wd`=window  
`wt`=weight

---

| File | # | Vars |
|---|---|---|
| point_01 | 6 | `en` `lb` `qt` `s5` `wd` `W` |
| point_02 | 5 | `bw` `en` `lb` `wd` `Wb` |
| point_03 | 4 | `en` `nc` `wd` `W` |
| point_04 | 3 | `en` `wd` `W` |
| point_05 | 5 | `en` `lb` `vc` `wd` `Wb` |
| point_06 | 5 | `ar` `en` `es` `wt` `W` |
| point_07 | 4 | `d` `en` `fr` `W` |
| point_08 | 3 | `en` `Wa` `wd` |
| point_09 | 3 | `en` `kp` `W` |
| point_10 | 2 | `en` `tm` |
| point_11 | 5 | `a1` `en` `lb` `vc` `W` |
| point_12 | 4 | `en` `Wa` `Wl` `Ws` |
| point_13 | 5 | `en` `es` `tb` `tc` `vc` |
| point_14 | 2 | `en` `W` |
| point_15 | 4 | `ar` `en` `wd` `W` |
| point_16 | 3 | `en` `Nl` `vc` |
| point_17 | 1 | `en` |
| point_18 | 3 | `en` `vc` `W` |
| point_19 | 2 | `en` `W` |
| point_20 | 5 | `en` `lb` `tc` `vc` `wd` |
| point_21 | 4 | `en` `es` `vc` `W` |
| point_22 | 4 | `en` `es` `tb` `vc` |
| point_23 | 3 | `ds` `en` `W` |
| point_24 | 3 | `d` `en` `oc` |
| point_25 | 3 | `en` `lB` `W` |
| point_26 | 4 | `en` `kc` `kp` `W` |
| point_27 | 4 | `en` `tc` `vc` `W` |
| point_28 | 3 | `en` `Nm` `Wa` |
| point_29 | 2 | `en` `W` |
| point_30 | 6 | `en` `es` `lv` `mn` `vc` `W` |
| point_31 | 3 | `en` `es` `tf` |
| point_32 | 3 | `en` `tr` `W` |
| point_33 | 5 | `en` `es` `th` `tr` `W` |
| point_34 | 2 | `en` `rc` |
| point_35 | 1 | `en` |
| point_36 | 2 | `en` `wd` |
| point_37 | 5 | `cx` `cy` `en` `es` `W` |
| point_38 | 3 | `en` `tr` `W` |
| point_39 | 2 | `en` `kb` `fw` |
| point_40 | 2 | `en` `fW` |
| point_41 | 3 | `en` `tr` `W` |
| point_42 | 3 | `en` `fn` `wd` |
| point_43 | 3 | `en` `fo` `wt` |
| point_44 | 3 | `en` `fp` `fs` `wd` |
| point_45 | 3 | `en` `fc` `wd` |
| point_46 | 1 | `tr` |
| point_47 | 2 | `lB` `tr` |
| point_48 | 4 | `en` `es` `tr` `W` |
| point_49 | 1 | `tr` |
| point_50 | 5 | `d` `th` `tx` `ty` `wd` |
| point_51 | 1 | `pd` |
| point_52 | 2 | `lb` `pd` |
| point_53 | 2 | `lb` `pd` |
| point_54 | 2 | `lb` `pd` |
| point_55 | 3 | `lb` `pd` `wt` |
| point_56 | 3 | `lb` `pd` `wd` |
| point_57 | 3 | `lb` `pd` `wd` |
| point_58 | 3 | `lb` `pd` `wd` |
| point_59 | 3 | `lb` `lB` `pd` |
| point_60 | 3 | `lb` `pd` `wd` |
| point_61 | 3 | `lb` `pd` `tr` |
| point_62 | 3 | `lb` `pd` `wt` |
| point_63 | 3 | `lb` `pd` `tr` |
| point_64 | 2 | `lb` `pd` |
| point_65 | 2 | `pd` `tr` |
| point_66 | 3 | `lb` `pd` `wd` |
| point_67 | 2 | `lb` `pd` |
| point_68 | 4 | `a2` `lb` `pd` `pc` |
| point_69 | 3 | `lb` `pd` `tr` |
| point_70 | 3 | `lb` `pd` `tr` |
| point_71 | 1 | `pd` |
| point_72 | 3 | `lb` `pd` `wd` |
| point_73 | 5 | `ab` `aB` `d` `lb` `pd` |
| point_74 | 3 | `lb` `pd` `wd` |
| point_75 | 3 | `lb` `pd` `wd` |
| point_76 | 3 | `lb` `pd` `tr` |
| point_77 | 4 | `lb` `pd` `wd` `wt` |
| point_78 | 1 | `pd` |
| point_79 | 2 | `pd` `wd` |
| point_80 | 2 | `lb` `pd` |
| point_81 | 3 | `lb` `pd` `wd` |
| point_82 | 1 | `pd` |
| point_83 | 6 | `a2` `lb` `pd` `pc` `wd` `wt` |
| point_84 | 2 | `lb` `pd` |
| point_85 | 3 | `lb` `pd` `tr` |
| point_86 | 3 | `lb` `pd` `tr` |
| point_87 | 5 | `lb` `pd` `tr` `W` `wd` |
| point_88 | 4 | `a2` `lb` `pd` `pc` |
| point_89 | 3 | `lb` `pd` `W` |
| point_90 | 2 | `lb` `pd` |
| point_91 | 3 | `lb` `pd` `vc` |
| point_92 | 2 | `lb` `pd` |
| point_93 | 3 | `lb` `pd` `tm` |
| point_94 | 1 | `pd` |
| point_95 | 2 | `pd` `wt` |
| point_96 | 2 | `pd` `wd` |
| point_97 | 3 | `pd` `wd` `wt` |
| point_98 | 1 | `pd` |
| point_99 | 2 | `pd` `wd` |
| point_100 | 4 | `kp` `lb` `pd` `vc` |

---

**Summary:**
- `periods` (pd): 49 files — most ubiquitous single variable
- `engine` (en): 46 files — core runtime plumbing
- `lookback` (lb): 44 files — temporal window parameter
- `window` (wd): 34 files — rolling computation size
- `W` (W): 23 files — primary weighted window
- `target_col` (tr): 17 files — prediction target selector
- 26 variables appear in only 1 file (specialized per-point logic)