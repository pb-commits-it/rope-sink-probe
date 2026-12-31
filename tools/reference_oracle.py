#!/usr/bin/env python3
"""Independent 400-digit stdlib-only Python Decimal reference oracle for rope-sink-probe.

Computes exact RoPE scaling spectra (unscaled, linear_pi, ntk_aware, yarn,
llama3_smooth, dynamic_ntk, longrope), positional collision kernels with
cancellation-free spectral rank, and causal coupled attention-sink softmax
diagnostics in 400-digit arbitrary-precision Decimal arithmetic (Machin-series pi,
range-reduced Taylor cos/sin), independent of IEEE-754 binary64 libm.

Numerical conventions:
  - Subnormal flush: Sink rows consume exact binary64-rounded scaled logits fl(scale * z_j)
                     with subnormal flushing (< 2^-1022 -> 0.0) mirrored on intermediates/outputs.
  - Comparator:      Per-field comparator with relative tolerance 1e-12, exact equality at 0.0,
                     and conditioned absolute floors on adj_cosine, folded_alias_rad,
                     yarn_gamma, llama3_smooth_factor, log_sum_exp, and kernel-derived fields.
  - Entropy bounds:  Entropy/normalized_entropy/effective_support and HHI/Renyi-2 clamped to
                     exact mathematical bounds.
  - Guard bands:     Discrete predicates carry guard-band flags (~1e-12 relative margin, 1e-13
                     around 1 + 1e-12 for OOD rho, and kernel-floor guards for spectral counts).
  - Folded alias:    Exact folded_alias_rad (delta when delta <= pi, else folded into [0, pi]).
"""

from __future__ import annotations

import argparse
import decimal
from decimal import Decimal
import json
import math
import sys
from typing import Any

# Use 420 working digits (>400 guaranteed accurate digits after all operations).
WORK_PREC = 420
MIN_POSITIVE_F64 = Decimal(2) ** (-1022)
F64_EPS = 2.0 ** (-52)
GUARD_REL = Decimal("1e-12")
OOD_THRESHOLD = Decimal("1") + Decimal("1e-12")
OOD_GUARD_ABS = Decimal("1e-13")
MAX_SPECTRAL_TRIG_EVALS_PER_CONFIG = 50_000


def _compute_pi(ctx: decimal.Context) -> Decimal:
    """Machin's formula: pi/4 = 4*atan(1/5) - atan(1/239) in high-precision Decimal."""
    def atan_inv(n: int) -> Decimal:
        inv_n = ctx.divide(Decimal(1), Decimal(n))
        inv_n2 = ctx.divide(Decimal(1), Decimal(n * n))
        term = inv_n
        total = term
        k = 1
        while True:
            term = ctx.multiply(term, inv_n2)
            denom = Decimal(2 * k + 1)
            delta = ctx.divide(term, denom)
            if k & 1:
                new_total = ctx.subtract(total, delta)
            else:
                new_total = ctx.add(total, delta)
            if new_total == total:
                break
            total = new_total
            k += 1
        return total

    quarter_pi = ctx.subtract(
        ctx.multiply(Decimal(4), atan_inv(5)),
        atan_inv(239),
    )
    return ctx.multiply(Decimal(4), quarter_pi)


def _dec_cos(x: Decimal, pi: Decimal, two_pi: Decimal, ctx: decimal.Context) -> Decimal:
    """High-precision cos(x) via range reduction to [-pi, pi], halving, and Taylor series."""
    r = x % two_pi
    if r > pi:
        r = ctx.subtract(r, two_pi)
    if r < -pi:
        r = ctx.add(r, two_pi)
    halvings = 0
    limit = Decimal("0.004")
    half = Decimal("0.5")
    while abs(r) > limit:
        r = ctx.multiply(r, half)
        halvings += 1
    r2 = ctx.multiply(r, r)
    term = Decimal(1)
    total = term
    k = 1
    while True:
        denom = Decimal((2 * k - 1) * (2 * k))
        term = ctx.divide(ctx.multiply(term, r2), denom)
        if k & 1:
            new_total = ctx.subtract(total, term)
        else:
            new_total = ctx.add(total, term)
        if new_total == total:
            break
        total = new_total
        k += 1
    two = Decimal(2)
    one = Decimal(1)
    for _ in range(halvings):
        total = ctx.subtract(ctx.multiply(two, ctx.multiply(total, total)), one)
    return total


def _dec_sin(x: Decimal, pi: Decimal, two_pi: Decimal, ctx: decimal.Context) -> Decimal:
    """High-precision sin(x) via range reduction to [-pi, pi], halving, Taylor series, and doubling."""
    r = x % two_pi
    if r > pi:
        r = ctx.subtract(r, two_pi)
    if r < -pi:
        r = ctx.add(r, two_pi)
    halvings = 0
    limit = Decimal("0.004")
    half = Decimal("0.5")
    while abs(r) > limit:
        r = ctx.multiply(r, half)
        halvings += 1
    r2 = ctx.multiply(r, r)

    # sin(r) Taylor series
    s_term = r
    s_total = s_term
    k = 1
    while True:
        denom = Decimal((2 * k) * (2 * k + 1))
        s_term = ctx.divide(ctx.multiply(s_term, r2), denom)
        if k & 1:
            new_s = ctx.subtract(s_total, s_term)
        else:
            new_s = ctx.add(s_total, s_term)
        if new_s == s_total:
            break
        s_total = new_s
        k += 1

    if halvings == 0:
        return s_total

    # cos(r) Taylor series for doubling identities
    c_term = Decimal(1)
    c_total = c_term
    k = 1
    while True:
        denom = Decimal((2 * k - 1) * (2 * k))
        c_term = ctx.divide(ctx.multiply(c_term, r2), denom)
        if k & 1:
            new_c = ctx.subtract(c_total, c_term)
        else:
            new_c = ctx.add(c_total, c_term)
        if new_c == c_total:
            break
        c_total = new_c
        k += 1

    two = Decimal(2)
    one = Decimal(1)
    for _ in range(halvings):
        next_s = ctx.multiply(two, ctx.multiply(s_total, c_total))
        next_c = ctx.subtract(ctx.multiply(two, ctx.multiply(c_total, c_total)), one)
        s_total = next_s
        c_total = next_c
    return s_total


def _flush_subnormal_dec(x: Decimal) -> Decimal:
    """Mirror binary64 subnormal flushing (< 2^-1022 -> +0.0)."""
    if x == 0 or abs(x) < MIN_POSITIVE_F64:
        return Decimal(0)
    return x


def _flush_subnormal_f64(x: float) -> float:
    if x == 0.0 or abs(x) < 2.0 ** (-1022):
        return 0.0
    return x


def _dec_to_f64(x: Decimal) -> float:
    v = float(_flush_subnormal_dec(x))
    return _flush_subnormal_f64(v)


def _rel_margin_guarded(val: Decimal, threshold: Decimal, ctx: decimal.Context) -> bool:
    scale = max(abs(threshold), Decimal(1) if threshold == 0 else abs(threshold))
    if scale == 0:
        scale = Decimal(1)
    return ctx.divide(abs(ctx.subtract(val, threshold)), scale) <= GUARD_REL


def build_lag_grid(l_train: int, l_ext: int, lag_samples: int) -> list[int]:
    """Pure integer-only deterministic lag grid matching Rust bit-for-bit."""
    max_lag = l_ext - 1
    if max_lag <= lag_samples:
        return list(range(1, max_lag + 1))

    grid_set: set[int] = {1, l_train - 1, max_lag}
    if l_train <= max_lag:
        grid_set.add(l_train)

    dense_end = min(64, lag_samples // 2, max_lag)
    for lag in range(1, dense_end + 1):
        grid_set.add(lag)

    k_min = dense_end.bit_length() - 1
    k_max = max_lag.bit_length() - 1
    octaves: list[tuple[int, int]] = []
    for k in range(k_min, k_max + 1):
        lo = max(dense_end, 1 << k)
        hi = min(max_lag, (1 << (k + 1)) - 1)
        if hi > lo:
            octaves.append((lo, hi))

    remaining = max(0, lag_samples - len(grid_set))
    m = len(octaves)
    if m > 0 and remaining > 0:
        for idx, (lo, hi) in enumerate(octaves):
            q = remaining // m + (1 if idx < remaining % m else 0)
            if q > 0:
                span = hi - lo
                for t in range(1, q + 1):
                    grid_set.add(lo + (t * span) // q)

    return sorted(grid_set)


class DecimalOracle:
    def __init__(self) -> None:
        self.ctx = decimal.Context(prec=WORK_PREC)
        self.pi = _compute_pi(self.ctx)
        self.two_pi = self.ctx.multiply(Decimal(2), self.pi)
        self.trig_eval_count = 0

    def _cos(self, x: Decimal) -> Decimal:
        self.trig_eval_count += 1
        return _dec_cos(x, self.pi, self.two_pi, self.ctx)

    def _sin(self, x: Decimal) -> Decimal:
        self.trig_eval_count += 1
        return _dec_sin(x, self.pi, self.two_pi, self.ctx)

    def _pow(self, base: Decimal, exp: Decimal) -> Decimal:
        if exp == 0:
            return Decimal(1)
        return self.ctx.exp(self.ctx.multiply(exp, self.ctx.ln(base)))

    def eval_rope(self, spec: dict[str, Any]) -> dict[str, Any]:
        ctx = self.ctx
        d = int(spec["d"])
        base = Decimal(float(spec["base"]))
        l_train = int(spec["l_train"])
        l_ext = int(spec["l_ext"])
        alpha = Decimal(float(spec.get("alpha", 1.0)))
        beta = Decimal(float(spec.get("beta", 32.0)))
        min_phase_sep = Decimal(float(spec.get("min_phase_sep", 0.08)))
        stride = int(spec.get("position_stride", 1))
        methods = list(
            spec.get("methods", ["unscaled", "linear_pi", "ntk_aware", "yarn"])
        )
        llama3_low = Decimal(float(spec.get("llama3_low_freq_factor", 1.0)))
        llama3_high = Decimal(float(spec.get("llama3_high_freq_factor", 4.0)))
        llama3_factor_raw = spec.get("llama3_factor", None)
        dyn_ntk_alpha = Decimal(float(spec.get("dynamic_ntk_alpha", 2.0)))
        longrope_factors_raw = spec.get("longrope_factors", None)
        longrope_factors_dec: list[Decimal] | None = (
            [Decimal(float(x)) for x in longrope_factors_raw]
            if longrope_factors_raw is not None
            else None
        )

        d_dec = Decimal(d)
        l_train_dec = Decimal(l_train)
        l_ext_dec = Decimal(l_ext)
        l_train_m1 = Decimal(l_train - 1)
        l_ext_m1 = Decimal(l_ext - 1)
        stride_dec = Decimal(stride)
        s = ctx.divide(l_ext_dec, l_train_dec)
        pair_count = d // 2

        ln_base = ctx.ln(base)
        base_step = ctx.exp(ctx.divide(ctx.multiply(Decimal(-2), ln_base), d_dec))

        base_spectrum = []
        base_thetas: list[Decimal] = []
        base_lambdas: list[Decimal] = []
        train_rotations_list: list[Decimal] = []
        unseen_flags: list[bool] = []
        unseen_guarded: list[bool] = []

        theta_cur = Decimal(1)
        for i in range(pair_count):
            if i == 0:
                theta_cur = Decimal(1)
            else:
                theta_cur = ctx.multiply(theta_cur, base_step)
            lam = ctx.divide(self.two_pi, theta_cur)
            r_train = ctx.divide(l_train_dec, lam)
            train_max_phase = ctx.multiply(l_train_m1, theta_cur)
            unseen = lam > l_train_dec
            u_guard = _rel_margin_guarded(lam, l_train_dec, ctx)

            base_thetas.append(theta_cur)
            base_lambdas.append(lam)
            train_rotations_list.append(r_train)
            unseen_flags.append(unseen)
            unseen_guarded.append(u_guard)

            base_spectrum.append({
                "pair_index": i,
                "base_theta": _dec_to_f64(theta_cur),
                "base_lambda": _dec_to_f64(lam),
                "train_rotations": _dec_to_f64(r_train),
                "train_max_phase_rad": _dec_to_f64(train_max_phase),
                "unseen_base_wavelength": unseen,
                "guarded": {"unseen_base_wavelength": u_guard},
            })

        ntk_scaled_base_dec: Decimal | None = None
        ntk_step_dec: Decimal | None = None
        if "ntk_aware" in methods:
            ntk_exp = ctx.divide(d_dec, Decimal(d - 2))
            ntk_scaled_base_dec = ctx.multiply(base, self._pow(s, ntk_exp))
            ln_ntk = ctx.ln(ntk_scaled_base_dec)
            ntk_step_dec = ctx.exp(ctx.divide(ctx.multiply(Decimal(-2), ln_ntk), d_dec))

        dyn_ntk_scaled_base_dec: Decimal | None = None
        dyn_ntk_step_dec: Decimal | None = None
        if "dynamic_ntk" in methods:
            alpha_dyn = ctx.subtract(
                ctx.multiply(dyn_ntk_alpha, s),
                ctx.subtract(dyn_ntk_alpha, Decimal(1)),
            )
            ntk_exp = ctx.divide(d_dec, Decimal(d - 2))
            dyn_ntk_scaled_base_dec = ctx.multiply(base, self._pow(alpha_dyn, ntk_exp))
            ln_dyn = ctx.ln(dyn_ntk_scaled_base_dec)
            dyn_ntk_step_dec = ctx.exp(ctx.divide(ctx.multiply(Decimal(-2), ln_dyn), d_dec))

        yarn_mscale_dec: Decimal | None = None
        yarn_mscale_sq_dec: Decimal | None = None
        if "yarn" in methods:
            yarn_mscale_dec = ctx.add(
                ctx.multiply(Decimal("0.1"), ctx.ln(s)),
                Decimal(1),
            )
            yarn_mscale_sq_dec = ctx.multiply(yarn_mscale_dec, yarn_mscale_dec)

        llama3_eff_factor_dec = (
            Decimal(float(llama3_factor_raw)) if llama3_factor_raw is not None else s
        )
        llama3_lam_high = ctx.divide(l_train_dec, llama3_high)
        llama3_lam_low = ctx.divide(l_train_dec, llama3_low)
        llama3_band_width = ctx.subtract(llama3_high, llama3_low)

        longrope_mscale_dec: Decimal | None = None
        longrope_mscale_sq_dec: Decimal | None = None
        if "longrope" in methods:
            ratio_ln = ctx.divide(ctx.ln(s), ctx.ln(l_train_dec))
            longrope_mscale_dec = ctx.sqrt(ctx.add(Decimal(1), ratio_ln))
            longrope_mscale_sq_dec = ctx.multiply(longrope_mscale_dec, longrope_mscale_dec)

        methods_out: dict[str, Any] = {}
        ramp_width = ctx.subtract(beta, alpha)

        for method in methods:
            pairs_out = []
            unseen_pairs = []
            ood_pairs = []
            nyquist_pairs = []
            below_pairs = []
            collapse_pairs = []
            max_delta = None
            min_delta = None
            max_comp = None
            max_ood_rho = Decimal(1)
            has_unseen = False

            ntk_theta_cur = Decimal(1)
            dyn_ntk_theta_cur = Decimal(1)

            for i in range(pair_count):
                bt = base_thetas[i]
                bl = base_lambdas[i]
                r_train = train_rotations_list[i]
                unseen = unseen_flags[i]
                u_guard = unseen_guarded[i]

                yarn_gamma_dec: Decimal | None = None
                yarn_band: str | None = None
                yarn_band_guard = False
                llama3_smooth_dec: Decimal | None = None
                llama3_band: str | None = None
                llama3_band_guard = False
                longrope_factor_dec: Decimal | None = None

                if method == "unscaled":
                    eff_theta = bt
                elif method == "linear_pi":
                    eff_theta = ctx.divide(bt, s)
                elif method == "ntk_aware":
                    if ntk_step_dec is None:
                        raise RuntimeError("ntk_step_dec was not precomputed")
                    if i == 0:
                        ntk_theta_cur = Decimal(1)
                    else:
                        ntk_theta_cur = ctx.multiply(ntk_theta_cur, ntk_step_dec)
                    eff_theta = ntk_theta_cur
                elif method == "yarn":
                    alpha_scale = max(abs(alpha), Decimal(1))
                    beta_scale = max(abs(beta), Decimal(1))
                    yarn_band_guard = (
                        ctx.divide(abs(ctx.subtract(r_train, alpha)), alpha_scale) <= GUARD_REL
                        or ctx.divide(abs(ctx.subtract(r_train, beta)), beta_scale) <= GUARD_REL
                    )
                    if r_train < alpha:
                        yarn_gamma_dec = Decimal(0)
                        yarn_band = "low_freq_interpolated"
                    elif r_train > beta:
                        yarn_gamma_dec = Decimal(1)
                        yarn_band = "high_freq_unscaled"
                    else:
                        yarn_gamma_dec = ctx.divide(ctx.subtract(r_train, alpha), ramp_width)
                        yarn_band = "mid_freq_ramp"
                    term_low = ctx.multiply(
                        ctx.subtract(Decimal(1), yarn_gamma_dec),
                        ctx.divide(bt, s),
                    )
                    term_high = ctx.multiply(yarn_gamma_dec, bt)
                    eff_theta = ctx.add(term_low, term_high)
                elif method == "llama3_smooth":
                    llama3_band_guard = (
                        _rel_margin_guarded(bl, llama3_lam_high, ctx)
                        or _rel_margin_guarded(bl, llama3_lam_low, ctx)
                    )
                    if bl < llama3_lam_high:
                        llama3_smooth_dec = Decimal(1)
                        llama3_band = "high_freq_unscaled"
                    elif bl > llama3_lam_low:
                        llama3_smooth_dec = Decimal(0)
                        llama3_band = "low_freq_scaled"
                    else:
                        raw_sm = ctx.divide(ctx.subtract(r_train, llama3_low), llama3_band_width)
                        if raw_sm < 0:
                            raw_sm = Decimal(0)
                        elif raw_sm > 1:
                            raw_sm = Decimal(1)
                        llama3_smooth_dec = raw_sm
                        llama3_band = "mid_freq_smooth"
                    if llama3_eff_factor_dec == Decimal(1):
                        eff_theta = bt
                    elif llama3_band == "high_freq_unscaled":
                        eff_theta = bt
                    elif llama3_band == "low_freq_scaled":
                        eff_theta = ctx.divide(bt, llama3_eff_factor_dec)
                    else:
                        term_low = ctx.multiply(
                            ctx.subtract(Decimal(1), llama3_smooth_dec),
                            ctx.divide(bt, llama3_eff_factor_dec),
                        )
                        term_high = ctx.multiply(llama3_smooth_dec, bt)
                        eff_theta = ctx.add(term_low, term_high)
                elif method == "dynamic_ntk":
                    if dyn_ntk_step_dec is None:
                        raise RuntimeError("dyn_ntk_step_dec was not precomputed")
                    if i == 0:
                        dyn_ntk_theta_cur = Decimal(1)
                    else:
                        dyn_ntk_theta_cur = ctx.multiply(dyn_ntk_theta_cur, dyn_ntk_step_dec)
                    eff_theta = dyn_ntk_theta_cur
                elif method == "longrope":
                    if longrope_factors_dec is not None:
                        longrope_factor_dec = longrope_factors_dec[i]
                    else:
                        if r_train < alpha:
                            gamma_lr = Decimal(0)
                        elif r_train > beta:
                            gamma_lr = Decimal(1)
                        else:
                            gamma_lr = ctx.divide(ctx.subtract(r_train, alpha), ramp_width)
                        if s == Decimal(1):
                            longrope_factor_dec = Decimal(1)
                        else:
                            longrope_factor_dec = self._pow(s, ctx.subtract(Decimal(1), gamma_lr))
                    eff_theta = ctx.divide(bt, longrope_factor_dec)
                else:
                    raise ValueError(f"unknown method: {method}")

                eff_lam = ctx.divide(self.two_pi, eff_theta)
                ext_rot = ctx.divide(l_ext_dec, eff_lam)
                delta_phi = ctx.multiply(stride_dec, eff_theta)
                base_stride_phi = ctx.multiply(stride_dec, bt)

                if delta_phi <= self.pi:
                    folded = delta_phi
                else:
                    rem = ctx.add(delta_phi, self.pi) % self.two_pi
                    folded = abs(ctx.subtract(rem, self.pi))

                adj_cos = self._cos(delta_phi)
                comp_ratio = ctx.divide(bt, eff_theta)
                rho = ctx.divide(
                    ctx.multiply(l_ext_dec, eff_theta),
                    ctx.multiply(l_train_dec, bt),
                )
                ext_max_phase = ctx.multiply(l_ext_m1, eff_theta)
                wraps_exact = ctx.divide(l_ext_m1, eff_lam)
                ext_wraps = int(wraps_exact.to_integral_value(rounding=decimal.ROUND_FLOOR))
                wraps_nearest = wraps_exact.to_integral_value(rounding=decimal.ROUND_HALF_EVEN)
                wraps_guard = abs(ctx.subtract(wraps_exact, wraps_nearest)) <= ctx.multiply(
                    GUARD_REL, max(Decimal(1), abs(wraps_exact))
                )

                ood = unseen and (rho > OOD_THRESHOLD)
                ood_guard = u_guard or (abs(ctx.subtract(rho, OOD_THRESHOLD)) <= OOD_GUARD_ABS)

                nyquist = delta_phi >= self.pi
                nyquist_guard = _rel_margin_guarded(delta_phi, self.pi, ctx)

                below = delta_phi < min_phase_sep
                below_guard = _rel_margin_guarded(delta_phi, min_phase_sep, ctx)

                base_below = base_stride_phi < min_phase_sep
                base_below_guard = _rel_margin_guarded(base_stride_phi, min_phase_sep, ctx)

                collapse = (not base_below) and below
                collapse_guard = base_below_guard or below_guard

                if unseen:
                    unseen_pairs.append(i)
                    if not has_unseen or rho > max_ood_rho:
                        max_ood_rho = rho
                        has_unseen = True
                if ood:
                    ood_pairs.append(i)
                if nyquist:
                    nyquist_pairs.append(i)
                if below:
                    below_pairs.append(i)
                if collapse:
                    collapse_pairs.append(i)

                if max_delta is None or delta_phi > max_delta:
                    max_delta = delta_phi
                if min_delta is None or delta_phi < min_delta:
                    min_delta = delta_phi
                if max_comp is None or comp_ratio > max_comp:
                    max_comp = comp_ratio

                pair_entry: dict[str, Any] = {
                    "pair_index": i,
                    "effective_theta": _dec_to_f64(eff_theta),
                    "effective_lambda": _dec_to_f64(eff_lam),
                    "ext_rotations": _dec_to_f64(ext_rot),
                    "delta_phi": _dec_to_f64(delta_phi),
                    "folded_alias_rad": _dec_to_f64(folded),
                    "adj_cosine": _dec_to_f64(adj_cos),
                    "compression_ratio": _dec_to_f64(comp_ratio),
                    "phase_excursion_ratio": _dec_to_f64(rho),
                    "ext_max_phase_rad": _dec_to_f64(ext_max_phase),
                    "ext_full_wraps": ext_wraps,
                    "ood_phase_extrapolated": ood,
                    "nyquist_aliased": nyquist,
                    "below_min_phase_sep": below,
                    "compression_induced_collapse": collapse,
                    "inherently_sub_threshold": base_below,
                    "guarded": {
                        "ext_full_wraps": wraps_guard,
                        "ood_phase_extrapolated": ood_guard,
                        "nyquist_aliased": nyquist_guard,
                        "below_min_phase_sep": below_guard,
                        "compression_induced_collapse": collapse_guard,
                        "inherently_sub_threshold": base_below_guard,
                        "yarn_band": yarn_band_guard,
                        "llama3_band": llama3_band_guard,
                    },
                }
                if method == "yarn":
                    if yarn_gamma_dec is None or yarn_band is None:
                        raise RuntimeError("yarn pair fields missing")
                    pair_entry["yarn_gamma"] = _dec_to_f64(yarn_gamma_dec)
                    pair_entry["yarn_band"] = yarn_band
                elif method == "llama3_smooth":
                    if llama3_smooth_dec is None or llama3_band is None:
                        raise RuntimeError("llama3 pair fields missing")
                    pair_entry["llama3_smooth_factor"] = _dec_to_f64(llama3_smooth_dec)
                    pair_entry["llama3_band"] = llama3_band
                elif method == "longrope":
                    if longrope_factor_dec is None:
                        raise RuntimeError("longrope_factor missing")
                    pair_entry["longrope_factor"] = _dec_to_f64(longrope_factor_dec)
                pairs_out.append(pair_entry)

            summary = {
                "pair_count": pair_count,
                "unseen_base_wavelength_pairs": unseen_pairs,
                "ood_phase_extrapolated_pairs": ood_pairs,
                "nyquist_aliased_pairs": nyquist_pairs,
                "below_min_phase_sep_pairs": below_pairs,
                "compression_induced_collapse_pairs": collapse_pairs,
                "all_pairs_collapsed": len(below_pairs) == pair_count,
                "max_delta_phi": _dec_to_f64(max_delta if max_delta is not None else Decimal(0)),
                "min_delta_phi": _dec_to_f64(min_delta if min_delta is not None else Decimal(0)),
                "max_compression_ratio": _dec_to_f64(max_comp if max_comp is not None else Decimal(1)),
                "max_ood_phase_excursion_ratio": _dec_to_f64(max_ood_rho if has_unseen else Decimal(1)),
            }

            m_entry: dict[str, Any] = {
                "method": method,
                "extension_factor": _dec_to_f64(s),
                "summary": summary,
                "pairs": pairs_out,
            }
            if method == "ntk_aware":
                if ntk_scaled_base_dec is None:
                    raise RuntimeError("ntk_scaled_base_dec missing")
                m_entry["ntk_scaled_base"] = _dec_to_f64(ntk_scaled_base_dec)
            elif method == "yarn":
                if yarn_mscale_dec is None or yarn_mscale_sq_dec is None:
                    raise RuntimeError("yarn mscale missing")
                m_entry["yarn_mscale"] = _dec_to_f64(yarn_mscale_dec)
                m_entry["yarn_mscale_sq"] = _dec_to_f64(yarn_mscale_sq_dec)
            elif method == "llama3_smooth":
                m_entry["llama3_factor"] = _dec_to_f64(llama3_eff_factor_dec)
            elif method == "dynamic_ntk":
                if dyn_ntk_scaled_base_dec is None:
                    raise RuntimeError("dyn_ntk_scaled_base_dec missing")
                m_entry["dynamic_ntk_alpha"] = _dec_to_f64(dyn_ntk_alpha)
                m_entry["dynamic_ntk_scaled_base"] = _dec_to_f64(dyn_ntk_scaled_base_dec)
            elif method == "longrope":
                if longrope_mscale_dec is None or longrope_mscale_sq_dec is None:
                    raise RuntimeError("longrope mscale missing")
                m_entry["longrope_mscale"] = _dec_to_f64(longrope_mscale_dec)
                m_entry["longrope_mscale_sq"] = _dec_to_f64(longrope_mscale_sq_dec)
            methods_out[method] = m_entry

        return {
            "base_spectrum": base_spectrum,
            "methods": methods_out,
        }

    def _eval_sink_scaled(
        self,
        w_f64: list[float],
        mass_thresh: Decimal,
        ent_thresh: Decimal,
    ) -> dict[str, Any]:
        ctx = self.ctx
        w = [Decimal(v) for v in w_f64]
        n = len(w)

        top1_idx = 0
        for idx in range(1, n):
            if w[idx] > w[top1_idx]:
                top1_idx = idx
        max_logit = w[top1_idx]

        top1_guard = False
        max_scale = max(abs(max_logit), Decimal(1))
        for idx in range(n):
            if idx != top1_idx and w[idx] != max_logit:
                if ctx.divide(abs(ctx.subtract(max_logit, w[idx])), max_scale) <= GUARD_REL:
                    top1_guard = True
                    break

        s_rest = Decimal(0)
        for idx, wj in enumerate(w):
            if idx != top1_idx:
                u = ctx.subtract(wj, max_logit)
                e = _flush_subnormal_dec(ctx.exp(u))
                s_rest = ctx.add(s_rest, e)
        s_rest = _flush_subnormal_dec(s_rest)

        ln_s = _flush_subnormal_dec(ctx.ln(ctx.add(Decimal(1), s_rest)))
        log_sum_exp = _flush_subnormal_dec(ctx.add(max_logit, ln_s))

        probs: list[Decimal] = []
        entropy = Decimal(0)
        hhi = Decimal(0)
        for wj in w:
            u = ctx.subtract(wj, max_logit)
            log_p = ctx.subtract(u, ln_s)
            p = _flush_subnormal_dec(ctx.exp(log_p))
            probs.append(p)
            hhi = ctx.add(hhi, ctx.multiply(p, p))
            if p > 0:
                entropy = ctx.subtract(entropy, ctx.multiply(p, log_p))

        max_entropy = ctx.ln(Decimal(n)) if n > 1 else Decimal(0)
        if entropy < 0:
            entropy = Decimal(0)
        if entropy > max_entropy:
            entropy = max_entropy
        entropy = _flush_subnormal_dec(entropy)

        if n > 1:
            norm_entropy = ctx.divide(entropy, max_entropy)
            if norm_entropy < 0:
                norm_entropy = Decimal(0)
            if norm_entropy > 1:
                norm_entropy = Decimal(1)
            norm_entropy = _flush_subnormal_dec(norm_entropy)
        else:
            norm_entropy = Decimal(0)

        eff_support = ctx.exp(entropy)
        if eff_support < 1:
            eff_support = Decimal(1)
        if eff_support > Decimal(n):
            eff_support = Decimal(n)

        min_hhi = ctx.divide(Decimal(1), Decimal(n))
        if hhi < min_hhi:
            hhi = min_hhi
        if hhi > Decimal(1):
            hhi = Decimal(1)
        hhi = _flush_subnormal_dec(hhi)
        renyi2 = ctx.multiply(Decimal(-1), ctx.ln(hhi))
        if renyi2 < 0:
            renyi2 = Decimal(0)
        if renyi2 > max_entropy:
            renyi2 = max_entropy
        renyi2 = _flush_subnormal_dec(renyi2)

        if n <= 1:
            logit_gap = Decimal(0)
        else:
            second = max(w[idx] for idx in range(n) if idx != top1_idx)
            logit_gap = ctx.subtract(max_logit, second)
            if logit_gap < 0:
                logit_gap = Decimal(0)
            logit_gap = _flush_subnormal_dec(logit_gap)

        tail_mass = _flush_subnormal_dec(ctx.divide(s_rest, ctx.add(Decimal(1), s_rest)))
        top1_mass = probs[top1_idx]
        pos0_mass = probs[0]

        top1_sink = n >= 2 and top1_mass >= mass_thresh and norm_entropy <= ent_thresh
        pos0_sink = n >= 2 and pos0_mass >= mass_thresh and norm_entropy <= ent_thresh

        top1_sink_guard = n >= 2 and (
            _rel_margin_guarded(top1_mass, mass_thresh, ctx)
            or _rel_margin_guarded(norm_entropy, ent_thresh, ctx)
        )
        pos0_sink_guard = n >= 2 and (
            _rel_margin_guarded(pos0_mass, mass_thresh, ctx)
            or _rel_margin_guarded(norm_entropy, ent_thresh, ctx)
        )

        return {
            "row_len": n,
            "max_logit": _dec_to_f64(max_logit),
            "s_rest": _dec_to_f64(s_rest),
            "log_sum_exp": _dec_to_f64(log_sum_exp),
            "probabilities": [_dec_to_f64(p) for p in probs],
            "top1_index": top1_idx,
            "top1_mass": _dec_to_f64(top1_mass),
            "tail_mass": _dec_to_f64(tail_mass),
            "pos0_mass": _dec_to_f64(pos0_mass),
            "entropy_nats": _dec_to_f64(entropy),
            "max_entropy_nats": _dec_to_f64(max_entropy),
            "normalized_entropy": _dec_to_f64(norm_entropy),
            "effective_support": _dec_to_f64(eff_support),
            "hhi_concentration": _dec_to_f64(hhi),
            "renyi2_entropy_nats": _dec_to_f64(renyi2),
            "top1_top2_logit_gap": _dec_to_f64(logit_gap),
            "top1_sink_flag": top1_sink,
            "pos0_sink_flag": pos0_sink,
            "guarded": {
                "top1_index": top1_guard,
                "top1_sink_flag": top1_sink_guard,
                "pos0_sink_flag": pos0_sink_guard,
            },
        }

    def eval_sink(self, row: dict[str, Any]) -> dict[str, Any]:
        logits_f64 = [float(z) for z in row["logits"]]
        scale_f64 = float(row.get("logit_scale", 1.0))
        mass_thresh = Decimal(float(row.get("sink_mass_threshold", 0.5)))
        ent_thresh = Decimal(float(row.get("sink_norm_entropy_threshold", 0.5)))
        w_f64 = [_flush_subnormal_f64(scale_f64 * z) for z in logits_f64]
        return self._eval_sink_scaled(w_f64, mass_thresh, ent_thresh)

    def eval_spectral(self, case: dict[str, Any]) -> dict[str, Any]:
        """Evaluates spectral kernel, band energies, cancellation-free rank, and causal
        coupled sink rows using mirrored binary64 products from Rust-emitted theta_eff.
        Enforces the hard 50,000-evaluation per-config trig cap (cos + sin).
        """
        ctx = self.ctx
        trig_start = self.trig_eval_count
        spec = case["spec"]
        d = int(spec["d"])
        pair_count = d // 2
        l_train = int(spec["l_train"])
        l_ext = int(spec["l_ext"])
        alpha = float(spec.get("alpha", 1.0))
        beta = float(spec.get("beta", 32.0))
        stride = int(spec.get("position_stride", 1))
        lag_samples = int(spec.get("lag_samples", 256))
        mainlobe_radius = spec.get("mainlobe_radius", None)
        collision_threshold = Decimal(float(spec.get("collision_threshold", 0.50)))
        rope_kernel_gain = float(spec.get("rope_kernel_gain", 1.0))
        query_position = spec.get("query_position", None)
        rows = list(spec.get("rows", []))
        methods = list(spec.get("methods", ["unscaled", "linear_pi", "ntk_aware", "yarn"]))
        subsample_lags = case.get("subsample_lags", None)

        lag_grid = build_lag_grid(l_train, l_ext, lag_samples)
        max_lag = l_ext - 1

        # Partition base spectrum by training rotation bands (matching Rust).
        rope_ref = self.eval_rope(spec)
        base_bs = rope_ref["base_spectrum"]
        high_indices = [i for i, bp in enumerate(base_bs) if bp["train_rotations"] > beta]
        low_indices = [i for i, bp in enumerate(base_bs) if bp["train_rotations"] < alpha]
        mid_indices = [
            i for i, bp in enumerate(base_bs) if alpha <= bp["train_rotations"] <= beta
        ]

        rust_thetas_map: dict[str, list[float]] = case.get("rust_thetas_by_method", {})

        def check_budget() -> None:
            used = self.trig_eval_count - trig_start
            if used > MAX_SPECTRAL_TRIG_EVALS_PER_CONFIG:
                raise RuntimeError(
                    f"spectral oracle trig budget exceeded: {used} > {MAX_SPECTRAL_TRIG_EVALS_PER_CONFIG}"
                )

        def kernel_from_thetas(thetas_f64: list[float], lag: int) -> Decimal:
            if lag == 0:
                return Decimal(1)
            lag_f = float(lag)
            total = Decimal(0)
            for th in thetas_f64:
                arg = _flush_subnormal_f64(lag_f * th)
                total = ctx.add(total, self._cos(Decimal(arg)))
            check_budget()
            val = ctx.divide(total, Decimal(pair_count))
            if val < Decimal(-1):
                val = Decimal(-1)
            elif val > Decimal(1):
                val = Decimal(1)
            return _flush_subnormal_dec(val)

        baseline_rows = [self.eval_sink(r) for r in rows]
        max_row_len = max((len(r["logits"]) for r in rows), default=0)
        cache_bounds: tuple[int, int] | None = None
        if max_row_len > 0:
            span = max_row_len - 1
            if query_position is not None:
                cache_bounds = (int(query_position) - span, int(query_position))
            else:
                cache_bounds = (0, span)

        k_floor = Decimal(8 * pair_count) * Decimal(F64_EPS)
        methods_out: dict[str, Any] = {}

        for method in methods:
            if method in rust_thetas_map:
                thetas_f64 = [float(x) for x in rust_thetas_map[method]]
            else:
                thetas_f64 = [
                    float(p["effective_theta"]) for p in rope_ref["methods"][method]["pairs"]
                ]

            # Effective spectral rank using mirrored binary64 half-angle arguments.
            stride_f = float(stride)
            weights: list[Decimal] = []
            weight_sum = Decimal(0)
            for th in thetas_f64:
                dphi = _flush_subnormal_f64(stride_f * th)
                half = _flush_subnormal_f64(0.5 * dphi)
                sv = self._sin(Decimal(half))
                wv = _flush_subnormal_dec(ctx.multiply(Decimal(2), ctx.multiply(sv, sv)))
                weights.append(wv)
                weight_sum = ctx.add(weight_sum, wv)
            check_budget()
            weight_sum = _flush_subnormal_dec(weight_sum)
            if weight_sum == 0:
                eff_rank = Decimal(0)
            else:
                sum_sq = Decimal(0)
                for wv in weights:
                    pr = ctx.divide(wv, weight_sum)
                    sum_sq = ctx.add(sum_sq, ctx.multiply(pr, pr))
                sum_sq = _flush_subnormal_dec(sum_sq)
                if sum_sq == 0:
                    eff_rank = Decimal(0)
                else:
                    eff_rank = ctx.divide(Decimal(1), sum_sq)
                    if eff_rank < Decimal(1):
                        eff_rank = Decimal(1)
                    elif eff_rank > Decimal(pair_count):
                        eff_rank = Decimal(pair_count)
                    eff_rank = _flush_subnormal_dec(eff_rank)

            if subsample_lags is not None:
                sub_curve = [
                    {"lag": int(lg), "kernel_value": _dec_to_f64(kernel_from_thetas(thetas_f64, int(lg)))}
                    for lg in subsample_lags
                ]
                methods_out[method] = {
                    "method": method,
                    "subsampled": True,
                    "effective_spectral_rank": _dec_to_f64(eff_rank),
                    "sampled_curve": sub_curve,
                }
                continue

            p_dec = Decimal(pair_count)
            lag_count_dec = Decimal(len(lag_grid))
            sampled_curve_dec: list[tuple[int, Decimal]] = []
            sum_sq_k = Decimal(0)
            sum_sq_h = Decimal(0)
            sum_sq_m = Decimal(0)
            sum_sq_l = Decimal(0)

            for lag in lag_grid:
                lag_f = float(lag)
                cos_vals: list[Decimal] = []
                for th in thetas_f64:
                    arg = _flush_subnormal_f64(lag_f * th)
                    cos_vals.append(self._cos(Decimal(arg)))
                check_budget()

                sum_all = Decimal(0)
                for cv in cos_vals:
                    sum_all = ctx.add(sum_all, cv)
                k_val = ctx.divide(sum_all, p_dec)
                if k_val < Decimal(-1):
                    k_val = Decimal(-1)
                elif k_val > Decimal(1):
                    k_val = Decimal(1)
                k_val = _flush_subnormal_dec(k_val)
                sampled_curve_dec.append((lag, k_val))
                sum_sq_k = ctx.add(sum_sq_k, ctx.multiply(k_val, k_val))

                sh = Decimal(0)
                for idx in high_indices:
                    sh = ctx.add(sh, cos_vals[idx])
                sm = Decimal(0)
                for idx in mid_indices:
                    sm = ctx.add(sm, cos_vals[idx])
                sl = Decimal(0)
                for idx in low_indices:
                    sl = ctx.add(sl, cos_vals[idx])
                bh = ctx.divide(sh, p_dec)
                bm = ctx.divide(sm, p_dec)
                bl = ctx.divide(sl, p_dec)
                sum_sq_h = ctx.add(sum_sq_h, ctx.multiply(bh, bh))
                sum_sq_m = ctx.add(sum_sq_m, ctx.multiply(bm, bm))
                sum_sq_l = ctx.add(sum_sq_l, ctx.multiply(bl, bl))

            mean_sq_k = _flush_subnormal_dec(min(Decimal(1), max(Decimal(0), ctx.divide(sum_sq_k, lag_count_dec))))
            hi_e = _flush_subnormal_dec(min(Decimal(1), max(Decimal(0), ctx.divide(sum_sq_h, lag_count_dec))))
            mid_e = _flush_subnormal_dec(min(Decimal(1), max(Decimal(0), ctx.divide(sum_sq_m, lag_count_dec))))
            low_e = _flush_subnormal_dec(min(Decimal(1), max(Decimal(0), ctx.divide(sum_sq_l, lag_count_dec))))

            mainlobe_guard = False
            if mainlobe_radius is not None:
                eff_mainlobe = int(mainlobe_radius)
            else:
                half_thresh = ctx.multiply(Decimal("0.5"), collision_threshold)
                eff_mainlobe = max_lag + 1
                for lg, kv in sampled_curve_dec:
                    if abs(ctx.subtract(kv, half_thresh)) <= k_floor:
                        mainlobe_guard = True
                    if kv < half_thresh:
                        eff_mainlobe = lg + 1
                        break

            sidelobes = [(lg, kv) for (lg, kv) in sampled_curve_dec if lg >= eff_mainlobe]
            peak_sl_abs = Decimal(0)
            peak_sl_lag: int | None = None
            peak_lag_guard = mainlobe_guard
            coll_count = 0
            coll_guard = mainlobe_guard
            for lg, kv in sidelobes:
                ak = abs(kv)
                if peak_sl_lag is None or ak > peak_sl_abs:
                    peak_sl_abs = ak
                    peak_sl_lag = lg
                if abs(ctx.subtract(kv, collision_threshold)) <= k_floor:
                    coll_guard = True
                if kv >= collision_threshold:
                    coll_count += 1
            if peak_sl_lag is not None:
                for lg, kv in sidelobes:
                    if lg != peak_sl_lag and abs(ctx.subtract(peak_sl_abs, abs(kv))) <= k_floor:
                        peak_lag_guard = True
                        break

            top_sorted = sorted(sidelobes, key=lambda pair: (-pair[1], pair[0]))[:16]
            top_order_guard = mainlobe_guard
            for i in range(len(top_sorted) - 1):
                if abs(ctx.subtract(top_sorted[i][1], top_sorted[i + 1][1])) <= k_floor:
                    top_order_guard = True
                    break

            coupled_rows_out = []
            sink_induced_rows = 0
            if cache_bounds is not None:
                lag_start, lag_end = cache_bounds
                k_cache = [
                    kernel_from_thetas(thetas_f64, lg) for lg in range(lag_start, lag_end + 1)
                ]
                for ridx, row_spec in enumerate(rows):
                    logits_f64 = [float(z) for z in row_spec["logits"]]
                    scale_f64 = float(row_spec.get("logit_scale", 1.0))
                    mass_t = Decimal(float(row_spec.get("sink_mass_threshold", 0.5)))
                    ent_t = Decimal(float(row_spec.get("sink_norm_entropy_threshold", 0.5)))
                    n = len(logits_f64)
                    q = int(query_position) if query_position is not None else (n - 1)
                    w_coupled: list[float] = []
                    for j, z in enumerate(logits_f64):
                        dist = q - j
                        k_f = _dec_to_f64(k_cache[dist - lag_start])
                        b_f = _flush_subnormal_f64(rope_kernel_gain * k_f)
                        w_coupled.append(_flush_subnormal_f64(scale_f64 * z + b_f))
                    c_rep = self._eval_sink_scaled(w_coupled, mass_t, ent_t)
                    b_rep = baseline_rows[ridx]
                    d_pos0 = _flush_subnormal_f64(c_rep["pos0_mass"] - b_rep["pos0_mass"])
                    d_ent = _flush_subnormal_f64(c_rep["entropy_nats"] - b_rep["entropy_nats"])
                    amp_ratio = (
                        _flush_subnormal_f64(c_rep["pos0_mass"] / b_rep["pos0_mass"])
                        if b_rep["pos0_mass"] > 0.0
                        else None
                    )
                    sink_ind = (not b_rep["pos0_sink_flag"]) and c_rep["pos0_sink_flag"]
                    if sink_ind:
                        sink_induced_rows += 1
                    sink_ind_guard = (
                        b_rep["guarded"]["pos0_sink_flag"] or c_rep["guarded"]["pos0_sink_flag"]
                    )
                    coupled_rows_out.append({
                        "row_id": row_spec["row_id"],
                        "row_len": n,
                        "query_position": q,
                        "baseline_pos0_mass": b_rep["pos0_mass"],
                        "coupled_pos0_mass": c_rep["pos0_mass"],
                        "delta_pos0_mass": d_pos0,
                        "baseline_entropy_nats": b_rep["entropy_nats"],
                        "coupled_entropy_nats": c_rep["entropy_nats"],
                        "delta_entropy_nats": d_ent,
                        "sink_amplification_ratio": amp_ratio,
                        "baseline_hhi": b_rep["hhi_concentration"],
                        "coupled_hhi": c_rep["hhi_concentration"],
                        "baseline_renyi2_nats": b_rep["renyi2_entropy_nats"],
                        "coupled_renyi2_nats": c_rep["renyi2_entropy_nats"],
                        "baseline_top1_top2_logit_gap": b_rep["top1_top2_logit_gap"],
                        "coupled_top1_top2_logit_gap": c_rep["top1_top2_logit_gap"],
                        "baseline_top1_sink_flag": b_rep["top1_sink_flag"],
                        "baseline_pos0_sink_flag": b_rep["pos0_sink_flag"],
                        "coupled_pos0_sink_flag": c_rep["pos0_sink_flag"],
                        "sink_induced_flag": sink_ind,
                        "guarded": {"sink_induced_flag": sink_ind_guard},
                    })

            methods_out[method] = {
                "method": method,
                "subsampled": False,
                "lag_count": len(lag_grid),
                "effective_mainlobe_radius": eff_mainlobe,
                "mean_sq_kernel_energy": _dec_to_f64(mean_sq_k),
                "peak_sidelobe_abs": _dec_to_f64(peak_sl_abs),
                "peak_sidelobe_lag": peak_sl_lag,
                "high_freq_band_energy": _dec_to_f64(hi_e),
                "mid_freq_band_energy": _dec_to_f64(mid_e),
                "low_freq_band_energy": _dec_to_f64(low_e),
                "effective_spectral_rank": _dec_to_f64(eff_rank),
                "collision_lag_count": coll_count,
                "top_collision_lags": [
                    {"lag": lg, "kernel_value": _dec_to_f64(kv)} for lg, kv in top_sorted
                ],
                "sampled_curve": [
                    {"lag": lg, "kernel_value": _dec_to_f64(kv)} for lg, kv in sampled_curve_dec
                ],
                "sink_induced_rows": sink_induced_rows,
                "coupled_sink_rows": coupled_rows_out,
                "guarded": {
                    "effective_mainlobe_radius": mainlobe_guard,
                    "collision_lag_count": coll_guard,
                    "peak_sidelobe_lag": peak_lag_guard,
                    "top_collision_lags": top_order_guard,
                },
            }

        return {
            "lag_grid": lag_grid,
            "trig_evals_used": self.trig_eval_count - trig_start,
            "spectral_methods": methods_out,
        }


def _check_float_tol(
    field: str,
    actual: float,
    expected: float,
    *,
    delta_phi: float = 0.0,
    r_train: float = 0.0,
    ramp_width: float = 1.0,
    max_logit: float = 0.0,
    pair_count: int = 1,
    kernel_gain: float = 1.0,
) -> tuple[bool, float, float]:
    """Per-field float comparator. Returns (ok, abs_err, rel_err)."""
    if not math.isfinite(actual):
        return False, float("inf"), float("inf")
    if actual != 0.0 and abs(actual) < 2.0 ** (-1022):
        return False, float("inf"), float("inf")
    if actual == 0.0 and math.copysign(1.0, actual) < 0.0:
        return False, float("inf"), float("inf")

    abs_err = abs(actual - expected)
    rel_err = abs_err / abs(expected) if expected != 0.0 else (0.0 if actual == 0.0 else float("inf"))

    abs_floor = 0.0
    if field in ("adj_cosine", "folded_alias_rad") and delta_phi <= 64.0:
        abs_floor = 1e-13
    elif field in ("yarn_gamma", "llama3_smooth_factor") and ramp_width > 0.0 and 0.0 < expected < 1.0:
        abs_floor = 4.0 * r_train * F64_EPS / ramp_width
    elif field == "log_sum_exp":
        abs_floor = 1e-15 * max(1.0, abs(max_logit))
    elif field in (
        "kernel_value",
        "peak_sidelobe_abs",
        "mean_sq_kernel_energy",
        "high_freq_band_energy",
        "mid_freq_band_energy",
        "low_freq_band_energy",
    ):
        abs_floor = 8.0 * pair_count * F64_EPS
    elif field in ("delta_pos0_mass", "delta_entropy_nats", "coupled_pos0_mass", "coupled_entropy_nats"):
        abs_floor = 16.0 * pair_count * F64_EPS * (1.0 + kernel_gain)

    if expected == 0.0 and abs_floor == 0.0:
        return actual == 0.0, abs_err, rel_err

    tol = max(1e-12 * abs(expected), abs_floor)
    return abs_err <= tol, abs_err, rel_err


def verify_fixtures(path: str) -> int:
    def reject_constant(c: str) -> None:
        raise ValueError(f"non-finite JSON constant: {c}")

    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh, parse_constant=reject_constant)

    oracle = DecimalOracle()
    failures: list[str] = []
    max_rel_unconditioned = 0.0
    max_rel_all = 0.0
    checked_floats = 0

    for fx in data["rope_fixtures"]:
        fid = fx["fixture_id"]
        inp = fx["input"]
        exp = fx["hand_derived_expectations"]
        got = oracle.eval_rope(inp)
        ramp_width = float(inp.get("beta", 32.0)) - float(inp.get("alpha", 1.0))

        exp_bs = exp["base_spectrum"]
        got_bs = got["base_spectrum"]
        if len(exp_bs) != len(got_bs):
            raise RuntimeError(f"{fid}: base_spectrum len mismatch ({len(exp_bs)} != {len(got_bs)})")
        for ep, gp in zip(exp_bs, got_bs):
            for k in ("pair_index", "unseen_base_wavelength"):
                if ep[k] != gp[k]:
                    failures.append(f"{fid} base[{ep['pair_index']}].{k}: {ep[k]} != {gp[k]}")
            for k in ("base_theta", "base_lambda", "train_rotations", "train_max_phase_rad"):
                ok, ae, re = _check_float_tol(k, ep[k], gp[k])
                checked_floats += 1
                if re < float("inf"):
                    max_rel_all = max(max_rel_all, re)
                    max_rel_unconditioned = max(max_rel_unconditioned, re)
                if not ok:
                    failures.append(f"{fid} base[{ep['pair_index']}].{k}: fixture={ep[k]} oracle={gp[k]} ae={ae} re={re}")

        for mname, em in exp["methods"].items():
            gm = got["methods"][mname]
            ok, ae, re = _check_float_tol("extension_factor", em["extension_factor"], gm["extension_factor"])
            checked_floats += 1
            if not ok:
                failures.append(f"{fid} {mname}.extension_factor: {em['extension_factor']} vs {gm['extension_factor']}")
            for extra_k in ("ntk_scaled_base", "yarn_mscale", "yarn_mscale_sq"):
                if extra_k in em:
                    ok, ae, re = _check_float_tol(extra_k, em[extra_k], gm[extra_k])
                    checked_floats += 1
                    if re < float("inf"):
                        max_rel_all = max(max_rel_all, re)
                        max_rel_unconditioned = max(max_rel_unconditioned, re)
                    if not ok:
                        failures.append(f"{fid} {mname}.{extra_k}: {em[extra_k]} vs {gm[extra_k]}")
            es, gs = em["summary"], gm["summary"]
            for k in (
                "pair_count",
                "unseen_base_wavelength_pairs",
                "ood_phase_extrapolated_pairs",
                "nyquist_aliased_pairs",
                "below_min_phase_sep_pairs",
                "compression_induced_collapse_pairs",
                "all_pairs_collapsed",
            ):
                if es[k] != gs[k]:
                    failures.append(f"{fid} {mname}.summary.{k}: {es[k]} != {gs[k]}")
            for k in ("max_delta_phi", "min_delta_phi", "max_compression_ratio", "max_ood_phase_excursion_ratio"):
                ok, ae, re = _check_float_tol(k, es[k], gs[k])
                checked_floats += 1
                if re < float("inf"):
                    max_rel_all = max(max_rel_all, re)
                    max_rel_unconditioned = max(max_rel_unconditioned, re)
                if not ok:
                    failures.append(f"{fid} {mname}.summary.{k}: {es[k]} vs {gs[k]}")
            if "pairs" in em:
                for ep, gp in zip(em["pairs"], gm["pairs"]):
                    idx = ep["pair_index"]
                    r_tr = got_bs[idx]["train_rotations"]
                    d_phi = gp["delta_phi"]
                    for k in (
                        "pair_index",
                        "ext_full_wraps",
                        "ood_phase_extrapolated",
                        "nyquist_aliased",
                        "below_min_phase_sep",
                        "compression_induced_collapse",
                        "inherently_sub_threshold",
                    ):
                        if ep[k] != gp[k]:
                            failures.append(f"{fid} {mname}.pairs[{idx}].{k}: {ep[k]} != {gp[k]}")
                    if "yarn_band" in ep and ep["yarn_band"] != gp["yarn_band"]:
                        failures.append(f"{fid} {mname}.pairs[{idx}].yarn_band: {ep['yarn_band']} != {gp['yarn_band']}")
                    float_keys = [
                        "effective_theta",
                        "effective_lambda",
                        "ext_rotations",
                        "delta_phi",
                        "folded_alias_rad",
                        "adj_cosine",
                        "compression_ratio",
                        "phase_excursion_ratio",
                        "ext_max_phase_rad",
                    ]
                    if "yarn_gamma" in ep:
                        float_keys.append("yarn_gamma")
                    for k in float_keys:
                        ok, ae, re = _check_float_tol(
                            k, ep[k], gp[k], delta_phi=d_phi, r_train=r_tr, ramp_width=ramp_width
                        )
                        checked_floats += 1
                        if re < float("inf"):
                            max_rel_all = max(max_rel_all, re)
                            if k not in ("folded_alias_rad", "adj_cosine", "yarn_gamma"):
                                max_rel_unconditioned = max(max_rel_unconditioned, re)
                        if not ok:
                            failures.append(
                                f"{fid} {mname}.pairs[{idx}].{k}: fixture={ep[k]} oracle={gp[k]} ae={ae} re={re}"
                            )

    for row in data["attention_sink_fixtures"]["rows"]:
        rid = row["row_id"]
        inp = row["input"]
        exp = row["hand_derived_expectations"]
        got = oracle.eval_sink(inp)
        for k in ("row_len", "top1_index", "top1_sink_flag", "pos0_sink_flag"):
            if exp[k] != got[k]:
                failures.append(f"{rid}.{k}: {exp[k]} != {got[k]}")
        for idx, (ep_v, gp_v) in enumerate(zip(exp["probabilities"], got["probabilities"])):
            ok, ae, re = _check_float_tol("probabilities", ep_v, gp_v)
            checked_floats += 1
            if re < float("inf"):
                max_rel_all = max(max_rel_all, re)
                max_rel_unconditioned = max(max_rel_unconditioned, re)
            if not ok:
                failures.append(f"{rid}.probabilities[{idx}]: {ep_v} vs {gp_v}")
        for k in (
            "max_logit",
            "s_rest",
            "log_sum_exp",
            "top1_mass",
            "tail_mass",
            "pos0_mass",
            "entropy_nats",
            "max_entropy_nats",
            "normalized_entropy",
            "effective_support",
        ):
            ok, ae, re = _check_float_tol(k, exp[k], got[k], max_logit=got["max_logit"])
            checked_floats += 1
            if re < float("inf"):
                max_rel_all = max(max_rel_all, re)
                if k != "log_sum_exp":
                    max_rel_unconditioned = max(max_rel_unconditioned, re)
            if not ok:
                failures.append(f"{rid}.{k}: fixture={exp[k]} oracle={got[k]} ae={ae} re={re}")

    if failures:
        for msg in failures[:30]:
            sys.stderr.write(f"FAIL: {msg}\n")
        sys.stderr.write(f"Total failures: {len(failures)}\n")
        return 1

    print(
        f"OK: verified {checked_floats} float fields across F-01..F-09 against 400-digit Decimal oracle "
        f"(max_rel_unconditioned={max_rel_unconditioned:.3e}, max_rel_all={max_rel_all:.3e})"
    )
    return 0


def verify_v02_fixtures(path: str) -> int:
    def reject_constant(c: str) -> None:
        raise ValueError(f"non-finite JSON constant: {c}")

    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh, parse_constant=reject_constant)

    oracle = DecimalOracle()
    failures: list[str] = []
    checked_floats = 0

    for fx in data.get("rope_v02_fixtures", []):
        fid = fx["fixture_id"]
        inp = fx["input"]
        exp = fx["expected"]
        got = oracle.eval_rope(inp)
        yarn_rw = float(inp.get("beta", 32.0)) - float(inp.get("alpha", 1.0))
        l3_rw = float(inp.get("llama3_high_freq_factor", 4.0)) - float(inp.get("llama3_low_freq_factor", 1.0))
        got_bs = got["base_spectrum"]

        for mname, em in exp["methods"].items():
            gm = got["methods"][mname]
            for extra_k in (
                "extension_factor",
                "ntk_scaled_base",
                "yarn_mscale",
                "yarn_mscale_sq",
                "llama3_factor",
                "dynamic_ntk_alpha",
                "dynamic_ntk_scaled_base",
                "longrope_mscale",
                "longrope_mscale_sq",
            ):
                if extra_k in em:
                    ok, ae, re = _check_float_tol(extra_k, em[extra_k], gm[extra_k])
                    checked_floats += 1
                    if not ok:
                        failures.append(f"{fid} {mname}.{extra_k}: {em[extra_k]} vs {gm[extra_k]} ae={ae} re={re}")
            es, gs = em["summary"], gm["summary"]
            for k in (
                "pair_count",
                "unseen_base_wavelength_pairs",
                "ood_phase_extrapolated_pairs",
                "nyquist_aliased_pairs",
                "below_min_phase_sep_pairs",
                "compression_induced_collapse_pairs",
                "all_pairs_collapsed",
            ):
                if es[k] != gs[k]:
                    failures.append(f"{fid} {mname}.summary.{k}: {es[k]} != {gs[k]}")
            for k in ("max_delta_phi", "min_delta_phi", "max_compression_ratio", "max_ood_phase_excursion_ratio"):
                ok, ae, re = _check_float_tol(k, es[k], gs[k])
                checked_floats += 1
                if not ok:
                    failures.append(f"{fid} {mname}.summary.{k}: {es[k]} vs {gs[k]}")
            if "pairs" in em:
                for ep in em["pairs"]:
                    idx = ep["pair_index"]
                    gp = gm["pairs"][idx]
                    r_tr = got_bs[idx]["train_rotations"]
                    d_phi = gp["delta_phi"]
                    for k in ("yarn_band", "llama3_band"):
                        if k in ep and ep[k] != gp[k]:
                            failures.append(f"{fid} {mname}.pairs[{idx}].{k}: {ep[k]} != {gp[k]}")
                    for k in (
                        "effective_theta",
                        "effective_lambda",
                        "delta_phi",
                        "compression_ratio",
                        "phase_excursion_ratio",
                        "yarn_gamma",
                        "llama3_smooth_factor",
                        "longrope_factor",
                    ):
                        if k in ep:
                            rw = l3_rw if k == "llama3_smooth_factor" else yarn_rw
                            ok, ae, re = _check_float_tol(
                                k, ep[k], gp[k], delta_phi=d_phi, r_train=r_tr, ramp_width=rw
                            )
                            checked_floats += 1
                            if not ok:
                                failures.append(f"{fid} {mname}.pairs[{idx}].{k}: {ep[k]} vs {gp[k]} ae={ae} re={re}")

    for sfx in data.get("spectral_v02_fixtures", []):
        fid = sfx["fixture_id"]
        inp = sfx["input"]
        exp = sfx["expected"]
        got = oracle.eval_spectral({"spec": inp})
        p_cnt = int(inp["d"]) // 2
        gain = float(inp.get("rope_kernel_gain", 1.0))
        for mname, em in exp["spectral_methods"].items():
            gm = got["spectral_methods"][mname]
            for dk in ("lag_count", "effective_mainlobe_radius", "collision_lag_count", "peak_sidelobe_lag", "sink_induced_rows"):
                if dk in em and em[dk] != gm[dk]:
                    failures.append(f"{fid} {mname}.{dk}: {em[dk]} != {gm[dk]}")
            for fk in (
                "mean_sq_kernel_energy",
                "peak_sidelobe_abs",
                "high_freq_band_energy",
                "mid_freq_band_energy",
                "low_freq_band_energy",
                "effective_spectral_rank",
            ):
                if fk in em:
                    ok, ae, re = _check_float_tol(
                        fk, em[fk], gm[fk], pair_count=p_cnt, kernel_gain=gain
                    )
                    checked_floats += 1
                    if not ok:
                        failures.append(f"{fid} {mname}.{fk}: {em[fk]} vs {gm[fk]} ae={ae} re={re}")
            if "coupled_sink_rows" in em:
                for er, gr in zip(em["coupled_sink_rows"], gm["coupled_sink_rows"]):
                    for dk in ("row_id", "query_position", "sink_induced_flag", "baseline_top1_sink_flag"):
                        if er[dk] != gr[dk]:
                            failures.append(f"{fid} {mname}.{er['row_id']}.{dk}: {er[dk]} != {gr[dk]}")
                    if (er.get("sink_amplification_ratio") is None) != (gr.get("sink_amplification_ratio") is None):
                        failures.append(f"{fid} {mname}.{er['row_id']}.sink_amplification_ratio nullness mismatch")
                    for fk in (
                        "baseline_pos0_mass",
                        "coupled_pos0_mass",
                        "delta_pos0_mass",
                        "baseline_entropy_nats",
                        "coupled_entropy_nats",
                        "delta_entropy_nats",
                        "baseline_hhi",
                        "coupled_hhi",
                        "baseline_renyi2_nats",
                        "coupled_renyi2_nats",
                    ):
                        ok, ae, re = _check_float_tol(
                            fk, er[fk], gr[fk], pair_count=p_cnt, kernel_gain=gain
                        )
                        checked_floats += 1
                        if not ok:
                            failures.append(f"{fid} {mname}.{er['row_id']}.{fk}: {er[fk]} vs {gr[fk]} ae={ae} re={re}")

    if failures:
        for msg in failures[:30]:
            sys.stderr.write(f"FAIL: {msg}\n")
        sys.stderr.write(f"Total failures: {len(failures)}\n")
        return 1

    print(
        f"OK: verified {checked_floats} v0.2 float fields against 400-digit Decimal oracle "
        f"(trig_evals={oracle.trig_eval_count})"
    )
    return 0


def run_batch() -> int:
    payload = json.load(sys.stdin)
    oracle = DecimalOracle()
    out: dict[str, Any] = {
        "rope_results": [oracle.eval_rope(c) for c in payload.get("rope_cases", [])],
        "sink_results": [oracle.eval_sink(c) for c in payload.get("sink_cases", [])],
    }
    if "spectral_cases" in payload:
        out["spectral_results"] = [
            oracle.eval_spectral(c) for c in payload.get("spectral_cases", [])
        ]
        out["total_trig_evals"] = oracle.trig_eval_count
    json.dump(out, sys.stdout, allow_nan=False)
    sys.stdout.write("\n")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="400-digit Decimal reference oracle for rope-sink-probe")
    parser.add_argument("--verify-fixtures", metavar="PATH", help="Verify fixtures.json against the 400-digit oracle")
    parser.add_argument("--verify-v02-fixtures", metavar="PATH", help="Verify v02_fixtures.json against the 400-digit oracle")
    parser.add_argument("--batch", action="store_true", help="Evaluate JSON batch from stdin")
    args = parser.parse_args()
    if args.verify_fixtures:
        return verify_fixtures(args.verify_fixtures)
    if args.verify_v02_fixtures:
        return verify_v02_fixtures(args.verify_v02_fixtures)
    if args.batch:
        return run_batch()
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
