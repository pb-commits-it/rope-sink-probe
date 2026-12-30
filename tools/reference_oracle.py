#!/usr/bin/env python3
"""Independent 400-digit stdlib-only Python Decimal reference oracle for rope-sink-probe.

Computes exact RoPE scaling spectra (unscaled, linear_pi, ntk_aware, yarn) and
synthetic attention-sink softmax diagnostics in 400-digit arbitrary-precision
Decimal arithmetic (Machin-series pi, range-reduced Taylor cos), completely
independent of IEEE-754 binary64 libm.

Numerical conventions:
  - Subnormal flush: Sink rows consume exact binary64-rounded scaled logits fl(scale * z_j)
                     with subnormal flushing (< 2^-1022 -> 0.0) mirrored on intermediates/outputs.
  - Comparator:      Per-field comparator with relative tolerance 1e-12, exact equality at 0.0,
                     and conditioned absolute floors only on adj_cosine, folded_alias_rad,
                     yarn_gamma, and log_sum_exp.
  - Entropy bounds:  Entropy/normalized_entropy/effective_support clamped to exact math bounds.
  - Guard bands:     Discrete predicates carry guard-band flags (~1e-12 relative margin, 1e-13
                     around 1 + 1e-12 for OOD rho) so boundary ties do not cause false splits.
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
    # Halve until |r| <= 1/256 so Taylor series converges to 420 digits in ~40 terms.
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
    # Double back: cos(2u) = 2*cos^2(u) - 1
    two = Decimal(2)
    one = Decimal(1)
    for _ in range(halvings):
        total = ctx.subtract(ctx.multiply(two, ctx.multiply(total, total)), one)
    return total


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


class DecimalOracle:
    def __init__(self) -> None:
        self.ctx = decimal.Context(prec=WORK_PREC)
        self.pi = _compute_pi(self.ctx)
        self.two_pi = self.ctx.multiply(Decimal(2), self.pi)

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

        d_dec = Decimal(d)
        l_train_dec = Decimal(l_train)
        l_ext_dec = Decimal(l_ext)
        l_train_m1 = Decimal(l_train - 1)
        l_ext_m1 = Decimal(l_ext - 1)
        stride_dec = Decimal(stride)
        s = ctx.divide(l_ext_dec, l_train_dec)
        pair_count = d // 2

        # Precompute step ratio base^(-2/d) so even d=4096 runs in milliseconds at 420 digits.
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

        # Precompute NTK base & step if requested
        ntk_scaled_base_dec: Decimal | None = None
        ntk_step_dec: Decimal | None = None
        if "ntk_aware" in methods:
            ntk_exp = ctx.divide(d_dec, Decimal(d - 2))
            ntk_scaled_base_dec = ctx.multiply(base, self._pow(s, ntk_exp))
            ln_ntk = ctx.ln(ntk_scaled_base_dec)
            ntk_step_dec = ctx.exp(ctx.divide(ctx.multiply(Decimal(-2), ln_ntk), d_dec))

        # Precompute YaRN mscale if requested
        yarn_mscale_dec: Decimal | None = None
        yarn_mscale_sq_dec: Decimal | None = None
        if "yarn" in methods:
            yarn_mscale_dec = ctx.add(
                ctx.multiply(Decimal("0.1"), ctx.ln(s)),
                Decimal(1),
            )
            yarn_mscale_sq_dec = ctx.multiply(yarn_mscale_dec, yarn_mscale_dec)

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

            for i in range(pair_count):
                bt = base_thetas[i]
                r_train = train_rotations_list[i]
                unseen = unseen_flags[i]
                u_guard = unseen_guarded[i]

                yarn_gamma_dec: Decimal | None = None
                yarn_band: str | None = None
                yarn_band_guard = False

                if method == "unscaled":
                    eff_theta = bt
                elif method == "linear_pi":
                    eff_theta = ctx.divide(bt, s)
                elif method == "ntk_aware":
                    assert ntk_step_dec is not None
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
                else:
                    raise ValueError(f"unknown method: {method}")

                eff_lam = ctx.divide(self.two_pi, eff_theta)
                ext_rot = ctx.divide(l_ext_dec, eff_lam)
                delta_phi = ctx.multiply(stride_dec, eff_theta)
                base_stride_phi = ctx.multiply(stride_dec, bt)

                # Exact folded_alias_rad
                if delta_phi <= self.pi:
                    folded = delta_phi
                else:
                    rem = ctx.add(delta_phi, self.pi) % self.two_pi
                    folded = abs(ctx.subtract(rem, self.pi))

                adj_cos = _dec_cos(delta_phi, self.pi, self.two_pi, ctx)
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
                    },
                }
                if method == "yarn":
                    assert yarn_gamma_dec is not None and yarn_band is not None
                    pair_entry["yarn_gamma"] = _dec_to_f64(yarn_gamma_dec)
                    pair_entry["yarn_band"] = yarn_band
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
                assert ntk_scaled_base_dec is not None
                m_entry["ntk_scaled_base"] = _dec_to_f64(ntk_scaled_base_dec)
            elif method == "yarn":
                assert yarn_mscale_dec is not None and yarn_mscale_sq_dec is not None
                m_entry["yarn_mscale"] = _dec_to_f64(yarn_mscale_dec)
                m_entry["yarn_mscale_sq"] = _dec_to_f64(yarn_mscale_sq_dec)
            methods_out[method] = m_entry

        return {
            "base_spectrum": base_spectrum,
            "methods": methods_out,
        }

    def eval_sink(self, row: dict[str, Any]) -> dict[str, Any]:
        ctx = self.ctx
        logits_f64 = [float(z) for z in row["logits"]]
        scale_f64 = float(row.get("logit_scale", 1.0))
        mass_thresh = Decimal(float(row.get("sink_mass_threshold", 0.5)))
        ent_thresh = Decimal(float(row.get("sink_norm_entropy_threshold", 0.5)))

        # Consume binary64-rounded scaled logits fl(logit_scale * z_j) with subnormal flush.
        w_f64 = [_flush_subnormal_f64(scale_f64 * z) for z in logits_f64]
        w = [Decimal(v) for v in w_f64]
        n = len(w)

        top1_idx = 0
        for idx in range(1, n):
            if w[idx] > w[top1_idx]:
                top1_idx = idx
        max_logit = w[top1_idx]

        # Guard top1_idx if another element is strictly below max_logit yet within 1e-12 rel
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
        for wj in w:
            u = ctx.subtract(wj, max_logit)
            log_p = ctx.subtract(u, ln_s)
            p = _flush_subnormal_dec(ctx.exp(log_p))
            probs.append(p)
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
            "top1_sink_flag": top1_sink,
            "pos0_sink_flag": pos0_sink,
            "guarded": {
                "top1_index": top1_guard,
                "top1_sink_flag": top1_sink_guard,
                "pos0_sink_flag": pos0_sink_guard,
            },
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
    elif field == "yarn_gamma" and ramp_width > 0.0 and 0.0 < expected < 1.0:
        abs_floor = 4.0 * r_train * F64_EPS / ramp_width
    elif field == "log_sum_exp":
        abs_floor = 1e-15 * max(1.0, abs(max_logit))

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

        # Base spectrum
        exp_bs = exp["base_spectrum"]
        got_bs = got["base_spectrum"]
        assert len(exp_bs) == len(got_bs), f"{fid}: base_spectrum len mismatch"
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

        # Methods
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

    # Attention sink fixtures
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


def run_batch() -> int:
    payload = json.load(sys.stdin)
    oracle = DecimalOracle()
    out = {
        "rope_results": [oracle.eval_rope(c) for c in payload.get("rope_cases", [])],
        "sink_results": [oracle.eval_sink(c) for c in payload.get("sink_cases", [])],
    }
    json.dump(out, sys.stdout, allow_nan=False)
    sys.stdout.write("\n")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="400-digit Decimal reference oracle for rope-sink-probe")
    parser.add_argument("--verify-fixtures", metavar="PATH", help="Verify fixtures.json against the 400-digit oracle")
    parser.add_argument("--batch", action="store_true", help="Evaluate JSON batch from stdin")
    args = parser.parse_args()
    if args.verify_fixtures:
        return verify_fixtures(args.verify_fixtures)
    if args.batch:
        return run_batch()
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
