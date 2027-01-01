#!/usr/bin/env python3
"""Turn the numbers of the experiments into LaTeX macros.

Reads results_structure.json, results_learning.json, results_two_node.json, results_count.json,
results_untrained.json, results_extensions.json, results_test.json and results_pages40to59.json (next to this
file) and prints one \\newcommand per number that the document quotes.  Usage:  python3 make_macros.py > macros.tex
"""
import json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
S = json.load(open(os.path.join(HERE, "results_structure.json")))
L = json.load(open(os.path.join(HERE, "results_learning.json")))
T = json.load(open(os.path.join(HERE, "results_two_node.json")))
C = json.load(open(os.path.join(HERE, "results_count.json")))
U0 = json.load(open(os.path.join(HERE, "results_untrained.json")))
X = json.load(open(os.path.join(HERE, "results_extensions.json")))
TT = json.load(open(os.path.join(HERE, "results_test.json")))
PG = json.load(open(os.path.join(HERE, "results_pages40to59.json")))
out = []


def put(name, value):
    assert name.isalpha(), name
    out.append("\\newcommand{\\exp%s}{%s}" % (name, value))


def sci(x):
    """a . 10^b with two significant digits"""
    if x == 0:
        return "$0$"
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10 ** e
    if round(m, 1) >= 10:
        m, e = m / 10, e + 1
    return "$%.1f \\cdot 10^{%d}$" % (m, e)


def f(x, n):
    return ("%." + str(n) + "f") % x


def pm(mean, sd, n=3):
    return "$%s \\pm %s$" % (f(mean, n), f(sd, n))


# ------------------------------------------------------------------ structure
A1 = S["A1"]
put("AoneCases", len(A1["rows"]))
put("AoneErr", sci(A1["worst_abs_err"]))
put("AoneResid", sci(A1["worst_resid_affine"]))
put("AoneAdj", sci(A1["worst_adjoint_err_vs_fd"]))
put("AoneNoA", f(A1["min_err_if_A_ignored"], 3))
U = S["A2"]["unstable"]
put("AtwoRho", f(U["rhoA"], 3))
put("AtwoGrowth", f(U["sweep_growth_per_sweep"], 3))
put("AtwoMaxY", f(U["maxabs_Y_direct"], 3))
put("AtwoErr", sci(U["fd_newton_max_abs_err"]))
A3 = S["A3"]
put("AthreeN", A3["bounds_tanh"]["n"] + A3["bounds_relu"]["n"])
assert max(A3["bounds_tanh"]["max_ratio_inf"], A3["bounds_relu"]["max_ratio_inf"]) <= 1 + 1e-12
put("AthreeReluEq", "%.0f" % (100 * A3["bounds_relu"]["frac_ratio_inf_equal_1"]))
dp = A3["bounds_deeper"]
assert max(v["max_ratio_inf"] for v in dp.values()) <= 1
lev1 = [dp[k]["median_ratio_inf"] for k in ("level1_tanh", "level1_relu", "interlink2_tanh", "interlink2_relu")]
put("AthreeDeepLo", f(min(lev1), 2))
put("AthreeDeepHi", f(max(lev1), 2))
put("AthreeLevelTwo", f(max(dp["level2_tanh"]["median_ratio_inf"], dp["level2_relu"]["median_ratio_inf"]), 2))
al = A3["alpha_rule"]
assert al["n_conv_unique_at_alpha_star"] == al["n"]
put("AlphaN", al["n"])
put("AlphaIters", al["max_iters_at_alpha_star"])
put("AlphaRatio", f(al["ratio_crit"]["median"], 1))
# a range is rounded outwards
put("AlphaRatioMin", f(math.floor(10 * al["ratio_crit"]["min"]) / 10, 1))
put("AlphaRatioMax", "%.0f" % math.ceil(al["ratio_crit"]["max"]))
put("AlphaFinite", al["n_finite"])
put("AlphaNever", al["n_capped_never_lost"])
A4 = S["A4"]
put("RQIn", A4["n"])
put("RQIcomplex", f(100 * A4["frac_dominant_complex"], 1))
hit = A4["frac_rqi5_within_1pct"] * A4["n"]
put("RQIhit", "none" if hit == 0 else "%d" % round(hit))
put("RQIsome", f(100 * A4["frac_rqi5_is_some_eigenvalue"], 1))
put("Gelfand", f(100 * A4["frac_gelfand_within_5pct"], 1))
A5 = S["A5"]
assert all(r["F0_maxabs"] == 0 and r["B0_maxabs"] == 0 and r["Y0_maxabs"] == 0 for r in A5["rows"])
put("AfiveArch", len(A5["rows"]))
put("AfiveDev", sci(max(max(j["fd_dPhi_dY_minus_IkronA_at_Ystar"], j["fd_dPhi_dY_minus_IkronA_at_zero"],
                           j["fd_dPhi_dY_minus_IkronA_at_random"]) for j in A5["derivative_map_jacobian"])))
A6 = S["A6"]
put("FoldC", A6["c"])
put("FoldM", f(A6["fold"]["m_fold"], 4))
put("FoldX", f(A6["fold"]["x_fold"], 3))          # used inside math
A7 = [r for r in S["A7"]["rows"] if r["agg"] == "mean" and not r["nonneg"]]
A7 = sorted(A7, key=lambda r: r["N"])
put("AsevenNmin", A7[0]["N"])
put("AsevenNmax", A7[-1]["N"])
put("AsevenRhoFirst", f(A7[0]["rhoA"], 3))
put("AsevenRhoLast", f(A7[-1]["rhoA"], 3))
put("AsevenItFirst", A7[0]["fwd_iters_1e10"])
put("AsevenItLast", A7[-1]["fwd_iters_1e10"])
put("AsevenNormMax", f(math.ceil(100 * max(r["normA_inf"] for r in A7)) / 100, 2))
A7p = [r for r in S["A7"]["rows"] if r["agg"] == "mean" and r["nonneg"]]
# a range is rounded outwards, so that "between ... and ..." holds for the numbers themselves
put("AsevenPosLo", f(math.floor(100 * min(r["rhoA"] for r in A7p)) / 100, 2))
put("AsevenPosHi", f(math.ceil(100 * max(r["rhoA"] for r in A7p)) / 100, 2))
A6c = S["A6"]["count"]
assert all(c["n_equilibria_bracket"] == (1 if c["m"] < A6["fold"]["m_fold"] else 3) for c in A6c)
put("AthreeCap", al["cap"])
put("AsevenBound", S["A7"]["kappa"])

# ------------------------------------------------------------------ two data-nodes
put("TwoRho", T["rho"])
steps = [r["stop"]["t"] for r in T["literal_unconstrained"]]
assert all(r["stop"]["event"] == "ab > 0.99" for r in T["literal_unconstrained"])
put("TwoRuns", len(steps))
put("TwoStepsMin", min(steps))
put("TwoStepsMax", max(steps))
put("TwoEta", T["literal_unconstrained"][0]["eta"])
sp = T["split_unconstrained"]                     # last iterates; the two ends are rounded outwards
put("TwoSplitRuns", len(sp))
put("TwoSplitLo", f(math.floor(1000 * min(min(r["final"]) for r in sp)) / 1000, 3))
put("TwoSplitHi", f(math.ceil(1000 * max(max(r["final"]) for r in sp)) / 1000, 3))
put("TwoGridMin", f(T["grid"]["min_norm"], 3))
uc = T["under_contraction"]
put("TwoKappa", uc["kappa"])
rec = uc["literal"]["records"]
put("TwoWa", f(rec[0]["w"][0], 1))
put("TwoWb", f(rec[1]["w"][0], 1))
put("TwoWc", f(rec[2]["w"][0], 1))
put("TwoWd", f(rec[3]["w"][0], 1))
put("TwoWexp", f(uc["literal"]["growth_exponent_last_decade"], 2))
put("TwoLitA", f(rec[3]["a"], 4))
put("TwoConA", f(uc["split"]["final_ab"][0], 3))
put("TwoConB", f(uc["split"]["final_ab"][1], 3))

# ------------------------------------------------------------------ learning
cfg = L["meta"]["config"]
put("BN", cfg["N"]); put("Bd", cfg["d"]); put("Btrain", cfg["n_train"]); put("Btest", cfg["n_test"])
put("Bparams", L["checks"]["literal rule vs dense B^T (I-A^T)^{-1} r (A, B by finite differences)"]["n_parameters"])
put("Bseeds", len(cfg["seeds"])); put("BstepsOne", cfg["T_B1"]); put("BstepsSweep", cfg["T_sweep"])
ref = L["data_refs"]
put("BmeanMSE", f(ref["mse_mean_predictor"], 3))
put("BlsqMSE", f(ref["mse_linear_lstsq_k1"], 4))
put("BclassMSE", f(ref["mse_class_conditional_mean"], 3))
put("BbayesAcc", f(ref["acc_bayes_given_z"], 3))
put("BmajAcc", f(ref["acc_majority"], 3))
put("BgradErr", sci(max(L["checks"]["complete graph"]["rel_err"], L["checks"]["random configuration"]["rel_err"])))
B1 = L["B1"]["summary"]
for tag, rule in (("E", "exact"), ("L", "literal"), ("T", "tf")):
    put("Bone" + tag, pm(*B1[rule]["test_crit"]))
    put("BoneMSE" + tag, f(B1[rule]["test_mse_k1"][0], 3))
    put("BoneAcc" + tag, f(B1[rule]["test_acc_k1"][0], 3))
e = B1["exact"]
put("BoneCos", f(min(B1[r]["traj_mean_cos_lit_tf"][0] for r in B1), 2))
# the smallest cosine over all runs and all records, rounded down
put("BoneCosMin", f(math.floor(100 * min(min(r["traj"]["cos_lit_tf"]) for r in L["B1"]["runs"])) / 100, 2))
put("BoneRatio", f(e["traj_mean_ratio_lit_tf"][0], 2))
put("BoneRhoMean", f(e["final_rho_mean"][0], 2))
# the largest spectral radius of A_UU of the model of the splits: over its runs, all records, and the 200 test
# observations of rho_by_k; rounded up
put("BoneRhoMax", f(math.ceil(100 * max(max(max(r["traj"]["rho_max"]) for r in L["B1"]["runs"] if r["rule"] == "exact"),
                                            max(v["rho_max"] for k, v in L["B1"]["rho_by_k"].items() if k != "5"))) / 100, 2))
put("BoneRhoData", f(e["final_rho_data_max"][0], 2))
put("BoneSweeps", "%.0f" % e["final_fwd_sweeps"][0])
put("BoneGradFirst", f(e["first_gex_sq"][0], 3))
put("BoneGradLast", f(e["lastquarter_gex_sq"][0], 3))
put("BoneMapLast", f(e["lastquarter_Gex_sq"][0], 3))
put("BoneSlope", "$%s \\pm %s$" % (f(e["slope_Gex_sq"][0], 2), f(e["slope_Gex_sq"][1], 2)))
put("BoneKappa", cfg["kappa"])
# kappa sweep
sw = L["B1_kappa_sweep"]
ktag = {0.9: "a", 2.0: "b", 4.0: "c", 8.0: "d", None: "n"}
# before training, with the evaluation of the table (all 30 splits); exp_untrained.py
untrained = U0["crit_max"]
put("Untrained", f(U0["crit_mean"], 2))
put("UntrainedLo", f(math.floor(100 * U0["crit_min"]) / 100, 2)); put("UntrainedHi", f(math.ceil(100 * U0["crit_max"]) / 100, 2))
# before training, with one split drawn for every test observation (the evaluation of B3b and B3c)
put("UntrainedMix", f(L["B3b"]["certified"]["untrained (initialisation)"]["complete_graph"]["crit"], 2))
put("UntrainedMixb", f(L["B3b"]["relaxed"]["untrained (initialisation)"]["complete_graph"]["crit"], 2))
for kappa, kt in ktag.items():
    for tag, rule in (("E", "exact"), ("L", "literal"), ("T", "tf")):
        rows = [x for x in sw if x["kappa"] == kappa and x["rule"] == rule]
        assert len(rows) == 3 and all(x["status"] == "completed" for x in rows), (kappa, rule)
        c = np.array([x["test_crit"] for x in rows])
        put("Sw" + tag + kt, pm(c.mean(), c.std(), 2))
        put("SwNc" + tag + kt, max(x["test_nonconverged_masks"] for x in rows))
        put("SwRho" + tag + kt, f(max(x["rho_max_final"] for x in rows), 2))
        put("SwBad" + tag + kt, int(np.sum(c > 2.6)))
B2 = {x["name"][:3]: x["summary"] for x in L["B2"]}
c = B2["(c)"]
put("BtwoC", f(c["test_crit"], 3)); put("BtwoCmse", f(c["test_mse"][0], 4)); put("BtwoCacc", f(c["test_acc"][0], 3))
put("BtwoCsweeps", "%.0f" % c["train_sweeps_mean_overall"]); put("BtwoCnc", f(100 * c["train_nonconv_mean_overall"], 2))
put("BtwoCmasks", c["test_nonconverged_masks"])
a = B2["(a)"]
put("BtwoA", f(a["test_crit"], 3)); put("BtwoAhi", f(a["L_mask_max_second_half"], 2)); put("BtwoAlo", f(a["L_mask_min"], 2))
b = B2["(b)"]
put("BtwoB", f(b["test_crit"], 2)); put("BtwoBnormFirst", "%.0f" % b["theta_norm_first"]); put("BtwoBnormLast", "%.0f" % b["theta_norm_final"])
put("BtwoBrho", f(b["rho_max_traj_max"], 2)); put("BtwoBnc", f(100 * b["train_nonconv_mean_overall"], 1))
# counting
a3 = L["B3a"]
put("CountT", a3["T"]); put("CountDistinct", f(a3["distinct_mean"], 2)); put("CountExpected", f(a3["distinct_expected"], 2))
put("CoverMean", f(a3["cover_mean_exact"], 2)); put("CoverQ", a3["cover_q95_exact"])
# the different networks (a split with the interlinks into its free data-nodes), from exp_count.py
cs = C["simulation"]
assert cs["T"] == a3["T"] and cs["N"] == 5
put("CountNetDistinct", f(cs["networks"]["mean"], 1)); put("CountNetExpected", f(cs["networks"]["expected"], 1))
put("CountNetReps", cs["repetitions"])
put("CountNetAll", C["formulas"]["5"]["networks"]); put("CountConfAll", C["formulas"]["5"]["configurations"])
put("NeffHalf", "%.0f" % C["n_eff"][0]["N5_formula"]); put("NeffNine", "%.0f" % C["n_eff"][1]["N5_formula"])
cc = C["cover_part_c"]
put("CoverCmean", f(cc["mean_steps"], 1)); put("CoverCbound", cc["bound_steps"]); put("CoverCruns", cc["runs"])
put("CoverCfrac", f(100 * cc["fraction_within_bound"], 1))
for kt, key in (("a", "certified"), ("b", "relaxed")):
    bb = L["B3b"][key]
    put("ShDistinct", bb["n_distinct_visited"]) if kt == "a" else None
    put("ShFrac", f(100 * bb["fraction_visited"], 2)) if kt == "a" else None
    put("ShSteps", bb["T"]) if kt == "a" else None
    for tag, name in (("T", "transfigured (uniform policy)"), ("C", "complete graph only"), ("P", "pool of 8 configurations")):
        m = bb[name]
        put("ShVis" + tag + kt, pm(m["crit"]["visited"]["mean"], m["crit"]["visited"]["se"]))
        put("ShNew" + tag + kt, pm(m["crit"]["never_visited"]["mean"], m["crit"]["never_visited"]["se"]))
        put("ShFull" + tag + kt, f(m["complete_graph"]["crit"], 3))
# configurator
for kt, cc in zip("abc", L["B3c"]):
    P = np.array([[np.nan if v is None else v for v in row] for row in cc["final_keep_prob_target_row_source_col"]])
    put("CfgH" + kt, f(cc["traj"]["H_bits"][-1], 1))
    put("CfgN" + kt, sci(cc["traj"]["perplexity"][-1]) if cc["traj"]["perplexity"][-1] > 1000 else "%.0f" % cc["traj"]["perplexity"][-1])
    # effective number of networks: an evenly drawn split, and half of the interlinks arrive at a free data-node
    neff = 30.0 * math.sqrt(cc["traj"]["perplexity"][-1])
    put("CfgNeff" + kt, sci(neff) if neff > 1000 else "%.0f" % neff)
    put("CfgTok" + kt, f(np.nanmean(P[:4, 4]), 2))
    put("CfgCon" + kt, f(np.nanmean(P[:4, :4]), 2))
    put("CfgMap" + kt, f(cc["test_crit_map_config"], 3))
    put("CfgFull" + kt, f(cc["test_crit_complete_graph"], 3))
    put("CfgLam" + kt, cc["lam"]); put("CfgRatio" + kt, cc["policy_step_ratio"])
put("CfgSteps", cfg["T_B3c"])
# multimodality
for kt, m in zip("ab", L["B4"]):
    tk = m["token_from_m_continuous_nodes"]
    put("MmTok" + kt, ", ".join(f(tk[str(i)]["acc_mean"], 3) for i in (1, 2, 3, 4)))
    ct = m["continuous_from_token_plus_m_continuous"]
    put("MmWith" + kt, ", ".join(f(ct[str(i)]["mse_token_plus_m_continuous"], 4) for i in (1, 2, 3)))
    put("MmWithout" + kt, ", ".join(f(ct[str(i)]["mse_m_continuous_without_token"], 4) for i in (1, 2, 3)))
    put("MmSix" + kt, f(m["node6_from_old"]["mse_from_all_five_old"], 4))
    put("MmSixBack" + kt, f(m["old_from_node6_alone"]["mse_continuous"], 4))
    put("MmSixNc" + kt, f(100 * m["node6_from_old"]["max_fraction_nonconverged"], 1))
    assert m["old_predictions_when_node6_absent"]["frozen_blocks_bitwise_identical"]
    assert m["old_predictions_when_node6_absent"]["subcrystal_outputs_bitwise_identical_all_30_masks"]
    k4 = m["old_nodes_k_missing__node6_absent_vs_free_vs_observed"]["4"]
    put("MmFourAbsent" + kt, f(k4["absent"]["mse"], 4)); put("MmFourObs" + kt, f(k4["observed"]["mse"], 4))
m = L["B4"][0]
put("MmNew", m["new_node_training"]["n_new_parameters"]); put("MmOld", m["new_node_training"]["n_frozen_parameters"])
put("MmSixRef", f(ref["node6_mse_linear_lstsq_from_old"], 4)); put("MmSixMean", f(ref["node6_mse_mean_predictor"], 3))

# ------------------------------------------------------------------ later additions
def up(x, n=2):
    return f(math.ceil(x * 10 ** n) / 10 ** n, n)


put("Brec", cfg["rec"]); put("Bbatch", cfg["batch"]); put("BetaZero", cfg["eta0"]); put("BtZero", "%.0f" % cfg["t0"]); put("Bcap", cfg["cap"])
put("SwRhoMaxb", up(max(x["rho_max_traj_max"] for x in sw if x["kappa"] == 2.0)))
put("SwRhoDatab", up(max(x["rho_data_max_final"] for x in sw if x["kappa"] == 2.0)))
rk1 = L["B1"]["rho_by_k"]
put("BoneRhoDataMax", up(max(rk1["5"]["rho_max"], max(max(r["traj"]["rho_data_max"]) for r in L["B1"]["runs"]))))
lit = {k: sorted(x["test_crit"] for x in sw if x["kappa"] == k and x["rule"] == "literal") for k in (4.0, 8.0, None)}
exa = sorted(x["test_crit"] for x in sw if x["kappa"] == 0.9)
assert lit[4.0][0] > exa[-1] and lit[8.0][0] > untrained and lit[None][0] > untrained
put("SwLcMin", f(lit[4.0][0], 2)); put("SwLcMax", f(lit[4.0][-1], 2))
# the step with the scaling is not a step of descent
pol = {q["start"]: q for q in L["B1"]["polish"]}
t = pol["tf"]
put("PolSteps", t["steps"])
put("PolA", f(t["L_mask_eval_start"], 4)); put("PolB", f(t["L_mask_eval_every_50"][1], 4)); put("PolC", f(t["L_mask_eval_end"], 4))
put("PolTestA", f(t["test_crit_start"], 3)); put("PolTestC", f(t["test_crit_end"], 3))
pr = sorted([q for q in t["probes"] if q["step"] == t["steps"] // 3], key=lambda q: q["eps"])[0]
assert pr["g_dot_D"] > 0 and pr["rate_rescaled_step"] > 0 and pr["rate_raw_gradient_step"] < 0
put("PolRaw", f(-pr["rate_raw_gradient_step"], 3)); put("PolResc", f(pr["rate_rescaled_step"], 4)); put("PolAt", pr["step"])
# spectral radius by the number of free data-nodes
rkc = {x["name"][:3]: x["rho_by_k"] for x in L["B2"]}["(c)"]
put("RhoKa", ", ".join(f(rk1[str(k)]["rho_mean"], 2) for k in (2, 3, 4))); put("RhoKaAll", f(rk1["5"]["rho_mean"], 2))
put("RhoKc", ", ".join(f(rkc[str(k)]["rho_mean"], 2) for k in (2, 3, 4))); put("RhoKcAll", f(rkc["5"]["rho_mean"], 2))
put("RhoKcAllMax", f(rkc["5"]["rho_max"], 2)); put("RhoKcMax", f(max(rkc[str(k)]["rho_max"] for k in (2, 3, 4)), 2))
put("CoverSim", f(a3["cover_mean_20000"], 2)); put("CountReps", a3["repetitions"])
rel = L["B3b"]["relaxed"]; cer = L["B3b"]["certified"]
TR, CO, PO = "transfigured (uniform policy)", "complete graph only", "pool of 8 configurations"
assert rel[TR]["fraction_nonconverged_samples_max"] == 0 and all(cer[k]["fraction_nonconverged_samples_max"] == 0 for k in (TR, CO, PO))
put("ShNcC", f(100 * rel[CO]["fraction_nonconverged_samples_max"], 1)); put("ShNcP", f(100 * rel[PO]["fraction_nonconverged_samples_max"], 1))
put("ShEval", cer["n_eval_configs"]); put("ShCorr", "$%s$" % f(cer[TR]["corr_crit_vs_n_active_links"], 2))
put("ShLinks", f(cer[TR]["mean_active_links_visited"], 1))
for kt, m in zip("ab", L["B4"]):
    put("MmTokOnly" + kt, f(m["continuous_from_token_plus_m_continuous"]["0"]["mse_token_plus_m_continuous"], 3))
    k1 = m["old_nodes_k_missing__node6_absent_vs_free_vs_observed"]["1"]
    put("MmOneAbsent" + kt, f(k1["absent"]["mse"], 4)); put("MmOneFree" + kt, f(k1["free"]["mse"], 4))
    bp = m["node6_from_old"]["fraction_nonconverged_by_pattern"]
    put("MmNcTok" + kt, f(100 * bp["token_only_observed"], 1)); put("MmNcSix" + kt, f(100 * bp["node6_only_observed"], 1))
    put("MmSixOneOld" + kt, f(m["old_from_node6_alone"]["reference_5node_model_from_one_old_continuous_node"]["mse_continuous"], 4))
put("CfgLinksc", f(L["B3c"][2]["traj"]["active_links_window"][-1], 1))

# ------------------------------------------------------------------ the checks for the notebook pages 21 to 39
def down(x, n=2):
    return f(math.floor(x * 10 ** n) / 10 ** n, n)


c = X["C1"]
assert c["all_solved"] and c["min_maxabs_Y"] > 0.5
# six crystals are contractions and are solved by Fixed-point iteration; for the three others it fails
assert c["contractions"] == 6 and c["all_contractions_by_fpi"] and c["max_rhoA_of_the_contractions"] < 1
assert c["others"] == 3 and c["fpi_converged_for_the_others"] == 0 and c["min_rhoA_of_the_others"] > 1
small = [r for r in c["rows"] if r["gain"] < 1]
large = [r for r in c["rows"] if r["gain"] > 1]
assert sorted(set(r["gain"] for r in small)) == [0.8, 0.95] and all(r["bias_std"] == 0.02 for r in large)
put("StairCases", c["n"]); put("StairErr", sci(max(r["err_fd"] for r in small)))
put("StairErrBig", sci(max(r["err_fd"] for r in large))); put("StairResid", sci(c["worst_resid_affine"]))
put("StairBlocks", sci(max(c["worst_err_blocks"], c["worst_err_b_columns"])))
put("StairP", max(r["P"] for r in c["rows"])); put("StairMixedP", min(r["P"] for r in c["rows"]))
put("StairGainBig", "%g" % max(r["gain"] for r in large)); put("StairGainBigMixed", "%g" % min(r["gain"] for r in large))
assert [r["gain"] for r in large if r["kind"].startswith("staircase at one")] == [min(r["gain"] for r in large)]
put("StairRhoSmall", up(c["max_rhoA_of_the_contractions"])); put("StairRhoLo", down(c["min_rhoA_of_the_others"]))
put("StairRhoHi", up(c["max_rhoA_of_the_others"])); put("StairNewton", c["max_newton_steps"])
put("StairNoA", down(c["min_err_if_A_ignored"]))
c = X["C2"]
assert c["additive_max"] < 1e-13 and min(c["staircase_inner_min"], c["beta_min"], c["alpha0_min"], c["deep_min"]) > 0.5
# "at least": rounded down
put("InterZero", sci(c["additive_max"])); put("InterStair", down(c["staircase_inner_min"], 1))
put("InterBeta", down(c["beta_min"], 1)); put("InterAlphaZero", down(c["alpha0_min"], 1)); put("InterDeep", down(c["deep_min"], 1))
c = X["C3"]
assert c["nonzero"] == c["parameters"] and c["max_abs_diagonal_block_of_A"] == 0 and c["J_ones_per_row_min"] == c["J_ones_per_row_max"] == 1
assert c["J_block_rows"] == 20 and c["J_block_cols"] == 5 and abs(c["share"] * c["N"] - 1) < 1e-12
put("NetDiff", sci(c["max_abs_diff"])); put("NetParams", c["parameters"]); put("NetDense", c["dense"])
put("NetShare", "%.0f" % (100 * c["share"])); put("NetRows", c["rows_per_branch"])
c = X["C4"]
assert abs(c["rhoA_pow_n"] - c["rho_loop"]) < 1e-10 and abs(c["det_I_minus_A"] - c["det_I_minus_loop"]) < 1e-10
assert c["worst_ratio_over_n_sweeps"] <= c["product_of_gains"] and c["observed_sweeps_needed"] == c["n"] - 1 and c["observed_chain_err"] == 0
assert c["spread_of_limits"] < 1e-11
# the norm with the weights: every sweep contracts with q^(1/n), and n sweeps with q, in both norms
assert abs(c["weights_close"] - 1) < 1e-12 and abs(c["kappa_of_the_weights"] ** c["n"] - c["product_of_gains"]) < 1e-12
assert c["worst_ratio_of_one_sweep_weighted"] <= c["kappa_of_the_weights"] and c["worst_ratio_over_n_sweeps_weighted"] <= c["product_of_gains"]
assert c["max_gain"] > 1 and c["norm_of_A"] > 1 and abs(c["largest_norm_of_a_matrix"] ** 2 - c["max_gain"]) < 1e-12
put("RingN", c["n"]); put("RingProd", "%g" % c["product_of_gains"])
put("RingRho", f(c["rhoA"], 2)); put("RingRhoLoop", f(c["rho_loop"], 3)); put("RingSweeps", c["sweeps_max"])
put("RingStarts", c["starts"]); put("RingObs", c["observed_sweeps_needed"])
put("RingRatio", up(max(c["worst_ratio_over_n_sweeps"], c["worst_ratio_over_n_sweeps_weighted"]), 3))
put("RingStep", up(c["worst_ratio_of_one_sweep_weighted"], 4)); put("RingKappa", f(c["kappa_of_the_weights"], 4))
assert float(up(c["worst_ratio_of_one_sweep_weighted"], 4)) <= float(f(c["kappa_of_the_weights"], 4))
put("RingLink", f(c["largest_norm_of_the_derivative_of_a_link"], 2))
c = X["C5"]
assert c["worst_ratio_to_bound"] <= 1 and c["worst_ratio_without_the_factor"] <= 1
assert abs(c["epsilon"] - (c["kappa_prime"] - c["gain_within_a_time"]) / c["total_gain"]) < 1e-12
put("RecT", c["T"]); put("RecKappa", "%g" % c["gain_within_a_time"]); put("RecLambda", "%g" % c["gain_between_times"])
put("RecTotal", "%g" % c["total_gain"]); put("RecSweeps", c["sweeps_to_1e13"]); put("RecRatio", up(c["worst_ratio_without_the_factor"]))
put("RecKprime", "%g" % c["kappa_prime"]); put("RecFactor", sci(c["bound_factor"]))
put("RecAdj", sci(c["adjoint_vs_full_system"])); put("RecFd", sci(c["adjoint_vs_differences_rel"])); put("RecRho", f(c["rhoA"], 2))
# from further initial points the bound with the constant holds, and the ratio without the constant exceeds 1
assert c["worst_ratio_to_bound_further"] <= 1 < c["worst_ratio_without_the_factor_further"] and c["norm_of_A"] > 1
assert c["worst_ratio_without_the_factor_further"] <= c["norm_of_A"] / c["kappa_prime"] + 1e-3
put("RecStarts", c["further_starts"]); put("RecRatioFurther", up(c["worst_ratio_without_the_factor_further"], 1))
put("RecNormA", f(c["norm_of_A"], 2))
a = c["ahead"]
assert a["resid_of_the_limit"] < 1e-12 and a["worst_ratio_to_q_power_k"] <= 1
assert max(a["worst_ratio_of_one_step"], a["worst_ratio_of_two_states"]) <= a["q"] < 1
put("RecAheadGain", "%g" % a["gain_between_times"]); put("RecAheadQ", "%g" % round(a["q"], 10))
put("RecAheadStep", up(max(a["worst_ratio_of_one_step"], a["worst_ratio_of_two_states"]))); put("RecAheadStarts", a["starts"])
c = X["C6"]
ra, ne = c["random covariance"], c["equal correlations of -0.22, one entry per data-node"]
put("LinDiff", sci(max(ra["max_abs_diff_to_conditional_expectation"], ne["max_abs_diff_to_conditional_expectation"])))
assert ra["splits_without_convergence"] == 0 and ra["rho_B"] > 1
# Fixed-point iteration was run for every split: it converges exactly where rho(B_UU) < 1
assert ra["iteration"] == dict(converged=30, diverged=0, undecided=0, agree_with_rho=30)
assert ne["iteration"]["undecided"] == 0 and ne["iteration"]["agree_with_rho"] == 30
assert ne["iteration"]["diverged"] == ne["splits_without_convergence"]
put("LinRho", f(ra["rho_B"], 2)); put("LinRhoU", f(ra["max_rho_B_UU"], 2))
put("LinNegRho", f(ne["rho_B"], 2)); put("LinNegDiv", ne["splits_without_convergence"]); put("LinNegRhoU", f(ne["max_rho_B_UU"], 2))
sq = c["square_example"]
assert sq["fixed_point"] == [0.0, 0.0] and sq["conditional_expectation"] == [0.0, 1.0]
put("SquareFix", f(sq["mse_fixed_point"], 2)); put("SquareCond", f(sq["mse_conditional_expectation"], 2))
put("SquareSample", "%d" % (sq["sample"] // 1000000))
lm = c["local_minimum"]
# a local minimum of the loss of the splits that is not the crystal of the regressions (the gradient is computed
# by differences, whose resolution is about 1e-9)
assert lm["norm_of_the_gradient"] < 1e-7 and lm["smallest_eigenvalue_of_the_hessian"] > 0.5
assert lm["norm_of_the_gradient_at_the_regressions"] < 1e-7 and lm["smallest_eigenvalue_of_the_hessian_at_the_regressions"] > 0
assert lm["largest_entry_of_the_regressions"] < 1 < lm["smallest_entry"] and lm["min_rho_B_UU_two_free"] > 1
put("LocQ", f(lm["Q"], 2)); put("LocQreg", f(lm["Q_of_the_regressions"], 2)); put("LocEig", down(lm["smallest_eigenvalue_of_the_hessian"]))
put("LocEntryLo", down(lm["smallest_entry"], 1)); put("LocEntryHi", up(max(max(r) for r in lm["B"]), 1))
put("LocRhoU", down(lm["min_rho_B_UU_two_free"])); put("LocSplits", lm["splits"])
c = X["C7"]
assert c["telescoping_max_err"] < 1e-12 and abs(c["critical_gamma"]["0.0"] - c["critical_gamma_closed_form"]) < 1e-6
assert abs(c["critical_gamma"]["0.0"] - (math.sqrt(5) - 1) / 2) < 1e-6
for pp in ("0.2", "0.5"):                          # part (c): gamma_p at the border equals the border without failures
    gg = c["critical_gamma"][pp]
    assert abs(gg * (1 - float(pp)) / (1 - gg * float(pp)) - c["critical_gamma"]["0.0"]) < 1e-6
assert c["targets"]["0.6"]["end"] == c["start"] == 2 and c["targets"]["0.65"]["end"] == 6 and c["targets"]["0.99"]["end"] == 6
put("AgentErr", sci(c["max_abs_err_closed_form"])); put("AgentCrit", f(c["critical_gamma"]["0.0"], 3))
put("AgentCritB", f(c["critical_gamma"]["0.2"], 3)); put("AgentCritC", f(c["critical_gamma"]["0.5"], 3))
q = c["qlearning"]
put("AgentRuns", q["runs"]); put("AgentOk", q["runs_with_optimal_policy"]); put("AgentQerr", up(q["max_abs_err_Q"]))
put("AgentSteps", q["steps"]); put("AgentNoise", "%g" % q["noise_sd"]); put("AgentGamma", "%g" % q["gamma"])
assert q["noise"] == "uniform"
c = X["C8"]
assert abs(c["norm_over_kernel_sum"] - 1) < 1e-12 and c["norm_of_A"] < 1 and c["maxabs_Y"] > 0.1 and c["err_if_A_ignored"] > 0.1
put("ConvChannels", c["channels"]); put("ConvPositions", c["positions"]); put("ConvShifts", c["shifts"])
put("ConvKernel", c["entries_of_the_kernels"]); put("ConvFilled", c["entries_of_the_matrices_that_are_filled"])
put("ConvErr", sci(c["err_fd"])); put("ConvKappa", "%g" % c["kappa"])
c = X["C9"]
g = c["gamma"]
assert max(g["max_abs_diff_to_definition"], g["max_abs_diff_of_the_norm"], g["norm_minus_bound_max"]) < 1e-12
assert g["dimension_of_the_commuting_matrices"] == {"2": 2, "3": 2, "4": 2, "5": 2}
for k in ("tanh", "logistic"):
    assert abs(c["corners"][k]["smallest_error"] - c["corners"][k]["bound"]) < 1e-9
assert abs(c["corners"]["tanh"]["bound"] - math.tanh(1)) < 1e-12
put("CornerTanh", f(c["corners"]["tanh"]["bound"], 3)); put("CornerLogistic", f(c["corners"]["logistic"]["bound"], 3))
a = c["addition_with_thresholds"]
fits = a["fits"]
assert sorted(fits) == ["10", "160", "40"] and a["max_abs_of_tree_at_x_plus_tree_at_minus_x"] < 1e-12
assert all(v["sup_error_without_thresholds"] >= a["tanh_1"] - 1e-9 for v in fits.values())
put("ThreshA", up(fits["10"]["sup_error_with_thresholds"], 2)); put("ThreshB", up(fits["40"]["sup_error_with_thresholds"], 4))
put("ThreshC", sci(fits["160"]["sup_error_with_thresholds"])); put("ThreshGrid", a["grid"])
put("ThreshNone", down(min(v["sup_error_without_thresholds"] for v in fits.values()), 3))

# ------------------------------------------------------------------ the test for interdependency (exp_test.py)
Z95, Z99 = 1.6448536269514722, 2.3263478740408408     # exceeded by a standard normal variable with probability 0.05, 0.01


def count(c, key):
    """a share of the repetitions as a number of repetitions"""
    a = c[key] * c["repetitions"]
    assert abs(a - round(a)) < 1e-6
    return int(round(a))


def neg(s):
    return "$%s$" % s


def sci_up(x):
    """a . 10^b with two significant digits, rounded up (for bounds)"""
    e = int(math.floor(math.log10(abs(x))))
    m = math.ceil(x / 10 ** e * 10 - 1e-9) / 10
    if m >= 10:
        m, e = m / 10, e + 1
    return "$%.1f \\cdot 10^{%d}$" % (m, e)


c = TT["D0"]
assert abs(c["mean"]) < 0.05 and abs(c["sd"] - 1) < 0.05 and abs(c["share_above"] - 0.05) < 0.005
put("TestSizeReps", c["repetitions"]); put("TestSizeM", c["m"]); put("TestSizeMean", f(c["mean"], 2)); put("TestSizeSd", f(c["sd"], 2))
put("TestSizeShare", f(c["share_above"], 2))
c = TT["D1"]
assert c["gradient_against_differences"] < 1e-8 and c["splits"] == 6
assert c["all_splits_for_every_observation"]["max_abs_difference_of_the_two_crystals"] < 1e-12
put("TestNullSame", sci(c["all_splits_for_every_observation"]["max_abs_difference_of_the_two_crystals"]))
na, nb, nc, nd = c["cases"]
assert len(set(v["n_train"] for v in (na, nb, nc, nd))) == 1 and len(set(v["repetitions"] for v in (na, nb, nc, nd))) == 1
assert na["m"] < nb["m"] == nc["m"] < nd["m"]
assert [v["splits_for_every_training_observation"] for v in (na, nb, nc, nd)] == [1, 1, 3, 3]
for v in (na, nb, nc, nd):              # the minimum was reached, the statistic leans to the side of the regressions
    assert v["largest_norm_of_the_gradient_at_the_minimum"] < 1e-8 and v["mean"] < 0 and v["mean_of_delta"] < 0
    assert v["mean_of_the_expectation_of_delta"] < 0 < v["largest_expectation_of_delta"]
    assert 0 < v["share_with_a_positive_expectation_of_delta"] < 0.5
assert nb["mean"] < na["mean"] and nb["share_below"] > na["share_below"]      # the more so the more observations are compared
assert na["share_above"] < 0.05 and nb["share_above"] < 0.05
# three splits: with 5000 new observations the count is within two standard errors of the share 0.05 ("do not tell
# apart"), with 50000 it is more than twice that share
assert abs(nc["share_above"] - 0.05) < 2 * math.sqrt(0.05 * 0.95 / nc["repetitions"])
assert nd["share_above"] > 0.10
put("TestNullTrain", na["n_train"]); put("TestNullReps", na["repetitions"]); put("TestNullMa", na["m"]); put("TestNullMb", nb["m"])
put("TestNullDist", f(max(na["mean_distance_of_the_two_crystals"], nb["mean_distance_of_the_two_crystals"]), 2))
put("TestNullMeanA", neg(f(na["mean"], 2))); put("TestNullMeanB", neg(f(nb["mean"], 2)))
put("TestNullAboveA", count(na, "share_above")); put("TestNullBelowA", count(na, "share_below"))
put("TestNullAboveB", count(nb, "share_above")); put("TestNullBelowB", count(nb, "share_below"))
# the training samples on which the crystal that was fitted over the splits is the better one in expectation
put("TestNullPosA", count(na, "share_with_a_positive_expectation_of_delta"))
put("TestNullPosB", count(nb, "share_with_a_positive_expectation_of_delta"))
put("TestNullPosC", count(nc, "share_with_a_positive_expectation_of_delta"))
put("TestNullDistC", f(nc["mean_distance_of_the_two_crystals"], 2)); put("TestNullAboveC", count(nc, "share_above"))
assert nc["mean_distance_of_the_two_crystals"] < min(na["mean_distance_of_the_two_crystals"], nb["mean_distance_of_the_two_crystals"])
assert min(count(nc, "share_with_a_positive_expectation_of_delta"), count(nd, "share_with_a_positive_expectation_of_delta")) \
    > max(count(na, "share_with_a_positive_expectation_of_delta"), count(nb, "share_with_a_positive_expectation_of_delta"))
put("TestNullMc", nd["m"]); put("TestNullPosD", count(nd, "share_with_a_positive_expectation_of_delta"))
put("TestNullAboveD", count(nd, "share_above"))
assert count(nd, "share_above") < count(nd, "share_with_a_positive_expectation_of_delta")
c = TT["D2"]
pop = c["population"]
assert abs(pop["a"] - 3 / 7) < 1e-12 and abs(pop["b"] - 6 / 7) < 1e-12 and abs(pop["mean_of_delta"] - 1 / 14) < 1e-12
sa, sb = c["cases"]
assert sa["n_train"] == sb["n_train"] and sa["repetitions"] == sb["repetitions"] and sa["m"] < sb["m"]
for v in (sa, sb):                      # fitted one by one: a = 0 and b = 1; over the splits: near 3/7 and 6/7
    assert max(v["one_by_one_max_abs_a"], v["one_by_one_max_abs_b_minus_1"]) < 1e-9
    assert abs(v["mean_a"] - pop["a"]) < 0.01 and abs(v["mean_b"] - pop["b"]) < 0.01 and abs(v["mean_of_delta"] - pop["mean_of_delta"]) < 0.005
    assert abs(v["mean_sd_of_delta"] - pop["sd_of_delta"]) < 0.02
put("TestSquareTrain", sa["n_train"]); put("TestSquareReps", sa["repetitions"]); put("TestSquareMa", sa["m"]); put("TestSquareMb", sb["m"])
put("TestSquareA", f(sb["mean_a"], 3)); put("TestSquareB", f(sb["mean_b"], 3)); put("TestSquareDelta", f(sb["mean_of_delta"], 3))
put("TestSquareMeanA", f(sa["mean"], 1)); put("TestSquareMeanB", f(sb["mean"], 1))
put("TestSquareAboveA", count(sa, "share_above"))
assert count(sb, "share_above") == sb["repetitions"]        # "in all of them"
c = TT["D3"]
assert c["reproduction_of_the_sweep"] < 1e-9 and c["bounds"] == [0.9, 2.0, 4.0, 8.0, None] and c["seeds"] == [0, 1, 2]
assert c["seeds_of_the_small_step"] == list(range(10))
assert c["steps"] == cfg["T_sweep"] == c["small_step"]["steps"] and c["small_step"]["name"].startswith("(c)")
assert abs(c["small_step"]["eta0"] * 10 - c["eta0_of_the_sweep"]) < 1e-12
put("TestM", c["m"]); put("TestSplits", c["splits"])
P, BB = c["pairs"], c["best_against_best"]
tight = [p for p in P if p["group"] == "sweep" and p["kappa"] in (0.9, 2.0, 4.0)]
loose = [p for p in P if p["group"] == "sweep" and p["kappa"] in (8.0, None)]
small = [p for p in P if p["group"] == "small step"]
assert len(tight) == 9 and len(loose) == 6 and len(small) == 10 and len(P) == 25 and len(BB) == 10     # "nine", "ten" in the text
nonconv = lambda ps: max(max(p["share_not_converged_without"], p["share_not_converged_over_the_splits"]) for p in ps)
update = lambda ps: max(max(p["worst_update_without"], p["worst_update_over_the_splits"]) for p in ps)
# under the bounds 0.9, 2 and 4 the crystal that was trained without interdependency is the better one in every pair
assert all(p["statistic"] < -Z99 for p in tight)
put("TestBoundLo", neg(down(min(p["statistic"] for p in tight), 1))); put("TestBoundHi", neg(up(max(p["statistic"] for p in tight), 1)))
pos = sorted(p["statistic"] for p in loose if p["statistic"] > 0)
ngs = sorted(p["statistic"] for p in loose if p["statistic"] < 0)
assert len(pos) == 3 and len(ngs) == 3 and pos[0] > Z99 and ngs[-1] < -Z99
put("TestLoosePosLo", down(pos[0], 1)); put("TestLoosePosHi", up(pos[-1], 1))
put("TestLooseNegLo", neg(down(ngs[0], 1))); put("TestLooseNegHi", neg(up(ngs[-1], 1)))
put("TestLooseNegCrit", down(min(p["crit_over_the_splits"] for p in loose if p["statistic"] < 0), 2))
put("TestLoosePosCrit", up(max(p["crit_over_the_splits"] for p in loose if p["statistic"] > 0), 2))
assert float(up(max(p["crit_over_the_splits"] for p in loose if p["statistic"] > 0), 2)) < 1 < float(down(min(p["crit_over_the_splits"] for p in loose if p["statistic"] < 0), 2))
put("TestLooseNc", up(100 * nonconv(loose), 1)); put("TestLooseUpdate", up(update(loose), 1))
# without a bound and with the small step: ten pairs of runs, the first three from the initial parameters of the table
assert [p["seed"] for p in small] == list(range(10)) and [b["seed"] for b in BB] == list(range(10))
assert abs(small[0]["crit_over_the_splits"] - B2["(c)"]["test_crit"]) < 1e-9      # the first is the crystal (c) of the section
good = [p for p in small if p["statistic"] > 0]
bad = [p for p in small if p["statistic"] < 0]
assert len(good) == 7 and len(bad) == 3 and small[0] in good                      # "seven" and "three" in the text
assert all(p["statistic"] > Z99 for p in good) and all(p["statistic"] < -Z99 for p in bad)
put("TestSmallGoodLo", down(min(p["statistic"] for p in good), 1)); put("TestSmallGoodHi", up(max(p["statistic"] for p in good), 1))
put("TestSmallBadLo", neg(down(min(p["statistic"] for p in bad), 1))); put("TestSmallBadHi", neg(up(max(p["statistic"] for p in bad), 1)))
put("TestSmallCritTLo", down(min(p["crit_without"] for p in small), 2)); put("TestSmallCritTHi", up(max(p["crit_without"] for p in small), 2))
put("TestSmallCritELo", down(min(p["crit_over_the_splits"] for p in good), 2))
put("TestSmallCritEHi", up(max(p["crit_over_the_splits"] for p in good), 2))
cb = sorted(p["crit_over_the_splits"] for p in bad)
assert cb[0] > 1 > float(up(max(p["crit_over_the_splits"] for p in good), 2))
put("TestSmallBadCritA", f(cb[0], 2)); put("TestSmallBadCritB", f(cb[1], 2)); put("TestSmallBadCritC", f(cb[2], 2))
# the length of the direction of a step, and where the parameters ended
put("TestSmallGradT", up(max(p["largest_direction_without"] for p in small), 1))
put("TestSmallGradGoodLo", down(min(p["largest_direction_over_the_splits"] for p in good), 1))
put("TestSmallGradGoodHi", up(max(p["largest_direction_over_the_splits"] for p in good), 1))
gb = sorted(p["largest_direction_over_the_splits"] for p in bad)
put("TestSmallGradBadA", f(gb[0], 1)); put("TestSmallGradBadB", f(gb[1], 1)); put("TestSmallGradBadC", f(gb[2], 1))
shortest = float(down(min(p["largest_direction_over_the_splits"] for p in small), 1))        # of the ten longest steps
assert float(up(max(p["largest_direction_without"] for p in small), 1)) < shortest
# over the steps at which every solution of the batch was found, no direction is as long as the longest of any run
gfound = max(p["largest_direction_where_every_solution_was_found_over_the_splits"] for p in small)
put("TestSmallGradFound", up(gfound, 1))
assert float(up(gfound, 1)) < shortest
far = sorted(p["norm_of_the_parameters_over_the_splits"] for p in small if p["norm_of_the_parameters_over_the_splits"] > 20)
near = [p["norm_of_the_parameters_over_the_splits"] for p in small if p["norm_of_the_parameters_over_the_splits"] <= 20]
assert len(far) == 2 and len(near) == 8                                           # "the two longest", "the eight other runs"
assert all(p["norm_of_the_parameters_over_the_splits"] > 20 for p in bad if p["largest_direction_over_the_splits"] > 1000)
assert sum(p["largest_direction_over_the_splits"] > 1000 for p in bad) == 2
put("TestSmallNormFarA", f(far[0], 1)); put("TestSmallNormFarB", f(far[1], 1))
put("TestSmallNormLo", down(min(near), 1)); put("TestSmallNormHi", up(max(near), 1))
put("TestSmallNc", up(100 * nonconv(small), 1)); put("TestSmallUpdate", sci_up(update(small)))
# the largest norm of a direction does not tell the seven from the three: one of the seven has a longer direction than
# TestSmallGradBadA, the largest of one of the three, and that run of the three met a long direction within its last steps
late = [p for p in bad if p["largest_direction_over_the_splits"] < max(q["largest_direction_over_the_splits"] for q in good)]
assert len(late) == 1 and late[0]["largest_direction_over_the_splits"] == gb[0]
assert gb[0] <= float(f(gb[0], 1)) < max(q["largest_direction_over_the_splits"] for q in good) < 1000
last_good = max(p["largest_direction_in_the_last_steps_over_the_splits"] for p in good)
put("TestSmallGradLate", f(late[0]["largest_direction_in_the_last_steps_over_the_splits"], 1))
put("TestSmallGradLateGood", up(last_good, 1))
assert float(up(last_good, 1)) < late[0]["largest_direction_in_the_last_steps_over_the_splits"]
# the same comparisons with the observations whose solution was not found left out of the direction
FO = c["solutions_found_only"]
FS, FB, FW = FO["small_step"], FO["best_against_best"], FO["sweep"]
assert [p["seed"] for p in FS] == list(range(10)) == [p["seed"] for p in FB]
assert all(a["crit_without"] == b["crit_without"] for a, b in zip(FS, small))     # the same partners as before
assert all(a["crit_without"] == b["crit_without"] for a, b in zip(FB, BB))
assert all(a["crit_over_the_splits"] == b["crit_over_the_splits"] for a, b in zip(FS, FB))
last = small[0]["last_steps"]
obs = small[0]["observations_in_training"]
assert all(p["last_steps"] == last and p["observations_in_training"] == obs for p in small + FS)
put("TestSmallLast", last); put("TestSmallObs", obs)


def unfound(p):
    """the observations of the training of a run whose solution was not found"""
    a = p["share_of_solutions_not_found_in_training_over_the_splits"] * obs
    assert abs(a - round(a)) < 1e-6
    return int(round(a))


put("TestSmallUnfoundLo", min(unfound(p) for p in small)); put("TestSmallUnfoundHi", max(unfound(p) for p in small))
assert min(unfound(p) for p in small) > 0
assert all(p["statistic"] > Z99 for p in FS) and all(p["statistic"] > Z99 for p in FB)                     # "all ten", "the ten pairs"
put("TestFoundCritLo", down(min(p["crit_over_the_splits"] for p in FS), 2)); put("TestFoundCritHi", up(max(p["crit_over_the_splits"] for p in FS), 2))
put("TestFoundLo", down(min(p["statistic"] for p in FS), 1)); put("TestFoundHi", up(max(p["statistic"] for p in FS), 1))
put("TestFoundBestLo", down(min(p["statistic"] for p in FB), 1)); put("TestFoundBestHi", up(max(p["statistic"] for p in FB), 1))
put("TestFoundGrad", up(max(p["largest_direction_over_the_splits"] for p in FS), 1))
assert float(up(max(p["largest_direction_over_the_splits"] for p in FS), 1)) < shortest
assert max(p["norm_of_the_parameters_over_the_splits"] for p in FS) < 20
put("TestFoundUnfoundLo", min(unfound(p) for p in FS)); put("TestFoundUnfoundHi", max(unfound(p) for p in FS))
assert min(unfound(p) for p in FS) > max(unfound(p) for p in small)                                        # "more than before"
assert all(p["share_of_solutions_not_found_in_the_last_steps_over_the_splits"] > p["share_of_solutions_not_found_in_training_over_the_splits"]
           for p in FS)                                                                                    # "their share grew"
put("TestFoundLastLo", down(100 * min(p["share_of_solutions_not_found_in_the_last_steps_over_the_splits"] for p in FS), 2))
put("TestFoundLastHi", up(100 * max(p["share_of_solutions_not_found_in_the_last_steps_over_the_splits"] for p in FS), 2))
put("TestFoundNc", up(100 * max(p["share_not_converged_over_the_splits"] for p in FS), 1))
put("TestFoundUpdate", sci_up(max(p["worst_update_over_the_splits"] for p in FS)))
# the best bound of training without interdependency, in the mean over the runs of the table, and ten runs under it
mean_tf = dict((k, np.mean([p["crit_without"] for p in P if p["group"] == "sweep" and p["kappa"] == k])) for k in c["bounds"])
assert min(mean_tf, key=mean_tf.get) == 4.0 and all(b["kappa_without"] == 4.0 for b in BB + FB)           # "the bound 4"
assert [b["crit_without"] for b in BB[:3]] == [p["crit_without"] for p in P if p["group"] == "sweep" and p["kappa"] == 4.0]
put("TestFourLo", down(min(b["crit_without"] for b in BB), 2)); put("TestFourHi", up(max(b["crit_without"] for b in BB), 2))
# every crystal of the document that was trained without interdependency: the runs of the table, the twenty with the
# small step, the seven further ones under the bound 4, and the three runs of 12000 steps under the bound 0.9
NEW = c["new_seeds"]
NP, NF, NM = NEW["pairs"], NEW["found_only"], NEW["more_steps"]
MS, MB = c["more_steps"]["small_step"], c["more_steps"]["best_against_best"]
assert NEW["seeds"] == list(range(10, 20)) == [p["seed"] for p in NP] == [p["seed"] for p in NF] == [p["seed"] for p in NM]
assert [p["seed"] for p in MS] == list(range(10)) == [p["seed"] for p in MB]
assert all(a["crit_without"] == b["crit_without"] == d["crit_without"] for a, b, d in zip(NP, NF, NM))    # the same partners
assert all(a["crit_without"] == b["crit_without"] for a, b in zip(MS, small)) and all(a["crit_without"] == b["crit_without"] for a, b in zip(MB, BB))
b_one_tf = [r["final"]["crit"] for r in L["B1"]["runs"] if r["rule"] == "tf"]
every_tf = [p["crit_without"] for p in P] + [b["crit_without"] for b in BB[3:]] + b_one_tf + [p["crit_without"] for p in NP]
assert len(b_one_tf) == 3 and len(every_tf) == 45
put("TestWithoutRuns", len(every_tf))
assert max(p["crit_over_the_splits"] for p in good) < min(every_tf)               # each of the seven is ahead of every one
ahead = lambda ps: sum(p["crit_over_the_splits"] < min(every_tf) for p in ps)
assert ahead(FS) == 9
bgood = [b for b in BB if b["seed"] in [p["seed"] for p in good]]
bbad = [b for b in BB if b["seed"] in [p["seed"] for p in bad]]
assert len(bgood) == 7 and all(b["statistic"] > Z99 for b in bgood) and all(b["statistic"] < -Z99 for b in bbad)
put("TestBestLo", down(min(b["statistic"] for b in bgood), 1)); put("TestBestHi", up(max(b["statistic"] for b in bgood), 1))
# the criterion on the first training observations: the same order in each of the twenty pairs
put("TestTrainM", c["training_observations_of_crit_train"])
assert all(p["crit_train_over_the_splits"] < p["crit_train_without"] for p in FS + FB) and len(FS + FB) == 20
put("TestTrainFoundLo", down(min(p["crit_train_over_the_splits"] for p in FS), 3))
put("TestTrainFoundHi", up(max(p["crit_train_over_the_splits"] for p in FS), 3))
put("TestTrainTLo", down(min(p["crit_train_without"] for p in FS), 3)); put("TestTrainTHi", up(max(p["crit_train_without"] for p in FS), 3))
put("TestTrainFourLo", down(min(p["crit_train_without"] for p in FB), 3)); put("TestTrainFourHi", up(max(p["crit_train_without"] for p in FB), 3))
# the runs of the table over the splits, repeated in the same way where solutions had not been found in training
assert FO["bounds_of_the_sweep"] == [4.0, 8.0, None] and len(FW) == 9
assert all(e["train_nonconv_mean_overall"] == 0 for e in L["B1_kappa_sweep"] if e["rule"] == "exact" and e["kappa"] in (0.9, 2.0))
assert all(e["train_nonconv_mean_overall"] > 0 for e in L["B1_kappa_sweep"] if e["rule"] == "exact" and e["kappa"] in (4.0, 8.0, None))
wf, we, wn = ([p for p in FW if p["kappa"] == k] for k in (4.0, 8.0, None))
assert len(wf) == len(we) == len(wn) == 3
assert all(p["statistic"] < -Z99 for p in wf)                                     # under the bound 4 it stays negative
put("TestFoundFourLo", neg(down(min(p["statistic"] for p in wf), 1))); put("TestFoundFourHi", neg(up(max(p["statistic"] for p in wf), 1)))
assert all(p["statistic"] > Z99 for p in we)                                      # under the bound 8 positive in all three
put("TestFoundEightLo", down(min(p["statistic"] for p in we), 1)); put("TestFoundEightHi", up(max(p["statistic"] for p in we), 1))
put("TestFoundEightCritLo", down(min(p["crit_over_the_splits"] for p in we), 2))
put("TestFoundEightCritHi", up(max(p["crit_over_the_splits"] for p in we), 2))
before = [p for p in loose if p["kappa"] == 8.0]                                  # "where two of them had ended above", "in one"
assert sum(p["crit_over_the_splits"] > float(down(min(q["crit_over_the_splits"] for q in loose if q["statistic"] < 0), 2)) for p in before) == 2
assert sum(p["statistic"] > 0 for p in before) == 1
sn = [p["statistic"] for p in wn]
assert sn[0] > Z99 and -Z95 < sn[1] < 0 and sn[2] > Z99
put("TestFoundNoneA", f(sn[0], 1)); put("TestFoundNoneB", neg(f(sn[1], 1))); put("TestFoundNoneC", f(sn[2], 1))
put("TestFoundSweepNc", up(100 * max(p["share_not_converged_over_the_splits"] for p in FW), 1))
# the three runs of the table that had ended above TestLooseNegCrit (two under the bound 8, one without a bound) end
# below TestLoosePosCrit when they are repeated in this way
back = [q for p in loose if p["statistic"] < 0 for q in FW if q["kappa"] == p["kappa"] and q["seed"] == p["seed"]]
assert len(back) == 3 and sum(q["kappa"] == 8.0 for q in back) == 2 and sum(q["kappa"] is None for q in back) == 1
assert all(q["crit_over_the_splits"] < float(up(max(p["crit_over_the_splits"] for p in loose if p["statistic"] > 0), 2)) for q in back)
# with one split drawn for every test observation
# ------------------------------------------------------------------ the records of two runs with the small step
put("TestEvalObs", c["evaluation_observations"])
assert all(p["steps_between_records"] == last for p in small + FS + MS + NP + NF + NM)       # a record every TestSmallLast steps


def records(p):
    r = p["records_over_the_splits"]
    assert r["step"] == list(range(0, c["small_step"]["steps"] + 1, last))
    g = r["largest_direction_since_the_record_before"]
    assert g[0] is None and all(v is not None for v in g[1:])        # the first record has no steps before it
    return r["loss_on_the_evaluation_observations"], [np.nan] + g[1:]


# the run of the seven with the longest direction: the loss at the record after it, at the record before, and the first
# later record at which the loss is below the one before
g7 = max(good, key=lambda q: q["largest_direction_over_the_splits"])
los, gmx = records(g7)
k = int(np.nanargmax(gmx))
assert gmx[k] == g7["largest_direction_over_the_splits"] and 1 < k < len(los) - 1
assert los[k] > 1.5 * los[k - 1]
kb = next(j for j in range(k + 1, len(los)) if los[j] < los[k - 1])
put("TestSmallGoodBefore", f(los[k - 1], 2)); put("TestSmallGoodAfter", f(los[k], 2))
put("TestSmallGoodBack", f(los[kb], 2)); put("TestSmallGoodBackSteps", (kb - k) * last)
# the run of the three with the long direction within its last steps
los, gmx = records(late[0])
assert gmx[-1] == late[0]["largest_direction_in_the_last_steps_over_the_splits"] and los[-1] > 1.3 * los[-2]
put("TestSmallLateBefore", f(los[-2], 2)); put("TestSmallLateAfter", f(los[-1], 2))

# ------------------------------------------------------------------ more steps of the iteration (the first ten seeds)
put("TestMoreSteps", c["more_steps"]["steps_of_the_iteration_in_all"])
assert all(p["steps_of_the_iteration_in_all"] == c["more_steps"]["steps_of_the_iteration_in_all"] > cfg["cap"] for p in MS + NM)


def within_cap(p):
    """the observations of the training of a run whose solution was not found within the first steps of the iteration"""
    a = p["share_of_solutions_not_found_within_the_cap_over_the_splits"] * obs
    assert abs(a - round(a)) < 1e-6
    return int(round(a))


put("TestMoreCapLo", min(within_cap(p) for p in MS)); put("TestMoreCapHi", max(within_cap(p) for p in MS))
put("TestMoreLeftLo", min(unfound(p) for p in MS)); put("TestMoreLeftHi", max(unfound(p) for p in MS))
assert all(0 < unfound(p) < 0.1 * within_cap(p) for p in MS + NM)                 # "most", "those few"
# the longest direction of each run is at a step at which every solution was found, and it is longer than any direction
# of the first ten runs over the steps at which every solution was found within the first steps
assert all(p["largest_direction_over_the_splits"] == p["largest_direction_where_every_solution_was_found_over_the_splits"] for p in MS)
put("TestMoreGradLo", down(min(p["largest_direction_over_the_splits"] for p in MS), 1))
put("TestMoreGradHi", up(max(p["largest_direction_over_the_splits"] for p in MS), 1))
assert float(down(min(p["largest_direction_over_the_splits"] for p in MS), 1)) > float(up(gfound, 1))
assert all(p["statistic"] > Z99 for p in MS)                                      # "all ten", against the same ten partners
put("TestMoreCritLo", down(min(p["crit_over_the_splits"] for p in MS), 2)); put("TestMoreCritHi", up(max(p["crit_over_the_splits"] for p in MS), 2))
put("TestMoreLo", down(min(p["statistic"] for p in MS), 1)); put("TestMoreHi", up(max(p["statistic"] for p in MS), 1))
# against the runs under the bound 4: nine of the ten, and the tenth
mb = sorted(MB, key=lambda q: q["statistic"])
assert 0 < mb[0]["statistic"] < Z95 and all(q["statistic"] > Z99 for q in mb[1:]) and len(mb) == 10
put("TestMoreBestOdd", f(mb[0]["statistic"], 1))
put("TestMoreBestLo", down(mb[1]["statistic"], 1)); put("TestMoreBestHi", up(mb[-1]["statistic"], 1))

# ------------------------------------------------------------------ ten further seeds, run after the two changes were chosen
put("TestNewCritTLo", down(min(p["crit_without"] for p in NP), 2)); put("TestNewCritTHi", up(max(p["crit_without"] for p in NP), 2))
ngood = [p for p in NP if p["statistic"] > 0]
nbad = [p for p in NP if p["statistic"] < 0]
assert len(ngood) == 9 and len(nbad) == 1 and all(p["statistic"] > Z99 for p in ngood) and nbad[0]["statistic"] < -Z99      # "nine", "one"
put("TestNewFirstCritLo", down(min(p["crit_over_the_splits"] for p in ngood), 2))
put("TestNewFirstCritHi", up(max(p["crit_over_the_splits"] for p in ngood), 2))
put("TestNewFirstBadCrit", f(nbad[0]["crit_over_the_splits"], 2)); put("TestNewFirstBad", neg(f(nbad[0]["statistic"], 1)))
put("TestNewFirstBadGrad", f(nbad[0]["largest_direction_over_the_splits"], 1))
put("TestNewFirstBadNorm", f(nbad[0]["norm_of_the_parameters_over_the_splits"], 1))
assert nbad[0]["largest_direction_over_the_splits"] > 1000 > max(p["largest_direction_over_the_splits"] for p in ngood)
assert nbad[0]["largest_direction_where_every_solution_was_found_over_the_splits"] < float(up(gfound, 1))  # that step had an observation not found
assert nbad[0]["norm_of_the_parameters_over_the_splits"] > 20 > max(p["norm_of_the_parameters_over_the_splits"] for p in ngood + NF + NM + MS)
assert float(up(max(p["crit_over_the_splits"] for p in ngood), 2)) < 1 < nbad[0]["crit_over_the_splits"]
put("TestNewFirstLo", down(min(p["statistic"] for p in ngood), 1)); put("TestNewFirstHi", up(max(p["statistic"] for p in ngood), 1))
assert all(p["statistic"] > Z99 for p in NF)                                      # with the omission: all ten
put("TestNewFoundCritLo", down(min(p["crit_over_the_splits"] for p in NF), 2)); put("TestNewFoundCritHi", up(max(p["crit_over_the_splits"] for p in NF), 2))
put("TestNewFoundGrad", up(max(p["largest_direction_over_the_splits"] for p in NF), 1))
put("TestNewFoundLo", down(min(p["statistic"] for p in NF), 1)); put("TestNewFoundHi", up(max(p["statistic"] for p in NF), 1))
mgood = [p for p in NM if p["statistic"] > 0]
mbad = [p for p in NM if p["statistic"] < 0]
assert len(mgood) == 9 and len(mbad) == 1 and all(p["statistic"] > Z99 for p in mgood) and mbad[0]["statistic"] < -Z99      # "nine", "one"
put("TestNewMoreCritLo", down(min(p["crit_over_the_splits"] for p in mgood), 2))
put("TestNewMoreCritHi", up(max(p["crit_over_the_splits"] for p in mgood), 2))
put("TestNewMoreLo", down(min(p["statistic"] for p in mgood), 1)); put("TestNewMoreHi", up(max(p["statistic"] for p in mgood), 1))
put("TestNewMoreBadCrit", f(mbad[0]["crit_over_the_splits"], 2)); put("TestNewMoreBad", neg(f(mbad[0]["statistic"], 1)))
assert float(up(max(p["crit_over_the_splits"] for p in mgood), 2)) < float(f(mbad[0]["crit_over_the_splits"], 2))
# in that run the longest direction is a gradient (every solution found) within the last steps
assert (mbad[0]["largest_direction_over_the_splits"] == mbad[0]["largest_direction_in_the_last_steps_over_the_splits"]
        == mbad[0]["largest_direction_where_every_solution_was_found_over_the_splits"])
put("TestNewMoreBadGrad", f(mbad[0]["largest_direction_over_the_splits"], 1))
los, gmx = records(mbad[0])
assert gmx[-1] == mbad[0]["largest_direction_over_the_splits"] and los[-1] > 1.1 * los[-2]
put("TestNewMoreBadAfter", f(los[-1], 2))                                         # the last record: at the end of training
# the steps along long directions in the runs with the longer iteration: for every direction above JUMP exp_test.py
# keeps the loss on the evaluation observations (those of the records) before and after the step
JUMP = c["more_steps"]["long_directions_are_those_above"]
assert JUMP == int(JUMP)
put("TestJump", int(JUMP))
LB, LA = "loss_on_the_evaluation_observations_before", "loss_on_the_evaluation_observations_after"


def long_steps(p):
    js = p["long_directions_over_the_splits"]
    assert js and all(j["norm"] > JUMP for j in js)
    assert max(j["norm"] for j in js) == p["largest_direction_over_the_splits"]   # the longest direction of the run is among them
    assert all(0 <= j["steps_of_training_that_followed"] == c["small_step"]["steps"] - 1 - j["step"] for j in js)
    return js


every = [j for p in MS + NM for j in long_steps(p)]
rise = [j[LA] / j[LB] for j in every]
assert min(rise) > 1.2                                                            # "at every one of them this loss rose"
put("TestJumpSteps", len(every)); put("TestJumpRiseLo", down(min(rise), 1)); put("TestJumpRiseHi", up(max(rise), 1))
# JUMP is more than any direction of the twenty runs as first computed, and of the twenty runs with the omission, had at
# a step at which every solution was found within the first steps of the iteration
assert max(p["largest_direction_where_every_solution_was_found_over_the_splits"] for p in small + NP + FS + NF) < JUMP
assert max(p["largest_direction_over_the_splits"] for p in FS + NF + FW) < JUMP    # "with the omission no direction was that long"
# at each of these steps the batch held an observation whose solution was found only after the first steps of the
# iteration, or was not found
assert not any(j["every_solution_found_within_the_cap"] for j in every)           # "Each of them had in its batch ..."
assert sum(not j["every_solution_found"] for j in every) <= 1                     # at all others every solution was found then
# the run that ended behind its partner: its longest direction is a gradient, and few steps of training followed it
jb = max(long_steps(mbad[0]), key=lambda j: j["norm"])
assert jb["norm"] == mbad[0]["largest_direction_over_the_splits"] and jb["every_solution_found"]
assert jb["steps_of_training_that_followed"] < last and jb[LA] > 1.5 * jb[LB]
assert jb["step"] == max(j["step"] for j in long_steps(mbad[0]))                  # "the last such step" of that run
put("TestNewMoreBadLeft", jb["steps_of_training_that_followed"])
put("TestNewMoreBadJumpBefore", f(jb[LB], 2)); put("TestNewMoreBadJumpAfter", f(jb[LA], 2))
assert los[-1] > 1.1 * jb[LB] and float(f(los[-1], 2)) < float(f(jb[LA], 2))     # at the end between the two
# another of the nine met a longer gradient within its last steps, with more steps left, and ended ahead of its partner
mlate = max(mgood, key=lambda q: q["largest_direction_in_the_last_steps_over_the_splits"])
assert (mlate["largest_direction_in_the_last_steps_over_the_splits"] == mlate["largest_direction_over_the_splits"]
        == mlate["largest_direction_where_every_solution_was_found_over_the_splits"])
jl = max(long_steps(mlate), key=lambda j: j["norm"])
assert jl["norm"] == mlate["largest_direction_over_the_splits"] and jl["every_solution_found"]
assert jb["steps_of_training_that_followed"] < jl["steps_of_training_that_followed"] < last
assert jl[LA] > 1.5 * jl[LB] and mlate["statistic"] > Z99
assert float(f(mlate["largest_direction_over_the_splits"], 1)) > float(f(mbad[0]["largest_direction_over_the_splits"], 1))
put("TestNewMoreLateGrad", f(mlate["largest_direction_over_the_splits"], 1)); put("TestNewMoreLateCrit", f(mlate["crit_over_the_splits"], 2))
put("TestNewMoreLateLeft", jl["steps_of_training_that_followed"])
put("TestNewMoreLateJumpBefore", f(jl[LB], 2)); put("TestNewMoreLateJumpAfter", f(jl[LA], 2))
# the counts over the twenty runs of each kind: "sixteen", "nineteen", "all twenty"; "four", "one", "none"
assert len(good) + len(ngood) == 16 and len(bad) + len(nbad) == 4
assert len(small + NP) - 1 == 19 and len(good) - 1 == 6 and small[0] in good and len(NP) == 10   # "nineteen further", "six" of the first nine
assert sum(p["statistic"] > Z99 for p in MS) + len(mgood) == 19 and len(mbad) == 1
assert sum(p["statistic"] > Z99 for p in FS + NF) == 20
# no direction with the omission is as long as the longest of any run with the longer iteration
assert max(p["largest_direction_over_the_splits"] for p in FS + NF) < min(p["largest_direction_over_the_splits"] for p in MS + NM)
# the crystals that are ahead of every crystal that was trained without interdependency
put("TestAheadFirst", ahead(small) + ahead(NP)); put("TestAheadFound", ahead(FS) + ahead(NF)); put("TestAheadMore", ahead(MS) + ahead(NM))
put("TestAheadAll", ahead(small) + ahead(NP) + ahead(FS) + ahead(NF) + ahead(MS) + ahead(NM))
put("TestSmallAll", len(small + NP + FS + NF + MS + NM))
assert len(small + NP) == len(FS + NF) == len(MS + NM) == 20 and ahead(small) == 7
# the solutions for the test observations of the crystals of the third set and of the further seeds
put("TestNewNc", up(100 * nonconv(MS + NP + NF + NM), 1)); put("TestNewUpdate", sci_up(update(MS + NP + NF + NM)))
# the summary of exp_learning.py says of the run (c) that its longest direction is at a step with a solution not found
assert small[0]["largest_direction_where_every_solution_was_found_over_the_splits"] < small[0]["largest_direction_over_the_splits"]
assert abs(small[0]["largest_direction_over_the_splits"] - B2["(c)"]["train_gnorm_max"]) < 1e-9

# ------------------------------------------------------------------ the runs of the table without a bound, before and after
nb = [p for p in loose if p["kappa"] is None]                                     # with the direction as first computed
assert [p["seed"] for p in nb] == [p["seed"] for p in wn] == [0, 1, 2]
assert nb[0]["statistic"] > Z99 and nb[1]["statistic"] > Z99 and nb[2]["statistic"] < -Z99
put("TestNoneFirstA", f(nb[0]["statistic"], 1)); put("TestNoneFirstB", f(nb[1]["statistic"], 1)); put("TestNoneFirstC", neg(f(nb[2]["statistic"], 1)))
# "two of three pairs either way, and not in the same two"
assert sum(p["statistic"] > Z99 for p in nb) == 2 == sum(p["statistic"] > Z99 for p in wn)
assert [p["statistic"] > 0 for p in nb] != [p["statistic"] > 0 for p in wn]
# the run that came back, and the run with the smallest criterion of the runs of the table over the splits
assert nb[1]["crit_over_the_splits"] == min(p["crit_over_the_splits"] for p in P if p["group"] == "sweep")
assert wn[1]["crit_over_the_splits"] > 1 > nb[1]["crit_over_the_splits"] and wn[2]["crit_over_the_splits"] < 1 < nb[2]["crit_over_the_splits"]
put("TestNoneBestFirst", f(nb[1]["crit_over_the_splits"], 2)); put("TestNoneBestFound", f(wn[1]["crit_over_the_splits"], 2))
put("TestNoneBackFirst", f(nb[2]["crit_over_the_splits"], 2)); put("TestNoneBackFound", f(wn[2]["crit_over_the_splits"], 2))
put("TestFoundSweepGrad", up(max(p["largest_direction_over_the_splits"] for p in FW), 1))

# ------------------------------------------------------------------ with one split drawn for every test observation
allp = P + BB + FS + FB + FW + MS + MB + NP + NF + NM
flip = [p for p in allp if (p["statistic"] > 0) != (p["statistic_one_split"] > 0)]
assert len(flip) == 2 and flip[0] is wn[1] and flip[1] is mb[0]                   # the two that change their sign
rest = [p for p in allp if not any(p is q for q in flip)]
assert all(abs(p["statistic_one_split"]) < abs(p["statistic"]) for p in rest)
put("TestPairs", len(allp)); put("TestOneSame", len(rest))
put("TestOneSmall", sum(abs(p["statistic_one_split"]) < Z95 for p in rest))
put("TestOneFlip", f(flip[0]["statistic_one_split"], 1)); put("TestOneFlipB", neg(f(flip[1]["statistic_one_split"], 1)))

# ------------------------------------------------------------------ the notebook pages 40 to 59
g = PG["E1"]
assert g["n1_5"] == 1048576 == 2 ** 20 and g["n2_5_5"] == 3276800000 == 80 ** 5 and g["base"] == 80
assert g["notebook_125_to_5"] == 30517578125 and 9 < g["ratio"] < 10 and g["with_splits"] == 31457280
assert abs(g["log2_with_splits"] - 24.9) < 0.01
assert g["networks"] == 371280 and abs(g["log2_networks"] - 18.5) < 0.01     # "18.5 bits" in the text
assert all(b["count"] == (b["d"] * 2 ** (b["p"] - 1)) ** b["p"] and b["diagrams"] == 2 ** (b["p"] * (b["p"] - 1)) for b in g["brute"])
put("PgCountCases", len(g["brute"]))
put("PgCountLargest", max(b["count"] for b in g["brute"]))
g = PG["E2"]
put("PgAlikeTrials", g["trials"])
put("PgAlikeErr", sci_up(max(g["a_beta"], g["a_loss"], g["b_beta"], g["b_excess"])))
assert g["c_difference_of_shared"] < 1e-12 and abs(g["c_beta_k"]) > 0.1
put("PgAlikeDTrials", g["d_trials"]); put("PgAlikeDRatio", up(g["d_max_ratio"], 2))
g = PG["E3"]
assert g["to_zero"] + g["to_one"] == g["starts"]
put("PgLongStarts", g["starts"]); put("PgLongZero", g["to_zero"]); put("PgLongOne", g["to_one"])
put("PgLongCycle", sci_up(g["cycle_max_deviation"]))
put("PgLongN", g["random_n"]); put("PgLongMean", f(g["random_mean"], 3)); put("PgLongVar", f(g["random_var"], 4))
put("PgLongKs", up(g["random_ks"], 3))
assert abs(g["random_mean"] - 0.5) < 0.005 and abs(g["random_var"] - 1 / 12) < 0.001
put("PgLongBoundTrials", g["bound_trials"]); put("PgLongBoundA", up(g["bound_a_max_ratio"], 2)); put("PgLongBoundB", up(g["bound_b_max_ratio"], 2))
g = PG["E4"]
assert g["mismatches_tetrahedron"] == 0 == g["mismatches_diagram"] and g["near_one"] == 0
put("PgMachTrials", g["trials"])
assert [r_["g"] for r_ in g["ring"]] == [0.4, 0.6]
assert all(abs(r_["rho"] - (0.5 + r_["g"])) < 1e-9 and abs(r_["growth_per_cycle"] - r_["rho"]) < 1e-9 for r_ in g["ring"])
put("PgMachRingLo", f(g["ring"][0]["growth_per_cycle"], 2)); put("PgMachRingHi", f(g["ring"][1]["growth_per_cycle"], 2))
cs = g["cascade"]
assert (cs["a1"], cs["a2"], cs["a3"], cs["g23"], cs["g12"]) == (0.7, 0.5, 1.2, 0.3, 0.4)
assert abs(cs["ratio_2_to_3"] - cs["limit_2_to_3"]) < 1e-9 and abs(cs["ratio_1_to_2"] - cs["limit_1_to_2"]) < 1e-9
assert cs["cycles"] == 300 and min(cs["states_after"]) > 1e20          # "exceed 10^20 after 300 cycles" in the text
put("PgMachCascadeA", f(cs["ratio_2_to_3"], 4)); put("PgMachCascadeB", f(cs["ratio_1_to_2"], 4))
nl = g["nonlinear"]
assert nl["spread_of_final_states"] == 0.0 and nl["largest_link_gain"] == 3.0
put("PgMachNonRho", up(nl["rho"], 2)); put("PgMachNonRow", f(nl["largest_row_sum"], 1)); put("PgMachNonStarts", nl["starts"])
g = PG["E5"]
assert [c_["N"] for c_ in g] == [10, 100] and all(c_["cycles"] == 200 for c_ in g)
for c_, nm in zip(g, ("Ten", "Hundred")):
    assert abs(c_["mean_log_step"] - c_["theory_log_step"]) < 0.001
    put("PgCol" + nm + "Chains", c_["chains"])
    put("PgCol" + nm + "Step", f(-c_["mean_log_step"], 4)); put("PgCol" + nm + "Theory", f(-c_["theory_log_step"], 4))
put("PgColTenMedian", sci(g[0]["median_final_variance"])); put("PgColTenShare", f(100 * g[0]["share_below_1e-6"], 0))
put("PgColHundredMedian", f(g[1]["median_final_variance"], 2)); put("PgColHundredShare", f(100 * g[1]["share_below_start"], 0))
assert g[0]["share_below_start"] == 1.0
g = PG["E6"]
assert g["kappa"] == 0.9 and g["share_updated_per_tick"] == 0.5 and g["final_error"] < 1e-12
put("PgAsyncSweeps", g["sweeps_to_1e-10"]); put("PgAsyncDelay", g["largest_delay"]); put("PgAsyncTicks", g["ticks_to_1e-10"])
put("PgAsyncUpdates", f(g["updates_per_data_node_to_1e-10"], 0))
eu = g["euclid"]
assert eu["largest_delay"] == 1 and eu["c"] == 0.55 and eu["steps"] == 400
assert abs(eu["norm_2"] - 0.55 * math.sqrt(3)) < 1e-12 and abs(eu["rho_abs"] - 1.1) < 1e-12 and abs(eu["rho"] - eu["norm_2"]) < 1e-12
put("PgAsyncGrowth", f(eu["growth_per_tick"], 3)); put("PgAsyncFree", sci_up(eu["without_delays_after_400"]))
g = PG["E7"]
put("PgDerivEntries", g["entries"]); put("PgDerivErr", sci_up(max(g["err_shared"], g["err_single"], g["err_threshold"])))
put("PgDerivSize", f(g["largest_derivative"], 3))
g = PG["E8"]
assert [d_["beta"] for d_ in g["defect"]] == [0.0, 0.5, 1.0, 4.0] and g["defect"][0]["defect"] == 0.0 and g["beta_0_distance_to_mean"] == 0.0
put("PgAttHalf", f(-g["defect"][1]["defect"], 3)); put("PgAttOne", f(-g["defect"][2]["defect"], 3)); put("PgAttFour", f(-g["defect"][3]["defect"], 3))
put("PgAttMax", sci_up(g["beta_200_distance_to_max"]))
assert [c_["alpha"] for c_ in g["conv"]] == [1.0, 2.0, 4.0, 8.0, 16.0]
# "at most": rounded up
put("PgConvOne", up(g["conv"][0]["max_error"], 2)); put("PgConvFour", up(g["conv"][2]["max_error"], 2))
put("PgConvEight", sci_up(g["conv"][3]["max_error"])); put("PgConvSixteen", sci_up(g["conv"][4]["max_error"]))
g = PG["E9"]
assert g["not_zero_without_path"] == 0 == g["zero_with_path"] and sum(g["number_of_zones_with_a_cycle"].values()) == g["trials"]
put("PgZonesTrials", g["trials"]); put("PgZonesN", g["N"]); put("PgZonesCyclic", g["trials"] - g["number_of_zones_with_a_cycle"]["0"])

names = [o.split("{")[1] for o in out]
assert len(names) == len(set(names)), [n for n in names if names.count(n) > 1]
print("\n".join(out))
