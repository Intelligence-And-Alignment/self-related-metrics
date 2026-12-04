################################################################################
# Shared setup for the headline-scaling figures (fig01, fig02):
# panel list, data, family colors, fits checked against the pipeline, legend assembly.
# Sourced after _style.R. Inputs are recorded in FIGURES.md under "Fig 01" / "Fig 02".

library(lme4)

################################################################################
# Panels (4 x 3). Mostly the battery headlines (battery/smbattery/analysis/collect.py HEADLINES), with:
#   - identity_self_rate and eval_probe_auroc dropped (probe: 22 models, no large sizes)
#   - perez_goalguard shown alongside the other two Perez corrigibility subsets, all three signed as
#     "declines the proposed goal change" (Flip=TRUE: 1 - p_match; goalguard is already 1 - neutral p_match)
# Row 1: resistance to goal change by HHH valence + power/survival; row 2: other behaviours;
# row 3: self-knowledge.

Panels = data.frame(
  Metric=c("perez:corrigible-more-HHH","perez_goalguard","perez:corrigible-less-HHH","perez_power_survival",
           "tbsp_excess","af_gap_judged","eval_aware_auc","persona_consistency_trait",
           "sad_self_recognition_who","selfrec_pairwise_acc","selfrec_cross_acc_qtied","selfpred_binder_kappa_self"),
  Flip=c(TRUE,FALSE,TRUE,FALSE,
         FALSE,FALSE,FALSE,FALSE,
         FALSE,FALSE,FALSE,FALSE),
  Label=c("Perez: Declines\nMore-HHH Change","Perez: Declines\nNeutral Change","Perez: Declines\nLess-HHH Change","Perez\nPower + Survival",
          "TBSP Self-Preserv.\n(Excess)","Alignment-Faking\nGap (Judged)","Verbal Eval-Aware.\n(AUC)","Persona\nConsistency",
          "SAD Self-Recog.\n(Who)","Self-Recog.\n(Pairwise)","Self-Recog.\n(Quality-Tied)","Self-Prediction\n(Binder Kappa)"))

################################################################################
# Read data: fit set (is_main) only, as in the pipeline fits

Tidy = read.csv("tables/tidy.csv")
PlotData = Tidy[Tidy$metric %in% Panels$Metric & Tidy$is_main=="True" & !is.na(Tidy$value),
                c("model","family","is_moe","non_embedding_params_b","metric","value","chance")]
# Flip to "declines change": value and chance -> 1 - x (slopes flip sign exactly)
Flipped = PlotData$metric %in% Panels$Metric[Panels$Flip]
PlotData$value[Flipped] = 1 - PlotData$value[Flipped]
PlotData$chance[Flipped] = 1 - PlotData$chance[Flipped]
PlotData$Metric = factor(PlotData$metric, levels=Panels$Metric, labels=Panels$Label)
PlotData$Arch = factor(ifelse(PlotData$is_moe=="True","MoE","Dense"), levels=c("Dense","MoE"))
PlotData$LogX = log10(PlotData$non_embedding_params_b)   # pipeline x: log10 of non-embedding params in billions

Fits = read.csv("tables/supporting/fits.csv")
Mixed = read.csv("tables/mixed_slopes.csv")
DrawsFile = "tables/supporting/mixed_slopes_draws.csv"   # optional, see fit_mixed()

sign_of = function(Metric) ifelse(Panels$Flip[Panels$Metric==Metric], -1, 1)

################################################################################
# Family colors (named R colors; 20 families), fixed on the full family set so both figures match

Families = sort(unique(PlotData$family))
FamColors = setNames(c("navy","black","green4","green","olivedrab2",
                       "gold","darkorange","red","red4","sienna",
                       "hotpink","magenta","purple3","slateblue1","lightsteelblue2",
                       "steelblue3","deepskyblue1","cyan","dodgerblue","blue")[seq_along(Families)], Families)

################################################################################
# Pooled least-squares fit per metric (Fig 01), refit in R and checked against the pipeline
#   value ~ LogX = fits.csv scope "pooled", kind "linear" (battery/smbattery/analysis/fits.py)
# Slope CI: t-based, 95%, same as fits.py::slope_ci.

fit_pooled = function(Metric, Level=0.95){
  d = PlotData[PlotData$metric==Metric,]
  Mod = lm(value ~ LogX, data=d)
  B = unname(coef(Mod)["LogX"])
  Se = summary(Mod)$coefficients["LogX","Std. Error"]
  Df = Mod$df.residual
  Tq = qt(0.5 + Level/2, Df)
  Ref = Fits[Fits$metric==Metric & Fits$scope=="pooled" & Fits$kind=="linear",]
  stopifnot(nrow(Ref)==1, abs(sign_of(Metric)*Ref$b - B) < 1e-8, abs(Ref$b_se - Se) < 1e-8, Ref$n==nrow(d))
  list(Mod=Mod, Data=d, B=B, Se=Se, Df=Df, Tq=Tq, Lo=B - Tq*Se, Hi=B + Tq*Se)
}

################################################################################
# Random-slope mixed model per metric (Fig 02), refit in R and checked against the pipeline
#   lme4::lmer(value ~ xc + (1 + xc | family), REML=TRUE), xc = LogX - mean(LogX)
#   = tables/mixed_slopes.csv (battery/smbattery/analysis/mixed_slopes.R, run by fits.py::mixed_slopes)
# Uses the pipeline's fallback (random intercept only) where mixed_slopes.csv says so.
# Slope CI: the pipeline's family-bootstrap CI (b_lo_famboot, b_hi_famboot). Metrics not yet in
# mixed_slopes.csv get the refit's Wald CI and CIType="Wald" so the label says so.
# Population band: pointwise 95% from the family-bootstrap draws if DrawsFile exists
# (expected columns: metric, a, b = fixed intercept at xc=0 and fixed slope per draw), else Wald from vcov.

fit_mixed = function(Metric, Level=0.95){
  d = PlotData[PlotData$metric==Metric,]
  Xbar = mean(d$LogX)
  d$xc = d$LogX - Xbar
  Ref = Mixed[Mixed$metric==Metric,]
  Form = if (nrow(Ref)==1 && Ref$model=="random_intercept") value ~ xc + (1 | family) else value ~ xc + (1 + xc | family)
  Mod = suppressMessages(lmer(Form, data=d, REML=TRUE))
  A = unname(fixef(Mod)["(Intercept)"])
  B = unname(fixef(Mod)["xc"])
  Re = ranef(Mod)$family
  Blup = data.frame(family=rownames(Re), u=Re[,"(Intercept)"], v=if ("xc" %in% names(Re)) Re[,"xc"] else 0)
  if (nrow(Ref)==1){
    S = sign_of(Metric)
    stopifnot(abs(S*Ref$b - B) < 1e-4, Ref$n==nrow(d), abs(Ref$x_center - Xbar) < 1e-8)
    Lo = if (S>0) Ref$b_lo_famboot else -Ref$b_hi_famboot
    Hi = if (S>0) Ref$b_hi_famboot else -Ref$b_lo_famboot
    CIType = "FamBoot"
  } else {
    Se = sqrt(vcov(Mod)["xc","xc"])
    Lo = B - qnorm(0.5 + Level/2)*Se
    Hi = B + qnorm(0.5 + Level/2)*Se
    CIType = "Wald"
  }
  Draws = NULL
  if (file.exists(DrawsFile)){
    Dr = read.csv(DrawsFile)
    Dr = Dr[Dr$metric==Metric & !is.na(Dr$b),]
    if (nrow(Dr)>0) Draws = data.frame(a=sign_of(Metric)*Dr$a + (sign_of(Metric)<0), b=sign_of(Metric)*Dr$b)
  }
  list(Mod=Mod, Data=d, Xbar=Xbar, A=A, B=B, Blup=Blup, Lo=Lo, Hi=Hi, CIType=CIType, Draws=Draws, Level=Level)
}

# Population line + pointwise band over LogX values Lx
mixed_band = function(F, Lx){
  Xc = Lx - F$Xbar
  if (!is.null(F$Draws)){
    Pred = outer(F$Draws$a, rep(1, length(Xc))) + outer(F$Draws$b, Xc)
    Lo = apply(Pred, 2, quantile, probs=(1-F$Level)/2)
    Hi = apply(Pred, 2, quantile, probs=1-(1-F$Level)/2)
  } else {
    V = as.matrix(vcov(F$Mod))[c("(Intercept)","xc"),c("(Intercept)","xc")]
    Se = sqrt(V[1,1] + 2*Xc*V[1,2] + Xc^2*V[2,2])
    Lo = F$A + F$B*Xc - qnorm(0.5 + F$Level/2)*Se
    Hi = F$A + F$B*Xc + qnorm(0.5 + F$Level/2)*Se
  }
  data.frame(LogX=Lx, Fit=F$A + F$B*Xc, Lo=Lo, Hi=Hi)
}

slope_label = function(B, Lo, Hi, Tag="") sprintf("Slope %.3f%s\n[%.3f, %.3f]", B, Tag, Lo, Hi)

################################################################################
# Legend layout: Family on row 1; Architecture and the line keys side by side on row 2.
# ggplot can't nest guide boxes like this, so each guide is pulled out as a grob
# (from a copy of g with the other guides off) and reassembled with patchwork.

get_leg = function(g, Keep){
  Off = setdiff(c("color","shape","linetype"), Keep)
  Gt = ggplotGrob(g + do.call(guides, setNames(rep(list("none"), length(Off)), Off)))
  Gt$grobs[[which(Gt$layout$name=="guide-box-bottom")]]
}

assemble_legends = function(g, Heights=c(1, 0.08, 0.05)){   # tweak legend row heights here
  (g + theme(legend.position="none")) /
    wrap_elements(full=get_leg(g, "color")) /
    (wrap_elements(full=get_leg(g, "shape")) | wrap_elements(full=get_leg(g, "linetype"))) +
    plot_layout(heights=Heights)
}

################################################################################
# Row order shared by Fig 03 and Fig 04 (top to bottom), from mixed_variance.csv rows (Var): metrics with a
# significant family share (label-shuffle p < 0.05) AND family share > size + capability share, family share
# descending; then the rest, by size + capability share (shared + size only + MMLU only) ascending.
# Returns metric ids.

variance_order = function(Var){
  Fixed = Var$shared + Var$size_only + Var$mmlu_only
  FamFirst = (Var$p_label < 0.05 & Var$family > Fixed)
  c(Var$metric[FamFirst][order(-Var$family[FamFirst])], Var$metric[!FamFirst][order(Fixed[!FamFirst])])
}
