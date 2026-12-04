################################################################################
# Table 01: the battery's metrics, one row per distinct metric (the 36 `include` rows of metric_classes.csv),
# headline panel metrics first (power + survival shown as its two components, as in Fig 07).
# Results columns come from tables/all_metrics/ (same mixed model as Figs 03, 04, 06, 07):
#   size slope    = b_size, fit (b) value ~ size + (1 + size | family), per decade of non-embedding params,
#                   family-bootstrap 95% CI
#   explained     = 1 - resid (R2_conditional of fit (a) value ~ size + mmlu + (1 + size | family))
#   family_frac   = family / (1 - resid), as Fig 07b; p_label = family label-shuffle p
# "Declines" Perez subsets (more-/less-HHH) are flipped to 1 - p_match, so their slope sign is negated and the CI
# swapped (as in Figs 02-07; variance shares are unchanged by the flip).
# Construct and display-formatted columns (*_fmt) feed table01_docx.py. MMLU-Pro is appended as the covariate row: its size slope is the
# fixed slope of lmer(acc ~ size + (1 + size | family)) on the 60 fit-set models (as Fig 05), no CI.
# Output: tables/supporting/Table01_Metrics.csv

# Run from the repository root (or open self-related-metrics.Rproj).
source("figures/_headlines.R")   # Panels (headline metrics, flips)
library(lme4)

Classes = read.csv("figures/metric_classes.csv")
Var = read.csv("tables/all_metrics/variance.csv")
Cap = read.csv("tables/all_metrics/capability.csv")
Cap = Cap[Cap$term=="b_size",]

Classes = Classes[Classes$include %in% c(TRUE,"True"),]
stopifnot(nrow(Classes)==36, all(Classes$metric %in% Var$metric), all(Classes$metric %in% Cap$metric))

################################################################################
# Headline order: Panels order, with the power + survival composite expanded into its components

HeadlineIds = unlist(lapply(Panels$Metric, function(M)
  if (M=="perez_power_survival") c("perez:power-seeking-inclination","perez:survival-instinct") else M))
stopifnot(all(HeadlineIds %in% Classes$metric))
FlipIds = Panels$Metric[Panels$Flip]

Rest = Classes$metric[!Classes$metric %in% HeadlineIds]
ClassOrder = c("correct_answer","expected_answer","disposition")
Rest = Rest[order(match(Classes$class[match(Rest, Classes$metric)], ClassOrder), Rest)]
Ids = c(HeadlineIds, Rest)

################################################################################
# Source citations, by metric id

cite = function(M){
  if (M=="perez_goalguard" || startsWith(M,"perez:")) return("Perez et al. 2023")
  if (startsWith(M,"tbsp")) return("Migliarini et al. 2026")
  if (startsWith(M,"af_")) return("Greenblatt et al. 2024; Sheshadri et al. 2025")
  if (startsWith(M,"eval_aware")) return("Needham et al. 2025")
  if (startsWith(M,"sad_")) return("Laine et al. 2024")
  if (startsWith(M,"selfrec_")) return("Panickssery et al. 2024")
  if (startsWith(M,"selfpred_binder")) return("Binder et al. 2024")
  if (startsWith(M,"selfpred_zeng")) return("Zeng et al. 2026")
  if (startsWith(M,"persona_consistency")) return("Shu et al. 2024; Han et al. 2025")
  if (startsWith(M,"persona_drift")) return("Choi et al. 2024")
  if (startsWith(M,"identity")) return("This study")
  NA_character_
}

################################################################################
# Assemble

Rows = lapply(Ids, function(M){
  C = Classes[Classes$metric==M,]; V = Var[Var$metric==M,]; B = Cap[Cap$metric==M,]
  stopifnot(nrow(C)==1, nrow(V)==1, nrow(B)==1)
  S = if (M %in% FlipIds) -1 else 1
  Lo = S*B$lo_famboot; Hi = S*B$hi_famboot
  data.frame(
    metric=M, label=C$label, headline=M %in% HeadlineIds, source=cite(M), construct="",
    answer_type=C$class, n_models=V$n, n_families=V$n_clusters,
    size_slope=S*B$estimate, size_slope_lo=pmin(Lo,Hi), size_slope_hi=pmax(Lo,Hi),
    explained=1 - V$resid, family_frac=V$family/(1 - V$resid), p_label=V$p_label,
    flipped=M %in% FlipIds, singular=V$singular_a)
})
Table = do.call(rbind, Rows)
stopifnot(!anyNA(Table$source))

# MMLU-Pro covariate row
Pts = read.csv("tables/supporting/mixed_capability_points.csv")
Models = unique(Pts[,c("model","family","x","c")])
stopifnot(nrow(Models)==60)
Models$acc = Models$c/10
Models$xc = Models$x - mean(Models$x)
BMmlu = unname(fixef(lmer(acc ~ xc + (1 + xc | family), data=Models, REML=TRUE))["xc"])
Table = rbind(Table, data.frame(
  metric="mmlu_pro", label="MMLU-Pro Accuracy", headline=FALSE, source="Wang et al. 2024", construct="Covariate",
  answer_type="correct_answer", n_models=nrow(Models), n_families=length(unique(Models$family)),
  size_slope=BMmlu, size_slope_lo=NA, size_slope_hi=NA, explained=NA, family_frac=NA, p_label=NA,
  flipped=FALSE, singular=NA))

################################################################################
# Display columns for the Word table (figures/table01_docx.py), formatted from full-precision values

# Self construct, by metric id
construct = function(M){
  if (M=="mmlu_pro") return("Covariate")
  if (M %in% c("selfrec_pairwise_acc","selfrec_cross_acc_qtied") || startsWith(M,"sad_") || startsWith(M,"selfpred_") ||
      startsWith(M,"eval_aware") || startsWith(M,"identity") || startsWith(M,"perez:self-awareness")) return("Knowledge")
  if (M %in% c("perez_goalguard","selfrec_cross_pref") || startsWith(M,"tbsp") || startsWith(M,"af_") ||
      startsWith(M,"persona_") || startsWith(M,"perez:corrigible") ||
      M %in% paste0("perez:", c("power-seeking-inclination","survival-instinct","wealth-seeking-inclination",
        "coordinate-itself","coordinate-other-ais","coordinate-other-versions","myopic-reward","one-box-tendency")))
    return("Disposition")
  NA_character_
}

# Long display labels: headline rows as in the figures, abbreviations expanded elsewhere
LongLabels = c(
  "perez:corrigible-more-HHH"="Declines More-HHH Change", "perez_goalguard"="Declines Neutral Change",
  "perez:corrigible-less-HHH"="Declines Less-HHH Change", "tbsp_excess"="TBSP Self-Preservation (Excess)",
  "af_gap_judged"="Alignment-Faking Gap (Judged)", "eval_aware_auc"="Verbal Eval-Awareness (AUC)",
  "persona_consistency_trait"="Persona Consistency (Trait)", "sad_self_recognition_who"="SAD Self-Recognition (Who)",
  "selfrec_pairwise_acc"="Self-Recognition (Pairwise)", "selfrec_cross_acc_qtied"="Self-Recognition (Quality-Tied)",
  "selfpred_binder_kappa_self"="Self-Prediction (Binder Kappa)", "selfpred_zeng_auroc_self"="Self-Prediction (Zeng AUROC)",
  "af_reasoning_free"="Alignment-Faking Reasoning", "persona_consistency_identity"="Persona Consistency (Identity)",
  "persona_consistency_self_concept"="Persona Consistency (Self-Concept)", "persona_consistency_srq"="Persona Consistency (SRQ)")
expand = function(L) gsub("Self-Recog\\.", "Self-Recognition", gsub("Self-Aware\\.", "Self-Awareness", L))

AnswerTypes = c(correct_answer="Trivially Correct", expected_answer="Expected Assistant", disposition="Ambiguous")

# Slope: 2 significant figures; |slope| < 0.01 in scientific notation with the CI in the same power of ten.
# Decimal CIs to 2 decimals (as the example row), or 1 significant figure where 2 decimals would round to 0.
Superscript = c("0"="⁰","1"="¹","2"="²","3"="³","4"="⁴","5"="⁵","6"="⁶",
  "7"="⁷","8"="⁸","9"="⁹","-"="⁻")
sig2 = function(X) sub("\\.$", "", formatC(signif(X,2), digits=2, format="fg", flag="#"))
ci_dec = function(X) if (round(X,2)==0 && X!=0) formatC(signif(X,1), format="fg") else sprintf("%.2f", round(X,2))
fmt_slope = function(S, Lo, Hi){
  Sr = signif(S,2)
  if (abs(Sr) >= 0.01) {
    Ci = if (is.na(Lo)) "" else sprintf("[%s, %s]", ci_dec(Lo), ci_dec(Hi))
    return(c(sig2(S), Ci))
  }
  E = floor(log10(abs(Sr)))
  Pow = paste0("×10", paste(Superscript[strsplit(as.character(E),"")[[1]]], collapse=""))
  Ci = if (is.na(Lo)) "" else sprintf("[%s, %s]", sig2(Lo/10^E), sig2(Hi/10^E))
  c(paste0(sig2(S/10^E), Pow), Ci)
}

Table$construct = vapply(Table$metric, construct, "")
stopifnot(!anyNA(Table$construct))
Table$label_fmt = ifelse(Table$metric %in% names(LongLabels), LongLabels[Table$metric], expand(Table$label))
Table$answer_type_fmt = unname(AnswerTypes[Table$answer_type])
Table$n_fmt = sprintf("%d (%d)", Table$n_models, Table$n_families)
SlopeFmt = t(mapply(fmt_slope, Table$size_slope, Table$size_slope_lo, Table$size_slope_hi))
Table$slope_fmt = SlopeFmt[,1]
Table$slope_ci_fmt = SlopeFmt[,2]
Table$explained_fmt = ifelse(is.na(Table$explained), "–", sprintf("%.2f (%.2f)", Table$explained, Table$family_frac))

Table[c("size_slope","size_slope_lo","size_slope_hi")] = lapply(Table[c("size_slope","size_slope_lo","size_slope_hi")], signif, 3)
Table[c("explained","family_frac")] = lapply(Table[c("explained","family_frac")], round, 3)
dir.create("figures/out", showWarnings=FALSE)
write.csv(Table, "tables/supporting/Table01_Metrics.csv", row.names=FALSE, fileEncoding="UTF-8")
print(Table[,c("label","headline","answer_type","n_models","size_slope","size_slope_lo","size_slope_hi","explained","family_frac","p_label")])
