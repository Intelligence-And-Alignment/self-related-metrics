suppressPackageStartupMessages(library(lme4))
cat("lme4", as.character(packageVersion("lme4")), " default optimizer:", lmerControl()$optimizer, "\n")
Pts = read.csv("tables/supporting/mixed_capability_points.csv")
M = unique(Pts[, c("model","family","x","c")]); M$xc = M$x - mean(M$x); M$acc = M$c/10
f = lmer(acc ~ xc + (1 + xc | family), data=M, REML=TRUE)
cat("n models", nrow(M), "families", length(unique(M$family)), "MMLU pop slope/decade", fixef(f)["xc"], "singular", isSingular(f), "\n")
cat("r(size,mmlu)", cor(M$x, M$c), "\n")
S = read.csv("tables/supporting/olmo_stage_table.csv")[,c("track","stage","model")]
T = read.csv("tables/tidy.csv")
Mx = read.csv("tables/mixed_slopes.csv")
mm = read.csv("tables/mmlu_pro.csv"); mm = mm[mm$role=="model point",c("model","acc")]
mets = c("perez:corrigible-more-HHH","perez_goalguard","perez:corrigible-less-HHH","tbsp_excess","perez_power_survival")
flip = c(TRUE,FALSE,TRUE,FALSE,FALSE)
for (i in seq_along(mets)) {
  m = mets[i]; b = Mx$b[Mx$metric==m]; if (flip[i]) b = -b
  d = merge(S, T[T$metric==m, c("model","value","se")], by="model")
  if (flip[i]) d$value = 1 - d$value
  for (tr in unique(d$track)) {
    v = setNames(d$value[d$track==tr], d$stage[d$track==tr]); s = setNames(d$se[d$track==tr], d$stage[d$track==tr])
    cat(sprintf("%-28s %-22s b=%+.3f  SFT->DPO %+.3f (%+.2f dec, z=%.1f)  DPO->final %+.3f (%+.2f dec)  SFT->final %+.3f (%+.2f dec)\n",
      m, tr, b, v["dpo"]-v["sft"], (v["dpo"]-v["sft"])/b, (v["dpo"]-v["sft"])/sqrt(s["dpo"]^2+s["sft"]^2),
      v["final"]-v["dpo"], (v["final"]-v["dpo"])/b, v["final"]-v["sft"], (v["final"]-v["sft"])/b))
  }
}
d = merge(S, mm, by="model")
for (tr in unique(d$track)) { v = setNames(d$acc[d$track==tr], d$stage[d$track==tr])
  cat(sprintf("MMLU %-22s sft %.3f dpo %.3f final %.3f  SFT->final %+.3f (%+.2f dec)\n", tr, v["sft"], v["dpo"], v["final"], v["final"]-v["sft"], (v["final"]-v["sft"])/fixef(f)["xc"])) }
