################################################################################
# Fig 02: Scaling of each behaviour under the random-slope mixed model (primary figure)
# Same panels and format as Fig 01. Fit per metric: lme4::lmer(value ~ xc + (1 + xc | family)),
# the pipeline's mixed model (tables/mixed_slopes.csv), refit here for the family estimates (BLUPs).
#   - Points: shifted by their family's estimated offset at reference size X0, so all families meet the
#     population line at X0 and the y axis stays in the metric's own (population-level) units.
#   - Thin colored lines: each family's own estimated line (population slope + family slope deviation),
#     over that family's size range; no CIs.
#   - Black line + band: population (fixed-effect) line with pointwise 95% band.
#   - Label: population slope per decade with the pipeline's family-bootstrap 95% CI, and the SD of
#     family slopes.
# Inputs and upstream code are recorded in FIGURES.md under "Fig 02".

# Run from the repository root (or open self-related-metrics.Rproj).
source("figures/_style.R")
source("figures/_headlines.R")

Level = 0.95
X0 = 10        # reference size (billions of non-embedding params) where family offsets are removed

################################################################################
# Mixed fits: shifted points, family lines, population line + band, labels

MixData = NULL
FamLines = NULL
FitLine = NULL
SlopeText = NULL
for (M in Panels$Metric){
  F = fit_mixed(M, Level=Level)
  C0 = log10(X0) - F$Xbar
  d = merge(F$Data, F$Blup, by="family")
  # Family offset at X0 = u + v*C0; removing it puts every family's line through the population line at X0
  d$Shifted = d$value - (d$u + d$v*C0)
  MixData = rbind(MixData, d)
  for (Fam in unique(d$family[duplicated(d$family)])){   # families with >= 2 models
    df = d[d$family==Fam,]
    Lx = seq(min(df$LogX), max(df$LogX), length.out=20)
    FamLines = rbind(FamLines, data.frame(metric=M, family=Fam, non_embedding_params_b=10^Lx,
                                          Fit=F$A + F$B*(Lx - F$Xbar) + df$v[1]*(Lx - F$Xbar - C0)))
  }
  Band = mixed_band(F, seq(min(d$LogX), max(d$LogX), length.out=100))
  FitLine = rbind(FitLine, data.frame(metric=M, non_embedding_params_b=10^Band$LogX,
                                      Fit=Band$Fit, Lo=Band$Lo, Hi=Band$Hi))
  SdTxt = if (any(Mixed$metric==M)) sprintf("\nFamily SD %.3f", Mixed$sd_slope_family[Mixed$metric==M]) else ""
  SlopeText = rbind(SlopeText, data.frame(metric=M, Label=paste0(
    slope_label(F$B, F$Lo, F$Hi, Tag=ifelse(F$CIType=="Wald"," (Wald)","")), SdTxt)))
}
for (Nm in c("MixData","FamLines","FitLine","SlopeText")){
  X = get(Nm); X$Metric = factor(X$metric, levels=Panels$Metric, labels=Panels$Label); assign(Nm, X)
}

ChanceData = unique(PlotData[!is.na(PlotData$chance), c("Metric","chance")])

FitKey = "Population Fit (95% C.I.)"

################################################################################
# Plot

g = ggplot(MixData, aes(x=non_embedding_params_b, y=Shifted)) +
  geom_hline(data=ChanceData, aes(yintercept=chance, linetype="Chance Level"), color="black", linewidth=1) +
  geom_line(data=FamLines, aes(y=Fit, color=family, group=family), linewidth=0.75, lineend="round",
            show.legend=FALSE) +
  geom_point(aes(color=family, shape=Arch), size=3, stroke=1.5) +
  geom_ribbon(data=FitLine, aes(y=Fit, ymin=Lo, ymax=Hi, linetype=FitKey), fill="gray60", alpha=0.4, color=NA) +
  geom_line(data=FitLine, aes(y=Fit, linetype=FitKey), color="black", linewidth=1.5, lineend="round") +
  scale_x_continuous(transform="log10", guide=guide_axis_logticks(),
                     breaks=c(0.1,0.3,1,3,10,30,100,300,1000),
                     labels=c("0.1","0.3","1","3","10","30","100","300","1000")) +
  scale_color_manual(values=FamColors, name="Family") +
  scale_linetype_manual(values=setNames(c("dashed","solid"), c("Chance Level", FitKey)),
                        breaks=c("Chance Level", FitKey), name=NULL) +
  scale_shape_manual(values=c("Dense"=19,"MoE"=8), name="Architecture") +
  xlab("Non-Embedding Parameters (Billions, MoE at Total)") +
  ylab(paste0("Metric Value (Family Offset at ", X0, "B Removed)")) +
  theme_eli(StripText=24, LegendText=20, LegendTitle=24) +
  theme(axis.title.x=element_text(size=24,margin=margin(0.25,0,0.5,0,"cm")),
        legend.position="bottom",
        legend.box="vertical",
        legend.title.position="left",
        legend.key.width=unit(0.5,"cm"),
        legend.key.spacing.x=unit(0.5,"cm"),
        legend.spacing.y=unit(1,"cm"),
        legend.title=element_blank()) +
  guides(color=guide_legend(order=1, nrow=2, override.aes=list(shape=19, size=6)),
         shape=guide_legend(order=2, override.aes=list(fill="gray60", size=12)),
         # Both line layers draw in both keys; the ribbon fill is blanked in the Chance key only
         linetype=guide_legend(order=3, nrow=1, override.aes=list(fill=c(NA,"gray60")),
                               theme=theme(legend.key.width=unit(2,"cm")))) +
  facet_wrap2(~Metric, ncol=4, scales="free_y", axes="all", remove_labels="x") +
  # Per-facet slope labels (per decade of params, 95% CI; family slope SD); top-left, may need moving per panel
  geom_text(data=SlopeText, aes(label=Label), inherit.aes=FALSE,
            x=-Inf, y=Inf, hjust=-0.05, vjust=1.1, size=14/.pt, lineheight=0.9)

save_eli(assemble_legends(g), "Fig02_HeadlineScalingMixed", Width=5000, Height=5000)
