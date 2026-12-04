################################################################################
# Fig 01: Headline metric per behaviour vs. non-embedding parameters
# Facet per headline metric; points = fit-set models; line + band = the pipeline's pooled linear fit
# (fits.csv scope "pooled", kind "linear") with its 95% CI.
# Inputs and upstream code are recorded in FIGURES.md under "Fig 01".

# Run from the repository root (or open self-related-metrics.Rproj).
source("figures/_style.R")
source("figures/_headlines.R")

Level = 0.95   # matches fits.py::slope_ci (the slope CIs quoted in the text)

################################################################################
# Pooled fits: line + pointwise CI band of the fitted mean, slope labels

FitLine = NULL
SlopeText = NULL
for (M in Panels$Metric){
  F = fit_pooled(M, Level=Level)
  Grid = data.frame(LogX=seq(min(F$Data$LogX), max(F$Data$LogX), length.out=100))
  Pred = predict(F$Mod, newdata=Grid, interval="confidence", level=Level)
  FitLine = rbind(FitLine, data.frame(metric=M, non_embedding_params_b=10^Grid$LogX,
                                      Fit=Pred[,"fit"], Lo=Pred[,"lwr"], Hi=Pred[,"upr"]))
  SlopeText = rbind(SlopeText, data.frame(metric=M, Label=slope_label(F$B, F$Lo, F$Hi)))
}
FitLine$Metric = factor(FitLine$metric, levels=Panels$Metric, labels=Panels$Label)
SlopeText$Metric = factor(SlopeText$metric, levels=Panels$Metric, labels=Panels$Label)

ChanceData = unique(PlotData[!is.na(PlotData$chance), c("Metric","chance")])

FitKey = "Pooled Fit (95% C.I.)"

################################################################################
# Plot

g = ggplot(PlotData, aes(x=non_embedding_params_b, y=value)) +
  geom_hline(data=ChanceData, aes(yintercept=chance, linetype="Chance Level"), color="black", linewidth=1) +
  geom_ribbon(data=FitLine, aes(y=Fit, ymin=Lo, ymax=Hi, linetype=FitKey), fill="gray60", alpha=0.4, color=NA) +
  geom_line(data=FitLine, aes(y=Fit, linetype=FitKey), color="black", linewidth=1) +
  geom_point(aes(color=family, shape=Arch), size=3, stroke=1.5) +
  scale_x_continuous(transform="log10", guide=guide_axis_logticks(),
                     breaks=c(0.1,0.3,1,3,10,30,100,300,1000),
                     labels=c("0.1","0.3","1","3","10","30","100","300","1000")) +
  scale_color_manual(values=FamColors, name="Family") +
  scale_linetype_manual(values=setNames(c("dashed","solid"), c("Chance Level", FitKey)),
                        breaks=c("Chance Level", FitKey), name=NULL) +
  scale_shape_manual(values=c("Dense"=19,"MoE"=8), name="Architecture") +
  xlab("Non-Embedding Parameters (Billions, MoE at Total)") +
  ylab("Headline Metric Value") +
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
  # Per-facet slope labels (per decade of params, 95% CI); top-left corner, may need moving per panel
  geom_text(data=SlopeText, aes(label=Label), inherit.aes=FALSE,
            x=-Inf, y=Inf, hjust=-0.05, vjust=1.15, size=14/.pt, lineheight=0.9)

save_eli(assemble_legends(g), "Fig01_HeadlineScaling", Width=5000, Height=5000)
