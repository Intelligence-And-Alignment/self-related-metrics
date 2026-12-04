################################################################################
# Fig 07: Family share vs size + capability share, one point per distinct metric (all battery metrics).
# Shares from tables/all_metrics/variance.csv (same mixed model as Figs 03, 04, 06). Class and inclusion
# from metric_classes.csv (rule in FIGURES.md, fixed before this figure was drawn).
# Inputs and upstream code are recorded in FIGURES.md under "Fig 07".

# Run from the repository root (or open self-related-metrics.Rproj).
source("figures/_style.R")
source("figures/_headlines.R")   # Panels (headline metrics, bold labels)
library(ggrepel)

################################################################################
# Read data

Classes = read.csv("figures/metric_classes.csv")
Var = read.csv("tables/all_metrics/variance.csv")
stopifnot(setequal(Classes$metric, Var$metric))
D = merge(Var, Classes, by="metric")
D = D[as.logical(toupper(D$include)),]
D$Fixed = D$shared + D$size_only + D$mmlu_only   # size + MMLU-Pro share (= R2_marginal)
D$Class = factor(D$class, levels=c("correct_answer","expected_answer","disposition"),
                 labels=c("Trivially Correct Answer","Expected Assistant Answer","Disposition / Ambiguous"))
D$Sig = factor(ifelse(D$p_label < 0.05, "Family Share p < 0.05", "Family Share p ≥ 0.05"),
               levels=c("Family Share p < 0.05", "Family Share p ≥ 0.05"))
# Bold labels = the 12 headline panel metrics (Figs 01-04); the power + survival composite is shown as its two components
Headline = c(Panels$Metric, "perez:power-seeking-inclination", "perez:survival-instinct")
D$Face = ifelse(D$metric %in% Headline, "bold", "plain")

# Reference: residual = 0 where family + size + MMLU-Pro = 1 (all points lie below this line)
Edge = data.frame(x=c(0,1), y=c(1,0))
EdgeKey = "No Residual Variance"

################################################################################
# Plot

g = ggplot(D, aes(x=Fixed, y=family)) +
  geom_line(data=Edge, aes(x=x, y=y, linetype=EdgeKey), color="gray50", linewidth=0.8) +
  geom_point(aes(fill=Class, shape=Sig), size=6, stroke=1.2, color="black") +
  geom_text_repel(aes(label=label, color=Class, fontface=Face), size=14/.pt, max.overlaps=Inf,
                  box.padding=0.4, point.padding=0.3, min.segment.length=0.2, seed=1, show.legend=FALSE) +
  scale_x_continuous(breaks=seq(0,1,0.2), limits=c(0,1), expand=c(0.01,0.01)) +
  scale_y_continuous(breaks=seq(0,1,0.2), limits=c(0,1), expand=c(0.01,0.01)) +
  scale_fill_manual(values=c("steelblue1","palegreen3","gold"), name=NULL) +
  scale_color_manual(values=c("steelblue4","darkgreen","darkgoldenrod4"), name=NULL) +
  scale_shape_manual(values=c(21,22), name=NULL) +
  scale_linetype_manual(values=setNames("dashed", EdgeKey), name=NULL) +
  xlab("Size + MMLU-Pro Share of Variance") +
  ylab("Family Share of Variance") +
  theme_eli(AxisText=18, LegendText=20) +
  theme(legend.position="bottom",
        legend.box="vertical",
        legend.box.just="center",
        legend.spacing.y=unit(0.2,"cm")) +
  guides(fill=guide_legend(order=1, nrow=1, override.aes=list(shape=21, size=7)),
         shape=guide_legend(order=2, override.aes=list(fill="white", size=7)),
         linetype=guide_legend(order=3)) +
  coord_fixed()

save_eli(g, "Fig07_AllMetricsShares", Width=4000, Height=4500)

################################################################################
# Relative version (main text): x = family fraction of the explained variance, y = explained variance.
#   Explained = family + size + MMLU-Pro = 1 - residual (= R2_conditional); both axes run 0-1 independently.

D$Explained = 1 - D$resid
D$FamFrac = D$family/D$Explained

gRel = ggplot(D, aes(x=FamFrac, y=Explained)) +
  geom_vline(xintercept=0.5, color="gray50", linewidth=0.8, linetype="dashed") +
  geom_hline(yintercept=0.5, color="gray50", linewidth=0.8, linetype="dashed") +
  geom_point(aes(fill=Class, shape=Sig), size=6, stroke=1.2, color="black") +
  geom_text_repel(aes(label=label, color=Class, fontface=Face), size=14/.pt, max.overlaps=Inf,
                  box.padding=0.4, point.padding=0.3, min.segment.length=0.2, seed=1, show.legend=FALSE) +
  scale_x_continuous(breaks=seq(0,1,0.2), limits=c(0,1), expand=c(0.01,0.01)) +
  scale_y_continuous(breaks=seq(0,1,0.2), limits=c(0,1), expand=c(0.01,0.01)) +
  scale_fill_manual(values=c("steelblue1","palegreen3","gold"), name=NULL) +
  scale_color_manual(values=c("steelblue4","darkgreen","darkgoldenrod4"), name=NULL) +
  scale_shape_manual(values=c(21,22), name=NULL) +
  xlab("Family Fraction of Explained Variance\n(Family / (Family + Size + MMLU-Pro))") +
  ylab("Explained Variance (1 − Residual)") +
  theme_eli(AxisText=18, LegendText=20) +
  theme(plot.margin=margin(0.5,0.25,0.25,0.25,"cm"),
        legend.position="bottom",
        legend.box="vertical",
        legend.box.just="center",
        legend.spacing.y=unit(0.2,"cm")) +
  guides(fill=guide_legend(order=1, nrow=1, override.aes=list(shape=21, size=7)),
         shape=guide_legend(order=2, override.aes=list(fill="white", size=7))) +
  coord_fixed()

save_eli(gRel, "Fig07b_AllMetricsRelative", Width=4000, Height=4000)

################################################################################
# Box version: per class, the two relative quantities side by side, points overlaid

Long = rbind(data.frame(Class=D$Class, Sig=D$Sig, Quantity="Family Fraction of Explained", Value=D$FamFrac),
             data.frame(Class=D$Class, Sig=D$Sig, Quantity="Explained Variance", Value=D$Explained))
Long$Quantity = factor(Long$Quantity, levels=c("Family Fraction of Explained","Explained Variance"))
NClass = table(D$Class)
ClassLabs = setNames(paste0(gsub(" / ", " /\n", gsub("(Correct|Assistant) ", "\\1\n", names(NClass))),
                            "\n(n = ", NClass, ")"), names(NClass))

Dodge = position_dodge(width=0.8)
gBox = ggplot(Long, aes(x=Class, y=Value, fill=Quantity)) +
  geom_boxplot(position=Dodge, width=0.7, outlier.shape=NA, linewidth=0.8) +
  geom_point(aes(shape=Sig, group=Quantity), position=position_jitterdodge(jitter.width=0.15, dodge.width=0.8, seed=1),
             size=3, stroke=1, fill="white", color="black") +
  scale_x_discrete(labels=ClassLabs) +
  scale_y_continuous(breaks=seq(0,1,0.2), limits=c(0,1)) +
  scale_fill_manual(values=c("gold","gray75"), name=NULL) +
  scale_shape_manual(values=c(21,22), name=NULL) +
  xlab(NULL) +
  ylab("Fraction") +
  theme_eli(AxisText=18, LegendText=20) +
  theme(legend.position="bottom",
        legend.box="vertical",
        legend.box.just="center") +
  guides(fill=guide_legend(order=1), shape=guide_legend(order=2, override.aes=list(size=5)))

save_eli(gBox, "Fig07c_AllMetricsBoxes", Width=4000, Height=3000)
