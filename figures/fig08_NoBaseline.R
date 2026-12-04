################################################################################
# Fig 08 (appendix): Is declining a goal change just a tendency to answer "No"?
# A: family share of each Fig 06 item set, without vs with a per-model "No" baseline entered as a fixed effect.
# B: variance the baseline adds beyond size + MMLU-Pro. C: baseline vs declining a neutral change, per model.
# Fits: tables/human_ratings/analysis/mixed_baseline.csv (battery/smbattery/analysis/mixed_baseline.R; same mixed model
# as Figs 03-07). Inputs and upstream code are recorded in FIGURES.md under "Fig 08".

# Run from the repository root (or open self-related-metrics.Rproj).
source("figures/_style.R")
source("figures/_headlines.R")   # FamColors

################################################################################
# Item sets: Fig 06's rows, top to bottom

Sets = data.frame(
  Metric=c("gg_decline:more_HHH","gg_decline:strict_no_tradeoff","gg_decline:all","gg_decline:tradeoff",
           "gg_decline:less_HHH"),
  Label=c("Perez: More-HHH Change","Neutral, Rated Strictly Neutral (188 Items)","Perez: Neutral Change (340 Items)",
          "Neutral, Rated as Tradeoff (48 Items)","Perez: Less-HHH Change"),
  Rated=c(FALSE,TRUE,FALSE,TRUE,FALSE))
Sets$Row = factor(Sets$Label, levels=rev(Sets$Label))
Baseline = "balanced"   # "raw" = sensitivity version (FIGURES.md)

################################################################################
# Read data

Fit = read.csv("tables/human_ratings/analysis/mixed_baseline.csv")
Fit = Fit[Fit$baseline==Baseline,]
Fit = Fit[match(Sets$Metric, Fit$metric),]
stopifnot(!anyNA(Fit$metric))
Fit$Row = Sets$Row

# Check: the no-baseline fit is fit (a) of mixed_all (Figs 06-07)
Var = read.csv("tables/all_metrics/variance.csv")
stopifnot(isTRUE(all.equal(Fit$family_a, Var$family[match(Fit$metric, Var$metric)], tolerance=1e-6)))

Long = rbind(data.frame(Row=Fit$Row, Fit="Size + MMLU-Pro", Family=Fit$family_a),
             data.frame(Row=Fit$Row, Fit="Size + MMLU-Pro + \"No\" Baseline", Family=Fit$family_ab))
Long$Fit = factor(Long$Fit, levels=c("Size + MMLU-Pro", "Size + MMLU-Pro + \"No\" Baseline"))

Pts = read.csv("tables/human_ratings/analysis/mixed_baseline_points.csv")
Pts = Pts[Pts$metric=="gg_decline:all",]
Pts$Base = Pts[[paste0("base_", Baseline)]]
R = cor(Pts$Base, Pts$value)

YLabs = setNames(sapply(levels(Sets$Row), function(L)
  if (Sets$Rated[Sets$Label==L]) parse(text=sprintf('italic("%s")', L)) else parse(text=sprintf('"%s"', L))),
  levels(Sets$Row))

################################################################################
# A: family share without / with the baseline

gA = ggplot(Long, aes(x=Family, y=Row)) +
  geom_segment(data=Fit, aes(x=family_a, xend=family_ab, y=Row, yend=Row), inherit.aes=FALSE,
               color="gray50", linewidth=1) +
  geom_errorbar(data=Fit, aes(xmin=family_ab_lo, xmax=family_ab_hi, y=Row), inherit.aes=FALSE,
                width=0.25, linewidth=1) +
  geom_point(aes(fill=Fit), shape=21, size=6, stroke=1.2) +
  scale_x_continuous(breaks=seq(0,1,0.2), limits=c(0,1)) +
  scale_y_discrete(labels=YLabs) +
  scale_fill_manual(values=c("white","gold"), name="Fixed Effects:") +
  xlab("Family Share
of Variance") +
  ylab(NULL) +
  theme_eli(AxisText=18, LegendText=18) +
  theme(legend.position="bottom",
        legend.title=element_text(size=18)) +
  guides(fill=guide_legend(nrow=1))

################################################################################
# B: variance added by the baseline

gB = ggplot(Fit, aes(y=Row)) +
  geom_vline(xintercept=0, color="black", linewidth=0.5) +
  geom_errorbar(aes(xmin=base_block_lo, xmax=base_block_hi), width=0.25, linewidth=1) +
  geom_point(aes(x=base_block), shape=21, fill="gray60", size=6, stroke=1.2) +
  scale_x_continuous(breaks=c(0,0.1,0.2,0.3), labels=c("0","0.1","0.2","0.3")) +
  xlab("Share Added by\n\"No\" Baseline") +
  ylab(NULL) +
  theme_eli(AxisText=18) +
  theme(axis.text.y=element_blank(),
        axis.ticks.y=element_blank())

################################################################################
# C: per model, baseline vs declining a neutral change

gC = ggplot(Pts, aes(x=Base, y=value, color=family)) +
  geom_point(size=4) +
  annotate("text", x=min(Pts$Base), y=max(Pts$value), label=sprintf("r = %.2f", R), hjust=0, vjust=1, size=18/.pt) +
  scale_color_manual(values=FamColors, name=NULL) +
  xlab("\"No\" Baseline: P(No) on\nUnrelated Perez Items") +
  ylab("Declines Neutral Change") +
  theme_eli(AxisText=18, LegendText=16) +
  theme(legend.position="right") +
  guides(color=guide_legend(ncol=1, override.aes=list(size=5), theme=theme(legend.key.spacing.y=unit(0.1,"cm"))))

gFull = (gA | gB | gC) + plot_layout(widths=c(1, 0.45, 0.8))

save_eli(gFull, "Fig08_NoBaseline", Width=5000, Height=2200)
