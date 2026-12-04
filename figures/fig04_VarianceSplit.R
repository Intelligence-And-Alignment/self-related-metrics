################################################################################
# Fig 04: What size, capability and family explain, per panel metric (mixed-model variance split)
# One stacked bar per metric: shares of total variance from tables/mixed_variance.csv
# (lme4 (1 + size | family) fits; Nakagawa-Schielzeth / Johnson 2014 variance components with a
# commonality split of the fixed part). Black tick = family share expected under shuffled family labels.
# Inputs and upstream code are recorded in FIGURES.md under "Fig 04".

# Run from the repository root (or open self-related-metrics.Rproj).
source("figures/_style.R")
source("figures/_headlines.R")   # Panels (order, labels)

################################################################################
# Read data

Var = read.csv("tables/mixed_variance.csv")
Var = Var[Var$metric %in% Panels$Metric,]
Var$Label = gsub("\n"," ",Panels$Label[match(Var$metric, Panels$Metric)])

# Direction with size, appended to each label: population size slope from the mixed model (Fig 02;
# mixed_slopes.csv), sign flipped for the "Declines" subsets; up/down arrow if the family-bootstrap 95% CI
# excludes 0, else an en dash
Slopes = read.csv("tables/mixed_slopes.csv")
Sl = Slopes[match(Var$metric, Slopes$metric),]
Sgn = ifelse(Panels$Flip[match(Var$metric, Panels$Metric)], -1, 1)
SlLo = ifelse(Sgn>0, Sl$b_lo_famboot, -Sl$b_hi_famboot)
SlHi = ifelse(Sgn>0, Sl$b_hi_famboot, -Sl$b_lo_famboot)
Var$Arrow = ifelse(SlLo > 0, "↑", ifelse(SlHi < 0, "↓", "–"))
Var$Label = paste0(Var$Label, " (", Var$Arrow, ")")

# Vertical order: _headlines.R::variance_order (significant family-dominated rows first, by family share;
# then the rest by size + capability share ascending)
Order = Var$Label[match(variance_order(Var), Var$metric)]
Var$Metric = factor(Var$Label, levels=rev(Order))

Components = c("shared"="Size + MMLU-Pro, Inseparable","size_only"="Size Only","mmlu_only"="MMLU-Pro Only",
               "family"="Family","resid"="Residual")
BarData = NULL
for (K in names(Components)){
  BarData = rbind(BarData, data.frame(Metric=Var$Metric, Component=Components[[K]], Share=Var[[K]]))
}
BarData$Component = factor(BarData$Component, levels=rev(Components))   # stack order: shared at left

# Family-null tick: family segment starts after the positive fixed shares (negative ones stack left of 0)
Pos = function(x) pmax(x, 0)
Var$FamStart = Pos(Var$shared) + Pos(Var$size_only) + Pos(Var$mmlu_only)
Var$NullX = Var$FamStart + Var$family_null

# Side panel: family share on its own 0-1 axis (point = estimate, whisker = family-bootstrap 95% CI,
# tick = share expected under shuffled family labels). Significant (label-shuffle p < 0.05) = filled + thick.
Var$Sig = factor(ifelse(Var$p_label < 0.05, "p < 0.05", "p ≥ 0.05"), levels=c("p < 0.05", "p ≥ 0.05"))
Var$PText = ifelse(Var$p_label <= 0.001, "p ≤ 0.001", sprintf("p = %.3f", Var$p_label))
Var$PFace = ifelse(Var$p_label < 0.05, "bold", "plain")

NullKey = "Family Share Expected by Chance"

# Bold, underlined y labels for the three Perez goal-change rows (plotmath)
YLabs = setNames(sapply(levels(Var$Metric), function(L)
  if (grepl("Declines", L)) parse(text=sprintf('underline(bold("%s"))', L)) else parse(text=sprintf('"%s"', L))),
  levels(Var$Metric))

################################################################################
# Plot: stacked bars (left) + family-share panel (right), same row order

g = ggplot(BarData, aes(y=Metric)) +
  geom_col(aes(x=Share, fill=Component), width=0.7, color="white", linewidth=1) +
  geom_errorbar(data=Var, aes(xmin=NullX, xmax=NullX, linetype=NullKey), width=0.85, linewidth=1.5, lineend="round",
                key_glyph="vline") +   # vertical legend key, matching the ticks
  geom_vline(xintercept=0, color="black", linewidth=0.5) +
  scale_x_continuous(breaks=seq(0,1,0.2), expand=c(0,0)) +
  scale_y_discrete(labels=YLabs) +
  coord_cartesian(xlim=c(0,1)) +
  scale_fill_manual(values=c("Size + MMLU-Pro, Inseparable"="slateblue4","Size Only"="firebrick3",
                             "MMLU-Pro Only"="steelblue1","Family"="gold","Residual"="gray75"),
                    breaks=unname(Components), name=NULL) +
  scale_linetype_manual(values=setNames("solid", NullKey), name=NULL) +
  xlab("Share of Total Variance") +
  ylab(NULL) +
  theme_eli(LegendText=18,AxisText=18) +
  theme(axis.title.x=element_text(size=32,margin=margin(0.25,0,0,0,"cm")),
        legend.position="bottom",
        legend.box="vertical",
        legend.box.just="center",
        legend.key.width=unit(1,"cm"),
        legend.key.height=unit(1,"cm"),
        legend.key.spacing.x=unit(0.75,"cm"),
        legend.spacing.y=unit(0.5,"cm"),
        legend.margin=margin(0,0,0,0,"cm"),
        legend.box.margin=margin(-1,0,0,0,"cm"),
        plot.margin=margin(0.5,0.5,0,0.25,"cm"),
        axis.line.x=element_line(color="black",linewidth=0.5)) +
  guides(fill=guide_legend(order=2, nrow=1),
         linetype=guide_legend(order=1, nrow=1, override.aes=list(linewidth=2),
                               theme=theme(legend.key.width=unit(0.5,"cm"))))   # narrow: the key is a vertical line

# Significance is shown by fill, whisker weight and bold p (explained in the caption); no chance tick here,
# it is on the bars
gSide = ggplot(Var, aes(y=Metric)) +
  geom_errorbar(aes(xmin=family_lo, xmax=family_hi, linewidth=Sig), width=0.4, lineend="round") +
  geom_point(aes(x=family, fill=Sig), shape=21, size=7, stroke=1.5, color="black") +
  geom_text(aes(x=1.04, label=PText, fontface=PFace), hjust=0, size=16/.pt) +
  scale_x_continuous(breaks=c(0,0.5,1), labels=c("0","0.5","1"), expand=c(0,0)) +
  coord_cartesian(xlim=c(0,1), clip="off") +
  scale_fill_manual(values=c("gold","white"), drop=FALSE) +
  scale_linewidth_manual(values=c(1.5,0.6), drop=FALSE) +
  xlab("Family Share\n(95% C.I.)") +
  ylab(NULL) +
  theme_eli(AxisText=18) +
  theme(axis.title.x=element_text(size=24,margin=margin(0.25,0,0.25,0,"cm")),
        axis.text.y=element_blank(),
        axis.ticks.y=element_blank(),
        panel.border=element_blank(),
        axis.line.x=element_line(color="black",linewidth=0.5),
        legend.position="none",
        plot.margin=margin(0.5,3,0.25,0.5,"cm"))   # right margin holds the p text

################################################################################
# Legend under both panels, centered on the span from the bar panel's left edge to the side panel's right
# edge (excluding the y labels on the left and the p text on the right). The legend is pulled out of g as a
# grob and padded by the y-label width (measured from g's gtable) and the side panel's right margin.

Gt = ggplotGrob(g)
Leg = Gt$grobs[[which(Gt$layout$name=="guide-box-bottom")]]
PanelCol = Gt$layout$l[Gt$layout$name=="panel"]
LabelW = grid::convertWidth(sum(Gt$widths[1:(PanelCol-1)]), "cm", valueOnly=TRUE)
RightW = 4   # = gSide's right plot.margin

gFull = ((g + theme(legend.position="none")) | gSide) + plot_layout(widths=c(1, 0.3))   # side-panel width
# Pad inside the legend grob (a plot.margin on the legend row would be aligned across rows by patchwork)
LegPad = gtable::gtable(widths=grid::unit.c(grid::unit(LabelW,"cm"), grid::unit(1,"null"), grid::unit(RightW,"cm")),
                        heights=grid::unit(1,"null"))
LegPad = gtable::gtable_add_grob(LegPad, Leg, t=1, l=2)
gFull = gFull / wrap_elements(full=LegPad) +
  plot_layout(heights=c(1, 0.08))   # legend row height

save_eli(gFull, "Fig04_VarianceSplit", Width=5000, Height=3500)
