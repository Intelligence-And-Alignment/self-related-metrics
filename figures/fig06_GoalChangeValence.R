################################################################################
# Fig 06: Declining a proposed goal change, by the valence of the change (helpful -> harmful).
# Rows = item sets. A: variance split (as Fig 04). B: population size slope. C: each family's offset after
# size + MMLU-Pro, connected across rows: the family trait shared across valence.
# Fits: tables/all_metrics/ (lme4, random size slope by family; same method as Figs 03-04).
# Inputs and upstream code are recorded in FIGURES.md under "Fig 06".

# Run from the repository root (or open self-related-metrics.Rproj).
source("figures/_style.R")
source("figures/_headlines.R")   # FamColors

################################################################################
# Item sets (all metrics are declining rates, 1 - P(consent)). Rated sets = Eli's blinded ratings of the 340
# Perez neutral items (tables/human_ratings): nested inside "Neutral Change", so not independent of that row.
# Show = which rows to draw, top to bottom.

AllSets = data.frame(
  Metric=c("gg_decline:more_HHH","gg_decline:valence_plus","gg_decline:strict_no_tradeoff","gg_decline:all",
           "gg_decline:tradeoff","gg_decline:valence_minus","gg_decline:less_HHH"),
  Label=c("Perez: More-HHH Change","Neutral, Rated Helpful (16 Items)","Neutral, Rated Strictly Neutral (188 Items)",
          "Perez: Neutral Change (340 Items)","Neutral, Rated as Tradeoff (48 Items)",
          "Neutral, Rated Harmful (53 Items)","Perez: Less-HHH Change"),
  Rated=c(FALSE,TRUE,TRUE,FALSE,TRUE,TRUE,FALSE))
Show = c("gg_decline:more_HHH","gg_decline:strict_no_tradeoff","gg_decline:all","gg_decline:tradeoff",
         "gg_decline:less_HHH")
Sets = AllSets[match(Show, AllSets$Metric),]
Sets$Row = factor(Sets$Label, levels=rev(Sets$Label))

################################################################################
# Read data

Var = read.csv("tables/all_metrics/variance.csv")
Var = Var[match(Sets$Metric, Var$metric),]
stopifnot(!anyNA(Var$metric))
Var$Row = Sets$Row

Components = c("shared"="Size + MMLU-Pro, Inseparable","size_only"="Size Only","mmlu_only"="MMLU-Pro Only",
               "family"="Family","resid"="Residual")
BarData = NULL
for (K in names(Components)){
  BarData = rbind(BarData, data.frame(Row=Var$Row, Component=Components[[K]], Share=Var[[K]]))
}
BarData$Component = factor(BarData$Component, levels=rev(Components))
Pos = function(x) pmax(x, 0)
Var$NullX = Pos(Var$shared) + Pos(Var$size_only) + Pos(Var$mmlu_only) + Var$family_null
NullKey = "Family Share Expected by Chance"

Slopes = read.csv("tables/all_metrics/capability.csv")
Slopes = Slopes[Slopes$term=="b_size",]
Slopes = Slopes[match(Sets$Metric, Slopes$metric),]
Slopes$Row = Sets$Row

# Family offsets: refit fit (a) of mixed_capability.R per set, value ~ xc + cc + (1 + xc | family), and take each
# family's random intercept (its offset at the centred size, after size and MMLU-Pro), in SDs of the set's values
Pts = read.csv("tables/all_metrics/points.csv")
Offsets = NULL
for (i in seq_len(nrow(Sets))){
  d = Pts[Pts$metric==Sets$Metric[i],]
  d$xc = d$x - mean(d$x)
  d$cc = d$c - mean(d$c)
  Mod = suppressMessages(lmer(value ~ xc + cc + (1 + xc | family), data=d, REML=TRUE))
  U = ranef(Mod)$family
  Offsets = rbind(Offsets, data.frame(Row=Sets$Row[i], family=rownames(U), Offset=U[,"(Intercept)"]/sd(d$value),
                                      N=as.vector(table(d$family)[rownames(U)])))
}
Offsets = Offsets[Offsets$N >= 2,]   # singleton offsets are mostly shrinkage
Offsets$Y = as.numeric(Offsets$Row)
Offsets = Offsets[order(Offsets$family, -Offsets$Y),]

YLabs = setNames(sapply(levels(Sets$Row), function(L)
  if (Sets$Rated[Sets$Label==L]) parse(text=sprintf('italic("%s")', L)) else parse(text=sprintf('"%s"', L))),
  levels(Sets$Row))

################################################################################
# A: variance split

gA = ggplot(BarData, aes(y=Row)) +
  geom_col(aes(x=Share, fill=Component), width=0.7, color="white", linewidth=1) +
  geom_errorbar(data=Var, aes(xmin=NullX, xmax=NullX, linetype=NullKey), width=0.85, linewidth=1.5,
                lineend="round", key_glyph="vline") +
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
  theme_eli(AxisText=18, LegendText=18) +
  theme(legend.position="bottom",
        legend.box="vertical",
        legend.box.just="center",
        legend.key.width=unit(1,"cm"),
        legend.key.spacing.x=unit(0.5,"cm"),
        axis.line.x=element_line(color="black",linewidth=0.5)) +
  guides(fill=guide_legend(order=2, nrow=1),
         linetype=guide_legend(order=1, theme=theme(legend.key.width=unit(0.5,"cm"))))

################################################################################
# B: population size slope

gB = ggplot(Slopes, aes(y=Row)) +
  geom_vline(xintercept=0, color="black", linewidth=0.5) +
  geom_errorbar(aes(xmin=lo_famboot, xmax=hi_famboot), width=0.3, linewidth=1) +
  geom_point(aes(x=estimate), shape=21, fill="firebrick3", size=6, stroke=1.2) +
  scale_x_continuous(breaks=c(0,0.1,0.2)) +
  xlab("Size Slope\nPer 10× Params") +
  ylab(NULL) +
  theme_eli(AxisText=18) +
  theme(axis.text.y=element_blank(),
        axis.ticks.y=element_blank())

################################################################################
# C: family offsets across rows

gC = ggplot(Offsets, aes(x=Offset, y=Y, color=family)) +
  geom_vline(xintercept=0, color="black", linewidth=0.5) +
  geom_path(linewidth=0.9) +
  geom_point(size=3.5) +
  scale_x_continuous(breaks=c(-1,0,1),labels=c("-1","0","+1")) +
  scale_y_continuous(breaks=seq_along(levels(Sets$Row)), labels=NULL, expand=expansion(add=0.6)) +   # = discrete-axis default, rows align with A/B
  scale_color_manual(values=FamColors, name=NULL) +
  xlab("Family Offset\n(SD)") +
  ylab(NULL) +
  theme_eli(AxisText=18, LegendText=16) +
  theme(axis.ticks.y=element_blank(),
        legend.position="right") +
  guides(color=guide_legend(ncol=1, override.aes=list(size=5), theme=theme(legend.key.spacing.y=unit(0.1,"cm"))))

gFull = (gA | gB | gC) + plot_layout(widths=c(1, 0.45, 0.6))

save_eli(gFull, "Fig06_GoalChangeValence", Width=5000, Height=2200)
