################################################################################
# Fig 03: Size vs. capability (MMLU-Pro). A: the two predictors across the fit set. B: per panel metric, the
# mixed-model slope of each predictor alone and with the other held fixed (tables/mixed_capability.csv;
# lme4, random size slope by family, family-bootstrap 95% CIs).
# Inputs and upstream code are recorded in FIGURES.md under "Fig 03".

# Run from the repository root (or open self-related-metrics.Rproj).
source("figures/_style.R")
source("figures/_headlines.R")   # Panels, flips, FamColors, variance_order()

################################################################################
# Read data

# One row per fit-set model: x = log10 non-embedding params (B), c = MMLU-Pro accuracy x 10
Pts = read.csv("tables/supporting/mixed_capability_points.csv")
Models = unique(Pts[, c("model","family","x","c")])
stopifnot(!any(duplicated(Models$model)), setequal(Models$model, unique(PlotData$model)))
Models$Params = 10^Models$x
Models$MMLU = 10*Models$c   # percent
Models$Arch = PlotData$Arch[match(Models$model, PlotData$model)]

Var = read.csv("tables/mixed_variance.csv")
Var = Var[Var$metric %in% Panels$Metric,]
R = cor(Models$x, Models$c)
stopifnot(abs(R - Var$r_size_mmlu[Var$metric=="perez_goalguard"]) < 1e-6)   # a 60-model metric

Cap = read.csv("tables/mixed_capability.csv")
Cap = Cap[Cap$metric %in% Panels$Metric & Cap$term %in% c("b_size","b_size_ctl","b_mmlu","b_mmlu_ctl"),]
# b_size is the Fig 02 slope when the random part matches
Chk = Cap[Cap$term=="b_size",]
Mx = Mixed[match(Chk$metric, Mixed$metric),]
stopifnot(all(abs(Chk$estimate - Mx$b)[Chk$model==Mx$model] < 1e-6))

# Flip the "Declines" subsets: estimate -> -estimate, CI ends swap
Sgn = ifelse(Panels$Flip[match(Cap$metric, Panels$Metric)], -1, 1)
Cap$Est = Sgn*Cap$estimate
Cap$Lo = ifelse(Sgn>0, Cap$lo_famboot, -Cap$hi_famboot)
Cap$Hi = ifelse(Sgn>0, Cap$hi_famboot, -Cap$lo_famboot)

Cap$Predictor = factor(ifelse(grepl("size", Cap$term), "Size", "MMLU-Pro"), levels=c("Size","MMLU-Pro"),
                       labels=c("Size Slope\n(per 10× Params)", "MMLU-Pro Slope\n(per 10 Points)"))
Cap$Fit = factor(ifelse(grepl("_ctl", Cap$term), "Controlled", "Alone"), levels=c("Alone","Controlled"),
                 labels=c("Alone", "Other Predictor Held Fixed"))
Cap$FillKey = paste(Cap$Predictor, Cap$Fit)

# Rows in Fig 04's order; "Declines" labels bold and underlined, as in Fig 04
Labels = gsub("\n"," ",Panels$Label[match(Cap$metric, Panels$Metric)])
Order = gsub("\n"," ",Panels$Label[match(variance_order(Var), Panels$Metric)])
Cap$Metric = factor(Labels, levels=rev(Order))
YLabs = setNames(sapply(levels(Cap$Metric), function(L)
  if (grepl("Declines", L)) parse(text=sprintf('underline(bold("%s"))', L)) else parse(text=sprintf('"%s"', L))),
  levels(Cap$Metric))

Dodge = 0.18   # vertical offset of the two estimates within a row
Cap$Y = as.numeric(Cap$Metric) + ifelse(Cap$Fit=="Alone", Dodge, -Dodge)
Pair = merge(Cap[Cap$Fit=="Alone", c("metric","Predictor","Est","Y")],
             Cap[Cap$Fit!="Alone", c("metric","Predictor","Est","Y")], by=c("metric","Predictor"))

# Panel A family lines: OLS of MMLU on log size within each family with >= 2 models
FamLines = NULL
for (F in unique(Models$family)){
  d = Models[Models$family==F,]
  if (nrow(d) < 2) next
  Mod = lm(MMLU ~ x, data=d)
  Gx = range(d$x)
  FamLines = rbind(FamLines, data.frame(family=F, Params=10^Gx, MMLU=predict(Mod, data.frame(x=Gx))))
}

PredColors = c("firebrick3","steelblue1")   # = Fig 04's Size Only / MMLU-Pro Only
FillVals = setNames(c("white", PredColors[1], "white", PredColors[2]),
                    c(paste(levels(Cap$Predictor)[1], levels(Cap$Fit)), paste(levels(Cap$Predictor)[2], levels(Cap$Fit))))

################################################################################
# A: MMLU-Pro vs size

gA = ggplot(Models, aes(x=Params, y=MMLU)) +
  geom_line(data=FamLines, aes(color=family), linewidth=0.8) +
  geom_point(aes(color=family, shape=Arch), size=3, stroke=1.5) +
  annotate("text", x=min(Models$Params), y=Inf, label=sprintf("r = %.2f", R), hjust=0, vjust=1.5, size=20/.pt) +
  scale_x_continuous(transform="log10", guide=guide_axis_logticks(),
                     breaks=c(0.1,0.3,1,3,10,30,100,300,1000),
                     labels=c("0.1","0.3","1","3","10","30","100","300","1000")) +
  scale_color_manual(values=FamColors, name="Family") +
  scale_shape_manual(values=c("Dense"=19,"MoE"=8), name="Architecture") +
  xlab("Non-Embedding Parameters\n(Billions, MoE at Total)") +
  ylab("MMLU-Pro Accuracy (%)") +
  theme_eli(AxisText=14, LegendText=14) +
  theme(plot.margin=margin(0.5,-2,0.25,0.25,"cm"),
        legend.position="bottom",
        legend.box="vertical",
        legend.box.just="center",
        legend.title=element_blank(),
        legend.key.width=unit(0.5,"cm"),
        legend.key.spacing.x=unit(0.3,"cm"),
        legend.key.spacing.y=unit(0.2,"cm")) +
  guides(color=guide_legend(order=1, nrow=5, override.aes=list(shape=19, size=3)),
         shape=guide_legend(order=2, override.aes=list(size=5)))

################################################################################
# B: slopes alone vs. controlled, per predictor

gB = ggplot(Cap, aes(y=Y)) +
  geom_vline(xintercept=0, color="black", linewidth=0.5) +
  geom_segment(data=Pair, aes(x=Est.x, xend=Est.y, y=Y.x, yend=Y.y), color="gray60", linewidth=0.8) +
  geom_errorbar(aes(xmin=Lo, xmax=Hi), width=0.2, linewidth=0.8) +
  geom_point(aes(x=Est, fill=FillKey, shape=Fit), size=5, stroke=1.2, color="black") +
  scale_y_continuous(breaks=seq_along(levels(Cap$Metric)), labels=YLabs, expand=c(0.02,0.02)) +
  scale_x_continuous(breaks=scales::breaks_pretty(n=4)) +
  scale_fill_manual(values=FillVals, guide="none") +
  scale_shape_manual(values=c(21,21), name=NULL) +
  xlab("Mixed-Model Slope\n(Family-Bootstrap 95% C.I.)") +
  ylab(NULL) +
  theme_eli(AxisText=14, StripText=24, LegendText=24) +
  theme(axis.ticks.y=element_blank(),
        panel.spacing=unit(0.5,"cm"),
        plot.margin=margin(0.5,0.25,0.25,2,"cm"),
        legend.position="bottom") +
  guides(shape=guide_legend(override.aes=list(fill=c("white","gray40")))) +
  facet_wrap2(~Predictor, nrow=1, scales="free_x")   # y labels on the left facet only

gFull = (free(gA) | gB) + plot_layout(widths=c(1, 1.5))

save_eli(gFull, "Fig03_CapabilityControl", Width=5000, Height=3000)
