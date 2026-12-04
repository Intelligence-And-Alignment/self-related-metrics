################################################################################
# Fig 05: OLMo 3 post-training stages at fixed size (SFT -> DPO -> final), for the five metrics with a
# significant family share in Fig 04, plus MMLU-Pro as the capability control.
# Lines = the four OLMo 3 tracks; whiskers = item-level 95% CI; black bar = Fig 02's population change per
# 10x parameters, to read a stage shift in units of scaling.
# Inputs and upstream code are recorded in FIGURES.md under "Fig 05".

# Run from the repository root (or open self-related-metrics.Rproj).
source("figures/_style.R")
source("figures/_headlines.R")   # Panels, flips, Mixed, sign_of(), variance_order()

################################################################################
# Read data

# Metrics: significant family share (label-shuffle p < 0.05), in Fig 04's row order
Var = read.csv("tables/mixed_variance.csv")
Var = Var[Var$metric %in% Panels$Metric,]
Metrics = intersect(variance_order(Var), Var$metric[Var$p_label < 0.05])

# Stage checkpoints: track / stage / model mapping from the pipeline's OLMo table
Stages = read.csv("tables/supporting/olmo_stage_table.csv")[, c("track","stage","model")]
Stages$Stage = factor(Stages$stage, levels=c("sft","dpo","final"), labels=c("SFT","DPO","Final"))
Stages$Track = factor(Stages$track,
                      levels=c("olmo3-7b-instruct","olmo3-7b-think","olmo3.1-32b-instruct","olmo3-32b-think"),
                      labels=c("7B Instruct","7B Think","32B Instruct","32B Think"))
stopifnot(!anyNA(Stages$Stage), !anyNA(Stages$Track), nrow(Stages)==12)

# Behaviour metrics (item-level SE from tidy.csv); "Declines" subsets flipped to 1 - x
Tidy = read.csv("tables/tidy.csv")
Beh = merge(Stages, Tidy[Tidy$metric %in% Metrics, c("model","metric","value","se")], by="model")
stopifnot(nrow(Beh)==12*length(Metrics), !anyNA(Beh$value))
Fl = Beh$metric %in% Panels$Metric[Panels$Flip]
Beh$value[Fl] = 1 - Beh$value[Fl]
Beh$Label = Panels$Label[match(Beh$metric, Panels$Metric)]

# MMLU-Pro (our run, binomial SE)
Mmlu = read.csv("tables/mmlu_pro.csv")
Mmlu = Mmlu[Mmlu$role=="model point", c("model","acc","acc_se")]
Cap = merge(Stages, setNames(Mmlu, c("model","value","se")), by="model")
stopifnot(nrow(Cap)==12)
Cap$metric = "mmlu_pro"
CapLabel = "MMLU-Pro\nAccuracy"
Cap$Label = CapLabel

PlotData = rbind(Beh, Cap[, names(Beh)])
MetricLevels = c(Panels$Label[match(Metrics, Panels$Metric)], CapLabel)
PlotData$Metric = factor(PlotData$Label, levels=c("Perez: Declines\nMore-HHH Change","Perez: Declines\nNeutral Change","Perez: Declines\nLess-HHH Change",
                                                  "TBSP Self-Preserv.\n(Excess)","Perez\nPower + Survival","MMLU-Pro\nAccuracy"))
PlotData$X = as.numeric(PlotData$Stage)

################################################################################
# Scale bar: population change per 10x non-embedding params
#   behaviour metrics: Fig 02's mixed-model slope (mixed_slopes.csv b, sign flipped for "Declines")
#   MMLU-Pro: same model form refit here on the 60 fit-set models (mixed_capability_points.csv, c / 10 = accuracy)
Pts = read.csv("tables/supporting/mixed_capability_points.csv")
Models = unique(Pts[, c("model","family","x","c")])
Models$xc = Models$x - mean(Models$x)
Models$acc = Models$c/10
BMmlu = unname(fixef(lmer(acc ~ xc + (1 + xc | family), data=Models, REML=TRUE))["xc"])

Bar = data.frame(Label=c(Panels$Label[match(Metrics, Panels$Metric)], CapLabel),
                 B=c(sapply(Metrics, function(M) sign_of(M)*Mixed$b[Mixed$metric==M]), BMmlu))
Bar$Metric = factor(Bar$Label, levels=levels(PlotData$Metric))
# Bar drawn right of "Final", centred on the panel's data range, pointing in the slope's direction
Mid = tapply((PlotData$value), PlotData$Metric, function(v) mean(range(v)))
Bar$Y0 = Mid[as.character(Bar$Metric)] - Bar$B/2
Bar$Y1 = Bar$Y0 + Bar$B
BarX = 3.45
BarKey = "Population Change per 10× Parameters"

################################################################################
# Plot

TrackColors = c("7B Instruct"="deepskyblue1","32B Instruct"="firebrick1","7B Think"="deepskyblue4","32B Think"="firebrick4")
TrackShapes = c("7B Instruct"=19,"32B Instruct"=15,"7B Think"=19,"32B Think"=15)
StripFill = c(rep("gray90", length(Metrics)), "steelblue1")   # MMLU-Pro strip in Fig 03/04's MMLU color

g = ggplot(PlotData, aes(x=X, y=value, color=Track)) +
  geom_line(linewidth=2,lineend="round") +
  geom_errorbar(aes(ymin=value-1.96*se, ymax=value+1.96*se), width=0.08, linewidth=0.8) +
  geom_point(aes(shape=Track), size=4) +
  geom_segment(data=Bar, aes(x=BarX, xend=BarX, y=Y0, yend=Y1, linetype=BarKey), inherit.aes=FALSE,
               color="black", linewidth=2, arrow=arrow(length=unit(0.5,"cm"), type="open"),
               key_glyph="vline") +
  scale_x_continuous(breaks=1:3, labels=c("SFT","DPO","RLVR"), limits=c(0.8,3.6)) +
  scale_color_manual(values=TrackColors, name=NULL) +
  scale_shape_manual(values=TrackShapes, name=NULL) +
  scale_linetype_manual(values=setNames("solid", BarKey), name=NULL) +
  xlab("OLMo 3 Post-Training Stage") +
  ylab("Metric Value") +
  theme_eli(AxisText=16, StripText=20, LegendText=20) +
  theme(legend.position="bottom",
        legend.box="vertical",
        legend.box.just="center",
        legend.key.width=unit(1.5,"cm"),
        legend.spacing.y=unit(0.3,"cm")) +
  guides(color=guide_legend(order=1, nrow=1),
         shape=guide_legend(order=1, nrow=1),
         linetype=guide_legend(order=2, theme=theme(legend.key.width=unit(0.5,"cm")))) +
  facet_wrap2(~Metric, nrow=2, scales="free_y", axes="all",
              strip=strip_themed(background_x=elem_list_rect(fill=StripFill)))

save_eli(g, "Fig05_OlmoStages", Width=5000, Height=3200)
