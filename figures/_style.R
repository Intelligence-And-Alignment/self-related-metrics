################################################################################
# Shared figure style for the writeup, synthesized from
# the author's figure-style examples
# Sourced by every figNN_*.R script in this folder.

library(ggplot2)
library(ggh4x)
library(patchwork)

FigDir = "figures/out/"
dir.create(FigDir, showWarnings=FALSE)

################################################################################
# Theme: theme_bw + white/black panel, no grid, black text, long ticks,
# gray90 strips, transparent legend. Sizes assume ~5000x2500 px at 300 dpi.

theme_eli = function(AxisText=14, AxisTitle=24, StripText=18,
                     LegendTitle=24, LegendText=20, Border=TRUE){
  theme_bw() +
    theme(axis.text.x=element_text(color="black",size=AxisText),
          axis.text.y=element_text(color="black",size=AxisText),
          axis.title.x=element_text(size=AxisTitle,margin=margin(0.25,0,0,0,"cm")),
          axis.title.y=element_text(size=AxisTitle,margin=margin(0,0.5,0,0,"cm")),
          axis.ticks.length=unit(0.25,"cm"),
          axis.minor.ticks.length=rel(0.5),
          plot.margin=margin(0.5,0.5,0.25,0.25,"cm"),
          plot.title=element_text(color="black",size=24,face="bold",hjust=0.5),
          panel.background=element_rect("white","black"),
          panel.border=if (Border) element_rect(colour="black",fill=NA,linewidth=1) else element_rect(fill=NA),
          panel.grid=element_blank(),
          panel.spacing=unit(0.25,"cm"),
          legend.title=element_text(size=LegendTitle,hjust=0.5,margin=margin(0,0,0.5,0,"cm")),
          legend.text=element_text(size=LegendText,hjust=0),
          legend.box.just="left",
          legend.key.width=unit(1.5,"cm"),
          legend.key.spacing.y=unit(0.5,"cm"),
          legend.margin=margin(0,0,0,0.25,"cm"),
          legend.background=element_blank(),
          legend.key=element_blank(),
          strip.text=element_text(color="black",size=StripText,vjust=0.5,margin=margin(0.1,0.1,0.1,0.1,"cm")),
          strip.background=element_rect(color="black",fill="gray90",linewidth=1))
}

################################################################################
# Palettes (named R colors only, as in the examples)

EliScenario4  = c("dodgerblue2","magenta","orange","red2")                          # Ex4
EliScenario4b = c("blue3","cyan3","orange","red3")                                  # Ex6
EliBlues5     = c("navy","blue","dodgerblue1","turquoise3","springgreen1")          # Ex5
EliWarmRamp   = function(n) colorRampPalette(c("black","red4","red","darkorange","gold2"))(n) # Ex2
EliDiverge    = c("red","black","blue")                                             # Ex3 gradientn

################################################################################
# Labels

PctLabels  = function(x) ifelse(x==0,"Mean",paste0(sprintf("%+g",x*100),"%"))   # Ex1
PlusLabels = scales::label_number(style_positive="plus")                         # Ex2, Ex6

################################################################################
# Save: PNG in pixels at the default 300 dpi, preview first

save_eli = function(g, Name, Width=5000, Height=2500){
  plot(g)
  ggsave(paste0(FigDir, Name, ".png"), plot=g, width=Width, height=Height, units="px")
}
