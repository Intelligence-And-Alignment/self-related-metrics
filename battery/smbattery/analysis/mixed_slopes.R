# Random-slope mixed model of each metric on log10 size, with a family cluster bootstrap of the fixed slope.
#
#   Rscript mixed_slopes.R <points.csv> <out.csv> [n_boot=2000] [seed=0] [cores=2] [draws.csv]
#
# draws.csv (optional): one row per successful bootstrap draw, columns metric, a, b: a = fixed intercept at centred
# x = 0 (i.e. at x = x_center in out.csv), b = fixed slope. For population bands drawn from the same bootstrap as the
# slope CIs.
# points.csv: metric, model, family, x (log10 size), value  (the fit set, is_main; written by fits.mixed_slopes)
# Per metric: lme4::lmer(value ~ xc + (1 + xc | family), REML = TRUE), xc = x - mean(x) (centring changes the
# intercept only, not the fixed slope, and keeps the intercept-slope correlation well conditioned). Every family
# counts, singletons included (they inform the intercept variance and, through partial pooling, the fixed slope).
# If the random-slope fit errors or fails lme4's convergence check, the metric falls back to a random-intercept
# model (1 | family) and `model` says so. A singular fit (a variance component or correlation on its boundary,
# lme4::isSingular) is kept and flagged: it means the data cannot separate that component from zero.
# Slope CIs: Wald (fixed slope +- 1.96 SE) and a family cluster bootstrap (families resampled with replacement,
# a family drawn twice gets two IDs, same model formula refitted, percentile 95% CI).
suppressPackageStartupMessages({library(lme4); library(parallel)})

args <- commandArgs(trailingOnly = TRUE)
inp <- args[1]; outp <- args[2]
n_boot <- if (length(args) >= 3) as.integer(args[3]) else 2000L
seed <- if (length(args) >= 4) as.integer(args[4]) else 0L
cores <- if (length(args) >= 5) as.integer(args[5]) else 2L
drawsp <- if (length(args) >= 6) args[6] else NA_character_

pts <- read.csv(inp, stringsAsFactors = FALSE)

FORMULAS <- list(random_slope = value ~ xc + (1 + xc | family), random_intercept = value ~ xc + (1 | family))

fit_one <- function(d, form) {
  # Returns list(fit, warnings) or list(fit = NULL, error = msg). Convergence messages land in warnings.
  w <- character(0)
  fit <- tryCatch(withCallingHandlers(
    lmer(form, data = d, REML = TRUE, control = lmerControl(calc.derivs = TRUE)),
    warning = function(cond) { w <<- c(w, conditionMessage(cond)); invokeRestart("muffleWarning") }),
    error = function(e) e)
  if (inherits(fit, "error")) return(list(fit = NULL, error = conditionMessage(fit), warnings = w))
  conv <- c(w, fit@optinfo$conv$lme4$messages)
  list(fit = fit, error = NA_character_, warnings = unique(conv))
}

is_conv_failure <- function(msgs) any(grepl("failed to converge|Hessian|degenerate", msgs, ignore.case = TRUE))

# A metric-specific seed that does not depend on which metrics are run (same idea as fits._metric_seed).
metric_seed <- function(m) (sum(utf8ToInt(m) * seq_along(utf8ToInt(m))) + seed) %% .Machine$integer.max

# One bootstrap refit. Everything it needs is passed explicitly so PSOCK workers can run it.
# check.nobs.vs.nRE is relaxed here (not in the main fit): a draw that happens to pick mostly singletons can have
# fewer rows than random effects; dropping those draws would bias the bootstrap toward multi-model families, so
# they are fitted (typically singular) and counted in frac_singular_boot instead.
boot_one <- function(pick, d, rows, fams, form, xbar) {
  idx <- unlist(rows[fams[pick]], use.names = FALSE)
  db <- d[idx, ]
  db$family <- rep(paste0("b", seq_along(pick)), lengths(rows[fams[pick]]))
  db$xc <- db$x - xbar
  if (length(unique(db$x)) < 2) return(c(NA_real_, NA_real_, NA_real_))
  f <- suppressWarnings(suppressMessages(tryCatch(
    lmer(form, data = db, REML = TRUE,
         control = lmerControl(calc.derivs = FALSE, check.nobs.vs.nRE = "ignore", check.nobs.vs.nlev = "ignore")),
    error = function(e) NULL)))
  if (is.null(f)) return(c(NA_real_, NA_real_, NA_real_))
  c(unname(fixef(f)["xc"]), as.numeric(isSingular(f)), unname(fixef(f)["(Intercept)"]))
}

boot_slopes <- function(d, form, B, s, cl) {
  fams <- unique(d$family)
  rows <- split(seq_len(nrow(d)), d$family)
  set.seed(s)
  picks <- replicate(B, sample.int(length(fams), length(fams), replace = TRUE), simplify = FALSE)
  args <- list(d = d, rows = rows, fams = fams, form = form, xbar = mean(d$x))
  res <- if (!is.null(cl)) do.call(parLapply, c(list(cl, picks, boot_one), args))
         else lapply(picks, function(p) do.call(boot_one, c(list(p), args)))
  do.call(rbind, res)
}

cl <- NULL
if (cores > 1 && n_boot > 0) {
  cl <- makeCluster(cores)
  invisible(clusterEvalQ(cl, suppressPackageStartupMessages(library(lme4))))
}

vc_sd <- function(fit, comp) {
  vc <- as.data.frame(VarCorr(fit))
  r <- vc[vc$grp == "family" & vc$var1 == comp & is.na(vc$var2), "sdcor"]
  if (length(r)) r else NA_real_
}

out <- list()
draws <- list()
for (m in unique(pts$metric)) {
  d <- pts[pts$metric == m, ]
  d$xc <- d$x - mean(d$x)
  G <- length(unique(d$family))
  ninf <- sum(tapply(d$x, d$family, function(v) length(unique(v)) >= 2))
  row <- list(metric = m, n = nrow(d), n_clusters = G, n_clusters_multi = ninf)
  if (G < 3) { out[[m]] <- c(row, model = "not_fitted", note = "fewer than 3 families"); next }
  r <- fit_one(d, FORMULAS$random_slope)
  model <- "random_slope"; note <- ""
  if (is.null(r$fit) || is_conv_failure(r$warnings)) {
    note <- paste0("random slope failed (", if (is.null(r$fit)) r$error else paste(r$warnings, collapse = "; "),
                   "); random intercept only")
    r <- fit_one(d, FORMULAS$random_intercept)
    model <- "random_intercept"
    if (is.null(r$fit)) { out[[m]] <- c(row, model = "failed", note = paste(note, r$error)); next }
  }
  f <- r$fit
  b <- unname(fixef(f)["xc"]); se <- sqrt(vcov(f)["xc", "xc"])
  vc <- as.data.frame(VarCorr(f))
  cor_is <- vc[vc$grp == "family" & !is.na(vc$var2), "sdcor"]
  bs <- if (n_boot > 0) boot_slopes(d, FORMULAS[[model]], n_boot, metric_seed(m), cl) else matrix(NA_real_, 0, 3)
  ok <- is.finite(bs[, 1])
  if (sum(ok) > 0) draws[[m]] <- data.frame(metric = m, a = bs[ok, 3], b = bs[ok, 1])
  q <- if (sum(ok) >= 20) quantile(bs[ok, 1], c(0.025, 0.975), names = FALSE) else c(NA, NA)
  out[[m]] <- c(row, list(
    model = model, a = unname(fixef(f)["(Intercept)"]), b = b, b_se = se, b_lo_wald = b - qnorm(0.975) * se, b_hi_wald = b + qnorm(0.975) * se,
    b_lo_famboot = q[1], b_hi_famboot = q[2], b_se_famboot = if (sum(ok) >= 20) sd(bs[ok, 1]) else NA,
    n_boot = n_boot, frac_failed_boot = if (n_boot > 0) mean(!ok) else NA, frac_singular_boot = mean(bs[ok, 2] == 1),
    sd_slope_family = if (model == "random_slope") vc_sd(f, "xc") else NA,
    sd_intercept_family = vc_sd(f, "(Intercept)"),
    cor_intercept_slope = if (length(cor_is)) cor_is else NA,
    sd_resid = sigma(f), singular = isSingular(f),
    warnings = paste(r$warnings, collapse = "; "), note = note,
    x_center = mean(d$x)))
}
if (!is.null(cl)) stopCluster(cl)
cols <- unique(unlist(lapply(out, names)))
tab <- do.call(rbind, lapply(out, function(r) {
  vals <- lapply(cols, function(k) if (is.null(r[[k]]) || length(r[[k]]) == 0) NA else r[[k]])
  names(vals) <- cols
  as.data.frame(vals, stringsAsFactors = FALSE)
}))
write.csv(tab, outp, row.names = FALSE)
if (!is.na(drawsp)) write.csv(if (length(draws)) do.call(rbind, draws) else
                                data.frame(metric = character(0), a = numeric(0), b = numeric(0)),
                              drawsp, row.names = FALSE)
cat(sprintf("mixed_slopes: %d metrics -> %s\n", nrow(tab), outp))
