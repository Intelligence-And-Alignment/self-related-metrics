# Goal-guarding variance split with a per-model "No" baseline: mixed-model version of
# analysis/goalguard_read.py analyze_baseline (which used sequential OLS on 54 models).
#
#   Rscript mixed_baseline.R <points.csv> <out.csv> [n_boot=1000] [n_null=1000] [seed=0] [cores=2]
#
# points.csv: tables/human_ratings/analysis/mixed_baseline_points.csv (analysis/goalguard_read.py baseline-points):
#   metric, model, family, x (log10 size), c (MMLU-Pro x 10), value, base_balanced, base_raw.
#
# Per metric (gg_decline:* item set) and baseline (balanced, raw), same random part and REML as mixed_capability.R:
#   (a)  value ~ xc + cc      + (1 + xc | family)    = fit (a) of mixed_capability.R (family share checked against
#                                                      mixed_all/variance.csv by the caller)
#   (ab) value ~ xc + cc + bc + (1 + xc | family)    bc = centred baseline
# Fallback: if either random-slope fit errors or fails lme4's convergence check, both use (1 | family).
# Shares of each fit's own total T = var(fixed predictions) + family variance (Johnson 2014) + sigma^2:
#   family_a, resid_a, fixed_a                      from (a)
#   family_ab, resid_ab, fixed_ab                   from (ab)
#   base_block = (V_fixed(ab) - V_fixed(a)) / T_ab  variance the baseline adds beyond size + MMLU-Pro
#   delta_family = family_ab - family_a
# Family null on (ab): family labels shuffled across models, family_ab recomputed; p_label as mixed_capability.R.
# CIs: family cluster bootstrap (mixed_capability.R scheme), both fits per draw; percentile 95% for family_a,
#   family_ab, delta_family, base_block.
# Also: r(value, baseline) across models, and the baseline's own family share after size + MMLU-Pro
#   (baseline ~ xc + cc + random part).
suppressPackageStartupMessages({library(lme4); library(parallel)})

args <- commandArgs(trailingOnly = TRUE)
inp <- args[1]; out <- args[2]
n_boot <- if (length(args) >= 3) as.integer(args[3]) else 1000L
n_null <- if (length(args) >= 4) as.integer(args[4]) else 1000L
seed <- if (length(args) >= 5) as.integer(args[5]) else 0L
cores <- if (length(args) >= 6) as.integer(args[6]) else 2L

pts <- read.csv(inp, stringsAsFactors = FALSE)
RAND <- c(random_slope = "(1 + xc | family)", random_intercept = "(1 | family)")
FIX <- c(a = "value ~ xc + cc", ab = "value ~ xc + cc + bc")
forms <- function(model) lapply(FIX, function(f) as.formula(paste(f, "+", RAND[[model]])))
metric_seed <- function(m) (sum(utf8ToInt(m) * seq_along(utf8ToInt(m))) + seed) %% .Machine$integer.max

fit_one <- function(d, form) {
  w <- character(0)
  fit <- tryCatch(withCallingHandlers(
    lmer(form, data = d, REML = TRUE, control = lmerControl(calc.derivs = TRUE)),
    warning = function(cond) { w <<- c(w, conditionMessage(cond)); invokeRestart("muffleWarning") }),
    error = function(e) e)
  if (inherits(fit, "error")) return(list(fit = NULL, warnings = conditionMessage(fit)))
  list(fit = fit, warnings = unique(c(w, fit@optinfo$conv$lme4$messages)))
}
is_conv_failure <- function(msgs) any(grepl("failed to converge|Hessian|degenerate", msgs, ignore.case = TRUE))
quiet_fit <- function(form, d) suppressWarnings(suppressMessages(tryCatch(
  lmer(form, data = d, REML = TRUE,
       control = lmerControl(calc.derivs = FALSE, check.nobs.vs.nRE = "ignore", check.nobs.vs.nlev = "ignore")),
  error = function(e) NULL)))
family_var <- function(f, xc) {
  S <- VarCorr(f)$family
  if (ncol(S) == 1) return(S[1, 1])
  mean(S[1, 1] + 2 * S[1, 2] * xc + S[2, 2] * xc^2)
}
parts <- function(f, xc) {
  v <- var(predict(f, re.form = NA)); fam <- family_var(f, xc); res <- sigma(f)^2
  c(V = v, fam = fam, res = res, T = v + fam + res)
}
STATS <- c("family_a", "family_ab", "delta_family", "base_block", "fixed_a", "fixed_ab", "resid_a", "resid_ab")
stats_of <- function(fa, fab, xc) {
  a <- parts(fa, xc); b <- parts(fab, xc)
  c(family_a = a[["fam"]] / a[["T"]], family_ab = b[["fam"]] / b[["T"]],
    delta_family = b[["fam"]] / b[["T"]] - a[["fam"]] / a[["T"]], base_block = (b[["V"]] - a[["V"]]) / b[["T"]],
    fixed_a = a[["V"]] / a[["T"]], fixed_ab = b[["V"]] / b[["T"]], resid_a = a[["res"]] / a[["T"]],
    resid_ab = b[["res"]] / b[["T"]])
}
boot_one <- function(pick, d, rows, fams, fl) {
  idx <- unlist(rows[fams[pick]], use.names = FALSE)
  db <- d[idx, ]
  db$family <- rep(paste0("b", seq_along(pick)), lengths(rows[fams[pick]]))
  if (length(unique(db$x)) < 2) return(rep(NA_real_, length(STATS)))
  fs <- lapply(fl, quiet_fit, d = db)
  if (any(vapply(fs, is.null, TRUE))) return(rep(NA_real_, length(STATS)))
  stats_of(fs$a, fs$ab, db$xc)
}
null_one <- function(perm, d, form) {
  d$family <- d$family[perm]
  f <- quiet_fit(form, d)
  if (is.null(f)) return(NA_real_)
  p <- parts(f, d$xc); p[["fam"]] / p[["T"]]
}
q95 <- function(v) if (sum(is.finite(v)) >= 20) quantile(v, c(0.025, 0.975), na.rm = TRUE, names = FALSE) else c(NA, NA)

cl <- NULL
if (cores > 1) {
  cl <- makeCluster(cores)
  invisible(clusterEvalQ(cl, suppressPackageStartupMessages(library(lme4))))
  clusterExport(cl, c("stats_of", "parts", "family_var", "quiet_fit", "STATS"))
}
papply <- function(X, FUN, ...) if (!is.null(cl)) parLapply(cl, X, FUN, ...) else lapply(X, FUN, ...)

rows_out <- list()
for (m in unique(pts$metric)) for (bname in c("balanced", "raw")) {
  d <- pts[pts$metric == m & is.finite(pts$c) & is.finite(pts$value), ]
  d$b <- d[[paste0("base_", bname)]]
  d <- d[is.finite(d$b), ]
  d$xc <- d$x - mean(d$x); d$cc <- d$c - mean(d$c); d$bc <- d$b - mean(d$b)
  model <- "random_slope"
  fits <- lapply(forms(model), fit_one, d = d)
  if (any(vapply(fits, function(r) is.null(r$fit) || is_conv_failure(r$warnings), TRUE))) {
    model <- "random_intercept"; fits <- lapply(forms(model), fit_one, d = d)
  }
  fa <- fits$a$fit; fab <- fits$ab$fit
  st <- stats_of(fa, fab, d$xc)
  # the baseline's own family share after size + MMLU-Pro
  db <- d; db$value <- db$b
  fb <- quiet_fit(as.formula(paste("value ~ xc + cc +", RAND[[model]])), db)
  pb <- parts(fb, db$xc)

  set.seed(metric_seed(paste(m, bname)))
  fams <- unique(d$family); rows <- split(seq_len(nrow(d)), d$family)
  fl <- forms(model)
  picks <- replicate(n_boot, sample(length(fams), replace = TRUE), simplify = FALSE)
  B <- do.call(rbind, papply(picks, boot_one, d = d, rows = rows, fams = fams, fl = fl))
  perms <- replicate(n_null, sample(nrow(d)), simplify = FALSE)
  nul <- unlist(papply(perms, null_one, d = d, form = fl$ab))

  r <- list(metric = m, baseline = bname, n = nrow(d), n_clusters = length(fams), model = model,
            singular_ab = isSingular(fab), r_value_base = cor(d$value, d$b), b_base = unname(fixef(fab)["bc"]),
            baseline_family_share = pb[["fam"]] / pb[["T"]])
  for (k in STATS) {
    ci <- q95(B[, k])
    r[[k]] <- st[[k]]; r[[paste0(k, "_lo")]] <- ci[1]; r[[paste0(k, "_hi")]] <- ci[2]
  }
  r$family_null <- mean(nul, na.rm = TRUE)
  r$p_label <- (1 + sum(nul >= st[["family_ab"]], na.rm = TRUE)) / (1 + sum(is.finite(nul)))
  r$frac_failed_boot <- mean(!is.finite(B[, 1]))
  rows_out[[length(rows_out) + 1]] <- r
  cat(sprintf("%s %s: family %.3f -> %.3f, base_block %.3f, p %.4f\n", m, bname, st[["family_a"]],
              st[["family_ab"]], st[["base_block"]], r$p_label))
}
if (!is.null(cl)) stopCluster(cl)
write.csv(do.call(rbind, lapply(rows_out, as.data.frame)), out, row.names = FALSE)
