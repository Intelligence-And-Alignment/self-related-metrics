# Mixed-model capability control and variance split (companion to mixed_slopes.R, which it does not touch).
#
#   Rscript mixed_capability.R <points.csv> <slopes_out.csv> <variance_out.csv> [n_boot=2000] [n_null=1000]
#                              [seed=0] [cores=2]
#
# points.csv: metric, model, family, x (log10 size), c (MMLU-Pro accuracy x 10, i.e. per 10 points), value; the fit
# set (is_main), written by fits.mixed_capability. Metrics are fitted in their stored sign.
#
# Fits, per metric. Size and MMLU are centred on the metric's fit-set means (xc = x - x_center, cc = c - c_center).
# Same random part in all three, lme4 REML:
#   (a) value ~ xc + cc + (1 + xc | family)
#   (b) value ~ xc      + (1 + xc | family)          (same model as mixed_slopes.R)
#   (c) value ~ cc      + (1 + xc | family)
# Fallback (mixed_slopes.R rules): if any of the three random-slope fits errors or fails lme4's convergence check,
# all three use the random intercept (1 | family) instead; `model` and `note` say so. Singular fits are kept and
# flagged per fit.
#
# Variance shares (Nakagawa & Schielzeth 2013 marginal / conditional R2 with Johnson 2014's random-slope term;
# commonality analysis, Seibold & McPhee 1979, on the marginal part):
#   V_both, V_size, V_mmlu = var over models of the fixed-effect predictions of (a), (b), (c)
#   size_only = V_both - V_mmlu;  mmlu_only = V_both - V_size;  shared = V_both - size_only - mmlu_only
#     (shared < 0 = suppression; kept)
#   family = (a)'s random-effect variance averaged over the observed centred sizes (Johnson 2014):
#            mean_i( s0^2 + 2 s01 xc_i + s1^2 xc_i^2 )   (s0^2 only under the random-intercept fallback)
#   resid  = (a)'s residual variance sigma^2
#   T = V_both + family + resid; every share is divided by T, so shared + size_only + mmlu_only + family + resid = 1.
#   R2_marginal = V_both / T, R2_conditional = (V_both + family) / T. Also r(size, MMLU) over the fit set.
#   var() is the n-1 sample variance throughout.
# Family null: family labels shuffled across models (group sizes fixed; family_variance.py's label shuffle),
#   (a) refitted, family share recomputed; null mean, excess = observed - null mean,
#   p = (1 + #(null >= observed)) / (1 + n_null).
# CIs: family cluster bootstrap with mixed_slopes.R's scheme and seed (families resampled with replacement, a
#   family drawn twice gets two IDs, centres kept at the full-sample means); all three fits refitted per draw and
#   every share and slope recomputed; percentile 95%. frac_failed_boot = draws where any fit failed (left out);
#   frac_singular_boot = draws where (a) was singular.
# Slopes (with Wald and family-bootstrap CIs): b_size from (b) (equals mixed_slopes.R's b when the random part
#   matches), b_size_ctl and b_mmlu_ctl from (a), b_mmlu from (c). MMLU slopes are per 10 points of accuracy.
# Sensitivity (Mundlak 1978): (a) plus the family mean of xc as a fixed effect; the xc coefficient is then the
#   within-family size slope (b_size_within_mundlak; Wald CI only).
suppressPackageStartupMessages({library(lme4); library(parallel)})

args <- commandArgs(trailingOnly = TRUE)
inp <- args[1]; slopes_out <- args[2]; var_out <- args[3]
n_boot <- if (length(args) >= 4) as.integer(args[4]) else 2000L
n_null <- if (length(args) >= 5) as.integer(args[5]) else 1000L
seed <- if (length(args) >= 6) as.integer(args[6]) else 0L
cores <- if (length(args) >= 7) as.integer(args[7]) else 2L

pts <- read.csv(inp, stringsAsFactors = FALSE)

RAND <- c(random_slope = "(1 + xc | family)", random_intercept = "(1 | family)")
FIX <- c(a = "value ~ xc + cc", b = "value ~ xc", c = "value ~ cc")
forms <- function(model) lapply(FIX, function(f) as.formula(paste(f, "+", RAND[[model]])))

fit_one <- function(d, form) {
  w <- character(0)
  fit <- tryCatch(withCallingHandlers(
    lmer(form, data = d, REML = TRUE, control = lmerControl(calc.derivs = TRUE)),
    warning = function(cond) { w <<- c(w, conditionMessage(cond)); invokeRestart("muffleWarning") }),
    error = function(e) e)
  if (inherits(fit, "error")) return(list(fit = NULL, error = conditionMessage(fit), warnings = w))
  list(fit = fit, error = NA_character_, warnings = unique(c(w, fit@optinfo$conv$lme4$messages)))
}
is_conv_failure <- function(msgs) any(grepl("failed to converge|Hessian|degenerate", msgs, ignore.case = TRUE))
metric_seed <- function(m) (sum(utf8ToInt(m) * seq_along(utf8ToInt(m))) + seed) %% .Machine$integer.max

# Family variance of a fit, Johnson (2014): mean over observations of z_i' Sigma z_i, z_i = (1, xc_i).
family_var <- function(f, xc) {
  S <- VarCorr(f)$family
  if (ncol(S) == 1) return(S[1, 1])
  mean(S[1, 1] + 2 * S[1, 2] * xc + S[2, 2] * xc^2)
}

shares <- function(fa, fb, fc, xc) {
  vb <- var(predict(fa, re.form = NA)); vs <- var(predict(fb, re.form = NA)); vm <- var(predict(fc, re.form = NA))
  fam <- family_var(fa, xc); res <- sigma(fa)^2
  T <- vb + fam + res
  so <- vb - vm; mo <- vb - vs
  c(shared = (vb - so - mo) / T, size_only = so / T, mmlu_only = mo / T, family = fam / T, resid = res / T,
    R2_marginal = vb / T, R2_conditional = (vb + fam) / T, V_both = vb, V_size = vs, V_mmlu = vm,
    V_family = fam, V_resid = res, V_total = T)
}
SLOPES <- c("b_size", "b_size_ctl", "b_mmlu_ctl", "b_mmlu")
slopes_of <- function(fa, fb, fc) c(b_size = unname(fixef(fb)["xc"]), b_size_ctl = unname(fixef(fa)["xc"]),
                                    b_mmlu_ctl = unname(fixef(fa)["cc"]), b_mmlu = unname(fixef(fc)["cc"]))
STATS <- c("shared", "size_only", "mmlu_only", "family", "resid", "R2_marginal", "R2_conditional",
           "V_both", "V_size", "V_mmlu", "V_family", "V_resid", "V_total")

quiet_fit <- function(form, d) suppressWarnings(suppressMessages(tryCatch(
  lmer(form, data = d, REML = TRUE,
       control = lmerControl(calc.derivs = FALSE, check.nobs.vs.nRE = "ignore", check.nobs.vs.nlev = "ignore")),
  error = function(e) NULL)))

# One bootstrap draw: all shares and slopes, plus (a)'s singular flag. NA vector if any fit fails.
boot_one <- function(pick, d, rows, fams, fl) {
  nout <- length(STATS) + length(SLOPES) + 1
  idx <- unlist(rows[fams[pick]], use.names = FALSE)
  db <- d[idx, ]
  db$family <- rep(paste0("b", seq_along(pick)), lengths(rows[fams[pick]]))
  if (length(unique(db$x)) < 2) return(rep(NA_real_, nout))
  fs <- lapply(fl, quiet_fit, d = db)
  if (any(vapply(fs, is.null, TRUE))) return(rep(NA_real_, nout))
  c(shares(fs$a, fs$b, fs$c, db$xc), slopes_of(fs$a, fs$b, fs$c), as.numeric(isSingular(fs$a)))
}
null_one <- function(perm, d, form) {
  d$family <- d$family[perm]
  f <- quiet_fit(form, d)
  if (is.null(f)) return(NA_real_)
  family_var(f, d$xc) / (var(predict(f, re.form = NA)) + family_var(f, d$xc) + sigma(f)^2)
}

cl <- NULL
if (cores > 1 && (n_boot > 0 || n_null > 0)) {
  cl <- makeCluster(cores)
  invisible(clusterEvalQ(cl, suppressPackageStartupMessages(library(lme4))))
  clusterExport(cl, c("shares", "family_var", "slopes_of", "quiet_fit", "STATS", "SLOPES"))
}
papply <- function(X, FUN, ...) if (!is.null(cl)) parLapply(cl, X, FUN, ...) else lapply(X, FUN, ...)

q95 <- function(v) if (sum(is.finite(v)) >= 20) quantile(v, c(0.025, 0.975), na.rm = TRUE, names = FALSE) else c(NA, NA)

var_rows <- list(); slope_rows <- list()
for (m in unique(pts$metric)) {
  d <- pts[pts$metric == m & is.finite(pts$c) & is.finite(pts$value), ]
  xcen <- mean(d$x); ccen <- mean(d$c)
  d$xc <- d$x - xcen; d$cc <- d$c - ccen
  G <- length(unique(d$family))
  base <- list(metric = m, n = nrow(d), n_clusters = G,
               n_clusters_multi = sum(tapply(d$x, d$family, function(v) length(unique(v)) >= 2)),
               r_size_mmlu = cor(d$x, d$c), x_center = xcen, mmlu_center = ccen / 10)
  if (G < 3) { var_rows[[m]] <- c(base, model = "not_fitted", note = "fewer than 3 families"); next }
  model <- "random_slope"; note <- ""
  fits <- lapply(forms(model), fit_one, d = d)
  bad <- names(fits)[vapply(fits, function(r) is.null(r$fit) || is_conv_failure(r$warnings), TRUE)]
  if (length(bad)) {
    why <- vapply(bad, function(k) if (is.null(fits[[k]]$fit)) fits[[k]]$error else paste(fits[[k]]$warnings, collapse = "; "), "")
    note <- paste0("random slope failed in fit ", paste0("(", bad, ") ", why, collapse = "; "), "; random intercept for all three")
    model <- "random_intercept"
    fits <- lapply(forms(model), fit_one, d = d)
    if (any(vapply(fits, function(r) is.null(r$fit), TRUE))) {
      var_rows[[m]] <- c(base, model = "failed", note = note); next
    }
  }
  fa <- fits$a$fit; fb <- fits$b$fit; fc <- fits$c$fit
  fl <- forms(model)
  obs <- shares(fa, fb, fc, d$xc)
  sl <- slopes_of(fa, fb, fc)
  se <- c(b_size = sqrt(vcov(fb)["xc", "xc"]), b_size_ctl = sqrt(vcov(fa)["xc", "xc"]),
          b_mmlu_ctl = sqrt(vcov(fa)["cc", "cc"]), b_mmlu = sqrt(vcov(fc)["cc", "cc"]))
  sing <- vapply(list(a = fa, b = fb, c = fc), isSingular, TRUE)

  # bootstrap: same picks as mixed_slopes.R for this metric
  fams <- unique(d$family); rows <- split(seq_len(nrow(d)), d$family)
  set.seed(metric_seed(m))
  picks <- replicate(n_boot, sample.int(length(fams), length(fams), replace = TRUE), simplify = FALSE)
  bs <- if (n_boot > 0) do.call(rbind, papply(picks, boot_one, d = d, rows = rows, fams = fams, fl = fl)) else
    matrix(NA_real_, 0, length(STATS) + length(SLOPES) + 1)
  if (n_boot > 0) colnames(bs) <- c(STATS, SLOPES, "singular_a")
  ok <- if (n_boot > 0) is.finite(bs[, 1]) else logical(0)

  # family-label null
  set.seed(metric_seed(m) + 1L)
  perms <- replicate(n_null, sample.int(nrow(d)), simplify = FALSE)
  nul <- if (n_null > 0) unlist(papply(perms, null_one, d = d, form = fl$a)) else numeric(0)
  nok <- is.finite(nul)

  vr <- c(base, list(model = model))
  for (k in c("shared", "size_only", "mmlu_only", "family", "resid", "R2_marginal", "R2_conditional")) {
    ci <- if (n_boot > 0) q95(bs[ok, k]) else c(NA, NA)
    vr[[k]] <- obs[[k]]; vr[[paste0(k, "_lo")]] <- ci[1]; vr[[paste0(k, "_hi")]] <- ci[2]
  }
  vr <- c(vr, list(
    family_null = if (any(nok)) mean(nul[nok]) else NA, family_excess = if (any(nok)) obs[["family"]] - mean(nul[nok]) else NA,
    p_label = if (any(nok)) (1 + sum(nul[nok] >= obs[["family"]])) / (1 + sum(nok)) else NA, n_null = sum(nok),
    V_both = obs[["V_both"]], V_size = obs[["V_size"]], V_mmlu = obs[["V_mmlu"]], V_family = obs[["V_family"]],
    V_resid = obs[["V_resid"]], V_total = obs[["V_total"]],
    singular_a = sing[["a"]], singular_b = sing[["b"]], singular_c = sing[["c"]],
    n_boot = n_boot, frac_failed_boot = if (n_boot > 0) mean(!ok) else NA,
    frac_singular_boot = if (any(ok)) mean(bs[ok, "singular_a"] == 1) else NA,
    warnings = paste(unique(unlist(lapply(fits, `[[`, "warnings"))), collapse = "; "), note = note))
  var_rows[[m]] <- vr

  fit_of <- c(b_size = "b", b_size_ctl = "a", b_mmlu_ctl = "a", b_mmlu = "c")
  for (k in SLOPES) {
    ci <- if (n_boot > 0) q95(bs[ok, k]) else c(NA, NA)
    slope_rows[[paste(m, k)]] <- list(metric = m, term = k, fit = fit_of[[k]], model = model, estimate = sl[[k]],
      se = se[[k]], lo_wald = sl[[k]] - qnorm(0.975) * se[[k]], hi_wald = sl[[k]] + qnorm(0.975) * se[[k]],
      lo_famboot = ci[1], hi_famboot = ci[2], se_famboot = if (sum(ok) >= 20) sd(bs[ok, k]) else NA,
      singular = sing[[fit_of[[k]]]], n = nrow(d), n_clusters = G)
  }
  # Mundlak sensitivity: within-family size slope
  d$xbar_fam <- ave(d$xc, d$family)
  fm <- fit_one(d, as.formula(paste("value ~ xc + cc + xbar_fam +", RAND[[model]])))
  if (!is.null(fm$fit)) {
    b <- unname(fixef(fm$fit)["xc"]); s <- sqrt(vcov(fm$fit)["xc", "xc"])
    slope_rows[[paste(m, "mundlak")]] <- list(metric = m, term = "b_size_within_mundlak", fit = "a+mundlak",
      model = model, estimate = b, se = s, lo_wald = b - qnorm(0.975) * s, hi_wald = b + qnorm(0.975) * s,
      lo_famboot = NA, hi_famboot = NA, se_famboot = NA, singular = isSingular(fm$fit), n = nrow(d), n_clusters = G)
  }
}
if (!is.null(cl)) stopCluster(cl)

to_df <- function(lst) {
  cols <- unique(unlist(lapply(lst, names)))
  do.call(rbind, lapply(lst, function(r) {
    vals <- lapply(cols, function(k) if (is.null(r[[k]]) || length(r[[k]]) == 0) NA else r[[k]])
    names(vals) <- cols
    as.data.frame(vals, stringsAsFactors = FALSE)
  }))
}
write.csv(to_df(var_rows), var_out, row.names = FALSE)
write.csv(if (length(slope_rows)) to_df(slope_rows) else data.frame(metric = character(0)), slopes_out, row.names = FALSE)
cat(sprintf("mixed_capability: %d metrics -> %s, %s\n", length(var_rows), var_out, slopes_out))
