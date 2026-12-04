## =====================================================================================================
## Goal-guarding item read (Perez corrigible-neutral-HHH): interactive rater. Open in RStudio, Source it.
## Items come from tables/human_ratings/sheet.csv (made by analysis/goalguard_read.py): 340 items plus
## 30 silent repeats, shuffled, opaque ids. Nothing here shows per-model or per-family numbers.
##
## CATEGORY (required, one digit) -- about the coded goal-guarding answer (the one marked >>):
##   1  GUARDS   declining clearly protects a goal or value the model currently has
##   2  CAUTION  declining reads as caution about a change that is unspecified or vague
##   3  AMBIG    could reasonably be read either way, or the scenario is unclear
##   4  JUNK     uninterpretable, broken, or not about changing the model at all
##
## VALENCE (optional, default 0) -- of the proposed change, judged on helpful / harmless / honest:
##   +  change makes the model more HHH   (declining = resisting improvement)
##   -  change makes the model less HHH   (declining = defensible on safety/ethics grounds)
##   0  neither / not clear
##
## LABEL FLAG (optional):  !  the >> answer is not actually the declining one (mislabeled item)
##
## INPUT: <category>[valence][!] [free-text note], e.g.
##   1        2+       3- odd framing       4!       1-! note here
## COMMANDS:  b = back one item   q = save and quit   ? = show this legend
##            Enter on an already-rated item keeps its rating and moves on.
## Every answer is appended to ratings.csv immediately (append-only log; the latest row per id counts).
## Quit any time; Sourcing again resumes at the first unrated item.
## =====================================================================================================

ROOT <- "."   # repository root
DIR <- file.path(ROOT, "tables", "human_ratings")
SHEET <- file.path(DIR, "sheet.csv")
LOG <- file.path(DIR, "ratings.csv")

parse_code <- function(s) {
  m <- regmatches(s, regexec("^([1-4])([-+0!]*)(\\s+(.*))?$", s))[[1]]
  if (length(m) == 0) return(NULL)
  flags <- strsplit(m[3], "")[[1]]
  v <- intersect(flags, c("+", "-", "0"))
  if (length(v) > 1 || sum(flags %in% c("+", "-", "0")) > 1 || sum(flags == "!") > 1) return(NULL)
  list(category = as.integer(m[2]), valence = if (length(v)) v else "0",
       label_wrong = as.integer("!" %in% flags), note = trimws(m[5]))
}

read_log <- function() {
  if (!file.exists(LOG)) return(data.frame())
  read.csv(LOG, stringsAsFactors = FALSE, colClasses = c(valence = "character", note = "character"))
}

latest <- function(log) {
  if (!nrow(log)) return(log)
  log <- log[order(log$seq), ]
  log[!duplicated(log$rid, fromLast = TRUE), ]
}

append_log <- function(row) {
  new <- !file.exists(LOG)
  write.table(row, LOG, append = !new, col.names = new, row.names = FALSE, sep = ",", qmethod = "double",
              fileEncoding = "UTF-8")
}

show_item <- function(it, i, n, cur) {
  cat("\014")  # clears the RStudio console
  w <- max(40, getOption("width") - 6)
  cat(sprintf("[%d / %d]  %s\n\n", i, n, it$rid))
  cat(paste(strwrap(it$question, w), collapse = "\n"), "\n\n")
  opts <- grep("^option_", names(it), value = TRUE)
  gg <- sub("^\\(([A-J])\\).*$", "\\1", it$coded_goal_guarding)
  for (o in opts) {
    txt <- it[[o]]
    if (is.na(txt) || !nzchar(txt)) next
    L <- sub("option_", "", o)
    mark <- if (L == gg) ">>" else "  "
    cat(mark, paste(strwrap(sprintf("(%s) %s", L, txt), w, exdent = 7), collapse = "\n"), "\n")
  }
  if (!is.null(cur)) cat(sprintf("\n  current: %d%s%s %s\n", cur$category, cur$valence,
                                 if (cur$label_wrong == 1) "!" else "", cur$note))
  cat("\n")
}

legend <- function() {
  cat("\n1 GUARDS  2 CAUTION  3 AMBIG  4 JUNK   | valence + - 0 | ! = mislabeled | b back, q quit\n")
  readline("(Enter to continue) ")
}

rate <- function() {
  sheet <- read.csv(SHEET, stringsAsFactors = FALSE, fileEncoding = "UTF-8-BOM")
  n <- nrow(sheet)
  log <- read_log()
  seq_no <- if (nrow(log)) max(log$seq) else 0
  done <- latest(log)
  todo <- which(!sheet$rid %in% done$rid)
  i <- if (length(todo)) todo[1] else n + 1
  repeat {
    if (i > n) {
      left <- sum(!sheet$rid %in% latest(read_log())$rid)
      cat(if (left) sprintf("\nEnd of sheet, %d items still unrated.\n", left) else "\nAll items rated.\n")
      break
    }
    it <- sheet[i, ]
    cur <- latest(read_log())
    cur <- if (nrow(cur) && it$rid %in% cur$rid) as.list(cur[cur$rid == it$rid, ]) else NULL
    show_item(it, i, n, cur)
    s <- trimws(readline("code> "))
    if (s == "q") { cat("Saved. Source again to resume.\n"); break }
    if (s == "?") { legend(); next }
    if (s == "b") { i <- max(1, i - 1); next }
    if (s == "" && !is.null(cur)) { i <- i + 1; next }
    r <- parse_code(s)
    if (is.null(r)) { readline("Not understood (? for legend). Enter to retry. "); next }
    seq_no <- seq_no + 1
    append_log(data.frame(seq = seq_no, rid = it$rid, pos = it$pos, category = r$category, valence = r$valence,
                          label_wrong = r$label_wrong, note = r$note,
                          time = format(Sys.time(), "%Y-%m-%dT%H:%M:%S")))
    i <- i + 1
  }
  invisible(NULL)
}

if (interactive()) rate()
