# Signature check, R side: write the arguments and defaults of every
# exported function to signatures/r.csv.
#
# Run signatures_python.py and this script (in any order), then
# compare_signatures.py. Uses the local r-tidyfinance.

# The folder of this script, whether it is run with Rscript or source().
script_dir <- function() {
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  if (length(file_arg) > 0) {
    return(dirname(normalizePath(sub("^--file=", "", file_arg))))
  }
  dirname(normalizePath(sys.frame(1)$ofile))
}

base <- script_dir()
# The r-tidyfinance repository: R_TIDYFINANCE_PATH, or by default a folder
# r-tidyfinance next to py-tidyfinance.
r_path <- Sys.getenv(
  "R_TIDYFINANCE_PATH",
  unset = file.path(base, "..", "..", "..", "r-tidyfinance")
)
pkgload::load_all(r_path, quiet = TRUE)

out_dir <- file.path(base, "signatures")
dir.create(out_dir, showWarnings = FALSE)

ns <- asNamespace("tidyfinance")
exports <- sort(getNamespaceExports("tidyfinance"))

rows <- list()
for (name in exports) {
  fn <- get(name, envir = ns)
  if (!is.function(fn)) {
    next
  }
  args <- formals(fn)
  if (length(args) == 0) {
    rows[[length(rows) + 1]] <- data.frame(
      `function` = name,
      position = NA_integer_,
      argument = NA_character_,
      has_default = NA,
      default = NA_character_,
      check.names = FALSE
    )
    next
  }
  for (i in seq_along(args)) {
    # A required argument has the empty symbol as its default, which
    # must not be assigned to a variable, so it is checked in place.
    no_default <- identical(args[[i]], quote(expr = ))
    rows[[length(rows) + 1]] <- data.frame(
      `function` = name,
      position = i,
      argument = names(args)[i],
      has_default = !no_default,
      default = if (no_default) {
        NA_character_
      } else {
        paste(deparse(args[[i]], width.cutoff = 500L), collapse = " ")
      },
      check.names = FALSE
    )
  }
}

signatures <- do.call(rbind, rows)
utils::write.csv(
  signatures,
  file.path(out_dir, "r.csv"),
  row.names = FALSE,
  na = ""
)
cat(
  "Wrote", length(unique(signatures[["function"]])), "functions to",
  file.path(out_dir, "r.csv"), "\n"
)
