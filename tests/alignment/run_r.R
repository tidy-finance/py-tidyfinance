# Alignment check, step 2: run the same cases in R on the shared inputs.
#
# Run run_python.py first, then this script, then compare.py. Uses the local
# r-tidyfinance (not the installed package).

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
pkgload::load_all(r_path)

inputs <- file.path(base, "inputs")
results <- file.path(base, "results", "r")
dir.create(results, recursive = TRUE, showWarnings = FALSE)

panel <- nanoparquet::read_parquet(file.path(inputs, "panel.parquet"))
annual <- nanoparquet::read_parquet(file.path(inputs, "annual.parquet"))
panel_be <- nanoparquet::read_parquet(file.path(inputs, "panel_be.parquet"))

# Cases (keep in sync with run_python.py) -------------------------------------

bp_nyse_5 <- breakpoint_options(n_portfolios = 5, breakpoints_exchanges = "NYSE")
fm_data <- tidyr::drop_na(panel, ret_excess, size, bm)

cases <- list(
  uni_monthly = \() compute_portfolio_returns(
    panel,
    "size",
    "univariate",
    breakpoint_options_main = bp_nyse_5,
    quiet = TRUE
  ),
  biv_dep_monthly = \() compute_portfolio_returns(
    panel,
    c("bm", "size"),
    "bivariate-dependent",
    breakpoint_options_main = breakpoint_options(
      n_portfolios = 3,
      breakpoints_exchanges = "NYSE",
      breakpoints_min_size_threshold = 0.2
    ),
    breakpoint_options_secondary = breakpoint_options(n_portfolios = 2),
    quiet = TRUE
  ),
  biv_ind_annual = \() compute_portfolio_returns(
    panel,
    c("bm", "size"),
    "bivariate-independent",
    rebalancing_month = 7,
    breakpoint_options_main = breakpoint_options(n_portfolios = 3),
    breakpoint_options_secondary = breakpoint_options(n_portfolios = 2),
    quiet = TRUE
  ),
  ips_annual_formation = \() implement_portfolio_sort(
    panel,
    "bm",
    "univariate",
    rebalancing_month = 7,
    portfolio_sort_options = portfolio_sort_options(
      filter_options = filter_options(
        min_stock_price = 5,
        min_size_quantile = 0.2
      ),
      breakpoint_options_main = bp_nyse_5
    ),
    quiet = TRUE
  ),
  ips_annual_every_period = \() implement_portfolio_sort(
    panel,
    "bm",
    "univariate",
    rebalancing_month = 7,
    portfolio_sort_options = portfolio_sort_options(
      filter_options = filter_options(
        min_stock_price = 5,
        min_size_quantile = 0.2,
        timing = "every_period"
      ),
      breakpoint_options_main = bp_nyse_5
    ),
    quiet = TRUE
  ),
  staggered_momentum = \() compute_portfolio_returns(
    panel,
    "mom",
    "univariate",
    holding_period = 6,
    skip = 1,
    breakpoint_options_main = breakpoint_options(n_portfolios = 10),
    quiet = TRUE
  ),
  ips_staggered_screens = \() implement_portfolio_sort(
    panel,
    c("mom", "size"),
    "bivariate-dependent",
    holding_period = 3,
    portfolio_sort_options = portfolio_sort_options(
      filter_options = filter_options(min_stock_price = 5),
      breakpoint_options_main = breakpoint_options(n_portfolios = 3),
      breakpoint_options_secondary = breakpoint_options(n_portfolios = 2)
    ),
    quiet = TRUE
  ),
  join_lagged_ff = \() join_lagged_values(
    dplyr::select(panel, permno, date),
    annual,
    id_keys = "permno",
    ff_adjustment = TRUE
  ),
  join_lagged_window = \() join_lagged_values(
    dplyr::select(panel, permno, date),
    annual,
    id_keys = "permno",
    min_lag = lubridate::period(6, "months"),
    max_lag = lubridate::period(18, "months")
  ),
  add_lagged_window = \() add_lagged_columns(
    dplyr::select(panel, permno, date, size, bm),
    cols = c("size", "bm"),
    lag = lubridate::period(1, "months"),
    max_lag = lubridate::period(3, "months"),
    by = "permno",
    drop_na = TRUE
  ),
  add_lagged_ff = \() add_lagged_columns(
    panel_be,
    cols = "be",
    by = "permno",
    drop_na = TRUE,
    ff_adjustment = TRUE
  ),
  fama_macbeth_nw = \() estimate_fama_macbeth(
    fm_data,
    "ret_excess ~ size + bm"
  ),
  fama_macbeth_iid = \() estimate_fama_macbeth(
    fm_data,
    "ret_excess ~ size + bm",
    vcov = "iid"
  )
)

for (name in names(cases)) {
  result <- tryCatch(cases[[name]](), error = \(e) e)
  if (inherits(result, "error")) {
    cat(name, ": FAILED (", conditionMessage(result), ")\n", sep = "")
    next
  }
  nanoparquet::write_parquet(
    as.data.frame(result),
    file.path(results, paste0(name, ".parquet"))
  )
  cat(name, ": ", nrow(result), " rows\n", sep = "")
}
