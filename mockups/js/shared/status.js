// SOP and alert status interpretation shared by the review pages.
// These helpers accept data and return values without fetching or updating the DOM.

export const displayStepStatus = (raw) => {
  const status = String(raw || "").toUpperCase();
  if (status === "DONE") return "Sudah dilakukan";
  if (status === "NOT_DONE") return "Belum dilakukan";
  if (status === "UNKNOWN") return "Bukti belum cukup";
  return "-";
};

export const pillClassForStepStatus = (raw) => {
  const v = String(raw || "").toUpperCase();
  if (v === "DONE") return "yes";
  if (v === "NOT_DONE") return "no";
  if (v === "UNKNOWN") return "dir-b";
  return "";
};

export const operatorVerdict = (row) => {
  const fromApi = String((row && row.operator_verdict) || "").toUpperCase();
  if (["DONE", "NOT_DONE", "NEEDS_REVIEW", "OUT_OF_SCOPE"].includes(fromApi)) return fromApi;
  const review = String((row && row.review_status) || "PENDING").toUpperCase();
  const final = sopStatusValue(row, "final");
  if (review === "OUT_OF_SCOPE") return "OUT_OF_SCOPE";
  if (review === "QUALIFIED" && final === "DONE") return "DONE";
  if (review === "NOT_QUALIFIED" && final === "NOT_DONE") return "NOT_DONE";
  return "NEEDS_REVIEW";
};

export const scopeReasonLabel = (reason) => ({ PASSING_THROUGH: "Hanya melintas", ALREADY_WRAPPED: "Sudah dibungkus", OTHER: "Lainnya" }[reason] || "");

// Automatic scope decisions from the roll's entry/exit colour (SOP_AUTO_SCOPE).
export const autoScopeReasonLabel = (reason) => ({
  auto_scope_base_paper: "Kertas dasar: masuk putih, keluar putih",
  auto_scope_blue_prewrapped: "Sudah dibungkus biru saat masuk",
  auto_scope_unwrapped_needs_review: "Masuk sudah dibungkus, keluar putih",
}[String(reason || "")] || "");

export const reviewSourceText = (row) => {
  const label = reviewSourceLabel(row && row.review_source);
  const reason = autoScopeReasonLabel(row && row.auto_review_reason);
  return reason ? `${label} · ${reason}` : label;
};

export const verdictLabel = (verdict) => {
  if (verdict === "OUT_OF_SCOPE") return "Dikeluarkan dari SOP";
  if (verdict === "DONE") return "Sesuai SOP";
  if (verdict === "NOT_DONE") return "Tidak sesuai SOP";
  return "Perlu ditinjau";
};

export const verdictClass = (verdict) => {
  if (verdict === "OUT_OF_SCOPE") return "excluded";
  if (verdict === "DONE") return "yes";
  if (verdict === "NOT_DONE") return "no";
  return "pending";
};

export const reviewSourceLabel = (raw) => {
  const source = String(raw || "PENDING").toUpperCase();
  if (source === "AUTO") return "Otomatis";
  if (source === "MANUAL") return "Ditinjau petugas";
  return "Menunggu tinjauan";
};

export const pillClassForReviewStatus = (raw) => {
  const v = String(raw || "PENDING").toUpperCase();
  if (v === "OUT_OF_SCOPE") return "excluded";
  if (v === "QUALIFIED") return "yes";
  if (v === "NOT_QUALIFIED") return "no";
  return "pending";
};

export const displayAlertStatus = (raw) => {
  const v = String(raw || "PENDING").toUpperCase();
  if (v === "CONFIRMED") return "CONFIRMED";
  if (v === "DISMISSED") return "DISMISSED";
  return "PENDING";
};

export const pillClassForAlertStatus = (raw) => {
  const v = String(raw || "PENDING").toUpperCase();
  if (v === "CONFIRMED") return "yes";
  if (v === "DISMISSED") return "no";
  return "pending";
};

export const structuredSop = (row) => {
  const sop = row && row.sop && typeof row.sop === "object" ? row.sop : null;
  return sop && sop.profile ? sop : null;
};

export const sopScope = (row, scope) => {
  const sop = structuredSop(row);
  const data = sop && sop[scope] && typeof sop[scope] === "object" ? sop[scope] : null;
  return data || {};
};

export const sopStatusValue = (row, scope) => {
  const data = sopScope(row, scope);
  const fallback =
    scope === "final"
      ? row && (row.final_sop || row.final_helmet || row.machine_sop || row.machine_helmet)
      : row && (row.machine_sop || row.machine_helmet);
  return String(data.status || fallback || "UNKNOWN").toUpperCase();
};

export const dashboardTrendStatus = (row) => {
  return operatorVerdict(row);
};

export const rollOverallDisplay = (raw) => {
  const v = String(raw || "UNKNOWN").toUpperCase();
  if (v === "SESUAI SOP") return "Sesuai SOP";
  if (v === "TIDAK SESUAI SOP") return "Tidak sesuai SOP";
  return "Bukti belum cukup";
};

const queueStepSummary = (row) => {
  const sop = structuredSop(row);
  if (!sop || sop.profile !== "roll_sop_v1") return "";
  const steps = sopScope(row, "final");
  return [
    `Cleaning: ${String(steps.cleaned || "UNKNOWN").toUpperCase()}`,
    `Labeling: ${String(steps.labeled || "UNKNOWN").toUpperCase()}`,
  ].join(" · ");
};

export const queueDecision = (row) => {
  const review = String((row && row.review_status) || "PENDING").toUpperCase();
  const verdict = operatorVerdict(row);
  return {
    label: verdictLabel(verdict),
    className: verdictClass(verdict),
    steps: queueStepSummary(row),
    meta:
      verdict === "OUT_OF_SCOPE" ? scopeReasonLabel(row.scope_reason) || autoScopeReasonLabel(row.auto_review_reason) :
      autoScopeReasonLabel(row.auto_review_reason) ? autoScopeReasonLabel(row.auto_review_reason) :
      verdict === "NEEDS_REVIEW" && review !== "PENDING"
        ? "Keputusan review dan hasil SOP berbeda; periksa detail"
        : "",
  };
};

// SOP_HIDE_EXCLUDED switch (W3). A missing/failed config means the switch is off.
export const hideExcludedFromStats = (stats) => Boolean(stats && stats.hide_excluded === true);

export const hideExcludedFromConfig = (config) => Boolean(config && config.hide_excluded_enabled === true);

export const loadHideExcludedEnabled = async (fetchConfig) => {
  try {
    return hideExcludedFromConfig(await fetchConfig());
  } catch {
    return false;
  }
};

// Resolve with the promise value, or with fallback on timeout or rejection.
export const withTimeout = async (promise, ms, fallback) => {
  let timer;
  try {
    return await Promise.race([
      Promise.resolve(promise),
      new Promise((resolve) => { timer = setTimeout(() => resolve(fallback), ms); }),
    ]);
  } catch {
    return fallback;
  } finally {
    if (timer !== undefined) clearTimeout(timer);
  }
};

export const dashboardResolvedCount = (stats) => {
  const done = Number((stats && stats.verdict_done) || 0);
  const notDone = Number((stats && stats.verdict_not_done) || 0);
  if (hideExcludedFromStats(stats)) return done + notDone;
  return done + notDone + Number((stats && stats.out_of_scope) || 0);
};

export const dashboardCompletionPct = (stats) => {
  const total = Number((stats && stats.total_sessions) || 0);
  if (stats && stats.review_completion_pct != null && Number.isFinite(Number(stats.review_completion_pct))) {
    return Number(stats.review_completion_pct);
  }
  return total > 0 ? 100 * dashboardResolvedCount(stats) / total : 0;
};

export const dashboardTotalHint = (stats, formatCount = (value) => String(value)) => {
  const fmt = (key) => formatCount(Number((stats && stats[key]) ?? 0));
  if (hideExcludedFromStats(stats)) {
    return `${fmt("verdict_needs_review")} perlu ditinjau + ${fmt("verdict_done")} sesuai + ${fmt("verdict_not_done")} tidak sesuai = ${fmt("total_sessions")} sesi`;
  }
  return `${fmt("verdict_needs_review")} perlu ditinjau + ${fmt("verdict_done")} sesuai + ${fmt("verdict_not_done")} tidak sesuai + ${fmt("out_of_scope")} di luar cakupan = ${fmt("total_sessions")} sesi`;
};

export const dashboardCompletionHint = (stats, formatCount = (value) => String(value), formatPercent = (value) => String(value)) => {
  const total = Number((stats && stats.total_sessions) || 0);
  if (!(total > 0)) return "Belum ada sesi";
  return `${formatCount(dashboardResolvedCount(stats))}/${formatCount(total)} sesi sudah memiliki hasil akhir (${formatPercent(dashboardCompletionPct(stats))}%)`;
};

// Trend buckets. indexForRow(row) returns the bucket index or -1/null when the
// row cannot be plotted. With the switch on the excluded series is empty.
export const buildTrendBuckets = (sessions, labels, indexForRow, { hideExcluded = false } = {}) => {
  const count = Array.isArray(labels) ? labels.length : 0;
  const done = Array(count).fill(0);
  const unknown = Array(count).fill(0);
  const notDone = Array(count).fill(0);
  const excluded = hideExcluded ? [] : Array(count).fill(0);
  (Array.isArray(sessions) ? sessions : []).forEach((row) => {
    const idx = typeof indexForRow === "function" ? indexForRow(row) : -1;
    if (idx == null || idx < 0 || idx >= count) return;
    const status = dashboardTrendStatus(row);
    if (status === "DONE") done[idx] += 1;
    else if (status === "NOT_DONE") notDone[idx] += 1;
    else if (status === "NEEDS_REVIEW") unknown[idx] += 1;
    else if (status === "OUT_OF_SCOPE" && !hideExcluded) excluded[idx] += 1;
  });
  return { done, unknown, notDone, excluded };
};

// Review queue verdict filter (W3). The OUT_OF_SCOPE option is only offered
// when the switch is off, or when the switch is on and "show excluded" is on.
export const QUEUE_VERDICT_VALUES = ["NEEDS_REVIEW", "ALL", "NOT_DONE", "DONE", "OUT_OF_SCOPE"];

export const outOfScopeQueueOptionAvailable = ({ hideExcluded = false, showExcluded = false } = {}) =>
  !hideExcluded || Boolean(showExcluded);

export const queueVerdictOptions = ({ hideExcluded = false, showExcluded = false } = {}) =>
  QUEUE_VERDICT_VALUES.filter((value) => value !== "OUT_OF_SCOPE" || outOfScopeQueueOptionAvailable({ hideExcluded, showExcluded }));

export const resolveQueueVerdict = (requested, options = {}) =>
  queueVerdictOptions(options).includes(requested) ? requested : "ALL";

export const queueIncludeExcluded = ({ hideExcluded = false, showExcluded = false } = {}) =>
  Boolean(hideExcluded && showExcluded);

// Whether the saved queue context had the show-excluded toggle on.
export const showExcludedCheckedFromContext = (context) =>
  Boolean(context && context.show_excluded === "1");

// Value to write back as queue_show_excluded. Until the config is known, keep
// the URL's current value instead of dropping it; once known, the checkbox
// (with the switch on) decides, and the switch-off case drops the param.
// Returns null when the param should be omitted from the URL.
export const queueShowExcludedContextValue = ({ configKnown = false, hideExcluded = false, checked = false, urlValue = "" } = {}) => {
  if (!configKnown) return urlValue || null;
  if (hideExcluded && checked) return "1";
  return null;
};

// After a late config switches hide-excluded on, the list must be refreshed
// when either the verdict fell back or the toggle state changed (the first
// populate may have run without include_excluded).
export const shouldPopulateAfterLateHideExcluded = ({ verdictBefore = "", verdictAfter = "", checkedBefore = false, checkedAfter = false } = {}) =>
  verdictBefore !== verdictAfter || Boolean(checkedBefore) !== Boolean(checkedAfter);

// Session detail (W3).
export const detailReviewFeedback = ({ readOnly = false, excludedSelected = false, hideExcluded = false } = {}) => {
  if (readOnly) return "Arsip sesi operator hanya dapat dibaca; keputusan sebelumnya tidak dapat diubah.";
  if (excludedSelected) {
    return hideExcluded
      ? "Sesi akan dikeluarkan dari SOP dan tidak tampil di dasbor, antrean, maupun ekspor."
      : "Sesi akan diselesaikan dan tidak dihitung dalam kepatuhan SOP.";
  }
  return "Periksa bukti dan koreksi hasil SOP sebelum menyimpan keputusan.";
};

export const excludedNoticeText = (payload) => {
  if (!payload || payload.excluded !== true) return "";
  const source = String(payload.excluded_source || "").toUpperCase();
  const reason = source === "AUTO"
    ? autoScopeReasonLabel(payload.excluded_reason)
    : source === "MANUAL"
      ? scopeReasonLabel(payload.excluded_reason)
      : autoScopeReasonLabel(payload.excluded_reason) || scopeReasonLabel(payload.excluded_reason);
  const sourceLabel = source === "AUTO" ? "Otomatis" : source === "MANUAL" ? "Manual" : "";
  if (reason && sourceLabel) return `Dikeluarkan dari SOP — ${reason} (${sourceLabel})`;
  if (reason) return `Dikeluarkan dari SOP — ${reason}`;
  if (sourceLabel) return `Dikeluarkan dari SOP (${sourceLabel})`;
  return "Dikeluarkan dari SOP";
};
