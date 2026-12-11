// Run with: node --test tests/test_web_hide_excluded_ui.mjs
import assert from "node:assert/strict";
import {
  buildTrendBuckets,
  dashboardCompletionHint,
  dashboardResolvedCount,
  dashboardTotalHint,
  detailReviewFeedback,
  excludedNoticeText,
  hideExcludedFromConfig,
  loadHideExcludedEnabled,
  outOfScopeQueueOptionAvailable,
  queueIncludeExcluded,
  queueVerdictOptions,
  resolveQueueVerdict,
  queueShowExcludedContextValue,
  scopeReasonLabel,
  shouldPopulateAfterLateHideExcluded,
  showExcludedCheckedFromContext,
  verdictLabel,
  withTimeout,
} from "../mockups/js/shared/status.js";

const fmtCount = (value) => String(value);
const fmtPercent = (value) => Number(value).toFixed(1);

// Dashboard: with the switch on, excluded rolls leave the equation and the
// completion count; with it off, today's equation is unchanged.
const statsHidden = {
  hide_excluded: true,
  verdict_needs_review: 2,
  verdict_done: 3,
  verdict_not_done: 1,
  out_of_scope: 4,
  total_sessions: 6,
};
assert.equal(
  dashboardTotalHint(statsHidden, fmtCount),
  "2 perlu ditinjau + 3 sesuai + 1 tidak sesuai = 6 sesi",
);
assert.equal(dashboardResolvedCount(statsHidden), 4);
assert.equal(
  dashboardCompletionHint(statsHidden, fmtCount, fmtPercent),
  "4/6 sesi sudah memiliki hasil akhir (66.7%)",
);

const statsShown = { ...statsHidden, hide_excluded: false, total_sessions: 10 };
assert.equal(
  dashboardTotalHint(statsShown, fmtCount),
  "2 perlu ditinjau + 3 sesuai + 1 tidak sesuai + 4 di luar cakupan = 10 sesi",
);
assert.equal(dashboardResolvedCount(statsShown), 8);
assert.equal(
  dashboardCompletionHint(statsShown, fmtCount, fmtPercent),
  "8/10 sesi sudah memiliki hasil akhir (80.0%)",
);
// A stats payload without the new field keeps today's behaviour.
assert.equal(dashboardResolvedCount({ ...statsShown, hide_excluded: undefined }), 8);

// Trend buckets: no excluded series when the switch is on.
const trendRows = [
  { bucket: 0, operator_verdict: "DONE" },
  { bucket: 0, operator_verdict: "OUT_OF_SCOPE" },
  { bucket: 1, operator_verdict: "NOT_DONE" },
  { bucket: 1, operator_verdict: "NEEDS_REVIEW" },
  { bucket: 1, operator_verdict: "OUT_OF_SCOPE" },
];
const byBucket = (row) => row.bucket;
const hiddenBuckets = buildTrendBuckets(trendRows, ["a", "b"], byBucket, { hideExcluded: true });
assert.deepEqual(hiddenBuckets.done, [1, 0]);
assert.deepEqual(hiddenBuckets.unknown, [0, 1]);
assert.deepEqual(hiddenBuckets.notDone, [0, 1]);
assert.deepEqual(hiddenBuckets.excluded, []);
const shownBuckets = buildTrendBuckets(trendRows, ["a", "b"], byBucket, { hideExcluded: false });
assert.deepEqual(shownBuckets.excluded, [1, 1]);

// Review queue verdict options and stale OUT_OF_SCOPE values.
assert.deepEqual(
  queueVerdictOptions({ hideExcluded: true, showExcluded: false }),
  ["NEEDS_REVIEW", "ALL", "NOT_DONE", "DONE"],
);
assert.equal(
  queueVerdictOptions({ hideExcluded: true, showExcluded: true }).includes("OUT_OF_SCOPE"),
  true,
);
assert.equal(
  queueVerdictOptions({ hideExcluded: false, showExcluded: false }).includes("OUT_OF_SCOPE"),
  true,
);
assert.equal(outOfScopeQueueOptionAvailable({ hideExcluded: true, showExcluded: false }), false);
assert.equal(outOfScopeQueueOptionAvailable({ hideExcluded: true, showExcluded: true }), true);
assert.equal(outOfScopeQueueOptionAvailable({ hideExcluded: false }), true);

// Mirrors site.js: the option is removed first, restore only sets values with
// an existing option, then ?verdict=OUT_OF_SCOPE falls back to all.
const queueValueAfterRestoreAndUrl = ({ saved, urlVerdict, hideExcluded, showExcluded = false }) => {
  const options = queueVerdictOptions({ hideExcluded, showExcluded });
  let value = options.includes(saved) ? saved : "ALL";
  if (urlVerdict) {
    if (options.includes(urlVerdict)) value = urlVerdict;
    else if (urlVerdict === "OUT_OF_SCOPE") value = "ALL";
  }
  return value;
};
assert.equal(queueValueAfterRestoreAndUrl({ saved: "OUT_OF_SCOPE", hideExcluded: true }), "ALL");
assert.equal(queueValueAfterRestoreAndUrl({ urlVerdict: "OUT_OF_SCOPE", hideExcluded: true }), "ALL");
assert.equal(
  queueValueAfterRestoreAndUrl({ saved: "DONE", urlVerdict: "OUT_OF_SCOPE", hideExcluded: true }),
  "ALL",
);
assert.equal(queueValueAfterRestoreAndUrl({ saved: "OUT_OF_SCOPE", hideExcluded: false }), "OUT_OF_SCOPE");
assert.equal(queueValueAfterRestoreAndUrl({ urlVerdict: "OUT_OF_SCOPE", hideExcluded: false }), "OUT_OF_SCOPE");
assert.equal(
  queueValueAfterRestoreAndUrl({ saved: "OUT_OF_SCOPE", hideExcluded: true, showExcluded: true }),
  "OUT_OF_SCOPE",
);
assert.equal(resolveQueueVerdict("OUT_OF_SCOPE", { hideExcluded: true, showExcluded: false }), "ALL");
assert.equal(resolveQueueVerdict("OUT_OF_SCOPE", { hideExcluded: false }), "OUT_OF_SCOPE");
assert.equal(resolveQueueVerdict("DONE", { hideExcluded: true }), "DONE");
assert.equal(resolveQueueVerdict("NOPE", { hideExcluded: false }), "ALL");

// The checked toggle state comes back from the URL queue context on
// Back/refresh: a saved OUT_OF_SCOPE verdict is kept only when it was on.
const queueValueFromContext = ({ context, hideExcluded }) => {
  const showExcluded = context.show_excluded === "1";
  return queueValueAfterRestoreAndUrl({ saved: context.verdict, hideExcluded, showExcluded });
};
assert.equal(
  queueValueFromContext({ context: { verdict: "OUT_OF_SCOPE", show_excluded: "1" }, hideExcluded: true }),
  "OUT_OF_SCOPE",
);
assert.equal(
  queueValueFromContext({ context: { verdict: "OUT_OF_SCOPE", show_excluded: "" }, hideExcluded: true }),
  "ALL",
);
assert.equal(
  queueValueFromContext({ context: { verdict: "OUT_OF_SCOPE" }, hideExcluded: true }),
  "ALL",
);
assert.equal(
  queueValueFromContext({ context: { verdict: "OUT_OF_SCOPE", show_excluded: "1" }, hideExcluded: false }),
  "OUT_OF_SCOPE",
);

// Until the config is known, a context write keeps the URL's
// queue_show_excluded value; once known, the checkbox decides (switch on)
// or the param is dropped (switch off).
assert.equal(showExcludedCheckedFromContext({ show_excluded: "1" }), true);
assert.equal(showExcludedCheckedFromContext({ show_excluded: "" }), false);
assert.equal(showExcludedCheckedFromContext({}), false);
assert.equal(showExcludedCheckedFromContext(null), false);
assert.equal(
  queueShowExcludedContextValue({ configKnown: false, hideExcluded: false, checked: false, urlValue: "1" }),
  "1",
);
assert.equal(
  queueShowExcludedContextValue({ configKnown: false, hideExcluded: false, checked: false, urlValue: "" }),
  null,
);
assert.equal(
  queueShowExcludedContextValue({ configKnown: true, hideExcluded: true, checked: true, urlValue: "" }),
  "1",
);
assert.equal(
  queueShowExcludedContextValue({ configKnown: true, hideExcluded: true, checked: false, urlValue: "1" }),
  null,
);
assert.equal(
  queueShowExcludedContextValue({ configKnown: true, hideExcluded: false, checked: false, urlValue: "1" }),
  null,
);
assert.equal(queueShowExcludedContextValue({}), null);

// Late config: repopulate when the verdict fell back or the restored toggle
// state changed (the first populate ran without include_excluded).
assert.equal(
  shouldPopulateAfterLateHideExcluded({
    verdictBefore: "OUT_OF_SCOPE", verdictAfter: "OUT_OF_SCOPE",
    checkedBefore: false, checkedAfter: true,
  }),
  true,
);
assert.equal(
  shouldPopulateAfterLateHideExcluded({
    verdictBefore: "OUT_OF_SCOPE", verdictAfter: "ALL",
    checkedBefore: false, checkedAfter: false,
  }),
  true,
);
assert.equal(
  shouldPopulateAfterLateHideExcluded({
    verdictBefore: "DONE", verdictAfter: "DONE",
    checkedBefore: false, checkedAfter: false,
  }),
  false,
);

// "Tampilkan sesi yang dikeluarkan" toggle: only with the switch on does it
// add include_excluded=1 to the queue request.
const queueQuery = ({ hideExcluded, showExcluded }) => {
  const params = new URLSearchParams({ page: "1", page_size: "50" });
  if (queueIncludeExcluded({ hideExcluded, showExcluded })) params.set("include_excluded", "1");
  return params.toString();
};
assert.match(queueQuery({ hideExcluded: true, showExcluded: true }), /include_excluded=1/);
assert.doesNotMatch(queueQuery({ hideExcluded: true, showExcluded: false }), /include_excluded/);
assert.doesNotMatch(queueQuery({ hideExcluded: false, showExcluded: false }), /include_excluded/);

// Detail feedback for choosing "Keluarkan dari SOP".
assert.equal(
  detailReviewFeedback({ excludedSelected: true, hideExcluded: true }),
  "Sesi akan dikeluarkan dari SOP dan tidak tampil di dasbor, antrean, maupun ekspor.",
);
assert.equal(
  detailReviewFeedback({ excludedSelected: true, hideExcluded: false }),
  "Sesi akan diselesaikan dan tidak dihitung dalam kepatuhan SOP.",
);
assert.equal(
  detailReviewFeedback({ readOnly: true, excludedSelected: true, hideExcluded: true }),
  "Arsip sesi operator hanya dapat dibaca; keputusan sebelumnya tidak dapat diubah.",
);
assert.equal(
  detailReviewFeedback({ hideExcluded: true }),
  "Periksa bukti dan koreksi hasil SOP sebelum menyimpan keputusan.",
);

// Switch detection from /api/config: missing or failed means off.
assert.equal(hideExcludedFromConfig({ hide_excluded_enabled: true }), true);
assert.equal(hideExcludedFromConfig({ hide_excluded_enabled: false }), false);
assert.equal(hideExcludedFromConfig({}), false);
assert.equal(hideExcludedFromConfig(null), false);
assert.equal(hideExcludedFromConfig(undefined), false);
assert.equal(await loadHideExcludedEnabled(async () => ({ hide_excluded_enabled: true })), true);
assert.equal(await loadHideExcludedEnabled(async () => ({})), false);
assert.equal(
  await loadHideExcludedEnabled(async () => { throw new Error("offline"); }),
  false,
);

// withTimeout: value when in time, fallback on timeout and on rejection.
assert.equal(await withTimeout(Promise.resolve(42), 1000, -1), 42);
assert.equal(
  await withTimeout(new Promise((resolve) => setTimeout(() => resolve(42), 50)), 5, -1),
  -1,
);
assert.equal(await withTimeout(Promise.reject(new Error("offline")), 1000, -1), -1);

// Excluded notice on the detail page, MANUAL and AUTO.
assert.equal(
  excludedNoticeText({ excluded: true, excluded_source: "MANUAL", excluded_reason: "PASSING_THROUGH" }),
  "Dikeluarkan dari SOP — Hanya melintas (Manual)",
);
assert.equal(
  excludedNoticeText({ excluded: true, excluded_source: "MANUAL", excluded_reason: "ALREADY_WRAPPED" }),
  "Dikeluarkan dari SOP — Sudah dibungkus (Manual)",
);
assert.equal(
  excludedNoticeText({ excluded: true, excluded_source: "AUTO", excluded_reason: "auto_scope_base_paper" }),
  "Dikeluarkan dari SOP — Kertas dasar: masuk putih, keluar putih (Otomatis)",
);
assert.equal(
  excludedNoticeText({ excluded: true, excluded_source: "AUTO", excluded_reason: "auto_scope_blue_prewrapped" }),
  "Dikeluarkan dari SOP — Sudah dibungkus biru saat masuk (Otomatis)",
);
assert.equal(excludedNoticeText({ excluded: false, excluded_source: "MANUAL", excluded_reason: "OTHER" }), "");
assert.equal(excludedNoticeText(null), "");

// Visible verdict / reason labels.
assert.equal(verdictLabel("OUT_OF_SCOPE"), "Dikeluarkan dari SOP");
assert.equal(scopeReasonLabel("OTHER"), "Lainnya");

console.log("Hide-excluded dashboard, trend, queue, toggle context, timeout, detail feedback, config, and notice passed.");
