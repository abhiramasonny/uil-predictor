const DEFAULT_PREDICTIONS = "../data/processed/regional_predictions_2026.json";

const params = new URLSearchParams(window.location.search);
const predictionPath = params.get("pred") || DEFAULT_PREDICTIONS;

const state = {
  predictionRows: [],
  predictionEvents: [],
  predictionMetadata: null,
};

function formatPct(value) {
  if (value == null || Number.isNaN(value)) {
    return "-";
  }
  return `${(value * 100).toFixed(1)}%`;
}

function formatNum(value, decimals = 2) {
  if (value == null || Number.isNaN(value)) {
    return "-";
  }
  return Number(value).toFixed(decimals);
}

function byId(id) {
  return document.getElementById(id);
}

function valueOf(id, fallback = "") {
  const el = byId(id);
  return el ? el.value : fallback;
}

function eventRowKey(row) {
  return `${row.event_type}|${row.subject}|${row.conference}|${row.region}`;
}

function expectedPlaceSort(a, b) {
  const aPlace = Number(a.expected_place ?? Number.POSITIVE_INFINITY);
  const bPlace = Number(b.expected_place ?? Number.POSITIVE_INFINITY);
  if (aPlace !== bPlace) return aPlace - bPlace;

  const aWin = Number(a.win_probability ?? 0);
  const bWin = Number(b.win_probability ?? 0);
  if (aWin !== bWin) return bWin - aWin;

  const aScore = Number(a.district_score ?? Number.NEGATIVE_INFINITY);
  const bScore = Number(b.district_score ?? Number.NEGATIVE_INFINITY);
  return bScore - aScore;
}

function rankRowsByExpectedPlace(rows) {
  const grouped = new Map();
  for (const row of rows) {
    const key = eventRowKey(row);
    if (!grouped.has(key)) grouped.set(key, []);
    grouped.get(key).push(row);
  }

  for (const eventRows of grouped.values()) {
    eventRows.sort(expectedPlaceSort);
    eventRows.forEach((row, idx) => {
      row.expected_rank = idx + 1;
    });
  }
}

function flattenPredictions(payload) {
  const rows = [];
  const events = [];

  const ingest = (eventType, eventList) => {
    for (const event of eventList || []) {
      const eventMeta = {
        event_type: eventType,
        subject: event.subject,
        conference: event.conference,
        region: event.region,
        field_size: event.field_size,
      };
      events.push(eventMeta);

      for (const pred of event.predictions || []) {
        rows.push({
          ...eventMeta,
          model_rank: pred.predicted_rank,
          expected_rank: null,
          display_name: pred.name || pred.school || "",
          name: pred.name || "",
          school: pred.school || "",
          win_probability: pred.win_probability,
          top3_probability: pred.top3_probability,
          expected_place: pred.expected_place,
          district_score: pred.district_score_2026,
          district_z: pred.district_z_2026,
          history_count: pred.history_count,
        });
      }
    }
  };

  ingest("individuals", payload.individual_events);
  ingest("teams", payload.team_events);

  rankRowsByExpectedPlace(rows);

  return { rows, events };
}

function uniqueSorted(values, numeric = false) {
  const uniq = [
    ...new Set(values.filter((v) => v !== undefined && v !== null && v !== "")),
  ];
  if (numeric) {
    return uniq.sort((a, b) => Number(a) - Number(b));
  }
  return uniq.sort((a, b) => String(a).localeCompare(String(b)));
}

function fillSelect(selectId, values, allLabel = "All") {
  const sel = byId(selectId);
  sel.innerHTML = "";
  const allOpt = document.createElement("option");
  allOpt.value = "";
  allOpt.textContent = allLabel;
  sel.appendChild(allOpt);
  for (const value of values) {
    const opt = document.createElement("option");
    opt.value = String(value);
    opt.textContent = String(value);
    sel.appendChild(opt);
  }
}

function computePredictionRows() {
  const type = valueOf("eventTypeFilter", "");
  const subject = valueOf("subjectFilter", "");
  const conference = valueOf("conferenceFilter", "");
  const region = valueOf("regionFilter", "");
  const query = valueOf("searchFilter", "").trim().toLowerCase();
  const maxRank = Number(valueOf("maxRankFilter", "10") || 10);

  return state.predictionRows.filter((row) => {
    if (type && row.event_type !== type) return false;
    if (subject && row.subject !== subject) return false;
    if (conference && String(row.conference) !== String(conference))
      return false;
    if (region && String(row.region) !== String(region)) return false;
    if ((row.expected_rank ?? Number.POSITIVE_INFINITY) > maxRank) return false;
    if (query) {
      const hay =
        `${row.display_name} ${row.school} ${row.subject}`.toLowerCase();
      if (!hay.includes(query)) return false;
    }
    return true;
  });
}

function renderPredictionSummary(rows) {
  const eventKeys = new Set(rows.map(eventRowKey));
  const winners = rows.filter((row) => row.expected_rank === 1);
  const avgWinnerConfidence = winners.length
    ? winners.reduce((sum, row) => sum + Number(row.win_probability || 0), 0) /
      winners.length
    : null;

  const summary = byId("predictionSummary");
  summary.innerHTML = "";

  const cards = [
    ["Rows Shown", rows.length],
    ["Events Shown", eventKeys.size],
    ["Avg Winner Confidence", formatPct(avgWinnerConfidence)],
    ["Prediction Year", state.predictionMetadata?.target_year || "-"],
  ];

  for (const [label, value] of cards) {
    const card = document.createElement("div");
    card.className = "card";
    card.innerHTML = `<p>${label}</p><strong>${value}</strong>`;
    summary.appendChild(card);
  }
}

function renderPredictionsTable(rows) {
  const body = byId("predictionsBody");
  body.innerHTML = "";

  const sorted = [...rows].sort((a, b) => {
    if (a.event_type !== b.event_type)
      return a.event_type.localeCompare(b.event_type);
    if (a.subject !== b.subject) return a.subject.localeCompare(b.subject);
    if (a.conference !== b.conference) return a.conference - b.conference;
    if (a.region !== b.region) return a.region - b.region;
    return expectedPlaceSort(a, b);
  });

  for (const row of sorted) {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${row.event_type}</td>
      <td>${row.subject}</td>
      <td>${row.conference}</td>
      <td>${row.region}</td>
      <td>${row.expected_rank ?? "-"}</td>
      <td>${row.display_name || "-"}</td>
      <td>${row.school || "-"}</td>
      <td>${formatPct(row.win_probability)}</td>
      <td>${formatPct(row.top3_probability)}</td>
      <td>${formatNum(row.expected_place, 2)}</td>
      <td>${formatNum(row.district_score, 1)}</td>
    `;
    body.appendChild(tr);
  }
}

function refreshPredictions() {
  rankRowsByExpectedPlace(state.predictionRows);
  const rows = computePredictionRows();
  renderPredictionSummary(rows);
  renderPredictionsTable(rows);
}

function bindPredictionControls() {
  const controlIds = [
    "eventTypeFilter",
    "subjectFilter",
    "conferenceFilter",
    "regionFilter",
    "searchFilter",
    "maxRankFilter",
  ];
  for (const id of controlIds) {
    const el = byId(id);
    if (!el) continue;
    el.addEventListener("input", refreshPredictions);
    el.addEventListener("change", refreshPredictions);
  }

  const resetBtn = byId("resetFiltersBtn");
  if (resetBtn) {
    resetBtn.addEventListener("click", () => {
      const resetTargets = [
        ["eventTypeFilter", ""],
        ["subjectFilter", ""],
        ["conferenceFilter", ""],
        ["regionFilter", ""],
        ["searchFilter", ""],
        ["maxRankFilter", "10"],
      ];
      for (const [id, value] of resetTargets) {
        const el = byId(id);
        if (el) el.value = value;
      }
      refreshPredictions();
    });
  }
}

async function loadData() {
  const status = byId("dataStatus");
  status.style.display = "inline-flex";
  status.textContent = "Loading files...";

  const predResp = await fetch(predictionPath);

  if (!predResp.ok) {
    throw new Error(`Could not load prediction file: ${predictionPath}`);
  }

  const predictionPayload = await predResp.json();
  const { rows, events } = flattenPredictions(predictionPayload);
  state.predictionRows = rows;
  state.predictionEvents = events;
  state.predictionMetadata = predictionPayload.metadata || {};

  const subjects = uniqueSorted(state.predictionRows.map((row) => row.subject));
  const conferences = uniqueSorted(
    state.predictionRows.map((row) => row.conference),
    true,
  );
  const regions = uniqueSorted(
    state.predictionRows.map((row) => row.region),
    true,
  );

  fillSelect("eventTypeFilter", ["individuals", "teams"], "All Types");
  fillSelect("subjectFilter", subjects, "All Subjects");
  fillSelect("conferenceFilter", conferences, "All Conferences");
  fillSelect("regionFilter", regions, "All Regions");

  bindPredictionControls();
  refreshPredictions();

  status.style.display = "none";
}

loadData().catch((err) => {
  const status = byId("dataStatus");
  status.style.display = "inline-flex";
  byId("dataStatus").textContent = `Error: ${err.message}`;
  console.error(err);
});
