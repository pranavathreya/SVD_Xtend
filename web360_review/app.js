"use strict";

const $ = (id) => document.getElementById(id);
const a = $("a");
const b = $("b");
const canvas = $("yaw-view");
const context = canvas.getContext("2d");
const verdictButtons = [...document.querySelectorAll("[data-verdict]")];
const key = "web360-overlap-review-v1";
let decisions = {};
try {
  decisions = JSON.parse(localStorage.getItem(key) || "{}") || {};
} catch {
  $("message").textContent = "Saved decisions could not be read.";
}

let pairs = [];
let pair = null;
let align = true;
let offset = 0;
let rotate = false;
let playing = false;

const pairId = (row) => `${row.clip_a}:${row.clip_b}`;
const seconds = (value) => `${value.toFixed(2)} s`;
const ready = () => pair && Number.isFinite(a.duration) && Number.isFinite(b.duration);
const start = () => Math.max(0, -offset);
const end = () => Math.min(a.duration, b.duration - offset);

function filtered() {
  const filter = $("filter").value;
  return pairs.filter((row) => filter === "all" || (decisions[pairId(row)] || "unreviewed") === filter);
}

function updateList() {
  const visible = filtered();
  $("pairs").replaceChildren(...visible.map((row) => {
    const button = document.createElement("button");
    button.type = "button";
    button.setAttribute("aria-current", String(row === pair));
    const label = document.createElement("span");
    label.textContent = `${row.clip_a} / ${row.clip_b}`;
    const status = document.createElement("span");
    status.textContent = decisions[pairId(row)] || row.median_luma_correlation;
    button.append(label, status);
    button.onclick = () => select(row);
    return button;
  }));
  const index = visible.indexOf(pair);
  $("previous").disabled = index <= 0;
  $("next").disabled = !visible.length || index >= visible.length - 1;
  const reviewed = pairs.filter((row) => decisions[pairId(row)]).length;
  $("progress").textContent = `${reviewed} / ${pairs.length} reviewed`;
  for (const button of verdictButtons) {
    button.disabled = !pair;
    button.setAttribute("aria-pressed", String(Boolean(pair && button.dataset.verdict &&
      decisions[pairId(pair)] === button.dataset.verdict)));
  }
}

function pause() {
  playing = false;
  a.pause();
  b.pause();
  $("play").textContent = "Play both";
}

function drawYaw() {
  if (canvas.hidden || a.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) return;
  const width = canvas.width;
  const height = canvas.height;
  const fraction = ((Number(pair.yaw_a_degrees) % 360) + 360) % 360 / 360;
  const shift = Math.round(fraction * width);
  const source = Math.round(fraction * a.videoWidth);
  context.drawImage(a, source, 0, a.videoWidth - source, a.videoHeight, 0, 0, width - shift, height);
  if (shift) {
    context.drawImage(a, 0, 0, source, a.videoHeight, width - shift, 0, shift, height);
  }
}

function updateTimes() {
  $("time-a").textContent = seconds(a.currentTime);
  $("time-b").textContent = seconds(b.currentTime);
  if (ready()) $("seek").value = Math.max(0, a.currentTime - start());
  drawYaw();
}

function updateControls() {
  const usable = ready() && end() > start();
  $("play").disabled = !usable;
  $("seek").disabled = !usable;
  $("seek").max = usable ? end() - start() : 0;
  $("alignment").disabled = !pair;
  $("alignment").setAttribute("aria-pressed", String(align));
  $("yaw").disabled = !pair || !Number(pair.yaw_a_degrees);
  $("yaw").setAttribute("aria-pressed", String(rotate && !$("yaw").disabled));
  canvas.hidden = !rotate || $("yaw").disabled;
  updateTimes();
}

function seek(timeA) {
  if (!ready() || end() <= start()) return;
  const target = Math.min(end(), Math.max(start(), timeA));
  a.currentTime = target;
  b.currentTime = target + offset;
  updateTimes();
}

function select(row) {
  pause();
  pair = row;
  $("message").textContent = "";
  if (!row) {
    $("title").textContent = "No pairs match this filter";
    $("metrics").textContent = "";
    $("matches").replaceChildren();
    for (const video of [a, b]) {
      video.removeAttribute("src");
      video.load();
    }
    $("label-a").textContent = "Clip A";
    $("label-b").textContent = "Clip B";
    updateControls();
    updateList();
    return;
  }
  offset = align ? Number(row.offset_b_seconds) : 0;
  $("title").textContent = `${row.clip_a} vs ${row.clip_b}`;
  $("metrics").textContent = [
    `Luma correlation ${row.median_luma_correlation || "—"}`,
    `${row.aligned_frames} aligned samples`,
    `CSV time offset ${seconds(Number(row.offset_b_seconds))}`,
    `Yaw shift ${row.yaw_a_degrees}°`,
  ].join(" · ");
  $("label-a").textContent = `A · ${row.clip_a}`;
  $("label-b").textContent = `B · ${row.clip_b}`;
  a.src = `/video/${row.clip_a}`;
  b.src = `/video/${row.clip_b}`;
  $("matches").replaceChildren(...row.sample_index_pairs.trim().split(/\s+/).filter(Boolean).map((match) => {
    const [timeA, timeB] = match.split(":").map((sample) => Number(sample) / 4);
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = `${timeA.toFixed(2)} / ${timeB.toFixed(2)} s`;
    button.onclick = () => {
      pause();
      align = true;
      offset = timeB - timeA;
      updateControls();
      seek(timeA);
    };
    return button;
  }));
  updateControls();
  updateList();
}

function navigate(direction) {
  const visible = filtered();
  const index = visible.indexOf(pair);
  const next = visible[index + direction];
  if (next) select(next);
}

async function togglePlayback() {
  if ($("play").disabled) return;
  if (playing) {
    pause();
    return;
  }
  const current = pair;
  if (a.currentTime >= end() - 0.03) seek(start());
  b.currentTime = a.currentTime + offset;
  playing = true;
  $("play").textContent = "Pause both";
  try {
    await Promise.all([a.play(), b.play()]);
  } catch (error) {
    if (current !== pair || !playing) return;
    pause();
    $("message").textContent = `Playback failed: ${error.message}`;
  }
}

function tick() {
  if (playing && ready()) {
    if (a.currentTime >= end() - 0.02 || a.ended || b.ended) {
      pause();
    } else if (!a.seeking && !b.seeking && Math.abs(b.currentTime - a.currentTime - offset) > 0.14) {
      b.currentTime = a.currentTime + offset;
    }
    updateTimes();
  }
  requestAnimationFrame(tick);
}

for (const video of [a, b]) {
  video.addEventListener("loadedmetadata", () => {
    updateControls();
    seek(start());
  });
  for (const event of ["loadeddata", "seeked", "timeupdate"]) {
    video.addEventListener(event, updateTimes);
  }
  video.addEventListener("error", () => {
    if (!pair) return;
    pause();
    $("message").textContent = "A video failed to load. Check the local server and MP4 files.";
  });
}

$("previous").onclick = () => navigate(-1);
$("next").onclick = () => navigate(1);
$("filter").onchange = () => select(filtered()[0] || null);
$("play").onclick = togglePlayback;
$("seek").oninput = () => {
  pause();
  seek(start() + Number($("seek").value));
};
$("alignment").onclick = () => {
  if (!pair) return;
  pause();
  align = !align;
  offset = align ? Number(pair.offset_b_seconds) : 0;
  updateControls();
  seek(a.currentTime);
};
$("yaw").onclick = () => {
  rotate = !rotate;
  updateControls();
};

for (const button of verdictButtons) {
  button.onclick = () => {
    if (!pair) return;
    const verdict = button.dataset.verdict;
    if (verdict) decisions[pairId(pair)] = verdict;
    else delete decisions[pairId(pair)];
    try {
      localStorage.setItem(key, JSON.stringify(decisions));
    } catch {
      $("message").textContent = "Browser storage is unavailable. Export your decisions before leaving.";
    }
    if (!filtered().includes(pair)) select(filtered()[0] || null);
    else updateList();
  };
}

$("export").onclick = () => {
  const lines = ["clip_a,clip_b,decision", ...pairs.filter((row) => decisions[pairId(row)]).map(
    (row) => [row.clip_a, row.clip_b, decisions[pairId(row)]].join(",")
  )];
  const url = URL.createObjectURL(new Blob([lines.join("\n") + "\n"], { type: "text/csv" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "web360-review-decisions.csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};

document.addEventListener("keydown", (event) => {
  if (event.target.closest("button, input, select") || event.ctrlKey || event.metaKey || event.altKey) return;
  if (event.code === "Space") {
    event.preventDefault();
    togglePlayback();
  }
  if (event.code === "ArrowLeft" || event.code === "ArrowRight") {
    event.preventDefault();
    navigate(event.code === "ArrowLeft" ? -1 : 1);
  }
});

fetch("/pairs").then((response) => {
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}).then((rows) => {
  pairs = rows;
  select(filtered()[0] || null);
  requestAnimationFrame(tick);
}).catch((error) => {
  $("title").textContent = "Could not load candidate pairs";
  $("message").textContent = error.message;
});
