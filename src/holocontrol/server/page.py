"""The debug and settings page (T28).

One dependency-free HTML file: no build step, no framework, no CDN. A page
that can enable mouse control should be auditable end to end by reading it,
which is why everything is inlined here rather than bundled or fetched.

The token travels from the printed startup URL's query string into a JS
variable held only in memory -- never localStorage, never a cookie -- and is
attached to every request from there.  The hand's interaction state
(TRACKING / CLUTCH / PRESSED / NO_HAND) is shown, never controlled, here.
The capability switches below can only ever be turned OFF without a
confirmation step: reducing control must stay the easy direction.
"""

from __future__ import annotations

PAGE_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HoloControl</title>
<style>
:root {
  --bg: #f5f5f7; --panel: #ffffff; --text: #1c1c1e; --dim: #6e6e73;
  --border: #d8d8dc; --accent: #0a7cff; --green: #1f9d55; --red: #d64545;
  --warn: #c9820a; --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #131316; --panel: #1c1c1f; --text: #f0f0f2; --dim: #9a9aa2;
    --border: #333338; --accent: #4da3ff; --green: #34c759; --red: #ff6b6b;
    --warn: #e0a72e;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0; background: var(--bg); color: var(--text);
  font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}
header {
  padding: 14px 20px; font-weight: 600; font-size: 15px;
  border-bottom: 1px solid var(--border); display: flex; align-items: center;
  gap: 12px;
}
header .dot { width: 9px; height: 9px; border-radius: 50%; background: var(--dim); }
header .dot.ok { background: var(--green); }
header .dot.bad { background: var(--red); }
main { padding: 16px; display: grid; gap: 16px; grid-template-columns: 1fr 1fr; max-width: 1100px; margin: 0 auto; }
@media (max-width: 760px) { main { grid-template-columns: 1fr; } }
section.panel {
  background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
  padding: 14px 16px;
}
section.panel h2 {
  margin: 0 0 10px; font-size: 12px; text-transform: uppercase; letter-spacing: .04em;
  color: var(--dim); font-weight: 600;
}
.banner {
  border-radius: 8px; padding: 12px 14px; font-weight: 600; margin-bottom: 12px;
  display: flex; flex-direction: column; gap: 6px; color: #fff;
}
.banner.tracking { background: var(--green); }
.banner.pressed { background: #2b6cb0; }
.banner.clutch { background: #b7791f; }
.banner.idle { background: var(--dim); }
.banner .hint { font-weight: 400; font-size: 12.5px; opacity: .92; }
.panel .hint { font-size: 12px; color: var(--dim); margin-top: 8px; line-height: 1.5; }
.panel .hint code { font-family: var(--mono); font-size: 11.5px; }
.note { font-size: 12px; color: var(--dim); margin-top: 10px; line-height: 1.5; }
table.kv { width: 100%; border-collapse: collapse; font-size: 13px; }
table.kv td { padding: 4px 0; border-bottom: 1px solid var(--border); }
table.kv td:first-child { color: var(--dim); width: 46%; }
table.kv td:last-child { font-family: var(--mono); text-align: right; }
.cap-row {
  display: flex; align-items: center; justify-content: space-between;
  padding: 8px 0; border-bottom: 1px solid var(--border); gap: 10px;
}
.cap-row:last-child { border-bottom: none; }
.cap-name { font-weight: 500; }
.cap-reason { font-size: 11.5px; color: var(--warn); display: block; margin-top: 2px; }
.switch {
  appearance: none; width: 40px; height: 22px; border-radius: 11px;
  background: var(--border); position: relative; cursor: pointer; outline: none;
  flex: none; transition: background .15s;
}
.switch:checked { background: var(--accent); }
.switch::after {
  content: ""; position: absolute; top: 2px; left: 2px; width: 18px; height: 18px;
  border-radius: 50%; background: #fff; transition: left .15s;
}
.switch:checked::after { left: 20px; }
.switch:disabled { opacity: .45; cursor: not-allowed; }
.confirm-row { display: flex; gap: 8px; align-items: center; margin-top: 6px; }
.confirm-row button {
  font-size: 12px; padding: 4px 10px; border-radius: 6px; border: 1px solid var(--border);
  background: var(--panel); color: var(--text); cursor: pointer;
}
.confirm-row button.primary { background: var(--accent); color: #fff; border-color: var(--accent); }
.preview-toggle { display: flex; align-items: center; gap: 8px; margin-bottom: 10px; }
.preview-frame {
  width: 100%; border-radius: 8px; border: 1px solid var(--border); display: none;
  background: #000;
}
.preview-frame.on { display: block; }
.rec { display: none; align-items: center; gap: 6px; font-size: 12px; color: var(--red); font-weight: 600; }
.rec.on { display: flex; }
.rec .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--red); animation: pulse 1.2s infinite; }
@keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: .25; } }
.preview-note { font-size: 11.5px; color: var(--dim); margin-top: 8px; }
.logs { grid-column: 1 / -1; }
.log-controls { display: flex; gap: 10px; align-items: center; margin-bottom: 10px; flex-wrap: wrap; }
.log-controls select, .log-controls button {
  font-size: 12px; padding: 5px 8px; border-radius: 6px; border: 1px solid var(--border);
  background: var(--panel); color: var(--text);
}
.log-view {
  height: 220px; overflow-y: auto; font-family: var(--mono); font-size: 12px;
  background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 8px;
}
.log-line { padding: 1px 0; white-space: pre-wrap; word-break: break-word; }
.log-line.WARNING { color: var(--warn); }
.log-line.ERROR { color: var(--red); }
.log-line .src { color: var(--dim); }
</style>
</head>
<body>
<header>
  <span class="dot" id="connDot"></span>
  <span>HoloControl control panel</span>
  <span id="connLabel" style="color: var(--dim); font-weight: 400; font-size: 12.5px;"></span>
</header>
<main>

<section class="panel" style="grid-column: 1 / -1;">
  <div class="banner idle" id="banner">
    <div id="bannerState">NO_HAND</div>
    <div class="hint" id="bannerHint">waiting for status&hellip;</div>
  </div>
  <div class="note">
    A visible open hand moves the cursor, a pinch is the mouse button, a fist
    is the clutch. To stop real output, switch off
    <code>cursor_move</code> / <code>mouse_buttons</code> below or quit the program.
  </div>
</section>

<section class="panel">
  <h2>Calibration</h2>
  <table class="kv" id="calibrationTable"></table>
  <div class="hint">
    Recalibrate from the terminal: <code>--pinch-calibrate</code>,
    <code>--pose-calibrate</code>, or <code>--calibrate-all</code> to redo both
    in one session. There is no in-browser recalibration: it needs the
    physical hand-pose stages, which this page does not drive.
  </div>
</section>

<section class="panel">
  <h2>Capabilities</h2>
  <div id="capList"></div>
</section>

<section class="panel">
  <h2>Live signals</h2>
  <table class="kv" id="signals"></table>
</section>

<section class="panel" id="contextPanel">
  <h2>Context <span class="hint" id="contextOffLabel" hidden>(face tracking off)</span></h2>
  <table class="kv" id="contextTable"></table>
  <div class="hint">
    Advisory only -- attention, fatigue and expression never affect the
    mouse. Fatigue is a coarse blink-rate heuristic, not a medical or
    safety signal.
  </div>
</section>

<section class="panel" id="environmentPanel">
  <h2>Environment <span class="hint" id="environmentStatus"></span></h2>
  <table class="kv" id="environmentTable"></table>
  <div class="hint">
    People, animals and vehicles the camera sees. It never says who a person
    is, stores no image and never affects the mouse. With <code>--log-file</code>
    the times things enter and leave are written to that file. Not a safety alarm.
  </div>
</section>

<section class="panel" id="spatialPanel">
  <h2>Distance and obstacles <span class="hint" id="spatialStatus"></span></h2>
  <table class="kv" id="spatialTable"></table>
  <div class="hint">
    Approximate. "unknown" means the direction was not fully seen; it does not
    mean clear. Never use it as the only thing that stops a vehicle.
  </div>
</section>

<section class="panel" id="firePanel">
  <h2>Fire watch <span class="hint" id="fireStatus"></span></h2>
  <table class="kv" id="fireTable"></table>
  <div class="hint">
    A hint from the camera. It misses fires and mistakes lamps and sunsets for
    them. Never a replacement for a smoke detector.
  </div>
</section>

<section class="panel">
  <h2>Camera preview</h2>
  <div class="preview-toggle">
    <input type="checkbox" class="switch" id="previewToggle">
    <span>Show camera preview</span>
    <span class="rec" id="recIndicator"><span class="dot"></span>LIVE</span>
  </div>
  <img class="preview-frame" id="previewImg" alt="camera preview">
  <div class="preview-note">
    Served only to this page over loopback, never written to disk or a trace.
    Turns off automatically after two idle minutes.
  </div>
</section>

<section class="panel logs">
  <h2>Logs</h2>
  <div class="log-controls">
    <label>Level
      <select id="logLevel">
        <option value="DEBUG">DEBUG</option>
        <option value="INFO" selected>INFO</option>
        <option value="WARNING">WARNING</option>
        <option value="ERROR">ERROR</option>
      </select>
    </label>
    <label>Source <input type="text" id="logSource" placeholder="e.g. safety" style="font-size:12px;padding:4px 6px;border-radius:6px;border:1px solid var(--border);background:var(--panel);color:var(--text);"></label>
    <button id="logClear">Clear</button>
  </div>
  <div class="log-view" id="logView"></div>
</section>

</main>

<script>
(function () {
  "use strict";
  var TOKEN = new URLSearchParams(window.location.search).get("token") || "";
  var LEVELS = {DEBUG: 0, INFO: 1, WARNING: 2, ERROR: 3};
  var lastLogSeq = 0;
  var connected = null;
  var pendingConfirm = null;

  // Names of places and sensors come from files: they are text, whatever is in them.
  function esc(text) {
    return String(text).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function tableRows(rows) {
    return rows.map(function (r) {
      return "<tr><td>" + esc(r[0]) + "</td><td>" + esc(r[1]) + "</td></tr>";
    }).join("");
  }

  function api(path, options) {
    options = options || {};
    var headers = options.headers || {};
    headers["X-HoloControl-Token"] = TOKEN;
    if (options.body) headers["Content-Type"] = "application/json";
    return fetch(path, {method: options.method || "GET", headers: headers, body: options.body})
      .then(function (r) {
        if (!r.ok) throw new Error("HTTP " + r.status);
        return r.json();
      });
  }

  function setConnected(ok) {
    if (ok === connected) return;
    connected = ok;
    document.getElementById("connDot").className = "dot " + (ok ? "ok" : "bad");
    document.getElementById("connLabel").textContent = ok ? "" : "disconnected — retrying…";
  }

  // -- banner (state + telemetry) -----------------------------------------

  var BANNER_CLASS = {TRACKING: "tracking", PRESSED: "pressed", CLUTCH: "clutch"};
  var BANNER_HINT = {
    TRACKING: "open hand moves the cursor",
    PRESSED: "pinch held: button down",
    CLUTCH: "fist: cursor frozen",
    NO_HAND: "no hand in view",
    TRACKING_OFF: "hand tracking is off"
  };

  function renderBanner(t) {
    var el = document.getElementById("banner");
    var state = t.interaction || "NO_HAND";
    el.className = "banner " + (BANNER_CLASS[state] || "idle");
    document.getElementById("bannerState").textContent = state;
    document.getElementById("bannerHint").textContent = BANNER_HINT[state] || "";
  }

  // -- capabilities ---------------------------------------------------------

  var CONFIRM_NEEDED = {mouse_buttons: true, face_tracking: true, scroll: true, environment: true, spatial: true, fire_watch: true, window_control: true};
  var lastState = {};

  function renderCapabilities(state) {
    lastState = state;
    // The 2-second state poll must never wipe out an in-progress confirm
    // dialog: without this guard, a user (or an automated test) taking
    // more than 2 seconds to click Confirm would find the dialog silently
    // replaced out from under their next click, since it rebuilds this
    // whole list from scratch. Freeze the panel while one is open instead;
    // showConfirm/onclick below clear pendingConfirm when it resolves.
    if (pendingConfirm) return;
    var list = document.getElementById("capList");
    list.innerHTML = "";
    Object.keys(state).forEach(function (cap) {
      var row = document.createElement("div");
      row.className = "cap-row";
      var enabled = !!state[cap];
      row.innerHTML =
        '<div><span class="cap-name">' + cap + '</span></div>' +
        '<input type="checkbox" class="switch" data-cap="' + cap + '">';
      list.appendChild(row);
      var input = row.querySelector("input");
      input.checked = enabled;
      input.addEventListener("change", function () { onCapabilityToggle(cap, input); });
    });
  }

  function onCapabilityToggle(cap, input) {
    var wantsOn = input.checked;
    if (wantsOn && CONFIRM_NEEDED[cap]) {
      input.checked = !wantsOn; // revert until confirmed
      pendingConfirm = cap;
      showConfirm(cap, input);
      return;
    }
    sendCapabilityChange(cap, wantsOn, false, input);
  }

  function showConfirm(cap, input) {
    var row = input.closest(".cap-row");
    var existing = row.parentNode.querySelector(".confirm-row");
    if (existing) existing.remove();
    var box = document.createElement("div");
    box.className = "confirm-row";
    box.innerHTML =
      '<span style="font-size:12px;">Enable ' + cap + '?</span>' +
      '<button class="primary">Confirm</button>' +
      '<button>Cancel</button>';
    row.after(box);
    box.querySelector(".primary").onclick = function () {
      box.remove();
      pendingConfirm = null;
      sendCapabilityChange(cap, true, true, input);
    };
    box.querySelector(":not(.primary)").onclick = function () {
      box.remove();
      pendingConfirm = null;
    };
  }

  function sendCapabilityChange(cap, value, confirm, input) {
    var body = {}; body[cap] = value; if (confirm) body.confirm = true;
    api("/api/capabilities", {method: "POST", body: JSON.stringify(body)})
      .then(function (result) {
        if (result.rejected && result.rejected.length) {
          var reasons = result.rejected.map(function (r) { return r.capability + ": " + r.reason; }).join("; ");
          flashReason(input, reasons);
        }
        refreshState();
      })
      .catch(function () { refreshState(); });
  }

  function flashReason(input, text) {
    var row = input.closest(".cap-row");
    var span = row.querySelector(".cap-reason");
    if (span) span.remove();
    span = document.createElement("span");
    span.className = "cap-reason";
    span.textContent = text;
    row.querySelector("div").appendChild(span);
    setTimeout(function () { span.remove(); }, 6000);
  }

  // -- live signals -----------------------------------------------------

  function renderSignals(t) {
    var rows = [
      ["fps", t.fps],
      ["control hand", t.control_hand || "—"],
      ["pose", t.pose],
      ["action", t.action],
      ["pinch state", (t.pinch_state || "—") + (t.pinch_hold_3d ? " (kept by 3D)" : "")
        + (t.dropout_bridging ? " · bridging dropout" : "")],
      ["pinch ends (opened / fist / interrupted)", (function (e) {
        e = e || {};
        return (e.opened || 0) + " / " + (e.fist || 0) + " / " + (e.interrupted || 0);
      })(t.pinch_ends)],
      ["tracking kept (dropouts / label flips)",
        (t.dropouts_bridged || 0) + " / " + (t.label_flips || 0)],
      ["cursor active", t.cursor_active],
      ["movement state", t.movement_state],
      ["button state", t.button_state],
      ["click state", t.click_state],
      ["double-click reason", t.double_click_reason],
      ["right button state", t.right_button_state || "—"],
      ["scroll state", t.scroll_state || "—"],
      ["scroll lines (y/x)", (t.scroll_lines_y || 0) + " / " + (t.scroll_lines_x || 0)],
    ];
    var table = document.getElementById("signals");
    table.innerHTML = tableRows(rows);
  }

  function renderContext(t) {
    var panel = document.getElementById("contextPanel");
    var offLabel = document.getElementById("contextOffLabel");
    var table = document.getElementById("contextTable");
    var active = !!t.face_tracking_active;
    panel.style.opacity = active ? "1" : "0.45";
    offLabel.hidden = active;
    var c = t.context || {};
    var mins = Math.floor((c.attention_seconds || 0) / 60);
    var secs = Math.floor((c.attention_seconds || 0) % 60);
    var rows = [
      ["attention", (c.attention || "UNKNOWN") + "  (" + mins + "m " + secs + "s)"],
      [
        "fatigue",
        (c.fatigue || "UNKNOWN") + "   blink rate " + (c.blink_rate_per_minute || 0) +
        "/min, openness trend " + (c.eye_openness_trend >= 0 ? "+" : "") + (c.eye_openness_trend || 0),
      ],
      ["expression", c.expression || "NEUTRAL"],
      ["confidence", (c.confidence != null ? c.confidence : 0)],
    ];
    table.innerHTML = tableRows(rows);
  }

  function renderEnvironment(t) {
    var e = t.environment || {status: "off"};
    var active = e.status === "running" || e.status === "loading";
    document.getElementById("environmentPanel").style.opacity = active ? "1" : "0.45";
    document.getElementById("environmentStatus").textContent =
      "(" + e.status + (e.error ? ": " + e.error : "") + ")";
    var rows = (e.objects || []).map(function (o) {
      return [o.label + " #" + o.id, Math.round(o.score * 100) + "%, " + Math.round(o.seconds) + " s" +
        (o.distance == null ? "" : ", ~" + o.distance.toFixed(1) + " m")];
    });
    if (active && !rows.length) rows.push(["in view", "nothing"]);
    if (active) Object.keys(e.zones || {}).forEach(function (name) {
      rows.push([name, e.zones[name] ? e.zones[name] + " there" : "empty, as far as the camera sees"]);
    });
    (e.events || []).slice().reverse().forEach(function (ev) {
      rows.push([Math.round(ev.seconds_ago) + " s ago", ev.text]);
    });
    document.getElementById("environmentTable").innerHTML = tableRows(rows);
  }

  function renderSpatial(t) {
    var s = t.spatial || {status: "off"};
    var active = s.status === "running" || s.status === "loading";
    document.getElementById("spatialPanel").style.opacity = active ? "1" : "0.45";
    document.getElementById("spatialStatus").textContent =
      "(" + s.status + (s.error ? ": " + s.error : "") + ")";
    var rows = [];
    if (active) {
      (s.sectors || []).forEach(function (d) {
        rows.push([d.name, d.distance == null ? d.state :
          (d.state === "near" ? "NEAR " : "") + "~" + d.distance.toFixed(1) + " m (" + d.sensor + ")"]);
      });
      (s.sensors || []).forEach(function (x) {
        rows.push(["sensor " + x.name, x.status + (x.detail ? ": " + x.detail : "")]);
      });
      (s.events || []).slice().reverse().forEach(function (ev) {
        rows.push([Math.round(ev.seconds_ago) + " s ago", ev.text]);
      });
    }
    // Built from text, not HTML: names come from the rig file and details from
    // error messages.
    var table = document.getElementById("spatialTable");
    table.textContent = "";
    rows.forEach(function (r) {
      var row = table.insertRow();
      row.insertCell().textContent = r[0];
      row.insertCell().textContent = r[1];
    });
  }

  function renderFire(t) {
    var f = t.fire || {status: "off"};
    var active = f.status === "running" || f.status === "loading";
    document.getElementById("firePanel").style.opacity = active ? "1" : "0.45";
    document.getElementById("fireStatus").textContent =
      "(" + f.status + (f.error ? ": " + f.error : "") + ")";
    var table = document.getElementById("fireTable");
    table.textContent = "";
    if (!active) return;
    var rows = (f.states || []).map(function (s) {
      return [s.kind, (s.state === "warning" ? "POSSIBLE " + s.kind.toUpperCase() + ", " +
        Math.round(s.seconds) + " s" : s.state) + " (" + Math.round(s.score * 100) + "%)",
        s.state === "warning"];
    });
    (f.events || []).slice().reverse().forEach(function (ev) {
      rows.push([Math.round(ev.seconds_ago) + " s ago", ev.text, false]);
    });
    rows.forEach(function (r) {
      var row = table.insertRow();
      row.insertCell().textContent = r[0];
      row.insertCell().textContent = r[1];
      if (r[2]) row.style.color = "var(--red)";
    });
  }

  // -- preview ------------------------------------------------------------

  var previewTimer = null;
  var previewOn = false;

  function setPreview(on) {
    previewOn = on;
    api("/api/preview", {method: "POST", body: JSON.stringify({enabled: on})}).catch(function () {});
    document.getElementById("recIndicator").className = "rec" + (on ? " on" : "");
    var img = document.getElementById("previewImg");
    img.className = "preview-frame" + (on ? " on" : "");
    if (on) {
      if (previewTimer) clearInterval(previewTimer);
      previewTimer = setInterval(refreshPreviewFrame, 300);
      refreshPreviewFrame();
    } else if (previewTimer) {
      clearInterval(previewTimer);
      previewTimer = null;
    }
  }

  function refreshPreviewFrame() {
    if (!previewOn) return;
    var img = document.getElementById("previewImg");
    img.src = "/api/preview/frame?token=" + encodeURIComponent(TOKEN) + "&_=" + Date.now();
  }

  document.getElementById("previewToggle").addEventListener("change", function (e) {
    setPreview(e.target.checked);
  });

  // -- logs -----------------------------------------------------------

  function appendLogs(records) {
    var minLevel = LEVELS[document.getElementById("logLevel").value];
    var sourceFilter = document.getElementById("logSource").value.trim().toLowerCase();
    var view = document.getElementById("logView");
    var atBottom = view.scrollTop + view.clientHeight >= view.scrollHeight - 4;
    records.forEach(function (r) {
      lastLogSeq = Math.max(lastLogSeq, r.seq);
      if (LEVELS[r.level] < minLevel) return;
      if (sourceFilter && r.src.toLowerCase().indexOf(sourceFilter) === -1) return;
      var line = document.createElement("div");
      line.className = "log-line " + r.level;
      var extra = r.fields ? " " + JSON.stringify(r.fields) : "";
      line.innerHTML = r.t.slice(11, 19) + ' <span class="src">[' + esc(r.src) + "]</span> " + esc(r.msg + extra);
      view.appendChild(line);
    });
    while (view.children.length > 500) view.removeChild(view.firstChild);
    if (atBottom) view.scrollTop = view.scrollHeight;
  }

  document.getElementById("logClear").addEventListener("click", function () {
    document.getElementById("logView").innerHTML = "";
  });

  // -- polling loops -----------------------------------------------------

  function refreshState() {
    api("/api/state?token=" + encodeURIComponent(TOKEN)).then(function (state) {
      setConnected(true);
      renderCapabilities(state);
    }).catch(function () { setConnected(false); });
  }

  function renderCalibration(c) {
    var rows = [
      ["Pinch (click) calibrated", c.pinch_calibrated ? "yes" : "no (config defaults)"],
      ["Pose calibrated", c.pose_calibrated ? "yes" : "no (config defaults)"],
      ["Right click calibrated", c.right_click_calibrated ? "yes" : "no (disabled)"],
      ["Scroll calibrated", c.scroll_calibrated ? "yes" : "no (disabled)"],
    ];
    if (c.pose_calibrated) {
      rows.push(["min_pose_score", Number(c.min_pose_score).toFixed(3)]);
      rows.push(["pose_min_margin", Number(c.pose_min_margin).toFixed(3)]);
    }
    var table = document.getElementById("calibrationTable");
    table.innerHTML = tableRows(rows);
  }

  function refreshCalibration() {
    // Calibration is a startup-time property of the loaded profile (there
    // is no in-loop recalibration flow), so this is fetched once rather
    // than on the 2s/300ms polling loops below.
    api("/api/calibration?token=" + encodeURIComponent(TOKEN))
      .then(function (c) { renderCalibration(c); })
      .catch(function () {});
  }

  function refreshTelemetry() {
    api("/api/telemetry?token=" + encodeURIComponent(TOKEN)).then(function (t) {
      setConnected(true);
      renderBanner(t);
      renderSignals(t);
      renderContext(t);
      renderEnvironment(t);
      renderSpatial(t);
      renderFire(t);
    }).catch(function () { setConnected(false); });
  }

  function refreshLogs() {
    api("/api/logs?since=" + lastLogSeq + "&token=" + encodeURIComponent(TOKEN))
      .then(function (data) { appendLogs(data.records || []); })
      .catch(function () {});
  }

  if (!TOKEN) {
    document.getElementById("connLabel").textContent =
      "no token in URL — reopen the link printed in the terminal";
  } else {
    refreshState();
    refreshCalibration();
    refreshTelemetry();
    refreshLogs();
    setInterval(refreshState, 2000);
    setInterval(refreshTelemetry, 300);
    setInterval(refreshLogs, 1000);
  }
})();
</script>
</body>
</html>
"""
