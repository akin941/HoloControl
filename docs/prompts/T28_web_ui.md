# TASK T28 — The debug and settings page

## Goal

One page, served by the control server, that is the project's debug and
settings surface: what the system is allowed to do, what it is currently
seeing, the camera preview on demand, and the logs.

Depends on T27.

## Constraints

- **No build step, no framework, no CDN.** One `index.html`, one `app.css`,
  one `app.js`, served from `src/holocontrol/server/static/`. This page can
  enable mouse control, so it must be readable end to end by a person who
  wants to check what it does.
- **No outbound network.** No fonts, no analytics, no external anything. Add
  a `Content-Security-Policy` header of `default-src 'self'` and confirm the
  page still works under it.
- The page must work with the token in the query string on first load, then
  keep it in memory for subsequent calls. Do not put the token in
  `localStorage`: a token that survives the run is a token that can be stolen
  later, and it is invalid after a restart anyway.

## Layout

Four panes, in the order someone debugging actually needs them.

### 1. Status and capabilities

A header line that is unmissable: **ENGAGED** or **DISENGAGED**, in the same
colours as the overlay banner, plus the control hand and the frame rate.

Under it, one switch per capability from T26:

```
hand tracking      [on ]
face tracking      [off]   needs confirmation
cursor movement    [off]
mouse buttons      [off]   needs confirmation
scroll             [off]   unavailable: Accessibility permission not granted
```

Rules the page must honour, because they mirror the server's policy:

- A switch whose capability is unavailable is disabled and shows the reason.
- Turning on a capability that needs confirmation opens a small inline
  confirm, naming what it will allow. Turning one off is immediate.
- After a change, render the server's `ChangeReport`: what applied, and what
  was rejected with the reason. A switch that springs back must say why.
- The engage state is displayed but **not** a switch. Engagement is a gesture
  or the space bar, not a web control. Say so in the UI text: a page that
  could take the mouse without a physical gesture is a page that can be
  abused.

### 2. Live signals

The numbers that explain gesture behaviour, updated from the SSE stream:

- pinch contact against its ENTER and EXIT thresholds, drawn as a bar with
  the thresholds marked, because a number alone does not show how close it is
- the pinch state machine's current state
- the four pose scores and the winner
- cursor movement state and suppression reason
- button state, click state, and the last double-click reason
- counters: clicks, doubles, emergency releases, outliers, hand switches

This pane replaces the OpenCV metrics panel for anyone not sitting in front
of the camera window.

### 3. Camera

The preview, off by default, with one toggle. While it is on, show a clear
recording-style indicator and the effective frame rate. Include a line
stating that the preview is served only to this page over loopback and is
never written to disk.

### 4. Logs

A scrolling tail from `/api/logs`, filterable by level and by source, polled
with the `since` cursor so it does not re-fetch. Newest at the bottom,
auto-scroll with a pause when the user scrolls up.

Two buttons: start and stop trace recording, showing the path and the frame
count while it runs.

## Behaviour

- Poll `/api/state` every two seconds; take live values from `/events`.
- If the SSE stream drops, show a clear disconnected banner and retry with a
  backoff. Do not silently show stale numbers: a stale reading on this page
  would be read as a live one, and someone might trust it while their hand is
  controlling the mouse.
- Every fetch sends the token header. A 401 shows an explanatory message
  telling the user to reopen the URL printed in the terminal, not a blank
  page.

## Accessibility and dark mode

Use `prefers-color-scheme`; define the light palette on `:root` and override
only the tokens in a dark block. Make the switches real `<button>` elements
with `aria-pressed`, not styled divs, and give the status header an
`aria-live="polite"` region so a state change is announced.

## Step: tests

Python-side tests in `tests/test_web_ui.py` — the page itself is not unit
tested, but its contract with the server is:

1. `test_index_is_served_with_the_token`
2. `test_index_without_a_token_is_401`
3. `test_static_assets_are_served_and_token_gated`
4. `test_csp_header_is_present_and_self_only`
5. `test_no_external_url_appears_in_any_static_asset` — grep the shipped
   files for `http://` and `https://` and assert none, so the no-CDN rule
   cannot rot.
6. `test_page_references_only_files_that_exist` — parse `index.html` for
   `src` and `href` and assert each resolves.
7. `test_token_is_not_written_to_local_storage` — grep `app.js` for
   `localStorage` and assert it is absent.

## Verify

```bash
uv run pytest -q
uv run ruff check src tests
uv run holocontrol --control-server --source frames --source-path <dir> \
  --pace fast --source-loop --fake-output
```

Open the printed URL and check by hand:

- toggles reflect and change state, refusals explain themselves
- live signals move when the scripted hand moves
- preview turns on and off
- logs stream and filter
- the page works with the network disconnected

## DONE WHEN

- [ ] One HTML, one CSS, one JS file, no build, no external requests
- [ ] Capabilities are switches; engagement is displayed, never a switch
- [ ] Refused changes explain themselves in the UI
- [ ] A dropped stream shows a disconnected banner rather than stale numbers
- [ ] Preview is off by default with a visible indicator when on
- [ ] Seven contract tests pass, full suite passes

## FORBIDDEN

- Do not add a framework, a bundler or a CDN link.
- Do not put the token in `localStorage` or in a cookie.
- Do not make engagement toggleable from the page.
- Do not show a stale value as if it were live.

## Commit

```bash
git add -A
git commit -m "feat: localhost debug and settings page

One dependency-free page served by the control server: capability switches
that explain their refusals, the live gesture signals that used to be
readable only in the OpenCV overlay, an opt-in camera preview with a visible
indicator, and a filterable log tail with trace controls. Engagement is
displayed but deliberately not a control, because a page that could take the
mouse without a physical gesture is a page that can be abused. A dropped
event stream shows a disconnected banner rather than stale numbers."
```

## User checklist (kamera testi — bu adımı sen yap)

```bash
uv run holocontrol --control-server --cursor-debug --real-cursor \
  --real-left-button --pinch-profile pinch_profile_v2.json
```

1. Terminalde yazan URL'yi aç. Token olmadan açmayı da dene, reddetmeli.
2. Anahtarları aç kapa: fare hareketi ve tıklama gerçekten açılıp
   kapanıyor mu?
3. Tıklama açıkken bir dosyayı tut, sonra sayfadan tıklamayı kapat: buton
   bırakılıyor mu?
4. Kamera önizlemesini aç kapa. Kapalıyken gerçekten yayın yok mu?
5. Logları izle: jest yaparken anlamlı kayıtlar akıyor mu?
6. Sayfayı kapat: uygulama çalışmaya devam ediyor mu, Ctrl-C ile çıkıyor mu?
