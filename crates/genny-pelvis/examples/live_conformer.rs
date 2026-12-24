// SPDX-License-Identifier: GPL-3.0-only

//! Zero-dependency Live Interactive **Genny Live Conformer** web studio &
//! headless batch proof tool (`#![forbid(unsafe_code)]`).
//!
//! ```text
//! # Start interactive live web UI (Ghost Alpha, A/B Blink, Split Wipe, Heatmap):
//! live_conformer --refs-dir /tmp/genny-live-conformer/refs --port 8765
//!
//! # Run deterministic headless proof & save overlay PNGs:
//! live_conformer --refs-dir /tmp/genny-live-conformer/refs --batch --out-dir /tmp/genny-live-conformer/renders
//! ```

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::io::{Cursor, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, Mutex};

use genny_pelvis::{
    ComparatorFrame, ConformerStats, OverlayMode, PelvisLiveConformer, PelvisSolverMode,
    SimpleObjMesh,
};
use image::{ImageFormat, Rgb, RgbImage};

#[cfg(feature = "people")]
use genny_pelvis::{BodySolverMode, WholeBodyLiveConformer};

fn frame_to_png_bytes(frame: &ComparatorFrame) -> Result<Vec<u8>, String> {
    let mut img = RgbImage::new(frame.width as u32, frame.height as u32);
    for y in 0..frame.height {
        for x in 0..frame.width {
            img.put_pixel(x as u32, y as u32, Rgb(frame.rgb[y * frame.width + x]));
        }
    }
    let mut buf = Cursor::new(Vec::new());
    img.write_to(&mut buf, ImageFormat::Png)
        .map_err(|e| format!("PNG encode failed: {e}"))?;
    Ok(buf.into_inner())
}

fn save_frame(path: &Path, frame: &ComparatorFrame) -> Result<(), String> {
    let bytes = frame_to_png_bytes(frame)?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("mkdir {} failed: {e}", parent.display()))?;
    }
    std::fs::write(path, bytes).map_err(|e| format!("write {} failed: {e}", path.display()))
}

fn arg_val(args: &[String], flag: &str) -> Option<String> {
    let pos = args.iter().position(|a| a == flag)?;
    args.get(pos + 1).cloned()
}

fn subject_scale(name: &str) -> f32 {
    match name {
        "vicky" => 0.11523,
        "mandy" => 0.11551,
        "nicole" => 0.11061,
        _ => 0.115,
    }
}

fn parse_query(qs: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for pair in qs.split('&') {
        if pair.is_empty() {
            continue;
        }
        if let Some((k, v)) = pair.split_once('=') {
            map.insert(k.to_string(), v.replace("%20", " "));
        } else {
            map.insert(pair.to_string(), String::new());
        }
    }
    map
}

fn parse_overlay(q: &HashMap<String, String>) -> OverlayMode {
    let mode = q.get("view").map(String::as_str).unwrap_or("ghost");
    let alpha = q
        .get("alpha")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.45)
        .clamp(0.0, 1.0);
    let wipe = q
        .get("wipe")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.5)
        .clamp(0.0, 1.0);
    match mode {
        "heatmap" => OverlayMode::ErrorHeatmap,
        "wipe" => OverlayMode::SplitWipe(wipe),
        "diff" => OverlayMode::DiffMap,
        "genny" => OverlayMode::GhostAlpha(0.0),
        "ref" => OverlayMode::GhostAlpha(1.0),
        _ => OverlayMode::GhostAlpha(alpha),
    }
}

struct AppState {
    refs_dir: PathBuf,
    kind: String, // "pelvis" | "body"
    subject: String,
    pelvis: HashMap<String, PelvisLiveConformer>,
    #[cfg(feature = "people")]
    body: HashMap<String, WholeBodyLiveConformer>,
}

impl AppState {
    fn new(refs_dir: PathBuf) -> Self {
        Self {
            refs_dir,
            kind: "pelvis".to_string(),
            subject: "vicky".to_string(),
            pelvis: HashMap::new(),
            #[cfg(feature = "people")]
            body: HashMap::new(),
        }
    }

    fn ensure_pelvis(&mut self, subject: &str) -> Result<&mut PelvisLiveConformer, String> {
        if !self.pelvis.contains_key(subject) {
            let path = self.refs_dir.join(format!("pelvis_{subject}.obj"));
            let mesh = SimpleObjMesh::from_obj_file(&path)?;
            let conf = PelvisLiveConformer::new(subject, mesh, subject_scale(subject));
            self.pelvis.insert(subject.to_string(), conf);
        }
        Ok(self.pelvis.get_mut(subject).expect("inserted"))
    }

    #[cfg(feature = "people")]
    fn ensure_body(&mut self, subject: &str) -> Result<&mut WholeBodyLiveConformer, String> {
        if !self.body.contains_key(subject) {
            let path = self.refs_dir.join(format!("body_{subject}.obj"));
            let mesh = SimpleObjMesh::from_obj_file(&path)?;
            let conf = WholeBodyLiveConformer::new(subject, mesh, 0.0)?;
            self.body.insert(subject.to_string(), conf);
        }
        Ok(self.body.get_mut(subject).expect("inserted"))
    }

    fn stats_json(&mut self) -> Result<String, String> {
        let subj = self.subject.clone();
        let (stats, history, sliders, solver_mode) = if self.kind == "pelvis" {
            let p = self.ensure_pelvis(&subj)?;
            let sm = match p.mode {
                PelvisSolverMode::SlidersOnly => "sliders",
                PelvisSolverMode::CurvedCageHybrid => "hybrid",
            };
            (p.last_stats.clone(), p.history.clone(), p.sliders_json(), sm)
        } else {
            #[cfg(feature = "people")]
            {
                let b = self.ensure_body(&subj)?;
                let sm = match b.mode {
                    BodySolverMode::SlidersAndPose => "sliders",
                    BodySolverMode::SlidersPlusResidual => "hybrid",
                };
                (b.last_stats.clone(), b.history.clone(), b.sliders_json(), sm)
            }
            #[cfg(not(feature = "people"))]
            {
                return Err("whole-body mode requires feature `people`".to_string());
            }
        };
        Ok(format_state_json(&self.kind, &subj, solver_mode, &stats, &history, &sliders))
    }
}

fn format_state_json(
    kind: &str,
    subject: &str,
    solver_mode: &str,
    s: &ConformerStats,
    hist: &[ConformerStats],
    sliders_json: &str,
) -> String {
    let mut h_str = String::from("[");
    for (i, h) in hist.iter().enumerate() {
        if i > 0 {
            h_str.push(',');
        }
        h_str.push_str(&format!("{:.3}", h.rmse_mm));
    }
    h_str.push(']');
    format!(
        "{{\"kind\":\"{kind}\",\"subject\":\"{subject}\",\"solver\":\"{solver_mode}\",\"step\":{},\"rmse_mm\":{:.3},\"p95_mm\":{:.3},\"s_to_t_mm\":{:.3},\"t_to_s_mm\":{:.3},\"normal_p50_deg\":{:.2},\"aspect_p99\":{:.2},\"aspect_max\":{:.2},\"dihedral_max_deg\":{:.1},\"self_x\":{},\"rim_max_mm\":{:.3},\"sym_max_mm\":{:.3},\"qa_pass\":{},\"step_ms\":{:.1},\"history\":{h_str},\"sliders\":{sliders_json}}}",
        s.step, s.rmse_mm, s.p95_mm, s.src_to_tgt_mm, s.tgt_to_src_mm, s.normal_p50_deg,
        s.aspect_p99, s.aspect_max, s.dihedral_max_deg, s.self_intersections,
        s.rim_max_mm, s.sym_max_mm, s.qa_pass, s.step_ms
    )
}

fn send_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &[u8]) {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

const INDEX_HTML: &str = r##"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Genny Live Conformer</title>
<style>
  :root { --bg:#0d1016; --panel:#151a24; --border:#273042; --fg:#e6ecf5; --muted:#8fa0b8; --accent:#38bdf8; --ok:#22c55e; --bad:#ef4444; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--fg); font:13px/1.4 -apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif; display:flex; flex-direction:column; height:100vh; overflow:hidden; }
  header { padding:10px 16px; background:var(--panel); border-bottom:1px solid var(--border); display:flex; align-items:center; gap:10px; flex-wrap:wrap; }
  h1 { font-size:15px; margin:0 12px 0 0; letter-spacing:0.02em; color:#fff; }
  select, button { background:#1d2433; color:var(--fg); border:1px solid var(--border); border-radius:6px; padding:5px 10px; cursor:pointer; font-size:12px; }
  button:hover, select:hover { border-color:var(--accent); }
  button.primary { background:#0284c7; border-color:#38bdf8; color:#fff; font-weight:600; }
  button.playing { background:#dc2626; border-color:#f87171; color:#fff; font-weight:600; }
  main { flex:1; display:grid; grid-template-columns:1fr 330px; min-height:0; }
  .viewport { padding:12px; display:flex; flex-direction:column; gap:10px; min-height:0; }
  .canvas-wrap { position:relative; flex:1; display:flex; align-items:center; justify-content:center; background:#090b10; border:1px solid var(--border); border-radius:8px; overflow:hidden; }
  .canvas-wrap img { max-width:100%; max-height:100%; object-fit:contain; image-rendering:auto; }
  .legend { position:absolute; bottom:10px; left:10px; background:rgba(13,16,22,0.85); padding:4px 8px; border-radius:6px; font-size:11px; color:var(--muted); border:1px solid var(--border); }
  .controls-bar { background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:8px 12px; display:flex; align-items:center; gap:14px; flex-wrap:wrap; }
  .controls-bar label { display:flex; align-items:center; gap:6px; font-size:12px; color:var(--muted); }
  .stats { display:grid; grid-template-columns:repeat(6,1fr); gap:6px; }
  .stat { background:var(--panel); border:1px solid var(--border); border-radius:6px; padding:6px 8px; }
  .stat .k { font-size:10px; color:var(--muted); text-transform:uppercase; }
  .stat .v { font-size:14px; font-weight:600; font-variant-numeric:tabular-nums; }
  .side { background:var(--panel); border-left:1px solid var(--border); display:flex; flex-direction:column; min-height:0; }
  .side h2 { font-size:12px; text-transform:uppercase; color:var(--muted); margin:0; padding:10px 12px 6px; letter-spacing:0.06em; }
  .spark { padding:0 12px 8px; border-bottom:1px solid var(--border); }
  .sliders { flex:1; overflow-y:auto; padding:8px 12px; display:flex; flex-direction:column; gap:7px; }
  .sl-row { display:grid; grid-template-columns:1fr 48px 24px; gap:4px 6px; align-items:center; font-size:11px; }
  .sl-row .lbl { grid-column:1/3; color:#cbd5e1; display:flex; justify-content:space-between; }
  .sl-row input[type=range] { grid-column:1/3; width:100%; accent-color:var(--accent); }
  .sl-row .lk { grid-column:3/4; grid-row:1/3; text-align:center; }
  .export-box { border-top:1px solid var(--border); padding:8px 12px; display:flex; flex-direction:column; gap:6px; }
  textarea { width:100%; height:90px; background:#090b10; color:#bae6fd; border:1px solid var(--border); border-radius:6px; font:10.5px ui-monospace,Menlo,monospace; padding:6px; resize:none; }
  .badge-pass { color:var(--ok); } .badge-fail { color:var(--bad); }
</style>
</head>
<body>
<header>
  <h1>Genny Live Conformer</h1>
  <select id="kind"><option value="pelvis">Pelvis (Curved Host)</option><option value="body">Whole Body (19 Sliders)</option></select>
  <select id="subject"><option value="vicky">Vicky</option><option value="mandy">Mandy</option><option value="nicole">Nicole</option></select>
  <select id="solver"><option value="hybrid">Hybrid (Cage / Residual)</option><option value="sliders">Sliders Only</option></select>
  <button id="btnPlay" class="primary">▶ Auto-Conform</button>
  <button id="btnStep1">Step ×1</button>
  <button id="btnStep10">Step ×10</button>
  <button id="btnReset">Reset</button>
  <button id="btnExport">Export Recipe</button>
</header>
<main>
  <section class="viewport">
    <div class="stats">
      <div class="stat"><div class="k">Step</div><div class="v" id="stStep">0</div></div>
      <div class="stat"><div class="k">RMSE (mm)</div><div class="v" id="stRmse">—</div></div>
      <div class="stat"><div class="k">p95 (mm)</div><div class="v" id="stP95">—</div></div>
      <div class="stat"><div class="k">Normal p50</div><div class="v" id="stNorm">—</div></div>
      <div class="stat"><div class="k">Aspect / SX</div><div class="v" id="stAsp">—</div></div>
      <div class="stat"><div class="k">QA / Step ms</div><div class="v" id="stQa">—</div></div>
    </div>
    <div class="canvas-wrap">
      <img id="img" alt="4-up comparator"/>
      <div class="legend" id="legend">TL: Front · TR: 3/4 · BL: Under/Side · BR: Lateral/Back | Peach = Genny · Cyan = Ref Ghost</div>
    </div>
    <div class="controls-bar">
      <label>View <select id="viewMode">
        <option value="ghost">Ghost Overlay</option>
        <option value="heatmap">Error Heatmap</option>
        <option value="wipe">Split Wipe</option>
        <option value="diff">Diff Map</option>
        <option value="genny">Genny Only</option>
        <option value="ref">Reference Only</option>
      </select></label>
      <label>Ghost Alpha <input id="alpha" type="range" min="0" max="1" step="0.02" value="0.45"/><span id="alphaV">45%</span></label>
      <label>Wipe <input id="wipe" type="range" min="0" max="1" step="0.02" value="0.50"/></label>
      <button id="btnBlink">A/B Blink</button>
    </div>
  </section>
  <aside class="side">
    <h2>Convergence (RMSE mm)</h2>
    <div class="spark"><svg id="spark" width="100%" height="58" viewBox="0 0 300 58"></svg></div>
    <h2>Discovered Numbers &amp; Locks</h2>
    <div class="sliders" id="sliders"></div>
    <div class="export-box">
      <textarea id="exportOut" readonly placeholder="Click Export Recipe for clean procedural numbers (zero reference bytes)..."></textarea>
    </div>
  </aside>
</main>
<script>
const $ = id => document.getElementById(id);
let playing = false, blinking = false, blinkFlip = false, busy = false;

function imgUrl() {
  let view = $('viewMode').value;
  let alpha = $('alpha').value;
  if (blinking) { view = blinkFlip ? 'ref' : 'genny'; }
  return `/api/frame?view=${view}&alpha=${alpha}&wipe=${$('wipe').value}&size=300&t=${Date.now()}`;
}
function refreshFrame() { $('img').src = imgUrl(); }

function renderSpark(hist) {
  if (!hist || hist.length < 2) { $('spark').innerHTML = ''; return; }
  const mx = Math.max(...hist, 1), mn = Math.min(...hist, 0), span = Math.max(mx - mn, 0.5);
  const pts = hist.map((v, i) => `${(i/(hist.length-1))*296+2},${54 - ((v-mn)/span)*48}`).join(' ');
  $('spark').innerHTML = `<polyline fill="none" stroke="#38bdf8" stroke-width="2" points="${pts}"/><text x="2" y="10" fill="#8fa0b8" font-size="9">${mx.toFixed(1)}mm</text><text x="2" y="55" fill="#22c55e" font-size="9">${mn.toFixed(1)}mm</text>`;
}

function renderState(d) {
  $('kind').value = d.kind; $('subject').value = d.subject; $('solver').value = d.solver;
  $('stStep').textContent = d.step;
  $('stRmse').textContent = d.rmse_mm.toFixed(2);
  $('stP95').textContent = d.p95_mm.toFixed(2);
  $('stNorm').textContent = d.kind === 'pelvis' ? d.normal_p50_deg.toFixed(1) + '°' : '—';
  $('stAsp').textContent = d.kind === 'pelvis' ? `${d.aspect_max.toFixed(2)} / ${d.self_x}` : '40x';
  $('stQa').innerHTML = `<span class="${d.qa_pass?'badge-pass':'badge-fail'}">${d.qa_pass?'PASS':'FAIL'}</span> <small>${d.step_ms.toFixed(0)}ms</small>`;
  renderSpark(d.history);
  const box = $('sliders');
  if (box.dataset.key !== `${d.kind}:${d.subject}` || box.children.length !== d.sliders.length) {
    box.dataset.key = `${d.kind}:${d.subject}`;
    box.innerHTML = d.sliders.map(s => `<div class="sl-row">
      <div class="lbl"><span>${s.name}</span><span id="sv_${s.name}">${s.value.toFixed(3)}</span></div>
      <input type="range" id="sr_${s.name}" min="${s.min}" max="${s.max}" step="0.01" value="${s.value}"/>
      <input class="lk" type="checkbox" id="sl_${s.name}" title="Lock slider" ${s.locked?'checked':''}/>
    </div>`).join('');
    d.sliders.forEach(s => {
      $(`sr_${s.name}`).onchange = async e => {
        const res = await fetch(`/api/param?name=${s.name}&value=${e.target.value}`);
        if (res.ok) { renderState(await res.json()); refreshFrame(); }
      };
      $(`sr_${s.name}`).oninput = e => { $(`sv_${s.name}`).textContent = Number(e.target.value).toFixed(3); };
      $(`sl_${s.name}`).onchange = async e => {
        await fetch(`/api/lock?name=${s.name}&locked=${e.target.checked?1:0}`);
      };
    });
  } else {
    d.sliders.forEach(s => {
      const inp = $(`sr_${s.name}`); const lbl = $(`sv_${s.name}`);
      if (inp && document.activeElement !== inp) { inp.value = s.value; lbl.textContent = s.value.toFixed(3); }
    });
  }
}

async function apiJson(url) {
  const res = await fetch(url);
  if (!res.ok) { console.error(url, await res.text()); return null; }
  const d = await res.json(); renderState(d); refreshFrame(); return d;
}

$('kind').onchange = () => apiJson(`/api/select?kind=${$('kind').value}&subject=${$('subject').value}&solver=${$('solver').value}`);
$('subject').onchange = () => apiJson(`/api/select?kind=${$('kind').value}&subject=${$('subject').value}&solver=${$('solver').value}`);
$('solver').onchange = () => apiJson(`/api/select?kind=${$('kind').value}&subject=${$('subject').value}&solver=${$('solver').value}`);
$('btnStep1').onclick = () => apiJson('/api/step?n=1');
$('btnStep10').onclick = () => apiJson('/api/step?n=10');
$('btnReset').onclick = () => apiJson('/api/reset');
$('btnExport').onclick = async () => { const r = await fetch('/api/export'); $('exportOut').value = await r.text(); };
$('viewMode').onchange = refreshFrame;
$('alpha').oninput = () => { $('alphaV').textContent = Math.round($('alpha').value*100)+'%'; refreshFrame(); };
$('wipe').oninput = refreshFrame;
$('btnPlay').onclick = () => {
  playing = !playing;
  $('btnPlay').textContent = playing ? '⏸ Pause' : '▶ Auto-Conform';
  $('btnPlay').className = playing ? 'playing' : 'primary';
};
$('btnBlink').onclick = () => { blinking = !blinking; $('btnBlink').style.borderColor = blinking ? '#f59e0b' : ''; };

setInterval(async () => {
  if (playing && !busy) { busy = true; try { await apiJson('/api/step?n=1'); } finally { busy = false; } }
}, 320);
setInterval(() => { if (blinking) { blinkFlip = !blinkFlip; refreshFrame(); } }, 550);

apiJson('/api/state');
</script>
</body>
</html>
"##;

fn handle_client(mut stream: TcpStream, state: &Arc<Mutex<AppState>>) {
    let mut buf = [0u8; 4096];
    let n = match stream.read(&mut buf) {
        Ok(n) if n > 0 => n,
        _ => return,
    };
    let req = String::from_utf8_lossy(&buf[..n]);
    let first = req.lines().next().unwrap_or("");
    let raw_path = first.split_whitespace().nth(1).unwrap_or("/");
    let (path, qs) = raw_path.split_once('?').unwrap_or((raw_path, ""));
    let q = parse_query(qs);

    match path {
        "/" | "/index.html" => send_response(&mut stream, "200 OK", "text/html; charset=utf-8", INDEX_HTML.as_bytes()),
        "/api/state" => {
            let res = state.lock().expect("lock").stats_json();
            match res {
                Ok(j) => send_response(&mut stream, "200 OK", "application/json", j.as_bytes()),
                Err(e) => send_response(&mut stream, "500 Internal Server Error", "text/plain", e.as_bytes()),
            }
        }
        "/api/select" => {
            let mut st = state.lock().expect("lock");
            if let Some(k) = q.get("kind") {
                st.kind = if k == "body" { "body".to_string() } else { "pelvis".to_string() };
            }
            if let Some(s) = q.get("subject")
                && matches!(s.as_str(), "vicky" | "mandy" | "nicole")
            {
                st.subject = s.clone();
            }
            if let Some(sm) = q.get("solver") {
                let subj = st.subject.clone();
                if st.kind == "pelvis" {
                    if let Ok(p) = st.ensure_pelvis(&subj) {
                        p.mode = if sm == "sliders" {
                            PelvisSolverMode::SlidersOnly
                        } else {
                            PelvisSolverMode::CurvedCageHybrid
                        };
                    }
                } else {
                    #[cfg(feature = "people")]
                    if let Ok(b) = st.ensure_body(&subj) {
                        b.mode = if sm == "sliders" {
                            BodySolverMode::SlidersAndPose
                        } else {
                            BodySolverMode::SlidersPlusResidual
                        };
                    }
                }
            }
            match st.stats_json() {
                Ok(j) => send_response(&mut stream, "200 OK", "application/json", j.as_bytes()),
                Err(e) => send_response(&mut stream, "500 Internal Server Error", "text/plain", e.as_bytes()),
            }
        }
        "/api/step" => {
            let steps = q.get("n").and_then(|v| v.parse::<usize>().ok()).unwrap_or(1).clamp(1, 30);
            let mut st = state.lock().expect("lock");
            let subj = st.subject.clone();
            let res: Result<String, String> = (|| {
                if st.kind == "pelvis" {
                    let p = st.ensure_pelvis(&subj)?;
                    for _ in 0..steps {
                        let _ = p.step_once();
                    }
                } else {
                    #[cfg(feature = "people")]
                    {
                        let b = st.ensure_body(&subj)?;
                        for _ in 0..steps {
                            let _ = b.step_once();
                        }
                    }
                    #[cfg(not(feature = "people"))]
                    return Err("feature `people` required".to_string());
                }
                st.stats_json()
            })();
            match res {
                Ok(j) => send_response(&mut stream, "200 OK", "application/json", j.as_bytes()),
                Err(e) => send_response(&mut stream, "500 Internal Server Error", "text/plain", e.as_bytes()),
            }
        }
        "/api/reset" => {
            let mut st = state.lock().expect("lock");
            let subj = st.subject.clone();
            if st.kind == "pelvis" {
                if let Ok(p) = st.ensure_pelvis(&subj) {
                    p.reset();
                }
            } else {
                #[cfg(feature = "people")]
                if let Ok(b) = st.ensure_body(&subj) {
                    b.reset();
                }
            }
            match st.stats_json() {
                Ok(j) => send_response(&mut stream, "200 OK", "application/json", j.as_bytes()),
                Err(e) => send_response(&mut stream, "500 Internal Server Error", "text/plain", e.as_bytes()),
            }
        }
        "/api/param" => {
            let name = q.get("name").cloned().unwrap_or_default();
            let val = q.get("value").and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
            let mut st = state.lock().expect("lock");
            let subj = st.subject.clone();
            if st.kind == "pelvis" {
                if let Ok(p) = st.ensure_pelvis(&subj) {
                    let _ = p.set_param(&name, val);
                }
            } else {
                #[cfg(feature = "people")]
                if let Ok(b) = st.ensure_body(&subj) {
                    let _ = b.set_slider(&name, val);
                }
            }
            match st.stats_json() {
                Ok(j) => send_response(&mut stream, "200 OK", "application/json", j.as_bytes()),
                Err(e) => send_response(&mut stream, "500 Internal Server Error", "text/plain", e.as_bytes()),
            }
        }
        "/api/lock" => {
            let name = q.get("name").cloned().unwrap_or_default();
            let locked = q.get("locked").is_some_and(|v| v == "1" || v == "true");
            let mut st = state.lock().expect("lock");
            let subj = st.subject.clone();
            if st.kind == "pelvis" {
                if let Ok(p) = st.ensure_pelvis(&subj) {
                    let _ = p.locks.from_name(&name, locked);
                }
            } else {
                #[cfg(feature = "people")]
                if let Ok(b) = st.ensure_body(&subj) {
                    let _ = b.set_lock(&name, locked);
                }
            }
            send_response(&mut stream, "200 OK", "application/json", b"{\"ok\":true}");
        }
        "/api/frame" => {
            let mode = parse_overlay(&q);
            let size = q.get("size").and_then(|v| v.parse::<usize>().ok()).unwrap_or(280).clamp(128, 480);
            let mut st = state.lock().expect("lock");
            let subj = st.subject.clone();
            let frame_res: Result<ComparatorFrame, String> = if st.kind == "pelvis" {
                st.ensure_pelvis(&subj).map(|p| p.render_frame(mode, size))
            } else {
                #[cfg(feature = "people")]
                {
                    st.ensure_body(&subj).map(|b| b.render_frame(mode, size))
                }
                #[cfg(not(feature = "people"))]
                Err("feature `people` required".to_string())
            };
            match frame_res.and_then(|f| frame_to_png_bytes(&f)) {
                Ok(png) => send_response(&mut stream, "200 OK", "image/png", &png),
                Err(e) => send_response(&mut stream, "500 Internal Server Error", "text/plain", e.as_bytes()),
            }
        }
        "/api/export" => {
            let mut st = state.lock().expect("lock");
            let subj = st.subject.clone();
            let txt = if st.kind == "pelvis" {
                st.ensure_pelvis(&subj).map(|p| p.export_params_json())
            } else {
                #[cfg(feature = "people")]
                {
                    st.ensure_body(&subj).map(|b| b.export_recipe_text())
                }
                #[cfg(not(feature = "people"))]
                Err("feature `people` required".to_string())
            };
            match txt {
                Ok(t) => send_response(&mut stream, "200 OK", "text/plain; charset=utf-8", t.as_bytes()),
                Err(e) => send_response(&mut stream, "500 Internal Server Error", "text/plain", e.as_bytes()),
            }
        }
        _ => send_response(&mut stream, "404 Not Found", "text/plain", b"not found"),
    }
}

fn run_batch(refs_dir: &Path, out_dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(out_dir).map_err(|e| format!("mkdir failed: {e}"))?;

    println!("=== CURVED-HOST PELVIS LIVE CONFORMER (60 steps, multi-view + Nicolet) ===");
    for subj in ["vicky", "mandy", "nicole"] {
        let obj = refs_dir.join(format!("pelvis_{subj}.obj"));
        let mesh = SimpleObjMesh::from_obj_file(&obj)?;
        let mut conf = PelvisLiveConformer::new(subj, mesh, subject_scale(subj));
        let s0 = conf.last_stats.clone();
        save_frame(&out_dir.join(format!("pelvis_{subj}_before_ghost.png")), &conf.render_frame(OverlayMode::GhostAlpha(0.45), 320))?;
        save_frame(&out_dir.join(format!("pelvis_{subj}_before_heatmap.png")), &conf.render_frame(OverlayMode::ErrorHeatmap, 320))?;

        for _ in 0..60 {
            let _ = conf.step_once();
        }
        let s1 = conf.last_stats.clone();
        save_frame(&out_dir.join(format!("pelvis_{subj}_after_ghost.png")), &conf.render_frame(OverlayMode::GhostAlpha(0.45), 320))?;
        save_frame(&out_dir.join(format!("pelvis_{subj}_after_heatmap.png")), &conf.render_frame(OverlayMode::ErrorHeatmap, 320))?;
        save_frame(&out_dir.join(format!("pelvis_{subj}_after_wipe.png")), &conf.render_frame(OverlayMode::SplitWipe(0.5), 320))?;

        println!(
            "PELVIS {:<6} rmse={:.2}->{:.2}mm p95={:.2}->{:.2}mm s->t={:.2} t->s={:.2} n_p50={:.1}°->{:.1}° asp={:.2}/{:.2} dih={:.1}° sx={} rim={:.3} sym={:.3} qa={} step_ms={:.1}",
            subj, s0.rmse_mm, s1.rmse_mm, s0.p95_mm, s1.p95_mm, s1.src_to_tgt_mm, s1.tgt_to_src_mm,
            s0.normal_p50_deg, s1.normal_p50_deg, s1.aspect_p99, s1.aspect_max, s1.dihedral_max_deg,
            s1.self_intersections, s1.rim_max_mm, s1.sym_max_mm, if s1.qa_pass { "PASS" } else { "FAIL" }, s1.step_ms
        );
        let export_json = out_dir.join(format!("pelvis_{subj}_params.json"));
        std::fs::write(export_json, conf.export_params_json()).map_err(|e| e.to_string())?;
    }

    #[cfg(feature = "people")]
    {
        println!("\n=== WHOLE-BODY 19-SLIDER LIVE CONFORMER (12 steps, pose + sliders + residual) ===");
        for subj in ["vicky", "mandy"] {
            let obj = refs_dir.join(format!("body_{subj}.obj"));
            let mesh = SimpleObjMesh::from_obj_file(&obj)?;
            let mut conf = WholeBodyLiveConformer::new(subj, mesh, 0.0)?;
            conf.mode = BodySolverMode::SlidersPlusResidual;
            let s0 = conf.last_stats.clone();
            save_frame(&out_dir.join(format!("body_{subj}_before_ghost.png")), &conf.render_frame(OverlayMode::GhostAlpha(0.45), 320))?;
            for _ in 0..12 {
                let _ = conf.step_once();
            }
            let s1 = conf.last_stats.clone();
            save_frame(&out_dir.join(format!("body_{subj}_after_ghost.png")), &conf.render_frame(OverlayMode::GhostAlpha(0.45), 320))?;
            save_frame(&out_dir.join(format!("body_{subj}_after_heatmap.png")), &conf.render_frame(OverlayMode::ErrorHeatmap, 320))?;
            println!(
                "BODY   {:<6} rmse={:.2}->{:.2}mm p95={:.2}->{:.2}mm s->t={:.2} t->s={:.2} arm_drop={:.1}° arm_fwd={:.1}° leg_spread={:.1}° mass={:.1}kg step_ms={:.0}",
                subj, s0.rmse_mm, s1.rmse_mm, s0.p95_mm, s1.p95_mm, s1.src_to_tgt_mm, s1.tgt_to_src_mm,
                conf.arm_drop_deg, conf.arm_fwd_deg, conf.leg_spread_deg, conf.recipe.mass_kg.unwrap_or(64.0), s1.step_ms
            );
            let export_txt = out_dir.join(format!("body_{subj}_recipe.txt"));
            std::fs::write(export_txt, conf.export_recipe_text()).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let refs_dir = PathBuf::from(
        arg_val(&args, "--refs-dir").unwrap_or_else(|| "/tmp/genny-live-conformer/refs".to_string()),
    );
    if args.iter().any(|a| a == "--batch") {
        let out_dir = PathBuf::from(
            arg_val(&args, "--out-dir").unwrap_or_else(|| "/tmp/genny-live-conformer/renders".to_string()),
        );
        return match run_batch(&refs_dir, &out_dir) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("batch error: {e}");
                ExitCode::from(1)
            }
        };
    }

    let port: u16 = arg_val(&args, "--port").and_then(|v| v.parse().ok()).unwrap_or(8765);
    let addr = format!("127.0.0.1:{port}");
    let listener = match TcpListener::bind(&addr) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("failed to bind {addr}: {e}");
            return ExitCode::from(1);
        }
    };
    let state = Arc::new(Mutex::new(AppState::new(refs_dir.clone())));
    println!("Genny Live Conformer running at http://{addr} (refs: {})", refs_dir.display());
    for stream in listener.incoming() {
        match stream {
            Ok(s) => handle_client(s, &state),
            Err(e) => eprintln!("accept error: {e}"),
        }
    }
    ExitCode::SUCCESS
}
