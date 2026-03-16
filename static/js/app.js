/* ── FaceMaskAI – Main Frontend JS ──────────────────────────── */
let socket = null;
let latestDetections = [];
let uploadDetections = [];
let resultImageNaturalW = 0, resultImageNaturalH = 0;
let alarmActive = false;
let _beepInterval = 2000;
let _beepTimeout = null;
let _audioCtx = null;

function initSocket() {
  socket = io('/live', { transports: ['websocket', 'polling'] });
  socket.on('connect', () => { document.getElementById('connection-dot').classList.remove('disconnected'); });
  socket.on('disconnect', () => { document.getElementById('connection-dot').classList.add('disconnected'); });
  socket.on('stats_update', (data) => {
    updateStats(data);
    latestDetections = data.detections || [];
    updateDetectionList(latestDetections);
    updateAlarmUI(data.alarm);
    document.getElementById('fps-badge').textContent = (data.fps || 0).toFixed(1) + ' FPS';
  });
  socket.on('reveal_result', (data) => { showRevealModal(data); });
}

function updateStats(data) {
  setEl('stat-total', data.total);
  setEl('stat-masked', data.masked);
  setEl('stat-unmasked', data.unmasked);
  setEl('stat-avg', (data.avg_compliance || 0).toFixed(0) + '%');
}
function setEl(id, val) { const e = document.getElementById(id); if (e) e.textContent = val; }

function updateDetectionList(dets) {
  const list = document.getElementById('detection-list');
  if (!dets || !dets.length) { list.innerHTML = '<p class="empty-hint">No persons detected...</p>'; return; }
  list.innerHTML = dets.map(d => {
    const isOk = d.compliance_pct >= 50;
    const revealBtn = (d.has_mask && d.compliance_pct >= 50) ? `onclick="requestReveal(${d.track_id})"` : '';
    const revealHint = (d.has_mask && d.compliance_pct >= 50) ? '<span style="color:#eab308;font-size:0.68rem">🔍</span>' : '';
    return `<div class="det-item ${isOk ? 'compliant' : 'violation'} ${!isOk ? 'alarm-pulse' : ''}" ${revealBtn} title="${isOk ? 'Click to reveal identity' : 'Mask violation!'}">
      <span class="det-badge ${isOk ? 'green' : 'red'}">#${d.track_id}</span>
      <span class="det-name">${d.name || 'Unknown'}</span>
      <span class="det-pct" style="color:${isOk ? 'var(--green)' : 'var(--red)'}">${d.compliance_pct.toFixed(0)}%</span>
      ${revealHint}
    </div>`;
  }).join('');
}

function updateAlarmUI(active) {
  alarmActive = active;
  const badge = document.getElementById('alarm-indicator');
  const flash = document.getElementById('alarm-flash');
  if (active) {
    badge.textContent = '🚨 ALARM ACTIVE'; badge.className = 'alarm-badge on';
    if (flash) flash.classList.add('active');
    playBeepIfNeeded();
  } else {
    badge.textContent = '🔕 ALARM OFF'; badge.className = 'alarm-badge off';
    if (flash) flash.classList.remove('active');
    stopBeep();
  }
}

function getAudioCtx() {
  if (!_audioCtx) _audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  return _audioCtx;
}
function playBeep() {
  try {
    const ctx = getAudioCtx();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.connect(gain); gain.connect(ctx.destination);
    osc.frequency.value = 880; osc.type = 'sine';
    gain.gain.setValueAtTime(0, ctx.currentTime);
    gain.gain.linearRampToValueAtTime(0.4, ctx.currentTime + 0.02);
    gain.gain.linearRampToValueAtTime(0, ctx.currentTime + 0.3);
    osc.start(ctx.currentTime); osc.stop(ctx.currentTime + 0.35);
  } catch (e) { }
}
function playBeepIfNeeded() {
  if (!alarmActive) return;
  playBeep();
  clearTimeout(_beepTimeout);
  _beepTimeout = setTimeout(playBeepIfNeeded, _beepInterval);
}
function stopBeep() { clearTimeout(_beepTimeout); }

function initClickOverlay() {
  const img = document.getElementById('live-feed');
  const canvas = document.getElementById('click-overlay');
  if (!img || !canvas) return;
  function syncCanvas() {
    canvas.width = img.offsetWidth; canvas.height = img.offsetHeight;
    canvas.style.width = img.offsetWidth + 'px'; canvas.style.height = img.offsetHeight + 'px';
  }
  img.addEventListener('load', syncCanvas);
  window.addEventListener('resize', syncCanvas);
  syncCanvas();
  canvas.addEventListener('click', (e) => {
    const rect = canvas.getBoundingClientRect();
    const cx = (e.clientX - rect.left) / rect.width;
    const cy = (e.clientY - rect.top) / rect.height;
    const fw = img.naturalWidth || 1280, fh = img.naturalHeight || 720;
    const px = cx * fw, py = cy * fh;
    for (const d of latestDetections) {
      if (!d.has_mask || d.compliance_pct < 50) continue;
      const [x1, y1, x2, y2] = d.bbox;
      if (px >= x1 && px <= x2 && py >= y1 && py <= y2) { requestReveal(d.track_id); break; }
    }
  });
}

function requestReveal(trackId) {
  if (socket && socket.connected) {
    socket.emit('click_reveal', { track_id: trackId });
  } else {
    fetch('/reveal_face', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ track_id: trackId })
    }).then(r => r.json()).then(showRevealModal);
  }
}

function showRevealModal(data) {
  if (!data.success) { console.warn('Reveal failed:', data.error); return; }
  const old = document.getElementById('reveal-modal'); if (old) old.remove();
  const modal = document.createElement('div');
  modal.id = 'reveal-modal'; modal.className = 'modal-overlay';
  modal.innerHTML = `<div class="modal-box">
    <button class="modal-close" onclick="document.getElementById('reveal-modal').remove()">✕</button>
    <div class="modal-title">🔍 Face Identity Reveal</div>
    <img src="data:image/jpeg;base64,${data.side_by_side_b64}" class="modal-sbs-img" alt="Side-by-Side">
    <div class="modal-meta">
      <span><strong>Identity:</strong> ${data.name || 'Unknown'}</span>
      ${data.confidence > 0 ? `<span><strong>Confidence:</strong> ${data.confidence}%</span>` : ''}
      <span><strong>Method:</strong> ${data.method}</span>
      <span><strong>Track #${data.track_id}</strong></span>
    </div>
    <div style="margin-top:10px;display:flex;gap:8px">
      <div style="flex:1;text-align:center"><p style="font-size:0.7rem;color:var(--text2);margin-bottom:4px">MASKED</p>
        <img src="data:image/jpeg;base64,${data.original_b64}" style="width:100%;border-radius:6px" alt="Masked">
      </div>
      <div style="flex:1;text-align:center"><p style="font-size:0.7rem;color:var(--text2);margin-bottom:4px">REVEALED</p>
        <img src="data:image/jpeg;base64,${data.revealed_b64}" style="width:100%;border-radius:6px" alt="Revealed">
      </div>
    </div>
  </div>`;
  document.body.appendChild(modal);
  // Side panel
  const card = document.getElementById('reveal-card');
  if (card) {
    card.style.display = 'block';
    document.getElementById('reveal-sbs').src = `data:image/jpeg;base64,${data.side_by_side_b64}`;
    document.getElementById('reveal-info').innerHTML = `<strong>${data.name}</strong>${data.confidence > 0 ? ' Confidence: ' + data.confidence + '%<br>' : ''}Method: ${data.method}`;
  }
  modal.addEventListener('click', e => { if (e.target === modal) modal.remove(); });
}
function closeReveal() { document.getElementById('reveal-card').style.display = 'none'; }

document.querySelectorAll('.tab[data-tab]').forEach(btn => {
  btn.addEventListener('click', () => {
    const tab = btn.getAttribute('data-tab');
    document.querySelectorAll('.tab[data-tab]').forEach(t => t.classList.remove('active'));
    document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
    btn.classList.add('active');
    const tc = document.getElementById('tab-' + tab); if (tc) tc.classList.add('active');
    if (tab === 'camera') { const f = document.getElementById('live-feed'); if (!f.src.endsWith('/video_feed')) f.src = '/video_feed'; }
  });
});

function stopCamera() {
  fetch('/stop_camera', { method: 'POST' });
  // FIX: hide img and show placeholder instead of broken image
  const feed = document.getElementById('live-feed');
  const wrapper = document.getElementById('video-wrapper');
  feed.style.display = 'none';
  feed.src = '';
  // Create or show placeholder
  let ph = document.getElementById('camera-placeholder');
  if (!ph) {
    ph = document.createElement('div');
    ph.id = 'camera-placeholder';
    ph.style.cssText = 'width:100%;min-height:400px;display:flex;flex-direction:column;align-items:center;justify-content:center;background:#0a0c10;color:#555;gap:12px;';
    ph.innerHTML = '<span style="font-size:3rem">📷</span><p style="font-size:0.9rem">Camera stopped</p><p style="font-size:0.75rem;color:#3a3f50">Click Start Camera to resume</p>';
    wrapper.appendChild(ph);
  }
  ph.style.display = 'flex';
  document.getElementById('btn-stop-camera').style.display = 'none';
  document.getElementById('btn-start-camera').style.display = 'inline-flex';
}
function startCamera() {
  const feed = document.getElementById('live-feed');
  feed.style.display = 'block';
  feed.src = '/video_feed';
  const ph = document.getElementById('camera-placeholder');
  if (ph) ph.style.display = 'none';
  document.getElementById('btn-stop-camera').style.display = 'inline-flex';
  document.getElementById('btn-start-camera').style.display = 'none';
}
function toggleAlarm() {
  fetch('/api/toggle_alarm', { method: 'POST' }).then(r => r.json()).then(d => updateAlarmUI(d.alarm_active));
}
function exportLogs() { window.location.href = '/export_logs'; }

const uploadZone = document.getElementById('upload-zone');
if (uploadZone) {
  uploadZone.addEventListener('dragover', e => { e.preventDefault(); uploadZone.classList.add('drag-over'); });
  uploadZone.addEventListener('dragleave', () => uploadZone.classList.remove('drag-over'));
  uploadZone.addEventListener('drop', e => {
    e.preventDefault(); uploadZone.classList.remove('drag-over');
    if (e.dataTransfer.files.length) handleUpload(e.dataTransfer.files[0]);
  });
}

async function handleUpload(file) {
  if (!file) return;
  document.getElementById('upload-progress').style.display = 'block';
  document.getElementById('upload-result').style.display = 'none';
  document.getElementById('progress-fill').style.width = '20%';
  document.getElementById('progress-text').textContent = 'Uploading...';
  const formData = new FormData();
  formData.append('file', file);
  try {
    document.getElementById('progress-fill').style.width = '60%';
    document.getElementById('progress-text').textContent = 'Processing...';
    const resp = await fetch('/upload', { method: 'POST', body: formData });
    const data = await resp.json();
    document.getElementById('progress-fill').style.width = '100%';
    document.getElementById('progress-text').textContent = 'Done!';
    setTimeout(() => { document.getElementById('upload-progress').style.display = 'none'; showUploadResult(data); }, 400);
  } catch (e) { document.getElementById('progress-text').textContent = 'Error: ' + e.message; }
}

function showUploadResult(data) {
  const resultEl = document.getElementById('upload-result');
  resultEl.style.display = 'block';
  if (data.type === 'image') {
    const img = document.getElementById('result-image');
    img.style.display = 'block';
    img.src = 'data:image/jpeg;base64,' + data.image_b64;
    img.onload = () => {
      resultImageNaturalW = img.naturalWidth; resultImageNaturalH = img.naturalHeight;
      drawResultOverlay(data.detections);
    };
    uploadDetections = data.detections || [];
    const alarm = data.alarm ? '🚨 VIOLATION' : '✅ Compliant';
    document.getElementById('upload-stats').innerHTML =
      `<div class="upload-stat-item"><strong>${data.total}</strong><span>Persons</span></div>
       <div class="upload-stat-item"><strong style="color:var(--${data.alarm ? 'red' : 'green'})">${alarm}</strong><span>Status</span></div>
       ${(data.detections || []).map(d => `<div class="upload-stat-item"><strong style="color:${d.compliance_pct >= 50 ? 'var(--green)' : 'var(--red)'}">${d.compliance_pct.toFixed(0)}%</strong><span>#${d.track_id} ${d.name || '?'}</span></div>`).join('')}`;
    document.getElementById('video-thumbnails').style.display = 'none';
    if (data.alarm) playBeep();
  } else {
    document.getElementById('result-image').style.display = 'none';
    document.getElementById('upload-stats').innerHTML =
      `<div class="upload-stat-item"><strong>${data.frames_processed}</strong><span>Frames</span></div>
       <div class="upload-stat-item"><strong>${data.total_detections}</strong><span>Detections</span></div>
       <div class="upload-stat-item"><strong style="color:var(--red)">${data.violations}</strong><span>Violations</span></div>
       <div class="upload-stat-item"><strong>${data.avg_compliance.toFixed(0)}%</strong><span>Avg Compliance</span></div>`;
    const strip = document.getElementById('video-thumbnails');
    strip.innerHTML = (data.sample_frames || []).map(f => `<img src="data:image/jpeg;base64,${f}" alt="frame">`).join('');
    strip.style.display = 'flex';
  }
}

function drawResultOverlay(dets) {
  const canvas = document.getElementById('result-overlay');
  const img = document.getElementById('result-image');
  if (!canvas || !img) return;
  const rect = img.getBoundingClientRect();
  canvas.width = rect.width; canvas.height = rect.height;
  canvas.style.width = rect.width + 'px'; canvas.style.height = rect.height + 'px';
  if (!dets || !dets.length) return;
  const sx = rect.width / (resultImageNaturalW || 1280);
  const sy = rect.height / (resultImageNaturalH || 720);
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  dets.forEach(d => {
    const [x1, y1, x2, y2] = d.bbox;
    const bx1 = x1 * sx, by1 = y1 * sy, bw = (x2 - x1) * sx, bh = (y2 - y1) * sy;
    const isOk = d.compliance_pct >= 50;
    ctx.strokeStyle = isOk ? 'rgba(34,197,94,0.9)' : 'rgba(239,68,68,0.9)';
    ctx.fillStyle = isOk ? 'rgba(34,197,94,0.08)' : 'rgba(239,68,68,0.08)';
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.roundRect(bx1, by1, bw, bh, 5); ctx.fill(); ctx.stroke();
    ctx.fillStyle = 'rgba(0,0,0,0.72)'; ctx.fillRect(bx1, by1 - 22, bw, 22);
    ctx.fillStyle = '#fff'; ctx.font = '11px Segoe UI,sans-serif';
    ctx.fillText(`#${d.track_id} ${d.name || 'Unknown'}`, bx1 + 4, by1 - 7);
    ctx.fillStyle = ctx.strokeStyle;
    ctx.fillText(`${d.compliance_pct.toFixed(0)}%`, bx1 + bw - 30, by1 - 7);
    if (d.has_mask && d.compliance_pct >= 50) {
      ctx.fillStyle = 'rgba(234,179,8,0.9)'; ctx.font = '10px Segoe UI,sans-serif';
      ctx.fillText('click to reveal', bx1 + 4, by1 + bh + 13);
    }
  });
  canvas.onclick = e => {
    const r = canvas.getBoundingClientRect();
    const cx = e.clientX - r.left, cy = e.clientY - r.top;
    for (const d of dets) {
      if (!d.has_mask || d.compliance_pct < 50) continue;
      const [x1, y1, x2, y2] = d.bbox;
      if (cx >= x1 * sx && cx <= x2 * sx && cy >= y1 * sy && cy <= y2 * sy) { requestUploadReveal(d.track_id); break; }
    }
  };
}

async function requestUploadReveal(trackId) {
  try {
    const resp = await fetch('/reveal_from_upload', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ track_id: trackId })
    });
    showRevealModal(await resp.json());
  } catch (e) { console.error(e); }
}

function updateThreshold(val) {
  document.getElementById('threshold-val').textContent = val + '%';
  fetch('/api/settings', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ alert_threshold: parseInt(val) }) });
}
function updateAlarmInterval(val) {
  document.getElementById('alarm-val').textContent = val + 's';
  _beepInterval = parseFloat(val) * 1000;
  fetch('/api/settings', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ alarm_interval: parseFloat(val) }) });
}

document.addEventListener('DOMContentLoaded', () => {
  initSocket();
  initClickOverlay();
  fetch('/api/settings').then(r => r.json()).then(s => {
    const ts = document.getElementById('threshold-slider'), as_ = document.getElementById('alarm-slider');
    if (ts) { ts.value = s.alert_threshold; document.getElementById('threshold-val').textContent = s.alert_threshold + '%'; }
    if (as_) { as_.value = s.alarm_interval; document.getElementById('alarm-val').textContent = s.alarm_interval + 's'; }
    _beepInterval = s.alarm_interval * 1000;
  }).catch(() => { });
});
