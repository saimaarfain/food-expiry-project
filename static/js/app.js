// ── Weather ───────────────────────────────────────────────────────
async function fetchWeather(lat, lon) {
  const badge = document.getElementById('weather-status');
  const nb    = document.getElementById('nav-weather');
  if (badge) badge.textContent = 'Fetching live weather...';
  const url = (lat && lon) ? `/api/weather?lat=${lat}&lon=${lon}` : '/api/weather';
  try {
    const data = await (await fetch(url)).json();
    const tempEl = document.getElementById('temperature');
    const humEl  = document.getElementById('humidity');
    if (tempEl) tempEl.value = data.temperature;
    if (humEl)  humEl.value  = data.humidity;
    const th = document.getElementById('temp-hint');
    const hh = document.getElementById('hum-hint');
    if (th) th.textContent = `Live: ${data.temperature}°C`;
    if (hh) hh.textContent = `Live: ${data.humidity}%`;
    if (badge) { badge.textContent = `🌡 ${data.temperature}°C · 💧${data.humidity}% · Live weather`; badge.style.color = '#22c55e'; }
    if (nb)    nb.textContent = `🌡 ${data.temperature}°C · 💧${data.humidity}%`;
  } catch(e) {
    if (badge) badge.textContent = 'Weather unavailable — enter manually';
  }
}

function initWeather() {
  if (navigator.geolocation) {
    navigator.geolocation.getCurrentPosition(
      p => fetchWeather(p.coords.latitude, p.coords.longitude),
      ()  => fetchWeather(null, null)
    );
  } else fetchWeather(null, null);
}

const rb = document.getElementById('refresh-weather');
if (rb) rb.addEventListener('click', () => {
  if (navigator.geolocation) {
    navigator.geolocation.getCurrentPosition(
      p => fetchWeather(p.coords.latitude, p.coords.longitude),
      ()  => fetchWeather(null, null)
    );
  } else fetchWeather(null, null);
});

// ── Facts ticker ──────────────────────────────────────────────────
async function loadFacts() {
  try {
    const data = await (await fetch('/api/facts')).json();
    const el   = document.getElementById('ticker-track');
    if (el && data.facts) el.textContent = data.facts.join('   ·   ');
  } catch(e) {}
}

// ── Facts grid ────────────────────────────────────────────────────
async function loadFactsGrid() {
  const grid = document.getElementById('facts-grid');
  if (!grid) return;
  try {
    const data = await (await fetch('/api/facts')).json();
    grid.innerHTML = (data.facts||[]).map(f => `
      <div class="fact-card">${f}</div>
    `).join('');
  } catch(e) {}
}

// ── Food info ─────────────────────────────────────────────────────
async function loadFoodInfo(foodName) {
  try {
    const data = await (await fetch(`/api/food_info/${foodName}`)).json();
    const emojiEl   = document.getElementById('food-emoji');
    const nameEl    = document.getElementById('food-meta-name');
    const catEl     = document.getElementById('ftag-cat');
    const cuisEl    = document.getElementById('ftag-cuis');
    const fillEl    = document.getElementById('perish-fill');
    const valEl     = document.getElementById('perish-val');

    if (emojiEl) { emojiEl.style.transform = 'scale(1.3)'; setTimeout(()=>emojiEl.style.transform='scale(1)',300); emojiEl.textContent = data.emoji || '🍽'; }
    if (nameEl)  nameEl.textContent  = foodName.replace(/_/g,' ');
    if (catEl)   catEl.textContent   = (data.category||'').replace(/_/g,' ');
    if (cuisEl)  cuisEl.textContent  = data.cuisine || '';

    const pct   = Math.round((data.perishability||0.5)*100);
    const color = pct > 70 ? '#ef4444' : pct > 40 ? '#f59e0b' : '#22c55e';
    if (fillEl) { fillEl.style.width = pct+'%'; fillEl.style.background = color; }
    if (valEl)  { valEl.textContent = pct+'%'; valEl.style.color = color; }
  } catch(e) {}
}

function onFoodChange() {
  const val = document.getElementById('food_item').value;
  if (val) loadFoodInfo(val);
}

// ── Storage buttons ───────────────────────────────────────────────
document.querySelectorAll('.storage-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.storage-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    const si = document.getElementById('storage_type');
    if (si) si.value = btn.dataset.value;
  });
});

function setCO2(v) { const el = document.getElementById('co2_level'); if (el) el.value = v; }

// ── NLP ───────────────────────────────────────────────────────────
const nlpInput  = document.getElementById('nlp-input');
const nlpResult = document.getElementById('nlp-result');
if (nlpInput) {
  let t;
  nlpInput.addEventListener('input', () => {
    clearTimeout(t);
    const q = nlpInput.value.trim();
    if (q.length < 2) { if(nlpResult) nlpResult.textContent=''; return; }
    t = setTimeout(async () => {
      try {
        const data = await (await fetch('/api/resolve_food',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({query:q})})).json();
        if (data.found && data.resolved) {
          const sel = document.getElementById('food_item');
          if (sel) sel.value = data.resolved;
          if (nlpResult) { nlpResult.textContent = `✓ Matched: ${data.display}`; nlpResult.style.color='#22c55e'; }
          loadFoodInfo(data.resolved);
        } else {
          if (nlpResult) { nlpResult.textContent = 'No match — please select from list below'; nlpResult.style.color='#f59e0b'; }
        }
      } catch(e){}
    }, 400);
  });
}

// ── Predict ───────────────────────────────────────────────────────
async function predict() {
  const btn = document.getElementById('predict-btn');
  const txt = document.getElementById('btn-text');
  if (btn) btn.classList.add('loading');
  if (txt) txt.textContent = '⏳ Predicting...';

  const payload = {
    food_item:    document.getElementById('food_item').value,
    storage_type: document.getElementById('storage_type').value,
    temperature:  parseFloat(document.getElementById('temperature').value),
    humidity:     parseFloat(document.getElementById('humidity').value),
    co2_level:    parseFloat(document.getElementById('co2_level').value),
  };

  try {
    const res = await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
    if (!res.ok) throw new Error('Server error '+res.status);
    const data = await res.json();
    if (data.error) throw new Error(data.error);
    showResult(data);
    runWhatIf(payload);
  } catch(e) {
    showError(e.message);
  } finally {
    if (btn) btn.classList.remove('loading');
    if (txt) txt.textContent = '🔮 Predict Expiry';
  }
}

function showError(msg) {
  const rc = document.getElementById('result-content');
  const rp = document.getElementById('result-placeholder');
  if (rp) rp.style.display = 'none';
  if (rc) {
    rc.style.display = 'block';
    rc.innerHTML = `<div style="text-align:center;padding:2rem;"><div style="font-size:2rem;margin-bottom:1rem;">⚠️</div><p style="color:#ef4444;font-weight:600;">Prediction Error</p><p style="color:var(--text2);font-size:13px;margin-top:8px;">${msg}</p><p style="color:var(--text2);font-size:12px;margin-top:4px;">Check the VS Code terminal for details</p></div>`;
  }
}

function showResult(data) {
  const rp = document.getElementById('result-placeholder');
  const rc = document.getElementById('result-content');
  if (rp) rp.style.display = 'none';
  if (!rc) return;
  rc.style.display = 'block';

  const { days_remaining, hours_remaining, status, status_info,
          confidence, recommendations, storage_tip,
          perishability_index, food_category, food_cuisine,
          emoji, input_echo } = data;

  const si  = status_info || {color:'#22c55e',icon:'✓',message:'Safe to consume'};
  const emo = emoji || '🍽';

  rc.innerHTML = `
    <div style="display:flex;align-items:center;gap:12px;margin-bottom:1rem;">
      <div style="font-size:2.5rem;line-height:1;">${emo}</div>
      <div>
        <div class="status-badge" style="background:${si.color}22;color:${si.color};border:1px solid ${si.color}55;width:auto;">
          <span>${si.icon}</span><span>${(status||'fresh').toUpperCase()}</span>
          <span style="margin-left:8px;font-size:11px;opacity:.8;">${confidence}% confident</span>
        </div>
        <div style="font-size:12px;color:var(--text2);margin-top:3px;text-transform:capitalize;">${(input_echo.food||'').replace(/_/g,' ')} · ${food_category||''} · ${food_cuisine||''}</div>
      </div>
    </div>

    <div class="days-display">
      <span class="days-big" style="color:${si.color}">${days_remaining}</span>
      <div>
        <div class="days-label">days remaining</div>
        <div style="font-size:12px;color:var(--text2)">~${hours_remaining} hours</div>
      </div>
    </div>

    <div class="freshness-bar-wrap">
      <div class="freshness-bar" id="freshness-bar" style="background:${si.color};width:0%"></div>
    </div>
    <p class="status-msg">${si.message}</p>

    <div class="tags-row">
      <span class="tag">🌡 ${input_echo.temperature}°C</span>
      <span class="tag">💧${input_echo.humidity}%</span>
      <span class="tag">💨${input_echo.co2} ppm CO₂</span>
      <span class="tag">📦 ${(input_echo.storage||'').replace(/_/g,' ')}</span>
      <span class="tag">⚡ Perishability: ${perishability_index}</span>
    </div>

    <div class="tips-section">
      ${(recommendations||[]).map(r=>`<div class="tip">💡 ${r}</div>`).join('')}
      ${storage_tip?`<div class="tip storage-tip">📦 ${storage_tip}</div>`:''}
    </div>
  `;

  setTimeout(()=>{
    const bar = document.getElementById('freshness-bar');
    if (bar) bar.style.width = Math.min(100,(days_remaining/30)*100)+'%';
  },100);
}

// ── What-If ───────────────────────────────────────────────────────
async function runWhatIf(payload) {
  const section = document.getElementById('whatif-section');
  const body    = document.getElementById('whatif-body');
  if (!section||!body) return;
  section.style.display = 'block';
  body.innerHTML = '<p style="color:var(--text2);font-size:13px;padding:.5rem 0;">Simulating all storage scenarios...</p>';
  try {
    const data = await (await fetch('/api/whatif',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)})).json();
    const best = data.scenarios?.[0]?.days || 0;
    body.innerHTML = (data.scenarios||[]).map(s=>`
      <div class="whatif-row">
        <span class="whatif-storage">${s.storage.replace(/_/g,' ')}</span>
        <span style="font-size:11px;color:var(--text2)">${s.temp}°C</span>
        <div style="flex:1;background:var(--bg3);border-radius:4px;height:5px;overflow:hidden;margin:0 8px">
          <div style="height:100%;border-radius:4px;background:${s.color};width:${best>0?Math.round((s.days/best)*100):0}%;transition:width .8s ease"></div>
        </div>
        <span class="whatif-days" style="color:${s.color}">${s.days}d</span>
        <span class="whatif-badge" style="background:${s.color}22;color:${s.color}">${s.status}</span>
      </div>
    `).join('');
  } catch(e) {
    body.innerHTML = '<p style="color:#ef4444;font-size:13px;">Could not load scenarios.</p>';
  }
}

// ── Batch ─────────────────────────────────────────────────────────
function getFoodOptions() {
  return Array.from(document.getElementById('food_item').options)
    .map(o=>`<option value="${o.value}">${o.text}</option>`).join('');
}

function addBatchRow(foodVal) {
  const container = document.getElementById('batch-rows');
  if (!container) return;
  const row = document.createElement('div');
  row.className = 'batch-row';
  row.innerHTML = `
    <select class="batch-food">${getFoodOptions()}</select>
    <input type="number" class="batch-temp" placeholder="Temp °C" value="25" min="-20" max="60">
    <input type="number" class="batch-hum"  placeholder="Humid %" value="65" min="0" max="100">
    <select class="batch-storage">
      <option value="refrigerator">Refrigerator</option>
      <option value="counter" selected>Counter</option>
      <option value="pantry">Pantry</option>
      <option value="freezer">Freezer</option>
      <option value="airtight_container">Airtight</option>
    </select>
    <button onclick="this.parentElement.remove()" class="remove-row-btn">✕</button>
  `;
  if (foodVal) row.querySelector('.batch-food').value = foodVal;
  container.appendChild(row);
}

function addBatchPreset(type) {
  const presets = {
    kitchen: ['milk','eggs','bread','tomato','onion','potato'],
    indian:  ['rice_cooked','dal','chicken_curry','chapati','yogurt','sambar'],
  };
  (presets[type]||[]).forEach(f => addBatchRow(f));
}

async function runBatch() {
  const rows = document.querySelectorAll('.batch-row');
  if (!rows.length) { alert('Add at least one food item first.'); return; }
  const items = Array.from(rows).map(r=>({
    food_item:    r.querySelector('.batch-food').value,
    temperature:  parseFloat(r.querySelector('.batch-temp').value),
    humidity:     parseFloat(r.querySelector('.batch-hum').value),
    co2_level:    parseFloat(document.getElementById('co2_level')?.value||800),
    storage_type: r.querySelector('.batch-storage').value,
  }));
  const re = document.getElementById('batch-results');
  if (re) re.innerHTML = '<p style="color:var(--text2);font-size:13px;">Analysing all items...</p>';
  try {
    const data = await (await fetch('/api/batch',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({items})})).json();
    const EMOJIS = {fresh:'✅',warning:'⚠️',critical:'🔴',expired:'⛔'};
    if (re) re.innerHTML = `
      <div style="border-top:1px solid var(--border);margin-top:1rem;padding-top:1rem;">
        <p style="font-size:12px;color:var(--text2);margin-bottom:.75rem;">Results sorted by expiry (soonest first):</p>
        ${(data.results||[]).map(r=>`
          <div class="batch-result-row">
            <span class="batch-icon" style="background:${r.color}22;color:${r.color};font-size:15px;">${EMOJIS[r.status]||'?'}</span>
            <span class="batch-food-name">${(r.food||'').replace(/_/g,' ')}</span>
            <span class="batch-days" style="color:${r.color};font-size:1.1rem;font-weight:800">${r.days!==undefined?r.days+'d':'err'}</span>
            <span class="batch-status-badge" style="background:${r.color}22;color:${r.color}">${r.status||'error'}</span>
          </div>
        `).join('')}
      </div>`;
  } catch(e) {
    if (re) re.innerHTML = '<p style="color:#ef4444;font-size:13px;">Batch analysis failed. Check terminal.</p>';
  }
}

// ── Tabs ──────────────────────────────────────────────────────────
function switchTab(tab) {
  document.querySelectorAll('.tab-btn').forEach(b=>b.classList.remove('active'));
  document.querySelectorAll('.tab-pane').forEach(p=>p.classList.remove('active'));
  const btn = document.querySelector(`.tab-btn[data-tab="${tab}"]`);
  const pane = document.getElementById(`tab-${tab}`);
  if (btn)  btn.classList.add('active');
  if (pane) pane.classList.add('active');
}

// ── Init ──────────────────────────────────────────────────────────
initWeather();
loadFacts();
loadFactsGrid();
onFoodChange();