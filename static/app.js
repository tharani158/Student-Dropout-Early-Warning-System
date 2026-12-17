const $ = (s) => document.querySelector(s);
const statusBox = (node, text, error=false) => { node.textContent=text; node.className=`status${error?' error':''}`; };
async function api(path, options={}) { const r=await fetch(path,options); const d=await r.json(); if(!r.ok) throw new Error(d.detail||'Request failed'); return d; }
async function refresh() {
  try {
    const {datasets=[]}=await api('/api/datasets');
    $('#dataset-count').textContent=datasets.length;
    $('#record-count').textContent=datasets.reduce((n,d)=>n+d.rows,0).toLocaleString();
    $('#dataset-list').innerHTML=datasets.length?datasets.map(d=>`<article class="dataset-card"><div><b>${escapeHtml(d.filename)}</b><small>${escapeHtml(d.source)} · ${Math.ceil(d.size_bytes/1024).toLocaleString()} KB</small></div><span class="numbers">${d.rows.toLocaleString()} rows · ${d.columns} columns</span><span class="badge">Validated</span></article>`).join(''):'<div class="empty">No datasets uploaded yet.</div>';
    for(const id of ['dataset-a','dataset-b','preview-select','validation-select']) { const el=$(`#${id}`); const placeholder=id.includes('select')?'Choose dataset':'Select dataset'; const selected=el.value; el.innerHTML=`<option value="">${placeholder}</option>`+datasets.map(d=>`<option value="${d.id}">${escapeHtml(d.filename)} (${escapeHtml(d.source)})</option>`).join(''); if(datasets.some(d=>d.id===selected)) el.value=selected; }
  } catch(e) { console.error(e); }
}
function escapeHtml(s){return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
async function upload(files) {
  const box=$('#upload-status'); box.classList.remove('hidden');
  for (const file of files) {
    try { statusBox(box,`Uploading ${file.name}…`); const form=new FormData(); form.append('file',file); const source=document.querySelector('input[name=source]:checked').value; await api(`/api/datasets/upload?source=${encodeURIComponent(source)}`,{method:'POST',body:form}); statusBox(box,`${file.name} uploaded and inspected successfully.`); }
    catch(e){ statusBox(box,`${file.name}: ${e.message}`,true); }
  }
  await async function loadMlMetrics() {
  const table = $('#ml-comparison-table');
  const plotsGrid = $('#ml-plots-grid');
  if (!table || !plotsGrid) return;
  try {
    const data = await api('/api/ml/metrics');
    const metrics = data.metrics || {};
    const rows = Object.entries(metrics);
    table.innerHTML = `<thead><tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>Specificity</th><th>F1 (Dropout)</th><th>Macro F1</th><th>ROC-AUC</th><th>PR-AUC</th><th>Confusion Matrix (TN/FP/FN/TP)</th></tr></thead><tbody>${rows.map(([name, m]) => {
      const cm = m.confusion_matrix || {};
      return `<tr><td><b>${escapeHtml(name)}</b></td><td>${Number(m.accuracy).toFixed(4)}</td><td>${Number(m.precision_dropout).toFixed(4)}</td><td>${Number(m.recall_dropout).toFixed(4)}</td><td>${Number(m.specificity ?? 0).toFixed(4)}</td><td>${Number(m.f1_dropout).toFixed(4)}</td><td>${Number(m.f1_macro).toFixed(4)}</td><td>${Number(m.roc_auc).toFixed(4)}</td><td>${Number(m.pr_auc).toFixed(4)}</td><td>${cm.tn}/${cm.fp}/${cm.fn}/${cm.tp}</td></tr>`;
    }).join('')}</tbody>`;
    const plotTitles = {
      roc_curves: 'ROC Curves',
      precision_recall_curves: 'Precision-Recall Curves',
      confusion_matrices: 'Confusion Matrices',
      model_comparison: 'Model Comparison'
    };
    plotsGrid.innerHTML = Object.entries(data.plots || {}).map(([key, url]) =>
      `<div class="plot-card"><b>${escapeHtml(plotTitles[key] || key)}</b><img src="${escapeHtml(url)}" alt="${escapeHtml(key)}"></div>`
    ).join('');
  } catch (err) {
    table.innerHTML = `<tbody><tr><td colspan="10">${escapeHtml(err.message)}</td></tr></tbody>`;
  }
}

const predictForm = $('#predict-form');
if (predictForm) {
  predictForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const status = $('#predict-status');
    const output = $('#predict-output');
    const btn = $('#predict-btn');
    status.classList.remove('hidden');
    output.classList.add('hidden');
    statusBox(status, 'Running prediction...');
    btn.disabled = true;
    try {
      const engVal = $('#pred-engagement').value.trim();
      const payload = {
        model_name: $('#pred-model').value,
        age: Number($('#pred-age').value),
        gender: $('#pred-gender').value,
        scholarship: $('#pred-scholarship').value,
        parental_education: $('#pred-parental').value,
        overall_academic_score: Number($('#pred-overall').value),
        latest_semester_score: Number($('#pred-latest').value),
        score_trend: Number($('#pred-trend').value),
        engagement_rate: engVal === '' ? null : Number(engVal),
        financial_stress_flag: $('#pred-financial').value
      };
      const res = await api('/api/ml/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      statusBox(status, `Prediction #${res.prediction_id} saved (${res.prediction_timeframe}).`);
      output.classList.remove('hidden');
      output.innerHTML = `
        <div class="validation-item"><b>Predicted Outcome</b><small>${escapeHtml(res.predicted_label)} (class ${res.predicted_class})</small></div>
        <div class="validation-item"><b>Risk Level</b><small>${riskBadgeHtml(res.risk_level)}</small></div>
        <div class="validation-item"><b>Dropout Probability</b><small>${(res.dropout_probability * 100).toFixed(2)}% (${res.dropout_probability})</small></div>
        <div class="validation-item"><b>Graduate Probability</b><small>${(res.graduate_probability * 100).toFixed(2)}% (${res.graduate_probability})</small></div>
        <div class="validation-item"><b>Model &amp; Version</b><small>${escapeHtml(res.model_used)} · ${escapeHtml(res.model_version)}</small></div>
        <div class="validation-item"><b>Record ID</b><small>#${res.prediction_id}</small></div>
      `;
    } catch (err) {
      statusBox(status, err.message, true);
    } finally {
      btn.disabled = false;
    }
  });
}

function riskBadgeHtml(level) {
  const norm = String(level || '').toLowerCase();
  const cls = norm.includes('high') ? 'high' : (norm.includes('medium') ? 'medium' : 'low');
  return `<span class="risk-badge ${cls}">${escapeHtml(level)}</span>`;
}

const historyState = { limit: 15, offset: 0, total: 0 };

async function loadPredictionHistory() {
  const status = $('#history-status');
  const table = $('#history-table');
  const empty = $('#history-empty');
  const info = $('#history-page-info');
  const prevBtn = $('#history-prev');
  const nextBtn = $('#history-next');
  if (!table) return;

  status.classList.remove('hidden');
  statusBox(status, 'Loading prediction history...');
  empty.classList.add('hidden');

  const params = new URLSearchParams({
    limit: String(historyState.limit),
    offset: String(historyState.offset)
  });
  const modelFilter = $('#history-model-filter')?.value;
  const riskFilter = $('#history-risk-filter')?.value;
  if (modelFilter) params.set('model_name', modelFilter);
  if (riskFilter) params.set('risk_level', riskFilter);

  try {
    const data = await api(`/api/ml/predictions?${params.toString()}`);
    status.classList.add('hidden');
    historyState.total = data.total || 0;
    const records = data.records || [];

    if (!records.length) {
      table.innerHTML = '';
      empty.classList.remove('hidden');
      info.textContent = 'Showing 0 records';
      prevBtn.disabled = historyState.offset === 0;
      nextBtn.disabled = true;
      return;
    }

    table.innerHTML = `<thead><tr><th>Prediction ID</th><th>Model Name</th><th>Model Version</th><th>Predicted Result</th><th>Dropout Probability</th><th>Risk Level</th><th>Prediction Date</th></tr></thead><tbody>${records.map(r => `<tr><td>#${r.id}</td><td>${escapeHtml(r.model_name)}</td><td>${escapeHtml(r.model_version)}</td><td><b>${escapeHtml(r.predicted_label)}</b></td><td>${(Number(r.dropout_probability) * 100).toFixed(2)}%</td><td>${riskBadgeHtml(r.risk_level)}</td><td>${escapeHtml(new Date(r.created_at).toLocaleString())}</td></tr>`).join('')}</tbody>`;

    const start = historyState.offset + 1;
    const end = historyState.offset + records.length;
    info.textContent = `Showing ${start}–${end} of ${historyState.total} records`;
    prevBtn.disabled = historyState.offset <= 0;
    nextBtn.disabled = end >= historyState.total;
  } catch (err) {
    table.innerHTML = '';
    statusBox(status, err.message, true);
    info.textContent = 'Showing 0 records';
    prevBtn.disabled = true;
    nextBtn.disabled = true;
  }
}

$('#history-refresh')?.addEventListener('click', () => loadPredictionHistory());
$('#history-model-filter')?.addEventListener('change', () => { historyState.offset = 0; loadPredictionHistory(); });
$('#history-risk-filter')?.addEventListener('change', () => { historyState.offset = 0; loadPredictionHistory(); });
$('#history-prev')?.addEventListener('click', () => {
  historyState.offset = Math.max(0, historyState.offset - historyState.limit);
  loadPredictionHistory();
});
$('#history-next')?.addEventListener('click', () => {
  if (historyState.offset + historyState.limit < historyState.total) {
    historyState.offset += historyState.limit;
    loadPredictionHistory();
  }
});

const refreshMetricsBtn = $('#refresh-metrics');
if (refreshMetricsBtn) refreshMetricsBtn.addEventListener('click', loadMlMetrics);

refresh();
}
$('#file-input').addEventListener('change',e=>upload(e.target.files));
$('#dropzone').addEventListener('click',e=>{if(e.target.id!=='file-input') $('#file-input').click();});
$('#dropzone').addEventListener('dragover',e=>{e.preventDefault();e.currentTarget.style.background='#edf8f4';});
$('#dropzone').addEventListener('dragleave',e=>e.currentTarget.style.background='');
$('#dropzone').addEventListener('drop',e=>{e.preventDefault();e.currentTarget.style.background='';upload(e.dataTransfer.files);});
$('#refresh').addEventListener('click',refresh);
document.querySelectorAll('.nav[data-page]').forEach(link=>link.addEventListener('click',e=>{e.preventDefault();document.querySelectorAll('.nav').forEach(n=>n.classList.remove('active'));link.classList.add('active');document.querySelectorAll('.page').forEach(p=>p.classList.remove('active'));$(`#page-${link.dataset.page}`).classList.add('active');if(link.dataset.page==='prediction'){loadMlMetrics();}if(link.dataset.page==='history'){loadPredictionHistory();}}));
async function showValidation(id){if(!id)return;const box=$('#validation-results');try{const d=(await api('/api/datasets')).datasets.find(x=>x.id===id);const v=await api(`/api/datasets/${id}/validation`);box.innerHTML=`<div class="validation-item"><b>Dataset</b><small>${escapeHtml(d.filename)} · ${escapeHtml(d.source)}</small></div><div class="validation-item"><b>${v.row_count.toLocaleString()} rows × ${v.column_count} columns</b><small>File size ${(d.size_bytes/1024).toFixed(1)} KB</small></div><div class="validation-item"><b>${v.missing_cells.toLocaleString()} missing cells</b><small>${v.duplicate_rows.toLocaleString()} exact duplicate rows</small></div>${v.columns.map(c=>`<div class="validation-item"><b>${escapeHtml(c.name)}</b><small>${escapeHtml(c.dtype)} · ${c.missing} missing (${c.missing_percent}%) · ${c.unique} unique</small></div>`).join('')}${v.warnings.map(w=>`<div class="validation-item"><b>Warning</b><small>${escapeHtml(w)}</small></div>`).join('')}`;}catch(e){box.innerHTML=`<div class="empty">${escapeHtml(e.message)}</div>`;}}
$('#validation-select').addEventListener('change',e=>showValidation(e.target.value));
api('/api/health').then(()=>{$('.api-pill').innerHTML='<i></i> API connected'}).catch(()=>{$('.api-pill').innerHTML='<i style="background:#d45b51"></i> API offline'});
$('#preview-select').addEventListener('change',async e=>{if(!e.target.value)return;try{const p=await api(`/api/datasets/${e.target.value}/preview`);$('#preview-title').textContent=`Dataset preview · ${p.rows?.length||0} rows`;$('#preview-table').innerHTML=`<thead><tr>${p.columns.map(c=>`<th>${escapeHtml(c)}</th>`).join('')}</tr></thead><tbody>${p.rows.map(row=>`<tr>${p.columns.map(c=>`<td>${escapeHtml(row[c]??'')}</td>`).join('')}</tr>`).join('')}</tbody>`;}catch(err){$('#preview-title').textContent=err.message;}});
$('#integrate').addEventListener('click',async()=>{const box=$('#integration-result');box.classList.remove('hidden');$('#integration-state').textContent='Running…';statusBox($('#integration-log'),'Integration started…');$('#integration-details').innerHTML='';try{const ids=[$('#dataset-a').value,$('#dataset-b').value].filter(Boolean);const r=await api('/api/integrate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({dataset_ids:ids,target_mode:$('#target-mode').value})});$('#integration-state').textContent='Complete';statusBox(box,`Processing complete: ${r.rows.toLocaleString()} rows, ${r.columns.length} columns. `);const a=document.createElement('a');a.href=r.download_url;a.textContent='Download processed CSV';a.style.marginLeft='8px';box.append(a);statusBox($('#integration-log'),`Complete · ${r.rows.toLocaleString()} rows · ${r.columns.length} columns · ${ids.length===1?'standalone source':'two-source integration'} · target mode: ${r.target_mode}.`);$('#integration-details').innerHTML=r.statistics.sources.map(s=>`<div class="validation-item"><b>${escapeHtml(s.source)} · original</b><small>${s.rows.toLocaleString()} rows · ${s.columns} columns · ${s.missing_values.toLocaleString()} missing · ${s.duplicate_rows.toLocaleString()} duplicate rows</small></div>`).join('')+`<div class="validation-item"><b>Processed dataset</b><small>${r.statistics.combined_rows.toLocaleString()} rows · ${r.statistics.combined_columns} columns · target: ${escapeHtml(r.statistics.target_column)}</small></div><div class="validation-item"><b>Target distribution</b><small>${Object.entries(r.statistics.target_counts).map(([k,v])=>`${escapeHtml(k)}: ${v}`).join(' · ')}</small></div>`;}catch(e){$('#integration-state').textContent='Needs attention';statusBox(box,e.message,true);statusBox($('#integration-log'),`Failed · ${e.message}`,true);}});
async function loadMlMetrics() {
  const table = $('#ml-comparison-table');
  const plotsGrid = $('#ml-plots-grid');
  if (!table || !plotsGrid) return;
  try {
    const data = await api('/api/ml/metrics');
    const metrics = data.metrics || {};
    const rows = Object.entries(metrics);
    table.innerHTML = `<thead><tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>Specificity</th><th>F1 (Dropout)</th><th>Macro F1</th><th>ROC-AUC</th><th>PR-AUC</th><th>Confusion Matrix (TN/FP/FN/TP)</th></tr></thead><tbody>${rows.map(([name, m]) => {
      const cm = m.confusion_matrix || {};
      return `<tr><td><b>${escapeHtml(name)}</b></td><td>${Number(m.accuracy).toFixed(4)}</td><td>${Number(m.precision_dropout).toFixed(4)}</td><td>${Number(m.recall_dropout).toFixed(4)}</td><td>${Number(m.specificity ?? 0).toFixed(4)}</td><td>${Number(m.f1_dropout).toFixed(4)}</td><td>${Number(m.f1_macro).toFixed(4)}</td><td>${Number(m.roc_auc).toFixed(4)}</td><td>${Number(m.pr_auc).toFixed(4)}</td><td>${cm.tn}/${cm.fp}/${cm.fn}/${cm.tp}</td></tr>`;
    }).join('')}</tbody>`;
    const plotTitles = {
      roc_curves: 'ROC Curves',
      precision_recall_curves: 'Precision-Recall Curves',
      confusion_matrices: 'Confusion Matrices',
      model_comparison: 'Model Comparison'
    };
    plotsGrid.innerHTML = Object.entries(data.plots || {}).map(([key, url]) =>
      `<div class="plot-card"><b>${escapeHtml(plotTitles[key] || key)}</b><img src="${escapeHtml(url)}" alt="${escapeHtml(key)}"></div>`
    ).join('');
  } catch (err) {
    table.innerHTML = `<tbody><tr><td colspan="10">${escapeHtml(err.message)}</td></tr></tbody>`;
  }
}

const predictForm = $('#predict-form');
if (predictForm) {
  predictForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const status = $('#predict-status');
    const output = $('#predict-output');
    const btn = $('#predict-btn');
    status.classList.remove('hidden');
    output.classList.add('hidden');
    statusBox(status, 'Running prediction...');
    btn.disabled = true;
    try {
      const engVal = $('#pred-engagement').value.trim();
      const payload = {
        model_name: $('#pred-model').value,
        age: Number($('#pred-age').value),
        gender: $('#pred-gender').value,
        scholarship: $('#pred-scholarship').value,
        parental_education: $('#pred-parental').value,
        overall_academic_score: Number($('#pred-overall').value),
        latest_semester_score: Number($('#pred-latest').value),
        score_trend: Number($('#pred-trend').value),
        engagement_rate: engVal === '' ? null : Number(engVal),
        financial_stress_flag: $('#pred-financial').value
      };
      const res = await api('/api/ml/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      statusBox(status, `Prediction #${res.prediction_id} saved (${res.prediction_timeframe}).`);
      output.classList.remove('hidden');
      output.innerHTML = `
        <div class="validation-item"><b>Predicted Outcome</b><small>${escapeHtml(res.predicted_label)} (class ${res.predicted_class})</small></div>
        <div class="validation-item"><b>Risk Level</b><small>${riskBadgeHtml(res.risk_level)}</small></div>
        <div class="validation-item"><b>Dropout Probability</b><small>${(res.dropout_probability * 100).toFixed(2)}% (${res.dropout_probability})</small></div>
        <div class="validation-item"><b>Graduate Probability</b><small>${(res.graduate_probability * 100).toFixed(2)}% (${res.graduate_probability})</small></div>
        <div class="validation-item"><b>Model &amp; Version</b><small>${escapeHtml(res.model_used)} · ${escapeHtml(res.model_version)}</small></div>
        <div class="validation-item"><b>Record ID</b><small>#${res.prediction_id}</small></div>
      `;
    } catch (err) {
      statusBox(status, err.message, true);
    } finally {
      btn.disabled = false;
    }
  });
}

function riskBadgeHtml(level) {
  const norm = String(level || '').toLowerCase();
  const cls = norm.includes('high') ? 'high' : (norm.includes('medium') ? 'medium' : 'low');
  return `<span class="risk-badge ${cls}">${escapeHtml(level)}</span>`;
}

const historyState = { limit: 15, offset: 0, total: 0 };

async function loadPredictionHistory() {
  const status = $('#history-status');
  const table = $('#history-table');
  const empty = $('#history-empty');
  const info = $('#history-page-info');
  const prevBtn = $('#history-prev');
  const nextBtn = $('#history-next');
  if (!table) return;

  status.classList.remove('hidden');
  statusBox(status, 'Loading prediction history...');
  empty.classList.add('hidden');

  const params = new URLSearchParams({
    limit: String(historyState.limit),
    offset: String(historyState.offset)
  });
  const modelFilter = $('#history-model-filter')?.value;
  const riskFilter = $('#history-risk-filter')?.value;
  if (modelFilter) params.set('model_name', modelFilter);
  if (riskFilter) params.set('risk_level', riskFilter);

  try {
    const data = await api(`/api/ml/predictions?${params.toString()}`);
    status.classList.add('hidden');
    historyState.total = data.total || 0;
    const records = data.records || [];

    if (!records.length) {
      table.innerHTML = '';
      empty.classList.remove('hidden');
      info.textContent = 'Showing 0 records';
      prevBtn.disabled = historyState.offset === 0;
      nextBtn.disabled = true;
      return;
    }

    table.innerHTML = `<thead><tr><th>Prediction ID</th><th>Model Name</th><th>Model Version</th><th>Predicted Result</th><th>Dropout Probability</th><th>Risk Level</th><th>Prediction Date</th></tr></thead><tbody>${records.map(r => `<tr><td>#${r.id}</td><td>${escapeHtml(r.model_name)}</td><td>${escapeHtml(r.model_version)}</td><td><b>${escapeHtml(r.predicted_label)}</b></td><td>${(Number(r.dropout_probability) * 100).toFixed(2)}%</td><td>${riskBadgeHtml(r.risk_level)}</td><td>${escapeHtml(new Date(r.created_at).toLocaleString())}</td></tr>`).join('')}</tbody>`;

    const start = historyState.offset + 1;
    const end = historyState.offset + records.length;
    info.textContent = `Showing ${start}–${end} of ${historyState.total} records`;
    prevBtn.disabled = historyState.offset <= 0;
    nextBtn.disabled = end >= historyState.total;
  } catch (err) {
    table.innerHTML = '';
    statusBox(status, err.message, true);
    info.textContent = 'Showing 0 records';
    prevBtn.disabled = true;
    nextBtn.disabled = true;
  }
}

$('#history-refresh')?.addEventListener('click', () => loadPredictionHistory());
$('#history-model-filter')?.addEventListener('change', () => { historyState.offset = 0; loadPredictionHistory(); });
$('#history-risk-filter')?.addEventListener('change', () => { historyState.offset = 0; loadPredictionHistory(); });
$('#history-prev')?.addEventListener('click', () => {
  historyState.offset = Math.max(0, historyState.offset - historyState.limit);
  loadPredictionHistory();
});
$('#history-next')?.addEventListener('click', () => {
  if (historyState.offset + historyState.limit < historyState.total) {
    historyState.offset += historyState.limit;
    loadPredictionHistory();
  }
});

const refreshMetricsBtn = $('#refresh-metrics');
if (refreshMetricsBtn) refreshMetricsBtn.addEventListener('click', loadMlMetrics);

refresh();
