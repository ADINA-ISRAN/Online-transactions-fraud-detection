(function () {
  const root = document.documentElement;
  const $ = (s) => document.querySelector(s);

  function drawCharts() {
    const dark = root.getAttribute('data-bs-theme') === 'dark';
    const fc = dark ? '#e2e8f0' : '#334155', grid = dark ? 'rgba(148,163,184,.2)' : 'rgba(100,116,139,.2)';
    Object.entries(window.CHARTS || {}).forEach(([id, f]) => {
      const el = document.getElementById(id);
      if (!el) return;
      const layout = JSON.parse(JSON.stringify(f.layout));
      Object.assign(layout, { font: { color: fc }, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', autosize: true });
      Object.keys(layout).filter((k) => /^[xy]axis\d*$/.test(k)).forEach((k) => { layout[k].gridcolor = grid; });
      Plotly.react(el, f.data, layout, { responsive: true, displaylogo: false });
    });
  }

  $('#themeBtn').addEventListener('click', () => {
    const t = root.getAttribute('data-bs-theme') === 'dark' ? 'light' : 'dark';
    root.setAttribute('data-bs-theme', t); localStorage.setItem('theme', t); drawCharts();
  });
  $('#menuBtn') && $('#menuBtn').addEventListener('click', () => $('#sidebar').classList.toggle('open'));

  (window.FLASH || []).forEach(([cat, msg]) => {
    const c = { danger: 'danger', warning: 'warning', success: 'success' }[cat] || 'primary';
    const el = document.createElement('div');
    el.className = `toast align-items-center text-bg-${c} border-0`;
    el.innerHTML = `<div class="d-flex"><div class="toast-body"></div><button class="btn-close btn-close-white me-2 m-auto" data-bs-dismiss="toast"></button></div>`;
    el.querySelector('.toast-body').textContent = msg;
    $('#toasts').appendChild(el);
    new bootstrap.Toast(el, { delay: c === 'danger' ? 9000 : 5000 }).show();
  });

  document.querySelectorAll('form[data-loading]').forEach((f) => f.addEventListener('submit', () => {
    $('#loaderText').textContent = f.dataset.loading; $('#loader').classList.add('show');
  }));
  window.addEventListener('pageshow', () => $('#loader').classList.remove('show'));

  // searchable, paginated dataset table
  const tbl = $('#dsTable');
  if (tbl) {
    let page = 1, total = 0, timer;
    const q = $('#tblSearch'), size = $('#tblSize');
    async function load() {
      const url = `${tbl.dataset.url}?page=${page}&size=${size.value}&q=${encodeURIComponent(q.value)}`;
      try {
        const r = await (await fetch(url)).json();
        total = r.total;
        tbl.innerHTML = '<thead><tr>' + r.columns.map((c) => `<th>${c}</th>`).join('') + '</tr></thead><tbody>' +
          r.rows.map((row) => '<tr>' + row.map((v) => `<td>${String(v).replace(/</g, '&lt;')}</td>`).join('') + '</tr>').join('') + '</tbody>';
        const from = total ? (page - 1) * r.size + 1 : 0;
        $('#tblInfo').textContent = `${from}–${Math.min(page * r.size, total)} of ${total.toLocaleString()} rows`;
      } catch (e) { $('#tblInfo').textContent = 'Could not load table.'; }
    }
    q.addEventListener('input', () => { clearTimeout(timer); timer = setTimeout(() => { page = 1; load(); }, 300); });
    size.addEventListener('change', () => { page = 1; load(); });
    $('#tblPrev').addEventListener('click', () => { if (page > 1) { page--; load(); } });
    $('#tblNext').addEventListener('click', () => { if (page * size.value < total) { page++; load(); } });
    load();
  }
  drawCharts();
})();
