(() => {
  const app = document.querySelector('#ai-watch');
  if (!app) return;
  const items = [...app.querySelectorAll('.watch-item')];
  const list = app.querySelector('.watch-list');
  const buttons = [...app.querySelectorAll('[data-tab]')];
  const search = app.querySelector('#watch-search');
  const sourceFilter = app.querySelector('#watch-source-filter');
  const sourceMenu = app.querySelector('.watch-filter-menu');
  const sourceCurrent = app.querySelector('#watch-source-current');
  const empty = app.querySelector('#watch-empty');
  let tab = location.hash === '#social' ? 'social' : 'research';
  let source = '';
  items.sort((a, b) => Date.parse(b.dataset.date) - Date.parse(a.dataset.date));
  const logos = new Map();
  const searchText = new Map();
  for (const item of items) {
    const { source, date } = item.dataset;
    const logo = item.querySelector('.watch-meta img');
    if (logo) logos.set(source, logo);
    const fields = item.querySelectorAll('.watch-meta, h2, p, .watch-tags');
    const text = [source, date.slice(0, 10), ...Array.from(fields, field => field.textContent.trim())];
    searchText.set(item, text.join(' ').toLocaleLowerCase());
    list.appendChild(item);
  }

  const summaries = [...list.querySelectorAll('.watch-summary')];
  for (const summary of summaries) {
    const toggle = summary.nextElementSibling;
    toggle.addEventListener('click', () => {
      const expanded = summary.classList.toggle('expanded');
      toggle.setAttribute('aria-expanded', String(expanded));
      toggle.textContent = expanded ? '收起摘要' : '展开摘要';
    });
  }

  function updateSummaries() {
    const clipped = summaries.map(summary =>
      summary.classList.contains('expanded') || summary.scrollHeight > summary.clientHeight + 1
    );
    summaries.forEach((summary, i) => {
      summary.nextElementSibling.hidden = !clipped[i];
    });
  }

  function renderSources() {
    const present = new Set(items.filter(item => item.dataset.kind === tab).map(item => item.dataset.source));
    const priority = tab === 'research'
      ? ['OpenAI', 'Google DeepMind', 'Anthropic', 'Microsoft Research', 'DeepSeek', 'Qwen']
      : ['ProdClub AI 雷达'];
    const names = [
      ...priority.filter(name => present.has(name)),
      ...[...present].filter(name => !priority.includes(name))
    ];
    source = '';
    sourceCurrent.textContent = '全部来源';
    sourceMenu.replaceChildren(...['', ...names].map(name => {
      const option = document.createElement('button');
      option.type = 'button';
      option.dataset.sourceOption = name;
      option.textContent = name || '全部来源';
      if (logos.has(name)) option.prepend(logos.get(name).cloneNode());
      option.setAttribute('aria-pressed', String(!name));
      option.addEventListener('click', () => {
        source = name;
        sourceCurrent.textContent = name || '全部来源';
        sourceFilter.open = false;
        sourceMenu.querySelectorAll('button').forEach(item => {
          const active = item.dataset.sourceOption === source;
          item.setAttribute('aria-pressed', String(active));
        });
        sourceFilter.querySelector('summary').focus();
        render();
      });
      return option;
    }));
  }
  function render() {
    const query = search.value.trim().toLocaleLowerCase();
    const cutoff = new Date(Date.now() - 30 * 24 * 60 * 60 * 1000);
    let visible = 0;
    let previousDate = '';
    for (const item of items) {
      const { kind, date } = item.dataset;
      const matches = kind === tab && (!source || item.dataset.source === source)
        && searchText.get(item).includes(query)
        && (kind !== 'research' || new Date(date) >= cutoff);
      if (matches) visible++;
      item.hidden = !matches;
      if (item.hidden) continue;
      const day = item.querySelector('.watch-date').dateTime;
      item.classList.toggle('watch-day-start', day !== previousDate);
      previousDate = day;
    }
    empty.hidden = visible > 0;
    app.querySelector('#watch-caption').textContent = tab === 'research'
      ? `近 30 天研究报告 · ${visible} 篇`
      : `AI 社区 X 动态 · ${visible} 条`;
    updateSummaries();
  }
  function syncTab() {
    tab = location.hash === '#social' ? 'social' : 'research';
    buttons.forEach(item => {
      if (item.dataset.tab === tab) item.setAttribute('aria-current', 'page');
      else item.removeAttribute('aria-current');
    });
    sourceFilter.open = false;
    renderSources();
    render();
  }
  window.addEventListener('hashchange', syncTab);
  search.addEventListener('input', render);
  document.addEventListener('click', event => {
    if (!sourceFilter.contains(event.target)) sourceFilter.open = false;
  });
  sourceFilter.addEventListener('keydown', event => {
    if (event.key === 'Escape') {
      sourceFilter.open = false;
      sourceFilter.querySelector('summary').focus();
    }
  });
  syncTab();
  new ResizeObserver(updateSummaries).observe(list);
  document.fonts.ready.then(updateSummaries);
})();
