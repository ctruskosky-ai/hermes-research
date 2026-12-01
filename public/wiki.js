/* Interests research — progressive enhancement only.
   Everything here is optional: without JS the pages are plain, linked, readable HTML.
     1. Sidebar disclosure state per breakpoint.
     2. "On this page" contents: built once, then moved between the inline box (narrow)
        and the sticky right-hand rail (wide, >= 76rem).
     3. Deep links into a closed <details> open it, so every preserved fragment still works.
     4. Homepage: domain and evidence-tier filter over the topic cards. */
(() => {
  'use strict';

  /* ── 1. sidebar ─────────────────────────────────────────── */
  const menu = document.querySelector('.topic-menu');
  if (menu) {
    const wide = matchMedia('(min-width: 52rem)');
    const adapt = () => { menu.open = wide.matches; };
    adapt();
    wide.addEventListener('change', adapt);
  }

  /* ── 3. deep links into folds (runs before contents build) ─ */
  const openFoldFor = (hash) => {
    if (!hash || hash.length < 2) return;
    let target = null;
    try { target = document.getElementById(decodeURIComponent(hash.slice(1))); } catch { return; }
    const fold = target?.closest('details');
    if (fold && !fold.open) {
      fold.open = true;
      requestAnimationFrame(() => target.scrollIntoView({ block: 'center' }));
    }
  };
  openFoldFor(location.hash);
  addEventListener('hashchange', () => openFoldFor(location.hash));

  /* ── 2. contents ─────────────────────────────────────────── */
  const main = document.querySelector('main');
  const layout = document.querySelector('.wiki-layout');
  if (!main) return;

  const isHome = document.body.classList.contains('home');
  const headings = [...main.querySelectorAll('h2, h3')]
    .filter(h => !h.closest('details') && h.dataset.toc !== 'skip');

  if (!isHome && headings.length >= 2 && layout) {
    const ids = new Set([...document.querySelectorAll('[id]')].map(el => el.id));
    const anchorFor = (heading) => {
      if (heading.id) return heading.id;
      const section = heading.parentElement;
      if (section.matches('section[id]') && section.firstElementChild === heading) return section.id;
      const stem = heading.textContent.toLowerCase().normalize('NFKD')
        .replace(/[^\p{L}\p{N}]+/gu, '-').replace(/^-|-$/g, '') || 'section';
      let id = `topic-${stem}`;
      for (let n = 2; ids.has(id); n++) id = `topic-${stem}-${n}`;
      ids.add(id);
      heading.id = id;
      return id;
    };

    const nav = document.createElement('nav');
    nav.setAttribute('aria-label', 'On this page');

    /* upgrade a hand-authored contents box instead of adding a second one */
    let toc = main.querySelector('.page-contents');
    if (toc) {
      toc.replaceChildren();
      if (toc.tagName !== 'DETAILS') {
        const wrap = document.createElement('details');
        wrap.className = 'page-contents';
        toc.replaceWith(wrap);
        wrap.append(toc);
        toc = wrap;
      }
    } else {
      toc = document.createElement('details');
      toc.className = 'page-contents';
    }
    nav.append(toc);

    const summary = document.createElement('summary');
    summary.textContent = 'On this page';
    const list = document.createElement('ul');
    let parent = null;
    let nested = null;
    const links = new Map();

    for (const heading of headings) {
      if (heading.tagName === 'H2') { parent = null; nested = null; }
      else if (parent && !nested) {
        nested = document.createElement('ul');
        parent.append(nested);
      }
      const item = document.createElement('li');
      const link = document.createElement('a');
      const id = anchorFor(heading);
      link.setAttribute('href', `#${encodeURIComponent(id)}`);
      link.textContent = heading.textContent.trim();
      item.append(link);
      (nested || list).append(item);
      if (heading.tagName === 'H2') parent = item;
      links.set(id, link);
    }
    toc.append(summary, list);

    /* wide: sticky rail as its own grid column; narrow: inline box in the flow */
    const railHost = document.createElement('div');
    railHost.className = 'toc-rail';
    railHost.hidden = true;
    layout.append(railHost);

    const wideToc = matchMedia('(min-width: 76rem)');
    const title = main.querySelector('h1');
    const intro = title?.nextElementSibling;
    const inlineSpot = intro?.matches('p') ? intro : title;

    const place = () => {
      if (wideToc.matches) {
        railHost.hidden = false;
        railHost.append(nav);
        toc.dataset.rail = 'true';
        toc.open = true;
      } else {
        railHost.hidden = true;
        toc.removeAttribute('data-rail');
        if (inlineSpot) inlineSpot.after(nav);
        else main.prepend(nav);
        toc.open = matchMedia('(min-width: 52rem)').matches;
      }
    };
    place();
    wideToc.addEventListener('change', place);

    /* scroll-spy: mark the section the reader is in */
    if ('IntersectionObserver' in window) {
      const byId = [...links.keys()]
        .map(id => document.getElementById(id))
        .filter(Boolean);
      const visible = new Set();
      const observer = new IntersectionObserver((entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) visible.add(entry.target.id);
          else visible.delete(entry.target.id);
        }
        const current = byId.find(el => visible.has(el.id));
        for (const [id, link] of links) {
          if (current && id === current.id) {
            link.setAttribute('aria-current', 'true');
            /* the rail can be taller than the viewport: keep the marked entry in view */
            if (toc.hasAttribute('data-rail') && toc.scrollHeight > toc.clientHeight + 2) {
              const box = toc.getBoundingClientRect(), lnk = link.getBoundingClientRect();
              if (lnk.top < box.top || lnk.bottom > box.bottom) {
                toc.scrollTop += lnk.top - box.top - box.height / 2;
              }
            }
          } else link.removeAttribute('aria-current');
        }
      }, { rootMargin: '-8% 0px -70% 0px', threshold: 0 });
      for (const el of byId) observer.observe(el);
    }
  } else if (!isHome) {
    main.querySelectorAll('.page-contents').forEach(el => el.remove());
  }

  /* ── 3b. safety net: a bare table would blow out the page on narrow screens
     (every page is due a proper .table-scroll wrapper in the redesign; until then
     the shell must not let one produce horizontal scroll) ───────────── */
  for (const table of document.querySelectorAll('main table')) {
    if (table.closest('.table-scroll')) continue;
    const wrap = document.createElement('div');
    wrap.className = 'table-scroll';
    table.replaceWith(wrap);
    wrap.append(table);
  }

  /* ── 4. homepage filter ─────────────────────────────────── */
  const bar = document.querySelector('.filter-bar');
  if (!bar) return;
  const cards = [...document.querySelectorAll('.topic-card')];
  const domains = [...document.querySelectorAll('.domain')];
  const count = bar.querySelector('.filter-count');
  const empty = document.querySelector('.empty-note');
  const state = { domain: 'all', tier: 'all' };

  const apply = () => {
    let shown = 0;
    for (const card of cards) {
      const okDomain = state.domain === 'all' || card.dataset.domain === state.domain;
      const okTier = state.tier === 'all' || (card.dataset.tier || '').split(/\s+/).includes(state.tier);
      const show = okDomain && okTier;
      card.hidden = !show;
      if (show) shown++;
    }
    for (const domain of domains) {
      domain.hidden = !domain.querySelector('.topic-card:not([hidden])');
    }
    if (count) count.textContent = `${shown} of ${cards.length} topics`;
    if (empty) empty.hidden = shown !== 0;
  };

  bar.addEventListener('click', (event) => {
    const btn = event.target.closest('.filter-btn');
    if (!btn) return;
    const group = btn.dataset.filter;
    state[group === 'domain' ? 'domain' : 'tier'] = btn.dataset.value;
    for (const sibling of bar.querySelectorAll(`.filter-btn[data-filter="${group}"]`)) {
      sibling.setAttribute('aria-pressed', String(sibling === btn));
    }
    apply();
  });

  bar.hidden = false;
  apply();
})();