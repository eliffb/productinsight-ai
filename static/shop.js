/* Storefront + assistant. All product and model text is inserted with textContent, never as HTML. */
'use strict';

const TEXT = {
  en: {
    search: 'Search dresses, jackets, colours…', all: 'All', color: 'Colour', any: 'Any', sort: 'Sort', featured: 'Featured',
    priceLow: 'Price: low to high', priceHigh: 'Price: high to low', items: 'items', empty: 'Nothing matches these filters.',
    assistant: 'Shopping assistant', reset: 'Clear', send: 'Send', ask: '💬 Ask the assistant', photo: 'Search with a photo',
    placeholder: 'e.g. black jacket under 3000', dropHint: 'Drop a photo here or use 📷 to find similar pieces. Write in any language.',
    hello: 'Hi! Tell me what you are looking for, or send a photo and I will find similar pieces.',
    suggestions: ['A red skirt for a party', 'Black jacket under 3000', 'Something to wear to a wedding'],
    picks: 'Assistant picks', showAll: 'Show all', showInShop: 'Showing in the shop', thinking: 'Looking through the shop…',
    limited: 'The daily AI limit for this demo is used up: this answer comes from keyword search.',
    matches: 'Here are the closest matches:', noMatch: 'I could not find anything like that. Try another colour, kind of piece or price.',
    photoFound: 'These look closest to your photo:', photoNone: 'I could not find anything similar in the shop.',
    photoBad: 'I could not read that image. Please try a JPG or PNG photo.', photoLimit: 'The daily limit for photo search is used up. Please try again tomorrow.',
    error: 'Something went wrong. Please try again.', similar: 'Similar pieces', sizes: 'Size chart',
    note: 'Technical demo, nothing is for sale. Product photos are third-party images used only to demonstrate the software; names and descriptions were generated from the photos by AI and prices are fictional. Photos you upload are used for the search and not stored.',
    categories: {}, colors: {},
  },
  tr: {
    search: 'Elbise, ceket, renk ara…', all: 'Tümü', color: 'Renk', any: 'Hepsi', sort: 'Sırala', featured: 'Önerilen',
    priceLow: 'Fiyat: artan', priceHigh: 'Fiyat: azalan', items: 'ürün', empty: 'Bu filtrelere uyan ürün yok.',
    assistant: 'Alışveriş asistanı', reset: 'Temizle', send: 'Gönder', ask: '💬 Asistana sor', photo: 'Fotoğrafla ara',
    placeholder: 'örn. 3000 altı siyah ceket', dropHint: 'Benzerini bulmak için fotoğrafı buraya bırak ya da 📷 kullan. İstediğin dilde yazabilirsin.',
    hello: 'Merhaba! Ne aradığını yaz ya da bir fotoğraf gönder, benzerlerini bulayım.',
    suggestions: ['Parti için kırmızı bir etek', '3000 altı siyah ceket', 'Düğünde giyebileceğim bir şey'],
    picks: 'Asistanın önerileri', showAll: 'Tümünü göster', showInShop: 'Mağazada gösteriliyor', thinking: 'Mağazaya bakıyorum…',
    limited: 'Demonun günlük yapay zekâ sınırı doldu: bu yanıt anahtar kelime aramasından.',
    matches: 'En yakın eşleşmeler:', noMatch: 'Buna uyan bir ürün bulamadım. Başka bir renk, parça ya da fiyat dener misin?',
    photoFound: 'Fotoğrafına en çok benzeyenler:', photoNone: 'Mağazada benzer bir ürün bulamadım.',
    photoBad: 'Görseli okuyamadım. JPG ya da PNG bir fotoğraf dener misin?', photoLimit: 'Fotoğrafla aramanın günlük sınırı doldu. Yarın tekrar dene.',
    error: 'Bir şeyler ters gitti. Tekrar dener misin?', similar: 'Benzer ürünler', sizes: 'Beden tablosu',
    note: 'Teknik demo; satış yoktur. Ürün fotoğrafları yalnızca yazılımı göstermek için kullanılan üçüncü taraf görselleridir; adlar ve açıklamalar fotoğraflardan yapay zekâ ile üretildi, fiyatlar kurgusaldır. Yüklediğin fotoğraf arama için kullanılır, saklanmaz.',
    categories: { Top: 'Üst', Kurta: 'Kurta', 'Ethnic Set': 'Etnik takım', Dress: 'Elbise ve tulum', Saree: 'Sari', Skirt: 'Etek', Trousers: 'Pantolon', Jeans: 'Kot', Shorts: 'Şort', Jacket: 'Ceket ve mont', Sweatshirt: 'Sweatshirt' },
    colors: { Black: 'Siyah', White: 'Beyaz', Grey: 'Gri', Beige: 'Bej', Red: 'Kırmızı', Maroon: 'Bordo', Pink: 'Pembe', Peach: 'Şeftali', Orange: 'Turuncu', Yellow: 'Sarı', Mustard: 'Hardal', Green: 'Yeşil', Teal: 'Petrol', Blue: 'Mavi', 'Navy Blue': 'Lacivert', Purple: 'Mor', Lavender: 'Lila', Multicolor: 'Çok renkli' },
  },
};

const $ = (id) => document.getElementById(id);
const store = {
  get(key, fallback) { try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; } },
  set(key, value) { try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* private mode */ } },
};
const state = {
  lang: store.get('lang', (navigator.language || 'en').startsWith('tr') ? 'tr' : 'en'),
  products: [], byId: new Map(), currency: '₹', category: null, picks: null,
  favs: new Set(store.get('favs', [])), onlyFavs: false, history: [], busy: false,
};
const t = (key) => TEXT[state.lang][key];
const label = (group, value) => TEXT[state.lang][group][value] || value;
const money = (n) => `${state.currency}${n.toLocaleString('en-IN')}`;

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === 'onclick') node.addEventListener('click', value);
    else if (value !== null && value !== undefined && value !== false) node.setAttribute(key, value === true ? '' : value);
  }
  node.append(...children.filter((c) => c !== null && c !== undefined));
  return node;
}
const picture = (p) => (p.image ? el('img', { src: p.image, alt: p.name, loading: 'lazy' }) : el('div', { class: 'noimg' }));

/* ── grid ─────────────────────────────────────────── */
function visibleProducts() {
  const words = $('search').value.trim().toLowerCase().split(/\s+/).filter(Boolean);
  let list = state.picks ? state.picks.map((id) => state.byId.get(id)).filter(Boolean) : [...state.products];
  if (state.category) list = list.filter((p) => p.category === state.category);
  if ($('color').value) list = list.filter((p) => p.color === $('color').value);
  if (state.onlyFavs) list = list.filter((p) => state.favs.has(p.id));
  if (words.length) {
    list = list.filter((p) => {
      const haystack = `${p.name} ${p.description} ${p.color} ${p.category} ${label('colors', p.color)} ${label('categories', p.category)}`.toLowerCase();
      return words.every((w) => haystack.includes(w));
    });
  }
  const sort = $('sort').value;
  if (sort !== 'featured') list.sort((a, b) => (sort === 'low' ? a.price - b.price : b.price - a.price));
  return list;
}

function heart(p) {
  return el('button', {
    class: 'heart', type: 'button', 'aria-pressed': String(state.favs.has(p.id)), 'aria-label': `♡ ${p.name}`,
    onclick: () => {
      if (!state.favs.delete(p.id)) state.favs.add(p.id);
      store.set('favs', [...state.favs]);
      renderGrid();
    },
  }, state.favs.has(p.id) ? '♥' : '♡');
}

function renderGrid() {
  const list = visibleProducts();
  $('grid').replaceChildren(...list.map((p) => el('article', { class: 'card' },
    el('button', { class: 'open', type: 'button', onclick: () => openProduct(p.id) },
      picture(p),
      el('div', { class: 'info' },
        el('div', { class: 'name' }, p.name),
        el('div', { class: 'price' }, money(p.price)),
        el('div', { class: 'meta' }, `${label('colors', p.color)} · ${label('categories', p.category)}`))),
    heart(p))));
  $('count').textContent = `${list.length} ${t('items')}`;
  $('empty').hidden = list.length > 0;
  $('picks').hidden = !state.picks;
  if (state.picks) $('picks-text').textContent = `✨ ${t('picks')} (${state.picks.length})`;
  $('fav-count').textContent = state.favs.size;
  $('favs').setAttribute('aria-pressed', String(state.onlyFavs));
}

function renderFilters() {
  const categories = [...new Set(state.products.map((p) => p.category))].sort();
  $('cats').replaceChildren(...[null, ...categories].map((c) => el('button', {
    type: 'button', 'aria-pressed': String(state.category === c),
    onclick: () => { state.category = c; renderFilters(); renderGrid(); },
  }, c ? label('categories', c) : t('all'))));
  const selected = $('color').value;
  const colors = [...new Set(state.products.map((p) => p.color))].sort();
  $('color').replaceChildren(el('option', { value: '' }, t('any')), ...colors.map((c) => el('option', { value: c }, label('colors', c))));
  $('color').value = selected;
}

function showPicks(ids) {
  state.picks = ids;
  state.category = null;
  state.onlyFavs = false;
  $('search').value = '';
  $('color').value = '';
  $('sort').value = 'featured';
  renderFilters();
  renderGrid();
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

/* ── product detail ───────────────────────────────── */
function mini(id) {
  const p = state.byId.get(id);
  return el('button', { class: 'mini', type: 'button', title: p.name, onclick: () => openProduct(id) }, picture(p), el('span', {}, money(p.price)));
}

async function openProduct(id) {
  const p = state.byId.get(id);
  const sizes = el('div');
  const similar = el('div', { class: 'similar' });
  $('detail').replaceChildren(
    el('div', { class: 'detail-top' },
      el('div', {}, picture(p)),
      el('div', {},
        el('h2', {}, p.name),
        el('div', { class: 'meta' }, `${label('colors', p.color)} · ${label('categories', p.category)}`),
        el('div', { class: 'price' }, money(p.price)),
        el('p', {}, p.description),
        sizes)),
    similar);
  if (!$('modal').open) $('modal').showModal();
  $('modal').scrollTop = 0;
  $('detail').dataset.id = id;
  const [chart, near] = await Promise.all([
    p.sizeChart ? fetch(`/api/products/${id}/size-chart`).then((r) => (r.ok ? r.json() : null)).catch(() => null) : null,
    fetch(`/api/products/${id}/similar`).then((r) => (r.ok ? r.json() : null)).catch(() => null),
  ]);
  if ($('detail').dataset.id !== String(id)) return; // another product was opened meanwhile
  if (chart) {
    sizes.append(el('h3', {}, t('sizes')), el('table', {},
      el('tr', {}, ...chart.columns.map((c) => el('th', {}, c))),
      ...chart.rows.map((row) => el('tr', {}, ...row.map((c) => el('td', {}, c))))));
  }
  if (near && near.ids.length) similar.append(el('h3', {}, t('similar')), el('div', { class: 'minis' }, ...near.ids.map(mini)));
}

/* ── assistant ────────────────────────────────────── */
function say(content, mine = false) {
  const bubble = el('div', { class: mine ? 'bubble me' : 'bubble' }, content);
  $('log').append(bubble);
  $('log').scrollTop = $('log').scrollHeight;
  return bubble;
}
function showResults(ids) {
  $('log').append(el('div', { class: 'minis' }, ...ids.map(mini)));
  $('log').scrollTop = $('log').scrollHeight;
  showPicks(ids);
}
function setBusy(busy) {
  state.busy = busy;
  $('form').querySelector('button').disabled = busy;
  $('photo').disabled = busy;
}

async function ask(query) {
  if (state.busy || !query) return;
  setBusy(true);
  $('suggest').hidden = true;
  say(query, true);
  const waiting = say(t('thinking'));
  try {
    const response = await fetch('/api/chat', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ query, history: state.history.slice(-6) }) });
    if (!response.ok) throw new Error(response.status);
    const data = await response.json();
    // without the language model the server's text is a fixed English template: show our own
    const answer = data.ai ? data.message.replace(/\*\*/g, '') : t(data.ids.length ? 'matches' : 'noMatch');
    waiting.textContent = answer;
    if (data.limited) waiting.append(el('small', {}, t('limited')));
    state.history.push({ role: 'user', content: query }, { role: 'assistant', content: answer.slice(0, 600) });
    if (data.ids.length) showResults(data.ids);
  } catch {
    waiting.textContent = t('error');
  } finally {
    setBusy(false);
  }
}

/* Downscale in the browser: smaller upload, and camera metadata never leaves the device. */
async function shrink(file) {
  const bitmap = await createImageBitmap(file);
  const scale = Math.min(1, 768 / Math.max(bitmap.width, bitmap.height));
  const canvas = el('canvas', { width: Math.round(bitmap.width * scale), height: Math.round(bitmap.height * scale) });
  const context = canvas.getContext('2d');
  context.fillStyle = '#fff';
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  return new Promise((resolve, reject) => canvas.toBlob((blob) => (blob ? resolve(blob) : reject(new Error('encode'))), 'image/jpeg', 0.85));
}

async function searchPhoto(file) {
  if (state.busy || !file) return;
  setBusy(true);
  $('suggest').hidden = true;
  try {
    let blob;
    try { blob = await shrink(file); } catch { say(t('photoBad')); return; }
    say(el('img', { src: URL.createObjectURL(blob), alt: t('photo') }), true);
    const waiting = say(t('thinking'));
    const response = await fetch('/api/photo', { method: 'POST', headers: { 'Content-Type': 'image/jpeg' }, body: blob });
    if (!response.ok) {
      waiting.textContent = response.status === 429 ? t('photoLimit') : response.status === 415 ? t('photoBad') : t('error');
      return;
    }
    const data = await response.json();
    waiting.textContent = data.ids.length ? t('photoFound') : t('photoNone');
    if (data.ids.length) showResults(data.ids);
  } catch {
    say(t('error'));
  } finally {
    setBusy(false);
    $('photo').value = '';
  }
}

function greet() {
  $('log').replaceChildren();
  state.history = [];
  say(t('hello'));
  $('suggest').hidden = false;
  $('suggest').replaceChildren(...t('suggestions').map((s) => el('button', { type: 'button', onclick: () => ask(s) }, s)));
}

function applyLanguage() {
  document.documentElement.lang = state.lang;
  document.querySelectorAll('[data-t]').forEach((node) => { node.textContent = t(node.dataset.t); });
  $('search').placeholder = t('search');
  $('msg').placeholder = t('placeholder');
  $('photo-label').title = t('photo');
  $('lang').textContent = state.lang === 'tr' ? 'EN' : 'TR';
  renderFilters();
  renderGrid();
  greet();
}

async function start() {
  const data = await (await fetch('/api/products')).json();
  state.products = data.products;
  state.byId = new Map(data.products.map((p) => [p.id, p]));
  state.currency = data.currency;
  $('msg').maxLength = data.maxQuery;
  $('photo-label').hidden = !data.photoSearch;

  $('search').addEventListener('input', renderGrid);
  $('color').addEventListener('change', renderGrid);
  $('sort').addEventListener('change', renderGrid);
  $('favs').addEventListener('click', () => { state.onlyFavs = !state.onlyFavs; renderGrid(); });
  $('lang').addEventListener('click', () => { state.lang = state.lang === 'tr' ? 'en' : 'tr'; store.set('lang', state.lang); applyLanguage(); });
  $('picks-clear').addEventListener('click', () => { state.picks = null; renderGrid(); });
  $('chat-reset').addEventListener('click', () => { greet(); state.picks = null; renderGrid(); });
  $('chat-open').addEventListener('click', () => { $('chat').classList.add('open'); $('msg').focus(); });
  $('chat-close').addEventListener('click', () => $('chat').classList.remove('open'));
  $('modal').querySelector('.close').addEventListener('click', () => $('modal').close());
  $('modal').addEventListener('click', (e) => { if (e.target === $('modal')) $('modal').close(); });
  $('form').addEventListener('submit', (e) => {
    e.preventDefault();
    const query = $('msg').value.trim();
    if (!query || state.busy) return;
    $('msg').value = '';
    ask(query);
  });
  $('photo').addEventListener('change', () => searchPhoto($('photo').files[0]));
  const chat = $('chat');
  chat.addEventListener('dragover', (e) => { e.preventDefault(); chat.classList.add('drag'); });
  chat.addEventListener('dragleave', () => chat.classList.remove('drag'));
  chat.addEventListener('drop', (e) => { e.preventDefault(); chat.classList.remove('drag'); searchPhoto(e.dataTransfer.files[0]); });
  applyLanguage();
}

start().catch(() => { $('grid').textContent = t('error'); });
