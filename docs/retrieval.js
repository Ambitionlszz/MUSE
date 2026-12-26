(() => {
  'use strict';
  const root = document.getElementById('retrieval-story');
  if (!root) return;

  const t = (en, zh) => document.documentElement.lang.startsWith('zh') ? zh : en;
  // Lucide: ChevronLeft, ChevronRight, History, Clock3, ScanSearch (ISC).
  const icons = {
    prev: '<path d="m15 18-6-6 6-6"/>',
    next: '<path d="m9 18 6-6-6-6"/>',
    history: '<path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8M3 3v5h5M12 7v5l4 2"/>',
    clock: '<circle cx="12" cy="12" r="10"/><path d="M12 6v6h4"/>',
    scan: '<path d="M3 7V5a2 2 0 0 1 2-2h2M17 3h2a2 2 0 0 1 2 2v2M21 17v2a2 2 0 0 1-2 2h-2M7 21H5a2 2 0 0 1-2-2v-2"/><circle cx="12" cy="12" r="3"/><path d="m16 16-1.9-1.9"/>'
  };

  // A fixed, illustrative history, oldest first. No measured similarities.
  const targets = [['pack','orange'], ['shoe','blue'], ['jacket','teal']];
  const items = [
    ['pack','rust'], ['jacket','blue'], ['shoe','teal'],
    ['shoe','gray'], ['pack','pine'], ['jacket','gold'],
    ['jacket','pine'], ['shoe','blue'], ['pack','gold'],
    ['phones','teal'], ['cap','lilac'], ['camera','gray']
  ];
  let active = 0;
  const get = selector => root.querySelector(selector);
  const network = () => {
    const layers = [[12,32,52,72], [21,42,63], [42]];
    return `<svg class="rs-network" viewBox="0 0 100 84" aria-hidden="true">
      ${layers.slice(1).map((layer,i) => layers[i].map(y => layer.map(end =>
        `<path d="M${9+i*40} ${y}L${49+i*40} ${end}" stroke="${i ? '#647686' : y<42 ? '#eaa790' : '#7fc1b9'}" stroke-width="1.5"/>`
      ).join('')).join('')).join('')}
      ${layers.map((layer,i) => layer.map(y =>
        `<circle cx="${9+i*40}" cy="${y}" r="${i===2 ? 8 : 5.5}" fill="${i ? 'var(--ink)' : y<42 ? 'var(--accent)' : 'var(--rs-teal)'}" stroke="white" stroke-width="2"/>`
      ).join('')).join('')}</svg>`;
  };

  function render() {
    const name = [t('Backpack','双肩包'),t('Running shoes','跑鞋'),t('Jacket','冲锋衣')][active];
    const selected = item => item[0] === targets[active][0];
    const branch = (kind, symbol, label, entries, subtitle) => `
      <div class="rs-group rs-${kind}">
        <div class="rs-heading">${icon(symbol)}${label}</div>
        <div class="rs-examples">${entries.map(product).join('')}</div>
        <div class="rs-sub">${subtitle}</div>
      </div>`;
    const arrow = (kind,label) => `<button type="button" data-rs="${kind}" title="${label}" aria-label="${label}">${icon(kind)}</button>`;
    const caption = t(
      `Earlier views of ${['backpacks','running shoes','jackets'][active]} match the new item. The camera is kept for recency, not similarity.`,
      `更早看过的${name}与新商品相似。相机虽然不相似，但因为最近浏览过，仍会进入精排。`
    );
    root.innerHTML = `<div class="rs-scene">
      <svg class="rs-wires" aria-hidden="true"></svg>
      <div class="rs-query">
        <div class="rs-heading">${t('New item','新商品')}</div>
        <div class="rs-focus">${product(targets[active])}</div>
        <div class="rs-name">${name}</div>
        <div class="rs-switch" role="group" aria-label="${t('Target item','目标商品')}">
          ${arrow('prev',t('Previous item','上一个商品'))}
          <span aria-hidden="true">${targets.map((_,i) => `<i class="${i===active ? 'rs-on' : ''}"></i>`).join('')}</span>
          ${arrow('next',t('Next item','下一个商品'))}
        </div>
      </div>
      <div class="rs-history">
        <div class="rs-heading">${icon('history')}${t('History','历史行为')}<span>${t('Up to 1,000','最多 1,000 条')}</span></div>
        <div class="rs-matrix">${items.map((item,i) =>
          `<div class="rs-node ${selected(item) ? 'rs-hit' : i>=9 ? 'rs-new' : ''}">${product(item)}</div>`
        ).join('')}</div>
      </div>
      ${branch('similar','scan','Top 50',items.filter(selected),t('Image & text similarity','按图文相似度检索'))}
      ${branch('recent','clock',t('Latest 50','最近 50 条'),items.slice(-3),t('By recency','按时间保留'))}
      <div class="rs-rank">
        ${network()}
        <div><div class="rs-heading">${t('Fine ranking','精排')}</div><div class="rs-sub">${t('Click probability','预测点击概率')}</div></div>
      </div>
    </div>
    <div class="rs-note"><strong>${t('Illustration','原理示意')}</strong><span>${caption}</span></div>`;
    connect();
  }

  const icon = name => `<svg aria-hidden="true" class="rs-icon" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" fill="none">${icons[name]}</svg>`;

  // Product drawings share a 120-unit artboard. Each swatch is light, base, shadow.
  const swatches = {
    orange: ['#ffb544','#ff741e','#c93c12'],
    rust: ['#fe9164','#e55b38','#982f26'],
    gold: ['#ffdc76','#eea22b','#ae5c13'],
    teal: ['#68dad0','#19a99e','#096566'],
    blue: ['#91cdff','#4789df','#244a93'],
    pine: ['#93c9b0','#449183','#28525b'],
    lilac: ['#b8b6f8','#7976c8','#484888'],
    gray: ['#c7d4dc','#8094a7','#4c6078']
  };
  const drawings = {
    pack: `
      <ellipse cx="60" cy="111" rx="42" ry="4" fill="#25354b" opacity=".1"/>
      <path d="M43 21Q42 4 56 5Q69 6 66 20M85 29C112 22 118 91 89 99" fill="none" stroke="#202c3b" stroke-width="6"/>
      <path d="M87 33C112 31 107 78 100 85" fill="none" stroke="#566573" stroke-width="4"/>
      <path d="M22 48Q25 15 55 13L69 14Q96 17 99 47L103 92Q103 105 81 108L56 105Z" fill="var(--d)"/>
      <path d="M51 15Q87 11 93 46L97 91L84 100L73 37Z" fill="var(--b)"/>
      <path d="M55 16Q88 16 90 54L91 79" stroke="#293142" stroke-width="3" fill="none"/>
      <path d="M19 95L21 47C22 23 39 13 55 15Q81 17 84 50L86 95Q87 110 72 111L34 109Q18 108 19 95" fill="var(--b)"/>
      <path d="M21 54Q22 15 54 16C26 22 30 39 29 71L21 79Z" fill="var(--l)"/>
      <path d="M27 47Q30 17 54 19Q78 21 79 51L80 91" stroke="var(--d)" stroke-width="1.6" fill="none"/>
      <path d="M18 91L86 93Q96 93 103 86L104 96Q102 108 77 111Q50 114 27 109Q17 107 18 91" fill="#273345"/>
      <path d="M87 72L103 66L105 92L88 100Z" fill="#465465"/>
      <path d="M86 69L103 64L104 69L87 75ZM87 96L105 89L104 95L88 103Z" fill="#212c3a"/>
      <path d="M86 52L100 48L101 53L86 57Z" fill="#263542"/>
      <path d="M95 49L96 54" stroke="#bbbcb6" stroke-width="3"/>
      <path d="M84 32L88 30L93 42L89 45Z" fill="#263542"/>
      <path d="M14 70Q15 64 23 64L23 98L15 95Z" fill="var(--d)"/>
      <path d="M29 67Q34 61 69 63Q79 64 80 74L80 94Q79 103 70 103L32 101Q25 99 25 91Z" fill="var(--d)"/>
      <path d="M23 73Q23 64 32 63L65 64Q75 65 75 73L75 93Q75 99 68 99L31 98Q22 98 22 90Z" fill="var(--b)"/>
      <path d="M23 72Q23 63 33 63L67 64L73 68L30 67L26 92L22 87Z" fill="var(--l)"/>
      <path d="M27 75L71 76" stroke="#472e29" stroke-width="2.5"/>
      <path d="M29 79L69 80M31 95L67 96M31 55L75 56" fill="none" stroke="#ffe0a4" stroke-dasharray="2 2" stroke-width=".8"/>
      <path d="M65 76L69 76L68 86L64 86Z" fill="#1d3140"/>
      <path d="M42 39L51 31L60 40L51 49Z" fill="#fff4ce"/>
      <path d="M49 37V43M53 37V43" stroke="var(--d)" stroke-width="2"/>
      <path d="M29 87h11v5H29z" fill="#293342"/><path d="M31 89h6" stroke="white"/>
      <path d="M36 26Q43 19 55 20" stroke="#ffe2ae" stroke-width="1.1" fill="none"/>`,
    shoe: `
      <ellipse cx="59" cy="94" rx="51" ry="4" fill="#223347" opacity=".12"/>
      <g transform="rotate(-12 60 60)">
        <path d="M9 63L6 40L12 38L18 54M40 46L51 28L59 31L54 53" fill="#20374a"/>
        <path d="M7 71L13 41Q28 54 44 39L48 33Q53 28 59 36Q73 59 100 63Q112 64 114 76L77 85Z" fill="var(--b)"/>
        <path d="M13 41Q29 48 49 35L44 46Q20 61 13 41" fill="#20374a"/>
        <path d="M8 68L14 50L33 53L52 78L31 78Z" fill="var(--d)"/>
        <path d="M26 53L43 50L51 64L74 56L84 63L65 76L43 72Z" fill="var(--l)"/>
        <path d="M9 62L34 66L39 74H9ZM66 75Q81 55 98 63L81 65L75 76Z" fill="#263951"/>
        <path d="M36 68L48 50L53 53L42 70M49 71L59 55L64 58L55 73" fill="#fff4d3"/>
        <path d="M46 39L55 35M50 45L60 40M55 50L65 45M61 55L70 50" stroke="#fff" stroke-width="3.8"/>
        <path d="M5 68C38 70 75 81 114 71L114 82Q101 95 69 91L49 86L9 86Q2 83 5 68" fill="#243448"/>
        <path d="M4 67C42 68 72 81 115 70L113 78Q98 88 67 86L45 81L7 81Z" fill="#fff8df"/>
        <path d="M9 75L37 77M71 83Q97 85 111 77" stroke="var(--l)" stroke-width="3" fill="none"/>
        <path d="M15 85L16 81M25 86L26 82M35 86L36 82M78 91L79 87M89 91L90 87M99 89L100 85" stroke="white" stroke-width="2"/>
      </g>`,
    jacket: `
      <path d="M39 23Q35 9 58 7Q85 7 81 23L72 41H47Z" fill="var(--d)"/>
      <path d="M44 19Q59 7 77 19L62 39Z" fill="#27394b"/>
      <path d="M40 19L24 27Q17 30 15 45L5 94L23 100L33 65L31 106Q60 112 90 106L87 65L97 100L115 94L105 42Q103 30 95 27L80 19L60 35Z" fill="var(--b)"/>
      <path d="M5 94L23 99L21 106L4 100M97 99L115 94L116 101L99 106M31 101Q64 106 90 101V108Q60 113 31 108Z" fill="#21384a"/>
      <path d="M33 38L41 60L35 96L33 101L32 66L22 99L17 97ZM88 38L81 63L86 96L89 101L87 65L97 99L104 97Z" fill="var(--d)"/>
      <path d="M16 43L25 28L42 19L61 34L77 21L94 28L105 43L89 38L80 45L60 49L40 45L31 38Z" fill="var(--l)"/>
      <path d="M40 16L60 30L80 16L77 27L61 39L43 28Z" fill="var(--b)" stroke="var(--d)" stroke-width="1.8"/>
      <path d="M60 32V108M45 69L37 90M75 69L83 90" fill="none" stroke="#28384b" stroke-width="3"/>
      <path d="M62 37V101M46 73L39 91M74 73L81 91M52 33L51 49M68 33L69 49" stroke="white" stroke-width="1.4"/>
      <path d="M70 57L75 49L80 57Z" fill="#fffbde"/>`,
    phones: `
      <path d="M20 73V53C20 0 100 0 100 53V73" fill="none" stroke="#233849" stroke-width="11"/>
      <path d="M15 65Q8 8 61 10Q112 12 105 66" fill="none" stroke="var(--l)" stroke-width="4"/>
      ${[0,1].map(i => `<g transform="${i ? 'translate(120 0) scale(-1 1)' : ''} rotate(-12 30 77)"><rect x="9" y="57" width="30" height="45" rx="14" fill="var(--b)"/><rect x="28" y="52" width="18" height="55" rx="9" fill="#243548"/><path d="M21 63Q12 66 15 85" fill="none" stroke="var(--l)" stroke-width="5"/></g>`).join('')}`,
    camera: `
      <path d="M18 40V29H36V40M44 39L50 22H80L89 39" fill="#233640"/>
      <rect x="5" y="34" width="110" height="62" rx="10" fill="#283747"/>
      <path d="M6 50V41Q6 34 15 34H107Q115 34 115 44V50Z" fill="var(--l)"/>
      <path d="M15 52H29V90H15Z" fill="var(--d)"/>
      <circle cx="67" cy="65" r="31" fill="#162436" stroke="var(--b)" stroke-width="5"/>
      <circle cx="67" cy="65" r="21" fill="var(--d)" stroke="#91afbd" stroke-width="3"/>
      <circle cx="67" cy="65" r="14" fill="#203042"/><circle cx="61" cy="58" r="6" fill="#a1ece3"/>
      <circle cx="103" cy="43" r="4" fill="#ff601e"/>`,
    cap: `
      <path d="M21 77Q22 22 60 23Q100 24 101 76Z" fill="var(--b)"/>
      <path d="M50 72Q48 27 64 24Q98 24 101 76Z" fill="var(--l)"/>
      <path d="M20 74L57 68Q80 66 102 76L54 97Q29 104 3 91Z" fill="var(--d)"/>
      <path d="M20 74Q54 63 90 73L51 91Q27 98 3 89Z" fill="var(--b)"/>
      <path d="M33 49L39 36L46 48Z" fill="#fff"/><circle cx="60" cy="23" r="5" fill="var(--d)"/>`
  };
  const product = ([type, color]) => {
    const [l,b,d] = swatches[color];
    return `<svg class="rs-product" aria-hidden="true" viewBox="0 0 120 120" stroke-linejoin="round" stroke-linecap="round" style="--l:${l};--b:${b};--d:${d}">${drawings[type]}</svg>`;
  };

  // Measure inside the section so slide transforms and changing column widths
  // move the wire endpoints with their products.
  function connect() {
    const svg = get('.rs-wires');
    const frame = svg.getBoundingClientRect();
    if (!frame.width) return;
    const box = node => {
      const r = (typeof node === 'string' ? get(node) : node).getBoundingClientRect();
      const x = r.x - frame.x, y = r.y - frame.y;
      return {x, y, right:x+r.width, bottom:y+r.height, cx:x+r.width/2, cy:y+r.height/2};
    };
    const q = box('.rs-focus'), grid = box('.rs-matrix'), rank = box('.rs-network');
    const vertical = rank.y > grid.bottom;
    let paths = '';
    const wire = (d, style, delay) => {
      paths += `<g class="rs-${style}" style="--delay:${delay}s"><path d="${d}"/><path class="rs-pulse" pathLength="100" d="${d}"/></g>`;
    };
    const curve = (x,y,a,b) => `C${(x+a)/2} ${y} ${(x+a)/2} ${b} ${a} ${b}`;
    const start = q.right+2;
    const hits = Array.from(root.querySelectorAll('.rs-hit'), box);
    const end = box('.rs-similar .rs-examples');
    const recent = box('.rs-recent .rs-examples');
    const left = box('.rs-node').x;
    const right = box('.rs-node:nth-child(3)').right;
    hits.forEach((p,i) => {
      const y = p.bottom+5;
      const lead = left-6;
      wire(`M${start} ${q.cy} ${curve(start,q.cy,lead,p.cy)}H${p.cx}`,'similar',i*.09);
      if (!vertical) {
        const out = end.cy + (i-1)*15;
        wire(`M${p.cx} ${p.cy} Q${p.cx} ${y} ${p.cx+25} ${y}H${right+3} ${curve(right+3,y,end.x-3,out)}`,'similar',.72+i*.1);
      }
    });
    if (!vertical) {
      wire(`M${right} ${box('.rs-new').cy} ${curve(right,box('.rs-new').cy,recent.x-3,recent.cy)}`,'recent',.72);
      [end,recent].forEach((r,i) => {
        wire(`M${r.right+2} ${r.cy} ${curve(r.right+2,r.cy,rank.x+6,rank.y+(i ? .74 : .26)*(rank.bottom-rank.y))}`,i ? 'recent' : 'similar',1.5);
      });
    } else {
      const sink = box('.rs-rank');
      [end,recent].forEach((r,i) => {
        const group = box(i ? '.rs-group.rs-recent' : '.rs-group.rs-similar');
        const x = i ? r.cx : left-9;
        const y = i ? grid.bottom : hits[2].cy;
        const mid = grid.bottom+18;
        const style = i ? 'recent' : 'similar';
        wire(`M${x} ${y}V${grid.bottom} C${x} ${mid+12} ${r.cx} ${mid-12} ${r.cx} ${group.y-4}`,style,.72);
        wire(`M${r.cx} ${group.bottom+3} Q${r.cx} ${sink.y+8} ${sink.cx+(i ? 1 : -1)*7} ${sink.y+8}`,style,1.5);
      });
    }
    svg.innerHTML = paths;
  }

  function change(dir) {
    active = (active + (dir === 'next' ? 1 : -1) + targets.length) % targets.length;
    render();
    get(`[data-rs="${dir}"]`).focus({preventScroll:true});
  }
  root.addEventListener('click', e => {
    const button = e.target.closest('[data-rs]');
    if (button) change(button.dataset.rs);
  });
  root.addEventListener('keydown', e => {
    if (!e.target.matches('[data-rs]') || !['ArrowLeft','ArrowRight'].includes(e.key)) return;
    e.stopPropagation();
    e.preventDefault();
    change(e.key === 'ArrowRight' ? 'next' : 'prev');
  });
  root.setAttribute('aria-live','polite');
  render();
  new ResizeObserver(connect).observe(root);
  new IntersectionObserver(([entry]) => {
    root.classList.toggle('rs-playing',entry.isIntersecting);
  }).observe(root);
  window.addEventListener('project-language',render);
})();
