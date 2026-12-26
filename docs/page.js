(() => {
  const $ = selector => document.querySelector(selector);
  const root = document.documentElement;
  const zh = () => root.lang.startsWith('zh');
  const t = (en, cn) => zh() ? cn : en;
  const name = id => typeof scores.names[id] === 'string' ? scores.names[id] : t(...scores.names[id]);
  const mini = root.dataset.project === 'MiniOneRec';
  const chartIcon = '<svg class="icon" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M3 3v16a2 2 0 0 0 2 2h16"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/></svg>';
  const tableIcon = '<svg class="icon" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M3 9h18"/><path d="M9 3v18"/><rect x="3" y="3" width="18" height="18" rx="2"/></svg>';

  function plot(host, rows, interval) {
    let metric = interval ? 0 : Number(mini);
    let table = false;
    function render() {
      const headers = interval ? ['Δ NDCG@10', t('Lower 95%', '下界 95%'), t('Upper 95%', '上界 95%')] : scores.metrics;
      const title = table ? t('Chart','图表') : t('Table','表格');
      const values = rows.map(r => r.values[metric]);
      const digits = x => (interval && x > 0 ? '+' : '') + x.toFixed(5);
      const best = m => (!mini && m === 2 ? Math.min : Math.max)(...rows.map(r => r.values[m]));
      const controls = interval || table
        ? '<strong>'+ (interval ? t('NDCG@10 difference','NDCG@10 差值') : t('All metrics','所有指标')) + '</strong>'
        : '<div class="selectors">'+headers.map((h,m) =>
            '<button data-metric="'+m+'" aria-pressed="'+(m===metric)+'">'+h+'</button>').join('')+'</div>';
      const label = id => interval && id === 'teacher' ? t('Without GRPO','去掉 GRPO')
        : interval && id === 'legal_pg' ? t('Without soft labels','去掉软标签') : name(id);
      const head = interval ? t('Compared with','对照组') : t('Method','方法');
      host.innerHTML = '<div class="switches">'+controls+'<button class="view" title="'+title+'" aria-label="'+title+'">'+
        (table ? chartIcon : tableIcon)+'<span>'+title+'</span></button></div><div class="plot-area" aria-live="polite"></div>';
      const area = host.querySelector('.plot-area');
      if (table) {
        area.innerHTML = '<table><thead><tr><th>'+head+'</th>'+headers.map(h => '<th>'+h+'</th>').join('')+
          '</tr></thead><tbody>'+rows.map(r => '<tr><th scope="row">'+label(r.id)+'</th>'+
            r.values.map((x,m) => '<td class="'+(!interval && x===best(m)?'best':'')+'">'+digits(x)+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
        return;
      }
      // Show the measured range explicitly; the interval chart also marks zero.
      const extent = interval ? rows.flatMap(r => r.values) : values;
      const low = Math.min(...extent), high = Math.max(...extent);
      const min = low - .12*(high-low), max = high + .04*(high-low);
      const at = x => 100*(x-min)/(max-min);
      const ticks = Array.from({length:5}, (_,n) => '<span>'+(min+n*(max-min)/4).toFixed(4)+'</span>');
      area.innerHTML = '<div class="ticks"><div>'+ticks.join('')+'</div></div>'+rows.map(r => {
        const v = r.values[metric], [delta,lo,hi] = r.values;
        const mark = interval
          ? '<u style="left:'+at(0)+'%"></u><i style="left:'+at(lo)+'%;width:'+(at(hi)-at(lo))+'%"></i><b style="left:'+at(delta)+'%"></b>'
          : '<i style="width:'+at(v)+'%"></i>';
        const tip = interval ? '95% CI: ['+digits(lo)+', '+digits(hi)+']' : headers[metric]+': '+digits(v);
        return '<div class="chart-line '+(!interval && v===best(metric)?'best':'')+'" title="'+tip+'"><span>'+label(r.id)+
          '</span><div class="track '+(interval?'ci':'')+'">'+mark+'</div><b>'+digits(v)+'</b></div>';
      }).join('');
    }
    host.addEventListener('click', event => {
      const btn = event.target.closest('button');
      if (!btn) return;
      const view = btn.classList.contains('view');
      if (view) table = !table;
      else metric = Number(btn.dataset.metric);
      render();
      host.querySelector(view?'.view':'[aria-pressed=true]').focus({preventScroll:true});
    });
    window.addEventListener('project-language', render);
    render();
  }
  plot($('#benchmark'), scores.rows, false);
  plot($('#ablation'), mini ? scores.detail.slice().reverse() : scores.detail, mini);

  const sections = [...document.querySelectorAll('main > section')];
  const links = [...document.querySelectorAll('nav a')];
  const deck = $('.deck');
  const menu = $('#menu');
  const setMenu = open => {
    $('nav').classList.toggle('open', open);
    menu.setAttribute('aria-expanded', String(open));
  };
  menu.onclick = () => setMenu(menu.getAttribute('aria-expanded') !== 'true');
  document.addEventListener('click', e => { if (!menu.contains(e.target)) setMenu(false); });
  function localize() {
    document.title = root.dataset.project + ' | ' + $('.subtitle .' + t('en','zh')).textContent;
    $('#other').search = zh() ? '?lang=zh' : '';
    for (const [id,en,cn] of [['#prev','Previous','上一节'],['#next','Next','下一节'],['#close','End presentation','退出演示'],['#menu','Menu','目录'],['#lang','Switch to Chinese','切换为英文']]) {
      $(id).title = t(en,cn);
      $(id).setAttribute('aria-label', t(en,cn));
    }
  }
  localize();
  $('#lang').onclick = () => {
    root.lang = zh() ? 'en' : 'zh-CN';
    localize();
    if (location.protocol !== 'file:') {
      const url = new URL(location.href);
      url.searchParams.set('lang', t('en','zh'));
      history.replaceState(null, '', url);
    }
    window.dispatchEvent(new Event('project-language'));
    updateNav();
  };

  let current = 0;
  const wide = $('#wide');
  const reading = $('#reading');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  let transition;
  function updateWide() {
    wide.hidden = !document.fullscreenEnabled;
    wide.setAttribute('aria-pressed', String(!!document.fullscreenElement));
    wide.title = document.fullscreenElement ? t('Exit fullscreen','退出全屏') : t('Fullscreen','全屏');
    wide.setAttribute('aria-label',wide.title);
  }
  wide.onclick = async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await root.requestFullscreen();
    } catch { wide.hidden = true; }
  };
  updateWide();
  document.addEventListener('fullscreenchange',updateWide);
  window.addEventListener('project-language',updateWide);
  function updateNav() {
    if (deck.hidden) {
      const top = $('header').offsetHeight + 60;
      current = sections.reduce((n,s,i) => s.getBoundingClientRect().top <= top ? i : n,0);
      if (scrollY + innerHeight >= document.body.scrollHeight - 3) current = sections.length-1;
    }
    const ratio = deck.hidden ? scrollY / Math.max(1,document.documentElement.scrollHeight-innerHeight) : (current+1)/sections.length;
    reading.style.transform = 'scaleX('+Math.min(1,Math.max(0,ratio))+')';
    links.forEach((a,i) => {
      if (i===current) a.setAttribute('aria-current','location');
      else a.removeAttribute('aria-current');
    });
  }
  function slide(index) {
    const previous = current;
    current = Math.max(0,Math.min(index,sections.length-1));
    const forward = current >= previous;
    const apply = () => {
      sections.forEach((s,i) => s.hidden = !deck.hidden && i !== current);
      $('main').scrollTop = 0;
      window.scrollTo({top:0,behavior:'instant'});
      $('#prev').disabled = !current;
      $('#next').disabled = current===sections.length-1;
      $('#number').textContent = (current+1)+' / '+sections.length;
      updateNav();
    };
    transition?.skipTransition();
    if (reduced.matches || previous===current) return apply();
    root.classList.toggle('backwards',!forward);
    if (document.startViewTransition) {
      transition = document.startViewTransition(apply);
    } else {
      apply();
      sections[current].animate([{opacity:0,transform:'translateX('+(forward?40:-40)+'px)'},{opacity:1,transform:'none'}],
        {duration:410,easing:'cubic-bezier(.15,.75,.25,1)'});
    }
  }
  function end() {
    transition?.skipTransition();
    if(document.fullscreenElement) document.exitFullscreen().catch(()=>{});
    deck.hidden = true;
    document.body.classList.remove('presenting');
    sections.forEach(s => s.hidden = false);
    sections[current].scrollIntoView({behavior:'instant'});
    links[current].focus({preventScroll:true});
    updateNav();
  }
  $('#present').onclick = () => {
    document.body.classList.add('presenting');
    deck.hidden = false;
    slide(0);
    $('#next').focus({preventScroll:true});
  };
  $('#next').onclick = () => slide(current+1);
  $('#prev').onclick = () => slide(current-1);
  $('#close').onclick = end;
  document.addEventListener('click', e => {
    const a = e.target.closest('a[href^="#"]');
    if (!deck.hidden && a) {
      e.preventDefault();
      slide(sections.findIndex(s => s.id === a.hash.slice(1)));
    }
  });
  window.addEventListener('keydown', e => {
    if ($('#lightbox').open || e.defaultPrevented) return;
    if (e.key === 'Escape') {
      if (menu.getAttribute('aria-expanded') === 'true') setMenu(false);
      else if (!deck.hidden) end();
      return;
    }
    if (deck.hidden || e.target.matches('input,select,textarea') || e.altKey || e.ctrlKey || e.metaKey) return;
    if (e.key === 'ArrowRight' || e.key === 'PageDown') { e.preventDefault(); slide(current+1); }
    if (e.key === 'ArrowLeft' || e.key === 'PageUp') { e.preventDefault(); slide(current-1); }
  });
  let swipe;
  document.querySelector('main').addEventListener('touchstart', e=>{
    swipe = deck.hidden || e.touches.length!==1 || e.target.closest('button,a,.plot-area,select,input') ? null : e.touches[0];
  },{passive:true});
  document.querySelector('main').addEventListener('touchend', e=>{
    if(!swipe || deck.hidden) return;
    const dx=e.changedTouches[0].clientX-swipe.clientX, dy=e.changedTouches[0].clientY-swipe.clientY;
    if (Math.abs(dx)>65 && Math.abs(dx)>2*Math.abs(dy)) slide(current-Math.sign(dx));
    swipe=null;
  });
  document.addEventListener('toggle',updateNav,true);
  window.addEventListener('scroll', updateNav, {passive:true});
  window.addEventListener('resize', updateNav);
  updateNav();
})();
