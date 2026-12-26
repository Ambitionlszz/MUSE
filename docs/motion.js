(() => {
  const $ = s => document.querySelector(s);
  const mini = document.documentElement.dataset.project === 'MiniOneRec';
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const art = $('.source-art');
  const box = $('#lightbox');
  const steps = [...document.querySelectorAll('[data-region]')];
  const captions = document.querySelectorAll('#framework figcaption p');
  const mask = $('.spot');
  // Relative coordinates in each upstream framework image.
  const areas = mini ? [[0,0,100,100],[1,6,37,28],[1,34,51,56],[54,6,45,84]]
    : [[0,0,100,100],[0,0,32.5,100],[32.5,0,36,100],[68.5,0,31.5,100]];
  function select(k) {
    steps.forEach((el,j) => {
      el.setAttribute('aria-pressed',j===k);
      captions[j].hidden = k!==j;
    });
    const [x,y,w,h]=areas[k];
    mask.classList.toggle('on',k!==0);
    Object.assign(mask.style,{left:x+'%',top:y+'%',width:w+'%',height:h+'%'});
  }
  mask.hidden=false;
  steps.forEach((el,j)=>el.onclick=()=>select(j));
  select(0);
  const label = () => {
    const zh=document.documentElement.lang.startsWith('zh');
    for(const [el,en,cn] of [[art,'Expand figure','放大原图'],[$('.zoom'),'Expand figure','放大原图'],
      [$('.dismiss'),'Close','关闭'],[$('.zoom-toggle'),box.classList.contains('zoomed')?'Fit':'Zoom in',box.classList.contains('zoomed')?'适应屏幕':'放大']]){
      el.title=zh?cn:en;
      el.setAttribute('aria-label',el.title);
    }
  };
  label();
  window.addEventListener('project-language',label);
  art.onclick=$('.zoom').onclick=()=>{
    box.classList.remove('zoomed');
    box.showModal();
    label();
  };
  box.onclick=e=>{if(e.target===box) box.close()};
  $('.zoom-toggle').onclick=$('.scroll-art img').onclick=e=>{
    const scroller=$('.scroll-art');
    const bounds=$('.scroll-art img').getBoundingClientRect();
    const x=e.target.tagName==='IMG'?(e.clientX-bounds.left)/bounds.width:.5;
    const y=e.target.tagName==='IMG'?(e.clientY-bounds.top)/bounds.height:.5;
    box.classList.toggle('zoomed');
    scroller.scrollLeft=scroller.scrollWidth*x-scroller.clientWidth/2;
    scroller.scrollTop=scroller.scrollHeight*y-scroller.clientHeight/2;
    label();
  };

  // Trace the curves of the raster cover; draw only while it is on screen.
  const canvas=$('#flow'), ctx=canvas.getContext('2d');
  const palette=mini?['#029b88','#1a5cb9','#047694']:['#db4928','#f37328','#127fa5'];
  const tracks=mini ? [[116,272,433,462,433,446,476,453,428,342,261],
    [493,427,319,415,497,485,457,404,433,320,158],[98,226,325,405,462,437,416,437,376,240,182]]
    : [[355,310,361,444,484,455,395,392,331,188,125],[470,422,375,393,433,466,479,451,369,380,338],[96,287,386,418,442,479,441,372,338,238,280]];
  const anchors=[0,130,260,420,600,770,945,1090,1190,1330,1440];
  function height(x,ys) {
    const j=Math.max(0,anchors.findIndex(a=>a>=x)-1);
    const t=(x-anchors[j])/(anchors[j+1]-anchors[j]);
    const a=ys[Math.max(0,j-1)], b=ys[j], c=ys[j+1], d=ys[Math.min(j+2,10)];
    return b+t*.5*(c-a+t*(2*a-5*b+4*c-d+t*(3*(b-c)+d-a)));
  }
  const particles=Array.from({length:108},(_,j)=>({
    band:j%3,x:j*439%1440,y:Math.sin(j*27)*18,speed:52+j%17*3,size:1.8+j%7*.65
  }));
  let raf,last=0,elapsed=0,paused=false;
  const freeze = $('#freeze');
  const pointer = {x:-1000,y:0};
  $('.hero').addEventListener('pointermove',e=>{
    const r=canvas.getBoundingClientRect();
    pointer.x=(e.clientX-r.left)*1440/r.width;
    pointer.y=(e.clientY-r.top)*520/r.height;
  });
  $('.hero').addEventListener('pointerleave',()=>pointer.x=-1000);
  freeze.addEventListener('click',()=>{paused=!paused;play()});
  new ResizeObserver(()=>{
    const ratio=Math.min(devicePixelRatio,2);
    canvas.width=canvas.clientWidth*ratio;
    canvas.height=canvas.clientHeight*ratio;
    ctx.setTransform(canvas.width/1440,0,0,canvas.height/520,0,0);
    play();
  }).observe(canvas);
  function paint(now) {
    raf=requestAnimationFrame(paint);
    if (now-last<24) return;
    elapsed+=Math.min(45,now-last);
    last=now;
    const time=elapsed;
    ctx.clearRect(0,0,1440,520);
    for (const p of particles) {
      const x=(p.x+time*p.speed/1000)%1440;
      let y=height(x,tracks[p.band])+p.y;
      const dist=Math.hypot(x-pointer.x,y-pointer.y);
      if(dist<160) y+=(pointer.y-y)*.4*(1-dist/160);
      y+=Math.sin(time*.0016+x*.008+p.band*1.5)*5;
      ctx.globalAlpha=.55+.37*Math.sin(time*.002+p.x);
      ctx.fillStyle=ctx.strokeStyle=palette[p.band];
      if(mini) ctx.fillRect(x,y,p.size,p.size);
      else {
        ctx.beginPath();
        ctx.moveTo(x,y);
        const end=Math.min(x+8*p.size,1440);
        for(let k=x+2;k<=end;k+=2)ctx.lineTo(k,height(k,tracks[p.band])+p.y);
        ctx.lineWidth=p.size*.5;
        ctx.stroke();
      }
    }
  }
  function play() {
    const zh=document.documentElement.lang.startsWith('zh');
    freeze.title=paused?(zh?'播放动效':'Play motion'):(zh?'暂停动效':'Pause motion');
    freeze.setAttribute('aria-label',freeze.title);
    freeze.setAttribute('aria-pressed',String(paused));
    cancelAnimationFrame(raf);
    if (paused) return;
    const {top,bottom}=canvas.getBoundingClientRect();
    if (bottom>0 && top<innerHeight && !document.hidden && !matchMedia(reduced.media).matches) {
      raf=requestAnimationFrame(paint);
    } else ctx.clearRect(0,0,1440,520);
  }
  new IntersectionObserver(play).observe(canvas);
  window.addEventListener('pageshow',play);
  window.addEventListener('resize',play);
  window.addEventListener('project-language',play);
  reduced.addEventListener('change',play);
  document.addEventListener('visibilitychange',play);

  const observer=new IntersectionObserver(entries=>{
    for(const {isIntersecting,target} of entries) if(isIntersecting) {
      observer.unobserve(target);
      if(!reduced.matches && !document.body.classList.contains('presenting')) {
        [...target.children].forEach((el,i)=>{
          el.animate([{opacity:.12,transform:'translateY(20px)'},{opacity:1,transform:'none'}],
            {duration:500,delay:Math.min(4,i)*70,fill:'backwards',easing:'cubic-bezier(.18,.8,.3,1)'});
        });
      }
    }
  },{rootMargin:'0px 0px -6% 0px'});
  document.querySelectorAll('.chapter .wrap').forEach(el=>observer.observe(el));
})();
