// Keep signs and integer bits when reconstructing the exact stored residuals.
function readCells(data) {
  function signed(text) {
    if (!data.floating) return BigInt(text) * unit;
    const value = Number(text);
    return value < 0 ? -toUnits(-value) : toUnits(value);
  }
  const abs = n => n < 0n ? -n : n;
  return data.cells.map(([i, j, a, b]) => {
    const x = signed(a);
    return {i, j, a, b, x:abs(x), d:abs(signed(b) - x)};
  });
}

function selectedCells(cells, absolute, relative) {
  const offset = toUnits(absolute) * unit, slope = toUnits(relative);
  return cells.filter(p => p.d * unit > offset + slope * p.x);
}

// The least allowed error for one magnitude. Return a fraction in common units.
function edgeIndex(vertices, x) {
  let lo = 0, hi = vertices.length;
  while (hi > lo + 1) {
    const mid = (lo + hi) >> 1;
    if (vertices[mid].x > x) hi = mid;
    else lo = mid;
  }
  return lo;
}

function allowance(vertices, x) {
  const lo = edgeIndex(vertices, x);
  const p = vertices[lo], q = vertices[lo+1];
  if (!q) return [p.d, 1n];
  return [p.d * (q.x - x) + q.d * (x - p.x), q.x - p.x];
}

// Try the binary64 neighbors of the exact slope. Verify the baseline and
// the selected cell separately before offering any policy for replay.
function replayCell(data, vertices, cell) {
  const i = edgeIndex(vertices,cell.x);
  const p = vertices[i], q = vertices[i+1];
  const r = q ? upward(q.d-p.d,q.x-p.x) : 0;
  const trials = [r ?? Number.MAX_VALUE];
  if (r > 0) {
    bits.setFloat64(0,r);
    bits.setBigUint64(0,bits.getBigUint64(0)-1n);
    trials.push(bits.getFloat64(0));
  }
  for (const relative of trials) {
    const absolute = query(data,0,relative).minimum_atol;
    if (absolute !== null && query(data,absolute,relative).passed &&
        selectedCells([cell],absolute,relative).length) return [absolute,relative];
  }
  return null;
}

// Draw isolines through a sampled field. Only these background strokes use
// quantized data. An ambiguous square is split according to its center value.
function contours(grid, height, width) {
  const rows = grid.length, cols = grid[0].length;
  const positions = (n, m) => Array.from({length:m}, (_, i) =>
    (Math.floor(i * (n - 1) / Math.max(1,m - 1)) + 0.5) / n);
  const xs = positions(width,cols), ys = positions(height,rows);
  const path = new Path2D();
  for (let i=1; i<rows; i++) {
    for (let j=1; j<cols; j++) {
      const corners = [
        [xs[j-1],ys[i-1],grid[i-1][j-1]], [xs[j],ys[i-1],grid[i-1][j]],
        [xs[j],ys[i],grid[i][j]], [xs[j-1],ys[i],grid[i][j-1]]
      ];
      const z = corners.map(c => c[2]);
      if (z.includes(-2048)) continue;
      const low = Math.min(...z), high = Math.max(...z);
      for (let level = Math.ceil(low/52)*52; level < high; level+=52) {
        const points = [];
        for (let k=0; k<4; k++) {
          const [x,y,a] = corners[k], [u,v,b] = corners[(k+1)%4];
          if ((a > level) === (b > level)) continue;
          const f = (level-a)/(b-a);
          points.push([x+(u-x)*f, y+(v-y)*f]);
        }
        if (points.length === 4 && (z.reduce((a,b) => a+b)/4 > level) !== (z[0] > level)) {
          points.push(points.shift());
        }
        for (let k=0; k<points.length; k+=2) {
          path.moveTo(...points[k]);
          path.lineTo(...points[k+1]);
        }
      }
    }
  }
  return path;
}

function mountLocation(data) {
  const el = id => document.getElementById(id);
  const put = (id, value) => { el(id).textContent = value; };
  const count = n => n.toLocaleString("en-US");
  const [height,width] = data.shape;
  const [top,left] = data.offsets;
  const unitX = toUnits(data.xs), unitY = toUnits(data.ys)*BigInt(data.yscale);
  const cells = readCells(data);
  const vertices = data.points.map(p => ({x:BigInt(p.x),d:BigInt(p.d)}));
  if (!vertices.length || vertices[0].x !== 0n) vertices.unshift({x:0n,d:0n});
  const terrain = contours(data.context,height,width);
  const number = x => x === null ? "> 1.7977e308" :
    x === 0 ? "0" : String(Number(x.toPrecision(6)));
  const ratio = (x,y) => Number((x << 32n) / y) / 4294967296;
  const decimal = (n,d) => number(upward(n,d*unit));
  const color = key => getComputedStyle(document.documentElement).getPropertyValue("--"+key).trim();
  const valid = n => Number.isFinite(n) && n >= 0;
  let repaired = false;
  let all = true, active = cells, chosen = cells[0];
  let absolute, relative, warning = "";
  if (data.membrane) {
    const restored = readCells({...data,cells:data.cells.map(([i,j,a],k) => [i,j,a,data.restored[k]])});
    restored.forEach((value,k) => {
      const [n,d]=allowance(vertices,value.x);
      if (value.d*d > n) throw new Error("Invalid repair at cell "+k);
      cells[k].repair=value;
    });
    el("fix").hidden=false;
    document.title = "Two ways to store a wave · Array Audit";
    put("title","Two ways to store a wave");
    put("intro","Switching from FP16 to scaled int16 cuts RMS error eightfold. Yet the orange cells break tolerances that FP16 passed. Select a point to see the same cell in both figures.");
    chosen = cells.find(p => p.i === 64 && p.j === 3) || chosen;
    el("reproduce").hidden = false;
  }
  put("shape",height+" × "+width);
  put("base",data.baseline);
  put("ref",data.hashes.reference);
  put("new",data.hashes.candidate);
  el("map").nextElementSibling.lastElementChild.textContent = "Row "+top+" at top";
  el("rtol").value = data.span/2;
  el("atol").value = data.membrane ? 1e-7 : query(data,0,data.span/2).minimum_atol ?? "";

  const opening=el("intro").textContent;
  function canvas(id) {
    const node=el(id), w=node.clientWidth, h=node.clientHeight;
    const scale = Math.max(2,window.devicePixelRatio || 1);
    node.width=Math.round(w*scale);
    node.height=Math.round(h*scale);
    const g=node.getContext("2d");
    g.scale(scale,scale);
    return {w,h,g};
  }
  function mark(g,x,y) {
    g.beginPath();
    g.arc(x,y,7,0,Math.PI*2);
    for (const [ink,stroke] of [["paper",4],["ink",1.6]]) {
      g.strokeStyle=color(ink);
      g.lineWidth=stroke;
      g.stroke();
    }
  }
  function drawField() {
    const {w,h,g} = canvas("map");
    if (!w || !h) return;
    g.save();
    g.scale(w,h);
    g.strokeStyle=color("blue");
    g.lineWidth=1/w;
    g.globalAlpha=0.73;
    g.stroke(terrain);
    g.restore();
    g.strokeStyle=color("line");
    g.strokeRect(0,0,w,h);
    g.fillStyle=color(repaired ? "ok" : "dot");
    const dx=Math.max(2.4,w/width), dy=Math.max(2.4,h/height);
    for (const p of active) {
      p.mx=w*(p.j+.5)/width;
      p.my=h*(p.i+.5)/height;
      g.fillRect(p.mx-dx/2,p.my-dy/2,dx,dy);
    }
    if (chosen) mark(g,chosen.mx,chosen.my);
  }
  function limit(x) {
    return all ? allowance(vertices,x) : [toUnits(absolute)*unit + toUnits(relative)*x,unit];
  }
  function drawPlot() {
    const {w,h,g}=canvas("plot");
    g.font="12px system-ui, sans-serif";
    const pad=Math.max(45,g.measureText(number(data.ys*.75)).width+12);
    const right=w-10, bottom=h-29, top=28, range=bottom-top;
    const X=x => pad + (right-pad)*x;
    const Y=y => bottom - range*y;
    g.fillStyle=color("dim");
    g.fillText(data.yscale === 2 ? "Absolute error ÷ 2" : "Absolute error",pad,13);
    for (let j=0; j<=4; j++) {
      const t=j/4;
      g.strokeStyle=color(j===0 ? "line" : "fine");
      g.lineWidth=1;
      g.beginPath();
      g.moveTo(X(t),bottom); g.lineTo(X(t),top);
      g.moveTo(pad,Y(t)); g.lineTo(right,Y(t));
      g.stroke();
      g.textAlign="right";
      g.fillText(number(data.ys*t),pad-7,Y(t)+4);
      g.textAlign=j===4 ? "right" : "center";
      if (j%2===0 || right-pad>350) g.fillText(number(data.xs*t),X(t),bottom+19);
    }
    g.save();
    g.beginPath();
    g.rect(pad-2,top-2,right-pad+4,range+4);
    g.clip();
    g.fillStyle=color(repaired ? "ok" : "dot");
    for (const p of active) {
      p.px=X(ratio(p.x,unitX));
      p.py=Y(ratio(repaired ? p.repair.d : p.d,unitY));
      if (repaired) {
        const old=Y(ratio(p.d,unitY));
        g.globalAlpha=.13;
        g.beginPath();
        g.arc(p.px,old,1.8,0,Math.PI*2);
        g.fill();
        g.globalAlpha=1;
        if (p===chosen) {
          g.strokeStyle=color("ink");
          g.setLineDash([3,3]);
          g.beginPath();
          g.moveTo(p.px,old);
          g.lineTo(p.px,p.py);
          g.stroke();
          g.setLineDash([]);
          mark(g,p.px,old);
        }
      }
      g.beginPath();
      g.arc(p.px,p.py,1.9,0,Math.PI*2);
      g.fill();
    }
    if (!warning) {
      g.strokeStyle=color("blue"); g.lineWidth=2;
      g.beginPath();
      const knots=all ? vertices.map(p => p.x).filter(x => x>0 && x<unitX) : [];
      let previous;
      for (const x of [0n,...knots,unitX]) {
        const [n,d]=limit(x);
        const delta=n-d*unitY;
        if (delta>0n) {
          if (previous) {
            const [px,pn,pd] = previous;
            const gap = unitY*pd-pn;
            const stop=px + (x-px)*gap*d / (gap*d + delta*pd);
            g.lineTo(X(ratio(stop,unitX)),top);
          }
          break;
        }
        g.lineTo(X(ratio(x,unitX)),Y(ratio(n,d*unitY)));
        previous=[x,n,d];
      }
      g.stroke();
    }
    g.restore();
    if (chosen) mark(g,chosen.px,chosen.py);
  }
  function show() {
    drawField();
    drawPlot();
    const p=chosen;
    el("prev").disabled=el("next").disabled=active.length < 2;
    el("numbers").hidden=!p;
    put("where",p ? "Cell ["+(p.i+top)+", "+(p.j+left)+"]" : "No selected cell");
    put("verdict",p ? (all ? "Loses a baseline tolerance" : "Fails this tolerance pair") : "");
    if (repaired) put("verdict","Every baseline tolerance passes");
    el("replay").hidden=!p || repaired;
    el("replay").disabled=false;
    put("replay","Replay this cell");
    if (!p) return;
    const value = repaired ? p.repair : p;
    put("value-name",repaired ? "Repaired value" : "New value");
    put("a",p.a); put("b",value.b);
    put("error",decimal(value.d,1n)); put("budget",decimal(...limit(p.x)));
    put("limit",all ? "Smallest allowance" : "Allowance at this pair");
  }
  let timer;
  function pause() {
    clearInterval(timer);
    timer = null;
    put("play","Play sweep");
  }
  function update(useAll, useFloor=false, playing=false, fix=false) {
    if (!playing) pause();
    repaired=fix;
    all=useAll;
    document.body.classList.toggle("fixed",fix);
    el("controls").hidden=fix;
    el("solution").hidden=!fix;
    put("map-title",fix ? "Where FP16 is needed" : "Where it breaks");
    put("intro",fix ? "Keep the fixed-point values wherever possible. Restore FP16 only at the cells that lost a tolerance. Select a point to see its error fall below the blue line." : opening);
    relative=el("rtol").valueAsNumber;
    const floor=valid(relative) ? query(data,0,relative).minimum_atol : null;
    if (useFloor) el("atol").value=floor ?? "";
    absolute=el("atol").valueAsNumber;
    warning="";
    if (!all) {
      if (!valid(relative)) warning="Use a finite nonnegative relative tolerance.";
      else if (floor === null) warning="No finite absolute tolerance passes the baseline here.";
      else if (!valid(absolute)) warning="Use a finite nonnegative absolute tolerance.";
      else if (absolute<floor) warning="The baseline also fails. Set the absolute tolerance to at least "+floor+".";
    }
    el("all").setAttribute("aria-pressed",String(all && !fix));
    el("fix").setAttribute("aria-pressed",String(fix));
    el("single").setAttribute("aria-pressed",String(!all));
    active=all ? cells : warning ? [] : selectedCells(cells,absolute,relative);
    if (!active.includes(chosen)) chosen=active[0];
    put("count",warning ? "—" : count(active.length));
    put("status",warning ? "outside baseline" : "of "+count(width*height)+" cells "+(all ? "affected" : "failing"));
    if (fix) {
      put("count","0");
      put("status","of "+count(width*height)+" cells still failing");
    }
    put("legend",all ? "Baseline limit" : "Selected allowance");
    el("usage").classList.toggle("warning",Boolean(warning));
    put("usage",warning || (all ?
      "Drag the slider to test one pair at a time. Each step uses the smallest absolute tolerance that still passes the baseline." :
      "The baseline passes. The slider follows its minimum absolute tolerance. Edit either number to test your own pair."));
    show();
  }
  for (const id of ["map","plot"]) {
    el(id).addEventListener("click",event => {
      if (!active.length) return;
      pause();
      const bounds=el(id).getBoundingClientRect();
      const x=event.clientX-bounds.left, y=event.clientY-bounds.top;
      const dist=p => id==="map" ? (p.mx-x)**2+(p.my-y)**2 : (p.px-x)**2+(p.py-y)**2;
      chosen=active.reduce((a,b) => dist(a) <= dist(b) ? a : b);
      show();
    });
  }
  for (const [id,delta] of [["prev",-1],["next",1]]) {
    el(id).onclick=() => {
      pause();
      chosen=active[(active.indexOf(chosen)+delta+active.length)%active.length];
      show();
    };
  }
  el("replay").onclick=() => {
    pause();
    const pair = replayCell(data, vertices, chosen);
    if (!pair) {
      put("replay","No binary64 replay at this limit");
      el("replay").disabled=true;
      return;
    }
    const [absolute,relative] = pair;
    el("atol").value=absolute;
    el("rtol").value=relative;
    el("sweep").value=1000*Math.min(1,relative/data.span);
    update(false);
  };
  el("play").onclick=() => {
    if (timer) { pause(); return; }
    put("play","Pause");
    let tick=data.membrane ? 400 : 0;
    timer=setInterval(() => {
      el("sweep").value=tick;
      el("rtol").value=data.span*(tick/1000);
      update(false,true,true);
      if (tick>=1000) pause();
      tick+=data.membrane && tick<500 ? 2 : 10;
    },65);
  };
  el("fix").onclick=() => update(true,false,false,true);
  el("all").onclick=() => update(true);
  el("single").onclick=() => update(false);
  el("sweep").oninput=() => {
    el("rtol").value=data.span*(el("sweep").valueAsNumber/1000);
    update(false,true);
  };
  el("rtol").oninput=() => {
    const x=el("rtol").valueAsNumber;
    if (valid(x)) el("sweep").value=1000*Math.min(1,x/data.span);
    update(false);
  };
  el("atol").oninput=() => update(false);
  el("floor").onclick=() => update(false,true);
  window.addEventListener("resize",show);
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change",show);
  update(true);
}
