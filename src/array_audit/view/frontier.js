"use strict";

// Convert a nonnegative binary64 number to units of 2^-1074 without rounding.
const unit = 1n << 1074n;
const bits = new DataView(new ArrayBuffer(8));
function toUnits(x) {
  bits.setFloat64(0, x);
  const u = bits.getBigUint64(0);
  const exp = (u >> 52n) & 2047n;
  const mantissa = u & ((1n << 52n) - 1n);
  return exp === 0n ? mantissa : (mantissa | (1n << 52n)) << (exp - 1n);
}

// Round a nonnegative rational up to the nearest admissible binary64.
function upward(n, d) {
  if (!d) return null;
  const units = (n * unit + d - 1n) / d;
  const shift = Math.max(0, units.toString(2).length - 53);
  const step = 1n << BigInt(shift);
  const value = Number((units + step - 1n) / step) * 2 ** (shift - 1074);
  return Number.isFinite(value) ? value : null;
}

function query(data, atol, rtol) {
  const a = toUnits(atol), r = toUnits(rtol);
  let required = 0n, witness = null, num = 0n, den = 1n;
  for (const point of data.points) {
    const x = BigInt(point.x), d = BigInt(point.d);
    const need = d * unit - r * x;
    if (need > required) {
      required = need;
      witness = point;
    }
    if ((d - a) * den > num * x) {
      num = d - a;
      den = x;
    }
  }
  return {
    passed: !data.bad && a * unit >= required,
    minimum_atol: data.bad ? null : upward(required, unit * unit),
    minimum_rtol: data.bad ? null : upward(num, den),
    witness
  };
}

function mount(data) {
  const get = id => document.getElementById(id);
  const put = (id, value) => { get(id).textContent = value; };
  const display = value => value === null ? "No finite value" :
    value > Number.MAX_SAFE_INTEGER ? value.toExponential() : String(value);
  put("count", BigInt(data.elements).toLocaleString("en-US"));
  put("shape", data.shape.join(" × ") || "Scalar");

  function evidence(run, label) {
    for (const key of ["reference", "candidate", "id"]) {
      const dt = document.createElement("dt"), dd = document.createElement("dd");
      dt.textContent = label + (key === "id" ? "frontier" : key) + " · SHA-256";
      dd.textContent = run[key];
      get("hashes").append(dt, dd);
    }
  }
  evidence(data, data.other ? "Baseline " : "Input ");
  if (data.other) {
    const second = get("first").cloneNode(true);
    second.id = "second";
    for (const el of second.querySelectorAll("[id]")) el.id += "-2";
    get("first").after(second);
    put("name", "Baseline");
    put("name-2", "New run");
    put("title", "Tolerance frontiers");
    put("intro", {
      equal: "The two runs accept the same tolerance pairs.",
      improved: "The new run preserves all previously passing tolerances and gains some.",
      regressed: "The new run loses some previously passing tolerances.",
      crossed: "The new run gains some tolerances and loses others."
    }[data.relation]);
    evidence(data.other, "New run ");
    put("hint", "Click the plot or edit both tolerances. The hatched area separates the two frontiers. Each run passes on or above its line.");
  } else {
    put("intro", data.points.length + " retained constraints from the pointwise comparison.");
    put("name", "Selected policy");
    put("hint", "Click the plot or edit both tolerances. On or above the line, every finite pair passes.");
  }

  function show(run, valid, a, r, suffix) {
    const q = valid ? query(run, a, r) : null;
    const w = q && q.witness;
    put("decision"+suffix, !q ? "INVALID" : q.passed ? "PASS" : "FAIL");
    get("decision"+suffix).className = q && q.passed ? "pass" : "fail";
    put("minimum-a"+suffix, q ? display(q.minimum_atol) : "—");
    put("minimum-r"+suffix, q ? display(q.minimum_rtol) : "—");
    put("coordinate"+suffix, w ? w.coord : "—");
    put("pair-a"+suffix, w ? w.a : "—");
    put("pair-b"+suffix, w ? w.b : "—");
    return q;
  }
  function status(q, other) {
    if (!q) return "Enter finite, nonnegative tolerances.";
    if (data.bad) return data.bad + " nonfinite mismatches prevent a pass at every tolerance.";
    if (!other) return q.passed ? "Every pair satisfies the policy." :
      "At least one finite pair exceeds the tolerance.";
    if (q.passed === other.passed) return q.passed ? "Both runs pass." : "Both runs fail.";
    return q.passed ? "Only the baseline passes." : "Only the new run passes.";
  }
  function update() {
    const a = get("atol").valueAsNumber, r = get("rtol").valueAsNumber;
    const valid = [a,r].every(x => Number.isFinite(x) && x >= 0);
    const q = show(data, valid, a, r, "");
    const other = data.other && show(data.other, valid, a, r, "-2");
    put("status", status(q, other));
    const marker = get("marker");
    marker.replaceChildren();
    const inView = valid && r <= data.xs && a <= data.ys;
    put("offscreen", valid && !inView ? "Point outside the plotted range. " : "");
    if (inView) {
      const x = 96 + 560 * (r/data.xs), y = 282 - 240 * (a/data.ys);
      const add = (name, attrs) => {
        const node = document.createElementNS("http://www.w3.org/2000/svg", name);
        for (const [k,v] of Object.entries(attrs)) node.setAttribute(k, v);
        marker.appendChild(node);
      };
      add("path", {d:"M96 "+y+" H"+x+" V282"});
      add("circle", {cx:x,cy:y,r:7});
    }
  }
  function select(policy) {
    get("atol").value = policy.atol;
    get("rtol").value = policy.rtol;
    update();
  }
  get("atol").addEventListener("input", update);
  get("rtol").addEventListener("input", update);
  get("reset").addEventListener("click", () => select(data));
  for (const key of ["regression", "improvement"]) {
    if (!data[key]) continue;
    get(key).hidden = false;
    get(key).addEventListener("click", () => select(data[key]));
  }
  get("chart").addEventListener("click", event => {
    const svg = get("chart"), point = svg.createSVGPoint();
    point.x = event.clientX;
    point.y = event.clientY;
    const {x,y} = point.matrixTransform(svg.getScreenCTM().inverse());
    if (x >= 96 && x <= 656 && y >= 42 && y <= 282) {
      select({atol:(data.ys*((282-y)/240)).toPrecision(5), rtol:(data.xs*((x-96)/560)).toPrecision(5)});
    }
  });
  select(data.regression || data.improvement || data);
}
