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
  put("size", data.points.length);
  put("shape", data.shape.join(" × ") || "Scalar");
  for (const id of ["reference", "candidate", "id"]) put(id, data[id]);

  function update() {
    const a = get("atol").valueAsNumber, r = get("rtol").valueAsNumber;
    const valid = [a,r].every(x => Number.isFinite(x) && x >= 0);
    const result = valid && query(data, a, r);
    put("decision", !valid ? "INVALID" : result.passed ? "PASS" : "FAIL");
    get("decision").className = result.passed ? "pass" : "fail";
    put("minimum-a", valid ? display(result.minimum_atol) : "—");
    put("minimum-r", valid ? display(result.minimum_rtol) : "—");
    put("status", !valid ? "Enter finite, nonnegative tolerances." :
      data.bad ? data.bad + " nonfinite mismatches prevent a pass at every tolerance." :
      result.passed ? "Every pair satisfies the policy." :
      "At least one finite pair exceeds the tolerance.");
    const w = result.witness;
    put("coordinate", w ? w.coord : "—");
    put("pair-a", w ? w.a : "—");
    put("pair-b", w ? w.b : "—");
    put("hint", !valid ? "" : w ? "This cell sets the absolute tolerance floor at the current relative tolerance." :
      "The relative term alone covers all finite pairs.");
    const marker = get("marker");
    marker.replaceChildren();
    const inView = valid && r <= data.xs && a <= data.ys;
    put("offscreen", valid && !inView ? "Point outside the plotted range" : "");
    if (inView) {
      const x = 96 + 560 * (r/data.xs), y = 282 - 240 * (a/data.ys);
      const add = (name, attrs) => {
        const node = document.createElementNS("http://www.w3.org/2000/svg", name);
        for (const [k,v] of Object.entries(attrs)) node.setAttribute(k, v);
        marker.appendChild(node);
      };
      add("path", {d:"M96 "+y+" H"+x+" V282",stroke:"#122e44",fill:"none","stroke-dasharray":"4 4"});
      add("circle", {cx:x,cy:y,r:8,fill:result.passed?"#006c63":"#b33a11",stroke:"white","stroke-width":3});
    }
  }
  function select(a,r) {
    get("atol").value = a;
    get("rtol").value = r;
    update();
  }
  const reset = () => select(data.atol, data.rtol);
  get("atol").addEventListener("input", update);
  get("rtol").addEventListener("input", update);
  get("reset").addEventListener("click", reset);
  get("chart").addEventListener("click", event => {
    const svg = get("chart"), point = svg.createSVGPoint();
    point.x = event.clientX;
    point.y = event.clientY;
    const {x,y} = point.matrixTransform(svg.getScreenCTM().inverse());
    if (x >= 96 && x <= 656 && y >= 42 && y <= 282) {
      select((data.ys*((282-y)/240)).toPrecision(5), (data.xs*((x-96)/560)).toPrecision(5));
    }
  });
  reset();
}
