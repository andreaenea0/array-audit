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
