/*
 * Bland-Altman Method Agreement Statistical Engine
 * Standalone, offline-first, zero-dependency implementation.
 * Compatible with browser globals (window.BlandAltmanEngine),
 * Node CommonJS, and Node ESM default and named imports.
 */

'use strict';

const BlandAltmanEngine = (function () {
  const LOA_Z = 1.96;
  const STRICT_NUMBER_RE = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/;

  /* Lanczos log-gamma approximation (g = 7, n = 9) */
  const LANCZOS_COEFFS = [
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7
  ];

  function logGamma(z) {
    if (z < 0.5) {
      return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1 - z);
    }
    const shifted = z - 1;
    let acc = LANCZOS_COEFFS[0];
    for (let i = 1; i < LANCZOS_COEFFS.length; i += 1) {
      acc += LANCZOS_COEFFS[i] / (shifted + i);
    }
    const t = shifted + 7.5;
    return 0.5 * Math.log(2 * Math.PI) + (shifted + 0.5) * Math.log(t) - t + Math.log(acc);
  }

  /* Modified Lentz continued fraction for the incomplete beta function */
  function betaContinuedFraction(a, b, x) {
    const MAX_ITER = 300;
    const EPS = 3e-14;
    const FPMIN = 1e-300;

    const qab = a + b;
    const qap = a + 1;
    const qam = a - 1;
    let c = 1;
    let d = 1 - (qab * x) / qap;
    if (Math.abs(d) < FPMIN) d = FPMIN;
    d = 1 / d;
    let h = d;

    for (let m = 1; m <= MAX_ITER; m += 1) {
      const m2 = 2 * m;

      /* Even step */
      let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
      d = 1 + aa * d;
      if (Math.abs(d) < FPMIN) d = FPMIN;
      c = 1 + aa / c;
      if (Math.abs(c) < FPMIN) c = FPMIN;
      d = 1 / d;
      h *= d * c;

      /* Odd step */
      aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
      d = 1 + aa * d;
      if (Math.abs(d) < FPMIN) d = FPMIN;
      c = 1 + aa / c;
      if (Math.abs(c) < FPMIN) c = FPMIN;
      d = 1 / d;
      const delta = d * c;
      h *= delta;

      if (Math.abs(delta - 1) < EPS) {
        break;
      }
    }

    return h;
  }

  /* Regularized incomplete beta function I_x(a, b) */
  function regularisedBeta(x, a, b) {
    if (x <= 0) return 0;
    if (x >= 1) return 1;

    const front = Math.exp(
      logGamma(a + b) - logGamma(a) - logGamma(b) + a * Math.log(x) + b * Math.log(1 - x)
    );

    if (x < (a + 1) / (a + b + 2)) {
      return (front * betaContinuedFraction(a, b, x)) / a;
    }
    return 1 - (front * betaContinuedFraction(b, a, 1 - x)) / b;
  }

  /**
   * Exact two-tailed p-value for a Student-t statistic with df > 0.
   * @param {number} tAbs - Magnitude (or signed value; absolute value is used) of t.
   * @param {number} df - Degrees of freedom (df > 0).
   * @returns {number} Two-tailed p-value in [0, 1].
   */
  function studentTTwoTailedP(tAbs, df) {
    if (!Number.isFinite(df) || df <= 0) {
      throw new RangeError('Degrees of freedom must be a positive finite number.');
    }
    if (Number.isNaN(tAbs)) {
      throw new RangeError('t-statistic must not be NaN.');
    }
    const mag = Math.abs(tAbs);
    if (mag === 0) return 1;
    if (!Number.isFinite(mag)) return 0;

    const x = df / (df + mag * mag);
    const p = regularisedBeta(x, df / 2, 0.5);
    return Math.min(1, Math.max(0, p));
  }

  /**
   * Exact Student-t quantile (inverse CDF) via regularized incomplete beta
   * and bisection, accurate to well below 1e-7 for all df >= 1.
   * @param {number} p - Cumulative probability in (0, 1).
   * @param {number} df - Degrees of freedom (df >= 1).
   * @returns {number} Quantile t such that P(T <= t) = p.
   */
  function studentTQuantile(p, df) {
    if (!Number.isFinite(p) || p <= 0 || p >= 1) {
      throw new RangeError('Probability p must lie strictly between 0 and 1.');
    }
    if (!Number.isFinite(df) || df < 1) {
      throw new RangeError('Degrees of freedom must be at least 1.');
    }
    if (p === 0.5) return 0;
    if (p < 0.5) return -studentTQuantile(1 - p, df);

    const targetTwoTailed = 2 * (1 - p);
    let lo = 0;
    let hi = 1;

    /* Expand upper bracket until two-tailed p <= targetTwoTailed */
    while (studentTTwoTailedP(hi, df) > targetTwoTailed) {
      lo = hi;
      hi *= 2;
      if (hi > 1e12) break;
    }

    for (let iter = 0; iter < 100; iter += 1) {
      const mid = 0.5 * (lo + hi);
      const pMid = studentTTwoTailedP(mid, df);
      if (pMid > targetTwoTailed) {
        lo = mid;
      } else {
        hi = mid;
      }
      if (hi - lo <= 1e-12 * Math.max(1, hi)) {
        break;
      }
    }

    return 0.5 * (lo + hi);
  }

  function stripQuotes(token) {
    const trimmed = token.trim();
    if (
      (trimmed.startsWith('"') && trimmed.endsWith('"')) ||
      (trimmed.startsWith("'") && trimmed.endsWith("'"))
    ) {
      return trimmed.slice(1, -1).trim();
    }
    return trimmed;
  }

  function splitLineTokens(line) {
    let rawTokens;
    if (line.includes('\t')) {
      rawTokens = line.split('\t');
    } else if (line.includes(',')) {
      rawTokens = line.split(',');
    } else if (line.includes(';')) {
      rawTokens = line.split(';');
    } else {
      rawTokens = line.trim().split(/\s+/);
    }

    const cleaned = rawTokens.map(stripQuotes);
    while (cleaned.length > 0 && cleaned[cleaned.length - 1] === '') {
      cleaned.pop();
    }
    return cleaned;
  }

  function isNumericToken(token) {
    if (!STRICT_NUMBER_RE.test(token)) return false;
    return Number.isFinite(Number(token));
  }

  /**
   * Parse pasted CSV, TSV, semicolon, or whitespace-separated paired measurements.
   * Gracefully skips a single non-numeric header row and blank lines.
   * Throws an Error with a descriptive message if fewer than 3 valid pairs exist
   * or if non-numeric values appear in data rows.
   */
  function parsePairedText(text) {
    if (typeof text !== 'string' || text.trim().length === 0) {
      const err = new Error('Please enter or upload at least 3 paired numeric measurements.');
      err.code = 'EMPTY_INPUT';
      throw err;
    }

    const rawLines = text.split(/\r?\n/);
    const pairs = [];
    let methodAName = 'Method A';
    let methodBName = 'Method B';
    let skippedRows = 0;
    let headerDetected = false;
    let sawFirstNonEmpty = false;

    for (let idx = 0; idx < rawLines.length; idx += 1) {
      const lineNumber = idx + 1;
      const trimmed = rawLines[idx].trim();
      if (trimmed.length === 0) {
        skippedRows += 1;
        continue;
      }

      const tokens = splitLineTokens(trimmed);
      if (tokens.length < 2) {
        const err = new Error(
          `Line ${lineNumber} must contain two values separated by a comma, tab, or space.`
        );
        err.code = 'INVALID_ROW';
        err.line = lineNumber;
        throw err;
      }

      const colAValid = isNumericToken(tokens[0]);
      const colBValid = isNumericToken(tokens[1]);

      if (!sawFirstNonEmpty) {
        sawFirstNonEmpty = true;
        if (!colAValid || !colBValid) {
          headerDetected = true;
          methodAName = tokens[0] || 'Method A';
          methodBName = tokens[1] || 'Method B';
          continue;
        }
      }

      if (!colAValid || !colBValid) {
        const err = new Error(
          `Line ${lineNumber} contains non-numeric values ("${tokens[0]}", "${tokens[1]}"). Check your data formatting.`
        );
        err.code = 'NON_NUMERIC';
        err.line = lineNumber;
        throw err;
      }

      pairs.push([Number(tokens[0]), Number(tokens[1])]);
    }

    if (pairs.length < 3) {
      const err = new Error(
        `At least 3 valid numeric pairs are required for Bland-Altman analysis (found ${pairs.length}).`
      );
      err.code = 'TOO_FEW_PAIRS';
      throw err;
    }

    return {
      pairs,
      methodAName,
      methodBName,
      skippedRows,
      headerDetected
    };
  }

  /* Box-Muller standard normal draw using Math.random() */
  function randomNormal() {
    let u1 = 0;
    let u2 = 0;
    while (u1 === 0) u1 = Math.random();
    while (u2 === 0) u2 = Math.random();
    return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  }

  /**
   * Generate fresh random synthetic paired measurements on demand.
   * Explicitly flagged with isSynthetic: true (never real collected data).
   */
  function generateRandomSyntheticPairs(n = 24) {
    const count = Math.trunc(Number(n));
    if (!Number.isFinite(count) || count < 3) {
      throw new RangeError('Synthetic sample size n must be an integer of at least 3.');
    }

    const pairs = [];
    const baseMean = 50 + (Math.random() - 0.5) * 10;
    const baseSd = 11 + Math.random() * 4;
    const trueBias = 1.2 + (Math.random() - 0.5) * 1.4;
    const noiseSd = 1.8 + Math.random() * 1.2;

    for (let i = 0; i < count; i += 1) {
      const trueValue = baseMean + baseSd * randomNormal();
      const valA = Number((trueValue + 0.5 * trueBias + (noiseSd / Math.SQRT2) * randomNormal()).toFixed(2));
      const valB = Number((trueValue - 0.5 * trueBias + (noiseSd / Math.SQRT2) * randomNormal()).toFixed(2));
      pairs.push([valA, valB]);
    }

    return {
      pairs,
      isSynthetic: true,
      methodAName: 'Method A (synthetic)',
      methodBName: 'Method B (synthetic)'
    };
  }

  function meanOf(values) {
    let sum = 0;
    for (let i = 0; i < values.length; i += 1) {
      sum += values[i];
    }
    return sum / values.length;
  }

  function sampleSdOf(values, meanVal) {
    let sumSq = 0;
    for (let i = 0; i < values.length; i += 1) {
      const delta = values[i] - meanVal;
      sumSq += delta * delta;
    }
    return Math.sqrt(sumSq / (values.length - 1));
  }

  /**
   * Run complete Bland-Altman method agreement analysis on paired measurements.
   * Differences are defined as d_i = a_i - b_i, means as m_i = (a_i + b_i) / 2.
   */
  function analyseAgreement(pairs, options = {}) {
    if (!Array.isArray(pairs) || pairs.length < 3) {
      throw new Error('At least 3 paired numeric measurements are required for analysis.');
    }

    const n = pairs.length;
    const aVals = new Array(n);
    const bVals = new Array(n);
    const diffs = new Array(n);
    const means = new Array(n);

    for (let i = 0; i < n; i += 1) {
      const item = pairs[i];
      const a = Array.isArray(item) ? item[0] : item && item.a;
      const b = Array.isArray(item) ? item[1] : item && item.b;
      if (typeof a !== 'number' || typeof b !== 'number' || !Number.isFinite(a) || !Number.isFinite(b)) {
        throw new Error(`Pair ${i + 1} contains non-finite or missing numeric values.`);
      }
      aVals[i] = a;
      bVals[i] = b;
      diffs[i] = a - b;
      means[i] = 0.5 * (a + b);
    }

    const meanA = meanOf(aVals);
    const sdA = sampleSdOf(aVals, meanA);
    const meanB = meanOf(bVals);
    const sdB = sampleSdOf(bVals, meanB);

    const bias = meanOf(diffs);
    const sdDiff = sampleSdOf(diffs, bias);

    const df = n - 1;
    const tCrit = studentTQuantile(0.975, df);
    const seBias = sdDiff / Math.sqrt(n);
    const biasCI = [bias - tCrit * seBias, bias + tCrit * seBias];

    const upperLoA = bias + LOA_Z * sdDiff;
    const lowerLoA = bias - LOA_Z * sdDiff;
    const loaWidth = upperLoA - lowerLoA;

    /* Exact Bland & Altman (1999) standard error for 95% Limits of Agreement */
    const seLoA = sdDiff * Math.sqrt(1 / n + (LOA_Z * LOA_Z) / (2 * (n - 1)));
    const upperLoACI = [upperLoA - tCrit * seLoA, upperLoA + tCrit * seLoA];
    const lowerLoACI = [lowerLoA - tCrit * seLoA, lowerLoA + tCrit * seLoA];

    /* Paired t-test (H0: mean bias = 0) */
    let tStat;
    let pValue;
    if (sdDiff === 0) {
      if (bias === 0) {
        tStat = 0;
        pValue = 1;
      } else {
        tStat = bias > 0 ? Infinity : -Infinity;
        pValue = 0;
      }
    } else {
      tStat = bias / seBias;
      pValue = studentTTwoTailedP(Math.abs(tStat), df);
    }

    /* Paired effect sizes */
    const cohensDz = sdDiff > 0 ? bias / sdDiff : 0;
    const hedgesCorrection = 1 - 3 / (4 * (n - 1) - 1);
    const hedgesGz = cohensDz * hedgesCorrection;

    /* Proportional bias OLS regression: d_i = intercept + slope * m_i */
    const meanOfMeans = meanOf(means);
    let sMM = 0;
    let sMD = 0;
    let sDD = 0;
    for (let i = 0; i < n; i += 1) {
      const dm = means[i] - meanOfMeans;
      const dd = diffs[i] - bias;
      sMM += dm * dm;
      sMD += dm * dd;
      sDD += dd * dd;
    }

    const propDf = n - 2;
    let propSlope = 0;
    let propIntercept = bias;
    let propRSquared = 0;
    let propTStat = 0;
    let propPValue = 1;
    let propSignificant = false;

    if (sMM > 0 && sDD > 0) {
      propSlope = sMD / sMM;
      propIntercept = bias - propSlope * meanOfMeans;
      let sse = 0;
      for (let i = 0; i < n; i += 1) {
        const resid = diffs[i] - (propIntercept + propSlope * means[i]);
        sse += resid * resid;
      }
      propRSquared = Math.min(1, Math.max(0, 1 - sse / sDD));
      const seSlope = Math.sqrt(Math.max(0, sse / propDf) / sMM);
      if (seSlope === 0) {
        if (Math.abs(propSlope) > 0) {
          propTStat = propSlope > 0 ? Infinity : -Infinity;
          propPValue = 0;
          propSignificant = true;
        } else {
          propTStat = 0;
          propPValue = 1;
          propSignificant = false;
        }
      } else {
        propTStat = propSlope / seSlope;
        propPValue = studentTTwoTailedP(Math.abs(propTStat), propDf);
        propSignificant = propPValue < 0.05;
      }
    }

    /* Typical Error (SEM) and Minimal Detectable Change 95% */
    const typicalError = sdDiff / Math.SQRT2;
    const mdc95 = LOA_Z * sdDiff;

    /* Pearson correlation r (reported alongside agreement with explicit caveat) */
    let sAA = 0;
    let sBB = 0;
    let sAB = 0;
    for (let i = 0; i < n; i += 1) {
      const da = aVals[i] - meanA;
      const db = bVals[i] - meanB;
      sAA += da * da;
      sBB += db * db;
      sAB += da * db;
    }
    let pearsonR = null;
    if (sAA > 0 && sBB > 0) {
      pearsonR = Math.min(1, Math.max(-1, sAB / Math.sqrt(sAA * sBB)));
    }

    /* Two-way ANOVA mean squares (k = 2 methods, n subjects) */
    const grandMean = 0.5 * (meanA + meanB);
    let ssR = 0;
    for (let i = 0; i < n; i += 1) {
      const dm = means[i] - grandMean;
      ssR += 2 * dm * dm;
    }
    const msR = ssR / (n - 1);
    const msC = 0.5 * n * bias * bias;
    const msE = (sdDiff * sdDiff) / 2;

    const denom21 = msR + msE + (2 / n) * (msC - msE);
    const denom31 = msR + msE;
    const icc21 = denom21 !== 0 ? (msR - msE) / denom21 : null;
    const icc31 = denom31 !== 0 ? (msR - msE) / denom31 : null;

    /* Distribution diagnostics on differences (adjusted Fisher-Pearson G1 and G2) */
    let skewness = 0;
    let excessKurtosis = null;
    if (sdDiff > 0) {
      let sumZ3 = 0;
      let sumZ4 = 0;
      for (let i = 0; i < n; i += 1) {
        const z = (diffs[i] - bias) / sdDiff;
        const z2 = z * z;
        sumZ3 += z2 * z;
        sumZ4 += z2 * z2;
      }
      skewness = (n / ((n - 1) * (n - 2))) * sumZ3;
      if (n >= 4) {
        excessKurtosis =
          ((n * (n + 1)) / ((n - 1) * (n - 2) * (n - 3))) * sumZ4 -
          (3 * (n - 1) * (n - 1)) / ((n - 2) * (n - 3));
      }
    }

    /* Point-level details */
    let outsideLoACount = 0;
    const points = new Array(n);
    for (let i = 0; i < n; i += 1) {
      const outside = sdDiff > 0 && (diffs[i] > upperLoA || diffs[i] < lowerLoA);
      if (outside) outsideLoACount += 1;
      points[i] = {
        index: i + 1,
        a: aVals[i],
        b: bVals[i],
        mean: means[i],
        diff: diffs[i],
        outsideLoA: outside
      };
    }

    const methodAName =
      typeof options.methodAName === 'string' && options.methodAName.trim()
        ? options.methodAName.trim()
        : 'Method A';
    const methodBName =
      typeof options.methodBName === 'string' && options.methodBName.trim()
        ? options.methodBName.trim()
        : 'Method B';
    const unit =
      typeof options.unit === 'string' && options.unit.trim() ? options.unit.trim() : '';

    return {
      n,
      methodAName,
      methodBName,
      unit,
      isSynthetic: Boolean(options.isSynthetic),
      meanA,
      sdA,
      meanB,
      sdB,
      bias,
      sdDiff,
      tCrit,
      seBias,
      biasCI,
      upperLoA,
      lowerLoA,
      loaWidth,
      seLoA,
      upperLoACI,
      lowerLoACI,
      tStat,
      df,
      pValue,
      pairedT: {
        tStat,
        df,
        pValue
      },
      cohensDz,
      hedgesGz,
      proportionalBias: {
        slope: propSlope,
        intercept: propIntercept,
        rSquared: propRSquared,
        tStat: propTStat,
        df: propDf,
        pValue: propPValue,
        significant: propSignificant
      },
      typicalError,
      sem: typicalError,
      mdc95,
      pearsonR,
      msR,
      msC,
      msE,
      anova: {
        msR,
        msC,
        msE
      },
      icc21,
      icc31,
      skewness,
      excessKurtosis,
      smallSampleWarning: n < 15,
      outsideLoACount,
      outsideLoAPercent: (outsideLoACount / n) * 100,
      points
    };
  }

  /**
   * Format p-values to 3 decimal places with a "< 0.001" floor.
   */
  function formatP(p) {
    if (p === null || p === undefined || Number.isNaN(p)) return 'N/A';
    if (p < 0.001) return '< 0.001';
    if (p >= 1) return '1.000';
    return p.toFixed(3);
  }

  function escapeCsvCell(value) {
    const str = value === null || value === undefined ? '' : String(value);
    if (/[",\r\n]/.test(str)) {
      return `"${str.replace(/"/g, '""')}"`;
    }
    return str;
  }

  function formatNumberOrNA(value, decimals = 4) {
    if (value === null || value === undefined || Number.isNaN(value)) return 'N/A';
    if (!Number.isFinite(value)) return value > 0 ? 'Inf' : '-Inf';
    return value.toFixed(decimals);
  }

  /**
   * Build a clean downloadable CSV report from an analysis result.
   */
  function toReportCSV(result) {
    if (!result || !Array.isArray(result.points)) {
      throw new Error('A valid analysis result object is required to export CSV.');
    }

    const lines = [];
    const pushRow = (cols) => {
      lines.push(cols.map(escapeCsvCell).join(','));
    };

    pushRow(['Bland-Altman Method Agreement Summary Report']);
    pushRow([
      'Data Source',
      result.isSynthetic
        ? 'Random synthetic demonstration data (not real collected measurements)'
        : 'User-provided local paired measurements'
    ]);
    pushRow(['Method A', result.methodAName]);
    pushRow(['Method B', result.methodBName]);
    if (result.unit) {
      pushRow(['Unit', result.unit]);
    }
    pushRow(['Sample Size (n)', result.n]);
    pushRow([]);

    pushRow(['Statistic', 'Estimate', '95% CI Lower', '95% CI Upper', 'Notes']);
    pushRow([`${result.methodAName} Mean`, formatNumberOrNA(result.meanA), '', '', `SD = ${formatNumberOrNA(result.sdA)}`]);
    pushRow([`${result.methodBName} Mean`, formatNumberOrNA(result.meanB), '', '', `SD = ${formatNumberOrNA(result.sdB)}`]);
    pushRow([
      'Mean Bias (A - B)',
      formatNumberOrNA(result.bias),
      formatNumberOrNA(result.biasCI[0]),
      formatNumberOrNA(result.biasCI[1]),
      `SE = ${formatNumberOrNA(result.seBias)}`
    ]);
    pushRow(['SD of Differences', formatNumberOrNA(result.sdDiff), '', '', 'Sample SD (n - 1)']);
    pushRow([
      'Upper 95% LoA (+1.96 SD)',
      formatNumberOrNA(result.upperLoA),
      formatNumberOrNA(result.upperLoACI[0]),
      formatNumberOrNA(result.upperLoACI[1]),
      `SE = ${formatNumberOrNA(result.seLoA)}`
    ]);
    pushRow([
      'Lower 95% LoA (-1.96 SD)',
      formatNumberOrNA(result.lowerLoA),
      formatNumberOrNA(result.lowerLoACI[0]),
      formatNumberOrNA(result.lowerLoACI[1]),
      `SE = ${formatNumberOrNA(result.seLoA)}`
    ]);
    pushRow(['LoA Total Width', formatNumberOrNA(result.loaWidth), '', '', 'Upper LoA minus Lower LoA']);
    pushRow([
      'Paired t-test',
      formatNumberOrNA(result.tStat),
      '',
      '',
      `df = ${result.df}; p = ${formatP(result.pValue)}`
    ]);
    pushRow(["Cohen's dz", formatNumberOrNA(result.cohensDz), '', '', 'Paired standardised bias']);
    pushRow(["Hedges' gz", formatNumberOrNA(result.hedgesGz), '', '', 'Small-sample corrected dz']);
    pushRow([
      'Proportional Bias Slope',
      formatNumberOrNA(result.proportionalBias.slope),
      '',
      '',
      `Intercept = ${formatNumberOrNA(result.proportionalBias.intercept)}; R^2 = ${formatNumberOrNA(result.proportionalBias.rSquared)}; p = ${formatP(result.proportionalBias.pValue)}`
    ]);
    pushRow(['Typical Error (SEM)', formatNumberOrNA(result.typicalError), '', '', 'sdDiff / sqrt(2)']);
    pushRow(['Minimal Detectable Change (MDC95)', formatNumberOrNA(result.mdc95), '', '', '1.96 * sdDiff']);
    pushRow(['ICC(2,1) Absolute Agreement', formatNumberOrNA(result.icc21), '', '', 'Two-way random, single measures']);
    pushRow(['ICC(3,1) Consistency', formatNumberOrNA(result.icc31), '', '', 'Two-way mixed, single measures']);
    pushRow(['Pearson r', formatNumberOrNA(result.pearsonR), '', '', 'Linear correlation only (not agreement)']);
    pushRow(['Differences Skewness (G1)', formatNumberOrNA(result.skewness), '', '', 'Adjusted Fisher-Pearson']);
    pushRow(['Differences Excess Kurtosis (G2)', formatNumberOrNA(result.excessKurtosis), '', '', 'Adjusted Fisher-Pearson']);
    pushRow([
      'Pairs Outside 95% LoA',
      result.outsideLoACount,
      '',
      '',
      `${result.outsideLoAPercent.toFixed(1)}% of pairs`
    ]);
    pushRow(['Small Sample Warning (n < 15)', result.smallSampleWarning ? 'Yes' : 'No', '', '', '']);
    pushRow([]);

    pushRow([
      'Index',
      result.methodAName,
      result.methodBName,
      'Mean ((A + B) / 2)',
      'Difference (A - B)',
      'Outside 95% LoA'
    ]);
    for (let i = 0; i < result.points.length; i += 1) {
      const pt = result.points[i];
      pushRow([
        pt.index,
        pt.a,
        pt.b,
        formatNumberOrNA(pt.mean),
        formatNumberOrNA(pt.diff),
        pt.outsideLoA ? 'Yes' : 'No'
      ]);
    }

    return lines.join('\r\n');
  }

  /**
   * Build a clean downloadable JSON report from an analysis result.
   */
  function toReportJSON(result) {
    if (!result || !Array.isArray(result.points)) {
      throw new Error('A valid analysis result object is required to export JSON.');
    }

    const payload = {
      reportType: 'Bland-Altman Method Agreement Analysis',
      dataSource: result.isSynthetic
        ? 'Random synthetic demonstration data (not real collected measurements)'
        : 'User-provided local paired measurements',
      disclaimer: result.isSynthetic
        ? 'Synthetic values generated randomly in the browser for demonstration only.'
        : 'Computed locally from user-provided paired measurements.',
      result
    };

    return JSON.stringify(
      payload,
      (_key, value) => {
        if (typeof value === 'number' && !Number.isFinite(value)) {
          return value > 0 ? 'Infinity' : '-Infinity';
        }
        return value;
      },
      2
    );
  }

  return {
    parsePairedText,
    generateRandomSyntheticPairs,
    studentTQuantile,
    studentTTwoTailedP,
    analyseAgreement,
    formatP,
    toReportCSV,
    toReportJSON
  };
})();

if (typeof module === 'object' && typeof module.exports === 'object') {
  module.exports.parsePairedText = BlandAltmanEngine.parsePairedText;
  module.exports.generateRandomSyntheticPairs = BlandAltmanEngine.generateRandomSyntheticPairs;
  module.exports.studentTQuantile = BlandAltmanEngine.studentTQuantile;
  module.exports.studentTTwoTailedP = BlandAltmanEngine.studentTTwoTailedP;
  module.exports.analyseAgreement = BlandAltmanEngine.analyseAgreement;
  module.exports.formatP = BlandAltmanEngine.formatP;
  module.exports.toReportCSV = BlandAltmanEngine.toReportCSV;
  module.exports.toReportJSON = BlandAltmanEngine.toReportJSON;
}

if (typeof globalThis !== 'undefined') {
  globalThis.BlandAltmanEngine = BlandAltmanEngine;
}
if (typeof window !== 'undefined') {
  window.BlandAltmanEngine = BlandAltmanEngine;
}
