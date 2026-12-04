import test from 'node:test';
import assert from 'node:assert/strict';

import engineDefault, {
  parsePairedText,
  generateRandomSyntheticPairs,
  studentTQuantile,
  studentTTwoTailedP,
  analyseAgreement,
  formatP,
  toReportCSV,
  toReportJSON
} from '../stats-engine.js';

function assertClose(actual, expected, tol = 1e-7, label = '') {
  assert.ok(
    typeof actual === 'number' && Number.isFinite(actual),
    `${label} expected finite number, received ${actual}`
  );
  assert.ok(
    Math.abs(actual - expected) <= tol,
    `${label} expected ${expected} (+/- ${tol}), received ${actual} (diff ${Math.abs(actual - expected)})`
  );
}

test('ESM default and named exports expose the identical engine API', () => {
  assert.equal(engineDefault.analyseAgreement, analyseAgreement);
  assert.equal(engineDefault.parsePairedText, parsePairedText);
  assert.equal(engineDefault.generateRandomSyntheticPairs, generateRandomSyntheticPairs);
  assert.equal(engineDefault.studentTQuantile, studentTQuantile);
  assert.equal(engineDefault.studentTTwoTailedP, studentTTwoTailedP);
  assert.equal(engineDefault.formatP, formatP);
  assert.equal(engineDefault.toReportCSV, toReportCSV);
  assert.equal(engineDefault.toReportJSON, toReportJSON);
});

test('Student-t quantile and two-tailed p-value match exact analytical values (< 1e-7)', () => {
  /* df = 1 (Cauchy): exact t_{0.975, 1} = tan(0.475 * pi) */
  assertClose(studentTQuantile(0.975, 1), Math.tan(0.475 * Math.PI), 1e-8, 't(0.975, 1)');

  /* df = 2: exact closed form sqrt(2 * q^2 / (1 - q^2)) for q = 2p - 1 = 0.95 */
  const exactDf2 = Math.sqrt((2 * 0.95 * 0.95) / (1 - 0.95 * 0.95));
  assertClose(studentTQuantile(0.975, 2), exactDf2, 1e-8, 't(0.975, 2)');

  /* Standard reference critical values */
  assertClose(studentTQuantile(0.975, 10), 2.2281388519649385, 1e-8, 't(0.975, 10)');
  assertClose(studentTQuantile(0.975, 16), 2.1199052992210112, 1e-8, 't(0.975, 16)');
  assertClose(studentTQuantile(0.975, 30), 2.0422724563012373, 1e-8, 't(0.975, 30)');
  assertClose(studentTQuantile(0.975, 1000), 1.9623390808264074, 1e-8, 't(0.975, 1000)');

  /* Symmetry and median */
  assert.equal(studentTQuantile(0.5, 12), 0);
  assertClose(studentTQuantile(0.025, 16), -studentTQuantile(0.975, 16), 1e-12, 'symmetry');

  /* Round-trip inversion across wide range of df */
  for (const df of [1, 2, 3, 5, 10, 16, 30, 120, 1000]) {
    const q975 = studentTQuantile(0.975, df);
    assertClose(studentTTwoTailedP(q975, df), 0.05, 1e-8, `round-trip alpha=0.05 df=${df}`);
    const q995 = studentTQuantile(0.995, df);
    assertClose(studentTTwoTailedP(q995, df), 0.01, 1e-8, `round-trip alpha=0.01 df=${df}`);
  }
});

test('Textbook Bland & Altman (1986) 17-pair dataset reproduces classic estimates', () => {
  const textbookPairs = [
    [494, 512],
    [395, 430],
    [516, 520],
    [434, 428],
    [476, 500],
    [557, 600],
    [413, 364],
    [442, 380],
    [650, 658],
    [433, 445],
    [417, 432],
    [656, 626],
    [267, 260],
    [478, 477],
    [178, 259],
    [423, 350],
    [427, 451]
  ];

  const res = analyseAgreement(textbookPairs, {
    methodAName: 'Meter A',
    methodBName: 'Meter B'
  });

  const expectedBias = -36 / 17;
  const expectedSd = Math.sqrt((24120 - (36 * 36) / 17) / 16);
  const expectedTCrit = studentTQuantile(0.975, 16);
  const expectedSeBias = expectedSd / Math.sqrt(17);
  const expectedSeLoA = expectedSd * Math.sqrt(1 / 17 + (1.96 * 1.96) / 32);

  assert.equal(res.n, 17);
  assert.equal(res.df, 16);
  assert.equal(res.smallSampleWarning, false);
  assertClose(res.bias, expectedBias, 1e-10, 'bias');
  assertClose(res.sdDiff, expectedSd, 1e-10, 'sdDiff');
  assertClose(res.upperLoA, expectedBias + 1.96 * expectedSd, 1e-10, 'upperLoA');
  assertClose(res.lowerLoA, expectedBias - 1.96 * expectedSd, 1e-10, 'lowerLoA');
  assertClose(res.loaWidth, 2 * 1.96 * expectedSd, 1e-10, 'loaWidth');
  assertClose(res.seBias, expectedSeBias, 1e-10, 'seBias');
  assertClose(res.biasCI[0], expectedBias - expectedTCrit * expectedSeBias, 1e-9, 'biasCI low');
  assertClose(res.biasCI[1], expectedBias + expectedTCrit * expectedSeBias, 1e-9, 'biasCI high');
  assertClose(res.seLoA, expectedSeLoA, 1e-10, 'seLoA');
  assertClose(res.upperLoACI[0], res.upperLoA - expectedTCrit * expectedSeLoA, 1e-9, 'upperLoACI low');
  assertClose(res.upperLoACI[1], res.upperLoA + expectedTCrit * expectedSeLoA, 1e-9, 'upperLoACI high');
  assertClose(res.lowerLoACI[0], res.lowerLoA - expectedTCrit * expectedSeLoA, 1e-9, 'lowerLoACI low');
  assertClose(res.lowerLoACI[1], res.lowerLoA + expectedTCrit * expectedSeLoA, 1e-9, 'lowerLoACI high');
  assert.equal(res.outsideLoACount, 1);
  assert.equal(res.points[14].outsideLoA, true);
});

test('Analytical closed-form vector verifies bias, LoA, CIs, t-test, effect sizes, SEM, MDC95, ANOVA, and moments', () => {
  /* diffs = [2, 4, 1, 3, 2, 0] -> exact mean 2, exact sample SD sqrt(2) */
  const pairs = [
    [12, 10],
    [24, 20],
    [31, 30],
    [43, 40],
    [52, 50],
    [60, 60]
  ];

  const res = analyseAgreement(pairs);

  assert.equal(res.n, 6);
  assert.equal(res.smallSampleWarning, true);
  assertClose(res.bias, 2, 1e-12, 'bias');
  assertClose(res.sdDiff, Math.SQRT2, 1e-12, 'sdDiff');
  assertClose(res.seBias, Math.sqrt(1 / 3), 1e-12, 'seBias');
  assertClose(res.tStat, Math.sqrt(12), 1e-11, 'tStat');
  assertClose(res.pValue, studentTTwoTailedP(Math.sqrt(12), 5), 1e-11, 'pValue');
  assert.ok(res.pValue < 0.02 && res.pValue > 0.01, 'pValue should be ~0.01796');
  assertClose(res.cohensDz, Math.SQRT2, 1e-12, 'cohensDz');
  assertClose(res.hedgesGz, Math.SQRT2 * (16 / 19), 1e-12, 'hedgesGz');
  assertClose(res.typicalError, 1, 1e-12, 'typicalError (SEM)');
  assertClose(res.mdc95, 1.96 * Math.SQRT2, 1e-12, 'mdc95');
  assertClose(res.seLoA, Math.SQRT2 * Math.sqrt(1 / 6 + (1.96 * 1.96) / 10), 1e-12, 'seLoA');
  assertClose(res.msE, 1, 1e-12, 'msE');
  assertClose(res.msC, 12, 1e-12, 'msC');
  assertClose(res.skewness, 0, 1e-12, 'skewness');
  assertClose(res.excessKurtosis, -0.3, 1e-12, 'excessKurtosis');
});

test('Proportional bias regression detects linear scaling and rejects zero-trend differences', () => {
  /* Exact linear scaling: B = 0.8 * A -> diff = 0.2 * A, mean = 0.9 * A -> slope = 2/9 */
  const scaledPairs = [10, 20, 30, 40, 50, 60, 70, 80].map((a) => [a, 0.8 * a]);
  const scaledRes = analyseAgreement(scaledPairs);
  assertClose(scaledRes.proportionalBias.slope, 2 / 9, 1e-12, 'exact slope');
  assertClose(scaledRes.proportionalBias.intercept, 0, 1e-12, 'exact intercept');
  assertClose(scaledRes.proportionalBias.rSquared, 1, 1e-12, 'exact R^2');
  assert.equal(scaledRes.proportionalBias.pValue, 0);
  assert.equal(scaledRes.proportionalBias.significant, true);

  /* Noisy linear scaling */
  const noisyScaled = [
    [10, 8.2],
    [20, 15.7],
    [30, 24.4],
    [40, 31.6],
    [50, 40.3],
    [60, 47.5],
    [70, 56.2],
    [80, 63.8]
  ];
  const noisyRes = analyseAgreement(noisyScaled);
  assert.ok(noisyRes.proportionalBias.slope > 0.2, 'positive proportional bias slope');
  assert.ok(noisyRes.proportionalBias.pValue < 0.001, 'highly significant proportional bias');
  assert.equal(noisyRes.proportionalBias.significant, true);

  /* Perfectly balanced zero-slope differences across symmetric means */
  const means = [10, 20, 30, 40, 50, 60, 70, 80];
  const diffs = [1, -1, -1, 1, 1, -1, -1, 1];
  const flatPairs = means.map((m, i) => [m + diffs[i] / 2, m - diffs[i] / 2]);
  const flatRes = analyseAgreement(flatPairs);
  assertClose(flatRes.proportionalBias.slope, 0, 1e-12, 'zero slope');
  assertClose(flatRes.proportionalBias.rSquared, 0, 1e-12, 'zero R^2');
  assertClose(flatRes.proportionalBias.pValue, 1, 1e-12, 'p = 1 for zero slope');
  assert.equal(flatRes.proportionalBias.significant, false);
});

test('ICC(2,1) vs ICC(3,1) distinguishes systematic offset from consistency', () => {
  /* Fixed systematic offset of +10: perfect consistency, imperfect absolute agreement */
  const offsetPairs = [10, 20, 30, 40, 50, 60].map((a) => [a, a - 10]);
  const res = analyseAgreement(offsetPairs);

  /* MS_R = 700, MS_C = 300, MS_E = 0 -> ICC(3,1) = 1.0, ICC(2,1) = 700 / 800 = 0.875 */
  assertClose(res.msR, 700, 1e-10, 'MS_R');
  assertClose(res.msC, 300, 1e-10, 'MS_C');
  assertClose(res.msE, 0, 1e-12, 'MS_E');
  assertClose(res.icc31, 1.0, 1e-12, 'ICC(3,1)');
  assertClose(res.icc21, 0.875, 1e-12, 'ICC(2,1)');
  assertClose(res.pearsonR, 1.0, 1e-12, 'Pearson r');
  assert.ok(res.icc21 < res.icc31, 'ICC(2,1) must be strictly lower than ICC(3,1) under systematic offset');
});

test('Identical pairs and constant-offset edge cases handle zero SD cleanly', () => {
  const identical = [
    [10, 10],
    [20, 20],
    [30, 30],
    [40, 40]
  ];
  const resSame = analyseAgreement(identical);
  assert.equal(resSame.bias, 0);
  assert.equal(resSame.sdDiff, 0);
  assert.equal(resSame.upperLoA, 0);
  assert.equal(resSame.lowerLoA, 0);
  assert.equal(resSame.tStat, 0);
  assert.equal(resSame.pValue, 1);
  assert.equal(resSame.cohensDz, 0);
  assert.equal(resSame.hedgesGz, 0);
  assert.equal(resSame.icc21, 1);
  assert.equal(resSame.icc31, 1);
  assert.equal(resSame.pearsonR, 1);
  assert.equal(resSame.outsideLoACount, 0);
  assert.equal(resSame.excessKurtosis, null);

  const constantOffset = [
    [15, 10],
    [25, 20],
    [35, 30],
    [45, 40]
  ];
  const resOff = analyseAgreement(constantOffset);
  assert.equal(resOff.bias, 5);
  assert.equal(resOff.sdDiff, 0);
  assert.equal(resOff.pValue, 0);
  assert.equal(resOff.outsideLoACount, 0);
});

test('Minimum sample size n = 3 computes safely without division by zero in kurtosis', () => {
  const res = analyseAgreement([
    [10, 9],
    [20, 18],
    [30, 29]
  ]);
  assert.equal(res.n, 3);
  assert.equal(res.smallSampleWarning, true);
  assert.equal(res.excessKurtosis, null);
  assert.ok(Number.isFinite(res.skewness));
});

test('parsePairedText parses CSV, TSV, whitespace, headers, and blank lines; rejects invalid input', () => {
  const csvWithHeader = '\n"Sensor Alpha", "Sensor Beta"\n\n10.5, 10.1\n20.2, 19.8\n30.0, 29.4\n\n';
  const parsedCsv = parsePairedText(csvWithHeader);
  assert.equal(parsedCsv.methodAName, 'Sensor Alpha');
  assert.equal(parsedCsv.methodBName, 'Sensor Beta');
  assert.equal(parsedCsv.headerDetected, true);
  assert.equal(parsedCsv.skippedRows, 4);
  assert.deepEqual(parsedCsv.pairs, [
    [10.5, 10.1],
    [20.2, 19.8],
    [30.0, 29.4]
  ]);

  const tsvNoHeader = '11.0\t10.5\n15.2\t14.9\n22.4\t21.8';
  const parsedTsv = parsePairedText(tsvNoHeader);
  assert.equal(parsedTsv.methodAName, 'Method A');
  assert.equal(parsedTsv.methodBName, 'Method B');
  assert.equal(parsedTsv.headerDetected, false);
  assert.equal(parsedTsv.pairs.length, 3);

  const spaceData = 'Ref New\n100 98\n110 109\n120 118';
  const parsedSpace = parsePairedText(spaceData);
  assert.equal(parsedSpace.methodAName, 'Ref');
  assert.equal(parsedSpace.methodBName, 'New');
  assert.equal(parsedSpace.pairs.length, 3);

  assert.throws(() => parsePairedText(''), /at least 3/i);
  assert.throws(() => parsePairedText('10, 11\n12, 13'), /at least 3/i);
  assert.throws(() => parsePairedText('A, B\n10, 11\nfoo, bar\n12, 13'), /non-numeric/i);
  assert.throws(() => parsePairedText('only_one_column\n10\n20\n30'), /two values/i);
  assert.throws(() => analyseAgreement([[1, 2], [3, 4]]), /at least 3/i);
});

test('generateRandomSyntheticPairs flags synthetic metadata and draws fresh random values', () => {
  const first = generateRandomSyntheticPairs(24);
  const second = generateRandomSyntheticPairs(24);

  assert.equal(first.isSynthetic, true);
  assert.equal(first.pairs.length, 24);
  assert.match(first.methodAName, /synthetic/i);
  assert.match(first.methodBName, /synthetic/i);
  assert.notDeepEqual(first.pairs, second.pairs, 'consecutive calls must generate fresh random draws');

  const analysed = analyseAgreement(first.pairs, {
    methodAName: first.methodAName,
    methodBName: first.methodBName,
    isSynthetic: first.isSynthetic
  });
  assert.equal(analysed.isSynthetic, true);
  assert.equal(analysed.n, 24);
});

test('formatP, toReportCSV, and toReportJSON produce valid outputs', () => {
  assert.equal(formatP(0.00001), '< 0.001');
  assert.equal(formatP(0.00099), '< 0.001');
  assert.equal(formatP(0.0456), '0.046');
  assert.equal(formatP(1), '1.000');
  assert.equal(formatP(null), 'N/A');

  const syn = generateRandomSyntheticPairs(10);
  const res = analyseAgreement(syn.pairs, {
    methodAName: syn.methodAName,
    methodBName: syn.methodBName,
    unit: 'units',
    isSynthetic: true
  });

  const csv = toReportCSV(res);
  assert.match(csv, /Random synthetic demonstration data/i);
  assert.match(csv, /Mean Bias \(A - B\)/);
  assert.match(csv, /ICC\(2,1\) Absolute Agreement/);

  const jsonStr = toReportJSON(res);
  const parsed = JSON.parse(jsonStr);
  assert.equal(parsed.result.n, 10);
  assert.equal(parsed.result.isSynthetic, true);
  assert.equal(parsed.result.points.length, 10);
});
